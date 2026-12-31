"""Offline CPU checks of attribution alignment and Probe training."""

import math
import unittest
from unittest.mock import patch

import torch
from torch.optim import AdamW

from .ablation import LayerSpan, ablate_mlp
from .probe import Probe, candidate_features, spike_huber_loss, train_step
from .probe_data import collect_greedy, collect_step
from .test_ablation import tiny_model


class ProbeDataTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.span = LayerSpan(0, 1)
        self.ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        self.mask = torch.ones_like(self.ids)

    def test_every_feature_and_target_matches_an_independent_forward(self):
        data = collect_step(self.model, self.ids, self.mask, self.span)
        self.assertEqual(data.token_ids.shape, (2, 10))
        self.assertEqual(data.features.shape, (2, 10, 32))
        self.assertEqual(data.targets.shape, (2, 10))
        self.assertFalse(data.features.requires_grad)
        self.assertFalse(data.targets.requires_grad)

        # Block 1 feeds block 2, so hidden_states[2] independently checks the hook.
        with torch.no_grad():
            original = self.model(self.ids, output_hidden_states=True, use_cache=False)
            with ablate_mlp(self.model, self.span):
                ablated = self.model(self.ids, use_cache=False)
        expected_states = original.hidden_states[2][:, -1, :]
        original_probs = original.logits[:, -1, :].softmax(-1)
        ablated_probs = ablated.logits[:, -1, :].softmax(-1)
        embeddings = self.model.get_input_embeddings().weight.detach()
        for row in range(2):
            ranked = original_probs[row].argsort(descending=True)
            for column in range(10):
                token = ranked[column].item()
                self.assertEqual(data.token_ids[row, column].item(), token)
                features = data.features[row, column]
                torch.testing.assert_close(features[:16], expected_states[row])
                torch.testing.assert_close(features[16:], embeddings[token])
                ratio = original_probs[row, token] / ablated_probs[row, token]
                expected = math.log(ratio.item())
                self.assertAlmostEqual(data.targets[row, column].item(), expected, places=5)

    def test_hidden_capture_is_removed_even_on_failure(self):
        block = self.model.model.layers[1]
        before = len(block._forward_hooks)
        with patch.object(self.model, "forward", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                collect_step(self.model, self.ids, self.mask, self.span)
        self.assertEqual(len(block._forward_hooks), before)

    def test_greedy_prefix_and_eos(self):
        prompt = self.ids[:1]
        mask = self.mask[:1]
        steps = collect_greedy(self.model, prompt, mask, self.span, max_steps=2, eos_id=99)
        self.assertEqual(len(steps), 2)
        top_id = steps[0].token_ids[0, 0].item()
        extended = torch.tensor([[1, 2, 3, top_id]])
        expected = collect_step(self.model, extended, torch.ones_like(extended), self.span)
        torch.testing.assert_close(steps[1].features, expected.features)
        torch.testing.assert_close(steps[1].targets, expected.targets)
        ended = collect_greedy(self.model, prompt, mask, self.span, max_steps=2, eos_id=top_id)
        self.assertEqual(len(ended), 1)

    def test_one_candidate_preserves_batch_axes(self):
        data = collect_step(self.model, self.ids[:1], self.mask[:1], self.span, k=1)
        probe = Probe(16).eval()
        self.assertEqual(probe(data.features).shape, (1, 1))
        self.assertEqual(data.targets.shape, (1, 1))

    def test_prediction_from_strong_features_alone(self):
        data = collect_step(self.model, self.ids, self.mask, self.span)
        probe = Probe(16).eval()
        with torch.no_grad():
            original = self.model(self.ids, output_hidden_states=True, use_cache=False)
            hidden = original.hidden_states[2][:, -1, :]
            features = candidate_features(self.model, hidden, data.token_ids)
            predicted = probe(features)
            expected = probe(data.features)
        torch.testing.assert_close(predicted, expected)

    def test_invalid_feature_dimensions(self):
        with self.assertRaises(ValueError):
            candidate_features(self.model, torch.zeros(2, 16), torch.tensor([[1]]))
        with self.assertRaises(ValueError):
            candidate_features(self.model, torch.zeros(1, 8), torch.tensor([[1]]))


class ProbeTrainingTests(unittest.TestCase):
    def test_architecture_and_signed_scalar(self):
        probe = Probe(16).eval()
        self.assertEqual(probe.first.weight.shape, (256, 32))
        self.assertEqual(probe.second.weight.shape, (128, 256))
        self.assertEqual(probe.output.weight.shape, (1, 128))
        self.assertEqual(probe.dropout.p, 0.1)
        with torch.no_grad():
            for parameter in probe.parameters():
                parameter.zero_()
            probe.first.bias[0] = 1.0
            probe.second.weight[0, 0] = 1.0
            probe.output.weight[0, 0] = -1.0
        # GELU(x) = x * Phi(x), evaluated twice with dropout disabled.
        first = 0.5 * (1 + math.erf(1 / math.sqrt(2)))
        second = first * 0.5 * (1 + math.erf(first / math.sqrt(2)))
        predictions = probe(torch.ones(2, 3, 32))
        torch.testing.assert_close(predictions, torch.full((2, 3), -second))

    def test_weighted_huber_and_gradient_by_hand(self):
        predictions = torch.zeros(2, 2, requires_grad=True)
        targets = torch.tensor([[-2.0, 0.0], [0.5, 2.0]])
        loss = spike_huber_loss(predictions, targets)
        # Huber = [1.5, 0, 0.125, 1.5], unnormalized weights = [1, 1, e, e^4].
        denominator = 2 + math.e + math.exp(4)
        expected = (1.5 + 0.125 * math.e + 1.5 * math.exp(4)) / denominator
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        gradient = torch.tensor([[1.0, 0.0], [-0.5 * math.e, -math.exp(4)]])
        torch.testing.assert_close(predictions.grad, gradient / denominator)

    def test_zero_beta_and_custom_huber_threshold(self):
        predictions = torch.tensor([0.5, -3.0])
        targets = torch.tensor([0.0, 1.0])
        loss = spike_huber_loss(predictions, targets, beta=0, delta=2)
        self.assertAlmostEqual(loss.item(), (0.125 + 6.0) / 2)

    def test_reject_broadcasting_and_empty_batches(self):
        with self.assertRaises(ValueError):
            spike_huber_loss(torch.zeros(2, 1), torch.zeros(2))
        with self.assertRaises(ValueError):
            spike_huber_loss(torch.empty(0), torch.empty(0))

    def test_only_probe_parameters_update(self):
        model = tiny_model()
        ids = torch.tensor([[1, 2], [3, 4]])
        data = collect_step(model, ids, torch.ones_like(ids), LayerSpan(1, 2))
        probe = Probe(16)
        optimizer = AdamW(probe.parameters(), lr=3e-4)
        before = probe.first.weight.detach().clone()
        loss = train_step(probe, optimizer, data.features, data.targets)
        self.assertTrue(math.isfinite(loss))
        self.assertFalse(torch.equal(before, probe.first.weight))
        for parameter in probe.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        for parameter in model.parameters():
            self.assertIsNone(parameter.grad)
        self.assertFalse(data.features.is_inference())

    def test_training_clips_large_gradients(self):
        probe = Probe(2, dropout=0)
        optimizer = AdamW(probe.parameters(), lr=3e-4)
        features = torch.full((2, 4), 100.0)
        targets = torch.tensor([1000.0, 1000.0])
        train_step(probe, optimizer, features, targets)
        squared_norm = 0.0
        for parameter in probe.parameters():
            squared_norm += parameter.grad.square().sum().item()
        self.assertAlmostEqual(math.sqrt(squared_norm), 1.0, places=5)

    def test_small_batch_can_be_fitted(self):
        torch.manual_seed(42)
        probe = Probe(2, dropout=0)
        optimizer = AdamW(probe.parameters(), lr=0.003)
        features = torch.eye(4)
        targets = torch.tensor([-0.4, 0.0, 0.3, 0.8])
        initial = spike_huber_loss(probe(features), targets).item()
        for _ in range(20):
            train_step(probe, optimizer, features, targets)
        final = spike_huber_loss(probe(features), targets).item()
        self.assertLess(final, initial)
