"""Offline CPU tests using a random Qwen2 and a four-word local vocabulary."""

import math
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from .ablation import (
    LayerSpan,
    ablate_mlp,
    answer_score,
    candidate_spans,
    compare,
    real_attribution,
    select_span,
)
from .inference import load_model, next_token, tokenize


def tiny_model(depth=3):
    """Construct a real Transformer architecture with random CPU weights."""
    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=depth,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(config).cpu()
    return model.eval()


class InferenceTests(unittest.TestCase):
    def test_local_checkpoint_and_tokenization(self):
        backend = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>"
        )
        tokenizer.chat_template = (
            "{{ messages[0]['content'] }}{% if add_generation_prompt %} b{% endif %}"
        )
        with tempfile.TemporaryDirectory() as folder:
            tiny_model().save_pretrained(folder)
            tokenizer.save_pretrained(folder)
            model, loaded = load_model(folder)
            self.assertFalse(model.training)
            batch = tokenize(loaded, ["a", "a b"])
            self.assertEqual(batch["attention_mask"].tolist(), [[0, 1], [1, 1]])
            chat_batch = tokenize(loaded, ["a"], chat=True)
            self.assertEqual(chat_batch["input_ids"].tolist(), [[2, 3]])
            result = next_token(model, **batch)
            self.assertEqual(result.logits.shape, (2, 32))
            single = next_token(model, **tokenize(loaded, ["a"]))
            torch.testing.assert_close(result.logits[:1], single.logits)

    def test_last_position_and_log_softmax(self):
        model = tiny_model()
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        mask = torch.ones_like(ids)
        with torch.no_grad():
            full = model(input_ids=ids, attention_mask=mask).logits
        self.assertEqual(full.shape, (2, 3, 32))
        result = next_token(model, ids, mask)
        torch.testing.assert_close(result.logits, full[:, -1, :])
        torch.testing.assert_close(result.log_probs.exp(), full[:, -1, :].softmax(-1))
        self.assertEqual(result.log_probs.dtype, torch.float32)
        self.assertFalse(result.logits.requires_grad)

    def test_invalid_batch(self):
        model = tiny_model()
        ids = torch.tensor([[1, 2]])
        for mask in (torch.ones(1, 1), torch.tensor([[1, 0]])):
            with self.assertRaises(ValueError):
                next_token(model, ids, mask)
        with self.assertRaises(ValueError):
            next_token(model.train(), ids, torch.ones_like(ids))


class HookTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.layers = self.model.model.layers
        self.ids = torch.tensor([[1, 2, 3]])
        self.mask = torch.ones_like(self.ids)

    def counts(self):
        # Private PyTorch bookkeeping is inspected only in these lifecycle tests.
        counts = []
        for layer in self.layers:
            counts.append(len(layer.mlp._forward_hooks))
        return counts

    def test_inclusive_bounds_and_unchanged_other_layers(self):
        features = torch.ones(2, 3, 16)
        baseline = [layer.mlp(features) for layer in self.layers]
        self.assertEqual(self.counts(), [0, 0, 0])
        with ablate_mlp(self.model, LayerSpan(1, 2)):
            self.assertEqual(self.counts(), [0, 1, 1])
            torch.testing.assert_close(self.layers[0].mlp(features), baseline[0])
            for layer in self.layers[1:]:
                torch.testing.assert_close(layer.mlp(features), torch.zeros_like(features))
        self.assertEqual(self.counts(), [0, 0, 0])
        for layer, expected in zip(self.layers, baseline):
            torch.testing.assert_close(layer.mlp(features), expected)

    def test_invalid_ranges_leave_no_hooks(self):
        for span in (LayerSpan(-1, 1), LayerSpan(2, 1), LayerSpan(0, 3)):
            with self.subTest(span=span), self.assertRaises(ValueError):
                with ablate_mlp(self.model, span):
                    self.fail("An invalid span reached the forward pass")
            self.assertEqual(self.counts(), [0, 0, 0])

    def test_cleanup_on_error_preserves_existing_hooks(self):
        handle = self.layers[0].mlp.register_forward_hook(lambda *args: None)
        self.addCleanup(handle.remove)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            with ablate_mlp(self.model, LayerSpan(0, 2)):
                self.assertEqual(self.counts(), [2, 1, 1])
                raise RuntimeError("simulated failure")
        self.assertEqual(self.counts(), [1, 0, 0])

    def test_cleanup_on_partial_registration_failure(self):
        with patch.object(self.layers[1].mlp, "register_forward_hook", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                with ablate_mlp(self.model, LayerSpan(0, 2)):
                    self.fail("Registration should have failed")
        self.assertEqual(self.counts(), [0, 0, 0])

    def test_two_views_and_restoration(self):
        pair = compare(self.model, self.ids, self.mask, LayerSpan(0, 0))
        self.assertEqual(pair.delta_real.shape, (1, 32))
        self.assertFalse(torch.equal(pair.strong.logits, pair.weak.logits))
        self.assertEqual(self.counts(), [0, 0, 0])
        restored = next_token(self.model, self.ids, self.mask)
        torch.testing.assert_close(restored.logits, pair.strong.logits)
        strong_probs = pair.strong.logits.softmax(-1)
        weak_probs = pair.weak.logits.softmax(-1)
        expected = strong_probs.log() - weak_probs.log()
        torch.testing.assert_close(pair.delta_real, expected)


class AttributionTests(unittest.TestCase):
    def test_known_log_ratios_and_shape_guard(self):
        strong = torch.tensor([[0.6, 0.2, 0.2]])
        weak = torch.tensor([[0.3, 0.5, 0.2]])
        delta = real_attribution(strong.log(), weak.log())
        torch.testing.assert_close(delta, torch.tensor([[math.log(2), math.log(0.4), 0.0]]))
        with self.assertRaises(ValueError):
            real_attribution(strong, weak[:, :1])

    def test_candidate_ids_aligned_across_views(self):
        ids = torch.tensor([[1, 2], [3, 4]])
        pair = compare(tiny_model(), ids, torch.ones_like(ids), LayerSpan(1, 2))
        tokens, delta = pair.top_candidates(3)
        self.assertEqual(delta.shape, (2, 3))
        for row in range(2):
            ranked_ids = pair.strong.logits[row].argsort(descending=True)
            self.assertEqual(tokens[row].tolist(), ranked_ids[:3].tolist())
            for column, token in enumerate(tokens[row]):
                self.assertAlmostEqual(
                    delta[row, column].item(), pair.delta_real[row, token].item()
                )

    def test_teacher_forcing_matches_full_sequence(self):
        model = tiny_model()
        sequence = torch.tensor([[1, 2, 3, 4]])
        span = LayerSpan(1, 2)
        # Independent check: a causal forward at positions 1 and 2 predicts IDs 3 and 4.
        with torch.no_grad():
            strong = model(sequence).logits.log_softmax(-1)
            with ablate_mlp(model, span):
                weak = model(sequence).logits.log_softmax(-1)
        differences = strong - weak
        answer_scores = differences[0, [1, 2], [3, 4]]
        expected = answer_scores.mean()
        actual = answer_score(model, sequence[0, :2], sequence[0, 2:], span)
        self.assertAlmostEqual(actual, expected.item(), places=5)

    def test_windows_and_depth_policy(self):
        expected = [
            LayerSpan(8, 14),
            LayerSpan(12, 18),
            LayerSpan(16, 22),
            LayerSpan(20, 26),
            LayerSpan(24, 30),
        ]
        self.assertEqual(candidate_spans(32), expected)
        self.assertEqual(candidate_spans(28), candidate_spans(32)[:-1])
        self.assertEqual(candidate_spans(14), [])
        self.assertEqual(list(LayerSpan(12, 18).indices(28)), list(range(12, 19)))

    def test_search_with_real_forward_passes(self):
        model = tiny_model(depth=19)
        prefix = torch.tensor([[1, 2]])
        best, means = select_span(model, [(prefix[0], torch.tensor([3]))])
        self.assertEqual(list(means), [LayerSpan(8, 14), LayerSpan(12, 18)])
        for span, score in means.items():
            pair = compare(model, prefix, torch.ones_like(prefix), span)
            self.assertAlmostEqual(score, pair.delta_real[0, 3].item())
        self.assertEqual(means[best], max(means.values()))

    def test_best_window_by_mean_over_samples(self):
        model = tiny_model(depth=19)
        with patch("reimplementation.ablation.answer_score", side_effect=[2.0, 1.0, -2.0, 0.5]):
            best, means = select_span(model, [(torch.tensor([1]), torch.tensor([2]))] * 2)
        self.assertEqual(means, {LayerSpan(8, 14): 0.0, LayerSpan(12, 18): 0.75})
        self.assertEqual(best, LayerSpan(12, 18))
