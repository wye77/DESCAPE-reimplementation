"""Task 05: CPU decoding from local random Qwen2 weights and synthetic Probe heads."""

from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from .generate import main
from .generation import Decoder, top_candidates
from .probe import Probe
from .scoring import DecoderConfig
from .test_ablation import tiny_model
from .test_pipeline import local_tokenizer
from .probe_dataset import collect_dataset
from .train_probe import parse_args, train


class GenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.path = self.folder / "best.pt"
        self.model = tiny_model()
        self.tokenizer = local_tokenizer()
        self.probe = Probe(16).eval()
        self.checkpoint = {
            "hidden_size": 16,
            "span": [0, 1],
            "config": {"dropout": 0.1},
            "probe_state": self.probe.state_dict(),
        }
        torch.save(self.checkpoint, self.path)
        self.decoder = Decoder(self.model, self.tokenizer, self.path)
        self.ids = torch.tensor([[2, 3]])

    def test_checkpoint_eval_and_matching_parameters(self):
        self.assertEqual(self.decoder.span.end, 1)
        self.assertFalse(self.decoder.probe.training)
        self.assertEqual(self.decoder.device.type, "cpu")
        for expected, actual in zip(self.probe.parameters(), self.decoder.probe.parameters()):
            torch.testing.assert_close(expected, actual)
            self.assertEqual(actual.dtype, torch.float32)

    def test_released_concatenation_format(self):
        released = {
            "config": {
                "input_dim": 32,
                "hidden_dim": 16,
                "probe_layer": 1,
                "factual_layers": [0, 1],
            },
            "head_state_dict": {},
        }
        mapping = {"first": "net.0", "second": "net.3", "output": "net.6"}
        for key, tensor in self.probe.state_dict().items():
            layer, field = key.split(".")
            released["head_state_dict"][mapping[layer] + "." + field] = tensor
        torch.save(released, self.path)
        decoder = Decoder(self.model, self.tokenizer, self.path)
        self.assertEqual(decoder.span, self.decoder.span)
        features = torch.randn(1, 4, 32)
        torch.testing.assert_close(decoder.probe(features), self.probe(features))

    def test_reject_invalid_span_width_and_checkpoint(self):
        for span in ([0, 3], [2, 1], [-1, 1], [1], [0, 1.5]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                torch.save(dict(self.checkpoint, span=span), self.path)
                Decoder(self.model, self.tokenizer, self.path)
        for field, invalid in (("hidden_size", 17), ("probe_state", {}), ("config", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                torch.save(dict(self.checkpoint, **{field: invalid}), self.path)
                Decoder(self.model, self.tokenizer, self.path)
        with torch.no_grad():
            self.probe.output.bias.fill_(math.nan)
        torch.save(self.checkpoint, self.path)
        with self.assertRaises(ValueError):
            Decoder(self.model, self.tokenizer, self.path)

    def test_mixed_model_dtype_is_rejected(self):
        self.model.model.layers[0].mlp.double()
        with self.assertRaisesRegex(ValueError, "dtype"):
            Decoder(self.model, self.tokenizer, self.path)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            Decoder(self.model, self.tokenizer).generate("a")
        with self.assertRaises(ValueError):
            self.decoder.generate("a", method="sample")
        with self.assertRaises(ValueError):
            self.decoder.generate("a", min_length=4, max_length=2)
        with self.assertRaises(ValueError):
            self.decoder.generate("a", max_length=0)
        with self.assertRaises(ValueError):
            self.decoder.candidates(self.ids.expand(2, 2), 2, True)

    def test_features_and_predictions_match_independent_model_forward(self):
        with torch.no_grad():
            reference = self.model(self.ids, output_hidden_states=True, use_cache=False)
            # Qwen hidden_states[2] is the input to block 2, i.e. block 1's output.
            hidden = reference.hidden_states[2][0, -1, :]
            logits = reference.logits[0, -1, :].float()
            log_probs = logits.log_softmax(-1)
            ranked = log_probs[: len(self.tokenizer)].argsort(descending=True)
            expected_ids = ranked[:4].tolist()
            embedding_table = self.model.get_input_embeddings().weight
            rows = []
            for token in expected_ids:
                rows.append(torch.cat((hidden, embedding_table[token])))
            expected_features = torch.stack(rows).unsqueeze(0)
            expected_signals = self.probe(expected_features)

        with patch.object(self.decoder.probe, "forward", wraps=self.decoder.probe.forward) as call:
            probabilities, signals = self.decoder.candidates(self.ids, 4, True)
        self.assertEqual(call.call_count, 1)
        features = call.call_args.args[0]
        self.assertEqual(features.shape, (1, 4, 32))
        torch.testing.assert_close(features, expected_features)
        self.assertEqual(list(probabilities), expected_ids)
        self.assertEqual(list(signals), expected_ids)
        for index, token in enumerate(expected_ids):
            self.assertAlmostEqual(probabilities[token], log_probs[token].item())
            self.assertAlmostEqual(signals[token], expected_signals[0, index].item(), places=6)

    def test_hook_cleanup_on_success_and_forward_failure(self):
        block = self.model.model.layers[1]
        before = len(block._forward_hooks)
        self.decoder.candidates(self.ids, 2, True)
        self.assertEqual(len(block._forward_hooks), before)
        with patch.object(self.model, "forward", side_effect=RuntimeError("simulated")):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                self.decoder.candidates(self.ids, 2, True)
        self.assertEqual(len(block._forward_hooks), before)

    def test_one_forward_per_active_prefix_without_ablation(self):
        initial_hooks = []
        for layer in self.model.model.layers:
            initial_hooks.append(len(layer.mlp._forward_hooks))
        prefixes = []

        def check_forward(module, inputs, kwargs):
            prefixes.append(kwargs["input_ids"][0].tolist())
            for index, layer in enumerate(self.model.model.layers):
                self.assertEqual(len(layer.mlp._forward_hooks), initial_hooks[index])

        handle = self.model.register_forward_pre_hook(check_forward, with_kwargs=True)
        self.addCleanup(handle.remove)
        config = DecoderConfig(beam_width=2, candidates_per_beam=3)
        with patch("reimplementation.probe_data.ablate_mlp", side_effect=AssertionError):
            result = self.decoder.generate("a b", config=config, min_length=3, max_length=3)
        self.assertEqual(len(result.token_ids), 3)
        self.assertEqual(len(prefixes), 1 + 2 + 2)
        self.assertEqual(prefixes[0], [2, 3])
        self.assertEqual(len(set(map(tuple, prefixes))), 5)
        for prefix in prefixes:
            self.assertEqual(prefix[:2], [2, 3])
            self.assertNotIn(1, prefix[2:])

    def test_ties_and_blocked_ids_before_top_k(self):
        log_probs = torch.tensor([[-0.1, -0.2, -0.2, -0.2, -math.inf]])
        ids, values = top_candidates(log_probs, 2, (0,))
        self.assertEqual(ids.tolist(), [[1, 2]])
        torch.testing.assert_close(values, log_probs[:, 1:3])
        with self.assertRaises(ValueError):
            top_candidates(log_probs, 2, (0, 1, 2, 3))

    def test_baselines_skip_probe(self):
        with patch.object(self.decoder.probe, "forward", side_effect=AssertionError):
            for method in ("greedy", "beam"):
                result = self.decoder.generate("a", method=method, max_length=2)
                self.assertTrue(math.isfinite(result.score))

    def test_zero_weights_match_beam_with_probe_still_executed(self):
        config = DecoderConfig(beam_width=3, candidates_per_beam=4, alpha=0, gamma=0)
        baseline = self.decoder.generate(
            "a b", method="beam", config=config, min_length=3, max_length=4
        )
        with patch.object(self.decoder.probe, "forward", wraps=self.decoder.probe.forward) as call:
            guided = self.decoder.generate("a b", config=config, min_length=3, max_length=4)
        self.assertGreater(call.call_count, 1)
        self.assertEqual(guided.token_ids, baseline.token_ids)
        self.assertEqual(guided.text, baseline.text)
        self.assertEqual(guided.finished, baseline.finished)
        self.assertEqual(guided.score, baseline.score)
        self.assertEqual(guided.normalized_score, baseline.normalized_score)

    def test_risk_and_bonus_change_the_decision(self):
        # Keep real Transformer forwards. Control just the output distribution and
        # the one embedding coordinate read by this deliberately simple Probe.
        def fixed_logits(module, inputs, output):
            logits = torch.full_like(output, -math.inf)
            logits[..., 2] = math.log(0.6)
            logits[..., 3] = math.log(0.4)
            return logits

        handle = self.model.get_output_embeddings().register_forward_hook(fixed_logits)
        self.addCleanup(handle.remove)
        probe = self.decoder.probe
        with torch.no_grad():
            for parameter in probe.parameters():
                parameter.zero_()
            probe.first.weight[0, 16] = 1
            probe.second.weight[0, 0] = 1
            probe.output.weight[0, 0] = 1
            embeddings = self.model.get_input_embeddings().weight
            embeddings[2, 0] = 5.0
            embeddings[3, 0] = 1.0

        probabilities, signals = self.decoder.candidates(self.ids, 2, True)
        self.assertGreater(signals[2], 3.0)
        self.assertTrue(0.5 <= signals[3] < 3.0)
        self.assertAlmostEqual(probabilities[2], math.log(0.6), places=6)
        self.assertAlmostEqual(probabilities[3], math.log(0.4), places=6)
        config = DecoderConfig(beam_width=2, candidates_per_beam=2)
        baseline = self.decoder.generate("a", "beam", config, max_length=1)
        guided = self.decoder.generate("a", "descape", config, max_length=1)
        self.assertEqual(baseline.token_ids, [2])
        self.assertEqual(guided.token_ids, [3])
        self.assertEqual(guided.text, "b")
        self.assertAlmostEqual(guided.score, math.log(0.4) + 0.3, places=6)
        risk_only = DecoderConfig(beam_width=1, candidates_per_beam=2, alpha=0.1, gamma=0)
        winner = self.decoder.generate("a", config=risk_only, max_length=1)
        self.assertEqual(winner.token_ids, [2])
        penalty = 0.1 * (signals[2] - 3.0)
        self.assertAlmostEqual(winner.score, math.log(0.6) - penalty, places=6)

    def test_minimum_length_multiple_stop_ids_and_text(self):
        self.model.generation_config.eos_token_id = [1, 5]
        decoder = Decoder(self.model, self.tokenizer, self.path)

        def force_eos(module, inputs, output):
            logits = torch.full_like(output, -math.inf)
            logits[..., 5] = math.log(0.6)
            logits[..., 1] = math.log(0.3)
            logits[..., 3] = math.log(0.1)
            return logits

        handle = self.model.get_output_embeddings().register_forward_hook(force_eos)
        self.addCleanup(handle.remove)
        config = DecoderConfig(beam_width=1, candidates_per_beam=1, alpha=0, gamma=0)
        for method in ("greedy", "beam", "descape"):
            result = decoder.generate("a", method, config, min_length=2, max_length=4)
            self.assertEqual(result.token_ids, [3, 5])
            self.assertTrue(result.finished)
            expected = math.log(0.1) + math.log(0.6)
            self.assertAlmostEqual(result.score, expected, places=6)
            self.assertAlmostEqual(result.normalized_score, expected / (7 / 6) ** 0.6, places=6)

    def test_global_beam_search_over_multiple_prefixes(self):
        # Greedy takes a (0.6). Beam keeps b (0.4) whose continuation wins.
        def scripted_logits(module, inputs, output):
            logits = torch.full_like(output.logits, -math.inf)
            prefix = inputs[0][0].tolist()
            if prefix == [4]:
                distribution = {2: 0.6, 3: 0.4}
            elif prefix == [4, 2]:
                distribution = {1: 0.45, 4: 0.55}
            elif prefix == [4, 3]:
                distribution = {1: 1.0}
            else:
                self.fail(f"Unexpected prefix: {prefix}")
            for token, probability in distribution.items():
                logits[..., token] = math.log(probability)
            output.logits = logits
            return output

        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:

            def scripted_forward(*args, **kwargs):
                result = self.model.__class__.forward(self.model, *args, **kwargs)
                return scripted_logits(self.model, (kwargs["input_ids"],), result)

            forward.side_effect = scripted_forward
            config = DecoderConfig(beam_width=2, candidates_per_beam=2, alpha=0, gamma=0)
            greedy = self.decoder.generate("c", "greedy", config, max_length=2)
            guided = self.decoder.generate("c", "descape", config, max_length=2)
        self.assertEqual(greedy.token_ids, [2, 4])
        self.assertFalse(greedy.finished)
        self.assertEqual(guided.token_ids, [3, 1])
        self.assertEqual(guided.text, "b")
        self.assertAlmostEqual(guided.score, math.log(0.4), places=6)

    def test_actual_task04_best_checkpoint_decodes_all_three_methods(self):
        cache = self.folder / "examples"
        run = self.folder / "training"
        questions = [("a", "", 1), ("b", "", 1), ("c", "", 1)]
        settings = {"top_k": 3, "min_steps": 1, "max_steps": 2}
        collect_dataset(self.model, self.tokenizer, questions, self.decoder.span, cache, settings)
        args = parse_args(
            [
                "--dataset-path",
                str(cache),
                "--checkpoint-dir",
                str(run),
                "--device",
                "cpu",
                "--epochs",
                "2",
                "--batch-size",
                "4",
            ]
        )
        with redirect_stdout(io.StringIO()):
            train(args)
        decoder = Decoder(self.model, self.tokenizer, run / "best.pt")
        self.assertEqual(decoder.span, self.decoder.span)
        for method in ("greedy", "beam", "descape"):
            result = decoder.generate("a b", method=method, min_length=2, max_length=3)
            self.assertTrue(2 <= len(result.token_ids) <= 3)
            self.assertTrue(math.isfinite(result.normalized_score))

    def test_length_normalization_reverses_a_short_eos_win(self):
        # EOS now has probability 0.51, while b followed by EOS has probability 0.49.
        def force_lengths(module, inputs, output):
            logits = torch.full_like(output, -math.inf)
            if output.shape[1] == 1:
                logits[..., 1] = math.log(0.51)
                logits[..., 3] = math.log(0.49)
            else:
                logits[..., 1] = 0.0
            return logits

        handle = self.model.get_output_embeddings().register_forward_hook(force_lengths)
        self.addCleanup(handle.remove)
        raw = DecoderConfig(beam_width=2, candidates_per_beam=2, length_penalty=0)
        normalized = DecoderConfig(beam_width=2, candidates_per_beam=2)
        shorter = self.decoder.generate("a", "beam", raw, max_length=2)
        longer = self.decoder.generate("a", "beam", normalized, max_length=2)
        self.assertEqual(shorter.token_ids, [1])
        self.assertEqual(longer.token_ids, [3, 1])
        self.assertLess(longer.score, shorter.score)
        self.assertGreater(longer.normalized_score, shorter.normalized_score)

    def test_low_precision_llm_uses_float32_probe_inputs(self):
        decoder = Decoder(self.model.bfloat16(), self.tokenizer, self.path)
        with patch.object(decoder.probe, "forward", wraps=decoder.probe.forward) as call:
            log_probs, signals = decoder.candidates(self.ids, 2, True)
        features = call.call_args.args[0]
        self.assertEqual(features.device.type, "cpu")
        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(list(log_probs), list(signals))

    def test_local_checkpoint_cli_returns_json(self):
        folder = self.folder / "model"
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        output = io.StringIO()
        with redirect_stdout(output):
            main(
                [
                    "--model-path",
                    str(folder),
                    "--checkpoint",
                    str(self.path),
                    "--prompt",
                    "a",
                    "--max-new-tokens",
                    "2",
                    "--device",
                    "cpu",
                ]
            )
        response = json.loads(output.getvalue())
        self.assertEqual(response["method"], "descape")
        self.assertTrue(1 <= len(response["token_ids"]) <= 2)
        self.assertEqual(
            response["text"], self.tokenizer.decode(response["token_ids"], skip_special_tokens=True)
        )
        self.assertTrue(math.isfinite(response["normalized_score"]))
