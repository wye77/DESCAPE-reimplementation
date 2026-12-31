"""CPU-only tests for the independent decoder; run with unittest."""

import math
import unittest

from reimplementation.beam_search import (
    Beam,
    best_beam,
    beam_step,
    decode,
    expand_beam,
    select_beams,
    select_candidates,
)
from reimplementation.scoring import (
    DecoderConfig,
    factual_bonus,
    normalized_score,
    risk_penalty,
    token_score,
)


class ScoringTests(unittest.TestCase):
    def test_defaults(self):
        config = DecoderConfig()
        self.assertEqual((config.beam_width, config.candidates_per_beam), (5, 12))
        self.assertEqual(
            (config.alpha, config.gamma, config.tau, config.tau_fact, config.length_penalty),
            (0.5, 0.3, 3.0, 0.5, 0.6),
        )

    def test_threshold_boundaries(self):
        cases = [
            (-2.0, 0, 0),
            (0.499999, 0, 0),
            (0.5, 0, 0.3),
            (2.999999, 0, 0.3),
            (3.0, 0, 0),
            (3.000001, 0.0000005, 0),
            (5.0, 1.0, 0),
        ]
        for signal, penalty, bonus in cases:
            with self.subTest(signal=signal):
                self.assertAlmostEqual(risk_penalty(signal), penalty)
                self.assertAlmostEqual(factual_bonus(signal), bonus)
                self.assertAlmostEqual(token_score(-1.0, signal), -1.0 - penalty + bonus)

    def test_bonus_can_change_winner(self):
        self.assertGreater(token_score(math.log(0.4), 1.0), token_score(math.log(0.6), 5.0))

    def test_zero_weights_restore_log_probability(self):
        config = DecoderConfig(alpha=0, gamma=0)
        for signal in (0.0, 1.0, 5.0):
            self.assertEqual(token_score(-0.7, signal, config), -0.7)

    def test_invalid_score_inputs(self):
        for log_p, signal in ((0.2, 1.0), (float("nan"), 1.0), (-1.0, float("inf"))):
            with self.subTest(log_p=log_p, signal=signal):
                with self.assertRaises(ValueError):
                    token_score(log_p, signal)

    def test_length_normalization(self):
        self.assertAlmostEqual(normalized_score(-2.0, 4), -2.0 / (9 / 6) ** 0.6)
        self.assertEqual(normalized_score(-2.0, 4, DecoderConfig(length_penalty=0)), -2.0)


class BeamTests(unittest.TestCase):
    def test_top_k_uses_probability_before_signal(self):
        log_probs = {1: math.log(0.5), 2: math.log(0.3), 3: math.log(0.2)}
        signals = {1: 9.0, 2: 9.0, 3: 1.0}
        children = expand_beam(Beam(), log_probs, signals, 99, DecoderConfig(candidates_per_beam=2))
        self.assertEqual([beam.tokens for beam in children], [(1,), (2,)])

    def test_top_k_excludes_blocked_and_impossible_tokens(self):
        self.assertEqual(select_candidates({0: -0.1, 1: -0.3, 2: -math.inf}, 12, (0,)), [1])

    def test_global_selection_includes_parent_score(self):
        def provider(tokens):
            return ({7: math.log(0.6), 8: math.log(0.4)}, {7: 0.0, 8: 1.0})

        result = beam_step(
            [Beam((1,), -0.1), Beam((2,), -2.0)], provider, 99, DecoderConfig(beam_width=2)
        )
        self.assertEqual([beam.tokens for beam in result], [(1, 7), (1, 8)])
        self.assertAlmostEqual(result[1].score, -0.1 + math.log(0.4) + 0.3)

    def test_default_width_and_candidate_count(self):
        def provider(tokens):
            log_probs = {}
            signals = {}
            for token in range(20):
                log_probs[token] = math.log(1 / 20)
                signals[token] = 0.0
            return log_probs, signals

        log_probs, signals = provider(())
        children = expand_beam(Beam(), log_probs, signals, 99)
        self.assertEqual(len(children), 12)
        selected = beam_step([Beam()], provider, 99)
        self.assertEqual([beam.tokens for beam in selected], [(0,), (1,), (2,), (3,), (4,)])

    def test_dedup_keeps_best_and_refills_from_full_pool(self):
        duplicates = []
        for index in range(12):
            duplicates.append(Beam((1,), -index / 10))
        others = [Beam((2,), -3.0), Beam((3,), -4.0)]
        selected = select_beams(duplicates + others, 3)
        self.assertEqual(selected, [duplicates[0], *others])
        self.assertEqual(select_beams(duplicates, 5), [duplicates[0]])

    def test_eos_minimum_length_and_single_append(self):
        log_probs = {0: math.log(0.8), 1: math.log(0.2)}
        signals = {0: 0.0, 1: 0.0}
        children = expand_beam(Beam(), log_probs, signals, 0, min_length=2)
        self.assertEqual([beam.tokens for beam in children], [(1,)])
        finished = expand_beam(children[0], log_probs, signals, 0, min_length=2)[0]
        self.assertTrue(finished.finished)
        self.assertEqual(finished.tokens, (1, 0))
        self.assertEqual(expand_beam(finished, {}, {}, 0), [finished])

    def test_finished_beam_does_not_call_provider(self):
        finished = Beam((1, 0), -0.7, True)

        def provider(tokens):
            self.fail("Finished beam should never request a distribution")

        self.assertEqual(beam_step([finished], provider, 0), [finished])

    def test_final_length_normalization_can_change_winner(self):
        short = Beam((0,), -1.0, True)
        long = Beam((1, 2, 3, 0), -1.1, True)
        self.assertEqual(select_beams([short, long], 1), [short])
        self.assertEqual(best_beam([short, long]), long)

    def test_decode_stops_at_eos(self):
        calls = []

        def provider(tokens):
            calls.append(tokens)
            return ({0: 0.0}, {0: 0.0})

        self.assertEqual(decode(provider, 0, 5), Beam((0,), 0.0, True))
        self.assertEqual(calls, [()])

    def test_decode_stops_at_length_cap(self):
        def provider(tokens):
            return ({1: 0.0}, {1: 0.0})

        self.assertEqual(decode(provider, 0, 3), Beam((1, 1, 1), 0.0, False))

    def test_completed_beam_survives_pruning_for_final_comparison(self):
        def provider(tokens):
            if not tokens:
                return ({0: math.log(0.4), 1: math.log(0.6)}, {0: 0.0, 1: 0.0})
            if len(tokens) == 1:
                return ({2: math.log(0.5), 3: math.log(0.5)}, {2: 1.0, 3: 1.0})
            return ({4: math.log(0.5), 5: math.log(0.5)}, {4: 5.0, 5: 5.0})

        result = decode(provider, 0, 3, DecoderConfig(beam_width=2))
        self.assertEqual(result.tokens, (0,))
        self.assertAlmostEqual(result.score, math.log(0.4))

    def test_end_to_end_signal_changes_path(self):
        def provider(tokens):
            if not tokens:
                return ({1: math.log(0.6), 2: math.log(0.4)}, {1: 5.0, 2: 1.0})
            return ({0: 0.0}, {0: 0.0})

        result = decode(provider, 0, 2)
        self.assertEqual(result.tokens, (2, 0))
        self.assertTrue(result.finished)
        self.assertAlmostEqual(result.score, math.log(0.4) + 0.3)


if __name__ == "__main__":
    unittest.main()
