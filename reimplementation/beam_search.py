"""Reference beam search on supplied log probabilities and probe signals.

No model, tokenizer, tensor library, or GPU is needed. A caller supplies the
next-token distribution and attribution estimates for each active prefix.
"""

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Tuple

from .scoring import DecoderConfig, normalized_score, token_score


@dataclass(frozen=True)
class Beam:
    """One generated token sequence and its unnormalized cumulative score."""

    tokens: Tuple[int, ...] = ()
    score: float = 0.0
    finished: bool = False


# Given generated token IDs, return {token_id: log_p}, {token_id: signal}.
TokenProvider = Callable[[Tuple[int, ...]], Tuple[Mapping[int, float], Mapping[int, float]]]

# 模型的词表中挑选概率最高的 K 个候选 Token
def select_candidates(log_probs, k, blocked_tokens=()):
    """Choose up to K eligible tokens using model probability BEFORE rescoring."""
    if k < 1:
        raise ValueError("K must be positive")
    for log_probability in log_probs.values():
        if math.isnan(log_probability) or log_probability > 0:
            raise ValueError("Expected natural log probabilities <= 0")
    blocked = set(blocked_tokens)
    eligible = []
    for token, log_probability in log_probs.items():
        if token in blocked or log_probability == -math.inf:
            continue
        eligible.append(token)
    # Token ID breaks equal-probability ties deterministically.
    def ranking_key(token):
        return -log_probs[token], token

    ranked = sorted(eligible, key=ranking_key)
    return ranked[:k]


def expand_beam(beam, log_probs, signals, eos_id, config=DecoderConfig(), min_length=1):
    """Extend a prefix with its top-K candidates and accumulate Eq. (7)."""
    if min_length < 0:
        raise ValueError("min_length cannot be negative")
    if beam.finished:
        return [beam]
    # Some chat models have several valid end-of-turn or end-of-text IDs.
    if isinstance(eos_id, int):
        stop_ids = (eos_id,)
    else:
        stop_ids = tuple(eos_id)
    blocked = ()
    if len(beam.tokens) + 1 < min_length:
        blocked = stop_ids
    candidates = select_candidates(log_probs, config.candidates_per_beam, blocked)
    children = []
    for token in candidates:
        increment = token_score(log_probs[token], signals[token], config)  # 应用equation 7
        tokens = beam.tokens + (token,)
        score = beam.score + increment
        finished = token in stop_ids
        children.append(Beam(tokens, score, finished))
    return children


def select_beams(candidates, width):
    """Globally rank extensions by cumulative score and retain unique sequences."""
    if width < 1:
        raise ValueError("Beam width must be positive")
    def ranking_key(beam):
        return -beam.score, beam.tokens

    ranked = sorted(candidates, key=ranking_key)
    selected = []
    seen = set()
    for beam in ranked:
        if beam.tokens in seen:
            continue
        selected.append(beam)
        seen.add(beam.tokens)
        if len(selected) == width:
            break
    return selected


def beam_step(beams, provider, eos_id, config=DecoderConfig(), min_length=1):
    """Expand active beams, carry EOS beams unchanged, and keep global top B."""
    candidates = []
    for beam in beams:
        if beam.finished:
            candidates.append(beam)
        else:
            log_probs, signals = provider(beam.tokens)
            children = expand_beam(beam, log_probs, signals, eos_id, config, min_length)
            candidates.extend(children)
    return select_beams(candidates, config.beam_width)


def best_beam(beams, config=DecoderConfig()):
    """Select a final sequence by length-normalized score (Eq. 10 variant)."""
    if not beams:
        raise ValueError("No beams available for final selection")
    def ranking_key(beam):
        length = len(beam.tokens)
        score = normalized_score(beam.score, length, config)
        return -score, beam.tokens

    return min(beams, key=ranking_key)


def decode(provider, eos_id, max_length, config=DecoderConfig(), min_length=1):
    """Run the search from an empty generated prefix, retaining completed beams.

    Stop when every surviving beam has reached EOS or the length cap is reached.
    Previously selected completed beams remain eligible for the final comparison.
    """
    if max_length < 1 or not 0 <= min_length <= max_length:
        raise ValueError("Require 0 <= min_length <= max_length and max_length >= 1")
    beams = [Beam()]
    completed = {}
    for _ in range(max_length):
        beams = beam_step(beams, provider, eos_id, config, min_length)
        if not beams:
            break
        for beam in beams:
            if beam.finished:
                previous = completed.get(beam.tokens)
                if previous is None or beam.score > previous.score:
                    completed[beam.tokens] = beam
        if all(beam.finished for beam in beams):  # 检查是否所有幸存已经完成生成（到达EOS)
            break
    final_candidates = list(completed.values())
    for beam in beams:
        if not beam.finished:
            final_candidates.append(beam)
    return best_beam(final_candidates, config)
