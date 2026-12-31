"""DESCAPE §3.2: paired forward passes and measured attribution."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from .inference import NextToken, next_token

# 定义消融的层区间
# Sliding Window（滑动窗口）：
# - Window size = 7
# - Stride = 4
# - Starting layer = 8


@dataclass(frozen=True)
class LayerSpan:
    """Zero-based Transformer block indices, inclusive at both ends."""

    start: int
    end: int

    def indices(self, depth):
        """Reject incomplete windows before installing any hooks."""
        if not 0 <= self.start <= self.end < depth:
            raise ValueError(f"Invalid inclusive span {self} for {depth} layers")
        return range(self.start, self.end + 1)


def candidate_spans(depth):
    """Appendix A.2: start at 8, advance by 4, keep full seven-layer windows."""
    windows = []
    for start in range(8, depth - 6, 4):
        end = start + 6
        windows.append(LayerSpan(start, end))
    return windows


def _zero_mlp(module, inputs, output):
    """Replace only the MLP contribution, preserving any auxiliary outputs."""
    if isinstance(output, tuple):
        zero_output = torch.zeros_like(output[0])
        return (zero_output, *output[1:])
    return torch.zeros_like(output)


@contextmanager
def ablate_mlp(model, span):
    """Temporarily zero each selected MLP at every sequence position."""
    # 模型的所有 Transformer Blocks
    layers = model.model.layers
    with ExitStack() as cleanup:
        for index in span.indices(len(layers)):
            mlp = layers[index].mlp
            handle = mlp.register_forward_hook(_zero_mlp)
            cleanup.callback(handle.remove)
        yield


def real_attribution(strong_log_probs, weak_log_probs):
    """Eq. (2): compare identical token IDs under the same prefix."""
    if strong_log_probs.ndim != 2 or strong_log_probs.shape != weak_log_probs.shape:
        raise ValueError("Expected matching log probabilities [B, V]")
    return strong_log_probs - weak_log_probs


@dataclass(frozen=True)
class Comparison:
    """Full-vocabulary measurements from two forwards, independent of a Probe."""

    strong: NextToken
    weak: NextToken
    delta_real: torch.Tensor

    def top_candidates(self, k=10):
        """Return original-model top-K IDs and their aligned Eq. (2) values [B,K]."""
        if not 1 <= k <= self.delta_real.shape[1]:
            raise ValueError("K must lie between 1 and the vocabulary size")
        candidates = self.strong.log_probs.topk(k, dim=-1)
        token_ids = candidates.indices
        signals = self.delta_real.gather(dim=1, index=token_ids)
        return token_ids, signals


def compare(model, input_ids, attention_mask, span):
    """Evaluate the same prefix twice, activating hooks only in the weak view."""
    strong = next_token(model, input_ids, attention_mask)
    with ablate_mlp(model, span):
        weak = next_token(model, input_ids, attention_mask)
    delta = real_attribution(strong.log_probs, weak.log_probs)
    return Comparison(strong, weak, delta)


def answer_score(model, prompt_ids, answer_ids, span):
    """Eq. (1): average log-probability drops over one unpadded gold answer."""
    if (
        prompt_ids.ndim != 1
        or answer_ids.ndim != 1
        or not prompt_ids.numel()
        or not answer_ids.numel()
    ):
        raise ValueError("Expected nonempty 1-D prompt and answer token IDs")
    sequence = torch.cat((prompt_ids, answer_ids))
    scores = []
    for position in range(len(prompt_ids), len(sequence)):
        # Teacher forcing: both views see only the preceding gold answer tokens.
        prefix = sequence[:position].unsqueeze(0)
        attention_mask = torch.ones_like(prefix)
        pair = compare(model, prefix, attention_mask, span)
        target = sequence[position].item()
        target_signal = pair.delta_real[0, target].item()
        scores.append(target_signal)
    return sum(scores) / len(scores)


def select_span(model, examples):
    """Appendix A: compare means over already filtered (prompt, answer) pairs."""
    windows = candidate_spans(len(model.model.layers))
    if not windows:
        raise ValueError("No complete search window fits this model")
    totals = dict.fromkeys(windows, 0.0)
    count = 0
    for prompt, answer in examples:
        for window in windows:
            totals[window] += answer_score(model, prompt, answer, window)
        count += 1
    if not count:
        raise ValueError("Supply at least one correctly answered example")
    means = {}
    for window, total in totals.items():
        means[window] = total / count
    best_window = max(means, key=means.get)
    return best_window, means
