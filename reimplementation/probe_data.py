"""Build supervised Probe examples from the original and MLP-ablated model."""

from dataclasses import dataclass

import torch

from .ablation import Comparison, ablate_mlp, real_attribution
from .inference import next_token
from .probe import candidate_features


@dataclass(frozen=True)
class ProbeBatch:
    """Column j in each row refers to the same candidate in all three tensors."""

    token_ids: torch.Tensor  # [B,K]
    features: torch.Tensor   # [B,K,2D]
    targets: torch.Tensor    # [B,K]


@torch.no_grad()
def forward_with_hidden(model, input_ids, attention_mask, span):
    """Run one original forward and capture the selected block's last position."""
    layers = model.model.layers
    span.indices(len(layers))
    last_block = layers[span.end]
    hidden = None
    # 定义 Forward Hook
    def capture_hidden(module, inputs, output):
        # The block output precedes the next block (or the final model norm).
        nonlocal hidden
        if isinstance(output, tuple):
            output = output[0]
        hidden = output[:, -1, :].detach().clone()  # [B,T,D] -> [B,D]
    # 执行原始模型的 Forward Pass
    handle = last_block.register_forward_hook(capture_hidden)
    try:
        strong = next_token(model, input_ids, attention_mask)
    finally:
        handle.remove()
    if hidden is None:
        raise RuntimeError("The selected Transformer block did not produce a hidden state")
    return strong, hidden


@torch.no_grad()
def collect_step(model, input_ids, attention_mask, span, k=10):
    """Appendix C: measure the top-K candidates before appending the next token."""
    strong, hidden = forward_with_hidden(model, input_ids, attention_mask, span)
    # 执行消融模型的 Forward Pass
    with ablate_mlp(model, span):
        weak = next_token(model, input_ids, attention_mask)

    # Task 02 computes Eq. (2) and uses the strong ranking for both views.
    delta_real = real_attribution(strong.log_probs, weak.log_probs)
    comparison = Comparison(strong, weak, delta_real)
    token_ids, targets = comparison.top_candidates(k)
    features = candidate_features(model, hidden, token_ids)
    return ProbeBatch(token_ids, features, targets)


def collect_greedy(model, input_ids, attention_mask, span, max_steps, eos_id, k=10):
    """Collect one prompt's steps, extending both views with the strong top-1 ID."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Use one prompt [1,T] for greedy collection")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    steps = []
    for _ in range(max_steps):
        batch = collect_step(model, input_ids, attention_mask, span, k)
        steps.append(batch)
        next_id = batch.token_ids[:, :1].to(input_ids.device)
        if next_id.item() == eos_id:
            break
        input_ids = torch.cat((input_ids, next_id), dim=1)
        next_mask = torch.ones_like(attention_mask[:, :1])
        attention_mask = torch.cat((attention_mask, next_mask), dim=1)
    return steps
