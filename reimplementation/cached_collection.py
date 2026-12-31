"""Paper Appendix C. Generate one greedy trajectory with two independent KV caches."""

import torch

from .ablation import ablate_mlp, real_attribution
from .inference import tokenize
from .probe import candidate_features


@torch.inference_mode()
def collect_cached_prompt(model, tokenizer, prompt, span, settings):
    if model.training:
        raise ValueError("Collection requires model.eval()")
    device = model.get_input_embeddings().weight.device
    encoded = tokenize(tokenizer, [prompt])
    current_ids = encoded["input_ids"].to(device)
    if not encoded["attention_mask"].all():
        raise ValueError("Expected one unpadded prompt")

    strong_cache = None
    weak_cache = None
    features = []
    token_ids = []
    targets = []
    hidden = None

    def capture_hidden(module, inputs, output):
        nonlocal hidden
        if isinstance(output, tuple):
            output = output[0]
        hidden = output[:, -1, :].detach().clone()

    block = model.model.layers[span.end]
    for step in range(1, settings["max_steps"] + 1):
        # Only the original view supplies the context feature.
        hidden = None
        handle = block.register_forward_hook(capture_hidden)
        try:
            strong = model(
                current_ids,
                past_key_values=strong_cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
        finally:
            handle.remove()
        strong_cache = strong.past_key_values
        strong_logits = strong.logits[:, -1, :].float()
        strong_log_probs = torch.log_softmax(strong_logits, dim=-1)

        # Both views consume exactly the same greedy token, including on prefill.
        with ablate_mlp(model, span):
            weak = model(
                current_ids,
                past_key_values=weak_cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
        weak_cache = weak.past_key_values
        if (
            hidden is None
            or strong_cache is None
            or weak_cache is None
            or weak_cache is strong_cache
        ):
            raise RuntimeError("Missing hidden state or independent KV caches")
        weak_logits = weak.logits[:, -1, :].float()
        weak_log_probs = torch.log_softmax(weak_logits, dim=-1)
        signals = real_attribution(strong_log_probs, weak_log_probs)

        # The official collector ranks the original logits before gathering both labels.
        candidates = strong_logits.topk(settings["top_k"], dim=-1).indices
        labels = signals.gather(1, candidates)
        inputs = candidate_features(model, hidden, candidates)
        token_ids.append(candidates[0].cpu())
        features.append(inputs[0].cpu())
        targets.append(labels[0].cpu())
        current_ids = candidates[:, :1]
        if step >= settings["min_steps"] and current_ids.item() == tokenizer.eos_token_id:
            break
    return torch.cat(features), torch.cat(token_ids), torch.cat(targets)
