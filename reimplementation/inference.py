"""Single-device causal LM inference on complete prefixes."""

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class NextToken:
    """Raw scores and natural log probabilities, each float32 [batch, vocab]."""

    logits: torch.Tensor
    log_probs: torch.Tensor


def load_model(model_path, device="cpu", dtype=torch.float32):
    """Read a local checkpoint or cached Hub ID, with downloads disabled."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
    )
    model = model.to(device)
    model.eval()
    return model, tokenizer


def tokenize(tokenizer, texts, *, chat=False):
    """Build left-padded input IDs and attention masks [batch, time] on CPU."""
    if not texts or isinstance(texts, str):
        raise ValueError("Pass a nonempty list of prompts")
    if tokenizer.padding_side != "left":
        raise ValueError("Use left padding so the final position contains a real token")
    if chat:
        # Chat templates already include their own control tokens.
        prompts = []
        for text in texts:
            messages = [{"role": "user", "content": text}]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(prompt)
        texts = prompts
    # 保证每一个样本的最后一个位置都是真实 Token，而不是 PAD
    encoded = tokenizer(
        texts,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
        add_special_tokens=not chat,
    )
    return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}


# Forward Pass
@torch.inference_mode()
def next_token(model, input_ids, attention_mask):
    """Predict at the last position, recomputing the full prefix without a KV cache."""
    if model.training:
        raise ValueError("Call model.eval() before comparing predictions")
    if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or not input_ids.numel():
        raise ValueError("Expected nonempty input_ids and attention_mask of shape [B, T]")
    if not attention_mask[:, -1].all():
        raise ValueError("Each row must end in an unmasked token")
    device = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    # Copy the slice so retaining it does not retain the full [B,T,V] storage.
    last_position = output.logits[:, -1, :]
    logits = last_position.to(dtype=torch.float32, copy=True)
    log_probs = torch.log_softmax(logits, dim=-1)
    return NextToken(logits, log_probs)
