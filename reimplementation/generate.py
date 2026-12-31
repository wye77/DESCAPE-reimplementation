"""Run independent decoding on a local or cached Hugging Face checkpoint."""

import argparse
from dataclasses import asdict
import json

import torch

from .generation import Decoder
from .inference import load_model
from .scoring import DecoderConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a single response offline")
    parser.add_argument(
        "--model-path", required=True, help="Local causal LM directory or cached ID"
    )
    parser.add_argument("--checkpoint", help="Probe best.pt, required for descape")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--chat", action="store_true", help="Apply the model's user chat template")
    parser.add_argument("--method", choices=["greedy", "beam", "descape"], default="descape")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--min-new-tokens", type=int, default=1)
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--tau", type=float, default=3.0)
    parser.add_argument("--tau-fact", type=float, default=0.5)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    args = parser.parse_args(argv)

    if args.method == "descape" and not args.checkpoint:
        parser.error("--checkpoint is required for descape")
    if args.method != "descape" and args.checkpoint:
        parser.error("Omit --checkpoint for greedy and beam baselines")
    if args.max_new_tokens < 1 or not 0 <= args.min_new_tokens <= args.max_new_tokens:
        parser.error("Require max-new-tokens >= 1 and 0 <= min-new-tokens <= max-new-tokens")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    dtype = torch.float32
    if args.device == "cuda":
        dtype = torch.float16
    if args.dtype is not None:
        dtype = getattr(torch, args.dtype)
    if args.device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        parser.error("This CUDA device does not support bfloat16")

    config = DecoderConfig(
        beam_width=args.beam_width,
        candidates_per_beam=args.top_k,
        alpha=args.alpha,
        gamma=args.gamma,
        tau=args.tau,
        tau_fact=args.tau_fact,
        length_penalty=args.length_penalty,
    )
    model, tokenizer = load_model(args.model_path, device=args.device, dtype=dtype)
    decoder = Decoder(model, tokenizer, args.checkpoint)
    result = decoder.generate(
        args.prompt,
        method=args.method,
        config=config,
        chat=args.chat,
        min_length=args.min_new_tokens,
        max_length=args.max_new_tokens,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
