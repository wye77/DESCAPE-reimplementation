"""Single-prompt greedy, beam, and Probe-guided DESCAPE inference."""

from dataclasses import dataclass, replace
import math

import torch

from .ablation import LayerSpan
from .beam_search import decode
from .inference import next_token, tokenize
from .probe import candidate_features
from .probe_data import forward_with_hidden
from .scoring import DecoderConfig, normalized_score
from .train_probe import restore_probe


@dataclass(frozen=True)
class GenerationResult:
    """Generated IDs include EOS if reached. Both scores exclude the prompt."""

    method: str
    text: str
    token_ids: list
    score: float
    normalized_score: float
    finished: bool


def convert_released_checkpoint(checkpoint):
    """Translate the released concatenation head's parameter names into Task 03 names."""
    config = checkpoint["config"]
    hidden_size = config["hidden_dim"]
    if config["input_dim"] != 2 * hidden_size:
        raise ValueError("Only hidden-state plus embedding checkpoints are supported")
    layers = config["factual_layers"]
    if not isinstance(layers, (list, tuple)) or not layers or layers[-1] != config["probe_layer"]:
        raise ValueError("The recorded Probe layer must end the layer span")
    for offset, index in enumerate(layers):
        if type(index) is not int or index != layers[0] + offset:
            raise ValueError("Expected a contiguous layer span")

    state = {}
    names = {"net.0": "first", "net.3": "second", "net.6": "output"}
    for key, tensor in checkpoint["head_state_dict"].items():
        layer, field = key.rsplit(".", 1)
        state[names[layer] + "." + field] = tensor
    return {
        "span": [layers[0], layers[-1]],
        "hidden_size": hidden_size,
        "probe_state": state,
        "config": {"dropout": 0.1},
    }


def load_trained_probe(path, model):
    """Validate the saved dimensions and inclusive span before attaching a hook."""
    device = model.get_input_embeddings().weight.device
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "head_state_dict" in checkpoint:
            checkpoint = convert_released_checkpoint(checkpoint)
        start, end = checkpoint["span"]
        hidden_size = checkpoint["hidden_size"]
        if type(hidden_size) is not int or hidden_size != model.config.hidden_size:
            raise ValueError("Checkpoint hidden size differs from the LLM hidden size")
        if not isinstance(checkpoint["probe_state"], dict):
            raise ValueError("Expected a Probe state dictionary")
        for tensor in checkpoint["probe_state"].values():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                raise ValueError("Expected floating-point weights")
        probe = restore_probe(checkpoint, device)
    except (KeyError, TypeError, RuntimeError, ValueError) as error:
        raise ValueError(f"Incompatible Probe checkpoint: {error}") from error

    if type(start) is not int or type(end) is not int:
        raise ValueError("Checkpoint span must contain two integer layer indices")
    span = LayerSpan(start, end)
    span.indices(len(model.model.layers))
    for parameter in probe.parameters():
        if parameter.device != device or parameter.dtype != torch.float32:
            raise ValueError("Expected a float32 Probe on the same device as the model")
        if not torch.isfinite(parameter).all():
            raise ValueError("Probe checkpoint contains non-finite weights")
    return probe, span


def stop_tokens(model, tokenizer):
    """Honor both the tokenizer EOS and any additional generation stop IDs."""
    stop_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    configured = model.generation_config.eos_token_id
    if isinstance(configured, int):
        stop_ids.add(configured)
    elif configured is not None:
        stop_ids.update(configured)
    for token in stop_ids:
        if not isinstance(token, int) or not 0 <= token < len(tokenizer):
            raise ValueError(f"Invalid EOS token ID: {token}")
    return tuple(sorted(stop_ids))


def top_candidates(log_probs, k, blocked):
    """Rank eligible next tokens before applying the Probe. Keep original log p."""
    if k < 1:
        raise ValueError("K must be positive")
    # Mask only for ranking, after log-softmax, just as in Task 01.
    eligible = log_probs.clone()
    if blocked:
        eligible[:, list(blocked)] = -math.inf
    # Stable sorting preserves ascending token IDs for exact ties, even at K.
    ranked = torch.argsort(eligible, dim=-1, descending=True, stable=True)
    token_ids = ranked[:, :k]
    values = eligible.gather(1, token_ids)
    valid = values[0] != -math.inf
    if not valid.any():
        raise ValueError("No eligible next token. Check the minimum length and EOS IDs.")
    token_ids = token_ids[:, valid]  # [1,K] or fewer when the vocabulary is small
    return token_ids, log_probs.gather(1, token_ids)


class Decoder:
    """Reuse one evaluation-mode LLM across prompts and decoding methods."""

    def __init__(self, model, tokenizer, checkpoint_path=None):
        model.eval()
        embeddings = model.get_input_embeddings().weight
        self.device = embeddings.device
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use a single CPU or CUDA device")
        if embeddings.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Expected float32, float16 or bfloat16 model weights")
        for parameter in model.parameters():
            if parameter.device != self.device or parameter.dtype != embeddings.dtype:
                raise ValueError("All LLM parameters must share one device and dtype")
        if embeddings.shape[1] != model.config.hidden_size:
            raise ValueError("Input embedding width differs from hidden size")
        self.vocab_size = len(tokenizer)
        if not 0 < self.vocab_size <= embeddings.shape[0]:
            raise ValueError("Tokenizer vocabulary does not fit the model embedding table")
        self.model = model
        self.tokenizer = tokenizer
        self.eos_ids = stop_tokens(model, tokenizer)
        self.probe = None
        self.span = None
        if checkpoint_path is not None:
            self.probe, self.span = load_trained_probe(checkpoint_path, model)

    @torch.inference_mode()
    def candidates(self, input_ids, k, use_probe, blocked=()):
        """Supply Task 01 with aligned token -> log p and token -> signal dictionaries."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.numel():
            raise ValueError("Expected a single unpadded prefix [1,T]")
        attention_mask = torch.ones_like(input_ids)
        if use_probe:
            if self.probe is None:
                raise ValueError("DESCAPE requires a Probe checkpoint")
            output, hidden = forward_with_hidden(self.model, input_ids, attention_mask, self.span)
        else:
            output = next_token(self.model, input_ids, attention_mask)

        # Ignore unused padding rows when the output head exceeds tokenizer size.
        log_probs = output.log_probs[:, : self.vocab_size]  # [1,V]
        if log_probs.shape[1] != self.vocab_size or torch.isnan(log_probs).any():
            raise ValueError("Model returned incompatible or invalid next-token probabilities")
        token_ids, selected = top_candidates(log_probs, k, blocked)
        if use_probe:
            features = candidate_features(self.model, hidden, token_ids)  # [1,K,2D]
            predictions = self.probe(features)  # [1,K]
            if predictions.shape != token_ids.shape or not torch.isfinite(predictions).all():
                raise ValueError("Expected one finite Probe signal per candidate")
        else:
            predictions = torch.zeros_like(selected)

        # Transfer only K entries from each tensor to Python, in the same order.
        ids = token_ids[0].tolist()
        log_probabilities = selected[0].tolist()
        signals = predictions[0].tolist()
        return dict(zip(ids, log_probabilities)), dict(zip(ids, signals))

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        method="descape",
        config=DecoderConfig(),
        max_length=64,
        min_length=1,
        chat=False,
    ):
        """Generate a continuation. Length limits count new tokens, including EOS."""
        if method not in ("greedy", "beam", "descape"):
            raise ValueError("Choose greedy, beam or descape")
        use_probe = method == "descape"
        if use_probe and self.probe is None:
            raise ValueError("DESCAPE requires a Probe checkpoint")
        if method == "greedy":
            config = replace(config, beam_width=1, candidates_per_beam=1)
        if not use_probe:
            config = replace(config, alpha=0.0, gamma=0.0)

        encoded = tokenize(self.tokenizer, [prompt], chat=chat)
        prompt_ids = encoded["input_ids"].to(self.device)
        if not prompt_ids.numel() or not encoded["attention_mask"].all():
            raise ValueError("Expected a nonempty, unpadded prompt")
        if prompt_ids.min() < 0 or prompt_ids.max() >= self.vocab_size:
            raise ValueError("Prompt contains a token outside the vocabulary")

        def provider(prefix):
            # Task 01 stores only generated IDs. Rebuild the entire causal prefix.
            generated_ids = prompt_ids.new_tensor([prefix])
            input_ids = torch.cat((prompt_ids, generated_ids), dim=1)
            blocked = ()
            if len(prefix) + 1 < min_length:
                blocked = self.eos_ids
            return self.candidates(input_ids, config.candidates_per_beam, use_probe, blocked)

        winner = decode(provider, self.eos_ids, max_length, config, min_length)
        token_ids = list(winner.tokens)
        # A model may declare an extra stop ID that the tokenizer treats as text.
        text_ids = token_ids
        if winner.finished:
            text_ids = token_ids[:-1]
        response = self.tokenizer.decode(text_ids, skip_special_tokens=True)
        final_score = normalized_score(winner.score, len(token_ids), config)
        return GenerationResult(
            method, response, token_ids, winner.score, final_score, winner.finished
        )
