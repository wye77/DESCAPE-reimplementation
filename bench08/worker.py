"""One fixed question shard. Use the released search loop with our trained Probe."""

from pathlib import Path
import os
import sys
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from chtc.worker import find_inputs, revision
from descape.decoder import DescapeDecoder
from descape.tasks import TASKS
from generate import build_prompt
from reimplementation.generation import load_trained_probe
from .control import sha, write


class Search(DescapeDecoder):
    """Adapt the upstream constructor to a shared, offline model and interchangeable heads."""

    def __init__(self, model, tokenizer, settings):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.embed_weight = model.get_input_embeddings().weight.detach()
        self.device = self.embed_weight.device
        self.use_embed_concat = True
        self.log_file = None
        self.stats = dict(
            total_tokens=0, total_time=0.0, forward_passes=0, dedup_replacements=0, early_stops=0
        )
        for key, value in settings.items():
            setattr(self, key, value)

    def _probe_batch(self, h_t, topk_ids):
        if h_t is None:
            raise RuntimeError("Missing Probe input")
        scores = super()._probe_batch(h_t, topk_ids)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite candidate attribution")
        return scores

    def capture(self, module, inputs, output):
        hidden = output
        if isinstance(output, tuple):
            hidden = output[0]
        self._h_captured = hidden[:, -1, :].detach().float()

    @torch.inference_mode()
    def predict(self, record, task, heads, methods):
        self.max_length = task.max_length
        self.min_length = task.min_length
        self.penalize_prompt_tokens = task.penalize_prompt_tokens
        prompt = build_prompt(self, task, record)
        ids = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False).to(
            self.device
        )
        answers = {}
        for name, width in (("greedy", 1), ("beam", self.beam_width)):
            if name not in methods:
                continue
            start = time.monotonic()
            output = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                num_beams=width,
                max_new_tokens=task.max_length,
                min_new_tokens=max(0, task.min_length - 1),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                repetition_penalty=1.0,
                use_cache=True,
            )
            continuation = output[0, ids.shape[1] :]
            text = self.tokenizer.decode(continuation, skip_special_tokens=True)
            answers[name] = dict(
                text=text, tokens=len(continuation), seconds=time.monotonic() - start
            )
        for name, (probe, span) in heads.items():
            self.probe = probe
            handle = self.model.model.layers[span.end].register_forward_hook(self.capture)
            try:
                text, meta = self.generate(prompt)
                answers[name] = dict(
                    text=text, tokens=meta["total_tokens"], seconds=meta["latency"]
                )
            finally:
                handle.remove()
        return answers


def run(plan, cases, part, model, tokenizer, paths):
    decoder = Search(model, tokenizer, plan["settings"])
    methods = plan.get("methods", ["greedy", "beam", "b2", "released"])
    heads = {}
    for name, path in paths.items():
        if name in methods:
            heads[name] = load_trained_probe(path, model)
    rows = []
    for task, index in plan["jobs"][part]:
        answers = decoder.predict(cases[task][index], TASKS[task], heads, methods)
        rows.append({"id": [task, index], "answers": answers})
        if len(rows) % 10 == 0:
            print("Completed", len(rows), "questions", flush=True)
    return rows


def main(part):
    import json

    plan = json.loads(Path("plan.json").read_text())
    for name in ("primary.pt", "released.pt", "cases.json"):
        if sha(Path(name)) != plan["files"][name]:
            raise ValueError("Input changed " + name)
    cases = json.loads(Path("cases.json").read_text())
    if not torch.cuda.is_available() or torch.__version__.split("+")[0] != "2.11.0":
        raise RuntimeError("Expected PyTorch 2.11.0 and a GPU")
    if transformers.__version__ != "5.20.2":
        raise RuntimeError("Check Transformers version")
    model_path, _ = find_inputs(plan)
    if revision(model_path) != plan["model_revision"]:
        raise ValueError("Model differs from the original collection")
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    paths = {"b2": "primary.pt", "released": "released.pt"}
    rows = run(plan, cases, part, model, tokenizer, paths)
    write(
        Path("result.json"),
        dict(
            plan=sha(Path("plan.json")),
            part=part,
            rows=rows,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            job=os.environ.get("JOB_ID"),
        ),
    )
    if Path("result.json").stat().st_size > 20_000_000:
        raise ValueError("Result exceeds the per-job storage budget")


if __name__ == "__main__":
    main(sys.argv[1])
