"""Run paired penalty and bonus conditions using Task 08 search for every arm."""

import json
import os
from pathlib import Path
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench08.worker import Search
from bench08.control import sha, write
from chtc.worker import find_inputs, revision
from descape.tasks import TASKS
from reimplementation.generation import load_trained_probe


def run(plan, cases, part, model, tokenizer, heads):
    search = Search(model, tokenizer, plan["settings"])
    rows = []
    for task, index in plan["jobs"][part]:
        record = cases[task][index]
        answers = {}
        # Rotate execution order to spread warm-up and position effects.
        order = plan["methods"]
        offset = index % len(order)
        for method in order[offset:] + order[:offset]:
            head, condition = method.split("_")
            weights = plan["conditions"][condition]
            search.alpha = weights["alpha"]
            search.gamma = weights["gamma"]
            prediction = search.predict(record, TASKS[task], {head: heads[head]}, [head])
            answers[method] = prediction[head]
        rows.append(dict(id=[task, index], answers=answers))
        print(task, index, "complete", flush=True)
    return rows


def main(part):
    plan = json.loads(Path("plan.json").read_text())
    for name in ("primary.pt", "released.pt", "cases.json"):
        if sha(Path(name)) != plan["files"][name]:
            raise ValueError("Changed input " + name)
    if (
        not torch.cuda.is_available()
        or torch.__version__.split("+")[0] != "2.11.0"
        or transformers.__version__ != "5.20.2"
    ):
        raise RuntimeError("Expected Task 08 GPU environment")
    cases = json.loads(Path("cases.json").read_text())
    model_path, _ = find_inputs(plan)
    if revision(model_path) != plan["model_revision"]:
        raise ValueError("Changed Qwen revision")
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
    heads = {
        "b2": load_trained_probe("primary.pt", model),
        "released": load_trained_probe("released.pt", model),
    }
    rows = run(plan, cases, part, model, tokenizer, heads)
    write(
        Path("result.json"),
        dict(
            plan=sha(Path("plan.json")),
            part=part,
            rows=rows,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            job=os.environ["JOB_ID"],
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
