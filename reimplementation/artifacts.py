"""Skip tests whose input files are not published. With the files in place, the tests run unchanged."""

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
RELEASED = ("checkpoints/probe_qwen.pt",)  # public: see the README for the download source
TRUTH = ("outputs/truthfull01/plan.json", "outputs/truthfull01/cases.json", "~/DESCAPE-results/truthfull01/final01")
FRESH = ("outputs/extrafull02/plan.json", "outputs/extrafull02/cases.json", "~/DESCAPE-results/extrafull02/final01",
         "~/DESCAPE-results/benchmark-inputs/freshqa")
PILOT = ("outputs/task10/judge09/pilot-2", "outputs/task10/judge09/.checkpoints")
JUDGED = (*TRUTH, *FRESH, *PILOT, "outputs/task11_1_qa/full.sqlite")
FACTS = ("outputs/extrafull02/plan.json", "outputs/extrafull02/cases.json", "~/DESCAPE-results/extrafull02/final01",
         "~/DESCAPE-results/benchmark-inputs/FActScore", "outputs/task10/data/pilot-2")
SCORER = (*FACTS, *PILOT, "outputs/task10/data/demos", "outputs/task10/hf/hub", "outputs/task10/nltk")
BETA0 = (*JUDGED, "outputs/beta0full01/plan.json", "~/DESCAPE-results/beta0full01/final01")


def missing(paths):
    return [p for p in paths if not (Path(p).expanduser() if p.startswith("~") else ROOT / p).exists()]


def needs(*paths):
    gone = missing(dict.fromkeys(paths))
    return unittest.skipIf(gone, "artifact-dependent test; files not in this repository: " + ", ".join(gone))
