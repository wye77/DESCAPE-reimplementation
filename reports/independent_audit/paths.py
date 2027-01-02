"""Input locations for the audit scripts. Override the results folder with DESCAPE_RESULTS."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("DESCAPE_RESULTS", Path.home() / "DESCAPE-results"))
VALIDATION = ROOT / "outputs/official_split01/validation.npz"
RECEIPT = RESULTS / "full01/validation.json"
ALIGN = ROOT / "outputs/independent_audit/descape_align.npz"  # written by split_recovery.py main
