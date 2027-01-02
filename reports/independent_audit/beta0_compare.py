"""Verify the beta 0 run, then compare it with the released Probe on identical rows. CPU, no fitting."""

import csv
from paths import ALIGN
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from chtc.compare_split import file_hash  # noqa: E402

RUN, OLD, OUT = ROOT / "outputs/beta0_split01", ROOT / "outputs/official_split01", Path(__file__).parent
KEEP = {
    "outputs/extrafull02/primary.pt": "402e8da1bd88a0f76e6db38a3ca44125156364f1a885bed98f7766d041aaad60",
    "outputs/official_split01/probe_best.pt": "e7a422072fd12edc0b767af5a8dafa3e94361d1fb1463eef74a2fe71e6dc1147",
    "outputs/official_split01/probe_final.pt": "6b2d631992e24af5a4e3257790c612ce9b45d5d95702b4a9d52b7c567ce9174e",
    "checkpoints/probe_qwen.pt": "ea78934be42b2a81af373c37654517b16740a83cd4781286556e111c931faa20",
}


def split(n, size):
    mask = np.zeros(size, bool)
    mask[torch.randperm(n, generator=torch.Generator().manual_seed(42))[n - int(n * 0.2):].numpy()] = True
    return mask


def measure(p, y):
    e = p - y
    return dict(
        n=len(y), rho=spearmanr(p, y)[0], pearson=np.corrcoef(p, y)[0, 1], bias=e.mean(),
        mae=abs(e).mean(), rmse=(e**2).mean() ** 0.5, risk_pct=100 * (p > 3).mean(),
        bonus_pct=100 * ((p >= 0.5) & (p < 3)).mean(),
        risk_recall_pct=100 * (p > 3)[y > 3].mean(), risk_fp_pct=100 * (p > 3)[y <= 3].mean(),
    )


def main():
    for name, sha in KEEP.items():
        assert file_hash(ROOT / name) == sha, "Preserved checkpoint changed: " + name
    summary, config = (json.loads((RUN / f).read_text()) for f in ("summary.json", "config.json"))
    before = json.loads((OLD / "config.json").read_text())
    print("Config differences from the beta 2 run:", {k: (before[k], config[k]) for k in before if before[k] != config[k]})
    assert file_hash(RUN / "initial_cpu_rng.pt") == file_hash(OLD / "initial_cpu_rng.pt"), "RNG start differs"
    assert all(file_hash(RUN / f"probe_{t}.pt") == summary[t + "_sha256"] for t in ("best", "final"))
    z, old = np.load(RUN / "validation.npz"), np.load(OLD / "validation.npz")
    assert all(np.array_equal(z[k], old[k]) for k in ("index", "prompt", "group", "target")), "Rows differ"
    print("Released replay, largest difference from archive:", abs(z["released"] - old["released"]).max())

    align = ALIGN
    if not align.exists():
        subprocess.run([sys.executable, "-B", OUT / "split_recovery.py", "main"], check=True, stdout=subprocess.DEVNULL)
    offset = np.load(align)["path"]
    y, idx, prompt = z["target"].astype(float), z["index"], z["prompt"]
    ours = split(2073480, 2073480)[idx]
    theirs = split(2073780, 2093780)[np.clip(idx + offset[prompt], 0, None)]
    val = json.loads((Path.home() / "DESCAPE-results/full01/validation.json").read_text())
    grouped = np.isin(z["group"], val["validation_groups"])
    heads = dict(beta0=z["beta0"], beta0_final=z["beta0_final"], released=z["released"],
                 beta2_official=old["official"], beta2_grouped=old["grouped"])
    rows = []
    parts = dict(our_validation=ours, beta0_and_released_held_out=ours & grouped & theirs,
                 released_validation=grouped & theirs)
    for part, mask in parts.items():
        for name, p in heads.items():
            rows.append(dict(rows=part, probe=name, **measure(p[mask].astype(float), y[mask])))
    text = [",".join(rows[0])] + [",".join(str(v) for v in r.values()) for r in rows]
    (OUT / "beta0_metrics.csv").write_text("\n".join(text) + "\n")
    for r in rows:
        print({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()})

    # Paired uncertainty: resample prompts on rows neither beta0 nor released trained on.
    mask = parts["beta0_and_released_held_out"]
    rng, pr = np.random.default_rng(0), prompt[mask]
    a, b, t = heads["beta0"][mask].astype(float), heads["released"][mask].astype(float), y[mask]
    where = [np.where(pr == u)[0] for u in np.unique(pr)]
    d = []
    for _ in range(1000):
        i = np.concatenate([where[j] for j in rng.integers(0, len(where), len(where))])
        d.append((spearmanr(a[i], t[i])[0] - spearmanr(b[i], t[i])[0], abs(a[i] - t[i]).mean() - abs(b[i] - t[i]).mean()))
    print("beta0 minus released, 95% prompt bootstrap: rho", np.percentile(d, [2.5, 97.5], axis=0)[:, 0].round(4),
          "MAE", np.percentile(d, [2.5, 97.5], axis=0)[:, 1].round(4))
    zone = lambda s: (s >= 0.5).astype(int) + (s > 3)  # noqa: E731
    print("beta0 vs released scores: rho %.4f, same zone %.2f%%" % (spearmanr(a, b)[0], 100 * (zone(a) == zone(b)).mean()))

    stored = torch.load(ROOT / "checkpoints/probe_qwen.pt", weights_only=True)["val_rhos"]
    spiked = json.loads((OLD / "summary.json").read_text())["val_rhos"]
    with (OUT / "beta0_epochs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "beta0_rho", "released_rho", "beta2_rho", "beta0_train_loss", "beta0_val_loss"])
        for i in range(30):
            w.writerow([i + 1, summary["val_rhos"][i], stored[i] if i < 25 else "", spiked[i], summary["train_losses"][i], summary["val_losses"][i]])
    gap = np.array(summary["val_rhos"][:25]) - stored
    print("best epoch", summary["best_epoch"], "rho", summary["best_val_rho"], "| epoch 1", summary["val_rhos"][0], "epoch 25", summary["val_rhos"][24])
    print("history minus released history: mean %.4f, largest |gap| %.4f" % (gap.mean(), abs(gap).max()))


if __name__ == "__main__":
    main()
