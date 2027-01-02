"""CPU-only inspection of preserved summaries and weights. No feature substitution."""

import hashlib
import io
import json
from pathlib import Path
import random
import tarfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import random_split

from descape.probe import load_probe
from reimplementation.generation import convert_released_checkpoint
from reimplementation.train_probe import load_checkpoint, restore_probe

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = Path.home() / "DESCAPE-results/full01"
BUNDLE = ROOT / "outputs/extrafull02"
Q = "min_p01_p25_median_p75_p99_max"


def save(name, data):
    path = OUT / name
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Different existing output: " + name)
    else:
        with path.open("xb") as f:
            f.write(data)


def inspect():
    val = json.loads((RUN / "validation.json").read_text())
    plan = json.loads((BUNDLE / "plan.json").read_text())
    with tarfile.open(RUN / "trained.tar") as archive:
        summary = json.load(archive.extractfile("training/summary.json"))
        best = archive.extractfile("training/best.pt").read()
    assert best == (BUNDLE / "primary.pt").read_bytes()
    assert (BUNDLE / "released.pt").read_bytes() == (
        ROOT / "checkpoints/probe_qwen.pt"
    ).read_bytes()
    hashes = {
        n: hashlib.sha256((BUNDLE / n).read_bytes()).hexdigest()
        for n in ["primary.pt", "released.pt"]
    }
    assert all(plan["files"][k] == v for k, v in hashes.items())
    assert hashes["primary.pt"] == summary["best_sha256"]
    assert summary["identity"] == val["identity"]
    b2, meta = load_checkpoint(BUNDLE / "primary.pt", device="cpu")
    assert meta["collection"] == val["collection"]["settings"]
    assert meta["metrics"] == summary["selected_epoch"] and meta["config"]["beta"] == 2
    assert meta["collection"]["model_revision"] == plan["model_revision"]
    path = BUNDLE / "released.pt"
    native, layer, concat, width, rho = load_probe(str(path), device="cpu")
    released = torch.load(path, weights_only=True, map_location="cpu")
    converted = convert_released_checkpoint(released)
    assert (
        converted["span"] == meta["span"] == [12, 18]
        and layer == 18
        and concat
        and width == 3584
    )
    head = restore_probe(converted, "cpu")
    assert all(
        torch.equal(a, b)
        for a, b in zip(native.parameters(), head.parameters(), strict=True)
    )
    assert [p.shape for p in b2.parameters()] == [p.shape for p in head.parameters()]
    norms = {}
    for name, model in [("B2", b2), ("Released", head)]:
        assert not model.training and all(
            p.device.type == "cpu"
            and p.dtype == torch.float32
            and torch.isfinite(p).all()
            for p in model.parameters()
        )
        weights = model.first.weight.detach().double()
        assert list(weights.shape) == [256, 7168]
        norms[name] = dict(
            parameters=sum(p.numel() for p in model.parameters()),
            hidden_norm=float(weights[:, :width].norm()),
            embedding_norm=float(weights[:, width:].norm()),
            first_norm=float(weights.norm()),
            second_norm=float(model.second.weight.detach().double().norm()),
            output_norm=float(model.output.weight.detach().double().norm()),
        )
    ids = list(map(int, val["group_sizes"]))
    random.Random(42).shuffle(ids)
    held = sorted(ids[: int(len(ids) * 0.2)])
    assert (
        held
        == meta["validation_groups"]
        == val["validation_groups"]
        == meta["config"]["validation_groups"]
    )
    assert sum(val["group_sizes"][str(k)] for k in held) == val["validation_pairs"]
    assert sorted(map(int, summary["validation_group_rho"])) == held
    return (
        val,
        summary,
        dict(
            weights=norms,
            sha256=hashes,
            release_history_length=len(released["val_rhos"]),
            release_own_peak_rho=rho,
            identity=val["identity"],
            plan_id=meta["collection"]["plan_id"],
            embedding_sha256=meta["collection"]["embedding_sha256"],
        ),
    )


def pair_split(val):
    # Only replay the partition of integer indices. No generated or surrogate features.
    n = val["candidate_pairs"]
    k = val["collection"]["settings"]["top_k"]
    lengths = np.asarray(val["generation_lengths"]) * k
    assert int(lengths.sum()) == n
    nv = int(0.2 * n)
    _, valid = random_split(
        range(n), [n - nv, nv], generator=torch.Generator().manual_seed(42)
    )
    mask = np.zeros(n, dtype=bool)
    mask[valid.indices] = True
    counts = mask.reshape(-1, k).sum(axis=1)
    prompt_counts = np.add.reduceat(mask, np.r_[0, lengths.cumsum()[:-1]])
    assert counts.sum() == prompt_counts.sum() == nv
    return dict(
        torch=str(torch.__version__),
        train=n - nv,
        validation=nv,
        steps_mixed=int(((counts > 0) & (counts < k)).sum()),
        validation_pairs_with_train_sibling=int(counts[counts < k].sum()),
        prompts_mixed=int(((prompt_counts > 0) & (prompt_counts < lengths)).sum()),
        validation_pairs_by_training_siblings=np.bincount(
            k - counts, weights=counts, minlength=k
        )[:k]
        .astype(int)
        .tolist(),
    )


def describe(val, summary):
    pred = summary["predictions"]
    labels = val["validation_labels"]
    assert (
        pred["count"] == labels["count"] == val["validation_pairs"] == pred["above_3"]
    )
    assert pred[Q][0] > 3
    risk = dict(
        mean=0.5 * (pred["mean"] - 3),
        std=0.5 * pred["std"],
        quantiles=[0.5 * (x - 3) for x in pred[Q]],
    )
    corr = np.array(list(summary["validation_group_rho"].values()))
    return dict(
        prediction=pred,
        targets=labels,
        bias=pred["mean"] - labels["mean"],
        risk_penalty=risk,
        pooled_spearman=summary["reloaded_spearman"],
        top1_spearman=summary["top1_spearman"],
        rank_baseline=val["rank_only_validation_rho"],
        group_mean=float(corr.mean()),
        group_median=float(np.median(corr)),
        groups_negative=int((corr < 0).sum()),
        groups=len(corr),
        weight_diagnostics=val["training_weight_diagnostics"],
    )


def plot(data, summary):
    blue, orange = "#15567b", "#ad4b18"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    fig.subplots_adjust(
        top=0.83, bottom=0.13, left=0.115, right=0.97, hspace=0.56, wspace=0.35
    )
    fig.text(
        0.035,
        0.94,
        "Probe checkpoints and validation evidence",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.895,
        "Full01  /  Only the weight panel compares both heads. Released predictions on this validation set are unavailable.",
        color="#425364",
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e7eb")
        ax.tick_params(axis="y", length=0)
    ax = axes[0, 0]
    ax.set_title("A   First-layer weights by input block", pad=11)
    for off, (name, stats), color in zip(
        [0.16, -0.16], data["weights"].items(), [blue, orange]
    ):
        rect = ax.barh(
            np.array([1, 0]) + off,
            [stats["hidden_norm"], stats["embedding_norm"]],
            height=0.28,
            color=color,
            label=name,
        )
        ax.bar_label(rect, fmt="%.2f", padding=4)
    ax.set_yticks([1, 0], ["Hidden", "Embedding"])
    ax.set_xlim(0, 410)
    ax.set_xlabel("Frobenius norm")
    ax.legend(frameon=False, loc="upper right")
    ax = axes[0, 1]
    ax.set_title("B   B2 validation scores and labels", pad=11)
    for i, key, c in [(1, "prediction", blue), (0, "targets", "#5a6674")]:
        q = data["b2"][key][Q]
        ax.plot([q[1], q[5]], [i, i], color=c, lw=2, marker="|", ms=12)
        ax.plot([q[2], q[4]], [i, i], color=c, lw=13, solid_capstyle="butt")
        ax.plot(q[3], i, "|", color="white", ms=13, mew=2)
    ax.axvline(3, color=orange, ls="--")
    ax.text(3.6, 0.45, "Risk threshold", color=orange)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([1, 0], ["Prediction", "Target"])
    ax.set_xlabel("P1–P99 range, interquartile bar and median")
    ax = axes[1, 0]
    ax.set_title("C   B2 correlation within source groups", pad=11)
    ax.hist(
        list(summary["validation_group_rho"].values()),
        bins=np.linspace(-1, 1, 41),
        color=blue,
        rwidth=0.9,
    )
    ax.axvline(0, color=orange, ls="--")
    ax.set_xlabel("Spearman ρ across all pairs in a group")
    ax.set_ylabel("Groups")
    ax = axes[1, 1]
    ax.set_title("D   Pair split replay on full01 indices", pad=11)
    ax.bar(
        range(10),
        np.array(data["pair_rule_replay"]["validation_pairs_by_training_siblings"])
        / 1000,
        color=orange,
    )
    ax.set_xticks(range(10))
    ax.set_xlabel("Training siblings of a validation candidate")
    ax.set_ylabel("Validation pairs (thousands)")
    fig.text(
        0.035,
        0.025,
        "Panel D applies the published trainer’s split rule to local row counts. The Released checkpoint’s actual membership is unknown.",
        fontsize=9,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170)
    plt.close(fig)
    save("comparison.png", buf.getvalue())


def main():
    torch.set_num_threads(1)
    val, summary, data = inspect()
    data["pair_rule_replay"] = pair_split(val)
    data["b2"] = describe(val, summary)
    save("diagnostics.json", json.dumps(data, indent=2, allow_nan=False).encode())
    plot(data, summary)


if __name__ == "__main__":
    main()
