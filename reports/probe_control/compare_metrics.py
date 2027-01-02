"""Summarize identical held-out candidates after frozen CPU inference."""

import csv
import io
import json
import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr
from .verify_split import RUN, OUT, NAMES, audit, save


def stats(y, p):
    error = p - y
    penalty = 0.5 * np.maximum(p - 3, 0)
    return dict(
        n=len(y),
        rho=float(spearmanr(y, p).statistic),
        pearson=float(pearsonr(y, p).statistic),
        mean_prediction=p.mean(),
        target_mean=y.mean(),
        bias=error.mean(),
        mae=np.abs(error).mean(),
        rmse=np.sqrt(np.mean(error**2)),
        risk_pct=100 * np.mean(p > 3),
        bonus_pct=100 * np.mean((p >= 0.5) & (p < 3)),
        penalty=penalty.mean(),
        penalty_median=np.median(penalty),
        penalty_p95=np.percentile(penalty, 95),
        mean_adjustment=0.3 * np.mean((p >= 0.5) & (p < 3)) - penalty.mean(),
    )


def measure():
    val, hashes, previous, summary = audit()
    with np.load(RUN / "validation.npz", allow_pickle=False) as data:
        assert (
            json.loads(str(data["hashes"])) == hashes
            and str(data["identity"]) == val["identity"]
        )
        n = val["candidate_pairs"]
        selected = torch.randperm(n, generator=torch.Generator().manual_seed(42))[
            -int(n * 0.2) :
        ].numpy()
        index = data["index"]
        assert np.all(np.diff(index) > 0) and index[0] >= 0 and index[-1] < n
        grouped = np.isin(data["group"], val["validation_groups"])
        official = np.isin(index, selected)
        assert (
            np.all(grouped | official)
            and grouped.sum() == 425630
            and official.sum() == 414696
        )
        assert np.array_equal(
            index[grouped].reshape(-1, 10) % 10, np.tile(np.arange(10), (42563, 1))
        )
        y = data["target"].astype(float)
        assert abs(y[grouped].mean() - val["validation_labels"]["mean"]) < 1e-8
        metrics = {}
        for split, mask in [
            ("shared", grouped & official),
            ("grouped", grouped),
            ("official", official),
        ]:
            print(split, mask.sum(), len(np.unique(data["prompt"][mask])), "prompts")
            metrics[split] = {
                name: stats(y[mask], data[name][mask].astype(float)) for name in NAMES
            }
        assert (
            abs(metrics["grouped"]["grouped"]["rho"] - previous["reloaded_spearman"])
            < 1e-4
        )
        assert (
            abs(metrics["official"]["official"]["rho"] - summary["best_val_rho"]) < 1e-4
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["partition", "checkpoint", *metrics["shared"]["grouped"]])
        for split, heads in metrics.items():
            for name, row in heads.items():
                writer.writerow([split, name, *row.values()])
        save(OUT / "metrics.csv", buf.getvalue().encode())
        print(buf.getvalue())
    return metrics


def plot(metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = np.genfromtxt(OUT / "epochs.csv", delimiter=",", names=True)
    colors = ["#1a5c83", "#b6421f", "#627250"]
    labels = ["Grouped", "Official split", "Released"]
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlelocation": "left",
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    fig.subplots_adjust(
        top=0.79, bottom=0.14, left=0.06, right=0.974, wspace=0.27, hspace=0.55
    )
    fig.text(
        0.06,
        0.934,
        "Qwen2.5-7B-Instruct   /   Probe comparison",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.06,
        0.88,
        "Training histories use each checkpoint’s own split. The Released file contains only 25 correlations.",
        color="#344856",
    )
    for ax, field, title in zip(
        axes[0],
        ["train", "val", "rho"],
        ["Weighted training loss", "Validation Huber loss", "Validation Spearman ρ"],
    ):
        ax.set_title(title, weight="bold")
        for j, name in enumerate(NAMES):
            if j == 2 and field != "rho":
                continue
            y = curves[name + "_" + field if j != 2 else "released_history_rho"]
            ax.plot(curves["epoch"], y, c=colors[j], label=labels[j], lw=2)
            if field == "rho":
                i = np.nanargmax(y)
                ax.scatter(i + 1, y[i], s=31, color=colors[j])
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", alpha=0.2)
    axes[0, 2].legend(loc="center right", frameon=False)
    for ax, field, title in zip(
        axes[1],
        ["bias", "risk_pct", "bonus_pct"],
        ["Mean signed error", "Active risk penalty (%)", "Active factual bonus (%)"],
    ):
        ys = [metrics["shared"][n][field] for n in NAMES]
        bars = ax.bar(labels, ys, color=colors, width=0.58)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title(title, weight="bold")
        ax.axhline(0, color="#888", lw=0.6)
        ax.margins(y=0.19)
    fig.text(
        0.06,
        0.045,
        f"Bottom row uses {metrics['shared']['grouped']['n']:,} candidates held out by both local splits. Shared prefixes may occur in training. Released membership is unknown.",
    )
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=160)
    save(OUT / "comparison.png", b.getvalue())


if __name__ == "__main__":
    plot(measure())
