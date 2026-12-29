"""Draw vector figures and export the matched comparisons from verified logs."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COLORS = ["#0069A5", "#00856C", "#9951A2", "#D77D08", "#AC3444"]
MARKERS = ["o", "s", "D", "^", "X"]
STYLES = ["-", "--", "-.", ":", "-"]
INK = "#152F42"


def panel(ax, title):
    ax.set_title(title, loc="left", pad=10, fontweight="bold", fontsize=11)
    ax.grid(axis="y", color="#DFE6EA", linewidth=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=9)
    ax.spines["bottom"].set_color("#BAC8CF")


def save(fig, path):
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=260)
    plt.close(fig)


def weights(replay, folder):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.84, bottom=0.21, wspace=0.32)
    fields = [
        ("mean_max_share", "A   Mean largest share", (-0.05, 1)),
        ("mean_effective_size", "B   Effective batch size", (1, 1200)),
        ("constant_optimum", "C   Optimal constant", (-4, 15)),
    ]
    for ax, (field, title, bounds) in zip(axes, fields):
        panel(ax, title)
        if field == "mean_effective_size":
            ax.set_yscale("log")
            ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
            ax.minorticks_off()
        elif field == "mean_max_share":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.axhline(0, color="#778A98", lw=0.5, alpha=0.5)
        ax.set_ylim(*bounds)
        ax.set_xlim(-0.5, 4.5)
        ax.set_xticks(range(5), ["0", "0.25", "0.5", "1", "2"])
        ax.set_xlabel("β", labelpad=5)
        for i, row in enumerate(replay["results"]):
            y = row[field]
            ax.scatter(i, y, s=58, c=COLORS[i], marker=MARKERS[i], zorder=4)
            label = f"{y:.2%}" if field == "mean_max_share" else f"{y:.2f}"
            ax.annotate(
                label,
                (i, y),
                xytext=(0, 9 if y >= 0 else -13),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
    save(fig, folder / "replay")


def trajectories(manifest, arms, folder):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.845, bottom=0.095, hspace=0.42, wspace=0.16)
    fields = [
        ("spearman", "A   Pooled Spearman ρ"),
        ("within_step_spearman", "B   Mean within-step Spearman ρ"),
        ("mae", "C   Mean absolute error"),
        ("bias", "D   Signed prediction bias"),
    ]
    for ax, (field, title) in zip(axes.flat, fields):
        panel(ax, title)
        ax.axvline(11, lw=0.85, color="#9DAEB8", ls="--")
        if field == "spearman":
            ax.axhline(manifest["rank_baseline"], color="#5B6875", ls=(0, (4, 3)), lw=1)
            ax.text(
                29.9,
                manifest["rank_baseline"] + 0.013,
                "Rank baseline",
                ha="right",
                fontsize=8,
                color="#5B6875",
            )
        if field in ("within_step_spearman", "bias"):
            ax.axhline(0, color="#8798A4", lw=0.85)
        for i, arm in enumerate(arms.values()):
            beta = arm["config"]["beta"]
            label = f"β = {beta:g}"
            if beta == 2:
                label += "  (reproduction)"
            ax.plot(
                range(1, 31),
                [r[field] for r in arm["history"]],
                lw=1.8,
                label=label,
                color=COLORS[i],
                ls=STYLES[i],
                marker=MARKERS[i],
                ms=4.2,
                markevery=[0, 10, 29],
            )
        ax.set_xticks([1, 5, 11, 15, 20, 25, 30])
        ax.set_xlim(0.5, 30.5)
        ax.margins(y=0.09)
    for ax in axes[-1]:
        ax.set_xlabel("Training epoch")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.985),
        frameon=False,
        fontsize=10,
        handlelength=3,
    )
    save(fig, folder / "training")


def render(manifest, replay, arms, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.hashsalt": "loss01",
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
        }
    )
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    weights(replay, folder)
    trajectories(manifest, arms, folder)
    rows = []
    for arm in arms.values():
        for row in arm["history"]:
            entry = {key: arm["config"][key] for key in ("beta", "condition")}
            entry["selected"] = row == arm["best"]
            entry.update({k: v for k, v in row.items() if not k.endswith("sha256")})
            tp = row["predicted_risk_count"] - row["risk_false_positives"]
            entry["risk_true_positives"] = tp
            entry["risk_recall"] = tp / (arm["config"]["validation_pairs"] - row["risk_negatives"])
            rows.append(entry)
    with (output / "epoch_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
