"""Read-only first-epoch loss diagnostics. No model, fitting or output files."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def huber_constant(targets, mass):
    """Solve sum_i mass_i * clip(c - y_i, -1, 1) = 0 by bisection."""
    low = targets.min().item()
    high = targets.max().item()
    for _ in range(55):
        midpoint = (low + high) / 2
        slope = torch.dot(mass, (midpoint - targets).clamp(-1, 1))
        if slope < 0:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2


def replay(labels, seed, batch_size):
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(labels, shuffle=True, batch_size=batch_size, generator=generator)
    batches = list(loader)
    targets = torch.cat(batches).double()
    if not torch.isfinite(targets).all():
        raise ValueError("Nonfinite training targets")
    results = []
    for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
        masses = []
        shares = []
        sizes = []
        for batch in batches:
            probabilities = torch.softmax(beta * batch.clamp(min=0), dim=0)
            shares.append(probabilities.max().item())
            sizes.append(1 / probabilities.square().sum().item())
            masses.append(probabilities.double())
        # Each optimizer update counts once, including the short last batch.
        mass = torch.cat(masses) / len(batches)
        results.append({
            "beta": beta,
            "batches": len(batches),
            "last_batch": len(batches[-1]),
            "mean_max_share": sum(shares) / len(shares),
            "mean_effective_size": sum(sizes) / len(sizes),
            "mass_above_3": mass[targets > 3].sum().item(),
            "slope_at_zero": torch.dot(mass, (-targets).clamp(-1, 1)).item(),
            "constant_optimum": huber_constant(targets, mass),
        })
    return results


def from_cache(folder):
    from reimplementation.diagnostics import approved_dataset
    from reimplementation.train_probe import split_candidates

    report = json.loads((folder / "validation.json").read_text())
    dataset = approved_dataset(folder, report)
    settings = dataset.metadata["settings"]
    seed = settings["seed"]
    training, validation, groups = split_candidates(dataset, settings["val_ratio"], seed)
    if len(validation) != report["validation_pairs"] or settings["delta"] != 1:
        raise ValueError("Unexpected split or Huber threshold")
    labels = torch.cat([shard["targets.bin"] for shard in dataset.shards]).flatten()
    return {
        "identity": dataset.identity,
        "validation_groups": groups,
        "training_pairs": len(training),
        "validation_pairs": len(validation),
        "results": replay(labels[training.indices], seed, settings["batch_size"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", help="Extracted validated cache")
    args = parser.parse_args()
    if args.folder is None:
        labels = torch.full((512,), -2.0)
        labels[0] = 10
        output = {"synthetic": True, "results": replay(labels, 42, 512)}
    else:
        output = from_cache(args.folder)
    print(json.dumps(output, indent=2, allow_nan=False))
