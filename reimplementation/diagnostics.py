"""Offline cache verification and diagnostics for paired attribution measurements."""

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader

from .compact import CompactDataset, verify_alignment
from .train_probe import load_checkpoint, split_candidates


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Cannot summarize empty or nonfinite measurements")
    percentiles = np.percentile(values, [0, 1, 25, 50, 75, 99, 100])
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min_p01_p25_median_p75_p99_max": percentiles.tolist(),
        "negative": int((values < 0).sum()),
        "zero": int((values == 0).sum()),
        "positive": int((values > 0).sum()),
        "above_3": int((values > 3).sum()),
        "nonfinite": 0,
    }


def rank_correlation(predicted, targets):
    if len(targets) < 2 or np.ptp(predicted) == 0 or np.ptp(targets) == 0:
        return None
    return float(spearmanr(predicted, targets).statistic)


def weight_diagnostics(targets, settings):
    """Reproduce first-epoch weighting without fitting or changing the Probe."""
    generator = torch.Generator().manual_seed(settings["seed"])
    loader = DataLoader(
        targets, shuffle=True, batch_size=settings["batch_size"], generator=generator
    )
    max_shares = []
    effective_sizes = []
    for batch in loader:
        # Eq. (3) normalizes candidate weights within a shuffled batch.
        scaled = settings.get("beta", 2.0) * batch.clamp(min=0)
        proportions = torch.softmax(scaled, dim=0)
        max_shares.append(proportions.max().item())
        squared_share_sum = proportions.square().sum().item()
        effective_sizes.append(1.0 / squared_share_sum)
    return {
        "max_weight_share": describe(max_shares),
        "effective_batch_size": describe(effective_sizes),
    }


def validate_dataset(folder):
    dataset = CompactDataset(folder)
    verify_alignment(dataset)
    settings = dataset.metadata["settings"]
    training, validation, held_out = split_candidates(
        dataset, settings["val_ratio"], settings["seed"]
    )
    lengths = []
    groups = set()
    validation_prompts = 0
    labels = []
    for shard in dataset.shards:
        labels.append(shard["targets.bin"])
    for record in dataset.prompts:
        lengths.append(record["rows"] // dataset.k)
        groups.add(record["group"])
        if record["group"] in held_out:
            validation_prompts += 1

    measured = torch.cat(labels).reshape(-1)
    validation_targets = measured[validation.indices]
    training_targets = measured[training.indices]
    ranks = torch.arange(len(measured)) % dataset.k
    # A trivial baseline estimates the mean target for each strong-model rank.
    training_ranks = ranks[training.indices]
    validation_ranks = ranks[validation.indices]
    rank_means = []
    for rank in range(dataset.k):
        selected = training_targets[training_ranks == rank]
        rank_means.append(selected.double().mean().item())
    predictions = np.array(rank_means)[validation_ranks.numpy()]
    baseline = rank_correlation(predictions, validation_targets.numpy())
    weights = weight_diagnostics(training_targets, settings)
    group_counts = {}
    for prompt in dataset.prompts:
        group = str(prompt["group"])
        group_counts[group] = group_counts.get(group, 0) + prompt["rows"]

    return {
        "identity": dataset.identity,
        "collection": dataset.metadata,
        "training_weight_diagnostics": weights,
        "prompts": len(lengths),
        "steps": sum(lengths),
        "candidate_pairs": len(dataset),
        "groups": len(groups),
        "group_sizes": group_counts,
        "generation_lengths": lengths,
        "length_stats": describe(lengths),
        "at_step_cap": lengths.count(settings["max_steps"]),
        "eos_count": sum(record["eos"] for record in dataset.prompts),
        "labels": describe(measured.numpy()),
        "top1_labels": describe(measured[:: dataset.k].numpy()),
        "training_labels": describe(training_targets.numpy()),
        "validation_labels": describe(validation_targets.numpy()),
        "training_pairs": len(training),
        "validation_pairs": len(validation),
        "training_prompts": len(lengths) - validation_prompts,
        "validation_prompts": validation_prompts,
        "validation_groups": held_out,
        "rank_only_validation_rho": baseline,
        "mean_label_by_candidate_rank": rank_means,
        "all_features_and_targets_aligned": True,
        "nonfinite_count": 0,
    }


def approved_dataset(folder, report):
    """Recheck every artifact digest, including the file that binds IDs to labels."""
    dataset = CompactDataset(folder)
    if report["identity"] != dataset.identity or not report["all_features_and_targets_aligned"]:
        raise ValueError("Validation receipt does not cover these exact inputs")
    settings = dataset.metadata["settings"]
    training, validation, groups = split_candidates(
        dataset, settings["val_ratio"], settings["seed"]
    )
    if groups != report["validation_groups"] or len(training) != report["training_pairs"]:
        raise ValueError("Training and validation split differs from approved split")
    return dataset


@torch.no_grad()
def selected_diagnostics(dataset, checkpoint, report):
    """Recheck the saved winner on the same validation groups, without the LLM."""
    probe, metadata = load_checkpoint(checkpoint, "cpu")
    settings = dataset.metadata["settings"]
    training, validation, groups = split_candidates(
        dataset, settings["val_ratio"], settings["seed"]
    )
    if groups != metadata["validation_groups"] or metadata["collection"] != settings:
        raise ValueError("Checkpoint does not match collection or split")
    predictions = []
    measurements = []
    for features, labels in DataLoader(validation, batch_size=settings["batch_size"]):
        predictions.append(probe(features))
        measurements.append(labels)
    predicted = torch.cat(predictions).numpy()
    measured = torch.cat(measurements).numpy()
    rho = rank_correlation(predicted, measured)
    saved = metadata["metrics"]["spearman"]
    if (rho is None) != (saved is None):
        raise ValueError("Validation ranks changed when reloading the checkpoint")
    if rho is not None and abs(saved - rho) > 1e-4:
        raise ValueError("Reloaded checkpoint correlation does not match the epoch log")
    # A few long answers can dominate pooled rho. Preserve one result per group.
    held_out = set(groups)
    cursor = 0
    group_rhos = {}
    for group in held_out:
        group_rhos[str(group)] = []
    for record in dataset.prompts:
        if record["group"] not in held_out:
            continue
        end = cursor + record["rows"]
        group_rhos[str(record["group"])].append((cursor, end))
        cursor = end
    if cursor != len(measured):
        raise ValueError("Wrong number of validation predictions")
    for group, ranges in group_rhos.items():
        scores = []
        targets = []
        for start, end in ranges:
            scores.append(predicted[start:end])
            targets.append(measured[start:end])
        group_rhos[group] = rank_correlation(np.concatenate(scores), np.concatenate(targets))
    warnings = []
    if rho is None or rho <= 0:
        warnings.append("No defined positive validation correlation")
    baseline = report["rank_only_validation_rho"]
    if baseline is not None and rho is not None and rho <= baseline:
        warnings.append("Candidate rank baseline matches or exceeds Probe correlation")
    if report["validation_labels"]["above_3"] == 0:
        warnings.append("No validation targets above the risk threshold")
    return {
        "validation_group_rho": group_rhos,
        "selected_epoch": metadata["metrics"],
        "predictions": describe(predicted),
        "reloaded_spearman": rho,
        "top1_spearman": rank_correlation(predicted[:: dataset.k], measured[:: dataset.k]),
        "selection": "maximize defined validation Spearman; lower Huber if all undefined",
        "review_flags": warnings,
    }
