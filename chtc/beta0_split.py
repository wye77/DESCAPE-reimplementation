"""One controlled run: the official trainer on full01 with beta 0. Everything else follows official_split."""

import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from chtc import official_split as base
from chtc.compare_split import head
from reimplementation.compact import CompactDataset, file_hash

RNG = "8ac823f27aaadeb1365db7ca0534a9bf79bb878c0f59f2bffde1bb0eaf9cd22f"
RELEASED = "ea78934be42b2a81af373c37654517b16740a83cd4781286556e111c931faa20"
WORKERS = 4


def gather(dataset, rows):
    """Features and targets for candidate rows, in the order given."""
    rows = torch.as_tensor(rows, dtype=torch.long)
    x = torch.empty(len(rows), 2 * dataset.hidden_size)
    y = torch.empty(len(rows))
    ends = torch.tensor(dataset.ends)
    shards = torch.searchsorted(ends, rows, right=True)
    for shard in shards.unique().tolist():
        where = torch.where(shards == shard)[0]
        start = dataset.ends[shard - 1] if shard else 0
        step, rank = (rows[where] - start) // dataset.k, (rows[where] - start) % dataset.k
        arrays = dataset.shards[shard]
        tokens = arrays["token_ids.bin"][step, rank]
        x[where] = torch.cat((arrays["hidden.bin"][step], dataset.embeddings[tokens]), 1)
        y[where] = arrays["targets.bin"][step, rank]
    return x, y


class BatchedPairs(base.LazyPairs):
    """Same rows in the same order as LazyPairs, fetched one batch at a time."""

    def __getitems__(self, rows):
        if self.dataset is None:
            self.dataset = CompactDataset(self.folder)
        x, y = gather(self.dataset, rows)
        return list(zip(x.unbind(0), y.unbind(0)))


def loader(*args, **kwargs):
    # Worker count changes speed only. The sampler draws the order in the main process.
    return torch.utils.data.DataLoader(*args, **{**kwargs, "num_workers": WORKERS})


def check_batched(dataset):
    rows = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(1))[:1024]
    x, y = gather(dataset, rows)
    for i, row in enumerate(rows.tolist()):
        a, b = dataset[row]
        base.require(torch.equal(a, x[i]) and torch.equal(b, y[i]), "Batched row mismatch")


def train(folder, dataset, output, rng):
    """Start from the beta 2 run's RNG state: same initial head, shuffles and dropout stream."""
    settings = dict(base.INIT, spike_weight=0.0)
    torch.set_rng_state(torch.load(rng, weights_only=True))
    with (
        patch.object(base, "INIT", settings),
        patch.object(base, "LazyPairs", BatchedPairs),
        patch.object(base.official, "DataLoader", loader),
    ):
        base.train(folder, dataset, output)


@torch.inference_mode()
def compare(dataset, val, output, released):
    """Predictions on the rows archived for the earlier comparison, in ascending row order."""
    n = len(dataset)
    keep = torch.zeros(n, dtype=torch.bool)
    keep[torch.randperm(n, generator=torch.Generator().manual_seed(42))[-int(n * 0.2) :]] = True
    idx = torch.cat([a["indices.bin"] for a in dataset.shards])
    keep |= torch.isin(idx[:, 1], torch.tensor(val["validation_groups"])).repeat_interleave(dataset.k)
    rows = torch.where(keep)[0]
    paths = dict(
        beta0=output / "probe_best.pt", beta0_final=output / "probe_final.pt", released=released
    )
    models = {k: head(p) for k, p in paths.items()}
    scores = {k: [] for k in models}
    targets = []
    for batch in rows.split(4096):
        x, y = gather(dataset, batch)
        targets.append(y)
        for k, model in models.items():
            scores[k].append(model(x))
    data = {k: torch.cat(v).numpy() for k, v in scores.items()}
    steps = rows // dataset.k
    data.update(
        index=rows.numpy(),
        prompt=idx[steps, 0].numpy(),
        group=idx[steps, 1].numpy(),
        target=torch.cat(targets).numpy(),
    )
    base.require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite output")
    hashes = json.dumps({k: file_hash(p) for k, p in paths.items()}, sort_keys=True)
    np.savez(output / "validation.npz", **data, hashes=hashes, identity=val["identity"])
    print("Compared", len(rows), "rows", hashes, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    for name in ("folder", "table", "rng", "released", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    val = base.source_check(args.folder / "validation.json")
    base.require(file_hash(args.rng) == RNG, "Wrong initial RNG state")
    base.require(file_hash(args.released) == RELEASED, "Wrong released head")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        base.stage(args.folder, args.table, folder, val)
        dataset = CompactDataset(folder)
        base.check_rows(dataset, val)
        check_batched(dataset)
        print("All rows verified. beta=0, threads", torch.get_num_threads(), "workers", WORKERS, flush=True)
        train(folder, dataset, args.output, args.rng)
        try:
            compare(dataset, val, args.output, args.released)
        except Exception as error:  # Never lose a finished training run to the comparison.
            (args.output / "compare_error.txt").write_text(repr(error))
            print("Comparison failed", repr(error), flush=True)


if __name__ == "__main__":
    main()
