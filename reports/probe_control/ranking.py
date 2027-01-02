"""Compare alternatives within a single prefix on the common holdout."""

import csv
import io
import json
import numpy as np
import torch
from .verify_split import RUN, OUT, NAMES, FULL, save


def main():
    val = json.loads((FULL / "validation.json").read_text())
    with np.load(RUN / "validation.npz") as d:
        n = val["candidate_pairs"]
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).numpy()
        keep = np.isin(d["index"], perm[-int(0.2 * n) :]) & np.isin(
            d["group"], val["validation_groups"]
        )
        idx = d["index"][keep]
        _, prefix, counts = np.unique(
            idx // 10, return_inverse=True, return_counts=True
        )

        def matrix(field):
            x = np.full((len(counts), 10), np.nan)
            x[prefix, idx % 10] = d[field][keep]
            return x

        i, j = np.triu_indices(10, 1)

        def diffs(x):
            return x[:, i] - x[:, j]

        y = diffs(matrix("target"))
        valid = np.isfinite(y) & (y != 0)
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(
            [
                "head",
                "prefixes",
                "prefixes_with_orderable_pairs",
                "orderable_pairs",
                "prediction_ties",
                "pairwise_accuracy_half_credit_ties",
            ]
        )
        for name in NAMES:
            p = diffs(matrix(name))
            matches = (y[valid] * p[valid] > 0).sum()
            ties = (p[valid] == 0).sum()
            writer.writerow(
                [
                    name,
                    len(counts),
                    valid.any(axis=1).sum(),
                    valid.sum(),
                    ties,
                    (matches + ties * 0.5) / valid.sum(),
                ]
            )
        save(OUT / "pairwise.csv", out.getvalue().encode())
        print(out.getvalue())


if __name__ == "__main__":
    main()
