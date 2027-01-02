"""Offline, synthetic rows: speed changes keep the official result, and beta is the only change."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from chtc import beta0_split as run
from chtc import official_split as base
from reimplementation.artifacts import needs

D = 16


class Small(torch.utils.data.Dataset):
    """In-memory stand-in with CompactDataset's layout."""

    def __init__(self):
        g = torch.Generator().manual_seed(3)
        self.k, self.hidden_size = 10, D
        self.embeddings = torch.randn(50, D, generator=g)
        self.shards = []
        for steps in (70, 45, 90):
            self.shards.append({
                "hidden.bin": torch.randn(steps, D, generator=g),
                "token_ids.bin": torch.randint(0, 50, (steps, 10), generator=g),
                "targets.bin": 5 * torch.randn(steps, 10, generator=g),
            })
        self.ends = [700, 1150, 2050]

    def __len__(self):
        return 2050

    __getitem__ = base.CompactDataset.__getitem__


class SlowPairs(base.LazyPairs):
    def __getstate__(self):  # Carry the synthetic rows into spawned loader workers.
        return self.__dict__


class FastPairs(run.BatchedPairs):
    __getstate__ = SlowPairs.__getstate__


def fit(dataset, pairs, beta, loader=None):
    torch.manual_seed(9)
    head = run.base.official.DeltaProbeHead(2 * D)
    trainer = object.__new__(base.official.ProbeTrainer)
    trainer.__dict__.update(
        device="cpu", head=head, huber_delta=1.0, spike_weight=beta, hidden_dim=D,
        probe_layer=18, factual_layers=[18], embed_weight=None, train_losses=[], val_losses=[],
        val_rhos=[], optim=torch.optim.AdamW(head.parameters(), lr=3e-4),
    )
    first = head.net[0].weight.clone()
    with patch.object(base.official, "DeltaStepDataset", lambda *a: pairs), patch.object(
        base.official, "DataLoader", loader or base.official.DataLoader
    ):
        trainer.train(pairs, num_epochs=2, batch_size=512)
    return first, torch.cat([p.detach().flatten() for p in head.parameters()]), trainer.val_rhos


class Beta0(unittest.TestCase):
    def test_gather(self):
        run.check_batched(Small())

    def test_same_result_as_official_loading(self):
        ds = Small()
        slow = fit(ds, SlowPairs("x", ds), 0.0)
        fast = fit(ds, FastPairs("x", ds), 0.0, run.loader)
        spiked = fit(ds, FastPairs("x", ds), 2.0, run.loader)
        self.assertTrue(torch.equal(slow[1], fast[1]))
        self.assertEqual(slow[2], fast[2])
        self.assertTrue(torch.equal(fast[0], spiked[0]))
        self.assertFalse(torch.equal(fast[1], spiked[1]))

    @needs("outputs/official_split01/initial_cpu_rng.pt")
    def test_only_beta_changes(self):
        seen = {}

        def capture(folder, dataset, output):
            seen.update(base.INIT, fit=dict(base.FIT), rng=torch.get_rng_state())

        before = dict(base.INIT)
        rng = Path("outputs/official_split01/initial_cpu_rng.pt")
        self.assertEqual(run.file_hash(rng), run.RNG)
        # The saved Linux state can only be restored by a generator of the same size.
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            with patch.object(base, "train", capture):
                run.train(Path(tmp), None, Path(tmp) / "out", rng)
        self.assertTrue(torch.equal(seen.pop("rng"), torch.load(rng, weights_only=True)))
        self.assertEqual(seen.pop("fit"), dict(num_epochs=30, batch_size=512, val_ratio=0.2))
        self.assertEqual({k for k in seen if seen[k] != before[k]}, {"spike_weight"})
        self.assertEqual((seen["spike_weight"], base.INIT), (0.0, before))


if __name__ == "__main__":
    unittest.main()
