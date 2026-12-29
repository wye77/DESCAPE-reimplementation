"""Local CPU cross-check against the upstream files at the repository root."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from descape.probe import DeltaProbeHead
from reimplementation.ablation import LayerSpan
from reimplementation.probe import Probe, spike_huber_loss
from reimplementation.probe_data import collect_greedy
from reimplementation.test_ablation import tiny_model

# This comparison never calls the upstream evaluation or dataset download code.
with patch.dict("sys.modules", {"scipy.stats": SimpleNamespace(spearmanr=None)}):
    from train_probe import DeltaStepDataset, ProbeTrainer


def check_collection():
    # Only the upstream dataset import and pretrained loaders need stand-ins.
    with patch.dict("sys.modules", {"datasets": SimpleNamespace(load_dataset=None)}):
        import collect_labels as official

    ids = torch.tensor([[1, 2, 3]])
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: ids, eos_token_id=-1)
    model = tiny_model()
    local = collect_greedy(model, ids, torch.ones_like(ids), LayerSpan(0, 1), 8, -1)
    with patch.object(official.AutoModelForCausalLM, "from_pretrained", return_value=model), \
            patch.object(official.AutoTokenizer, "from_pretrained", return_value=tokenizer):
        tokenizer.pad_token = "pad"
        collector = official.LabelCollector("offline", 0, 1, max_length=8, device="cpu")
        records = collector.collect_sample("offline")

    table = model.get_input_embeddings().weight.detach()
    dataset = DeltaStepDataset(records, table)
    features, labels = zip(*dataset.items)
    reference = torch.stack(features)
    actual = torch.cat([step.features[0] for step in local])
    # Official storage rounds only the hidden half to fp16 on this fp32 fixture.
    actual[:, :16] = actual[:, :16].half().float()
    targets = torch.cat([step.targets[0] for step in local])
    expected = torch.stack(labels)
    tokens = torch.cat([step.token_ids for step in local])
    torch.testing.assert_close(tokens, torch.tensor([r["top_ids"] for r in records]))
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=0)
    torch.testing.assert_close(targets, expected, atol=1e-5, rtol=0)
    print("Candidate IDs matched:", tokens.numel())
    print("Max feature error:", (actual - reference).abs().max().item())
    print("Max target error:", (targets - expected).abs().max().item())


def check_loss():
    head = DeltaProbeHead(32).eval()
    local = Probe(16).eval()
    local.first.load_state_dict(head.net[0].state_dict())
    local.second.load_state_dict(head.net[3].state_dict())
    local.output.load_state_dict(head.net[6].state_dict())
    trainer = SimpleNamespace(head=head, huber_delta=1.0)
    for size in (512, 32):
        features = torch.randn(size, 32)
        targets = torch.randn(size) * 3
        targets[0] = 60.0  # exp(120) would overflow direct float32 exponentiation.
        for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
            trainer.spike_weight = beta
            expected = ProbeTrainer._loss(trainer, features, targets)
            actual = spike_huber_loss(local(features), targets, beta=beta)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            reference = torch.autograd.grad(expected, tuple(head.parameters()))
            gradients = torch.autograd.grad(actual, tuple(local.parameters()))
            torch.testing.assert_close(gradients, reference, atol=0, rtol=0)
            for gradient in gradients:
                if not torch.isfinite(gradient).all():
                    raise ValueError("Nonfinite gradient")
    print("All ten loss and parameter-gradient checks matched exactly.")


if __name__ == "__main__":
    torch.manual_seed(42)
    check_collection()
    check_loss()
