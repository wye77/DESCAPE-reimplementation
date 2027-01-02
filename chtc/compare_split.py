"""CPU inference only. Replay the union of two archived validation partitions."""

from pathlib import Path
import hashlib
import json
import tarfile

import numpy as np
import torch
from descape.probe import DeltaProbeHead


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def head(path):
    p = torch.load(path, map_location="cpu", weights_only=True)
    if "probe_state" in p:
        assert p["span"] == [12, 18] and p["hidden_size"] == 3584
        names = {"first": "net.0", "second": "net.3", "output": "net.6"}
        state = {
            names[k.split(".")[0]] + "." + k.split(".")[1]: v
            for k, v in p["probe_state"].items()
        }
    else:
        assert p["config"]["probe_layer"] == 18 and p["config"]["input_dim"] == 7168
        state = p["head_state_dict"]
    model = DeltaProbeHead(7168).eval()
    model.load_state_dict(state, strict=True)
    assert all(torch.isfinite(v).all() for v in model.parameters())
    return model


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    assert torch.__version__.split("+")[0] == "2.11.0"
    val = json.loads(Path("validation.json").read_text())
    config = val["collection"]["settings"]
    plan = json.loads(Path("plan.json").read_text())
    assert digest(plan) == config["plan_id"]
    table = Path(config["table_name"])
    assert file_hash(table) == config["embedding_sha256"]
    embeddings = torch.from_file(
        str(table), size=152064 * 3584, dtype=torch.float32
    ).reshape(-1, 3584)
    checks = json.loads(Path("checks.json").read_text())
    models = {}
    for key, sha in checks.items():
        path = key + ".pt"
        assert file_hash(path) == sha
        models[key] = head(path)
    assert set(models) == {"grouped", "official", "released"}
    n = val["candidate_pairs"]
    assert n == 2073480
    selected = torch.randperm(n, generator=torch.Generator().manual_seed(42))[
        -int(n * 0.2) :
    ]
    mask = torch.zeros(n, dtype=torch.bool)
    mask[selected] = True
    outputs = {k: [] for k in [*models, "index", "group", "prompt", "target"]}
    manifests = []
    offset = 0
    for i in range(60):
        with tarfile.open(f"shard-{i:04d}.tar") as a:
            m = json.load(a.extractfile("manifest.json"))
            assert m["plan"] == config["plan_id"] and m["index"] == i
            manifests.append(digest(m))

            def load(name, dtype, width):
                buf = bytearray(a.extractfile(name + ".bin").read())
                assert hashlib.sha256(buf).hexdigest() == m["hashes"][name + ".bin"]
                return torch.frombuffer(buf, dtype=dtype).reshape(m["steps"], width)

            h = load("hidden", torch.float32, 3584)
            ids = load("token_ids", torch.int64, 10)
            labels = load("targets", torch.float32, 10)
            idx = load("indices", torch.int64, 3)
        count = labels.numel()
        keep = mask[offset : offset + count] | torch.isin(
            idx[:, 1], torch.tensor(val["validation_groups"])
        ).repeat_interleave(10)
        rows = torch.where(keep)[0]
        steps = rows // 10
        outputs["index"].append(rows + offset)
        outputs["target"].append(labels.flatten()[rows])
        outputs["prompt"].append(idx[steps, 0])
        outputs["group"].append(idx[steps, 1])
        for batch in rows.split(512):
            x = torch.cat((h[batch // 10], embeddings[ids.flatten()[batch]]), dim=1)
            for key, model in models.items():
                outputs[key].append(model(x))
        offset += count
        print(i, offset, flush=True)
    assert offset == n and digest([config["plan_id"], manifests]) == val["identity"]
    data = {k: torch.cat(v).numpy() for k, v in outputs.items()}
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(
        "validation.npz",
        **data,
        hashes=json.dumps(checks, sort_keys=True),
        identity=val["identity"],
    )


if __name__ == "__main__":
    main()
