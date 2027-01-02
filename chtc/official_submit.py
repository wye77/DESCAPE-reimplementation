"""Prepare one isolated CPU experiment on the CHTC access point. Never submit here."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(folder, table):
    receipt = folder / "validation.json"
    plan = folder / "plan.json"
    if (
        checksum(receipt)
        != "d2e5853054f20c9fe9c3e14b94963969aebac3346a3c97e027e64304c8d63245"
    ):
        raise ValueError("Unexpected full01 receipt")
    report = json.loads(receipt.read_text())
    settings = report["collection"]["settings"]
    plan_id = digest(json.loads(plan.read_text()))
    if (
        plan_id != settings["plan_id"]
        or table.name != settings["table_name"]
        or table.stat().st_size != 2179989504
    ):
        raise ValueError("Unexpected plan or embedding table")
    archives = []
    manifests = []
    for index in range(60):
        path = folder / f"shard-{index:04d}.tar"
        with tarfile.open(path, "r:") as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
            if manifest["index"] != index or manifest["plan"] != plan_id:
                raise ValueError("Wrong archive " + path.name)
            for name, width in [
                ("hidden.bin", 14336),
                ("indices.bin", 24),
                ("token_ids.bin", 80),
                ("targets.bin", 40),
            ]:
                if archive.getmember(name).size != width * manifest["steps"]:
                    raise ValueError("Incorrect shape " + path.name)
        archives.append(path)
        manifests.append(digest(manifest))
    if digest([plan_id, manifests]) != report["identity"]:
        raise ValueError("Collection identity changed")
    inputs = [
        "official-code.tar",
        str(receipt),
        str(plan),
        "osdf:///chtc" + str(table),
    ] + list(map(str, archives))
    code_hash = checksum(Path("official-code.tar"))
    with Path("train.sub").open("x") as f:
        f.write(
            f"""universe = container
container_image = docker://pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel
executable = official_split.sh
arguments = {code_hash}
request_cpus = 4
request_memory = 24GB
request_disk = 28GB
requirements = (HasCHTCStaging == true)
should_transfer_files = YES
when_to_transfer_output = ON_SUCCESS
success_exit_code = 0
transfer_input_files = {", ".join(inputs)}
transfer_output_files = result.tar
transfer_output_remaps = "result.tar=official-split-$(Cluster).tar"
output = train-$(Cluster).out
error = train-$(Cluster).err
log = train-$(Cluster).log
queue 1
"""
        )
    print(
        "Verified 60 full01 manifests and table size. Full content checks run before training."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    build(args.folder.resolve(), args.table.absolute())
