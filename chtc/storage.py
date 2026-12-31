"""Standard-library disk preflight. Units are decimal GB. Never touches a model."""

import argparse
import json
import tarfile
from pathlib import Path


def estimate(
    config,
    archive_bytes=15_260_000_000,
    expanded_bytes=20_000_000_000,
    hidden_size=3584,
    vocabulary=152064,
):
    steps = config["num_samples"] * config["max_steps"]
    pairs = steps * config["top_k"]
    legacy = pairs * (8 * hidden_size + 12)
    table = vocabulary * hidden_size * 4
    compact = steps * (4 * hidden_size + 24) + 12 * pairs
    single = config["shard_size"] * config["max_steps"]
    shard_bytes = single * (4 * hidden_size + 24 + 12 * config["top_k"])
    # Include both downloaded tar and extracted payload, plus 8 GB of working space.
    model_job = archive_bytes + expanded_bytes + 8_000_000_000
    cache_job = table + 2 * compact + 8_000_000_000
    return {
        "max_steps": steps,
        "max_pairs": pairs,
        "legacy_bytes": legacy,
        "table_bytes": table,
        "shard_payload_bytes": shard_bytes,
        "all_shards_bytes": compact,
        "optimized_bytes": compact + table,
        "staging_bytes": archive_bytes + table,
        "home_per_run_bytes": compact + 1_000_000_000,
        "saving_percent": 100 * (1 - (compact + table) / legacy),
        "scratch_bytes": {
            "prepare": model_job + table,
            "collect": model_job + 2 * shard_bytes,
            "validate": cache_job,
            "train": cache_job,
            "generate": model_job + 1_000_000_000,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--archive-bytes", type=int, default=15_260_000_000)
    parser.add_argument("--expanded-gb", type=int, default=20)
    parser.add_argument("--check-tar", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.check_tar:
        source = Path("descape_inputs.tar")
        if source.stat().st_size != config["archive_bytes"]:
            raise ValueError("Unexpected archive size")
        total = 0
        with tarfile.open(source, "r|*") as archive:
            for member in archive:
                if member.isfile():
                    total += member.size
                if total > config["expanded_limit_bytes"]:
                    raise ValueError("Extracted inputs exceed the planned limit")
        print("Unpacked payload bytes:", total)
        return
    result = estimate(config, args.archive_bytes, args.expanded_gb * 10**9)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
