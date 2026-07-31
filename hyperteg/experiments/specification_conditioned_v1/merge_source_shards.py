"""Merge independently evaluated fixed-VLM source shards without recomputation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runtime import FIXED_VLM_SOURCES
from .specification import final_structure_policy


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def _copy_jsonl(inputs: list[Path], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as destination:
        for source_dir in inputs:
            with (source_dir / "predictions" / output.name).open(encoding="utf-8") as source:
                for line in source:
                    destination.write(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge fixed-source specification-conditioned evaluation shards.")
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if _nonempty(args.output):
        raise SystemExit(f"Refusing to reuse non-empty output directory: {args.output}")

    manifests = [_read_json(path / "manifest.json") for path in args.shards]
    sources = [tuple(manifest.get("fixed_sources", [])) for manifest in manifests]
    if any(len(source) != 1 for source in sources):
        raise ValueError("Every shard must contain exactly one fixed VLM source.")
    observed_sources = tuple(source[0] for source in sources)
    if set(observed_sources) != set(FIXED_VLM_SOURCES) or len(set(observed_sources)) != len(observed_sources):
        raise ValueError(f"Expected exactly the five fixed sources; received {observed_sources}")
    if any(manifest.get("stored_task_label_used_for_inference") for manifest in manifests):
        raise ValueError("A shard declares stored task-label use during inference.")

    protocols = [_read_json(path / "protocol" / "image_disjoint_splits.json") for path in args.shards]
    if any(protocol != protocols[0] for protocol in protocols[1:]):
        raise ValueError("Image-disjoint split records differ across source shards.")

    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        merged_summary: dict[str, dict] = {}
        for source_dir in args.shards:
            merged_summary.update(_read_json(source_dir / "metrics" / f"{split}_summary.json"))
        expected_keys = {f"{dataset}|{source}" for dataset in ("totaltext", "ctw1500") for source in FIXED_VLM_SOURCES}
        if set(merged_summary) != expected_keys:
            raise ValueError(f"Incomplete merged {split} summary.")
        metrics_path = args.output / "metrics" / f"{split}_summary.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(merged_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _copy_jsonl(list(args.shards), args.output / "predictions" / f"{split}_rows.jsonl")

    protocol_path = args.output / "protocol" / "image_disjoint_splits.json"
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocols[0], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "experiment": "evispec_structured_constraints_v1",
        "description": "Merged deterministic source shards for the final EviSpec structured-constraint protocol.",
        "fixed_sources": list(FIXED_VLM_SOURCES),
        "source_shards": {source[0]: str(path) for source, path in zip(sources, args.shards)},
        "k_max": 20,
        "test_rows": sum(int(item.get("test_rows", 0)) for item in manifests),
        "validation_rows": sum(int(item.get("validation_rows", 0)) for item in manifests),
        "stored_task_label_used_for_inference": False,
        "query_strata_used_for_reporting_only": True,
        "structure_policy": final_structure_policy(),
        "candidate_level_training": False,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Merged {len(args.shards)} source shards into {args.output}")


if __name__ == "__main__":
    main()
