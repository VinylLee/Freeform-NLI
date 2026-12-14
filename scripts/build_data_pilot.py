#!/usr/bin/env python3
"""Build a tiny, traceable pilot from the user's SNLI and RTE source files."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from freeform_nli.data import atomic_json, file_hash, source_rows, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = []
    for dataset, role, count in [("snli", "labeled", 2), ("snli", "unlabeled", 1), ("rte", "labeled", 3)]:
        source = ROOT / "data" / dataset / (role + "_data.json")
        rows = []
        indices = []
        for index, record, error in source_rows(source):
            if error:
                raise ValueError(f"Malformed pilot source {source}:{index}")
            rows.append(record)
            indices.append(index)
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError(f"Too few pilot source rows: {source}")
        target = output / f"{dataset}_{role}.jsonl"
        write_jsonl(target, rows)
        selected.append({"source": str(source), "source_sha256": file_hash(source),
                         "source_indices": indices, "output": str(target), "output_sha256": file_hash(target),
                         "role": role, "rows": count})
    atomic_json(output / "sampling_manifest.json", {"selection": "first physical rows; engineering pilot only", "files": selected})
    jobs = [{"id": name, "mode": mode, "inputs": [
                {"path": f"{name}_{role}.jsonl", "role": role} for role in roles],
             "label_map": label_map, "per_label": 2, "seed": 42}
            for name, mode, roles, label_map in [
                ("snli", "three_way", ["labeled", "unlabeled"], {"0": "entailment", "1": "neutral", "2": "contradiction"}),
                ("rte", "binary", ["labeled"], {"0": "entailment", "1": "not_entailment"}),
            ]]
    atomic_json(output / "jobs.json", {"jobs": jobs})
    print(output / "jobs.json")


if __name__ == "__main__":
    main()
