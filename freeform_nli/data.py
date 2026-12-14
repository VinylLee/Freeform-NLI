"""CPU-only preparation, immutable identities, quotas and candidate checks."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from .prompts import LABELS, MAX_HYPOTHESIS_WORDS

DEFAULT_MODEL = "/home/ubuntu/.cache/huggingface/hub/models--google--gemma-3-4b-it/snapshots/093f9f388b31de276ce2de164bdc2081324b9767"


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(dumps(value).encode("utf-8")).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(dumps(row) + "\n")
    temporary.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def seed_for(*parts):
    return int(digest(parts)[:15], 16) % (2**31)


def source_rows(path):
    """Keep physical line numbers for JSONL; preserve malformed records for audit."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        first = ""
        while True:
            character = stream.read(1)
            if not character or not character.isspace():
                first = character
                break
        stream.seek(0)
        if first == "[":
            values = json.load(stream)
            for index, value in enumerate(values, 1):
                yield index, value, None
        else:
            for index, line in enumerate(stream, 1):
                if not line.strip():
                    yield index, line.rstrip("\n"), "blank_line"
                    continue
                try:
                    yield index, json.loads(line), None
                except json.JSONDecodeError:
                    yield index, line.rstrip("\n"), "invalid_json"


def allocate_quotas(premise_ids, mode, seed=42, target_total=None, per_label=10):
    labels = LABELS[mode]
    if not premise_ids:
        raise ValueError("No valid premises in input")
    if per_label < 1 or (target_total is not None and target_total < 0):
        raise ValueError("Per-label quota must be positive and synthetic target nonnegative")
    if target_total is None:
        return {pid: {label: per_label for label in labels} for pid in premise_ids}
    result = {pid: {label: 0 for label in labels} for pid in premise_ids}
    order = list(premise_ids)
    random.Random(seed_for(seed, "quota")).shuffle(order)
    label_order = list(labels)
    random.Random(seed_for(seed, "labels")).shuffle(label_order)
    cursor = 0
    for index, label in enumerate(label_order):
        count = target_total // len(labels) + (index < target_total % len(labels))
        quotient, remainder = divmod(count, len(order))
        for pid in order:
            result[pid][label] = quotient
        for offset in range(remainder):
            result[order[(cursor + offset) % len(order)]][label] += 1
        cursor = (cursor + remainder) % len(order)
    return result


def job_sources(config):
    return config.get("inputs") or [{"path": config["input"], "role": config.get("role", "labeled")}]


def original_label(record, config):
    value = record.get("label")
    if isinstance(value, str):
        label = value.strip().lower().replace(" ", "_")
        if label in LABELS[config["mode"]]:
            return label
    mapped = config.get("label_map", {}).get(str(value))
    return mapped if mapped in LABELS[config["mode"]] else None


def inspect_job(config):
    premises, provenance, gold, invalid = {}, [], {}, Counter()
    original_keys, original_counts, original_errors, gold_types = set(), Counter(), Counter(), set()
    original_duplicates = 0
    for source in job_sources(config):
        path, role = source["path"], source["role"]
        for index, record, error in source_rows(path):
            if not isinstance(record, dict):
                error = error or "not_an_object"
            hypothesis = record.get("hypothesis") if isinstance(record, dict) else None
            if role == "labeled" and isinstance(hypothesis, str) and normalized(hypothesis):
                gold.setdefault(normalized(hypothesis), []).append({"file": path, "row": index})
            premise = record.get("premise") if isinstance(record, dict) else None
            pid = None
            if not error:
                if not isinstance(premise, str) or not normalized(premise):
                    error = "missing_or_empty_premise"
                elif any(ord(c) < 32 and c not in "\n\r\t" for c in premise):
                    error = "control_character_in_premise"
                else:
                    key = normalized(premise)
                    pid = digest(key)
                    if pid not in premises:
                        premises[pid] = {
                            "premise_id": pid, "premise": " ".join(unicodedata.normalize("NFC", premise).split()),
                            "source_index": index, "source_file": path, "source_role": role,
                            "source_id": record.get("id", record.get("pair_id", index)),
                        }
            original, original_error, original_status = None, None, "invalid"
            if pid:
                semantic = original_label(record, config) if role == "labeled" else None
                if role == "labeled" and (not isinstance(hypothesis, str) or not normalized(hypothesis)):
                    original_error = "labeled_missing_hypothesis"
                elif role == "labeled" and semantic is None:
                    original_error = "labeled_missing_or_unmapped_label"
                else:
                    original_key = (role, pid, normalized(hypothesis) if isinstance(hypothesis, str) else None,
                                    semantic if role == "labeled" else dumps(record.get("label")))
                    if original_key in original_keys:
                        original_duplicates += 1
                        original_status = "duplicate"
                    else:
                        original_keys.add(original_key)
                        # Preserve every original field/value, including simulated-unlabeled placeholders.
                        # Role and provenance live in source_rows.jsonl, not in the original record.
                        original = dict(record)
                        original_status = "retained"
                        original_counts[role] += 1
                        if role == "labeled":
                            gold_types.add(type(record["label"]).__name__)
            if error:
                invalid[error] += 1
            if original_error:
                original_errors[original_error] += 1
            provenance.append({"source_file": path, "source_role": role, "source_index": index,
                               "premise_id": pid, "error": error, "original_error": original_error,
                               "original_status": original_status, "original": original, "record": record})
    reference_audit = []
    for path in config["reference_files"]:
        for index, record, error in source_rows(path):
            hypothesis = record.get("hypothesis") if isinstance(record, dict) else None
            valid = isinstance(hypothesis, str) and bool(normalized(hypothesis))
            reference_audit.append({"file": path, "row": index, "error": error if error else (None if valid else "missing_hypothesis")})
            if valid:
                gold.setdefault(normalized(hypothesis), []).append({"file": path, "row": index})
    base_count = sum(original_counts.values())
    synthetic_target = None if config["target_total"] is None else config["target_total"] - base_count
    if synthetic_target is not None and synthetic_target < 0:
        raise ValueError(f"Final target {config['target_total']} is smaller than retained originals {base_count}; originals are not dropped")
    quotas = allocate_quotas(list(premises), config["mode"], config["seed"], synthetic_target, config["per_label"])
    for pid, row in premises.items():
        row["quotas"] = quotas[pid]
    targets = {label: sum(q[label] for q in quotas.values()) for label in LABELS[config["mode"]]}
    summary = {
        "source_rows": len(provenance), "valid_rows": sum(row["premise_id"] is not None for row in provenance),
        "unique_premises": len(premises), "invalid_reasons": dict(invalid),
        "duplicate_premise_rows": sum(row["premise_id"] is not None for row in provenance) - len(premises),
        "gold_hypotheses": len(gold), "class_targets": targets,
        "synthetic_target": sum(targets.values()), "target_total": base_count + sum(targets.values()),
        "original_count": base_count, "original_labeled_count": original_counts["labeled"],
        "original_unlabeled_count": original_counts["unlabeled"], "original_duplicate_rows": original_duplicates,
        "original_errors": dict(original_errors),
    }
    encoding = {label: label for label in LABELS[config["mode"]]}
    if gold_types == {"int"}:
        encoding = {label: int(value) for value, label in config["label_map"].items()}
        if set(encoding) != set(LABELS[config["mode"]]):
            raise ValueError("Integer gold labels require a complete label_map")
    elif len(gold_types) > 1:
        raise ValueError("Mixed original label types; supply a consistently encoded input")
    summary["output_label_values"] = encoding
    summary["generation_budget"] = 3 * summary["synthetic_target"]
    return list(premises.values()), provenance, [{"key": key, "sources": sources} for key, sources in sorted(gold.items())], reference_audit, summary


def model_identity(path):
    path = Path(path).resolve()
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "gemma3" or config.get("text_config", {}).get("hidden_size") != 2560:
        raise ValueError("Expected a local Gemma-3-4B model snapshot")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    names = set(index["weight_map"].values())
    names.update(p.name for p in path.iterdir() if p.suffix == ".json" and p.name != "chat_template.json")
    names.update(["tokenizer.model", "chat_template.json"])
    hashes = {name: file_hash(path / name) for name in sorted(names) if (path / name).is_file()}
    for name in set(index["weight_map"].values()):
        if name not in hashes:
            raise ValueError(f"Missing model shard: {name}")
    return {"name": "google/gemma-3-4b-it", "revision": path.name, "path": str(path), "hashes": hashes, "dtype": "bfloat16"}


def code_identity():
    root = Path(__file__).resolve().parent.parent
    files = [root / "generate_nli.py", *sorted((root / "freeform_nli").glob("*.py"))]
    return {str(path.relative_to(root)): file_hash(path) for path in files}


def clean_hypothesis(text):
    text = unicodedata.normalize("NFC", text).strip()
    for left, right in [('"', '"'), ("'", "'"), ("“", "”")]:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[1:-1].strip()
            break
    return text


def candidate_check(response, premise, gold, seen):
    if not isinstance(response, dict):
        return None, "generation_missing_response"
    text = response.get("content")
    if not isinstance(text, str):
        return None, "generation_missing_text"
    hypothesis = clean_hypothesis(text)
    if response.get("finish_reason") != "stop":
        return hypothesis, "generation_truncated"
    if not hypothesis:
        return hypothesis, "empty_hypothesis"
    if len(hypothesis.splitlines()) > 1:
        return hypothesis, "multiline_output"
    if re.match(r"^(hypothesis|answer|label|explanation|reasoning|target relation)\s*:", hypothesis, re.I):
        return hypothesis, "explanation_or_prefix"
    if len(hypothesis.split()) > MAX_HYPOTHESIS_WORDS:
        return hypothesis, "hypothesis_too_long"
    if not re.search(r"[A-Za-z]", hypothesis) or normalized(hypothesis).rstrip(".!?") in {
        "entailment", "not_entailment", "not entailment", "neutral", "contradiction",
    }:
        return hypothesis, "degenerate_output"
    if re.search(r"\b(\w+)(?:\s+\1){4,}\b", hypothesis, re.I) or any(ord(c) < 32 for c in hypothesis):
        return hypothesis, "degenerate_output"
    key = normalized(hypothesis)
    if key == normalized(premise):
        return hypothesis, "copies_premise"
    if key in gold:
        return hypothesis, "gold_hypothesis_duplicate"
    if key in seen:
        return hypothesis, "synthetic_duplicate"
    return hypothesis, None
