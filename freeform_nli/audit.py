"""Replay selection decisions without a GPU, and reconcile exports with the journal."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from .data import atomic_json, candidate_check, code_identity, digest, file_hash, normalized, read_jsonl, seed_for
from .prompts import GENERATION_PARAMETERS, VERIFICATION_PARAMETERS, generation_messages, parse_verification, verification_messages
from .store import Store


def validate_root(root, check_model=True):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if digest(manifest) != (root / "identity.sha256").read_text().strip():
        raise ValueError("Run manifest hash mismatch")
    if manifest["code"] != code_identity():
        raise ValueError("Implementation changed since prepare; preserve this run and prepare a new output")
    if check_model:
        for name, expected in manifest["model"]["hashes"].items():
            if file_hash(Path(manifest["model"]["path"]) / name) != expected:
                raise ValueError(f"Model changed: {name}")
    for job in manifest["jobs"]:
        folder = root / job["id"]
        job_manifest = json.loads((folder / "manifest.json").read_text())
        if digest(job_manifest) != job["manifest_hash"]:
            raise ValueError(f"Job manifest changed: {job['id']}")
        for path, expected in job_manifest["source_hashes"].items():
            if file_hash(path) != expected:
                raise ValueError(f"Input/reference file changed: {path}")
        for name, expected in job_manifest["prepared_hashes"].items():
            if file_hash(folder / name) != expected:
                raise ValueError(f"Prepared data changed: {job['id']}/{name}")
    return manifest


def verify_store(store):
    errors = []
    seen = defaultdict(set)
    recent = defaultdict(list)
    counts = Counter()
    accepted_pairs = set()
    attempts = list(store.db.execute("SELECT * FROM attempts ORDER BY id"))
    for attempt in attempts:
        attempt = dict(attempt)
        aid, pid, label = attempt["id"], attempt["premise_id"], attempt["label"]
        prefix = f"attempt {aid}: "
        premise = store.premises[pid]["premise"]
        calls = list(store.db.execute("SELECT * FROM calls WHERE attempt_id=? ORDER BY id", (aid,)))
        for call in calls:
            request = json.loads(call["request"])
            stage = call["stage"]
            messages = generation_messages(premise, label, recent[pid][-10:]) if stage == "generation" else verification_messages(premise, attempt["hypothesis"], store.config["mode"])
            parameters = GENERATION_PARAMETERS if stage == "generation" else VERIFICATION_PARAMETERS
            expected = {"messages": messages, "parameters": parameters,
                        "seed": seed_for(store.config["seed"], pid, label, aid, stage)}
            if request != expected:
                errors.append(prefix + f"{stage} request differs from frozen template/history")
            if call["response"] is not None and digest(json.loads(call["response"])) != call["response_hash"]:
                errors.append(prefix + "response hash mismatch")
        gen = store.latest_call(aid, "generation")
        if gen and gen["status"] == "responded":
            response = json.loads(gen["response"])
            if response.get("error_kind") == "context_overflow":
                hypothesis, reason = None, "generation_context_overflow"
            else:
                hypothesis, reason = candidate_check(response, premise, store.gold, seen[pid])
            if attempt["hypothesis"] != hypothesis:
                errors.append(prefix + "cleaned hypothesis mismatch")
            if hypothesis:
                seen[pid].add(normalized(hypothesis))
            if attempt["status"] in ("accepted", "rejected"):
                if reason:
                    if attempt["status"] != "rejected" or attempt["reason"] != reason:
                        errors.append(prefix + "precheck decision mismatch")
                    if store.latest_call(aid, "verification"):
                        errors.append(prefix + "a precheck rejection was sent to verifier")
                else:
                    verify = store.latest_call(aid, "verification")
                    if verify and verify["status"] == "responded":
                        response = json.loads(verify["response"])
                        pred, stage = None, None
                        if response.get("error_kind") == "context_overflow":
                            reason = "verification_context_overflow"
                        elif response.get("finish_reason") != "stop" or not isinstance(response.get("content"), str):
                            reason = "verification_truncated_or_empty"
                        else:
                            pred, stage, error = parse_verification(response["content"], store.config["mode"])
                            reason = "verification_" + error if error else (None if pred == label else "verification_label_mismatch")
                        expected = ("rejected" if reason else "accepted", reason, pred, stage)
                        actual = (attempt["status"], attempt["reason"], attempt["pred_label"], attempt["parse_stage"])
                        if actual != expected:
                            errors.append(prefix + "verification decision mismatch")
                    elif attempt["reason"] != "verification_retry_budget_exhausted":
                        errors.append(prefix + "no completed verification for a selection decision")
        elif attempt["status"] == "accepted":
            errors.append(prefix + "accepted without committed generation")
        if attempt["status"] == "accepted":
            pair = (pid, normalized(attempt["hypothesis"]))
            if pair in accepted_pairs or pair[1] in store.gold or attempt["pred_label"] != label:
                errors.append(prefix + "duplicate, gold overlap, or label mismatch")
            accepted_pairs.add(pair)
            recent[pid].append(attempt["hypothesis"])
            counts[label] += 1
    for slot in store.db.execute("SELECT * FROM slots"):
        actual_tries = store.db.execute("SELECT count(*) FROM attempts WHERE slot_id=?", (slot["id"],)).fetchone()[0]
        if actual_tries != slot["tries"] or slot["tries"] > 3:
            errors.append(f"slot {slot['id']}: attempt accounting mismatch")
        if slot["phase"] == "fill" and store.config["target_total"] is None:
            errors.append("Transfer slot in fixed per-premise mode")
    if store.generation_count() > store.summary["generation_budget"]:
        errors.append("Generation budget exceeded")
    for label, target in store.summary["class_targets"].items():
        if counts[label] > target:
            errors.append(f"Class quota exceeded: {label}")
    if store.config["target_total"] is None:
        for pid, premise in store.premises.items():
            for label, quota in premise["quotas"].items():
                n = store.db.execute("SELECT count(*) FROM attempts WHERE premise_id=? AND label=? AND status='accepted'", (pid, label)).fetchone()[0]
                if n > quota:
                    errors.append(f"Per-premise quota exceeded: {pid}/{label}")
    expected_accepted = [store.attempt_export(row) for row in attempts if row["status"] == "accepted"]
    if list(read_jsonl(store.path / "accepted.jsonl")) != expected_accepted:
        errors.append("accepted.jsonl differs from journal")
    originals = list(read_jsonl(store.path / "originals.jsonl"))
    provenance = list(read_jsonl(store.path / "source_rows.jsonl"))
    if originals != [row["original"] for row in provenance if row["original"] is not None]:
        errors.append("Retained originals differ from provenance")
    if any(row["original"] is not None and row["original"] != row["record"] for row in provenance):
        errors.append("Original record fields/values were changed")
    combined_expected = list(originals)
    for row in expected_accepted:
        row = dict(row)
        row["label"] = store.summary["output_label_values"][row["label"]]
        combined_expected.append(row)
    if list(read_jsonl(store.path / "combined.jsonl")) != combined_expected:
        errors.append("combined.jsonl differs from retained originals plus accepted synthetic")
    rejected = list(read_jsonl(store.path / "rejected.jsonl"))
    expected_rejected_ids = [row["id"] for row in attempts if row["status"] in ("rejected", "error", "interrupted")]
    if [row["attempt_id"] for row in rejected] != expected_rejected_ids:
        errors.append("rejected.jsonl differs from journal")
    for exported in rejected:
        attempt = store.attempt(exported["attempt_id"])
        if {key: exported[key] for key in store.attempt_export(attempt)} != store.attempt_export(attempt):
            errors.append(f"Rejected attempt {attempt['id']} fields differ from journal")
        calls = [dict(row) for row in store.db.execute("SELECT * FROM calls WHERE attempt_id=? ORDER BY id", (attempt["id"],))]
        for call in calls:
            for key in ("request", "response"):
                if call[key] is not None:
                    call[key] = json.loads(call[key])
        if exported["calls"] != calls:
            errors.append(f"Rejected attempt {attempt['id']} responses differ from journal")
    stats = store.stats()
    if json.loads((store.path / "stats.json").read_text()) != stats:
        errors.append("stats.json differs from journal")
    return {
        "dataset_id": store.name, "engineering_verified": not errors, "errors": errors,
        "execution_complete": stats["execution_complete"], "target_met": stats["target_met"],
        "complete": not errors and stats["execution_complete"] and stats["target_met"],
        "accepted": stats["accepted"], "accepted_by_label": stats["accepted_by_label"], "final_rows": stats["final_rows"],
        "shortfall_by_label": stats["shortfall_by_label"],
        "semantic_check": "same_frozen_model_agreement", "human_quality": "not_established",
        "exports": {name: file_hash(store.path / name) for name in ("originals.jsonl", "accepted.jsonl", "combined.jsonl", "rejected.jsonl", "stats.json")},
        "verified_at": time.time(),
    }


def verify_run(root, check_model=True):
    root = Path(root)
    manifest = validate_root(root, check_model)
    reports = []
    for job in manifest["jobs"]:
        store = Store(root / job["id"], readonly=True)
        try:
            report = verify_store(store)
            atomic_json(store.path / "verification.json", report)
            reports.append(report)
        finally:
            store.close()
    report = {
        "complete": all(item["complete"] for item in reports),
        "engineering_verified": all(item["engineering_verified"] for item in reports),
        "execution_complete": all(item["execution_complete"] for item in reports),
        "target_met": all(item["target_met"] for item in reports), "jobs": reports,
        "human_quality": "not_established", "identity": digest(manifest), "verified_at": time.time(),
    }
    atomic_json(root / "verification.json", report)
    return report
