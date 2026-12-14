from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sqlite3
import time

import pytest

from freeform_nli.audit import validate_root, verify_run
from freeform_nli.cli import configs_from_args, prepare_run
from freeform_nli.data import allocate_quotas, candidate_check, digest, dumps, inspect_job, normalized, read_jsonl
from freeform_nli.engine import run_stores
from freeform_nli.prompts import parse_verification, verification_messages
from freeform_nli.store import Store


def response(content, finish="stop"):
    return {"content": content, "finish_reason": finish, "prompt_tokens": 25, "completion_tokens": 5}


class FakePool:
    def __init__(self, function=None):
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.requests = []
        self.function = function or self.answer
        self.active = set()

    @staticmethod
    def answer(request):
        text = request["messages"][0]["content"]
        if text.startswith("Task:"):
            label = re.findall(r"Target relation: (\w+)", text)[-1]
            return response(f"A {label.replace('_', ' ')} example numbered {request['seed']} is described.")
        hypothesis = text.split("Hypothesis: ", 1)[1].splitlines()[0]
        label = next(label for label in ("not_entailment", "entailment", "neutral", "contradiction") if label.replace("_", " ") + " example" in hypothesis)
        return response("Answer: " + label)

    def submit(self, worker, request):
        self.requests.append((worker, request))
        return self.executor.submit(self.function, request)

    def close(self):
        self.executor.shutdown()


def make_config(tmp_path, name="test", mode="three_way", per_label=1, target_total=None, rows=None, references=()):
    path = tmp_path / (name + ".jsonl")
    rows = rows if rows is not None else [
        {"id": f"s{i}", "premise": f"Person number {i} is reading a book.", "hypothesis": f"Gold hypothesis number {i}.", "label": 0}
        for i in range(3)
    ]
    path.write_text("\n".join(dumps(row) for row in rows) + "\n")
    return {"id": name, "input": str(path), "mode": mode, "reference_files": list(references),
            "per_label": per_label, "target_total": target_total, "seed": 42,
            "label_map": {"0": "entailment", "1": "not_entailment"} if mode == "binary" else {"0": "entailment", "1": "neutral", "2": "contradiction"}}


def prepared(tmp_path, configs=None):
    configs = configs or [make_config(tmp_path)]
    root = tmp_path / "run"
    prepare_run(configs, root, identity={"path": str(tmp_path), "hashes": {}, "revision": "test"})
    stores = [Store(root / config["id"]) for config in configs]
    return root, stores


def run_fake(stores, parallel="serial", workers=1, function=None, stop_after=None):
    pool = FakePool(function)
    try:
        result = run_stores(stores, pool, workers, parallel, stop_after)
        return result, pool.requests
    finally:
        pool.close()


@pytest.mark.parametrize("text,mode,label,stage", [
    ("Some reasoning.\nANSWER: Entailment", "three_way", "entailment", "answer_line"),
    ("Answer: neutral\nAnswer: contradiction", "three_way", "contradiction", "answer_line"),
    ("Answer: not entailment", "binary", "not_entailment", "answer_line"),
    ("Answer: not_entailment", "binary", "not_entailment", "answer_line"),
    ("The relation is NOT ENTAILMENT.", "binary", "not_entailment", "fallback"),
    ("not_entailment", "binary", "not_entailment", "fallback"),
    ("The relation is neutral, definitely neutral.", "three_way", "neutral", "fallback"),
    ("entailment or contradiction", "three_way", None, "fallback"),
    ("Answer: entailment or contradiction", "three_way", None, "fallback"),
    ("Answer: neutral", "binary", None, "answer_line"),
    ("not entailment", "three_way", None, "fallback"),
    ("entailments are possible", "three_way", None, "fallback"),
    ("Answer:\nentailment\nneutral", "three_way", None, "fallback"),
    ("not entailment and entailment", "binary", None, "fallback"),
    ("Not   entailment", "binary", "not_entailment", "fallback"),
])
def test_parser(text, mode, label, stage):
    actual, actual_stage, error = parse_verification(text, mode)
    assert (actual, actual_stage) == (label, stage)
    assert bool(error) == (label is None)


def test_verifier_is_zero_shot_and_independent():
    messages = verification_messages("PREMISE_SENTINEL", "HYPOTHESIS_SENTINEL", "binary")
    assert len(messages) == 1
    text = messages[0]["content"]
    assert "Target relation" not in text and "Previously accepted" not in text and "Examples:" not in text
    assert "not_entailment:" in text and "contradiction:" not in text and "neutral:" not in text


def test_dedup_collects_all_gold_and_keeps_provenance(tmp_path):
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps([{"hypothesis": "Reference gold."}]))
    config = make_config(tmp_path, rows=[
        {"premise": "A PERSON is walking.", "hypothesis": "First gold."},
        {"premise": " A person   is walking. ", "hypothesis": "Second gold."},
        {"hypothesis": "Gold even without a premise."},
        "invalid object", {"premise": "Another person is running."},
    ], references=[str(reference)])
    premises, provenance, gold, _, summary = inspect_job(config)
    assert summary["unique_premises"] == 2 and summary["valid_rows"] == 3
    assert summary["duplicate_premise_rows"] == 1
    assert summary["gold_hypotheses"] == 4
    assert provenance[0]["premise_id"] == provenance[1]["premise_id"]
    assert len(premises) == 2
    assert normalized("Second gold.") in {row["key"] for row in gold}


def test_json_array_and_malformed_jsonl(tmp_path):
    config = make_config(tmp_path)
    Path(config["input"]).write_text('[{"premise":"A dog runs."}]')
    assert inspect_job(config)[-1]["unique_premises"] == 1
    Path(config["input"]).write_text('{"premise":"A dog runs."}\nnot json\n\n')
    summary = inspect_job(config)[-1]
    assert summary["invalid_reasons"] == {"invalid_json": 1, "blank_line": 1}


@pytest.mark.parametrize("mode", ["three_way", "binary"])
@pytest.mark.parametrize("total", [1, 2, 8, 31, 32000])
def test_quota_balances_total_and_classes(mode, total):
    quotas = allocate_quotas([str(i) for i in range(4000)], mode, target_total=total)
    per_premise = [sum(q.values()) for q in quotas.values()]
    per_label = [sum(q[label] for q in quotas.values()) for label in next(iter(quotas.values()))]
    assert sum(per_premise) == total
    assert max(per_premise) - min(per_premise) <= 1
    assert max(per_label) - min(per_label) <= 1


def test_default_ten_per_class():
    assert allocate_quotas(["a"], "three_way")["a"] == {"entailment": 10, "neutral": 10, "contradiction": 10}


@pytest.mark.parametrize("content,finish,reason", [
    ("", "stop", "empty_hypothesis"),
    ("A dog runs.\nExplanation: yes", "stop", "multiline_output"),
    ("Hypothesis: A dog runs.", "stop", "explanation_or_prefix"),
    ("entailment", "stop", "degenerate_output"),
    ("word " * 81, "stop", "hypothesis_too_long"),
    ("a a a a a", "stop", "degenerate_output"),
    ("A dog runs.", "length", "generation_truncated"),
    (" A PERSON walks. ", "stop", "copies_premise"),
    (" GOLD hypothesis. ", "stop", "gold_hypothesis_duplicate"),
    ("Existing synthetic.", "stop", "synthetic_duplicate"),
])
def test_candidate_rejections(content, finish, reason):
    _, actual = candidate_check(response(content, finish), "A person walks.", {normalized("Gold hypothesis.")}, {normalized("Existing synthetic.")})
    assert actual == reason


def test_clean_outer_quotes():
    assert candidate_check(response('"A dog runs."'), "A person walks.", set(), set()) == ("A dog runs.", None)


@pytest.mark.parametrize("parallel,workers", [("serial", 1), ("files", 2), ("premises", 3)])
def test_end_to_end_independent_files_and_offline_replay(tmp_path, parallel, workers):
    configs = [make_config(tmp_path, "three"), make_config(tmp_path, "two", "binary")]
    root, stores = prepared(tmp_path, configs)
    try:
        result, requests = run_fake(stores, parallel, workers)
        assert not result["paused"]
        report = verify_run(root)
        assert report["complete"], report
        assert [job["accepted"] for job in report["jobs"]] == [9, 6]
        assert {worker for worker, _ in requests} == set(range(workers))
        for store in stores:
            assert store.stats()["generation_attempts"] == store.stats()["accepted"]
    finally:
        for store in stores:
            store.close()


def test_resume_does_not_repeat_accepted_calls(tmp_path):
    root, stores = prepared(tmp_path)
    try:
        result, _ = run_fake(stores, stop_after=2)
        assert result["paused"]
        before = [tuple(row) for row in stores[0].db.execute("SELECT id,response_hash FROM calls ORDER BY id")]
        accepted_before = list(read_jsonl(stores[0].path / "accepted.jsonl"))
        run_fake(stores)
        assert verify_run(root)["complete"]
        after = [tuple(row) for row in stores[0].db.execute("SELECT id,response_hash FROM calls ORDER BY id LIMIT ?", (len(before),))]
        assert before == after
        assert list(read_jsonl(stores[0].path / "accepted.jsonl"))[:2] == accepted_before
        assert stores[0].generation_count() == 9
    finally:
        stores[0].close()


@pytest.mark.parametrize("point", ["generation_started", "generation_committed", "verification_started", "verification_committed"])
def test_crash_recovery_at_commit_boundaries(tmp_path, point):
    root, stores = prepared(tmp_path)
    store = stores[0]
    try:
        slot = store.next_slot(lambda pid: True)
        aid = store.new_attempt(slot)
        cid, request = store.begin_call(aid, "generation")
        if point != "generation_started":
            store.record_response(cid, FakePool.answer(request))
        if point.startswith("verification"):
            assert store.process_generation(aid)
            cid, request = store.begin_call(aid, "verification")
            if point == "verification_committed":
                store.record_response(cid, FakePool.answer(request))
        run_fake(stores)
        report = verify_run(root)
        assert report["complete"], report
        assert store.generation_count() == (10 if point == "generation_started" else 9)
        if point == "verification_started":
            assert store.db.execute("SELECT count(*) FROM calls WHERE attempt_id=? AND stage='verification'", (aid,)).fetchone()[0] == 2
    finally:
        store.close()


def test_duplicate_and_all_rejection_budget(tmp_path):
    config = make_config(tmp_path, target_total=8)
    root, stores = prepared(tmp_path, [config])
    try:
        run_fake(stores, function=lambda request: response("Gold hypothesis number 0."))
        stats = stores[0].stats()
        assert stats["generation_attempts"] == 15
        assert stats["verification_calls"] == 0 and stats["accepted"] == 0
        assert stats["execution_complete"] and not stats["target_met"]
        assert len(list(read_jsonl(stores[0].path / "rejected.jsonl"))) == 15
        report = verify_run(root)
        assert report["engineering_verified"] and not report["complete"]
    finally:
        stores[0].close()


def test_transfers_fill_deficit_within_budget(tmp_path):
    config = make_config(tmp_path, target_total=15)
    root, stores = prepared(tmp_path, [config])
    def model(request):
        text = request["messages"][0]["content"]
        if text.startswith("Task:") and "Now generate for the following input:\nPremise: Person number 0 " in text:
            return response("entailment")
        return FakePool.answer(request)
    try:
        run_fake(stores, "premises", 2, function=model)
        report = verify_run(root)
        assert report["complete"], report
        assert stores[0].generation_count() <= 36
        assert stores[0].db.execute("SELECT count(*) FROM slots WHERE phase='fill'").fetchone()[0] > 0
    finally:
        stores[0].close()


def test_verification_mismatch_ambiguity_and_truncation_retained(tmp_path):
    root, stores = prepared(tmp_path, [make_config(tmp_path, "two", "binary")])
    def model(request):
        if request["messages"][0]["content"].startswith("Task:"):
            return FakePool.answer(request)
        return response("entailment and not_entailment")
    try:
        run_fake(stores, function=model)
        stats = stores[0].stats()
        assert stats["accepted"] == 0 and stats["generation_attempts"] == 18
        assert stats["rejection_and_error_reasons"] == {"verification_ambiguous_labels": 18}
        assert verify_run(root)["engineering_verified"]
    finally:
        stores[0].close()


def test_lost_verifier_retries_same_candidate(tmp_path):
    root, stores = prepared(tmp_path)
    once = [False]
    def model(request):
        if not request["messages"][0]["content"].startswith("Task:") and not once[0]:
            once[0] = True
            raise RuntimeError("simulated worker error")
        return FakePool.answer(request)
    try:
        with pytest.raises(RuntimeError, match="simulated"):
            run_fake(stores, function=model)
        assert stores[0].generation_count() == 1
        run_fake(stores)
        assert stores[0].generation_count() == 9
        assert verify_run(root)["complete"]
    finally:
        stores[0].close()


def test_changed_inputs_and_tampered_exports_detected(tmp_path):
    root, stores = prepared(tmp_path)
    try:
        run_fake(stores)
        assert verify_run(root)["complete"]
        accepted = stores[0].path / "accepted.jsonl"
        accepted.write_text(accepted.read_text().replace("example", "tampered"))
        assert not verify_run(root)["engineering_verified"]
        source = Path(stores[0].config["input"])
        source.write_text(source.read_text() + "\n")
        with pytest.raises(ValueError, match="Input/reference file changed"):
            validate_root(root)
    finally:
        stores[0].close()


def test_labeled_and_unlabeled_originals_retained_unchanged(tmp_path):
    config = make_config(tmp_path, rows=[
        {"premise": "A dog runs.", "hypothesis": "An animal runs.", "label": 0, "weight": 1.0},
        {"premise": "A dog runs.", "hypothesis": "The dog runs fast.", "label": 1, "weight": 1.0},
    ])
    unlabeled = tmp_path / "unlabeled.json"
    original = {"premise": "A dog runs.", "hypothesis": "A dog runs.", "label": 0, "weight": 0.01}
    unlabeled.write_text(dumps(original) + "\n")
    config["inputs"] = [{"path": config.pop("input"), "role": "labeled"}, {"path": str(unlabeled), "role": "unlabeled"}]
    config["target_total"] = 9
    root, stores = prepared(tmp_path, [config])
    try:
        assert stores[0].summary["original_count"] == 3
        assert stores[0].summary["unique_premises"] == 1
        assert stores[0].summary["gold_hypotheses"] == 2
        assert stores[0].summary["synthetic_target"] == 6
        run_fake(stores)
        report = verify_run(root)
        assert report["complete"], report
        combined = list(read_jsonl(stores[0].path / "combined.jsonl"))
        assert len(combined) == 9 and combined[2] == original
        assert all(type(row["label"]) is int for row in combined)
        assert combined[0] == next(read_jsonl(Path(config["inputs"][0]["path"])))
    finally:
        stores[0].close()


def test_target_equal_to_originals_needs_no_model_calls(tmp_path):
    config = make_config(tmp_path, target_total=3)
    root, stores = prepared(tmp_path, [config])
    try:
        _, requests = run_fake(stores)
        assert requests == []
        report = verify_run(root)
        assert report["complete"] and report["jobs"][0]["final_rows"] == 3
    finally:
        stores[0].close()


def test_target_smaller_than_originals_rejected(tmp_path):
    with pytest.raises(ValueError, match="smaller than retained originals"):
        inspect_job(make_config(tmp_path, target_total=2))


def test_unlabeled_only_pool_keeps_placeholders_out_of_gold(tmp_path):
    config = make_config(tmp_path, rows=[{"premise": "A dog runs.", "hypothesis": "A dog runs.", "label": 0, "weight": 0.01}])
    config["role"] = "unlabeled"
    _, provenance, gold, _, summary = inspect_job(config)
    assert gold == [] and summary["original_unlabeled_count"] == 1
    assert provenance[0]["original"] == provenance[0]["record"]


def test_gpu_selection_never_falls_back_to_another_card(tmp_path, monkeypatch):
    from freeform_nli import model
    inventory = [
        {"index": 0, "uuid": "zero", "free_mib": 46000, "utilization": 0, "has_compute_process": False},
        {"index": 1, "uuid": "one", "free_mib": 32000, "utilization": 100, "has_compute_process": True},
    ]
    monkeypatch.setattr(model, "gpu_inventory", lambda: inventory)
    with pytest.raises(RuntimeError, match="busy"):
        model.wait_for_gpus([1], tmp_path / "runtime.json")
    assert [row["index"] for row in json.loads((tmp_path / "runtime.json").read_text())["gpus"]] == [1]
    inventory[1].update(has_compute_process=False, utilization=0)
    monkeypatch.setattr(model.time, "sleep", lambda seconds: None)
    selected = model.wait_for_gpus([1], tmp_path / "runtime.json", poll_seconds=1)
    assert [row["index"] for row in selected] == [1]
