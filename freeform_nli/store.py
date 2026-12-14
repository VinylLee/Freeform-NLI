"""Coordinator-owned SQLite journal; no model imports or GPU operations."""

from collections import Counter
import json
from pathlib import Path
import sqlite3
import time

from .data import atomic_json, candidate_check, digest, dumps, normalized, read_jsonl, seed_for, write_jsonl
from .prompts import GENERATION_PARAMETERS, LABELS, VERIFICATION_PARAMETERS, generation_messages, parse_verification, verification_messages


class Store:
    def __init__(self, path, readonly=False):
        self.path = Path(path)
        if readonly:
            self.db = sqlite3.connect(f"file:{self.path / 'state.sqlite'}?mode=ro", uri=True)
        else:
            self.db = sqlite3.connect(self.path / "state.sqlite")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
        self.db.row_factory = sqlite3.Row
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.config = self.manifest["config"]
        self.labels = LABELS[self.config["mode"]]
        self.premises = {row["premise_id"]: row for row in read_jsonl(self.path / "premises.jsonl")}
        self.gold = {row["key"] for row in read_jsonl(self.path / "gold_hypotheses.jsonl")}
        self.summary = self.manifest["preparation"]
        self.name = self.config["id"]
        self.db.execute("SELECT 1 FROM meta")
        if self.meta("manifest_hash") != digest(self.manifest):
            raise ValueError(f"Job manifest changed: {self.path}")

    @classmethod
    def initialize(cls, path, manifest, premises):
        path = Path(path)
        db = sqlite3.connect(path / "state.sqlite")
        try:
            db.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE slots (
                id INTEGER PRIMARY KEY, premise_id TEXT NOT NULL, label TEXT NOT NULL,
                phase TEXT NOT NULL, ordinal INTEGER NOT NULL, tries INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending');
            CREATE INDEX slot_pending ON slots(status, tries, ordinal);
            CREATE TABLE attempts (
                id INTEGER PRIMARY KEY, slot_id INTEGER NOT NULL, premise_id TEXT NOT NULL,
                label TEXT NOT NULL, status TEXT NOT NULL, hypothesis TEXT, hypothesis_key TEXT,
                pred_label TEXT, parse_stage TEXT, reason TEXT, started REAL NOT NULL, finished REAL);
            CREATE INDEX attempt_premise ON attempts(premise_id, id);
            CREATE UNIQUE INDEX accepted_pair ON attempts(premise_id, hypothesis_key) WHERE status='accepted';
            CREATE TABLE calls (
                id INTEGER PRIMARY KEY, attempt_id INTEGER NOT NULL, stage TEXT NOT NULL,
                status TEXT NOT NULL, request TEXT NOT NULL, response TEXT, response_hash TEXT,
                error TEXT, started REAL NOT NULL, finished REAL);
            CREATE INDEX calls_attempt ON calls(attempt_id, stage, id);
            """)
            db.execute("INSERT INTO meta VALUES ('manifest_hash',?)", (dumps(digest(manifest)),))
            db.execute("INSERT INTO meta VALUES ('state',?)", (dumps("prepared"),))
            labels = LABELS[manifest["config"]["mode"]]
            for row in premises:
                for label in labels:
                    db.executemany(
                        "INSERT INTO slots(premise_id,label,phase,ordinal) VALUES (?,?,'base',?)",
                        [(row["premise_id"], label, n) for n in range(row["quotas"][label])],
                    )
            db.commit()
        finally:
            db.close()

    def close(self):
        self.db.close()

    def meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, dumps(value)))

    def accepted_counts(self):
        counts = {label: 0 for label in self.labels}
        counts.update({row[0]: row[1] for row in self.db.execute("SELECT label,count(*) FROM attempts WHERE status='accepted' GROUP BY label")})
        return counts

    def target_met(self):
        counts = self.accepted_counts()
        return all(counts[label] == self.summary["class_targets"][label] for label in self.labels)

    def generation_count(self):
        return self.db.execute("SELECT count(*) FROM calls WHERE stage='generation'").fetchone()[0]

    def next_slot(self, eligible):
        if self.target_met() or self.generation_count() >= self.summary["generation_budget"]:
            return None
        counts = self.accepted_counts()
        for row in self.db.execute("SELECT * FROM slots WHERE status='pending' ORDER BY tries,ordinal,id"):
            if eligible(row["premise_id"]) and counts[row["label"]] < self.summary["class_targets"][row["label"]]:
                return dict(row)
        if self.config["target_total"] is None:
            return None
        # A class starts transfers only after its original slots have terminated.
        active_labels = {row[0] for row in self.db.execute("SELECT DISTINCT label FROM slots WHERE status IN ('pending','active')")}
        for label in sorted(self.labels, key=lambda value: (counts[value], self.labels.index(value))):
            if label in active_labels or counts[label] >= self.summary["class_targets"][label]:
                continue
            choices = []
            for pid, premise in self.premises.items():
                if not eligible(pid):
                    continue
                accepted = self.db.execute("SELECT count(*) FROM attempts WHERE premise_id=? AND label=? AND status='accepted'", (pid, label)).fetchone()[0]
                fills = self.db.execute("SELECT count(*) FROM slots WHERE premise_id=? AND label=? AND phase='fill'", (pid, label)).fetchone()[0]
                choices.append((fills, accepted, premise["source_index"], pid))
            if choices:
                pid = min(choices)[-1]
                with self.db:
                    cursor = self.db.execute("INSERT INTO slots(premise_id,label,phase,ordinal) VALUES (?,?,'fill',0)", (pid, label))
                return dict(self.db.execute("SELECT * FROM slots WHERE id=?", (cursor.lastrowid,)).fetchone())
        return None

    def new_attempt(self, slot):
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO attempts(slot_id,premise_id,label,status,started) VALUES (?,?,?,'generating',?)",
                (slot["id"], slot["premise_id"], slot["label"], time.time()),
            )
            self.db.execute("UPDATE slots SET tries=tries+1,status='active' WHERE id=?", (slot["id"],))
        return cursor.lastrowid

    def attempt(self, attempt_id):
        return dict(self.db.execute("SELECT * FROM attempts WHERE id=?", (attempt_id,)).fetchone())

    def latest_call(self, attempt_id, stage):
        row = self.db.execute("SELECT * FROM calls WHERE attempt_id=? AND stage=? ORDER BY id DESC LIMIT 1", (attempt_id, stage)).fetchone()
        return dict(row) if row else None

    def make_request(self, attempt_id, stage):
        attempt = self.attempt(attempt_id)
        pid, label = attempt["premise_id"], attempt["label"]
        premise = self.premises[pid]["premise"]
        if stage == "generation":
            recent = [row[0] for row in self.db.execute(
                "SELECT hypothesis FROM attempts WHERE premise_id=? AND status='accepted' ORDER BY id DESC LIMIT 10", (pid,))][::-1]
            messages, parameters = generation_messages(premise, label, recent), GENERATION_PARAMETERS
        else:
            messages = verification_messages(premise, attempt["hypothesis"], self.config["mode"])
            parameters = VERIFICATION_PARAMETERS
        return {
            "messages": messages, "parameters": parameters,
            "seed": seed_for(self.config["seed"], pid, label, attempt_id, stage),
        }

    def begin_call(self, attempt_id, stage):
        request = self.make_request(attempt_id, stage)
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO calls(attempt_id,stage,status,request,started) VALUES (?,?,'started',?,?)",
                (attempt_id, stage, dumps(request), time.time()),
            )
            self.db.execute("UPDATE attempts SET status=? WHERE id=?", ("generating" if stage == "generation" else "verifying", attempt_id))
        return cursor.lastrowid, request

    def record_response(self, call_id, response=None, error=None):
        with self.db:
            self.db.execute(
                "UPDATE calls SET status=?,response=?,response_hash=?,error=?,finished=? WHERE id=?",
                ("error" if error else "responded", dumps(response) if response is not None else None,
                 digest(response) if response is not None else None, error, time.time(), call_id),
            )

    def finish(self, attempt_id, status, reason=None, pred_label=None, parse_stage=None):
        attempt = self.attempt(attempt_id)
        slot = self.db.execute("SELECT * FROM slots WHERE id=?", (attempt["slot_id"],)).fetchone()
        next_status = "done" if status == "accepted" else ("exhausted" if slot["tries"] >= 3 else "pending")
        with self.db:
            self.db.execute("UPDATE attempts SET status=?,reason=?,pred_label=?,parse_stage=?,finished=? WHERE id=?",
                            (status, reason, pred_label, parse_stage, time.time(), attempt_id))
            self.db.execute("UPDATE slots SET status=? WHERE id=?", (next_status, slot["id"]))

    def process_generation(self, attempt_id):
        attempt = self.attempt(attempt_id)
        call = self.latest_call(attempt_id, "generation")
        if call is None or call["status"] != "responded":
            raise ValueError("No committed generation response")
        response = json.loads(call["response"])
        if response.get("error_kind") == "context_overflow":
            self.finish(attempt_id, "rejected", "generation_context_overflow")
            return False
        seen = {row[0] for row in self.db.execute(
            "SELECT hypothesis_key FROM attempts WHERE premise_id=? AND id<? AND hypothesis_key IS NOT NULL",
            (attempt["premise_id"], attempt_id))}
        hypothesis, reason = candidate_check(response, self.premises[attempt["premise_id"]]["premise"], self.gold, seen)
        with self.db:
            self.db.execute("UPDATE attempts SET hypothesis=?,hypothesis_key=? WHERE id=?",
                            (hypothesis, normalized(hypothesis) if hypothesis else None, attempt_id))
        if reason:
            self.finish(attempt_id, "rejected", reason)
            return False
        with self.db:
            self.db.execute("UPDATE attempts SET status='await_verification' WHERE id=?", (attempt_id,))
        return True

    def process_verification(self, attempt_id):
        attempt = self.attempt(attempt_id)
        call = self.latest_call(attempt_id, "verification")
        if call is None or call["status"] != "responded":
            raise ValueError("No committed verification response")
        response = json.loads(call["response"])
        if response.get("error_kind") == "context_overflow":
            self.finish(attempt_id, "rejected", "verification_context_overflow")
        elif response.get("finish_reason") != "stop" or not isinstance(response.get("content"), str):
            self.finish(attempt_id, "rejected", "verification_truncated_or_empty")
        else:
            pred, stage, error = parse_verification(response["content"], self.config["mode"])
            reason = "verification_" + error if error else (None if pred == attempt["label"] else "verification_label_mismatch")
            self.finish(attempt_id, "rejected" if reason else "accepted", reason, pred, stage)

    def recover(self):
        """Replay committed responses; never regenerate a persisted candidate for a lost verify call."""
        for row in list(self.db.execute("SELECT * FROM attempts WHERE status IN ('generating','verifying','await_verification') ORDER BY id")):
            attempt_id = row["id"]
            stage = "generation" if row["status"] == "generating" else "verification"
            call = self.latest_call(attempt_id, stage)
            if call and call["status"] == "responded":
                if stage == "generation":
                    self.process_generation(attempt_id)
                else:
                    self.process_verification(attempt_id)
                continue
            if call and call["status"] == "started":
                with self.db:
                    self.db.execute("UPDATE calls SET status='interrupted',error='coordinator_interrupted',finished=? WHERE id=?", (time.time(), call["id"]))
            if stage == "generation":
                self.finish(attempt_id, "interrupted", "generation_interrupted")
            else:
                count = self.db.execute("SELECT count(*) FROM calls WHERE attempt_id=? AND stage='verification'", (attempt_id,)).fetchone()[0]
                if count >= 3:
                    self.finish(attempt_id, "rejected", "verification_retry_budget_exhausted")
                else:
                    with self.db:
                        self.db.execute("UPDATE attempts SET status='await_verification' WHERE id=?", (attempt_id,))

    def pending_verification(self, eligible):
        for row in self.db.execute("SELECT id,premise_id FROM attempts WHERE status='await_verification' ORDER BY id"):
            if eligible(row["premise_id"]):
                return row["id"]
        return None

    def is_terminal(self):
        active = self.db.execute("SELECT count(*) FROM attempts WHERE status IN ('generating','verifying','await_verification')").fetchone()[0]
        if active:
            return False
        if self.target_met() or self.generation_count() >= self.summary["generation_budget"]:
            return True
        if self.config["target_total"] is not None:
            return False
        return not self.db.execute("SELECT 1 FROM slots WHERE status IN ('pending','active') LIMIT 1").fetchone()

    def stats(self):
        attempt_statuses = dict(self.db.execute("SELECT status,count(*) FROM attempts GROUP BY status").fetchall())
        calls = {f"{row[0]}_{row[1]}": row[2] for row in self.db.execute("SELECT stage,status,count(*) FROM calls GROUP BY stage,status")}
        accepted = self.accepted_counts()
        reasons = dict(self.db.execute("SELECT reason,count(*) FROM attempts WHERE reason IS NOT NULL GROUP BY reason").fetchall())
        tokens = Counter()
        for row in self.db.execute("SELECT stage,response FROM calls WHERE response IS NOT NULL"):
            response = json.loads(row[1])
            for key in ("prompt_tokens", "completion_tokens"):
                tokens[f"{row[0]}_{key}"] += response.get(key, 0)
        started, ended = self.db.execute("SELECT min(started),max(finished) FROM calls").fetchone()
        generation_attempts = self.generation_count()
        total = sum(accepted.values())
        state = self.meta("state")
        terminal = self.is_terminal()
        termination = "target_reached" if self.target_met() else (
            "budget_exhausted" if generation_attempts >= self.summary["generation_budget"] else (
                "per_premise_limits_exhausted" if terminal else state))
        return {
            "dataset_id": self.name, **self.summary, "state": state,
            "generation_attempts": generation_attempts,
            "generation_responses": calls.get("generation_responded", 0),
            "verification_calls": sum(v for k, v in calls.items() if k.startswith("verification_")),
            "accepted": total, "accepted_by_label": accepted,
            "final_rows": self.summary["original_count"] + total,
            "rejected": attempt_statuses.get("rejected", 0), "attempt_statuses": attempt_statuses,
            "call_statuses": calls, "rejection_and_error_reasons": reasons,
            "acceptance_rate_per_generation_attempt": total / generation_attempts if generation_attempts else None,
            "acceptance_rate_per_generation_response": total / calls["generation_responded"] if calls.get("generation_responded") else None,
            "shortfall_by_label": {label: self.summary["class_targets"][label] - accepted[label] for label in self.labels},
            "target_met": self.target_met(), "execution_complete": terminal,
            "termination_reason": termination, "tokens": dict(tokens),
            "call_window_seconds": ended - started if ended is not None else 0,
        }

    def attempt_export(self, attempt):
        attempt = dict(attempt)
        premise = self.premises[attempt["premise_id"]]
        result = {
            "id": f"{self.name}-{attempt['id']:09d}", "attempt_id": attempt["id"],
            "source_id": premise["source_id"], "source_index": premise["source_index"],
            "source_file": premise["source_file"], "source_role": premise["source_role"], "premise_id": attempt["premise_id"],
            "premise": premise["premise"], "hypothesis": attempt["hypothesis"],
            "label": attempt["label"], "target_label": attempt["label"],
            "pred_label": attempt["pred_label"], "parse_stage": attempt["parse_stage"],
            "status": attempt["status"], "reason": attempt["reason"],
            "record_type": "synthetic", "is_syn": True, "is_gold": False,
            "label_name": attempt["label"], "weight": 1.0,
        }
        return result

    def export(self):
        accepted = (self.attempt_export(row) for row in self.db.execute("SELECT * FROM attempts WHERE status='accepted' ORDER BY id"))
        write_jsonl(self.path / "accepted.jsonl", accepted)
        def combined():
            yield from read_jsonl(self.path / "originals.jsonl")
            for row in self.db.execute("SELECT * FROM attempts WHERE status='accepted' ORDER BY id"):
                result = self.attempt_export(row)
                result["label"] = self.summary["output_label_values"][result["label"]]
                yield result
        write_jsonl(self.path / "combined.jsonl", combined())
        def rejected():
            for attempt in self.db.execute("SELECT * FROM attempts WHERE status IN ('rejected','error','interrupted') ORDER BY id"):
                result = self.attempt_export(attempt)
                result["calls"] = [dict(row) for row in self.db.execute("SELECT * FROM calls WHERE attempt_id=? ORDER BY id", (attempt["id"],))]
                for call in result["calls"]:
                    for key in ("request", "response"):
                        if call[key] is not None:
                            call[key] = json.loads(call[key])
                yield result
        write_jsonl(self.path / "rejected.jsonl", rejected())
        atomic_json(self.path / "stats.json", self.stats())
