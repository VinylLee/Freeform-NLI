#!/usr/bin/env python3
"""Wait for the selected GPU, perform an actual SIGINT/resume pilot, then write a receipt."""

import argparse
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from freeform_nli.audit import verify_run
from freeform_nli.data import DEFAULT_MODEL, atomic_json, digest


def snapshot(root):
    manifest = json.loads((root / "manifest.json").read_text())
    result = {}
    for job in manifest["jobs"]:
        db = sqlite3.connect(f"file:{root / job['id'] / 'state.sqlite'}?mode=ro", uri=True)
        try:
            calls = list(db.execute("SELECT id,attempt_id,stage,status,response_hash FROM calls WHERE response IS NOT NULL ORDER BY id"))
            accepted = [row[0] for row in db.execute("SELECT id FROM attempts WHERE status='accepted' ORDER BY id")]
            generations = db.execute("SELECT count(*) FROM calls WHERE stage='generation' AND status='responded'").fetchone()[0]
            result[job["id"]] = {"calls": calls, "accepted_ids": accepted, "generation_responses": generations}
        finally:
            db.close()
    return result


def launch(root, log, resume=False, gpu=1):
    command = [sys.executable, "-B", str(ROOT / "generate_nli.py"), "run", "--output", str(root),
               "--gpus", str(gpu), "--parallel", "serial", "--wait-for-idle"]
    if resume:
        command.append("--resume")
    return subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--jobs", default=str(ROOT / "examples" / "pilot_jobs.json"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Gemma-3-4B snapshot on this server")
    parser.add_argument("--gpu", type=int, default=1, help="Only this physical GPU may be used")
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    driver_log = root.parent / (root.name + "_driver.json")
    atomic_json(driver_log, {"state": "preparing", "pid": os.getpid(), "updated_at": time.time()})
    child = None
    stopping = [False]
    def stop(signum, frame):
        stopping[0] = True
        if child and child.poll() is None:
            child.send_signal(signal.SIGINT)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    try:
        subprocess.run([sys.executable, "-B", str(ROOT / "generate_nli.py"), "prepare", "--jobs",
                        str(Path(args.jobs).resolve()), "--output", str(root), "--model", args.model], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        atomic_json(driver_log, {"state": "waiting_for_gpu", "gpu_index": args.gpu, "pid": os.getpid(), "output": str(root), "updated_at": time.time()})
        with (root / "pilot_first.log").open("w") as log:
            child = launch(root, log, gpu=args.gpu)
            interrupted = False
            while child.poll() is None:
                current = snapshot(root)
                if not interrupted and sum(job["generation_responses"] for job in current.values()) >= 2:
                    child.send_signal(signal.SIGINT)
                    interrupted = True
                    atomic_json(driver_log, {"state": "interrupting_for_resume_test", "pid": os.getpid(), "updated_at": time.time()})
                if stopping[0]:
                    break
                time.sleep(2)
            returncode = child.wait()
        if stopping[0]:
            atomic_json(driver_log, {"state": "stopped", "complete": False, "updated_at": time.time()})
            return 130
        if returncode or not interrupted:
            raise RuntimeError(f"First pilot did not pause successfully: exit={returncode}, interrupted={interrupted}")
        before = snapshot(root)
        atomic_json(root / "interruption_before_resume.json", before)
        atomic_json(driver_log, {"state": "resuming", "gpu_index": args.gpu, "pid": os.getpid(), "updated_at": time.time()})
        with (root / "pilot_resume.log").open("w") as log:
            child = launch(root, log, resume=True, gpu=args.gpu)
            returncode = child.wait()
        if stopping[0]:
            atomic_json(driver_log, {"state": "stopped", "complete": False, "updated_at": time.time()})
            return 130
        if returncode:
            raise RuntimeError(f"Resume pilot failed: exit={returncode}")
        after = snapshot(root)
        unchanged = all(
            [tuple(row) for row in old["calls"]] == [tuple(row) for row in after[name]["calls"][:len(old["calls"])]]
            and set(old["accepted_ids"]).issubset(after[name]["accepted_ids"])
            for name, old in before.items()
        )
        report = verify_run(root)
        coverage = all(all(count > 0 for count in job["accepted_by_label"].values()) for job in report["jobs"])
        receipt = {"complete": report["engineering_verified"] and report["execution_complete"] and unchanged and coverage,
                   "engineering_verified": report["engineering_verified"], "target_met": report["target_met"],
                   "actual_sigint_resume_verified": unchanged, "every_class_has_accepted_sample": coverage,
                   "gpu_indices": [args.gpu], "real_multi_gpu_tested": False,
                   "human_quality": "not_established", "jobs": report["jobs"], "verified_at": time.time()}
        receipt["complete_definition"] = "engineering replay + terminal execution + real SIGINT/resume + at least one accepted sample per class; target_met is reported separately"
        atomic_json(root / "pilot_verification.json", receipt)
        atomic_json(driver_log, {"state": "finished", "complete": receipt["complete"], "output": str(root), "updated_at": time.time()})
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
        return 0 if receipt["complete"] else 2
    except BaseException as exc:
        atomic_json(driver_log, {"state": "error", "complete": False, "error": f"{type(exc).__name__}: {exc}", "updated_at": time.time()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
