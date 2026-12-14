"""Preparation, idle GPU launch, status, export and offline verification."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

from .audit import validate_root, verify_run
from .data import DEFAULT_MODEL, atomic_json, code_identity, digest, file_hash, inspect_job, job_sources, model_identity, write_jsonl
from .engine import run_stores, save_heartbeat
from .prompts import CONTEXT_LENGTH, GENERATION_PARAMETERS, MAX_HYPOTHESIS_WORDS, PROMPT_VERSION, VERIFICATION_PARAMETERS, generation_messages
from .store import Store


def configs_from_args(args):
    if args.jobs:
        if args.mode or args.reference or args.target_total is not None or args.per_label is not None or args.seed != 42 or args.role or args.label_map:
            raise ValueError("With --jobs, put per-file mode, references, quotas and seeds in the job manifest")
        path = Path(args.jobs).resolve()
        document = json.loads(path.read_text(encoding="utf-8"))
        records = document["jobs"] if isinstance(document, dict) else document
        base = path.parent
    else:
        if not args.input or not args.mode:
            raise ValueError("Supply --jobs or both --input and --mode")
        records = [{"id": Path(path).stem, "input": path, "mode": args.mode,
                    "reference_files": args.reference, "target_total": args.target_total,
                    "per_label": args.per_label if args.per_label is not None else 10, "seed": args.seed,
                    "role": args.role or "labeled",
                    "label_map": json.loads(Path(args.label_map).read_text()) if args.label_map else {}}
                   for path in args.input]
        base = Path.cwd()
    if not isinstance(records, list) or not records:
        raise ValueError("jobs must be a non-empty array")
    result = []
    for record in records:
        allowed = {"id", "input", "inputs", "role", "mode", "reference_files", "target_total", "per_label", "seed", "label_map"}
        if not isinstance(record, dict) or set(record) - allowed:
            raise ValueError(f"Unsupported job fields: {record}")
        config = {"reference_files": [], "target_total": None, "per_label": 10, "seed": 42, "label_map": {}, **record}
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config.get("id", "")) or config["id"] in {"manifest.json", "identity.sha256"}:
            raise ValueError("Each job needs a safe, unique ASCII id")
        if config.get("mode") not in {"three_way", "binary"}:
            raise ValueError("Each job needs mode=three_way or binary; source numeric labels are not inferred")
        if ("input" in config) == ("inputs" in config) or not isinstance(config["reference_files"], list):
            raise ValueError("Each job needs exactly one of input or inputs, and a reference_files array")
        if not isinstance(config["label_map"], dict) or any(value not in {"entailment", "neutral", "contradiction", "not_entailment"} for value in config["label_map"].values()):
            raise ValueError("label_map must map source encodings to semantic labels")
        if record.get("target_total") is not None and "per_label" in record and args.jobs:
            raise ValueError("Specify target_total or per_label for each job, not both")
        for key in ("per_label", "seed"):
            if type(config[key]) is not int or (key == "per_label" and config[key] < 1):
                raise ValueError(f"Invalid integer {key}")
        if config["target_total"] is not None and (type(config["target_total"]) is not int or config["target_total"] < 1):
            raise ValueError("target_total must be a positive integer")
        sources = config.get("inputs") or [{"path": config["input"], "role": config.get("role", "labeled")}]
        if not isinstance(sources, list) or not sources:
            raise ValueError("inputs must be a nonempty array of {path,role}")
        for source in sources:
            if set(source) != {"path", "role"} or source["role"] not in {"labeled", "unlabeled"}:
                raise ValueError("Each input needs path and role=labeled|unlabeled")
        config.pop("role", None)
        config["inputs"] = [{"path": str((base / source["path"]).resolve()), "role": source["role"]} for source in sources]
        config.pop("input", None)
        config["reference_files"] = [str((base / path).resolve()) for path in config["reference_files"]]
        result.append(config)
    if len({config["id"] for config in result}) != len(result):
        raise ValueError("Duplicate job ids; use --jobs to give files distinct ids")
    return result


def prepare_run(configs, output, model=DEFAULT_MODEL, identity=None, dry_run=False):
    inspected = []
    source_hashes = {}
    for config in configs:
        hashes = {path: file_hash(path) for path in [*(s["path"] for s in job_sources(config)), *config["reference_files"]]}
        data = inspect_job(config)
        if hashes != {path: file_hash(path) for path in hashes}:
            raise ValueError("Input/reference changed during preparation")
        source_hashes[config["id"]] = hashes
        inspected.append((config, data))
    previews = [{"id": config["id"], **data[-1], "generation_preview": generation_messages(data[0][0]["premise"], next(iter(data[-1]["class_targets"]))) }
                for config, data in inspected]
    if dry_run:
        return {"dry_run": True, "jobs": previews}
    for config, data in inspected:
        if data[-1]["original_errors"]:
            raise ValueError(f"Cannot retain labeled originals for {config['id']}: {data[-1]['original_errors']}; supply a label_map or mark a premise-only input as unlabeled")
    root = Path(output).resolve()
    if root.exists():
        raise FileExistsError(f"Output already exists; use --resume on a prepared run or choose a new output: {root}")
    identity = identity or model_identity(model)
    root.mkdir(parents=True)
    jobs = []
    for config, (premises, provenance, gold, references, summary) in inspected:
        if source_hashes[config["id"]] != {path: file_hash(path) for path in source_hashes[config["id"]]}:
            raise ValueError("Input/reference changed before identity was frozen")
        folder = root / config["id"]
        folder.mkdir()
        for name, rows in [("premises.jsonl", premises), ("source_rows.jsonl", provenance),
                           ("gold_hypotheses.jsonl", gold), ("reference_audit.jsonl", references),
                           ("originals.jsonl", [row["original"] for row in provenance if row["original"] is not None])]:
            write_jsonl(folder / name, rows)
        manifest = {
            "config": config, "preparation": summary,
            "source_hashes": source_hashes[config["id"]],
            "prepared_hashes": {name: file_hash(folder / name) for name in ["premises.jsonl", "source_rows.jsonl", "gold_hypotheses.jsonl", "reference_audit.jsonl", "originals.jsonl"]},
        }
        atomic_json(folder / "manifest.json", manifest)
        Store.initialize(folder, manifest, premises)
        store = Store(folder)
        try:
            store.export()
        finally:
            store.close()
        jobs.append({"id": config["id"], "manifest_hash": digest(manifest)})
    manifest = {
        "schema_version": 1, "created_at": time.time(), "model": identity, "code": code_identity(),
        "prompt_version": PROMPT_VERSION, "generation_parameters": GENERATION_PARAMETERS,
        "verification_parameters": VERIFICATION_PARAMETERS, "context_length": CONTEXT_LENGTH,
        "max_hypothesis_words": MAX_HYPOTHESIS_WORDS, "attempts_per_slot": 3, "budget_factor": 3,
        "normalization": "Unicode NFC, whitespace collapse, casefold; exact normalized equality",
        "gold_scope": "own input and own explicit references", "jobs": jobs,
        "target_total_semantics": "retained_labeled_originals + retained_unlabeled_originals + accepted_synthetic",
    }
    atomic_json(root / "manifest.json", manifest)
    (root / "identity.sha256").write_text(digest(manifest) + "\n")
    return {"output": str(root), "identity": digest(manifest), "jobs": previews}


@contextmanager
def run_lock(root):
    with (root / "coordinator.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another coordinator/export/verify already owns this run") from None
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()) + "\n")
        stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def execute_run(args):
    from .model import HFPool, wait_for_gpus
    root = Path(args.output).resolve()
    with run_lock(root):
        manifest = validate_root(root)
        stores = [Store(root / job["id"]) for job in manifest["jobs"]]
        pool = None
        stopped = [False]
        old_handlers = {}
        def stop(signum, frame):
            stopped[0] = True
            print("Stop requested: draining committed attempts before export.", flush=True)
        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, stop)
        try:
            if not args.resume and any(store.generation_count() for store in stores):
                raise ValueError("This run has existing attempts; pass --resume")
            for store in stores:
                store.recover()
            if all(store.is_terminal() for store in stores):
                for store in stores:
                    store.set_meta("state", "completed" if store.target_met() else "completed_with_shortfall")
                    store.export()
                return verify_run(root, check_model=False)
            indices = list(dict.fromkeys(args.gpus))
            if args.parallel == "serial" and len(indices) != 1:
                raise ValueError("serial scheduling requires exactly one GPU; use files or premises for multiple GPUs")
            selected = wait_for_gpus(indices, root / "runtime.json", args.wait_for_idle,
                                     args.gpu_poll_seconds, lambda: stopped[0])
            if selected is None:
                return {"state": "waiting_interrupted", "complete": False}
            pool = HFPool(manifest["model"], selected)
            atomic_json(root / "worker_evidence.json", {"workers": pool.evidence, "parallel": args.parallel})
            result = run_stores(stores, pool, len(indices), args.parallel, args.stop_after_attempts,
                                lambda: stopped[0], lambda items: save_heartbeat(root, items))
            report = verify_run(root, check_model=False)
            atomic_json(root / "runtime.json", {"state": "paused" if result["paused"] else "finished", "pid": os.getpid(), "updated_at": time.time(), **result})
            return report
        except BaseException as exc:
            for store in stores:
                store.set_meta("last_error", f"{type(exc).__name__}: {exc}")
                store.export()
            atomic_json(root / "runtime.json", {"state": "error", "error": f"{type(exc).__name__}: {exc}", "updated_at": time.time()})
            raise
        finally:
            if pool:
                pool.close()
            for store in stores:
                store.close()
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frozen Gemma-3-4B NLI synthesis and independent verification")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Inspect, deduplicate and freeze input and quotas; no GPU")
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs="+")
    source.add_argument("--jobs", help="JSON job manifest; paths relative to its directory")
    prepare.add_argument("--mode", choices=["three_way", "binary"])
    prepare.add_argument("--role", choices=["labeled", "unlabeled"], help="Source role, default labeled; placeholder labels in unlabeled files are ignored")
    prepare.add_argument("--label-map", help="JSON source-code to semantic-label mapping for numeric labeled inputs")
    prepare.add_argument("--reference", nargs="*", default=[])
    quota = prepare.add_mutually_exclusive_group()
    quota.add_argument("--target-total", type=int)
    quota.add_argument("--per-label", type=int)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--model", default=DEFAULT_MODEL)
    prepare.add_argument("--output")
    prepare.add_argument("--dry-run", action="store_true")
    run = sub.add_parser("run", help="Run prepared inputs, only on explicitly selected idle GPUs")
    run.add_argument("--output", required=True)
    run.add_argument("--gpus", nargs="+", type=int, required=True)
    run.add_argument("--parallel", choices=["serial", "files", "premises"], default="serial")
    run.add_argument("--wait-for-idle", action="store_true")
    run.add_argument("--gpu-poll-seconds", type=int, default=30)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--stop-after-attempts", type=int, help="Gracefully pause after this many new generation calls")
    for command in ("status", "export", "verify"):
        item = sub.add_parser(command)
        item.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            if not args.dry_run and not args.output:
                raise ValueError("--output is required unless --dry-run")
            result = prepare_run(configs_from_args(args), args.output, args.model, dry_run=args.dry_run)
        elif args.command == "run":
            if args.gpu_poll_seconds < 1 or (args.stop_after_attempts is not None and args.stop_after_attempts < 1):
                raise ValueError("Polling interval and stop-after count must be positive")
            result = execute_run(args)
        elif args.command == "status":
            root = Path(args.output)
            manifest = json.loads((root / "manifest.json").read_text())
            jobs = []
            for job in manifest["jobs"]:
                store = Store(root / job["id"], readonly=True)
                try:
                    jobs.append(store.stats())
                finally:
                    store.close()
            result = {"jobs": jobs, "runtime": json.loads((root / "runtime.json").read_text()) if (root / "runtime.json").exists() else None}
        else:
            root = Path(args.output).resolve()
            with run_lock(root):
                if args.command == "export":
                    manifest = validate_root(root, check_model=False)
                    for job in manifest["jobs"]:
                        store = Store(root / job["id"])
                        try:
                            store.export()
                        finally:
                            store.close()
                result = verify_run(root)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if args.command in ("run", "verify", "export") and not result.get("engineering_verified", True):
            return 2
        return 0
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
