"""A single coordinator owns all state; workers only execute model calls."""

from concurrent.futures import FIRST_COMPLETED, wait
import time

from .data import atomic_json, seed_for


def run_stores(stores, pool, worker_count, parallel="serial", stop_after=None, should_stop=lambda: False, heartbeat=None):
    busy_workers, busy_premises, active = set(), set(), {}
    starts = 0
    failed = None
    last_heartbeat = 0
    owners = [{pid: index % worker_count for index, pid in enumerate(store.premises)} for store in stores]
    for store in stores:
        store.recover()
        store.set_meta("state", "running")

    def eligible(job_index, pid, worker):
        if (job_index, pid) in busy_premises:
            return False
        if parallel == "serial":
            first = next((i for i, item in enumerate(stores) if not item.is_terminal()), None)
            return worker == 0 and job_index == first
        if parallel == "files":
            return job_index % worker_count == worker
        return owners[job_index][pid] == worker

    def submit(store, job_index, attempt_id, stage, worker):
        call_id, request = store.begin_call(attempt_id, stage)
        future = pool.submit(worker, request)
        active[future] = (store, job_index, attempt_id, stage, call_id, worker)
        busy_workers.add(worker)
        busy_premises.add((job_index, store.attempt(attempt_id)["premise_id"]))

    try:
        while True:
            stopping = should_stop() or (stop_after is not None and starts >= stop_after) or failed is not None
            if not stopping:
                for worker in range(worker_count):
                    if worker in busy_workers:
                        continue
                    for index, store in enumerate(stores):
                        owns = lambda pid, j=index, w=worker: eligible(j, pid, w)
                        attempt_id = store.pending_verification(owns)
                        if attempt_id is not None:
                            submit(store, index, attempt_id, "verification", worker)
                            break
                        if stop_after is not None and starts >= stop_after:
                            break
                        slot = store.next_slot(owns)
                        if slot is not None:
                            attempt_id = store.new_attempt(slot)
                            submit(store, index, attempt_id, "generation", worker)
                            starts += 1
                            break
            if heartbeat and time.time() - last_heartbeat >= 10:
                heartbeat(stores)
                last_heartbeat = time.time()
            if not active:
                break
            completed, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
            for future in completed:
                store, index, attempt_id, stage, call_id, worker = active.pop(future)
                pid = store.attempt(attempt_id)["premise_id"]
                try:
                    response = future.result()
                    store.record_response(call_id, response=response)
                    if stage == "generation":
                        needs_verification = store.process_generation(attempt_id)
                        if needs_verification:
                            # Drain the current attempt even after a graceful stop signal.
                            submit(store, index, attempt_id, "verification", worker)
                            continue
                    else:
                        store.process_verification(attempt_id)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    if store.latest_call(attempt_id, stage)["status"] == "started":
                        store.record_response(call_id, error=error)
                    # Keep a successful candidate for a retry of its verifier on resume.
                    if stage == "verification" and store.attempt(attempt_id)["status"] == "verifying":
                        with store.db:
                            store.db.execute("UPDATE attempts SET status='await_verification',reason=? WHERE id=?", (error, attempt_id))
                    else:
                        store.finish(attempt_id, "error", error)
                    failed = error
                busy_workers.discard(worker)
                busy_premises.discard((index, pid))
        for store in stores:
            state = ("completed" if store.target_met() else "completed_with_shortfall") if store.is_terminal() else ("error" if failed else "paused")
            store.set_meta("state", state)
            store.export()
        if failed:
            raise RuntimeError(failed)
        return {"generation_starts_this_invocation": starts, "paused": any(not store.is_terminal() for store in stores)}
    finally:
        if heartbeat:
            heartbeat(stores)


def save_heartbeat(root, stores):
    atomic_json(root / "progress.json", {"updated_at": time.time(), "jobs": [store.stats() for store in stores]})
