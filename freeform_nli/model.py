"""One spawned, persistent, frozen Gemma replica per explicitly selected GPU."""

from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing
import os
import subprocess
import time

from .data import atomic_json
from .prompts import CONTEXT_LENGTH


def gpu_inventory():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    occupied = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    busy = {line.split(",")[0].strip() for line in occupied.stdout.splitlines() if line.strip()}
    rows = []
    for line in result.stdout.splitlines():
        index, uuid, name, free, utilization = [part.strip() for part in line.split(",")]
        rows.append({"index": int(index), "uuid": uuid, "name": name, "free_mib": int(free),
                     "utilization": int(utilization), "has_compute_process": uuid in busy})
    return rows


def wait_for_gpus(indices, output, wait=False, poll_seconds=30, should_stop=lambda: False):
    """Require two consecutive idle observations; never select an unrequested GPU."""
    consecutive = {index: 0 for index in indices}
    identities = None
    while not should_stop():
        inventory = {row["index"]: row for row in gpu_inventory()}
        if any(index not in inventory for index in indices):
            raise ValueError(f"GPU indices unavailable: {indices}")
        selected = [inventory[index] for index in indices]
        if identities is None:
            identities = {row["index"]: row["uuid"] for row in selected}
        if any(identities[row["index"]] != row["uuid"] for row in selected):
            raise RuntimeError("GPU UUID mapping changed while waiting")
        for row in selected:
            idle = not row["has_compute_process"] and row["utilization"] < 5 and row["free_mib"] >= 16000
            consecutive[row["index"]] = consecutive[row["index"]] + 1 if idle else 0
        ready = all(count >= 2 for count in consecutive.values())
        atomic_json(output, {"state": "gpu_ready" if ready else "waiting_for_gpu", "gpus": selected,
                             "consecutive_idle_checks": consecutive, "updated_at": time.time(), "pid": os.getpid()})
        print(f"GPU check: {[(r['index'], r['has_compute_process'], r['utilization']) for r in selected]}; idle streak={consecutive}", flush=True)
        if ready:
            return selected
        if not wait and any(count == 0 for count in consecutive.values()):
            raise RuntimeError("Selected GPU is busy; use --wait-for-idle to wait without using other GPUs")
        for _ in range(poll_seconds):
            if should_stop():
                return None
            time.sleep(1)
    return None


_BACKEND = None


def _initialize(model_identity, gpu):
    global _BACKEND
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one visible BF16-capable GPU")
    tokenizer = AutoTokenizer.from_pretrained(model_identity["path"], local_files_only=True)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_identity["path"], local_files_only=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map={"": "cuda:0"},
    ).eval()
    model.requires_grad_(False)
    if {str(p.device) for p in model.parameters()} != {"cuda:0"}:
        raise RuntimeError("Model placement differs from requested GPU")
    if {str(p.dtype) for p in model.parameters() if p.is_floating_point()} != {"torch.bfloat16"}:
        raise RuntimeError("Expected BF16 model parameters")
    torch.empty(1, device="cuda:0").add_(1)
    _BACKEND = (torch, tokenizer, model, gpu, model_identity["revision"])


def _evidence():
    torch, _, model, gpu, revision = _BACKEND
    return {"pid": os.getpid(), "gpu": gpu, "model_revision": revision,
            "model_class": type(model).__name__, "dtype": "bfloat16", "frozen": not any(p.requires_grad for p in model.parameters()),
            "allocated_mib": torch.cuda.memory_allocated() // 2**20, "at": time.time()}


def _invoke(request):
    torch, tokenizer, model, _, _ = _BACKEND
    batch = tokenizer.apply_chat_template(request["messages"], add_generation_prompt=True,
                                         tokenize=True, return_tensors="pt", return_dict=True).to("cuda:0")
    count = batch["input_ids"].shape[-1]
    if count + request["parameters"]["max_new_tokens"] > CONTEXT_LENGTH:
        return {"content": "", "finish_reason": "context_overflow", "error_kind": "context_overflow",
                "prompt_tokens": count, "completion_tokens": 0}
    torch.manual_seed(request["seed"])
    torch.cuda.manual_seed_all(request["seed"])
    config = copy.deepcopy(model.generation_config)
    for key, value in request["parameters"].items():
        setattr(config, key, value)
    if not config.do_sample:
        config.temperature, config.top_p, config.top_k = 1.0, 1.0, 50
    started = time.time()
    with torch.inference_mode():
        output = model.generate(**batch, generation_config=config)
    ids = output[0, count:].tolist()
    eos = config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    return {"content": tokenizer.decode(ids, skip_special_tokens=True).strip(),
            "finish_reason": "stop" if ids and ids[-1] in eos else "length",
            "generated_ids": ids, "prompt_tokens": count, "completion_tokens": len(ids),
            "elapsed_seconds": time.time() - started}


class HFPool:
    def __init__(self, identity, gpus):
        self.executors = []
        self.evidence = []
        try:
            for gpu in gpus:
                # Stagger model startup to keep host RAM peaks bounded.
                executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                               initializer=_initialize, initargs=(identity, gpu))
                self.executors.append(executor)
                self.evidence.append(executor.submit(_evidence).result())
        except BaseException:
            self.close()
            raise

    def submit(self, worker, request):
        return self.executors[worker].submit(_invoke, request)

    def close(self):
        for executor in self.executors:
            executor.shutdown(wait=True, cancel_futures=True)
