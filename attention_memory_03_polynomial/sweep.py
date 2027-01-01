import json
import os
import platform
import subprocess
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

import numpy as np
import torch

from engine import NumericalError, Paused, Trajectory
from storage import (
    JOURNALS, ROOT, data_for, json_read, json_save, line, load_checkpoint, save_checkpoint,
)


FIRST = ("Ref", "Gain", "Temp", "Post1", "Post2", "Post3", "Pre1", "Pre3", "Mix1", "Mix4")
INTERVAL = 30


def utc():
    return datetime.now(timezone.utc).isoformat()


def architecture_group(architecture):
    return architecture[:3] if architecture.startswith(("Post", "Pre", "Mix")) else "Controls"


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def environment(device):
    data = {
        "timestamp": utc(), "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "numpy": np.__version__, "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "device": str(device),
        "dtype": "float32" if device.type == "cuda" else "float64",
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cpu_threads": torch.get_num_threads(), "automatic_mixed_precision": False,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        data.update(gpu=properties.name, memory_bytes=properties.total_memory, gpu_uuid=str(properties.uuid))
        try:
            gpu_listing = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
                text=True, timeout=5
            )
            for row in gpu_listing.splitlines():
                uuid, driver = (part.strip() for part in row.split(","))
                if uuid.removeprefix("GPU-") == str(properties.uuid):
                    data["driver"] = driver
        except (OSError, subprocess.SubprocessError):
            data["driver"] = None
    return data


def planned_runs(cfg):
    seeds = cfg["seeds"]
    first = [(architecture, seeds[0]) for architecture in FIRST]
    return first + [
        (architecture, seed) for seed in seeds for architecture in cfg["architectures"]
        if (architecture, seed) not in first
    ]


def job_id(job):
    architecture, seed = job
    return f"{architecture}_s{seed}"


def extension_copy(source, destination, array_meta, original_length, jobs, fingerprint):
    for job in jobs:
        run = job_id(job)
        old = source / "reports" / "trajectories" / run
        new = destination / "reports" / "trajectories" / run
        state = load_checkpoint(old / "checkpoint.pt")
        if state["fingerprint"] != fingerprint or state["summary"]["attempted"] != original_length:
            raise ValueError(f"Complete compatible base trajectory required for {run}")
        if state["pending"] is not None:
            raise ValueError(f"Unexpected pending write in {run}")
        if (new / "checkpoint.pt").exists():
            continue
        new.mkdir(parents=True, exist_ok=True)
        for name in JOURNALS:
            with (old / name).open("rb") as file:
                committed = file.read(state["offsets"][name])
            if len(committed) != state["offsets"][name]:
                raise ValueError(f"Truncated source journal in {run}")
            (new / name).write_bytes(committed)
        state["data_identity"] = array_meta[job[1]]["arrays"]
        state["input_rng_states"] = array_meta[job[1]]["rng_states"]
        save_checkpoint(new / "checkpoint.pt", state)


class Progress:
    def __init__(self, folder, jobs, length, concurrency, device):
        self.folder, self.jobs, self.length = folder, jobs, length
        self.concurrency, self.device = concurrency, device
        self.lock = threading.Lock()
        self.summaries, self.active, self.finished, self.failures = {}, {}, set(), {}
        self.costs = defaultdict(lambda: [0.0, 0])
        self.start = time.perf_counter()
        self.logfile = folder / "execution.jsonl"
        self.previous_elapsed = 0.0
        status = folder / "status.json"
        if status.exists():
            self.previous_elapsed = json_read(status)["elapsed_wall_seconds"]
        for job in jobs:
            run = job_id(job)
            trajectory = folder / "trajectories" / run
            path = trajectory / "checkpoint.pt"
            if path.exists():
                self.summaries[run] = load_checkpoint(path)["summary"]
                if self.summaries[run]["attempted"] == length:
                    self.finished.add(run)
            failure = trajectory / "failure.json"
            if failure.exists():
                self.failures[run] = json_read(failure)
        self.start_attempts = sum(s["attempted"] for s in self.summaries.values())
        self.start_updates = sum(s["updates"] for s in self.summaries.values())

    def event(self, kind, **fields):
        with self.lock:
            with self.logfile.open("ab") as file:
                file.write(line({"time": utc(), "event": kind, **fields}))

    def enter(self, job, slot):
        run = job_id(job)
        with self.lock:
            self.active[run] = {"slot": slot, "thread": threading.current_thread().name, "started": utc()}
            occupancy = len(self.active)
        self.event("worker_start", run=run, slot=slot, active=occupancy)

    def key(self, trajectory, record):
        with self.lock:
            self.summaries[trajectory.id] = dict(trajectory.summary)
            bucket = (architecture_group(trajectory.architecture), (record["n"] - 1) // 64)
            self.costs[bucket][0] += record["elapsed_seconds"]
            self.costs[bucket][1] += 1
        if trajectory.cfg["keys"] == self.length and record["n"] == 1 and trajectory.architecture in FIRST:
            if trajectory.seed == trajectory.cfg["seeds"][0]:
                self.event("launch_prefix", run=trajectory.id, result=record["outcome"], updates=record["updates"])

    def leave(self, job, slot, result, summary):
        run = job_id(job)
        with self.lock:
            self.active.pop(run, None)
            if summary is not None:
                self.summaries[run] = dict(summary)
            if result == "complete":
                self.finished.add(run)
            elif isinstance(result, dict):
                self.failures[run] = result
            occupancy = len(self.active)
        self.event("worker_stop", run=run, slot=slot, result=result, active=occupancy)

    def remaining(self, throughput):
        remaining_keys = 0
        predicted_worker_seconds = 0.0
        estimates = 0
        for architecture, seed in self.jobs:
            run = job_id((architecture, seed))
            if run in self.failures:
                continue
            attempted = self.summaries.get(run, {}).get("attempted", 0)
            remaining_keys += self.length - attempted
            group = architecture_group(architecture)
            known = sorted((b, total / count) for (g, b), (total, count) in self.costs.items() if g == group)
            if not known:
                continue
            for n in range(attempted + 1, self.length + 1):
                bucket = (n - 1) // 64
                nearest, per_key = min(known, key=lambda entry: abs(entry[0] - bucket))
                # Until a later bin is measured, allow observed costs to grow with prefix length.
                predicted_worker_seconds += per_key * (1 + 0.15 * max(0, bucket - nearest))
                estimates += 1
        if estimates:
            workers = min(self.concurrency, max(1, len(self.jobs) - len(self.finished) - len(self.failures)))
            return predicted_worker_seconds * remaining_keys / (estimates * workers)
        return remaining_keys / throughput if throughput > 0 else None

    def status(self, state):
        with self.lock:
            totals = {
                field: sum(s[field] for s in self.summaries.values())
                for field in ("attempted", "success", "budget_exhausted", "proven_unwritable", "updates")
            }
            elapsed = time.perf_counter() - self.start
            throughput = (totals["attempted"] - self.start_attempts) / max(elapsed, 1e-9)
            update_throughput = (totals["updates"] - self.start_updates) / max(elapsed, 1e-9)
            record = {
                "time": utc(), "state": state, **totals, "completed_trajectories": len(self.finished),
                "expected_trajectories": len(self.jobs), "unfinished_trajectories": len(self.jobs) - len(self.finished),
                "failed_trajectories": self.failures, "active": self.active.copy(),
                "active_trajectories": len(self.active), "concurrency_target": self.concurrency,
                "session_elapsed_seconds": elapsed, "elapsed_wall_seconds": elapsed + self.previous_elapsed,
                "session_attempts_per_second": throughput, "session_adam_updates_per_second": update_throughput,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                "remaining_seconds_estimate": self.remaining(throughput) if state == "running" else None,
            }
        json_save(self.folder / "status.json", record)
        self.event("status", **{key: value for key, value in record.items() if key != "time"})
        print(json.dumps({k: v for k, v in record.items() if k not in ("failed_trajectories", "active")}), flush=True)
        return record


def worker(job, slot, cfg, fingerprint, device, folder, arrays, metadata, progress, stop, block):
    run = job_id(job)
    architecture, seed = job
    trajectory = None
    stream = torch.cuda.Stream(device=device)
    progress.enter(job, slot)
    result = "paused"
    try:
        with torch.cuda.device(device), torch.cuda.stream(stream):
            trajectory = Trajectory(folder, architecture, seed, cfg, fingerprint, arrays, metadata, device)
            while trajectory.summary["attempted"] < len(arrays["X"]):
                if stop.is_set():
                    raise Paused
                record = trajectory.run_key(stop, eval_block=block)
                progress.key(trajectory, record)
            result = "complete"
    except Paused:
        pass
    except torch.cuda.OutOfMemoryError as error:
        progress.event("oom", run=run, slot=slot, evaluation_block=block, detail=str(error))
        result = "oom"
    except Exception as error:
        if trajectory is not None:
            trajectory.failure(error)
        result = {"type": type(error).__name__, "detail": str(error), "numerical_error": isinstance(error, NumericalError)}
        failure_file = folder / "failure.json"
        if not failure_file.exists():
            json_save(failure_file, result)
    finally:
        # Progress summaries must describe committed journals, even after a crash during a save.
        checkpoint = folder / "checkpoint.pt"
        summary = load_checkpoint(checkpoint)["summary"] if checkpoint.exists() else None
        progress.leave(job, slot, result, summary)
    return result


def run_sweep(cfg, fingerprint, device, stop, destination=ROOT, length=None, original=None, retry_failures=False):
    length = cfg["keys"] if length is None else length
    reports = destination / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    jobs = planned_runs(cfg)
    data, metadata = {}, {}
    for seed in cfg["seeds"]:
        data[seed], metadata[seed] = data_for(destination / "data", seed, length, original / "data" if original else None)
    if original is not None:
        extension_copy(original, destination, metadata, cfg["keys"], jobs, fingerprint)
    environment_file = reports / "environment.json"
    if not environment_file.exists():
        json_save(environment_file, environment(device))
    manifest = {
        "configuration_sha256": fingerprint, "configuration": cfg,
        "length": length, "order": [job_id(job) for job in jobs],
        "first_ten": [job_id(job) for job in jobs[:10]],
        "data": {f"s{seed}": meta["arrays"] for seed, meta in metadata.items()},
        "extension_of": str(original) if original else None,
    }
    manifest_path = reports / "run_manifest.json"
    if manifest_path.exists() and json_read(manifest_path) != manifest:
        raise ValueError("Incompatible existing run manifest")
    json_save(manifest_path, manifest)
    if retry_failures:
        for job in jobs:
            failure = reports / "trajectories" / job_id(job) / "failure.json"
            if failure.exists():
                failure.rename(failure.with_name(f"failure.{time.time_ns()}.json"))
    progress = Progress(reports, jobs, length, cfg["concurrency"], device)
    progress.event("session_start", concurrency_requested=cfg["concurrency"], evaluation_block=512)
    pending = deque(job for job in jobs if job_id(job) not in progress.finished | progress.failures.keys())
    concurrency, block = cfg["concurrency"], 512
    last_print = 0.0
    while pending and not stop.is_set():
        retry = deque()
        draining = False
        slots = deque(range(concurrency))
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="trajectory") as pool:
            running = {}
            while running or (pending and not draining and not stop.is_set()):
                while slots and pending and not draining and not stop.is_set():
                    job, slot = pending.popleft(), slots.popleft()
                    future = pool.submit(
                        worker, job, slot, cfg, fingerprint, device,
                        reports / "trajectories" / job_id(job), data[job[1]], metadata[job[1]],
                        progress, stop, block
                    )
                    running[future] = (job, slot)
                if time.perf_counter() - last_print >= INTERVAL:
                    progress.status("running")
                    last_print = time.perf_counter()
                for future in wait(running, timeout=2, return_when=FIRST_COMPLETED).done:
                    job, slot = running.pop(future)
                    slots.append(slot)
                    result = future.result()
                    if result == "oom":
                        retry.append(job)
                        draining = True
        if retry and not stop.is_set():
            torch.cuda.empty_cache()
            pending.extendleft(reversed(retry))
            if block > 32:
                block //= 2
            elif concurrency > 1:
                concurrency -= 1
            else:
                progress.event("oom_unrecoverable", pending=[job_id(job) for job in pending])
                break
            progress.concurrency = concurrency
            progress.event("oom_recovery", concurrency=concurrency, evaluation_block=block)
    if stop.is_set():
        state = "paused"
    elif len(progress.finished) == len(jobs):
        state = "complete"
    else:
        state = "incomplete"
    progress.status(state)
    progress.event("session_stop", state=state)
    return state
