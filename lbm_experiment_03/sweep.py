"""Run the fixed TinyStories queue and hand off to isolated evaluation."""
import argparse
import csv
from collections import deque
from dataclasses import dataclass
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from protocol import CONFIG, REPORTS, ROOT, file_hash, manifest, read_json, save_csv, save_json, validation_steps

JOURNAL = REPORTS / "sweep.jsonl"
RUNS = REPORTS / "runs"
PRELIMINARY = REPORTS / "preliminary"
ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "TOKENIZERS_PARALLELISM": "false", "TRITON_CACHE_DIR": str(ROOT / ".triton"),
       "MPLCONFIGDIR": str(ROOT / ".matplotlib")}


def journal(event, **fields):
    record = {"event": event, "epoch_seconds": time.time(), **fields}
    REPORTS.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def runtime():
    import torch

    free, total = torch.cuda.mem_get_info()
    packages = ("torch", "numpy", "tokenizers", "triton")
    versions = {name: importlib.metadata.version(name) for name in packages}
    sys.path.append(str(ROOT / ".plot-deps"))
    versions["matplotlib"] = importlib.metadata.version("matplotlib")
    ram = {line.split(":")[0]: line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith(("MemTotal:", "MemAvailable:"))}
    disk = shutil.disk_usage(ROOT)
    result = {"python": sys.version, "cuda_runtime": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "kernels": {"AT": "PyTorch SDPA", "GR": "cuDNN GRU",
                          "belief": "Triton FP32 stable logcosh and analytic backward"},
              "gpu": torch.cuda.get_device_name(), "gpu_free_bytes": free, "gpu_total_bytes": total,
              "distributions": versions, "disk_free_bytes": disk.free, "host_ram_kib": ram,
              "logical_cpus": os.cpu_count(), "precision": CONFIG["precision"], "tf32": CONFIG["tf32"]}
    save_json(REPORTS / "runtime.json", result)
    return result



def setup_data(force=False):
    from data import prepare
    from provenance import verify_data

    prepare("stories", force=force)
    result = verify_data()
    print(f"TinyStories data version {result['data_version']}", flush=True)
    return {"stories": result["data_version"]}


def progress_count(cell):
    path = REPORTS / "journals" / f"{cell.run_id}.jsonl"
    if not path.is_file():
        return {}
    last = {}
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event["event"] in ("checkpoint", "complete"):
            last = {"actual_updates": event["step"], "actual_targets": event["targets"]}
    return last



def collect(cell):
    folder = RUNS / cell.run_id
    path = folder / "result.json"
    if path.is_file():
        result = read_json(path)
        updates = cell.budget["updates"]
        weights = ROOT / result["weights"]
        valid = (
            result["run_id"] == cell.run_id and result["mixers"] == list(cell.mixers)
            and result["actual_updates"] == updates and result["optimizer_counters"] == [updates]
            and result["actual_targets"] == updates * cell.budget["batch"] * cell.budget["targets_per_example"]
            and [row["step"] for row in result["curves"]] == validation_steps(updates)
            and weights.is_file() and file_hash(weights) == result["weights_sha256"]
        )
        if not valid:
            raise ValueError(f"Invalid existing result: {path}")
        return result
    failed = folder / "failed.json"
    if failed.is_file():
        return {**cell.row(), **read_json(failed)}
    return {**cell.row(), "status": "pending", **progress_count(cell)}


def write_status(status):
    rows = []
    for run in status.values():
        keys = ("curves", "test", "tokens", "context", "layer_diagnostics", "gates", "parameter_counts")
        row = {key: value for key, value in run.items() if key not in keys}
        row["mixers"] = " ".join(run["mixers"])
        for name in ("ce", "accuracy", "count", "nll_sum", "eval_seconds"):
            if name in run.get("test", {}):
                row[f"test_{name}"] = run["test"][name]
        rows.append(row)
    save_csv(REPORTS / "runs.csv", rows)


@dataclass
class Job:
    cell: object
    process: subprocess.Popen
    attempt: dict
    offset: int = 0


def launch(cell, lock, attempt, concurrency):
    folder = RUNS / cell.run_id
    folder.mkdir(parents=True, exist_ok=True)
    error_path = folder / "error.json"
    if error_path.is_file():
        error_path.replace(folder / f"error-{time.time_ns()}.json")
    progress = REPORTS / "journals" / f"{cell.run_id}.jsonl"
    offset = progress.stat().st_size if progress.is_file() else 0
    overrides = {"retry": attempt["retry"], "concurrency": concurrency, "defer_evaluation": True}
    options = [sys.executable, "-u", "train.py", "--cell", json.dumps(cell.row()),
               "--microbatch", str(attempt["microbatch"]), "--overrides", json.dumps(overrides)]
    log = REPORTS / "journals" / f"{cell.run_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        process = subprocess.Popen(options, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                   pass_fds=(lock.fileno(),))
    journal("run_claimed", run_id=cell.run_id, pid=process.pid, concurrency=concurrency, **attempt)
    return Job(cell, process, attempt, offset)


def record_concurrency(active, queued, prior, now, eligible):
    advanced = {}
    for run_id, job in active.items():
        path = REPORTS / "journals" / f"{run_id}.jsonl"
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            stream.seek(min(job.offset, path.stat().st_size))
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                job.offset = stream.tell()
                row = json.loads(line)
                if row["event"] == "update" and prior <= row["epoch_seconds"] <= now:
                    advanced[run_id] = advanced.get(run_id, 0) + 1
    updates = sum(advanced.values())
    duration = now - prior
    journal("concurrency", interval_start=prior, interval_seconds=duration,
            active_workers=len(active), queued_jobs=queued, eligible_jobs=eligible,
            advancing_workers=len(advanced), run_updates=advanced, updates=updates,
            targets_per_second=updates * 2048 / duration)


def process_queue(cells, status, max_workers, microbatch, lock, retry_failed):
    queue = deque(cell for cell in cells if status[cell.run_id]["status"] == "pending"
                  or (retry_failed and status[cell.run_id]["status"] == "failed"))
    for cell in queue:
        if retry_failed:
            folder = RUNS / cell.run_id
            (folder / "failed.json").unlink(missing_ok=True)
            (folder / "attempt.json").unlink(missing_ok=True)
    active = {}
    started = sampled = time.time()
    eligible = len(queue)
    journal("training_started", concurrency=max_workers, pending=len(queue))
    while queue or active:
        while queue and len(active) < max_workers:
            cell = queue.popleft()
            path = RUNS / cell.run_id / "attempt.json"
            attempt = read_json(path) if path.is_file() else {"microbatch": microbatch, "retry": 0}
            active[cell.run_id] = launch(cell, lock, attempt, max_workers)
            status[cell.run_id] = {**cell.row(), "status": "running", **progress_count(cell)}
        now = time.time()
        if now - sampled >= 5:
            record_concurrency(active, len(queue), sampled, now, eligible)
            sampled = now
            eligible = len(queue) + len(active)
        finished = [run_id for run_id, job in active.items() if job.process.poll() is not None]
        for run_id in finished:
            job = active.pop(run_id)
            cell = job.cell
            status[run_id] = collect(cell)
            if status[run_id]["status"] in {"trained", "complete"}:
                row = status[run_id]
                journal("run_trained", run_id=run_id, updates=row["actual_updates"],
                        targets=row["actual_targets"], training_seconds=row["training_seconds"])
                continue
            folder = RUNS / run_id
            error_path = folder / "error.json"
            error = read_json(error_path) if error_path.is_file() else {
                "kind": "process_exit", "reason": f"runner exited {job.process.returncode}",
            }
            attempt = {**job.attempt, "retry": job.attempt["retry"] + 1}
            retry = False
            if error["kind"] == "oom":
                if attempt["microbatch"] > 4:
                    attempt["microbatch"] = max(4, attempt["microbatch"] // 2)
                    retry = True
                elif max_workers > 1 and not attempt.get("concurrency_reduced"):
                    max_workers -= 1
                    attempt["concurrency_reduced"] = True
                    for pending in queue:
                        pending_path = RUNS / pending.run_id / "attempt.json"
                        if not pending_path.exists():
                            save_json(pending_path, {"microbatch": 4, "retry": 0})
                    journal("concurrency_fallback", run_id=run_id, concurrency=max_workers, reason=error["reason"])
                    retry = True
            elif error["kind"] in {"numerical", "process_exit"} and not attempt.get(error["kind"]):
                attempt[error["kind"]] = True
                retry = True
            if retry:
                save_json(folder / "attempt.json", attempt)
                queue.appendleft(cell)
                journal("run_retry", run_id=run_id, reason=error["reason"], concurrency=max_workers, **attempt)
            else:
                failure = {"status": "failed", "failure_kind": error["kind"], "failure_reason": error["reason"],
                           **progress_count(cell)}
                save_json(folder / "failed.json", failure)
                status[run_id] = {**cell.row(), **failure}
                journal("run_failed", run_id=run_id, **failure)
        if finished:
            write_status(status)
        if active:
            time.sleep(0.2)
    if time.time() > sampled:
        record_concurrency(active, len(queue), sampled, time.time(), eligible)
    journal("training_finished", elapsed_seconds=time.time() - started, concurrency=max_workers)


def detach(lock, args):
    options = [sys.executable, "-u", str(ROOT / "sweep.py"), "run", "--lock-fd", str(lock.fileno())]
    if args.retry_failed:
        options.append("--retry-failed")
    with (REPORTS / "sweep.log").open("a") as log:
        child = subprocess.Popen(options, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock.fileno(),))
    (REPORTS / "sweep.pid").write_text(f"{child.pid}\n")
    print(f"Started Experiment 03 in background (PID {child.pid})")
    return 0


def show_estimate(pilot):
    print(f"Queue journal: {JOURNAL}")
    print(f"Worker journals: {REPORTS / 'journals'}")
    hours = pilot["training_only_hours"]
    estimates = PRELIMINARY / "references.csv"
    if estimates.is_file():
        with estimates.open() as stream:
            compatible = [row for row in csv.DictReader(stream) if row["compatible"] == "True"]
        if compatible:
            fast = sum(float(row["intact_seconds"]) for row in compatible) / len(compatible)
            slow = max(float(row.get("slow_path_seconds") or fast) for row in compatible)
            frozen_hours = (5 + len(compatible)) * (34 * fast + 21 * slow) / 3600
            total = hours * 1.25 + frozen_hours + 60 * 2 * fast / 3600
            print(f"Estimated training {hours:.2f} h. Total with validation and scoring about {total:.2f} h.",
                  flush=True)
            return
    print(f"Estimated training {hours:.2f} h, plus validation and scoring.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="all",
                        choices=("all", "prepare", "manifest", "run", "launch", "evaluate", "report"))
    parser.add_argument("--force", action="store_true", help="Rebuild TinyStories during preparation")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(ENV)
    REPORTS.mkdir(parents=True, exist_ok=True)
    lock = os.fdopen(args.lock_fd, "w") if args.lock_fd is not None else (REPORTS / ".sweep.lock").open("w")
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "An experiment process already holds the queue lock.\n")
        versions = setup_data(args.force)
        if args.action == "prepare":
            runtime()
            return 0
        cells = manifest(versions)
        save_csv(REPORTS / "manifest.csv", ({**cell.row(), "mixers": " ".join(cell.mixers)} for cell in cells))
        status = {cell.run_id: collect(cell) for cell in cells}
        write_status(status)
        if args.action == "manifest":
            print(f"{len(cells)} runs, {sum(cell.budget['updates'] for cell in cells):,} optimizer updates.")
            return 0
        if args.action == "report":
            from report import generate

            return int(not generate(list(status.values()), REPORTS / "final", package=True)["complete"])
        if args.action != "evaluate":
            if shutil.disk_usage(ROOT).free < 8 * 1024**3:
                parser.exit(2, "Experiment 03 requires at least 8 GiB of free disk.\n")
            if args.action == "all":
                for filename in ("independence.py", "pilot.py"):
                    subprocess.run([sys.executable, str(ROOT / filename)], cwd=ROOT, check=True)
                subprocess.run([sys.executable, str(ROOT / "evaluation.py"), "--reference-preflight"], cwd=ROOT, check=True)
            pilot = read_json(PRELIMINARY / "pilot.json")
            show_estimate(pilot)
            if args.action in {"launch", "all"}:
                return detach(lock, args)
            for interrupt in (signal.SIGTERM, signal.SIGINT):
                signal.signal(interrupt, signal.default_int_handler)
            process_queue(cells, status, CONFIG["production_concurrency"],
                          pilot["production_microbatch"], lock, args.retry_failed)
        from evaluation import evaluate_suite

        journal("evaluation_started")
        evaluate_suite(cells, status)
        write_status(status)
        completed = sum(row["status"] == "complete" for row in status.values())
        journal("evaluation_finished", completed=completed, planned=len(cells))
        return int(completed != len(cells))


if __name__ == "__main__":
    sys.exit(main())
