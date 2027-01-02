"""Single-workstation queue, audit, and artifact lifecycle."""
import argparse
from collections import deque
from dataclasses import dataclass
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from protocol import CONFIG, DATASETS, REPORTS, ROOT, file_hash, manifest, read_json, save_csv, save_json, validation_steps
from report import flatten, generate

JOURNAL = REPORTS / "sweep.jsonl"
RUNS = REPORTS / "runs"
CHECKPOINTS = ROOT / "checkpoints"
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
              "kernels": {"A": "PyTorch SDPA", "B": "PyTorch bmm", "C": "cuDNN GRU",
                          "belief": "Triton FP32 stable logcosh and analytic backward"},
              "gpu": torch.cuda.get_device_name(), "gpu_free_bytes": free, "gpu_total_bytes": total,
              "distributions": versions, "disk_free_bytes": disk.free, "host_ram_kib": ram,
              "logical_cpus": os.cpu_count(), "precision": CONFIG["precision"], "tf32": CONFIG["tf32"]}
    save_json(REPORTS / "runtime.json", result)
    return result


def setup_data(requested, force=False):
    from data import prepare

    versions = {}
    blocked = {}
    for dataset in requested:
        try:
            from provenance import verify_data
            prepare(dataset, force=force)
            result = verify_data()
            versions[dataset] = result["data_version"]
            print(f"{dataset} {versions[dataset]}", flush=True)
        except Exception as error:
            versions[dataset] = f"{CONFIG['preprocessing']}-unavailable"
            blocked[dataset] = str(error)
            print(f"{dataset} unavailable: {error}", file=sys.stderr, flush=True)
    return versions, blocked


def finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return True


def validated(cell, result):
    if result["run_id"] != cell.run_id or result["status"] != "complete":
        raise ValueError("run identity or completion status")
    expected = cell.budget
    if result["actual_updates"] != expected["updates"] or result["optimizer_counters"] != [expected["updates"]]:
        raise ValueError("fixed update budget")
    if result["actual_targets"] != expected["updates"] * expected["batch"] * expected["targets_per_example"]:
        raise ValueError("fixed target budget")
    steps = [row["step"] for row in result["curves"]]
    if steps != validation_steps(expected["updates"]):
        raise ValueError("validation checkpoint accounting")
    if not result["test"]["count"] or not finite(result):
        raise ValueError("missing or nonfinite metrics")
    if cell.dataset == "noise" and result["test"]["evaluated_count"] != 2 * 7 * 4096:
        raise ValueError("noise test coverage")
    if cell.dataset == "stories" and any(row["count"] != 2048 for row in result["context"]):
        raise ValueError("TinyStories context coverage")
    weights = ROOT / result["weights"]
    if not weights.is_file() or file_hash(weights) != result["weights_sha256"]:
        raise ValueError("missing or corrupt final weights")
    return result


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


def collect(cell, blocked, verify=True):
    folder = RUNS / cell.run_id
    if cell.dataset in blocked:
        return {**cell.row(), "status": "blocked", "failure_reason": blocked[cell.dataset]}
    path = folder / "result.json"
    if path.exists():
        try:
            result = read_json(path)
            return validated(cell, result) if verify else result
        except (KeyError, OSError, ValueError) as error:
            return {**cell.row(), "status": "invalid", "failure_reason": str(error), **progress_count(cell)}
    failure = folder / "failed.json"
    if failure.exists():
        return {**cell.row(), **read_json(failure)}
    return {**cell.row(), "status": "pending", **progress_count(cell)}


@dataclass
class Job:
    cell: object
    process: subprocess.Popen
    microbatch: int
    numerical_retries: int
    started: float


def launch(cell, claim, attempt, concurrency):
    folder = RUNS / cell.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "error.json").unlink(missing_ok=True)
    microbatch = attempt.get("microbatch", 32)
    numerical_retries = attempt.get("numerical_retries", 0)
    overrides = {"retry": attempt.get("retry", 0), "concurrency": concurrency}
    options = [sys.executable, "-u", "train.py", "--cell", json.dumps(cell.row()),
               "--microbatch", str(microbatch), "--overrides", json.dumps(overrides)]
    log = REPORTS / "journals" / f"{cell.run_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(options, cwd=ROOT, env={**os.environ, **ENV}, stdout=stream,
                                   stderr=subprocess.STDOUT, pass_fds=(claim.fileno(),))
    journal("run_started", run_id=cell.run_id, pid=process.pid, microbatch=microbatch,
            retry=attempt.get("retry", 0), tf32=CONFIG["tf32"], concurrency=concurrency)
    return Job(cell, process, microbatch, numerical_retries, time.monotonic())


def first_start(suite):
    if JOURNAL.is_file():
        for line in JOURNAL.read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event["event"] == "sweep_started" and event["suite"] == suite:
                return event["epoch_seconds"]
    return time.time()


def last_completion(suite):
    completed = {}
    if JOURNAL.is_file():
        with JOURNAL.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event["event"] == "sweep_complete" and event["suite"] == suite:
                    completed = event
    return completed


def write_final_report(status, suite, elapsed=None, concurrency=None):
    from archive import reconcile

    results = list(status.values())
    check = reconcile(results)
    output = REPORTS / "final" if suite == "default" else REPORTS / "final" / "long"
    return generate(results, output, elapsed, concurrency, archive_check=check, package=True)


def write_status(status, suite):
    path = REPORTS / ("runs.csv" if suite == "default" else "runs_long.csv")
    save_csv(path, map(flatten, status.values()))


def validate_expected_counts(result, expected_counts):
    cell_count = expected_counts[result["dataset"]]
    if result["test"].get("evaluated_count", result["test"]["count"]) != cell_count["test"]:
        raise ValueError("test target count disagrees with the fixed evaluation windows")
    if any(row.get("evaluated_count", row["count"]) != cell_count["validation"] for row in result["curves"]):
        raise ValueError("validation target count disagrees with the fixed evaluation windows")
    if ({(row["position_protocol"], row["context"]) for row in result["context"]}
        != {(protocol, size) for protocol in ("reindexed", "target_at_63") for size in (8, 16, 32, 64)}
        or {row["count"] for row in result["context"]} != {cell_count["context"]}):
        raise ValueError("TinyStories matched context target count disagrees with fixed indices")


def evaluation_counts(versions, blocked):
    from data import Task

    counts = {}
    for dataset in versions:
        if dataset in blocked:
            continue
        if dataset == "noise":
            counts[dataset] = {"validation": 2 * 4 * 512, "test": 2 * 7 * 4096}
            continue
        task = Task(dataset)
        counts[dataset] = {split: sum(int(batch[2].sum()) for batch, _ in task.eval_batches(split, 128))
                           for split in ("validation", "test")}
        if dataset == "stories":
            counts[dataset]["context"] = len(task.indices["context"])
    return counts


def report_eta(status, concurrency, pilot):
    completed = [row for row in status.values() if row["status"] == "complete"]
    if not completed:
        return pilot.get("estimate_hours")
    estimates = defaultdict_timing(completed)
    seconds = 0.0
    for row in status.values():
        if row["status"] not in ("pending", "running"):
            continue
        same = (row["dataset"], row["tier"], row["depth"], row["mixer"])
        fallback = (row["dataset"],)
        matching = estimates.get(same, estimates.get(fallback, []))
        if not matching:
            return pilot.get("estimate_hours")
        seconds += sum(matching) / len(matching)
    return seconds / max(concurrency, 1) / 3600


def defaultdict_timing(completed):
    groups = {}
    for row in completed:
        for key in ((row["dataset"], row["tier"], row["depth"], row["mixer"]), (row["dataset"],)):
            groups.setdefault(key, []).append(row["elapsed_seconds"])
    return groups


def process_queue(cells, status, concurrency, claim, suite, pilot, expected_counts, retry_failed):
    active = {}
    safety_limit = concurrency
    started = first_start(suite)
    journal("sweep_started", suite=suite, concurrency=concurrency, planned=len(cells))
    for stage in sorted({cell.stage for cell in cells}):
        selected = [cell for cell in cells if cell.stage == stage]
        queue = deque(cell for cell in selected
                      if status[cell.run_id]["status"] in {"pending", "invalid"} or
                      (retry_failed and status[cell.run_id]["status"] == "failed"))
        for cell in queue:
            if status[cell.run_id]["status"] == "invalid":
                artifact = RUNS / cell.run_id / "result.json"
                artifact.replace(artifact.with_name(f"invalid-{time.time_ns()}.json"))
            if retry_failed:
                (RUNS / cell.run_id / "failed.json").unlink(missing_ok=True)
                (RUNS / cell.run_id / "attempt.json").unlink(missing_ok=True)
        journal("stage_started", stage=stage, pending=len(queue))
        while queue or active:
            while queue and len(active) < safety_limit:
                cell = queue.popleft()
                attempt_path = RUNS / cell.run_id / "attempt.json"
                attempt = read_json(attempt_path) if attempt_path.exists() else {}
                job = launch(cell, claim, attempt, safety_limit)
                active[cell.run_id] = job
                status[cell.run_id] = {**cell.row(), "status": "running", **progress_count(cell)}
            finished = [(key, job) for key, job in active.items() if job.process.poll() is not None]
            for key, job in finished:
                del active[key]
                cell = job.cell
                folder = RUNS / key
                result = collect(cell, {})
                if result["status"] == "complete" and job.process.returncode == 0:
                    try:
                        validate_expected_counts(result, expected_counts)
                    except ValueError as error:
                        result = {**cell.row(), "status": "invalid", "failure_reason": str(error)}
                    else:
                        status[key] = result
                        journal("run_complete", run_id=key, updates=result["actual_updates"],
                                targets=result["actual_targets"], seconds=result["elapsed_seconds"])
                        continue
                error_file = folder / "error.json"
                error = (read_json(error_file) if error_file.exists()
                         else {"kind": "worker", "reason": result.get("failure_reason", f"exit {job.process.returncode}")})
                path = folder / "attempt.json"
                attempt = read_json(path) if path.exists() else {}
                attempt["retry"] = attempt.get("retry", 0) + 1
                if error["kind"] == "oom" and safety_limit > 1:
                    safety_limit = max(1, safety_limit // 2)
                    retry = True
                elif error["kind"] == "oom" and job.microbatch > 1:
                    attempt["microbatch"] = max(1, job.microbatch // 2)
                    retry = True
                elif error["kind"] == "numerical" and job.numerical_retries == 0:
                    attempt["numerical_retries"] = 1
                    retry = True
                else:
                    retry = False
                if retry:
                    save_json(path, attempt)
                    queue.appendleft(cell)
                    status[key] = {**cell.row(), "status": "pending", **progress_count(cell)}
                    journal("run_retry", run_id=key, reason=error["reason"], concurrency=safety_limit, **attempt)
                else:
                    failure = {"status": "failed", "failure_reason": error["reason"], "failure_kind": error["kind"],
                               **progress_count(cell)}
                    save_json(folder / "failed.json", failure)
                    status[key] = {**cell.row(), **failure}
                    journal("run_failed", run_id=key, **failure)
            if finished:
                write_status(status, suite)
                if any(result["status"] == "complete" for result in status.values()):
                    remaining = report_eta(status, safety_limit, pilot)
                    save_json(PRELIMINARY / "updated_eta.json",
                              {"remaining_hours": remaining, "concurrency": safety_limit,
                               "completed": sum(row["status"] == "complete" for row in status.values()),
                               "epoch_seconds": time.time()})
            if active:
                time.sleep(0.5)
        stage_results = [status[cell.run_id] for cell in selected]
        stage_status = {row["run_id"]: row["status"] for row in stage_results}
        save_json(PRELIMINARY / f"{suite}_stage_{stage}.json", stage_status)
        journal("stage_complete", suite=suite, stage=stage,
                status_counts={name: list(stage_status.values()).count(name) for name in set(stage_status.values())})
    return time.time() - started, safety_limit


def commit_artifacts():
    relative = str(ROOT.relative_to(ROOT.parent))
    subprocess.run(["git", "add", "--", relative], cwd=ROOT.parent, check=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet", "--", relative], cwd=ROOT.parent)
    if diff.returncode == 1:
        subprocess.run(["git", "commit", "--quiet", "--only", "-m", "Record LBM Experiment 02 sweep artifacts",
                        "--", relative], cwd=ROOT.parent, check=True)
    else:
        diff.check_returncode()


def detach(claim, args):
    options = [sys.executable, "-u", str(ROOT / "sweep.py"), "run", "--suite", args.suite,
               "--lock-fd", str(claim.fileno())]
    if args.concurrency is not None:
        options.extend(("--concurrency", str(args.concurrency)))
    if args.retry_failed:
        options.append("--retry-failed")
    if args.commit_results:
        options.append("--commit-results")
    log_path = REPORTS / "sweep.log"
    with log_path.open("a", encoding="utf-8") as log:
        print(f"Starting {args.suite} at epoch {time.time():.3f}", file=log, flush=True)
        child = subprocess.Popen(options, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, env={**os.environ, **ENV},
                                 start_new_session=True, pass_fds=(claim.fileno(),))
    (REPORTS / "sweep.pid").write_text(f"{child.pid}\n")
    print(f"Started {args.suite} sweep in background (PID {child.pid}).")
    print(f"Queue journal: {JOURNAL}")
    print(f"Worker journals: {REPORTS / 'journals'}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "manifest", "run", "launch", "report"))
    parser.add_argument("--suite", choices=("default", "long"), default="default")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--force", action="store_true", help="Rebuild prepared data when using prepare")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be positive")
    os.environ.update(ENV)
    REPORTS.mkdir(parents=True, exist_ok=True)
    lock = os.fdopen(args.lock_fd, "w") if args.lock_fd is not None else (REPORTS / ".sweep.lock").open("w")
    with lock as claim:
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "The experiment queue already holds the lock.\n")
        if args.action == "launch":
            return detach(claim, args)
        if args.action == "prepare":
            runtime()
            _, blocked = setup_data(args.datasets, args.force)
            return int(bool(blocked))
        versions, blocked = setup_data(DATASETS)
        cells = manifest(args.suite, versions)
        manifest_name = "manifest.csv" if args.suite == "default" else "manifest_long.csv"
        save_csv(REPORTS / manifest_name, (cell.row() for cell in cells))
        status = {cell.run_id: collect(cell, blocked) for cell in cells}
        expected_counts = evaluation_counts(versions, blocked)
        for key, result in list(status.items()):
            if result["status"] == "complete":
                try:
                    validate_expected_counts(result, expected_counts)
                except ValueError as error:
                    status[key] = {**result, "status": "invalid", "failure_reason": str(error)}
        write_status(status, args.suite)
        if args.action == "manifest":
            print(f"{len(cells)} cells, {sum(cell.budget['updates'] for cell in cells):,} optimizer updates.")
            return 0
        if args.action == "report":
            completed = last_completion(args.suite)
            final = write_final_report(status, args.suite, completed.get("elapsed_seconds"), completed.get("chosen_concurrency"))
            if args.commit_results and not final["issues"]:
                commit_artifacts()
            return int(bool(final["issues"]))
        pilot_path = PRELIMINARY / "pilot.json"
        pilot = read_json(pilot_path) if pilot_path.is_file() else {}
        concurrency = args.concurrency or pilot.get("chosen_concurrency", 1)
        if shutil.disk_usage(ROOT).free < 8 * 1024**3:
            parser.exit(2, "Experiment 02 requires 8 GiB of free disk for weights, journals and reports.\n")
        elapsed, final_concurrency = process_queue(cells, status, concurrency, claim, args.suite,
                                                   pilot, expected_counts, args.retry_failed)
        write_status(status, args.suite)
        final = write_final_report(status, args.suite, elapsed, concurrency)
        journal("sweep_complete", suite=args.suite, elapsed_seconds=elapsed, status_counts=final["status_counts"],
                chosen_concurrency=concurrency, final_concurrency=final_concurrency)
        if args.commit_results:
            commit_artifacts()
        return int(bool(final["issues"] or final["incomplete_run_ids"]))


if __name__ == "__main__":
    sys.exit(main())
