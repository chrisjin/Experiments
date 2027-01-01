"""Launch and resume the RTX 5090 sweep, or inspect committed results."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from collections import deque
from datetime import datetime
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import platform
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

import torch

from model import ARCHITECTURES, configure
from storage import Condition, Journal, PairedData, atomic_bytes, conditions, csv_bytes, db_path
from train import worker


HERE = Path(__file__).resolve().parent


def save_json(path, payload):
    atomic_bytes(path, (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode())


def snapshot(root, grid, horizon, failed=None):
    status = []
    for condition in grid:
        path = db_path(root, condition)
        state = None
        if path.exists():
            try:
                with Journal.open(path, readonly=True) as journal:
                    state = journal.state()
            except Exception:
                # A worker can create the file before SQLite creates the schema.
                if path.stat().st_size and path.stat().st_size > 4096:
                    raise
        row = {
            "run": condition.name, "architecture": condition.architecture, "seed": condition.seed,
            "attempts": 0, "updates": 0, "pending_updates": 0, "status": "unstarted",
        }
        if state is not None:
            row.update(
                attempts=state["position"], updates=state["updates"],
                pending_updates=state["pending_steps"] or 0, status="incomplete",
            )
            if state["terminal"]:
                row.update(status=state["terminal"], diagnostics=json.loads(state["diagnostics"]))
            elif row["attempts"] >= horizon:
                row["status"] = "complete"
        if failed and condition.name in failed and row["status"] not in ("complete", "numerical_error"):
            row["status"] = failed[condition.name]
        status.append(row)
    return status


def totals(rows):
    return (sum(row["attempts"] for row in rows),
            sum(row["updates"] + row["pending_updates"] for row in rows))


def stamp():
    return datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")


def duration(seconds):
    return f"{seconds / 3600:.2f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


class Scheduler:
    def __init__(self, root, config, data, status_file):
        self.ctx = mp.get_context("spawn")
        self.root = root
        self.config = config
        self.data = data
        self.limit = config["schedule"]["workers"]
        self.report_seconds = config["schedule"]["report_seconds"]
        self.status_file = status_file
        self.failed = {}
        self.stop = False

    def request_stop(self, *_):
        self.stop = True

    def run(self, grid, horizon, label):
        rows = snapshot(self.root, grid, horizon, self.failed)
        jobs = deque(condition for condition, row in zip(grid, rows)
                     if row["status"] not in ("complete", "numerical_error")
                     and condition.name not in self.failed)
        active, cancelled = {}, False
        start = time.monotonic()
        base_attempts, base_updates = totals(rows)
        report_at = start + self.report_seconds
        work_remaining = sum(horizon - row["attempts"] for row in rows if row["status"] in (
            "unstarted", "incomplete",
        ))

        def progress():
            rows = snapshot(self.root, grid, horizon, self.failed)
            attempts, updates = totals(rows)
            elapsed = max(time.monotonic() - start, 0.001)
            attempt_rate = (attempts - base_attempts) / elapsed
            step_rate = (updates - base_updates) / elapsed
            remaining = sum(horizon - row["attempts"] for row in rows if row["status"] in (
                "unstarted", "incomplete",
            ))
            eta = remaining / attempt_rate if attempt_rate > 0 else (0 if remaining == 0 else None)
            done = sum(row["status"] == "complete" for row in rows)
            errors = sum(row["status"] == "numerical_error" for row in rows)
            line = (
                f"{stamp()} {label} active={len(active)}/{self.limit} "
                f"runs={done}/{len(grid)} errors={errors} attempts={attempts}/{len(grid) * horizon} "
                f"updates={updates} throughput={attempt_rate:.2f} attempts/s, {step_rate:.1f} updates/s "
                f"ETA={duration(eta) if eta is not None else 'pending'}"
            )
            print(line, flush=True)
            save_json(self.status_file, {
                "timestamp": stamp(), "phase": label, "horizon": horizon, "active": len(active),
                "limit": self.limit, "attempts": attempts, "updates": updates,
                "attempts_per_second": attempt_rate, "updates_per_second": step_rate,
                "eta_seconds": eta, "elapsed_seconds": elapsed, "runs": rows,
            })
            return rows

        if jobs:
            print(f"{stamp()} {label} starting {len(jobs)} trajectories with up to {self.limit} CUDA workers; "
                  f"{work_remaining} keys outstanding", flush=True)
        while active or (jobs and not self.stop):
            if self.stop and not cancelled:
                for process in active.values():
                    if process.is_alive():
                        process.terminate()
                cancelled = True
            for condition, process in list(active.items()):
                if process.is_alive():
                    continue
                process.join()
                del active[condition]
                code = process.exitcode
                if self.stop:
                    continue
                if code == 42 and self.limit > 1:
                    self.limit -= 1
                    jobs.appendleft(condition)
                    print(f"{stamp()} CUDA OOM in {condition.name}; reducing concurrency to {self.limit}", flush=True)
                elif code != 0:
                    self.failed[condition.name] = "cuda_oom" if code == 42 else "worker_error"
                    print(f"{stamp()} {condition.name} exited with status {code}", flush=True)
                else:
                    row, = snapshot(self.root, [condition], horizon)
                    if row["status"] not in ("complete", "numerical_error"):
                        self.failed[condition.name] = "worker_unfinished"
            while jobs and len(active) < self.limit and not self.stop:
                condition = jobs.popleft()
                process = self.ctx.Process(
                    target=worker, args=(self.root, condition, self.config, self.data, horizon),
                    name=condition.name,
                )
                process.start()
                active[condition] = process
            if time.monotonic() >= report_at:
                progress()
                report_at = time.monotonic() + self.report_seconds
            if active:
                time.sleep(0.25)
        return progress()


def ordered_grid(config):
    seeds = config["seeds"]
    names = list(ARCHITECTURES)
    return [
        Condition(names[(offset + 3 * j) % len(names)], seed)
        for offset in range(len(names))
        for j, seed in enumerate(seeds)
    ]


def run(root, config, horizon):
    configure()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the empirical sweep")
    properties = torch.cuda.get_device_properties(0)
    if "5090" not in properties.name:
        raise RuntimeError(f"Expected an RTX 5090 at cuda:0, found {properties.name}")
    reports = root / "reports"
    preliminary = reports / "preliminary"
    preliminary.mkdir(parents=True, exist_ok=True)
    with (reports / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = PairedData(root, config, max(horizon, config["pilot"]["horizon"]))
        atomic_bytes(reports / "manifest.csv", csv_bytes(data.manifest(config, horizon)))
        command = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        nvidia_smi = subprocess.run(command, check=False, capture_output=True, text=True)
        save_json(reports / "environment.json", {
            "platform": platform.platform(), "python": platform.python_version(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": properties.name, "compute_capability": [properties.major, properties.minor],
            "gpu_bytes": properties.total_memory, "nvidia_driver": nvidia_smi.stdout.splitlines()[0],
            "float_dtype": "float32", "tf32": False, "autocast": False,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"], "adam_fused": True,
        })
        save_json(reports / "requested_horizon.json", {"horizon": horizon})
        scheduler = Scheduler(root, config, data, reports / "progress.json")
        signal.signal(signal.SIGINT, scheduler.request_stop)
        signal.signal(signal.SIGTERM, scheduler.request_stop)
        pilot = config["pilot"]
        pilot_path = preliminary / "pilot.json"
        if not pilot_path.exists():
            grid = [Condition(name, pilot["seed"]) for name in pilot["architectures"]]
            pilot_length = min(horizon, pilot["horizon"])
            scheduler.run(grid, pilot_length, "pilot")
            if scheduler.stop:
                return
            atomic_bytes(pilot_path, scheduler.status_file.read_bytes())
        scheduler.failed.clear()
        rows = scheduler.run(ordered_grid(config), horizon, "sweep")
        if not scheduler.stop:
            from analysis import analyze

            complete = all(row["status"] in ("complete", "numerical_error") for row in rows)
            analyze(root, config, horizon, final=complete, statuses=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status", "analyze"))
    parser.add_argument("--root", type=Path, default=HERE, help="results root for a separate run")
    parser.add_argument("--horizon", type=int)
    args = parser.parse_args()
    config = json.loads((HERE / "config.json").read_text())
    path = args.root / "reports" / "requested_horizon.json"
    saved = json.loads(path.read_text())["horizon"] if path.exists() else config["horizon"]
    horizon = saved if args.horizon is None else args.horizon
    if horizon < 1 or (args.command == "run" and path.exists() and horizon < saved):
        parser.error("Use a positive horizon and a separate root to run a shorter protocol")
    if args.command == "run":
        run(args.root, config, horizon)
    elif args.command == "status":
        print(json.dumps(snapshot(args.root, conditions(config), horizon), indent=2))
    else:
        from analysis import analyze

        statuses = snapshot(args.root, conditions(config), horizon)
        final = all(row["status"] in ("complete", "numerical_error") for row in statuses)
        analyze(args.root, config, horizon, final=final, statuses=statuses)


if __name__ == "__main__":
    main()
