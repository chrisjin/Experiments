"""Launch, resume, extend, inspect, and analyze the paired experiment."""

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time

import numpy as np
import torch

from storage import (
    TERMINAL_STATUSES, Journal, PairedData, atomic_bytes, conditions, csv_bytes, db_path, status_at,
)
from train import execute_slice


HERE = Path(__file__).resolve().parent


def device_for_run(backend):
    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Install a CUDA-enabled PyTorch build.")
        device = torch.device("cuda")
        torch.set_float32_matmul_precision("highest")
        torch.empty(1, device=device)
        return device
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK to run the fixed MPS protocol.")
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            f"MPS unavailable (built={torch.backends.mps.is_built()}, "
            f"macOS={platform.mac_ver()[0]}, architecture={platform.machine()}). "
            "Use a Metal-enabled session and run .venv/bin/python -u experiment.py run."
        )
    device = torch.device("mps")
    torch.empty(1, device=device)
    return device


def snapshot(root, grid, horizon):
    rows = []
    for condition in grid:
        position, pending, diagnostic = 0, None, None
        path = db_path(root, condition)
        reason = "unstarted"
        if path.exists():
            with Journal.open(path, readonly=True) as journal:
                state = journal.state()
                if state is not None:
                    position = min(state["position"], horizon)
                    pending = state["pending_steps"] if position < horizon else None
                    reason = status_at(state, horizon)
                    if position < horizon and state["diagnostics"]:
                        diagnostic = json.loads(state["diagnostics"])
        rows.append({
            "run": condition.name, "width": condition.width, "function": condition.function,
            "seed": condition.seed, "successful_writes": position, "status": reason,
            "pending_steps": pending, "diagnostics": diagnostic,
        })
    return rows


def allocated_memory(device):
    if device.type == "cuda":
        return torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    return torch.mps.driver_allocated_memory(), torch.mps.current_allocated_memory()


def print_progress(root, grid, horizon, title, elapsed, device):
    rows = snapshot(root, grid, horizon)
    counts = Counter(row["status"] for row in rows)
    total = sum(row["successful_writes"] for row in rows)
    memory = allocated_memory(device)[0] / 2**20
    print(f"{title} | {total:,} successful writes | {dict(counts)} | "
          f"{elapsed:.1f}s | {device.type.upper()} reserved {memory:.0f} MiB", flush=True)
    return rows


def schedule(root, config, grid, data, device, horizon, stopping, label, budget_seconds=None):
    remaining = deque(grid)
    started = time.monotonic()
    deadline = started + budget_seconds if budget_seconds is not None else float("inf")
    last_status = started

    def should_yield():
        return stopping() or time.monotonic() >= deadline

    while remaining and not should_yield():
        condition = remaining.popleft()
        done = execute_slice(root, config, condition, data, device, horizon, should_yield)
        if not done:
            remaining.append(condition)
        now = time.monotonic()
        if now - last_status >= 30:
            print_progress(root, grid, horizon, label, now - started, device)
            last_status = now
    return print_progress(root, grid, horizon, label, time.monotonic() - started, device)


def read_horizon(root, config, override):
    horizon_file = root / "runs" / "requested_horizon.json"
    saved = json.loads(horizon_file.read_text())["horizon"] if horizon_file.exists() else 0
    return override if override is not None else max(config["horizon"], saved)


def start(root, config, requested_horizon, pilot_only):
    device = device_for_run(config["device"])
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / ".scheduler.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A scheduler is already running for this experiment.") from error
        horizon = read_horizon(root, config, requested_horizon)
        if horizon < read_horizon(root, config, None):
            raise ValueError("The requested full horizon can only increase.")
        torch.set_num_threads(1)
        grid = conditions(config)
        pilot = config["pilot"]
        pilot_grid = [c for c in grid if c.width == pilot["width"] and c.seed == pilot["seed"]]
        data = PairedData(root, config, horizon)
        atomic_bytes(runs / "manifest.csv", csv_bytes(data.manifest(config, horizon)))
        atomic_bytes(runs / "requested_horizon.json", json.dumps({"horizon": horizon}).encode())
        environment = {
            "utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "platform": platform.platform(), "architecture": platform.machine(),
            "torch": str(torch.__version__), "numpy": np.__version__,
            "device": device.type, "dtype": "float32",
            "autocast": False, "cpu_threads": torch.get_num_threads(),
        }
        if device.type == "cuda":
            environment.update(cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
        else:
            environment.update(mps_available=True, mps_fallback=False,
                               mps_recommended_max_memory_bytes=torch.mps.recommended_max_memory())
        atomic_bytes(runs / "environment.json", json.dumps(environment, indent=2).encode())
        stop = False

        def interrupt(signum, frame):
            nonlocal stop
            stop = True

        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)

        def stopping():
            return stop

        pilot_marker = runs / "pilot.json"
        with torch.autocast(device_type=device.type, enabled=False):
            if pilot_only or not pilot_marker.exists():
                print(f"{device.type.upper()} pilot | {len(pilot_grid)} trajectories | horizon {pilot['horizon']}", flush=True)
                start_time = time.monotonic()
                rows = schedule(
                    root, config, pilot_grid, data, device, pilot["horizon"], stopping, "Pilot",
                    pilot["budget_seconds"],
                )
                for row in rows:
                    print(f"  {row['run']} | {row['successful_writes']} successful | "
                          f"{row['status']} | pending updates {row['pending_steps']}", flush=True)
                if not stop:
                    reserved, allocated = allocated_memory(device)
                    details = {
                        "horizon": pilot["horizon"], "elapsed_seconds": time.monotonic() - start_time,
                        "driver_allocated_bytes": reserved,
                        "current_allocated_bytes": allocated, "runs": rows,
                    }
                    atomic_bytes(pilot_marker, json.dumps(details, indent=2).encode())
            if not stop and not pilot_only:
                print(f"{device.type.upper()} sweep | {len(grid)} trajectories | horizon {horizon}", flush=True)
                rows = schedule(root, config, grid, data, device, horizon, stopping, "Sweep")
                if all(row["status"] in TERMINAL_STATUSES for row in rows):
                    from analysis import analyze_results
                    analyze_results(root, config, grid, horizon, False, requested_horizon=horizon)
        if stop:
            print("Interruption received. The scheduler saved its last active write.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE, help="Experiment workspace")
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="Run or resume the pilot and sweep")
    run.add_argument("--device", choices=["mps", "cuda"], help="Override the configured backend")
    run.add_argument("--pilot-only", action="store_true")
    run.add_argument("--horizon", type=int, help="Extend the requested full horizon")
    status = sub.add_parser("status")
    status.add_argument("--verbose", action="store_true")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--horizon", type=int)
    analyze.add_argument("--tables-only", action="store_true")
    analyze.add_argument("--stopped", action="store_true",
                         help="Export plots and censored results after the scheduler has stopped")
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((HERE / "config.json").read_text())
    if args.action == "run":
        if args.device is not None:
            config["device"] = args.device
        start(root, config, args.horizon, args.pilot_only)
        return
    horizon = read_horizon(root, config, getattr(args, "horizon", None))
    if horizon < 1:
        parser.error("Analysis horizon must be positive.")
    grid = conditions(config)
    if args.action == "status":
        rows = snapshot(root, grid, horizon)
        print(f"Horizon {horizon} | {sum(row['successful_writes'] for row in rows):,} "
              f"successful writes | {dict(Counter(row['status'] for row in rows))}")
        if args.verbose:
            for row in rows:
                print(f"{row['run']:30} {row['successful_writes']:5} "
                      f"{row['status']:18} pending updates={row['pending_steps']}")
        return
    from analysis import analyze_results
    if not args.stopped:
        analyze_results(root, config, grid, horizon, args.tables_only,
                        requested_horizon=read_horizon(root, config, None))
        return
    lock_path = root / "runs" / ".scheduler.lock"
    if not lock_path.is_file():
        parser.error("The stopped sweep export requires a saved scheduler workspace.")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("The scheduler is still running.")
        analyze_results(root, config, grid, horizon, args.tables_only,
                        requested_horizon=read_horizon(root, config, None), stopped=True)


if __name__ == "__main__":
    main()
