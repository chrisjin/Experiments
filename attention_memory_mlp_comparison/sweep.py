import argparse
import datetime as dt
import fcntl
import json
import os
import platform
import shlex
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import torch

from models import configure_cuda, generate_data, tensor_hash
from worker import ROOT, get_config


def gpu_sample():
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total",
        "--format=csv,noheader,nounits", "-i", "0",
    ], check=True, text=True, capture_output=True)
    device, driver, used, total = result.stdout.strip().split(", ")
    return {"device": device, "driver": driver, "used_mib": int(used), "total_mib": int(total)}


def prepare_data(output, config, seeds):
    directory = output / "data"
    directory.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path = directory / f"seed_{seed}.pt"
        expected = generate_data(config, seed)
        if path.exists():
            actual = torch.load(path, weights_only=True)
            if tensor_hash(*expected) != tensor_hash(*actual):
                raise RuntimeError(f"Dataset mismatch: {path}")
        else:
            temporary = path.with_suffix(".tmp")
            torch.save(expected, temporary)
            temporary.replace(path)


def finished(output, name, seed, limit):
    path = output / "trajectories" / f"{name.lower()}_seed_{seed}" / "trajectory.sqlite"
    if not path.exists():
        return False
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return bool(db.execute(
            "SELECT COUNT(*) FROM writes WHERE n = ? AND EXISTS "
            "(SELECT 1 FROM metadata WHERE key = 'initial_diagnostics')", (limit,)
        ).fetchone()[0])
    except sqlite3.OperationalError as error:
        if "no such table" not in str(error):
            raise
        return False
    finally:
        db.close()


def append_event(path, event, **details):
    entry = {"time_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **details}
    with path.open("a") as handle:
        print(json.dumps(entry), file=handle)


def run(output, smoke_items):
    config = get_config()
    configure_cuda(config["device"])
    limit = smoke_items or config["max_items"]
    seeds = config["seeds"][:1] if smoke_items else config["seeds"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_data(output, config, seeds)
        journal = output / "events.jsonl"
        started = time.monotonic()
        gpu = gpu_sample()
        peak = gpu["used_mib"]
        peak_workers = 0
        append_event(
            journal, "sweep_started", command=shlex.join([sys.executable, *sys.argv]), smoke=bool(smoke_items),
            python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
            platform=platform.platform(), gpu=gpu, write_limit=limit,
        )
        pending = [
            (name, seed) for seed in seeds for name in config["architectures"]
            if not finished(output, name, seed, limit)
        ]
        active = {}
        failures = []
        next_sample = started + 2
        while pending or active:
            for pair, process in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                append_event(journal, "worker_exited", architecture=pair[0], seed=pair[1], status=status)
                if status:
                    failures.append(pair)
                del active[pair]
            while pending and len(active) < config["max_workers"]:
                name, seed = pending.pop(0)
                directory = output / "trajectories" / f"{name.lower()}_seed_{seed}"
                directory.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable, "-u", str(ROOT / "worker.py"), "--output", str(output),
                    "--architecture", name, "--seed", str(seed), "--items", str(limit),
                ]
                with (directory / "journal.log").open("a") as log:
                    active[name, seed] = subprocess.Popen(
                        command, stdout=log, stderr=subprocess.STDOUT,
                        env=os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                    )
                print(f"started {name} seed {seed}, PID {active[name, seed].pid}", flush=True)
                append_event(journal, "worker_started", architecture=name, seed=seed, command=shlex.join(command))
                peak_workers = max(peak_workers, len(active))
            if time.monotonic() >= next_sample:
                gpu = gpu_sample()
                peak = max(peak, gpu["used_mib"])
                append_event(journal, "gpu_sample", active=len(active), **gpu)
                next_sample = time.monotonic() + 5
            if pending or active:
                time.sleep(0.4)
        append_event(
            journal, "sweep_finished", wall_seconds=time.monotonic() - started,
            peak_sampled_gpu_mib=peak, peak_workers=peak_workers, failures=failures,
        )
        return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    parser.add_argument("--smoke-items", type=int, choices=range(1, 513), metavar="1..512")
    args = parser.parse_args()
    if args.smoke_items and args.output.resolve() == (ROOT / "reports").resolve():
        parser.error("Smoke output must be separate from the full sweep")
    sys.exit(run(args.output.resolve(), args.smoke_items))
