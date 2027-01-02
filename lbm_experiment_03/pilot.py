"""Matched synchronized five- and fifteen-job throughput pilots."""
import argparse
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from torch.nn.utils import clip_grad_norm_

from data import Task, to_device
from metrics import loss_sum
from models import Model
from protocol import Cell, CONFIG, REPORTS, ROOT, read_json, save_csv, save_json
from train import configure, lr_factor, make_optimizer

PILOT = REPORTS / "preliminary"
MIXTURE = ("A", "B", "C", "D", "L")
DEVICE = torch.device("cuda")
SECONDS = 15
TARGETS_PER_UPDATE = 2048


def measure_update(model, opt, task, cell, step, microbatch):
    full = to_device(task.sample(cell.seed, step, cell.budget["batch"]), DEVICE)
    batch = cell.budget["batch"]
    targets = batch * cell.budget["targets_per_example"]
    opt.zero_grad(set_to_none=True)
    finite = torch.ones((), dtype=torch.bool, device=DEVICE)
    for offset in range(0, batch, microbatch):
        x, y, valid = [array[offset:offset + microbatch] for array in full]
        logits, _, layers_finite = model(x, valid, fully_valid=True)
        loss = loss_sum(logits, y, valid, model.synthetic) / targets
        finite &= layers_finite & torch.isfinite(loss) & torch.isfinite(logits).all()
        loss.backward()
    norm = clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    if not bool((finite & torch.isfinite(norm)).item()):
        raise FloatingPointError(cell.run_id)
    opt.step()
    tensors = [state[field] for state in opt.state.values() for field in ("exp_avg", "exp_avg_sq", "step")]
    states = torch._foreach_norm([*model.parameters(), *tensors], ord=float("inf"))
    if not bool(torch.isfinite(torch.stack(states)).all().item()):
        raise FloatingPointError(cell.run_id)



def telemetry():
    command = ["nvidia-smi", "--query-gpu=memory.total,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    line = subprocess.check_output(command, text=True, timeout=5).splitlines()[0]
    total, used, utilization = map(int, line.split(","))
    cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    ram = {line.split(":")[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith(("MemTotal:", "MemAvailable:"))}
    return {"gpu_total_mib": total, "gpu_used_mib": used, "gpu_utilization_pct": utilization,
            "host_memory_used_mib": (ram["MemTotal"] - ram["MemAvailable"]) / 1024,
            "cpu_total_ticks": sum(cpu), "cpu_idle_ticks": cpu[3] + cpu[4]}


def benchmark_worker(work, slot, microbatch):
    startup = time.monotonic()
    configure(DEVICE, CONFIG["tf32"])
    task = Task("stories")
    layout = MIXTURE[slot % len(MIXTURE)]
    cell = Cell("stories", layout, 3, 8, 9000 + slot, task.metadata["fingerprint"], "pilot")
    model = Model(cell, task.vocab_size).to(DEVICE)
    optimizer = make_optimizer(model, DEVICE)
    model.train()

    def update(step):
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * lr_factor(step, cell.budget["updates"])
        measure_update(model, optimizer, task, cell, step, microbatch)
        torch.cuda.synchronize()

    for step in range(5):
        update(step)
    save_json(work / f"ready-{slot}.json", {"startup_seconds": time.monotonic() - startup})
    while not (work / "go.json").exists():
        time.sleep(0.02)
    timing = read_json(work / "go.json")
    time.sleep(max(0, timing["start"] - time.monotonic()))
    started = time.monotonic()
    completed = 0
    while time.monotonic() < timing["end"]:
        update(5 + completed)
        if time.monotonic() <= timing["end"]:
            completed += 1
    save_json(work / f"finished-{slot}.json", {
        "slot": slot, "run_id": cell.run_id, "layout_id": layout, "updates": completed,
        "targets": completed * TARGETS_PER_UPDATE, "start_delay_seconds": started - timing["start"],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        **read_json(work / f"ready-{slot}.json"),
    })


def benchmark_round(root, size, microbatch):
    work = root / f"{size}-batch-{microbatch}"
    work.mkdir(parents=True)
    workers = []
    try:
        for slot in range(size):
            with (work / f"worker-{slot}.log").open("w") as log:
                workers.append(subprocess.Popen(
                    [sys.executable, str(ROOT / "pilot.py"), "--worker", str(work), str(slot), str(microbatch)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                ))
        expiry = time.monotonic() + 300
        while not all((work / f"ready-{slot}.json").is_file() for slot in range(size)):
            if any(proc.poll() is not None for proc in workers) or time.monotonic() > expiry:
                raise RuntimeError(f"Pilot startup failed. See {work}")
            time.sleep(0.1)
        start = time.monotonic() + 0.5
        end = start + SECONDS
        save_json(work / "go.json", {"start": start, "end": end})
        samples = []
        while time.monotonic() < end:
            samples.append({"elapsed_seconds": time.monotonic() - start, **telemetry()})
            time.sleep(0.6)
        if any(proc.wait(timeout=60) for proc in workers):
            raise RuntimeError(f"Pilot training failed. See {work}")
        rows = [read_json(work / f"finished-{slot}.json") for slot in range(size)]
        counts = [row["updates"] for row in rows]
        if min(counts) == 0:
            raise RuntimeError(f"Some pilot workers made zero updates. See {work}")
        updates = sum(counts)
        cpu_total = samples[-1]["cpu_total_ticks"] - samples[0]["cpu_total_ticks"]
        cpu_idle = samples[-1]["cpu_idle_ticks"] - samples[0]["cpu_idle_ticks"]
        return {"jobs": size, "microbatch": microbatch, "wall_seconds": SECONDS, "updates": updates,
                "updates_per_second": updates / SECONDS, "targets_per_second": updates * TARGETS_PER_UPDATE / SECONDS,
                "median_worker_updates": statistics.median(counts), "min_worker_updates": min(counts),
                "max_worker_updates": max(counts), "peak_gpu_mib": max(s["gpu_used_mib"] for s in samples),
                "total_gpu_mib": samples[0]["gpu_total_mib"], "cpu_utilization_pct": 100 * (1 - cpu_idle / cpu_total),
                "measurements": rows, "telemetry": samples}
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)


def run_pilot():
    root = PILOT / "benchmark_work" / str(time.time_ns())
    attempts = []
    for microbatch in (32, 16, 8, 4):
        runs = []
        for size in (5, 15):
            try:
                row = benchmark_round(root, size, microbatch)
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                attempts.append({"jobs": size, "microbatch": microbatch, "error": str(error)})
                save_json(PILOT / "pilot_attempts.json", attempts)
                logs = (root / f"{size}-batch-{microbatch}").glob("worker-*.log")
                if not any(any(marker in log.read_text(errors="replace") for marker in (
                        "out of memory", "CUDNN_STATUS_ALLOC_FAILED", "CUDA_ERROR_OUT_OF_MEMORY")) for log in logs):
                    raise
                break
            runs.append(row)
            print(f"{size} jobs at microbatch {microbatch}: {row['targets_per_second']:,.0f} targets/s", flush=True)
        if len(runs) == 2:
            break
    else:
        raise RuntimeError("Fifteen workers could not complete a pilot at microbatch 4; inspect pilot_attempts.json")
    five, fifteen = runs
    ratio = fifteen["targets_per_second"] / five["targets_per_second"]
    targets = 60 * CONFIG["tasks"]["stories"]["updates"] * TARGETS_PER_UPDATE
    train_hours = targets / fifteen["targets_per_second"] / 3600
    output = {"production_concurrency": 15, "production_microbatch": microbatch, "ratio_15_over_5": ratio,
              "training_only_hours": train_hours, "benchmarks": runs, "failed_attempts": attempts}
    save_json(PILOT / "pilot.json", output)
    save_csv(PILOT / "pilot.csv", (
        {**{key: value for key, value in run.items() if key not in ("measurements", "telemetry")},
         **worker, "ratio_15_over_5": ratio}
        for run in runs for worker in run["measurements"]))
    print(f"15/5 throughput ratio {ratio:.3f}. Training-only estimate {train_hours:.2f} h.", flush=True)
    return output


if __name__ == "__main__":
    from sweep import ENV

    os.environ.update(ENV)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    if args.worker:
        work, slot, microbatch = args.worker
        benchmark_worker(Path(work), int(slot), int(microbatch))
    else:
        run_pilot()
