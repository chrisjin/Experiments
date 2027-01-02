"""Compare concurrent job throughput on a fixed mix outside the sweep."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from data import Task, to_device
from metrics import context_evaluation, evaluate, loss_sum
from models import Model
from protocol import Cell, CONFIG, DATASETS, REPORTS, ROOT, manifest, read_json, save_json
from train import configure, make_optimizer

PILOT = REPORTS / "preliminary"
MIXTURE = [
    ("noise", "A", 1, 1), ("noise", "J", 1, 1), ("noise", "G", 3, 1),
    ("shakespeare", "C", 2, 1), ("shakespeare", "J", 3, 1),
    ("stories", "A", 3, 1), ("stories", "E", 2, 1), ("stories", "F", 3, 2),
    ("stories", "G", 2, 4), ("stories", "J", 3, 8),
]
SAMPLES = 20
DEVICE = torch.device("cuda")


def gpu_info():
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.used",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    return tuple(int(token.strip()) for token in line.split(","))


def measure_update(model, opt, task, cell, step):
    full = to_device(task.sample(cell.seed, step, cell.budget["batch"]), DEVICE)
    batch = cell.budget["batch"]
    targets = batch * cell.budget["targets_per_example"]
    opt.zero_grad(set_to_none=True)
    finite = torch.ones((), dtype=torch.bool, device=DEVICE)
    for offset in range(0, batch, 32):
        x, y, valid = [array[offset:offset + 32] for array in full]
        logits, _, layers_finite = model(x, valid)
        loss = loss_sum(logits, y, valid, model.synthetic) / targets
        finite &= layers_finite & torch.isfinite(loss)
        loss.backward()
    norm = clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    if not bool((finite & torch.isfinite(norm)).item()):
        raise FloatingPointError(cell.run_id)
    opt.step()
    tensors = [state[field] for state in opt.state.values() for field in ("exp_avg", "exp_avg_sq", "step")]
    states = torch._foreach_norm([*model.parameters(), *tensors], ord=float("inf"))
    if not bool(torch.isfinite(torch.stack(states)).all().item()):
        raise FloatingPointError(cell.run_id)


def benchmark_worker(work, slot, size):
    configure(DEVICE, CONFIG["tf32"])
    tasks = {}
    ready = []
    for dataset, mixer, tier, depth in MIXTURE[slot::size]:
        if dataset not in tasks:
            tasks[dataset] = Task(dataset)
        task = tasks[dataset]
        cell = Cell(dataset, mixer, tier, depth, 101, tier, task.metadata["fingerprint"])
        model = Model(cell, task.vocab_size).to(DEVICE)
        optimizer = make_optimizer(model, DEVICE)
        warmup_seen = set()
        for step in range(40 if dataset == "noise" else 2):
            seq = task.sample(cell.seed, step, cell.budget["batch"])[0].shape[1]
            if dataset != "noise" or seq not in warmup_seen:
                measure_update(model, optimizer, task, cell, step)
                warmup_seen.add(seq)
            if len(warmup_seen) == 4:
                break
        ready.append((task, cell, model, optimizer))
    save_json(work / f"ready-{slot}.json", {"models": len(ready)})
    while not (work / "go.json").exists():
        time.sleep(0.02)
    results = []
    for task, cell, model, optimizer in ready:
        model.train()
        started = time.monotonic()
        for step in range(100, 100 + SAMPLES):
            measure_update(model, optimizer, task, cell, step)
        torch.cuda.synchronize()
        results.append({**cell.row(), "training_seconds": time.monotonic() - started})
    train_finished = time.monotonic()
    save_json(work / f"timed-{slot}.json", {"training_finished": train_finished, "jobs": results})
    if size == 1:
        for row, (task, cell, model, _) in zip(results, ready):
            for split in ("validation", "test"):
                limit = 128 if task.dataset == "noise" else 256
                measured, *_ = evaluate(model, task, split, DEVICE, 64, limit=limit, diagnostics=(split == "test"))
                row[f"{split}_seconds"] = measured["eval_seconds"]
                row[f"{split}_targets"] = measured.get("evaluated_count", measured["count"])
            if task.dataset == "stories":
                started = time.monotonic()
                context_evaluation(model, task, DEVICE, 64, limit=256)
                row["context_seconds"] = time.monotonic() - started
    save_json(work / f"finished-{slot}.json", {"jobs": results, "memory_bytes": torch.cuda.max_memory_reserved()})


def benchmark_round(root, size):
    work = root / str(size)
    work.mkdir(parents=True)
    workers = []
    try:
        for slot in range(size):
            with (work / f"worker-{slot}.log").open("w") as log:
                process = subprocess.Popen(
                    [sys.executable, "pilot.py", "--worker", str(work), str(slot), str(size)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                )
            workers.append(process)
        while not all((work / f"ready-{slot}.json").exists() for slot in range(size)):
            if any(proc.poll() is not None for proc in workers):
                raise RuntimeError(f"Pilot workers failed before benchmark. See {work}")
            time.sleep(0.15)
        total, peak = gpu_info()
        start = time.monotonic()
        save_json(work / "go.json", {"start": start})
        while not all((work / f"timed-{slot}.json").exists() for slot in range(size)):
            if any(proc.poll() not in (None, 0) for proc in workers):
                raise RuntimeError(f"Pilot workers failed during benchmark. See {work}")
            _, used = gpu_info()
            peak = max(peak, used)
            time.sleep(0.12)
        finished = max(read_json(work / f"timed-{slot}.json")["training_finished"] for slot in range(size))
        for proc in workers:
            if proc.wait() != 0:
                raise RuntimeError(f"Pilot workers failed after benchmark. See {work}")
        rows = [row for slot in range(size) for row in read_json(work / f"finished-{slot}.json")["jobs"]]
        return {"jobs": size, "wall_seconds": finished - start, "updates": SAMPLES * len(MIXTURE),
                "updates_per_second": SAMPLES * len(MIXTURE) / (finished - start),
                "peak_gpu_mib": peak, "total_gpu_mib": total, "measurements": rows}
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def family(mixer):
    if mixer in "FGHIJ":
        return "pair"
    if mixer == "C":
        return "recurrent"
    return "other"


def estimate(single, rate):
    versions = {dataset: Task(dataset).metadata["fingerprint"] for dataset in DATASETS}
    total, by_stage = 0.0, defaultdict(float)
    for cell in manifest("default", versions):
        candidates = [row for row in single["measurements"] if row["dataset"] == cell.dataset]
        reference = min(candidates, key=lambda row: (
            family(row["mixer"]) != family(cell.mixer),
            abs(np.log2(row["depth"] / cell.depth)),
            row["mixer"] != cell.mixer,
            abs(row["tier"] - cell.tier),
        ))
        depth_scale = (cell.depth / reference["depth"]) ** 0.82
        updates = cell.budget["updates"]
        seconds = reference["training_seconds"] / SAMPLES * updates
        eval_factors = {"noise": (4, 32), "shakespeare": (3.4, 3.4), "stories": (4, 16)}
        val_factor, test_factor = eval_factors[cell.dataset]
        seconds += 5 * reference["validation_seconds"] * val_factor + reference["test_seconds"] * test_factor
        seconds += reference.get("context_seconds", 0.0) * 8
        estimated = (seconds * depth_scale + 2.0) / max(1.0, rate)
        by_stage[cell.stage] += estimated
        total += estimated
    return {"estimate_hours": total / 3600, "low_hours": total * 0.65 / 3600,
            "high_hours": total * 1.6 / 3600,
            "stage_hours": {stage: seconds / 3600 for stage, seconds in by_stage.items()},
            "method": "Mixed measured GPU training and evaluation, scaled to fixed budgets; broad range allows "
                      "architecture, process startup, diagnostic cost and scheduling variation."}


def run_pilot():
    root = PILOT / "benchmark_work" / str(time.time_ns())
    results = []
    for size in (1, 2, 5, 10):
        try:
            row = benchmark_round(root, size)
            results.append(row)
            print(f"{size} concurrent jobs: {row['updates_per_second']:.1f} updates/s, "
                  f"{row['peak_gpu_mib']} MiB peak", flush=True)
        except RuntimeError as error:
            results.append({"jobs": size, "error": str(error)})
            print(str(error), flush=True)
        save_json(PILOT / "pilot.json", {"benchmarks": results})
    safe = [row for row in results if "updates_per_second" in row
            and row["peak_gpu_mib"] < 0.8 * row["total_gpu_mib"]]
    chosen = max(safe, key=lambda row: row["updates_per_second"])
    single = results[0]
    speedup = chosen["updates_per_second"] / single["updates_per_second"]
    output = {"chosen_concurrency": chosen["jobs"], "aggregate_speedup": speedup,
              "benchmarks": results, **estimate(single, speedup)}
    save_json(PILOT / "pilot.json", output)
    print(json.dumps({key: value for key, value in output.items() if key != "benchmarks"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    if args.worker:
        work, slot, size = args.worker
        benchmark_worker(Path(work), int(slot), int(size))
    else:
        run_pilot()
