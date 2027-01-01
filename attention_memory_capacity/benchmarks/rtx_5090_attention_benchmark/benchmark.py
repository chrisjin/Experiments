"""Run and report the two matched RTX 5090 observation phases."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1]
sys.path.insert(0, str(PILOT))

from experiment import device_for_run, schedule
from storage import Condition, Journal, PairedData, atomic_bytes, csv_bytes, tensor_hash, unpack

FIXTURE_HASH = "45b6197ae1ecc2433a14f6431825e21d51dd302e83303f28aae7c6e325ffa8bb"
EXPECTED = {
    "stream": "a01406d1ffbdc8d6291aae23ec0337d94f8d9cf4d17ec374875fe769bdb585a0",
    "4": "c9479e882e75ba2fafc7d58e618c99321af0f70c2d50b87035c3c34b1b41b545",
    "16": "b783c9c1c22d293c29cf339ebf4828c413dd3e206400a65db4b3ad6885b1d5c9",
    "128": "fe98b2e4f6a0bdf5b27356189786fed70cfd9830d217a64cbddff8f30a6aa295",
}
PHASES = {"primary": (16,), "widths": (4, 128)}
RANGES = [(1, 128), (129, 384), (385, 512)]
BUDGET = 15 * 60
HORIZON = 512


def write_json(path, data):
    atomic_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def load_inputs(root, config, fixture):
    if fixture is None:
        pilot_stream = PILOT / "reports/preliminary/cuda_pilot/data/stream_s0.pt"
        source = {"kind": "regenerated_cpu"}
        if pilot_stream.is_file():
            copied_stream = root / "data" / pilot_stream.name
            copied_stream.parent.mkdir()
            shutil.copyfile(pilot_stream, copied_stream)
            source = {"kind": "copied_pilot_stream_and_regenerated_weights", "path": str(pilot_stream)}
        data = PairedData(root, config, HORIZON)
    else:
        digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
        source = {"kind": "npz", "path": str(fixture), "file_sha256": digest}
        with np.load(fixture, allow_pickle=False) as archive:
            def tensor(name, shape, dtype):
                array = archive[name]
                if array.shape != shape or array.dtype != dtype:
                    raise ValueError(f"Unexpected shape or dtype for {name}")
                return torch.from_numpy(array)

            # Use the pilot data interface with tensors supplied by the fixture.
            data = PairedData(root, {**config, "seeds": []}, HORIZON)
            data.streams[0] = (tensor("x", (512, 64), np.float32),
                               tensor("y", (512,), np.int64))
            values = tensor("w_v", (64, 16), np.float32)
            for width in config["widths"]:
                data.initial[0, width] = (
                    tensor(f"w_q_d{width:03}", (64, width), np.float32),
                    tensor(f"w_k_d{width:03}", (64, width), np.float32),
                    values,
                )

    actual = {
        "stream": data.data_hash(0, HORIZON),
        **{str(d): tensor_hash(*data.initial[0, d]) for d in config["widths"]},
    }
    paired = {
        str(d): (actual["stream"] == EXPECTED["stream"] and actual[str(d)] == EXPECTED[str(d)])
        or source.get("file_sha256") == FIXTURE_HASH
        for d in config["widths"]
    }
    verification = {
        "source": source, "expected_fixture_sha256": FIXTURE_HASH,
        "expected_tensor_sha256": EXPECTED, "actual_tensor_sha256": actual,
        "paired_by_width": paired,
    }
    return data, verification


def summarize_case(root, observed, baseline, paired):
    name = observed["run"]
    records, pending_seconds = [], None
    path = root / "runs" / f"{name}.sqlite"
    if path.exists():
        with Journal.open(path, readonly=True) as journal:
            state = journal.state(with_checkpoints=True)
            for row in journal.records(HORIZON):
                record = json.loads(row["record"])
                records.append({
                    "phase": observed["phase"], "run": name, "width": observed["width"],
                    "function": observed["function"], "seed": 0, "position": row["position"],
                    "steps": record["steps"], "cumulative_updates": record["cumulative_updates"],
                    "elapsed_seconds": record["elapsed_seconds"],
                })
            if state is not None and state["pending"] is not None:
                pending_seconds = unpack(state["pending"])["write"]["elapsed_seconds"]

    success = len(records)
    if success != observed["successful_writes"]:
        raise RuntimeError(
            f"{name}: journal contains {success} writes, scheduler observed "
            f"{observed['successful_writes']}"
        )
    checkpoint = int(baseline["checkpoint"])
    reached = success >= checkpoint
    matched = reached and paired
    mac_seconds = float(baseline["active_seconds"])
    checkpoint_seconds = sum(r["elapsed_seconds"] for r in records[:checkpoint])
    terminal = observed["status"]
    diagnostics = observed["diagnostics"] or {}
    success_updates = records[-1]["cumulative_updates"] if records else 0
    attempted = diagnostics.get("cumulative_updates_attempted",
                                success_updates + (observed["pending_steps"] or 0))
    comparison = {
        **{k: observed[k] for k in ("phase", "run", "width", "function", "seed")},
        "paired": paired, "matched": matched, "mac_checkpoint": checkpoint,
        "mac_updates": int(baseline["updates"]), "mac_active_seconds": mac_seconds,
        "cuda_checkpoint": checkpoint if reached else None,
        "cuda_checkpoint_updates": records[checkpoint - 1]["cumulative_updates"] if reached else None,
        "cuda_checkpoint_active_seconds": checkpoint_seconds if reached else None,
        "speedup": mac_seconds / checkpoint_seconds if matched else None,
        "cuda_successful_writes": success, "cuda_successful_updates": success_updates,
        "cuda_successful_active_seconds": sum(r["elapsed_seconds"] for r in records),
        "cuda_updates_attempted": attempted, "cuda_status": terminal,
        "right_censored": terminal in {"unresolved_write", "incomplete_prefix", "unstarted"},
        "pending_write": success + 1 if observed["pending_steps"] is not None else None,
        "pending_updates": observed["pending_steps"], "pending_active_seconds": pending_seconds,
    }
    ranges = []
    for first, last in RANGES:
        subset = records[first - 1:last]
        ranges.append({
            **{k: comparison[k] for k in ("phase", "run", "width", "function", "seed")},
            "first_write": first, "last_write": last, "successful_writes": len(subset),
            "observed_through": subset[-1]["position"] if subset else None,
            "range_updates": sum(r["steps"] for r in subset),
            "range_active_seconds": sum(r["elapsed_seconds"] for r in subset),
            "cumulative_updates_through_observed_write":
                subset[-1]["cumulative_updates"] if subset else None,
            "cumulative_active_seconds_through_observed_write":
                sum(r["elapsed_seconds"] for r in records[:last]) if subset else None,
            "status": "reached" if success >= last else terminal,
        })
    return comparison, ranges, records


def report(root, phases, baseline, verification, complete):
    reports = root / "reports"
    comparisons, ranges, writes = [], [], []
    for phase in phases:
        for observed in phase["trajectories"]:
            key = observed["width"], observed["function"]
            row, segments, records = summarize_case(
                reports, {**observed, "phase": phase["phase"]}, baseline[key],
                verification["paired_by_width"][str(key[0])],
            )
            comparisons.append(row)
            ranges.extend(segments)
            writes.extend(records)
    write_json(reports / "phases.json", phases)
    atomic_bytes(reports / "per_write.csv", csv_bytes(writes))
    directory = reports / ("final" if complete else "preliminary")
    atomic_bytes(directory / "comparison.csv", csv_bytes(comparisons))
    atomic_bytes(directory / "checkpoint_ranges.csv", csv_bytes(ranges))

    lines = [
        "# RTX 5090 attention benchmark", "",
        "Seed 0, float32 eager PyTorch CUDA, one trajectory at a time.",
        f"Input source: {verification['source']['kind']}.",
        "Matched ratios use the Mac and CUDA active seconds through the same successful write.",
        "Active seconds sum the pilot's write timers through training and recall evaluation. "
        "Phase wall time also includes scheduling and durable checkpoints.", "",
    ]
    mismatched = [str(d) for d, paired in verification["paired_by_width"].items() if not paired]
    if mismatched:
        lines.extend([
            f"Pairing verification failed at widths {', '.join(mismatched)}. "
            "See the expected and observed hashes in the pairing record. Timings at those "
            "widths are unpaired.", "",
        ])
    for phase in phases:
        name = phase["phase"]
        subset = [r for r in comparisons if r["phase"] == name]
        matched = [r for r in subset if r["matched"]]
        mac = sum(r["mac_active_seconds"] for r in matched)
        cuda = sum(r["cuda_checkpoint_active_seconds"] for r in matched)
        coverage = f"{len(matched)}/{len(subset)} cases matched"
        ratio = f"{mac / cuda:.2f}× ({mac:.3f} s Mac / {cuda:.3f} s CUDA)" if cuda else "unavailable"
        lines.extend([
            f"- {name.capitalize()} phase took {phase['wall_seconds']:.3f} s wall time "
            f"with {coverage}. Aggregate active speedup was {ratio}.",
        ])
    lines.extend([
        "- The supplied Mac baseline contains active timings. Mac phase wall time is unavailable.",
        "", "| Width | Attention | Mac write | Mac updates | CUDA updates at Mac write | "
        "Mac active s | CUDA active s at Mac write | Speedup | CUDA observed writes | Status | "
        "Pending updates |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for row in comparisons:
        checkpoint_updates = row["cuda_checkpoint_updates"]
        cuda = row["cuda_checkpoint_active_seconds"]
        ratio = row["speedup"]
        lines.append(
            f"| {row['width']} | {row['function']} | {row['mac_checkpoint']} | {row['mac_updates']} "
            f"| {checkpoint_updates if checkpoint_updates is not None else '—'} "
            f"| {row['mac_active_seconds']:.3f} | {f'{cuda:.3f}' if cuda is not None else '—'} "
            f"| {f'{ratio:.2f}×' if ratio is not None else '—'} | {row['cuda_successful_writes']} "
            f"| {row['cuda_status']} | {row['pending_updates'] or '—'} |"
        )
    lines.extend(["", "## Sweep estimate", ""])
    full = [r for r in comparisons if r["matched"] and r["mac_checkpoint"] == HORIZON]
    if full:
        typical_seconds = sum(r["cuda_checkpoint_active_seconds"] for r in full) / len(full)
        lines.append(
            f"The {len(full)} paired 512-write cases averaged {typical_seconds:.2f} CUDA "
            f"active seconds. If all 150 trajectories for the five timed functions "
            f"(six widths × five seeds × five functions) progress similarly, they would "
            f"take about {150 * typical_seconds / 60:.1f} minutes of CUDA active time. "
            "This scenario treats the tested widths and seed as representative of "
            "the unmeasured widths and seeds. Scheduler and checkpoint overhead are additional."
        )
    else:
        lines.append("No paired 512-write timing is available for a progressing-sweep projection.")
    lines.extend([
        "", "The time to finish all 210 trajectories remains open. The prior 5.8× ReLU "
        "pending-update result measures throughput while a write is unresolved. "
        "It supplies no completion time for ReLU or Normalized ReLU.", "",
    ])
    atomic_bytes(directory / "summary.md", "\n".join(lines).encode())


def read_baseline():
    with (HERE / "mac_baseline.csv").open(newline="") as handle:
        return {(int(r["width"]), r["function"]): r for r in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Exercise setup and reporting without measured journals")
    parser.add_argument("--report-only", action="store_true", help="Rebuild reports from saved journals")
    args = parser.parse_args()
    reports = HERE / "reports"
    baseline = read_baseline()
    if args.report_only:
        phases = json.loads((reports / "phases.json").read_text())
        verification = json.loads((reports / "pairing.json").read_text())
        complete = len(phases) == len(PHASES) and not any(p["interrupted"] for p in phases)
        report(HERE, phases, baseline, verification, complete)
        return
    fixture = args.fixture
    if fixture is None and (HERE / "paired_fixture.npz").is_file():
        fixture = HERE / "paired_fixture.npz"

    config = json.loads((PILOT / "config.json").read_text())
    config.update(device="cuda", widths=[4, 16, 128], seeds=[0],
                  functions=[name for d, name in baseline if d == 16])
    device = device_for_run("cuda")
    gpu = torch.cuda.get_device_properties(device)
    if "RTX 5090" not in gpu.name:
        raise RuntimeError(f"Expected RTX 5090, found {gpu.name}")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stop = False

    def interrupt(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)

    if not args.smoke and (reports / "runs").exists():
        raise FileExistsError("Measured journals already exist. Use a fresh benchmark workspace.")
    with TemporaryDirectory(dir=reports / "preliminary", prefix="warmup_") as temporary:
        warmup = Path(temporary)
        data, verification = load_inputs(warmup, config, fixture)
        print(f"Input pairing by width: {verification['paired_by_width']}", flush=True)
        with torch.autocast("cuda", enabled=False):
            warmed = schedule(
                warmup, config, [Condition(16, name, 0) for name in config["functions"]],
                data, device, 4, lambda: stop, "Disposable warm-up", 20,
            )
        torch.cuda.synchronize(device)
        if args.smoke:
            if not all(r["successful_writes"] == 4 for r in warmed):
                raise RuntimeError("A smoke trajectory did not reach its four-write horizon")
            for row in warmed:
                observed = {**row, "phase": "smoke", "status": "incomplete_prefix"}
                case, ranges, writes = summarize_case(
                    warmup, observed, baseline[(16, row["function"])],
                    verification["paired_by_width"]["16"],
                )
                assert len(writes) == 4 and ranges[0]["successful_writes"] == 4
                assert not case["matched"] and case["cuda_checkpoint_updates"] is None
            write_json(reports / "preliminary" / "smoke.json", {"warmup": warmed, **verification})
            return
        if not stop:
            (reports / "runs").mkdir(exist_ok=False)
        if not stop and fixture is None:
            data_dir = HERE / "data"
            data_dir.mkdir(exist_ok=True)
            atomic_bytes(data_dir / "stream_s0.pt", (warmup / "data" / "stream_s0.pt").read_bytes())

    if stop:
        return
    write_json(reports / "pairing.json", verification)
    write_json(reports / "config.json", {**config, "phase_budget_seconds": BUDGET})
    write_json(reports / "environment.json", {
        "python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
        "numpy": np.__version__, "cuda_build": torch.version.cuda, "gpu": gpu.name,
        "compute_capability": [gpu.major, gpu.minor], "gpu_memory_bytes": gpu.total_memory,
        "gpu_driver_versions": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True,
        ).splitlines(),
        "cpu_threads": torch.get_num_threads(), "dtype": "float32", "autocast": False,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32, "adam_foreach": False,
        "working_directory": os.getcwd(), "argv": sys.argv,
    })
    phases = []
    with torch.autocast("cuda", enabled=False):
        for phase, widths in PHASES.items():
            if stop:
                break
            grid = [Condition(d, name, 0) for d in widths for name in config["functions"]]
            torch.cuda.synchronize(device)
            start = time.monotonic()
            rows = schedule(
                reports, config, grid, data, device, HORIZON, lambda: stop, phase, BUDGET,
            )
            torch.cuda.synchronize(device)
            phases.append({
                "phase": phase, "wall_seconds": time.monotonic() - start,
                "window_seconds": BUDGET, "interrupted": stop, "trajectories": rows,
            })
            report(HERE, phases, baseline, verification, len(phases) == len(PHASES) and not stop)
    print("Benchmark observation ended.", flush=True)


if __name__ == "__main__":
    main()
