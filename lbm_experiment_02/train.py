"""Fixed-budget worker with rolling checkpoints and exact indexed data replay."""
import argparse
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch
from torch import nn

from data import Task, to_device
from diagnostics import content_ablation, gate_snapshot, layer_gradients, probe
from metrics import context_evaluation, evaluate, loss_sum
from models import Model
from protocol import Cell, CONFIG, REPORTS, ROOT, file_hash, read_json, save_json, stable_seed, validation_steps


def configure(device, tf32):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = tf32 and device.type == "cuda"
    torch.backends.cudnn.allow_tf32 = tf32 and device.type == "cuda"


def tensor_hash(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy() if torch.is_tensor(tensor) else tensor
        digest.update(str(name).encode() + str(array.shape).encode() + array.dtype.str.encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def make_optimizer(model, device):
    decay, fixed = [], []
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if ((isinstance(module, nn.Linear) and name == "weight")
                    or (isinstance(module, nn.GRU) and name.startswith("weight"))):
                decay.append(parameter)
            else:
                fixed.append(parameter)
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                              {"params": fixed, "weight_decay": 0.0}],
                             lr=1e-3, betas=(0.9, 0.95), eps=1e-8,
                             fused=(device.type == "cuda"))


def lr_factor(done, updates):
    warmup = math.ceil(updates * 0.05)
    update = min(done + 1, updates)
    if update <= warmup:
        return update / warmup
    return 0.1 + 0.9 * (1 + math.cos(math.pi * (update - warmup) / (updates - warmup))) / 2


def atomic_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temp)
    temp.replace(path)


def append_event(path, event):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"epoch_seconds": time.time(), **event}, allow_nan=False) + "\n")


def current_memory(device):
    return torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0


def worker(cell, report_root, checkpoint_root, device, microbatch, overrides=None):
    overrides = overrides or {}
    budget = cell.budget
    updates = overrides.get("updates", budget["updates"])
    batch = budget["batch"]
    microbatch = min(microbatch or (32 if cell.dataset == "noise" else batch), batch)
    eval_batch = min(128 if cell.dataset == "noise" else 64, max(microbatch, 1) * 2)
    interval = overrides.get("checkpoint_every", CONFIG["checkpoint_every"])
    limit = overrides.get("eval_limit")
    stop_at = overrides.get("stop_at", updates)
    skip_diagnostics = overrides.get("skip_diagnostics", False)
    retry = overrides.get("retry", 0)
    tf32 = CONFIG["tf32"] and device.type == "cuda"
    effective_overrides = {key: value for key, value in overrides.items() if key in
                           ("updates", "eval_limit", "skip_diagnostics")}
    config_key = {"run_id": cell.run_id, "overrides": effective_overrides}
    destination = report_root / "runs" / cell.run_id / "result.json"
    journal = report_root / "journals" / f"{cell.run_id}.jsonl"
    rolling_path = checkpoint_root / cell.run_id / "restart.pt"
    final_path = checkpoint_root / cell.run_id / "final.pt"
    configure(device, tf32)
    journal.parent.mkdir(parents=True, exist_ok=True)
    if journal.exists():
        with journal.open("rb+") as stream:
            contents = stream.read()
            if contents and not contents.endswith(b"\n"):
                stream.truncate(contents.rfind(b"\n") + 1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    run_seed = stable_seed("worker", cell.run_id)
    torch.manual_seed(run_seed)
    random.seed(run_seed)
    np.random.seed(run_seed % 2**32)
    task = Task(cell.dataset)
    if task.metadata["fingerprint"] != cell.data_version:
        raise ValueError("Prepared data version differs from manifest")
    model = Model(cell, task.vocab_size)
    initial_hash = tensor_hash(model.state_dict().items())
    shared = ((name, tensor) for name, tensor in model.state_dict().items()
              if not any(part in name for part in (".mixer.q.", ".mixer.k.", ".alpha", ".rho")))
    shared_hash = tensor_hash(shared)
    content_hash = tensor_hash((name, tensor) for name, tensor in model.state_dict().items()
                               if ".mixer.q." in name or ".mixer.k." in name)
    from provenance import stream_hashes
    ordered_hash = stream_hashes(cell.seed, updates)
    model.to(device)
    first_batch = tensor_hash(enumerate(task.sample(cell.seed, 0, batch)))
    optimizer = make_optimizer(model, device)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda done: lr_factor(done, updates))
    start_step, targets, clipped, norm_sum, seconds = 0, 0, 0, 0.0, 0.0
    curves, layer_rows, gates = [], [], []
    checkpoint_steps = set(validation_steps(updates))
    snapshot_steps = {1, 16, 64, *checkpoint_steps}
    interval_clipped, interval_norm, interval_steps = 0, 0.0, 0
    state = {}
    attempt_started = time.monotonic()
    if rolling_path.exists():
        state = torch.load(rolling_path, weights_only=False, map_location="cpu")
        if state["key"] != config_key:
            raise ValueError("Rolling checkpoint does not match requested configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step, targets = state["step"], state["targets"]
        if state["sampler"] != {"seed": cell.seed, "next_step": start_step, "ordered_sha256": ordered_hash}:
            raise ValueError("Checkpoint sampler state disagrees with the paired stream")
        layer_rows, gates = state["layer_rows"], state["gates"]
        interval_clipped, interval_norm, interval_steps = state["interval_clip"]
        clipped, norm_sum, seconds, curves = (state[key] for key in ("clipped", "norm_sum", "seconds", "curves"))
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
    training_seconds = state.get("training_seconds", 0.0)
    event = {"event": "started", "step": start_step, "targets": targets,
             "batch": batch, "microbatch": microbatch, "eval_batch": eval_batch,
             "tf32": tf32, "precision": "fp32", "retry": retry,
             "init_sha256": initial_hash, "first_batch_sha256": first_batch,
             "ordered_index_sha256": ordered_hash, "weight_decay_matrix": 0.01, "weight_decay_other": 0.0,
             "concurrency": overrides.get("concurrency")}
    append_event(journal, event)
    parameters = list(model.parameters())

    def checkpoint(step):
        state = {"key": config_key, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "step": step, "targets": targets, "curves": curves,
                 "layer_rows": layer_rows, "gates": gates,
                 "interval_clip": (interval_clipped, interval_norm, interval_steps),
                 "clipped": clipped, "norm_sum": norm_sum, "seconds": seconds + time.monotonic() - attempt_started,
                 "training_seconds": training_seconds,
                 "sampler": {"seed": cell.seed, "next_step": step, "ordered_sha256": ordered_hash},
                 "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                 "numpy_rng": np.random.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        atomic_torch(rolling_path, state)
        append_event(journal, {"event": "checkpoint", "step": step, "targets": targets,
                               "peak_reserved_bytes": current_memory(device), "seconds": state["seconds"]})

    def validation(step):
        nonlocal interval_clipped, interval_norm, interval_steps
        metrics, _, _, _ = evaluate(model, task, "validation", device, eval_batch, limit=limit)
        if not skip_diagnostics:
            windows = min(limit or CONFIG["mechanism_probe_windows"], CONFIG["mechanism_probe_windows"])
            layer_rows.extend({"step": step, "probe_windows": windows, **row}
                              for row in probe(model, task, device, windows))
        metrics.update(step=step, targets=targets, clip_rate=clipped / max(1, step),
                       mean_preclip_norm=norm_sum / max(1, step),
                       interval_steps=interval_steps, interval_clip_rate=interval_clipped / max(1, interval_steps),
                       interval_mean_preclip_norm=interval_norm / max(1, interval_steps))
        interval_clipped, interval_norm, interval_steps = 0, 0.0, 0
        curves.append(metrics)
        append_event(journal, {"event": "validation", **metrics})

    if start_step == 0 and not curves:
        gates.extend(gate_snapshot(model, 0, {}))
        validation(0)
        checkpoint(0)
    for step in range(start_step, stop_at):
        step_started = time.monotonic()
        done = step + 1
        model.train()
        host_batch = task.sample(cell.seed, step, batch)
        expected = batch * budget["targets_per_example"]
        accounted = len(host_batch[1]) if model.synthetic else int(host_batch[2].sum())
        if expected != accounted:
            raise AssertionError(f"Invalid target count at update {step}: {accounted} != {expected}")
        full = to_device(host_batch, device)
        optimizer.zero_grad(set_to_none=True)
        finite = torch.ones((), dtype=torch.bool, device=device)
        total_loss = torch.zeros((), device=device)
        for offset in range(0, batch, microbatch):
            inputs, labels, valid = [array[offset:offset + microbatch] for array in full]
            logits, _, finite_layers = model(inputs, valid, fully_valid=True)
            loss = loss_sum(logits, labels, valid, model.synthetic) / accounted
            finite &= finite_layers & torch.isfinite(loss) & torch.isfinite(logits).all()
            total_loss += loss.detach()
            loss.backward()
        gate_gradients = {}
        if not skip_diagnostics and (done in snapshot_steps or done % CONFIG["gradient_sample_every"] == 0):
            rows, gate_gradients = layer_gradients(model, done)
            layer_rows.extend(rows)
        norm = nn.utils.clip_grad_norm_(parameters, 1.0, foreach=True)
        if not bool((finite & torch.isfinite(norm)).item()):
            raise FloatingPointError(f"Nonfinite training activation, loss or gradient at step {step + 1}")
        optimizer.step()
        tensors = [state[field] for state in optimizer.state.values()
                   for field in ("exp_avg", "exp_avg_sq", "step")]
        state_norms = torch._foreach_norm([*parameters, *tensors], ord=float("inf"))
        if not bool(torch.isfinite(torch.stack(state_norms)).all().item()):
            raise FloatingPointError(f"Nonfinite parameter or optimizer state at step {step + 1}")
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        norm_value = float(norm.item())
        clipped += norm_value > 1.0
        norm_sum += norm_value
        interval_clipped += norm_value > 1.0
        interval_norm += norm_value
        interval_steps += 1
        targets += accounted
        if done in snapshot_steps:
            gates.extend(gate_snapshot(model, done, gate_gradients))
        training_seconds += time.monotonic() - step_started
        append_event(journal, {"event": "update", "step": done, "targets": targets,
                               "step_targets": accounted, "lr": lr, "preclip_norm": norm_value,
                               "clip_coefficient": min(1.0, 1.0 / (norm_value + 1e-6)),
                               "training_loss": float(total_loss.item())})
        if done in checkpoint_steps:
            validation(done)
        if done in checkpoint_steps or done % interval == 0 or done == stop_at:
            checkpoint(done)
    if stop_at < updates:
        return None

    optimizer_counters = sorted({int(state["step"].item()) for state in optimizer.state.values()})
    if optimizer_counters != [updates] or scheduler.last_epoch != updates:
        raise AssertionError((optimizer_counters, scheduler.last_epoch, updates))
    test, noise_rows, oracle, token_rows = evaluate(
        model, task, "test", device, eval_batch, limit=limit, diagnostics=not skip_diagnostics)
    context, interventions = [], []
    if not skip_diagnostics:
        for position_protocol in ("reindexed", "target_at_63"):
            context.extend(context_evaluation(model, task, device, eval_batch, limit=limit, protocol=position_protocol))
        test["ce8_minus_ce64"] = context[0]["ce"] - context[3]["ce"]
        interventions = content_ablation(model, cell, task, test, device, eval_batch, limit)
    metric = "excess_mse" if model.synthetic else "ce"
    best = min(curves, key=lambda result: result[metric])
    totals = model.parameter_counts()
    elapsed = seconds + time.monotonic() - attempt_started
    atomic_torch(final_path, {"key": config_key, "step": updates, "targets": targets, "model": model.state_dict()})
    result = {
        **cell.row(), "status": "complete", "actual_updates": updates, "actual_targets": targets,
        "optimizer_counters": optimizer_counters, "best_validation_step": best["step"],
        "best_validation_score": best[metric], "test": test, "curves": curves,
        "tokens": token_rows, "context": context, "content_ablation": interventions,
        "layer_diagnostics": layer_rows, "gates": gates,
        "elapsed_seconds": elapsed, "training_seconds": training_seconds,
        "training_targets_per_second": targets / training_seconds,
        "precision": "fp32", "tf32": tf32, "microbatch": microbatch, "retry": retry,
        "peak_reserved_bytes": current_memory(device), "parameter_counts": totals,
        "init_sha256": initial_hash, "first_batch_sha256": first_batch,
        "shared_init_sha256": shared_hash, "content_init_sha256": content_hash,
        "ordered_index_sha256": ordered_hash, "concurrency": overrides.get("concurrency"),
        "journal": str(journal.relative_to(ROOT)), "weights": str(final_path.relative_to(ROOT)),
        "weights_sha256": file_hash(final_path),
    }
    append_event(journal, {"event": "complete", "step": updates, "targets": targets, "seconds": elapsed})
    save_json(destination, result)
    rolling_path.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, type=json.loads)
    parser.add_argument("--overrides", default={}, type=json.loads)
    parser.add_argument("--report-root", type=Path, default=REPORTS)
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--microbatch", type=int, default=0)
    args = parser.parse_args()
    cell = Cell(**{field.name: args.cell[field.name] for field in fields(Cell)})
    args.report_root, args.checkpoint_root = args.report_root.resolve(), args.checkpoint_root.resolve()
    try:
        worker(cell, args.report_root, args.checkpoint_root, torch.device(args.device),
               args.microbatch, args.overrides)
    except Exception as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDNN_STATUS_ALLOC_FAILED" in str(exc):
            kind = "oom"
        elif isinstance(exc, FloatingPointError):
            kind = "numerical"
        else:
            kind = "worker"
        failure = {"event": "error", "kind": kind, "reason": str(exc), "traceback": traceback.format_exc()}
        append_event(args.report_root / "journals" / f"{cell.run_id}.jsonl", failure)
        save_json(args.report_root / "runs" / cell.run_id / "error.json", failure)
        raise


if __name__ == "__main__":
    main()
