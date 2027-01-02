"""Reconcile final checkpoints and durable journals with each manifest row."""
from collections import defaultdict
import json
import math

import torch

from protocol import ROOT


def verify_journal(run):
    step = 0
    records = 0
    resumptions = 0
    ended = False
    started = False
    exposure = run["batch"] * run["targets_per_example"]
    with (ROOT / run["journal"]).open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            kind = event["event"]
            if kind == "started":
                if event["step"] > step:
                    raise ValueError("restart exceeded the recorded optimizer updates")
                step = event["step"]
                resumptions += int(started)
                started, ended = True, False
            elif kind == "update":
                if not started or ended or event["step"] != step + 1 or event["step_targets"] != exposure:
                    raise ValueError("journal updates had a duplicate, gap or incorrect target count")
                if not all(math.isfinite(event[key]) for key in ("lr", "preclip_norm", "training_loss")):
                    raise ValueError("journal update contains a nonfinite training statistic")
                step += 1
                records += 1
            elif kind in ("complete", "checkpoint", "validation"):
                if not started or ended or event["step"] != step:
                    raise ValueError("journal checkpoint or evaluation disagrees with update sequence")
                ended = kind == "complete"
            else:
                continue
            if event["targets"] != exposure * step:
                raise ValueError("journal cumulative target count disagrees with update sequence")
    if not ended or step != run["actual_updates"] or step * exposure != run["actual_targets"]:
        raise ValueError("journal completion disagrees with stored optimizer and target totals")
    return records, resumptions


def verify_weights(run):
    checkpoint = torch.load(ROOT / run["weights"], map_location="cpu", weights_only=True)
    if (checkpoint["key"]["run_id"], checkpoint["step"], checkpoint["targets"]) != (
        run["run_id"], run["actual_updates"], run["actual_targets"]
    ):
        raise ValueError("checkpoint identity or counters disagree with the run")
    model = checkpoint["model"]
    if sum(tensor.numel() for tensor in model.values()) != run["parameter_counts"]["total"]:
        raise ValueError("checkpoint parameter count differs from the run record")
    if not all(bool(torch.isfinite(tensor).all()) for tensor in model.values()):
        raise ValueError("nonfinite checkpoint parameter")
    if run["dataset"] == "noise":
        for name, tensor in model.items():
            if name.endswith(".positions") and torch.count_nonzero(tensor[32:]):
                raise ValueError("untrained relative lags 33–64 changed from initialization")


def reconcile(results):
    torch.set_num_threads(1)
    by_dataset = defaultdict(lambda: {"runs_verified": 0, "optimizer_updates": 0, "training_targets": 0})
    issues = []
    journal_records = 0
    resumptions = 0
    for run in results:
        if run["status"] != "complete":
            continue
        try:
            records, restarts = verify_journal(run)
            verify_weights(run)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            issues.append({"run_id": run["run_id"], "reason": str(error)})
            continue
        journal_records += records
        resumptions += restarts
        totals = by_dataset[run["dataset"]]
        totals["runs_verified"] += 1
        totals["optimizer_updates"] += run["actual_updates"]
        totals["training_targets"] += run["actual_targets"]
    return {"runs_verified": sum(row["runs_verified"] for row in by_dataset.values()),
            "journal_update_records": journal_records, "worker_restarts": resumptions,
            "by_dataset": dict(by_dataset), "issues": issues}
