"""Score the fixed test windows, context suffixes, and frozen checkpoint interventions."""
import argparse
from dataclasses import fields
import csv
import math
from pathlib import Path

import torch

from data import Task
from diagnostics import ablated
from metrics import evaluate
from models import Model
from protocol import Cell, CONFIG, REPORTS, ROOT, file_hash, hash_bytes, read_json, save_csv, save_json
from train import configure, score, tensor_hash

DEVICE = torch.device("cuda")
CACHE = REPORTS / "evaluation_cache"
ALL_LAYERS = tuple(range(1, 9))
LAYER_SETS = (
    *((layer,) for layer in ALL_LAYERS), (1, 2), (7, 8), (1, 2, 3, 4), (5, 6, 7, 8),
    (1, 2, 3, 4, 5, 6), (3, 4, 5, 6, 7, 8), ALL_LAYERS,
)
HORIZONS = (1, 2, 4, 8, 16, 32)
GRID = (
    ("intact", (), None),
    *((term, layers, None) for term in ("content", "atanh_bypass") for layers in LAYER_SETS),
    *(("position", layers, None) for layers in (*LAYER_SETS[:8], ALL_LAYERS)),
    *((term, ALL_LAYERS, lag) for term in ("position_horizon", "message_horizon") for lag in HORIZONS),
)


def model_for(cell, weights, task, historical=False):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint["step"] != 4096:
        raise ValueError(f"Wrong checkpoint step: {weights}")
    if historical:
        run_id = checkpoint["key"]["run_id"]
        if f"-J0-T3-d8-s{cell.seed}-" not in run_id:
            raise ValueError(f"Wrong reference architecture or seed: {weights}")
    elif checkpoint["cell"] != cell.row() or checkpoint["key"]["mixers"] != list(cell.mixers):
        raise ValueError(f"Checkpoint identity or ordered layout mismatch: {weights}")
    model = Model(cell, task.vocab_size)
    model.load_state_dict(checkpoint["model"])
    return model.to(DEVICE).eval()


def score_frozen(model, task, cohort, seed, weights_sha, expected, limit=None, batch=64):
    initial_hash = tensor_hash(model.state_dict().items())
    data_identity = task.metadata["fingerprint"]
    version = hash_bytes("".join(file_hash(ROOT / name) for name in (
        "evaluation.py", "models.py", "metrics.py", "diagnostics.py", "pair_kernel.py",
    )).encode())
    directory = CACHE / data_identity / version / weights_sha
    rows, group_rows = [], []
    intact = None
    for term, layers, horizon in (*GRID, ("position_horizon_identity", ALL_LAYERS, 63),
                                  ("message_horizon_identity", ALL_LAYERS, 63), ("integrity_repeat", (), None)):
        layer_ids = ",".join(map(str, layers))
        condition = term.removesuffix("_identity")
        key = f"{term}-{layer_ids}-{horizon}.json"
        path = directory / key
        if limit is None and path.is_file() and term != "integrity_repeat":
            measured, groups = read_json(path)
        else:
            with ablated(model, layers, condition, horizon):
                measured, _, _, groups = evaluate(model, task, "test", DEVICE, batch, limit=limit)
            if limit is None:
                save_json(path, [measured, groups])
        if term == "intact":
            intact = measured
            if expected is not None and limit is None and abs(expected - measured["ce"]) > 1e-4:
                raise ValueError(f"{cohort} seed {seed} intact CE {measured['ce']} differs from {expected}")
        if term.endswith("_identity") or term == "integrity_repeat":
            if not math.isclose(measured["ce"], intact["ce"], rel_tol=0, abs_tol=1e-7):
                raise ValueError(f"{term} failed for {cohort} seed {seed}")
        if measured["count"] != intact["count"]:
            raise ValueError("Intervention target coverage changed")
        labels = {"cohort": cohort, "seed": seed, "condition": term, "layers": layer_ids, "horizon": horizon,
                  "weights_sha256": weights_sha, "data_version": data_identity}
        ordinary = [row for row in groups if row.get("frequency") == row.get("context") == "all"]
        split = {f"{'seen' if group['seen'] else 'unseen'}_{key}": group[key]
                 for group in ordinary for key in ("ce", "count", "nll_sum", "correct")}
        rows.append({**labels, **measured, **split, "intact_ce": intact["ce"],
                     "delta_ce": measured["ce"] - intact["ce"], "frozen_state_sha256": initial_hash})
        group_rows.extend({**labels, **group} for group in groups
                          if "special_id" in group or group.get("frequency") == group.get("context") == "all")
    if initial_hash != tensor_hash(model.state_dict().items()):
        raise ValueError("A frozen checkpoint state was mutated")
    return rows, group_rows


def reference_preflight():
    task = Task("stories")
    configure(DEVICE, CONFIG["tf32"])
    rows = []
    with (REPORTS / "reference_02.csv").open() as stream:
        for record in csv.DictReader(stream):
            weights = ROOT / record["weights"]
            if (record["status"] != "available" or not weights.is_file()
                    or file_hash(weights) != record["weights_sha256"]
                    or record["data_version"] != task.metadata["fingerprint"]):
                rows.append({**record, "compatible": False})
                continue
            cell = Cell("stories", "D", 3, 8, int(record["seed"]), record["data_version"])
            model = model_for(cell, weights, task, historical=True)
            intact, *_ = evaluate(model, task, "test", DEVICE, 64, diagnostics=False)
            delta = intact["ce"] - float(record["test_ce"])
            row = {**record, "measured_ce": intact["ce"], "delta_ce": delta,
                   "intact_seconds": intact["eval_seconds"], "count": intact["count"],
                   "compatible": abs(delta) <= 1e-4 and intact["count"] == 231715}
            if not any(previous.get("slow_path_seconds") for previous in rows):
                with ablated(model, ALL_LAYERS, "atanh_bypass"):
                    slow, *_ = evaluate(model, task, "test", DEVICE, 64)
                row["slow_path_seconds"] = slow["eval_seconds"]
            rows.append(row)
    save_csv(REPORTS / "preliminary" / "references.csv", rows)
    print(f"Reference reproduction: {sum(row['compatible'] for row in rows)}/{len(rows)} compatible", flush=True)
    return rows


def evaluate_suite(cells, status, *, reference_only=False, include_references=True):
    task = Task("stories")
    configure(DEVICE, CONFIG["tf32"])
    frozen, groups, exclusions = [], [], []
    for cell in cells:
        if reference_only:
            continue
        row = status[cell.run_id]
        if row["status"] not in {"trained", "complete"}:
            continue
        weights = ROOT / row["weights"]
        model = None
        if row["status"] == "trained":
            model = model_for(cell, weights, task)
            row = score(row, model, task, DEVICE)
            save_json(REPORTS / "runs" / cell.run_id / "result.json", row)
            status[cell.run_id] = row
        if cell.layout_id == "D":
            if model is None:
                model = model_for(cell, weights, task)
            records, strata = score_frozen(model, task, "fresh_D", cell.seed, row["weights_sha256"], row["test"]["ce"])
            frozen.extend(records)
            groups.extend(strata)
    if include_references:
        with (REPORTS / "reference_02.csv").open() as stream:
            for item in csv.DictReader(stream):
                weights = ROOT / item["weights"]
                if (item["status"] != "available" or not weights.is_file()
                        or file_hash(weights) != item["weights_sha256"] or item["data_version"] != task.metadata["fingerprint"]):
                    exclusions.append({"cohort": "reference_02", "seed": item["seed"],
                                       "reason": "Unavailable or incompatible data or checkpoint hash"})
                    continue
                seed = int(item["seed"])
                cell = Cell("stories", "D", 3, 8, seed, item["data_version"])
                try:
                    model = model_for(cell, weights, task, historical=True)
                    records, strata = score_frozen(model, task, "reference_02", seed, item["weights_sha256"], float(item["test_ce"]))
                except ValueError as error:
                    exclusions.append({"cohort": "reference_02", "seed": seed, "reason": str(error)})
                    continue
                frozen.extend(records)
                groups.extend(strata)
    stem = "reference_only_" if reference_only else ""
    save_csv(REPORTS / f"{stem}interventions.csv", frozen)
    save_csv(REPORTS / f"{stem}intervention_tokens.csv", groups)
    save_csv(REPORTS / f"{stem}exclusions.csv", exclusions, ("cohort", "seed", "reason"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference-only", action="store_true")
    mode.add_argument("--reference-preflight", action="store_true")
    args = parser.parse_args()
    if args.reference_preflight:
        reference_preflight()
    else:
        evaluate_suite([], {}, reference_only=True)
