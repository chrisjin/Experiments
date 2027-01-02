"""Reconcile final checkpoints, optimizer journals, fixed test coverage, and concurrency."""
from bisect import bisect_left
from collections import Counter, defaultdict
import json
import math

from protocol import CONFIG, REPORTS, ROOT, file_hash, read_json, validation_steps

TARGETS_PER_UPDATE = CONFIG["tasks"]["stories"]["batch"] * CONFIG["tasks"]["stories"]["targets_per_example"]
UPDATES = CONFIG["tasks"]["stories"]["updates"]
SLOTS = CONFIG["production_concurrency"]
EXPECTED_TEST_COUNT = 231_715
EXPECTED_CONTEXT_COUNT = 2_048
WINDOW_SECONDS = 20


def checked_run(run, streams):
    import torch

    errors = []
    path = ROOT / run["weights"]
    if not path.is_file() or file_hash(path) != run["weights_sha256"]:
        return ["Missing or changed checkpoint"], []
    final = torch.load(path, weights_only=True, map_location="cpu")
    layout_id = run["layout_id"]
    expected = CONFIG["layouts"][layout_id]
    actual = []
    for depth in range(len(expected)):
        prefix = f"blocks.{depth}.mixer."
        names = {name[len(prefix):] for name in final["model"] if name.startswith(prefix)}
        if {"a.weight", "b.weight", "o.weight", "positions"} == names:
            actual.append("H")
        elif {"a.weight", "b.weight", "o.weight", "q.weight", "k.weight", "positions", "alpha"} == names:
            actual.append("J0")
        elif {"q.weight", "k.weight", "v.weight", "o.weight"} == names:
            actual.append("AT")
        elif {"gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0"} == names:
            actual.append("GR")
        else:
            actual.append("unknown")
    params = sum(value.numel() for value in final["model"].values())
    if (actual != expected or final["cell"]["mixers"] != expected or run["mixers"] != expected
            or params != CONFIG["expected_parameters"][layout_id]):
        errors.append("Ordered layout or parameter count mismatch")
    count = run["actual_updates"]
    targets = count * TARGETS_PER_UPDATE
    identity = final["cell"]
    if (final["key"]["run_id"] != run["run_id"] or any(identity[key] != run[key] for key in (
            "run_id", "data_version", "seed", "layout_id", "training_sha256"))
            or final["step"] != count or final["targets"] != targets or run["actual_targets"] != targets
            or run["optimizer_counters"] != [count]):
        errors.append("Checkpoint identity, optimizer counters, or training budget mismatch")
    journal = ROOT / run["journal"]
    with journal.open() as stream:
        updates = [event for event in map(json.loads, stream) if event["event"] == "update"]
    if (len(updates) != count or any(row["step"] != number or row["targets"] != TARGETS_PER_UPDATE * number
                                   or row["step_targets"] != TARGETS_PER_UPDATE
                                   or not math.isfinite(row["training_loss"])
                                   for number, row in enumerate(updates, 1))):
        errors.append("Optimizer journal has incomplete, duplicate, or nonfinite updates")
    for index, lr in ((1, 1e-3 / 205), (205, 1e-3), (4096, 1e-4)) if len(updates) == count == UPDATES else ():
        if not math.isclose(updates[index - 1]["lr"], lr, abs_tol=1e-15):
            errors.append(f"Learning-rate mismatch at step {index}")
    if count == UPDATES:
        stream = streams["seeds"][str(run["seed"])]
        if (run["data_version"] != streams["data_version"]
                or run["ordered_index_sha256"] != stream["ordered_index_sha256"][str(UPDATES)]
                or run["first_batch_sha256"] != stream["first_batch_sha256"]):
            errors.append("Paired stream mismatch")
        if [row["step"] for row in run["curves"]] != validation_steps(UPDATES):
            errors.append("Validation checkpoints mismatch")
        test = run["test"]
        groups = [row for row in run["tokens"] if "special_id" in row or row["frequency"] == "all"]
        ordinary = [row for row in groups if "special_id" not in row]
        strata = [row for row in run["tokens"] if row.get("frequency", "all") != "all"]
        if (test["count"] != EXPECTED_TEST_COUNT or sum(row["count"] for row in groups) != test["count"]
                or sum(row["correct"] for row in groups) != test["correct"]
                or not math.isclose(sum(row["nll_sum"] for row in groups), test["nll_sum"], abs_tol=1e-6)
                or sum(row["count"] for row in ordinary) != sum(row["count"] for row in strata)
                or not math.isclose(sum(row["nll_sum"] for row in ordinary),
                                    sum(row["nll_sum"] for row in strata), abs_tol=1e-6)):
            errors.append("Test target and stratum counts or NLL totals do not reconcile")
        context = {(row["position_protocol"], row["context"]): row for row in run["context"]}
        if (len(context) != 8 or any(row["count"] != EXPECTED_CONTEXT_COUNT for row in context.values())
                or not math.isclose(context["reindexed", 64]["ce"], context["target_at_63", 64]["ce"], abs_tol=1e-7)):
            errors.append("Fixed context targets or full-context identity mismatch")
    return errors, sorted(row["epoch_seconds"] for row in updates)


def occupancy(events):
    active = set()
    eligible = SLOTS
    previous = None
    timeline = []
    for event in events:
        name = event["event"]
        if name not in {"training_started", "run_claimed", "run_trained", "run_failed", "run_retry", "training_finished"}:
            continue
        now = event["epoch_seconds"]
        if previous is not None and now > previous:
            timeline.append((previous, now, eligible, len(active)))
        if name == "training_started":
            active.clear()
            eligible = event["pending"]
        elif name == "run_claimed":
            active.add(event["run_id"])
        elif name != "training_finished":
            active.discard(event["run_id"])
            if name in {"run_trained", "run_failed"}:
                eligible -= 1
        previous = None if name == "training_finished" else now
    return timeline


def concurrency_audit(timestamps, events):
    timeline = occupancy(events)
    eligible_seconds = sum(end - start for start, end, eligible, _ in timeline if eligible >= SLOTS)
    occupied_seconds = sum(end - start for start, end, eligible, active in timeline
                           if eligible >= SLOTS and active >= SLOTS)
    stops = [event["epoch_seconds"] for event in events if event["event"] == "training_finished"]
    windows = []
    for event in events:
        if event["event"] != "training_started":
            continue
        start = event["epoch_seconds"]
        end = next((stop for stop in stops if stop > start), start)
        while start + WINDOW_SECONDS <= end:
            row = progress_window(timestamps, start, "journal_20s")
            overlap = progress_window(timestamps, start, "journal_20s", require_full_overlap=True)
            windows.append({**row, "full_overlap_advancing_workers": overlap["advancing_workers"]})
            start += WINDOW_SECONDS
    # The independent witness uses complete overlap of workers' first-to-last
    # successful updates and verifies that each completed updates inside the window.
    edges = sorted({edge for stamps in timestamps.values() if stamps for edge in (stamps[0], stamps[-1])})
    witness = None
    for left, right in zip(edges, edges[1:]):
        start = (left + right - WINDOW_SECONDS) / 2
        candidate = progress_window(timestamps, start, "shared_progress_witness", require_full_overlap=True)
        if witness is None or len(candidate["run_updates"]) > len(witness["run_updates"]):
            witness = candidate
        if len(candidate["run_updates"]) >= SLOTS:
            break
    for row in windows:
        start = row["interval_start"]
        end = start + WINDOW_SECONDS
        row["eligible_whole_interval"] = all(eligible >= SLOTS for lo, hi, eligible, _ in timeline
                                            if hi > start and lo < end)
    comparable = [row for row in windows if row["eligible_whole_interval"]]
    sustained = [row for row in comparable if row["full_overlap_advancing_workers"] >= SLOTS]
    peak = max([row["full_overlap_advancing_workers"] for row in windows]
               + ([witness["advancing_workers"]] if witness else [0]))
    fixed_samples = [event for event in events if event["event"] == "concurrency"]
    return {
        "peak_occupied_workers": max((row[3] for row in timeline), default=0),
        "peak_advancing_workers": peak,
        "peak_distinct_runs_per_20s_including_refills": max((row["advancing_workers"] for row in windows), default=0),
        "peak_advancing_workers_original_5s_samples": max((row["advancing_workers"] for row in fixed_samples), default=0),
        "eligible_seconds_measured": eligible_seconds,
        "eligible_seconds_all_slots_occupied": occupied_seconds,
        "eligible_fraction_all_slots_occupied": occupied_seconds / eligible_seconds if eligible_seconds else None,
        "eligible_20s_windows": len(comparable),
        "eligible_20s_windows_with_15_advancing": len(sustained),
        "eligible_20s_window_fraction_with_15_advancing": len(sustained) / len(comparable) if comparable else None,
        "progress_witness": witness,
    }, [*({"source": "queue_5s", **row} for row in fixed_samples), *windows, *([witness] if witness else [])]


def progress_window(timestamps, start, source, require_full_overlap=False):
    end = start + WINDOW_SECONDS
    counts = {}
    for run_id, times in timestamps.items():
        if not times or (require_full_overlap and (times[0] > start or times[-1] < end)):
            continue
        steps = bisect_left(times, end) - bisect_left(times, start)
        if steps:
            counts[run_id] = steps
    updates = sum(counts.values())
    return {"source": source, "interval_start": start, "interval_seconds": WINDOW_SECONDS, "run_updates": counts,
            "advancing_workers": len(counts), "updates": updates, "targets_per_second": updates * TARGETS_PER_UPDATE / WINDOW_SECONDS}


def frozen_audit(interventions, complete):
    from evaluation import GRID, ALL_LAYERS

    expected = {(term, ",".join(map(str, layers)), "" if horizon is None else str(horizon))
                for term, layers, horizon in GRID}
    extra = {("position_horizon_identity", ",".join(map(str, ALL_LAYERS)), "63"),
             ("message_horizon_identity", ",".join(map(str, ALL_LAYERS)), "63"), ("integrity_repeat", "", "")}
    checksum_sets = defaultdict(set)
    observed = defaultdict(Counter)
    issues = []
    for row in interventions:
        key = row["cohort"], int(row["seed"])
        observed[key][row["condition"], row["layers"], row["horizon"]] += 1
        checksum_sets[key].add(row["frozen_state_sha256"])
        if (int(row["count"]) != EXPECTED_TEST_COUNT or not math.isfinite(float(row["ce"]))
                or (row["condition"].endswith("_identity") or row["condition"] == "integrity_repeat")
                and abs(float(row["delta_ce"])) > 1e-7):
            issues.append(f"Invalid fixed-weight measurement for {key} {row['condition']}")
    cohorts = {}
    for cohort in ("fresh_D", "reference_02"):
        cohorts[cohort] = {}
        for seed in CONFIG["seeds"]:
            key = cohort, seed
            counts = observed[key]
            full = set(counts) == expected | extra and set(counts.values()) == {1} and len(checksum_sets[key]) == 1
            cohorts[cohort][str(seed)] = {"settings": sum(counts.get(setting, 0) for setting in expected),
                                          "integrity_checks": sum(counts.get(setting, 0) for setting in extra),
                                          "full_grid": full}
    fresh_weights = {run["seed"]: run["weights_sha256"] for run in complete if run["layout_id"] == "D"}
    references = {}
    reference_path = REPORTS / "reference_02.csv"
    if reference_path.is_file():
        import csv

        with reference_path.open() as source:
            references = {int(row["seed"]): row["weights_sha256"] for row in csv.DictReader(source)
                          if row["status"] == "available"}
    for row in interventions:
        weights = fresh_weights if row["cohort"] == "fresh_D" else references
        if row["weights_sha256"] != weights.get(int(row["seed"])):
            issues.append(f"Frozen provenance mismatch for {row['cohort']} seed {row['seed']}")
    if interventions:
        import torch
        from train import tensor_hash

        for row in complete:
            if row["layout_id"] == "D":
                final = torch.load(ROOT / row["weights"], weights_only=True, map_location="cpu")
                if checksum_sets["fresh_D", row["seed"]] != {tensor_hash(final["model"].items())}:
                    issues.append(f"Incorrect fresh frozen-state digest for seed {row['seed']}")
        for seed, checksum in references.items():
            path = ROOT / "reference_02" / f"{seed}.pt"
            if checksum_sets["reference_02", seed]:
                if not path.is_file() or file_hash(path) != checksum:
                    issues.append(f"Reference checkpoint changed for seed {seed}")
                    continue
                final = torch.load(path, weights_only=True, map_location="cpu")
                if checksum_sets["reference_02", seed] != {tensor_hash(final["model"].items())}:
                    issues.append(f"Incorrect historical frozen-state digest for seed {seed}")
    matched = sum(checksum_sets["fresh_D", seed] == checksum_sets["reference_02", seed]
                  and bool(checksum_sets["fresh_D", seed]) for seed in CONFIG["seeds"])
    return cohorts, issues, matched
