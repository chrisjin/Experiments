import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from metrics import checkpoint_metrics, crossing, fraction, tail_summary
from storage import ITEM, JOURNALS, MODES, OUTCOMES, array_id, json_read, json_save, load_checkpoint, read_records


SCORES = ("M", "M_adj", "eta_M", "eta_CE", "eta_Fano", "R", "CE", "label_budget")
DIAGNOSTICS = (
    "raw_score_sd", "base_entropy_bits", "logit_l2", "final_score_sd", "final_entropy_bits",
    "effective_row_sum", "negative_mass", "ties",
)
COEFFICIENTS = ("a", "b", "c", "g", "u", "inverse_temperature", "a_plus_b", "a_plus_b_plus_c")
CONTRASTS = (
    ("Post3", "Pre3"), ("Post3", "Mix3"), ("Pre3", "Mix3"),
    *((name, control) for name in ("Post3", "Pre3", "Mix3") for control in ("Ref", "Gain", "Temp")),
    ("Post2", "Ref"), ("Post2", "Post1"), ("Post3", "Post2"), ("Pre3", "Pre2"),
    ("Mix3", "Mix2"), ("Post4", "Post3"), ("Mix4", "Mix3"), ("Pre3", "Pre4"), ("Mix3", "MixK"),
)


def csv_save(path, rows, empty_fields=()):
    fields = list(dict.fromkeys((*empty_fields, *(field for row in rows for field in row))))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    values = [value for value in values if value is not None]
    return {
        "mean": statistics.mean(values) if values else None,
        "sd": statistics.stdev(values) if len(values) > 1 else None,
        "count": len(values),
    }


def group_summary(rows, identifiers, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in identifiers)].append(row)
    summaries = []
    for key, group in groups.items():
        row = dict(zip(identifiers, key))
        row["seed_count"] = len(group)
        for field in columns:
            moments = mean_sd([item.get(field) for item in group])
            row.update({f"{field}_{moment}": value for moment, value in moments.items()})
        summaries.append(row)
    return summaries


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def audit_trace(attempt, trace, cap, threshold):
    n, steps, result = attempt["n"], attempt["updates"], attempt["outcome"]
    require(1 <= steps <= cap and result in OUTCOMES, f"N={n}: invalid update count or outcome")
    require(trace["n"] == n, f"N={n}: trace index differs")
    indices = {0, steps}
    power = 1
    while power <= steps:
        indices.add(power)
        power *= 2
    observations = trace["steps"]
    require([row["step"] for row in observations] == sorted(indices), f"N={n}: invalid trace coverage")
    require(attempt["pre"] == observations[0] and attempt["terminal"] == observations[-1], f"N={n}: trace endpoint differs")

    def pass_gate(row):
        return row["prediction"] == attempt["target"] and row["probability"] >= threshold

    for row in observations:
        require(0 <= row["prediction"] < 16 and 0 <= row["probability"] <= 1, f"N={n}: invalid prediction")
        require(math.isfinite(row["log_probability"]) and row["log_probability"] <= 0, f"N={n}: invalid log-probability")
        require(math.isclose(row["cross_entropy"], -row["log_probability"]), f"N={n}: invalid acquisition loss")
        require(math.isclose(row["probability"], math.exp(row["log_probability"]), rel_tol=1e-6, abs_tol=1e-8),
                f"N={n}: inconsistent acquisition probability")
    require(not any(pass_gate(row) for row in observations[1:-1]), f"N={n}: trace passed before termination")
    require(pass_gate(observations[-1]) == (result == "success"), f"N={n}: terminal gate disagrees with outcome")
    if result == "budget_exhausted":
        require(steps == cap, f"N={n}: exhausted without spending the budget")
    if result == "proven_unwritable":
        proof = attempt["proof"]
        require(proof is not None and proof["steps"] == steps and proof["weight_decay"] == 0
                and all(value is True for key, value in proof.items() if key not in {"steps", "weight_decay"}),
                f"N={n}: missing exact immobility proof")
    else:
        require(attempt["proof"] is None, f"N={n}: unexpected immobility proof")


def audit(folder, cfg, fingerprint, data, data_identity, horizon, run):
    state = load_checkpoint(folder / "checkpoint.pt")
    length = state["summary"]["attempted"]
    require(0 <= length <= horizon, "Checkpoint length outside horizon")
    require(state["id"] == run and state["fingerprint"] == fingerprint, "Incompatible checkpoint")
    require(state["data_identity"] == data_identity, "Wrong checkpoint input checksum")
    require(length != horizon or state["pending"] is None, "Completed trajectory has a pending write")
    for name in JOURNALS:
        require((folder / name).stat().st_size >= state["offsets"][name], f"Truncated committed {name}")
    rows = read_records(folder / "attempts.jsonl", state["offsets"]["attempts.jsonl"])
    traces = read_records(folder / "traces.jsonl", state["offsets"]["traces.jsonl"])
    require(len(rows) == len(traces) == length, "Incorrect number of committed attempts or traces")
    cumulative = 0
    for n, (row, trace) in enumerate(zip(rows, traces), 1):
        require(row["n"] == n and row["target"] == int(data["y"][n - 1]), f"N={n}: key or label out of order")
        audit_trace(row, trace, cfg["max_updates"], cfg["gate_probability"])
        cumulative += row["updates"]
        require(cumulative == row["cumulative_updates"], f"N={n}: update total disagrees")
    summary = state["summary"]
    require(cumulative == summary["updates"], "Recorded updates disagree with checkpoint")
    for outcome in OUTCOMES:
        require(sum(row["outcome"] == outcome for row in rows) == summary[outcome], f"Count mismatch for {outcome}")
    for field in ("training_seconds", "evaluation_seconds"):
        require(math.isclose(sum(row[field] for row in rows), summary[field]), f"Timing mismatch for {field}")
    optimizer_state = next(iter(state["optimizer"]["state"].values()), None)
    adam_step = int(optimizer_state["step"].item()) if optimizer_state is not None else 0
    pending_steps = state["pending"]["steps"] if state["pending"] is not None else 0
    require(adam_step == cumulative + pending_steps, "Adam counter disagrees with committed and pending writes")
    if rows:
        require(state["last_committed"]["n"] == length and
                state["last_committed"]["terminal"] == rows[-1]["terminal"], "Last committed gate disagrees")
    histories = {}
    expected_count = length * (length + 1) // 2
    for mode in MODES:
        name = f"{mode.lower()}.items"
        require(state["offsets"][name] == ITEM.itemsize * expected_count, f"{mode}: wrong item count")
        items = np.fromfile(folder / name, dtype=ITEM, count=expected_count)
        require(len(items) == expected_count, f"{mode}: truncated item history")
        require((items["prediction"] < 16).all() and (items["correct"] <= 1).all(), f"{mode}: invalid item classes")
        require(np.isfinite(items["log_probability"]).all() and (items["log_probability"] <= 0).all(),
                f"{mode}: invalid true-class log probability")
        require(np.allclose(items["probability"], np.exp(items["log_probability"]), atol=1e-8, rtol=1e-6),
                f"{mode}: inconsistent true-class probability")
        histories[mode] = items
    return state, rows, histories


def recall_run(base, mode, attempts, items, horizon):
    length = len(attempts)
    labels = np.array([attempt["target"] for attempt in attempts])
    passed = np.array([attempt["outcome"] == "success" for attempt in attempts], dtype=bool)
    age_correct = np.zeros(length, dtype=np.int64)
    age_passed_correct = np.zeros_like(age_correct)
    age_passed_count = np.zeros_like(age_correct)
    previous = np.empty(0, dtype=bool)
    checkpoint_rows = []
    approach = {**base, "mode": mode}
    for n, attempt in enumerate(attempts, 1):
        checkpoint = items[n * (n - 1) // 2:n * (n + 1) // 2]
        correct = checkpoint["correct"].astype(bool)
        require(np.array_equal(correct, checkpoint["prediction"] == labels[:n]), f"{mode} N={n}: item correctness disagrees")
        scores = checkpoint_metrics(correct, checkpoint["log_probability"], base["P"], passed[:n], previous)
        previous = correct
        age_correct[:n] += correct[::-1]
        age_passed_correct[:n] += (correct & passed[:n])[::-1]
        age_passed_count[:n] += passed[:n][::-1]
        checkpoint_rows.append({
            **approach, "kind": "checkpoint", "N": n, **scores, **attempt["diagnostics"][mode],
        })
    correct_counts = [row["M"] for row in checkpoint_rows]
    require(int(age_correct.sum()) == sum(correct_counts), f"{mode}: age identity failed")
    ages = []
    for age in range(length):
        ages.append({
            **approach, "kind": "seed", "age": age,
            "all_correct": int(age_correct[age]), "all_items": length - age,
            "R_all": float(age_correct[age] / (length - age)),
            "passed_correct": int(age_passed_correct[age]), "passed_items": int(age_passed_count[age]),
            "R_passed": fraction(int(age_passed_correct[age]), int(age_passed_count[age])),
            "coverage": int(age_passed_count[age]) / (length - age),
        })
    if not checkpoint_rows:
        return [], ages
    terminal = {**checkpoint_rows[-1], "kind": "terminal"}
    for label, cut in (("C_100", (1, 1)), ("C_95", (95, 100))):
        terminal[label], terminal[f"{label}_right_censored"] = crossing(correct_counts, *cut)
    updates = attempts[-1]["cumulative_updates"]
    terminal["M_adj_per_million_scalar_updates"] = 1e6 * terminal["M_adj"] / (base["P"] * updates)
    special = [terminal]
    if length >= 512:
        tail = checkpoint_rows[384:512]
        for row in checkpoint_rows[511:512]:
            special.append({**row, "kind": "final_512"})
        tail_row = {**approach, "kind": "tail_385_512", "N": 512}
        for score in SCORES:
            tail_row[score] = statistics.mean(row[score] for row in tail)
        for score in ("M", "M_adj"):
            for field, value in tail_summary([row[score] for row in tail]).items():
                tail_row[f"{score}_{field}"] = value
        special.append(tail_row)
    if length == horizon:
        special.append({**checkpoint_rows[-1], "kind": "final_horizon"})
    return checkpoint_rows + special, ages


def write_metrics(base, attempts, failure):
    if not attempts:
        return {**base, "attempted": 0, "numerical_error": bool(failure and failure["numerical_error"])}, []
    totals = dict.fromkeys(OUTCOMES, 0)
    costs = []
    attempt_rows = []
    for row in attempts:
        totals[row["outcome"]] += 1
        costs.append(row["updates"])
        attempt_rows.append({
            **base, "N": row["n"], "updates": row["updates"], "cumulative_updates": row["cumulative_updates"],
            "seconds": row["elapsed_seconds"], "evaluation_seconds": row["evaluation_seconds"],
            "success_rate": totals["success"] / row["n"],
            "exhausted_rate": totals["budget_exhausted"] / row["n"], "outcome": row["outcome"],
        })
    exhausted = [row for row in attempts if row["outcome"] == "budget_exhausted"]
    training = sum(row["training_seconds"] for row in attempts)
    evaluation = sum(row["evaluation_seconds"] for row in attempts)
    elapsed = sum(row["elapsed_seconds"] for row in attempts)
    summary = {
        **base, "attempted": len(attempts), **totals, "gate_success_rate": totals["success"] / len(attempts),
        "first_gate_miss": next((row["n"] for row in attempts if row["outcome"] != "success"), None),
        "first_exhausted": next((row["n"] for row in exhausted), None),
        "first_unwritable": next((row["n"] for row in attempts if row["outcome"] == "proven_unwritable"), None),
        "exhausted_correct_argmax_fraction": fraction(
            sum(row["terminal"]["prediction"] == row["target"] for row in exhausted), len(exhausted)
        ),
        "mean_updates": float(np.mean(costs)), "median_updates": float(np.median(costs)),
        "P95_updates": float(np.percentile(costs, 95)), "P99_updates": float(np.percentile(costs, 99)),
        "cumulative_updates": int(sum(costs)), "training_seconds": training, "evaluation_seconds": evaluation,
        "per_key_elapsed_seconds_sum": elapsed, "eval_fraction_of_worker_time": fraction(evaluation, elapsed),
        "numerical_error": bool(failure and failure.get("numerical_error")),
    }
    return summary, attempt_rows


def contrasts(seeds, cfg):
    eligible = {
        (row["architecture"], row["mode"], row["kind"], row["seed"]): row for row in seeds
        if row["kind"] in ("tail_385_512", "final_512")
    }
    comparisons = [(a, b, mode, mode) for a, b in CONTRASTS for mode in MODES]
    comparisons.extend((architecture, architecture, "Full", "Causal") for architecture in cfg["architectures"])
    records = []
    for a, b, left_mode, right_mode in comparisons:
        for kind in ("tail_385_512", "final_512"):
            for metric in SCORES:
                base = {
                    "metric": metric, "period": kind, "N": 512,
                    "left": a, "left_name": cfg["architectures"][a]["name"], "left_P": cfg["architectures"][a]["P"],
                    "left_mode": left_mode, "right": b, "right_name": cfg["architectures"][b]["name"],
                    "right_P": cfg["architectures"][b]["P"], "right_mode": right_mode,
                }
                differences = []
                missing = []
                for seed in cfg["seeds"]:
                    left = eligible.get((a, left_mode, kind, seed))
                    right = eligible.get((b, right_mode, kind, seed))
                    delta = left[metric] - right[metric] if left is not None and right is not None else None
                    if delta is None:
                        missing.append(seed)
                    else:
                        differences.append(delta)
                    records.append({
                        **base, "kind": "seed", "seed": seed, "difference": delta,
                        "available": delta is not None, "left_value": left[metric] if left else None,
                        "right_value": right[metric] if right else None,
                    })
                tolerance = 1e-12
                records.append({
                    **base, "kind": "summary", **mean_sd(differences),
                    "left_wins": sum(value > tolerance for value in differences),
                    "ties": sum(abs(value) <= tolerance for value in differences),
                    "right_wins": sum(value < -tolerance for value in differences),
                    "missing_seeds": ",".join(map(str, missing)),
                })
    return records


def concurrency_summary(events):
    peak = 0
    devices = []
    active = set()
    for event in events:
        kind = event["event"]
        if kind == "session_start":
            active.clear()
        elif kind == "worker_start":
            active.add(event["run"])
            peak = max(peak, event["active"], len(active))
            devices.append(event["slot"])
        elif kind == "worker_stop":
            active.discard(event["run"])
    return {"peak_active": peak, "slots_used": sorted(set(devices)),
            "deviations": [event for event in events if event["event"] in {"oom", "oom_recovery", "oom_unrecoverable"}]}


def collect(destination):
    reports = destination / "reports"
    manifest = json_read(reports / "run_manifest.json")
    cfg, horizon = manifest["configuration"], manifest["length"]
    fingerprint = manifest["configuration_sha256"]
    seed_rows, age_rows, write_rows, write_curves, coefficients = [], [], [], [], []
    invalid, failures, unfinished, runs = {}, {}, {}, {}
    arrays = {}
    counts = dict.fromkeys((
        "runs", "attempts", "mode_checkpoints", "item_predictions", "adam_updates",
        "success", "budget_exhausted", "proven_unwritable", "success_at_cap", "age_identities_verified",
    ), 0)
    for seed in cfg["seeds"]:
        with np.load(destination / "data" / f"seed_{seed}.npz", allow_pickle=False) as data:
            arrays[seed] = {name: data[name] for name in data}
        require(array_id(arrays[seed]) == manifest["data"][f"s{seed}"], f"Seed {seed} input checksum mismatch")
    for run in manifest["order"]:
        architecture, seed_string = run.rsplit("_s", 1)
        seed = int(seed_string)
        specification = cfg["architectures"][architecture]
        base = {"architecture": architecture, "name": specification["name"], "P": specification["P"], "seed": seed}
        folder = reports / "trajectories" / run
        failure_path = folder / "failure.json"
        failure = json_read(failure_path) if failure_path.exists() else None
        if failure is not None:
            failures[run] = failure
        if not (folder / "checkpoint.pt").exists():
            unfinished[run] = "missing checkpoint"
            continue
        try:
            state, attempts, histories = audit(
                folder, cfg, fingerprint, arrays[seed], manifest["data"][f"s{seed}"], horizon, run
            )
            records = [recall_run(base, mode, attempts, histories[mode], horizon) for mode in MODES]
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError) as error:
            invalid[run] = str(error)
            continue
        length = len(attempts)
        for seeds, ages in records:
            seed_rows.extend(seeds)
            age_rows.extend(ages)
            counts["age_identities_verified"] += bool(length)
        writes, write_curve = write_metrics(base, attempts, failure)
        write_rows.append(writes)
        write_curves.extend(write_curve)
        if specification["scalars"]:
            for n, observation in enumerate([state["initial"]] + [row["coefficients"] for row in attempts]):
                coefficients.append({**base, "kind": "seed", "N": n, **observation["raw"], **observation["effective"]})
        counts["attempts"] += length
        counts["mode_checkpoints"] += len(MODES) * length
        counts["item_predictions"] += sum(len(items) for items in histories.values())
        counts["adam_updates"] += state["summary"]["updates"]
        for outcome in OUTCOMES:
            counts[outcome] += state["summary"][outcome]
        counts["success_at_cap"] += sum(row["outcome"] == "success" and row["updates"] == cfg["max_updates"] for row in attempts)
        runs[run] = {"attempted": length, "adam_updates": state["summary"]["updates"], "mode_age_identities": len(MODES)}
        if length == horizon and failure is None:
            counts["runs"] += 1
        else:
            unfinished[run] = {
                "attempted": length, "missing_range": [length + 1, horizon] if length < horizon else None,
                "pending_key": state["pending"]["n"] if state["pending"] is not None else None,
                "pending_updates": state["pending"]["steps"] if state["pending"] is not None else 0,
            }
    size = len(manifest["order"])
    expected = {
        "runs": size, "attempts": size * horizon, "mode_checkpoints": size * horizon * len(MODES),
        "item_predictions": size * horizon * (horizon + 1) // 2 * len(MODES),
        "maximum_adam_updates": size * horizon * cfg["max_updates"],
        "age_identities_verified": size * len(MODES),
    }
    checks = {
        **{field: counts[field] == number for field, number in expected.items() if field in counts},
        "adam_update_cap": counts["adam_updates"] <= expected["maximum_adam_updates"],
        "attempt_outcomes_reconcile": sum(counts[key] for key in OUTCOMES) == counts["attempts"],
        "no_invalid_records": not invalid, "no_missing_records": not unfinished, "no_failed_runs": not failures,
    }
    events = read_records(reports / "execution.jsonl")
    status = json_read(reports / "status.json") if (reports / "status.json").exists() else {}
    wall = status.get("elapsed_wall_seconds", 0)
    accounting = {
        "complete": all(checks.values()), "configuration_sha256": fingerprint, "expected": expected,
        "actual": counts, "checks": checks, "validated_runs": runs, "invalid_runs": invalid,
        "unfinished_runs": unfinished, "failed_runs": failures,
        "numerical_errors": sum(bool(failure.get("numerical_error")) for failure in failures.values()),
        "elapsed_wall_seconds": wall, "measured_attempts_per_second": fraction(counts["attempts"], wall),
        "measured_adam_updates_per_second": fraction(counts["adam_updates"], wall),
        "training_worker_seconds": sum(row.get("training_seconds", 0) for row in write_rows),
        "evaluation_worker_seconds": sum(row.get("evaluation_seconds", 0) for row in write_rows),
        "peak_gpu_memory_bytes": max((event.get("peak_gpu_memory_bytes", 0) for event in events), default=0),
        "peak_gpu_reserved_bytes": max((event.get("peak_gpu_reserved_bytes", 0) for event in events), default=0),
        "concurrency": {"requested": cfg["concurrency"], **concurrency_summary(events)},
    }
    return cfg, seed_rows, age_rows, write_rows, write_curves, coefficients, accounting


def grouped_ages(rows):
    keys = ("architecture", "name", "P", "mode", "age")
    result = group_summary(rows, keys, ("R_all", "R_passed", "coverage"))
    totals = defaultdict(lambda: defaultdict(int))
    for row in rows:
        group = totals[tuple(row[key] for key in keys)]
        for count in ("all_items", "all_correct", "passed_items", "passed_correct"):
            group[count] += row[count]
    for row in result:
        row.update(totals[tuple(row[key] for key in keys)], kind="summary")
    return result


def display(number, places=3):
    return "—" if number is None else f"{number:,.{places}f}"


def interval(row, metric):
    return f"{display(row.get(metric + '_mean'))} ± {display(row.get(metric + '_sd'))}"


def ranking_table(rows, metric, mode, kind):
    complete = [row for row in rows if row["mode"] == mode and row["kind"] == kind]
    ranked = sorted(complete, key=lambda row: (-row[f"{metric}_mean"], row["architecture"]))
    lines = [
        "| Rank | Architecture | P | Seeds | M | M_adj | eta_M | eta_CE | eta_Fano | Label budget |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(ranked, 1):
        metrics = " | ".join(interval(row, field) for field in ("M", "M_adj", "eta_M", "eta_CE", "eta_Fano"))
        lines.append(f"| {rank} | {row['architecture']} · {row['name']} | {row['P']:,} | {row['seed_count']} | "
                     f"{metrics} | {display(row['label_budget_mean'])} |")
    return lines, ranked


def generate_report(final, cfg, seeds, summaries, writing, coefficients, comparisons, accounting, figures):
    actual, expected = accounting["actual"], accounting["expected"]
    status = "Complete" if accounting["complete"] else "Incomplete"
    lines = [
        "# Online memory in single-head polynomial attention",
        "",
        f"**{status}.** The audit found {actual['runs']:,} complete trajectories of {expected['runs']:,}, "
        f"{actual['attempts']:,} evaluated attempts and {actual['item_predictions']:,} item predictions.",
    ]
    _, causal_recall = ranking_table(summaries, "eta_M", "Causal", "tail_385_512")
    _, causal_coding = ranking_table(summaries, "eta_CE", "Causal", "tail_385_512")
    if causal_recall and causal_coding:
        r, c = causal_recall[0], causal_coding[0]
        lines.append(
            f"Across N=385–512, {r['architecture']} led the Causal recall-efficiency rank "
            f"at {display(r['eta_M_mean'])} adjusted keys per 1,000 parameters. "
            f"{c['architecture']} led the Causal coding-gain rank at "
            f"{display(c['eta_CE_mean'])} bits per parameter."
        )
        if r["architecture"] != c["architecture"]:
            lines.append(
                f"{r['architecture']} averaged {display(r['M_mean'])} correct keys and "
                f"{display(r['CE_mean'])} nats of loss per key, compared with "
                f"{display(c['M_mean'])} correct keys and {display(c['CE_mean'])} nats for {c['architecture']}. "
                "Recall efficiency credits argmax matches, while coding gain also responds to confidence on every label."
            )
    else:
        lines.append("No validated trajectory reached the end of the prespecified tail window.")
    lines.extend(("", "## Correct counts and adjusted recall efficiency", ""))
    for mode in ("causal", "full"):
        lines.extend((
            f"![{mode.title()} raw correct counts](figures/{mode}_M_panels.png)", "",
            f"![{mode.title()} adjusted recall efficiency](figures/{mode}_eta_M_panels.png)", "",
        ))
    lines.extend((
        "## Measured rankings", "",
        "Entries are means ± sample SD across seeds. Tail metrics average the checkpoint values within "
        "each seed before aggregation. Causal is primary and Full is the paired visibility evaluation.", "",
    ))
    for mode in MODES:
        for measure in ("eta_M", "eta_CE"):
            title = "recall efficiency" if measure == "eta_M" else "coding gain"
            lines.extend((f"### {mode} tail ranked by {title}", ""))
            rows, ranked = ranking_table(summaries, measure, mode, "tail_385_512")
            lines.extend(rows if ranked else ["No eligible seeds."])
            lines.append("")
        lines.extend((f"### {mode} at attempt 512", ""))
        rows, ranked = ranking_table(summaries, "eta_M", mode, "final_512")
        lines.extend(rows if ranked else ["No eligible seeds."])
        lines.append("")
    lines.extend((
        "## Tail plateau checks", "",
        "The first and second halves span 385–448 and 449–512. A candidate plateau requires an "
        "absolute half-mean difference at most max(1, 5% of the absolute tail mean), evaluated separately per seed and series.",
        "", "| Mode | Architecture | Eligible seeds | M first half | M second half | M plateaus | M_adj first half | M_adj second half | M_adj plateaus |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    tail_groups = defaultdict(list)
    for row in seeds:
        if row["kind"] == "tail_385_512":
            tail_groups[row["mode"], row["architecture"]].append(row)
    for (mode, architecture), rows in tail_groups.items():
        halves = [display(statistics.mean(row[f"{field}_{part}"] for row in rows))
                  for field in ("M", "M_adj") for part in ("first_half", "second_half")]
        counts = [sum(row[f"{field}_plateau"] for row in rows) for field in ("M", "M_adj")]
        lines.append(f"| {mode} | {architecture} | {len(rows)} | {halves[0]} | {halves[1]} | {counts[0]} "
                     f"| {halves[2]} | {halves[3]} | {counts[1]} |")
    lines.extend((
        "", "## Prespecified paired comparisons", "",
        "Each difference is left minus right for the same seed. The table reports mean ± sample SD "
        "and wins/ties/losses from the perspective of the left architecture. Use the separate CSV for "
        "each seed-level difference, Full contrasts, and incomplete pairs.", "",
        "| Period | Causal comparison | eta_M delta (pairs, W/T/L) | eta_CE delta (pairs, W/T/L) |",
        "| --- | --- | ---: | ---: |",
    ))
    pairs = defaultdict(dict)
    for row in comparisons:
        if row["kind"] == "summary" and row["left_mode"] == row["right_mode"] == "Causal":
            if row["metric"] in ("eta_M", "eta_CE"):
                pairs[row["period"], row["left"], row["right"]][row["metric"]] = row
    for (period, a, b), metrics in pairs.items():
        cells = []
        for metric in ("eta_M", "eta_CE"):
            row = metrics[metric]
            cells.append(f"{display(row['mean'])} ± {display(row['sd'])} ({row['count']}, "
                         f"{row['left_wins']}/{row['ties']}/{row['right_wins']})")
        lines.append(f"| {period.replace('_', ' ')} | {a} − {b} | {cells[0]} | {cells[1]} |")
    lines.extend((
        "", "## Coefficients and write costs", "",
        "The coefficient table uses the checkpoint at attempt 512. Compare a and b with the "
        "fixed correction values 2 and −1 and use a+b to inspect the overall scale of Post3.", "",
        "| Architecture | Seeds | a | b | c | a+b | b positive / zero / negative | gain | inverse temperature |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    coef_groups = defaultdict(list)
    for row in coefficients:
        if row["N"] == 512 and row["kind"] == "seed":
            coef_groups[row["architecture"]].append(row)
    for architecture, rows in coef_groups.items():
        fields = []
        for column in ("a", "b", "c", "a_plus_b", "g", "inverse_temperature"):
            values = mean_sd([row.get(column) for row in rows])
            fields.append(f"{display(values['mean'])} ± {display(values['sd'])}")
        b = [row["b"] for row in rows if "b" in row]
        signs = f"{sum(v > 0 for v in b)}/{sum(v == 0 for v in b)}/{sum(v < 0 for v in b)}" if b else "—"
        lines.append(f"| {architecture} | {len(rows)} | {' | '.join(fields[:4])} | {signs} | {' | '.join(fields[4:])} |")
    lines.extend((
        "", "| Architecture | Seeds | Gate success | Mean updates | Worker s/key | Eval s/key |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ))
    for architecture in cfg["architectures"]:
        group = [row for row in writing if row["architecture"] == architecture and row["attempted"]]
        if not group:
            continue
        gate = mean_sd([row["gate_success_rate"] for row in group])
        updates = mean_sd([row["mean_updates"] for row in group])
        per_key = mean_sd([row["per_key_elapsed_seconds_sum"] / row["attempted"] for row in group])
        eval_key = mean_sd([row["evaluation_seconds"] / row["attempted"] for row in group])
        lines.append(f"| {architecture} | {len(group)} | {display(gate['mean'])} | {display(updates['mean'])} "
                     f"| {display(per_key['mean'])} | {display(eval_key['mean'])} |")
    lines.extend((
        "", "## Timing and accounting", "",
        f"The measured wall time was {display(accounting['elapsed_wall_seconds'] / 3600, 2)} hours. "
        f"The sum of worker times spent training was {display(accounting['training_worker_seconds'] / 3600, 2)} hours "
        f"and evaluating was {display(accounting['evaluation_worker_seconds'] / 3600, 2)} hours.",
        f"Aggregate throughput was {display(accounting['measured_attempts_per_second'])} attempts/s and "
        f"{display(accounting['measured_adam_updates_per_second'])} Adam updates/s. "
        f"Peak active trajectories were {accounting['concurrency']['peak_active']} of "
        f"{accounting['concurrency']['requested']} requested. Peak allocated GPU memory was "
        f"{display(accounting['peak_gpu_memory_bytes'] / 2**30, 2)} GiB.",
        f"There were {actual['success']:,} successes, {actual['budget_exhausted']:,} budget exhaustions, "
        f"{actual['proven_unwritable']:,} proven-unwritable attempts, and {actual['success_at_cap']:,} successes "
        f"on the final allowed update. Numerical errors occurred in {accounting['numerical_errors']} trajectories.",
        f"The audit counted {actual['mode_checkpoints']:,} mode-specific checkpoints and {actual['adam_updates']:,} "
        "committed Adam updates. It checked trace coverage, item histories, Adam counters and the recall-by-age identity.",
        "", "[Accounting and incomplete record list](accounting.json)", "",
        "## Scope and interpretation", "",
        "The fixed Gaussian keys and independent labels measure online writing and forgetting under this protocol. "
        "The finite label budget is 4N/P. Recall efficiency counts chance-adjusted correct items per 1,000 "
        "parameters. Empirical coding gain is uncalibrated savings relative to a uniform 16-class predictor, "
        "and its expectation under the random-label protocol gives a decoder-based information lower bound. "
        "The Fano column is an accuracy-based finite-sample plug-in estimate. The experiment estimates protocol-specific "
        "retention, with five paired seeds and multiple comparisons. Treat the ranks as descriptive. "
        "The effect of Full visibility passes through all applicable attention stages. Coefficient signs support "
        "comparisons with the gain and temperature controls but can have multiple explanations.",
        "", "## Data and figures", "",
        "[Figure index](figure_index.md) · [Data dictionary](data_dictionary.md)",
        "", "[Per-seed metrics](per_seed.csv) · [Recall summaries](recall_summary.csv) · "
        "[Write summaries](write_summary.csv) · [Write curves](write_curves.csv) · "
        "[Paired contrasts](contrasts.csv) · [Learned coefficients](coefficients.csv) · [Age summaries](age_summary.csv)",
        "",
    ))
    (final / "report.md").write_text("\n".join(lines))
    (final / "figure_index.md").write_text(
        "# Figure index\n\n" + "\n".join(f"- [{title}]({path})" for path, title in figures) + "\n"
    )


DATA_DICTIONARY = """# Data dictionary

Blank CSV fields indicate undefined or unavailable values. Metrics are computed from committed
post-attempt checkpoints. N counts attempted keys and age counts subsequent attempts.

| File | Grain and fields |
| --- | --- |
| per_seed.csv | Architecture, mode, seed and checkpoint or period. M is the correct count, R is recall, M_adj adjusts the count for 1/16 chance, eta_M divides M_adj by P and multiplies by 1,000. CE is current prefix cross-entropy in nats. eta_CE and eta_Fano are bits per parameter. label_budget is 4N/P. |
| recall_summary.csv | Checkpoint and period means, sample SDs, and counts across eligible seeds. Terminal rows in per_seed.csv also include C_100, C_95, right-censor flags, and M_adj per million scalar updates. |
| write_summary.csv | Per-architecture/seed counts and first miss indices, gate success rate, exhausted-but-correct fraction, update percentiles, elapsed training and evaluation, and numerical-error flags. |
| write_curves.csv | Per-seed cumulative write rates and Adam steps, plus step and time costs at each attempted key. |
| contrasts.csv | Paired left-minus-right deltas for tail and attempt 512. Summary rows give sample SD, available pairs, wins, ties, losses and missing seed IDs. |
| coefficients.csv | Learned and effective values including inverse_temperature=exp(u), a_plus_b and a_plus_b_plus_c. N=0 is initialization. |
| age_summary.csv | Per-seed and aggregate all-item and gate-passing recall, correct counts, item counts and coverage. Aggregate means give each contributing seed equal weight. |
| accounting.json | Expected and validated counts, numerical/unfinished/invalid trajectories, session wall time, throughput, concurrency and audit checks. |

In the checkpoint records, R_old includes all older keys. R_old_passed and R_old_missed split
older keys by their original gate. R_missed includes all previously or currently missed keys.
lost and recovered count old prediction transitions in opposite directions. The plateau fields
are computed independently for M and M_adj. A true right-censor flag records C as a lower bound.

Raw-score SD is the mean row-wise population SD over visible scores. Entropies are in bits and
logit_l2 averages the row L2 norm. effective_row_sum and negative_mass are sparse diagnostics of
post-softmax weights. ties counts rows with more than one maximum class logit.
"""


def validate_bundle(final, figures):
    from PIL import Image

    for path, _ in figures:
        with Image.open(final / path) as image:
            require(image.width > 900 and image.height > 500, f"Unexpectedly small figure {path}")
            image.verify()
    for name in ("report.md", "figure_index.md"):
        for linked in re.findall(r"\]\(([^)]+)\)", (final / name).read_text()):
            require((final / linked).is_file(), f"Broken link in {name}: {linked}")
    mandatory = {f"{mode}_{metric}_{view}.png" for mode in ("causal", "full")
                 for metric in ("M", "M_adj", "eta_M", "eta_CE", "eta_Fano", "R_all")
                 for view in ("panels", "overview")}
    require(mandatory <= {path.name for path in (final / "figures").glob("*.png")}, "Missing mandatory figures")
    bundle = final / "polynomial_attention_memory_report.zip"
    temporary = final / ".bundle.tmp"
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(final.rglob("*")):
            if path.is_file() and path.name != ".gitkeep" and path not in (temporary, bundle):
                archive.write(path, path.relative_to(final))
    with ZipFile(temporary) as archive:
        require(archive.testzip() is None, "Report ZIP failed CRC validation")
    temporary.replace(bundle)


def analyze_sweep(destination):
    from figures import FigureSet

    final = destination / "reports" / "final"
    final.mkdir(parents=True, exist_ok=True)
    cfg, seeds, age, writing, write_curves, coefficients, accounting = collect(destination)
    comparisons = contrasts(seeds, cfg)
    keys = ("architecture", "name", "P", "mode", "kind", "N")
    recall = group_summary(seeds, keys, (*SCORES, *DIAGNOSTICS, "R_old", "R_old_passed", "R_old_missed",
                                        "R_missed", "lost", "recovered", "M_adj_per_million_scalar_updates"))
    coefficient_means = group_summary(coefficients, ("architecture", "name", "P", "N"), COEFFICIENTS)
    coefficients.extend({**row, "kind": "summary"} for row in coefficient_means)
    for name, rows in (
        ("per_seed", seeds), ("write_summary", writing), ("write_curves", write_curves), ("contrasts", comparisons),
        ("coefficients", coefficients), ("age_summary", age + grouped_ages(age)), ("recall_summary", recall),
    ):
        csv_save(final / f"{name}.csv", rows, ("architecture", "name", "P") if name != "contrasts" else ())
    json_save(final / "accounting.json", accounting)
    (final / "data_dictionary.md").write_text(DATA_DICTIONARY)
    plotter = FigureSet(final, cfg)
    plotter.mandatory(seeds, age)
    plotter.supplemental(seeds, age, coefficients, write_curves, comparisons)
    generate_report(final, cfg, seeds, recall, writing, coefficients, comparisons, accounting, plotter.index)
    validate_bundle(final, plotter.index)
    print(f"Validated measured report and ZIP in {final}", flush=True)
    return accounting
