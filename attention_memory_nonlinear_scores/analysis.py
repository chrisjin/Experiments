"""Regenerate the measured report, paired comparisons and CSVs from journals."""

import csv
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import tempfile

import numpy as np

from metrics import MODES, age_curve, capacity, decode, plateau
from model import ARCHITECTURES
from storage import Condition, Journal, atomic_bytes, csv_bytes, db_path


OUTCOMES = ("success", "budget_exhausted", "proven_unwritable")
MEMORY = ("M", "M_adj", "eta_M", "eta_CE", "eta_Fano", "R", "CE", "label_budget_ceiling")
PAIRED = ("M", "M_adj", "R", "eta_M", "eta_CE", "eta_Fano", "CE")
MATCHED = [
    ("B1", "A1"), ("B2", "A1"), ("B3", "A1"), ("B4", "A1"),
    ("C1", "A2"), ("C2", "A2"), ("C4", "A2"), ("C3", "A3"),
    ("D1", "D3"), ("D2", "D4"),
]
CONTRASTS = MATCHED + [(name, base) for name in ("D1", "D2", "D3", "D4") for base in ("A1", "A2")]


def describe(values):
    observed = [value for value in values if value is not None]
    return {
        "mean": statistics.mean(observed) if observed else None,
        "sd": statistics.stdev(observed) if len(observed) > 1 else None,
        "seeds": len(observed),
    }


def seed_aggregates(rows, by, exclude=()):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in by)].append(row)
    aggregate = []
    for group, samples in sorted(grouped.items()):
        result = dict(zip(by, group))
        result["seeds"] = len(samples)
        for key in samples[0]:
            if key not in (*by, "seed", *exclude):
                values = [sample.get(key) for sample in samples]
                if any(value is not None and isinstance(value, (int, float)) for value in values):
                    result.update({f"{key}_{measure}": value for measure, value in describe(values).items()})
        aggregate.append(result)
    return aggregate


@contextmanager
def csv_stream(path, fields):
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            yield writer
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_rows(output, name, rows):
    atomic_bytes(output / (name + ".csv"), csv_bytes(rows))


def paired_contrasts(intervals):
    lookup = {(row["architecture"], row["seed"], row["mode"], row["interval"]): row for row in intervals}
    rows = []
    for subject, base in CONTRASTS:
        for (architecture, seed, mode, interval), row in lookup.items():
            if subject != architecture:
                continue
            peer = lookup.get((base, seed, mode, interval))
            if peer is not None:
                rows.append({
                    "contrast": f"{subject} - {base}", "architecture": subject, "baseline": base,
                    "budget": "matched" if (subject, base) in MATCHED else "unequal",
                    "parameters": ARCHITECTURES[subject][1], "baseline_parameters": ARCHITECTURES[base][1],
                    "seed": seed, "mode": mode, "interval": interval,
                    **{key: row[key] - peer[key] for key in PAIRED},
                })
    return rows


def percentile(steps, percent):
    return float(np.percentile(steps, percent))


def process_trajectory(root, status, trace_writer):
    if status["attempts"] == 0:
        return [], [], [], [], [], []
    architecture, seed = status["architecture"], status["seed"]
    identifiers = {"architecture": architecture, "seed": seed}
    parameters = ARCHITECTURES[architecture][1]
    length = status["attempts"]
    attempts, mode_rows, differences, intervals, summary, ages = [], [], [], [], [], []
    condition = Condition(architecture, seed)
    with Journal.open(db_path(root, condition), readonly=True) as journal:
        saved = [(json.loads(row["record"]), decode(row["history"], row["position"]))
                 for row in journal.records(length)]
    assert len(saved) == length and all(row["n"] == i for i, (row, _) in enumerate(saved, 1))
    counts = Counter()
    correct_exhausted = 0
    first_misses = dict.fromkeys(OUTCOMES[1:])
    first_gate_miss = None
    for record, _ in saved:
        n, outcome = record["n"], record["outcome"]
        counts[outcome] += 1
        if outcome != "success" and first_gate_miss is None:
            first_gate_miss = n
        if outcome != "success" and first_misses[outcome] is None:
            first_misses[outcome] = n
        correct_exhausted += int(outcome == "budget_exhausted" and record["terminal"]["prediction"] == record["target"])
        for reading in record["trace"]:
            trace_writer.writerow({**identifiers, "n": n, **reading})
        attempts.append({
            **identifiers, "n": n, "target": record["target"], "outcome": outcome, "steps": record["steps"],
            "prediction": record["terminal"]["prediction"], "p_true": record["terminal"]["p_true"],
            "log_p_true": record["terminal"]["log_p_true"], "loss": record["terminal"]["loss"],
            "pre_prediction": record["trace"][0]["prediction"], "pre_p_true": record["trace"][0]["p_true"],
            "pre_loss": record["trace"][0]["loss"], "first_gate_miss": first_gate_miss,
            "cumulative_updates": record["cumulative_updates"], "train_seconds": record["train_seconds"],
            "evaluation_seconds": record["evaluation_seconds"], "elapsed_seconds": record["elapsed_seconds"],
            **{f"cumulative_{key}": counts[key] for key in OUTCOMES},
            **{f"first_{key}": index for key, index in first_misses.items()},
            "gate_success_rate": counts["success"] / n,
            "exhausted_correct_fraction": correct_exhausted / counts["budget_exhausted"] if counts["budget_exhausted"] else None,
            "proof": json.dumps(record["proof"]) if "proof" in record else None,
        })
        pair = record["modes"]
        differences.append({
            **identifiers, "n": n,
            **{key: pair["full"][key] - pair["causal"][key] if pair["full"][key] is not None
               and pair["causal"][key] is not None else None for key in pair["causal"]},
        })
    steps = [r["steps"] for r in attempts]
    train_time = sum(row["train_seconds"] for row in attempts)
    eval_time = sum(row["evaluation_seconds"] for row in attempts)
    evaluated = attempts[-1]
    writing = {
        **identifiers, "parameters": parameters, "evaluated_prefix": length,
        "status": status["status"], "attempted": length,
        **{key: counts[key] for key in OUTCOMES},
        **{f"first_{key}": index for key, index in first_misses.items()},
        "first_gate_miss": first_gate_miss,
        "gate_success_rate": counts["success"] / length,
        "exhausted_correct_fraction": evaluated["exhausted_correct_fraction"],
        "updates_mean": statistics.mean(steps), "updates_median": statistics.median(steps),
        "updates_p95": percentile(steps, 95), "updates_p99": percentile(steps, 99),
        "adam_steps": sum(steps), "train_seconds": train_time, "evaluation_seconds": eval_time,
        "elapsed_seconds": train_time + eval_time,
        "evaluation_fraction": eval_time / (train_time + eval_time),
    }
    passed = np.array([row["outcome"] == "success" for row in attempts], dtype=bool)
    for i, mode in enumerate(MODES):
        records = [record["modes"][mode] for record, _ in saved]
        mode_rows.extend({**identifiers, "mode": mode, "n": n, **row} for n, row in enumerate(records, 1))
        row = {
            **writing, "mode": mode,
            "terminal_M": records[-1]["M"], "terminal_M_adj": records[-1]["M_adj"],
            "terminal_eta_M": records[-1]["eta_M"], "terminal_eta_CE": records[-1]["eta_CE"],
            "terminal_eta_Fano": records[-1]["eta_Fano"],
            "M_adj_per_million_scalar_updates": 1e6 * records[-1]["M_adj"] / (parameters * sum(steps)),
        }
        for threshold in (100, 95):
            values = capacity([r["M"] for r in records], threshold)
            row.update({f"C_{threshold}_{key}": value for key, value in values.items()})
        if length >= 512:
            tail = records[384:512]
            for key in ("M", "M_adj"):
                row.update({f"{key}_{field}": value for field, value in plateau([v[key] for v in tail]).items()})
            for label, subset in (("tail_385_512", tail), ("N512", [records[511]])):
                intervals.append({
                    **identifiers, "mode": mode, "interval": label,
                    **{key: statistics.mean(v[key] for v in subset) for key in MEMORY},
                })
        summary.append(row)
        for age, correct, items, passed_correct, passed_items in age_curve(
            [history[i]["correct"] for _, history in saved], passed,
        ):
            ages.append({
                **identifiers, "mode": mode, "age": age, "all_hits": correct, "all_items": items,
                "all_recall": correct / items, "passed_hits": passed_correct, "passed_items": passed_items,
                "passed_recall": passed_correct / passed_items if passed_items else None,
            })
    return attempts, mode_rows, differences, intervals, summary, ages


def render_report(statuses, intervals, contrasts, aggregates, counts, horizon, final):
    heading = "Final measured report" if final else "Preliminary measured report"
    lines = [f"# {heading}", ""]
    covered = Counter(row["status"] for row in statuses)
    lines.extend((
        f"The RTX 5090 sweep evaluated {counts['evaluated_attempts']:,} of {counts['planned_attempts']:,} "
        f"planned keys through horizon {horizon}, using {counts['evaluated_adam_updates']:,} Adam updates "
        f"on evaluated attempts. {covered['complete']} of {len(statuses)} trajectories reached the horizon. "
        f"{covered['numerical_error']} ended in a numerical error and "
        f"{len(statuses) - covered['complete'] - covered['numerical_error']} are unfinished.",
        "",
        "Each seed used the same ordered keys and labels across architectures. Both visibility modes "
        "read the same checkpoints. The tables weight seeds equally and report sample standard deviations.",
        "",
    ))
    if covered["numerical_error"] or len(statuses) > covered["complete"]:
        lines.extend((
            "Run-level statuses and numerical diagnostics are in [run_status.csv](run_status.csv). "
            "Tail rankings use the seeds that reached checkpoint 512. Check coverage before comparing rankings.", "",
        ))

    def value(number):
        return f"{number:.5g}" if number is not None else "—"

    causal = [r for r in intervals if r["mode"] == "causal" and r["interval"] == "tail_385_512"]
    full = {r["architecture"]: r for r in intervals if r["mode"] == "full" and r["interval"] == "tail_385_512"}
    if causal:
        coding = sorted(causal, key=lambda r: r["eta_CE_mean"], reverse=True)
        adjusted = sorted(causal, key=lambda r: r["eta_M_mean"], reverse=True)
        leader, items = coding[0], adjusted[0]
        lines.extend((
            "## Recall and coding gain over attempts 385–512", "",
            f"{leader['architecture']} had the largest observed mean Causal coding gain "
            f"({value(leader['eta_CE_mean'])} bits per parameter). {items['architecture']} had the "
            f"largest observed mean Causal adjusted recall "
            f"({value(items['eta_M_mean'])} items per 1,000 parameters).", "",
            "| Architecture | Paired seeds | Causal coding gain, mean ± SD | Causal adjusted recall, mean ± SD | Causal Fano estimate | Full coding gain |",
            "|---|---:|---:|---:|---:|---:|",
        ))
        for r in coding:
            lines.append(
                f"| {r['architecture']} | {r['seeds']} | {value(r['eta_CE_mean'])} ± {value(r.get('eta_CE_sd'))} "
                f"| {value(r['eta_M_mean'])} ± {value(r.get('eta_M_sd'))} "
                f"| {value(r['eta_Fano_mean'])} | {value(full[r['architecture']]['eta_CE_mean'])} |"
            )
        lines.append("")
        if leader["architecture"] != items["architecture"]:
            lines.extend((
                f"{leader['architecture']} had mean Causal cross-entropy {value(leader['CE_mean'])} nats "
                f"and recall {value(leader['R_mean'])}. For {items['architecture']}, the corresponding "
                f"values were {value(items['CE_mean'])} nats and {value(items['R_mean'])}. Coding gain uses "
                "the probability assigned to every true label, so low probabilities on errors can outweigh "
                "additional correct argmax predictions. Parameter counts enter both efficiency measures.", "",
            ))
        if len(coding) > 1:
            runner_up = coding[1]
            seeds = {row["seed"]: row for row in aggregates if row["mode"] == "causal"
                     and row["interval"] == "tail_385_512" and row["architecture"] == runner_up["architecture"]}
            differences = [
                row["eta_CE"] - seeds[row["seed"]]["eta_CE"] for row in aggregates
                if row["mode"] == "causal" and row["interval"] == "tail_385_512"
                and row["architecture"] == leader["architecture"] and row["seed"] in seeds
            ]
            if differences:
                fraction = sum(gap > 0 for gap in differences)
                lines.append(
                    f"Against the next-highest mean, {runner_up['architecture']}, "
                    f"{leader['architecture']} led on {fraction} of {len(differences)} shared seeds "
                    f"(mean paired difference {value(statistics.mean(differences))} bits per parameter)."
                )
                if fraction < len(differences):
                    lines.append("The paired seeds give mixed evidence about the top ranking.")
                lines.append("")
        lines.extend((
            "## Matched-budget comparisons", "",
            "| Causal contrast | Seed pairs | Mean coding-gain difference | Sample SD | Mean adjusted-recall difference |",
            "|---|---:|---:|---:|---:|",
        ))
        matched = [r for r in contrasts if r["budget"] == "matched" and r["mode"] == "causal"
                   and r["interval"] == "tail_385_512"]
        for r in sorted(matched, key=lambda r: abs(r["eta_CE_mean"]), reverse=True):
            lines.append(
                f"| {r['contrast']} | {r['seeds']} | {value(r['eta_CE_mean'])} | {value(r.get('eta_CE_sd'))} "
                f"| {value(r['eta_M_mean'])} |"
            )
        lines.extend(("", "Checkpoint 512 results, Full comparisons, and separately labeled unequal-budget "
                      "D-versus-A comparisons are in [contrasts.csv](contrasts.csv).", ""))
    else:
        lines.extend(("No trajectory has contributed to the 385–512 tail comparison yet.", ""))

    lines.extend((
        "## Write costs and plateaus", "",
        "| Architecture | Seeds | Mean gate success | Mean updates per write | Mean of per-seed P95 updates | Mean evaluation share | Causal plateau candidates M / adjusted M |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ))
    for r in counts["writing"]:
        lines.append(
            f"| {r['architecture']} | {r['seeds']} | {value(r['gate_success_rate_mean'])} "
            f"| {value(r['updates_mean_mean'])} | {value(r['updates_p95_mean'])} "
            f"| {value(r['evaluation_fraction_mean'])} "
            f"| {r['M_plateau_candidates']} / {r['M_adj_plateau_candidates']} ({r['tail_seeds']} tail seeds) |"
        )
    lines.extend((
        "", f"The evaluated prefix records include {counts['success']:,} successful writes, "
        f"{counts['budget_exhausted']:,} exhausted writes and {counts['proven_unwritable']:,} provably immobile writes. "
        "The tail test identifies candidate plateaus and leaves other tails unresolved. "
        "Timing covers synchronized training and evaluation. Scheduler logs include process and checkpoint overhead.", "",
        "## Interpretation", "",
        "Uncalibrated coding gain measures empirical savings relative to uniform predictions. Its expectation "
        "under the random-label protocol is a decoder-based information lower bound. The Fano quantity is "
        "a finite-sample plug-in estimate. The finite label budget is 4N/P bits per parameter. "
        "Adjusted recall counts chance-adjusted correct items per 1,000 parameters. These are measurements "
        "of this write protocol and decoder. The score-scale and entropy plots describe the measured attention "
        "distributions. A causal explanation for differences between architectures would require further work.", "",
        "The [per-seed tables](per_seed.csv) retain censored capacity crossings and unresolved plateau states. "
        "The [visibility differences](visibility_differences.csv) use Full minus Causal at each shared checkpoint.", "",
    ))
    return "\n".join(lines)


def analyze(root, config, horizon, *, final, statuses):
    output = root / "reports" / ("final" if final else "preliminary")
    output.mkdir(parents=True, exist_ok=True)
    attempts, mode_rows, differences, intervals, per_seed, ages = [], [], [], [], [], []
    fields = ("architecture", "seed", "n", "step", "prediction", "p_true", "log_p_true", "loss")
    with csv_stream(output / "confidence_traces.csv", fields) as writer:
        for status in statuses:
            for container, rows in zip(
                (attempts, mode_rows, differences, intervals, per_seed, ages),
                process_trajectory(root, status, writer),
            ):
                container.extend(rows)
    contrasts = paired_contrasts(intervals)
    contrast_aggregates = seed_aggregates(
        contrasts, ("contrast", "budget", "mode", "interval"), exclude=("parameters", "baseline_parameters"),
    )
    for row in contrast_aggregates:
        subject, baseline = row["contrast"].split(" - ")
        row.update(parameters=ARCHITECTURES[subject][1], baseline_parameters=ARCHITECTURES[baseline][1])
    interval_aggregates = seed_aggregates(intervals, ("architecture", "mode", "interval"))
    recall_aggregates = seed_aggregates(mode_rows, ("architecture", "mode", "n"))
    write_curves = seed_aggregates(
        attempts, ("architecture", "n"), exclude=("target", "prediction", "pre_prediction"),
    )
    age_aggregates = seed_aggregates(
        ages, ("architecture", "mode", "age"), exclude=("all_hits", "all_items", "passed_hits", "passed_items"),
    )
    age_items = defaultdict(Counter)
    for row in ages:
        count = age_items[row["architecture"], row["mode"], row["age"]]
        for key in ("all_hits", "all_items", "passed_hits", "passed_items"):
            count[key] += row[key]
    for row in age_aggregates:
        row.update(age_items[row["architecture"], row["mode"], row["age"]])
    write_seed = [r for r in per_seed if r["mode"] == "causal"]
    write_aggregates = seed_aggregates(write_seed, ("architecture",), exclude=(
        "C_100_value", "C_95_value", "C_100_crossing", "C_95_crossing",
        "C_100_right_censored", "C_95_right_censored",
    ))
    for row in write_aggregates:
        peers = [r for r in write_seed if r["architecture"] == row["architecture"]]
        row["tail_seeds"] = sum(r["evaluated_prefix"] >= 512 for r in peers)
        for key in ("M", "M_adj"):
            row[f"{key}_plateau_candidates"] = sum(r.get(f"{key}_plateau_status") == "candidate" for r in peers)
    counts = {
        "planned_attempts": len(statuses) * horizon,
        "evaluated_attempts": len(attempts),
        "adam_update_ceiling": len(statuses) * horizon * config["updates_per_write"],
        "evaluated_adam_updates": sum(row["steps"] for row in attempts),
        "saved_pending_adam_updates": sum(row["pending_updates"] for row in statuses),
        **{outcome: sum(row["outcome"] == outcome for row in attempts) for outcome in OUTCOMES},
    }
    assert counts["evaluated_adam_updates"] + counts["saved_pending_adam_updates"] <= counts["adam_update_ceiling"]
    if len(statuses) == 75 and horizon == 512:
        assert counts["planned_attempts"] == 38400 and counts["adam_update_ceiling"] == 19660800
    if all(row["status"] == "complete" for row in statuses):
        assert counts["evaluated_attempts"] == counts["planned_attempts"]
    tables = {
        "run_status": statuses, "attempts": attempts, "checkpoint_metrics": mode_rows,
        "visibility_differences": differences,
        "visibility_aggregate": seed_aggregates(differences, ("architecture", "n")),
        "per_seed": per_seed, "recall_aggregate": recall_aggregates,
        "write_aggregate": write_aggregates, "write_curves": write_curves,
        "intervals_per_seed": intervals, "intervals_aggregate": interval_aggregates,
        "contrasts_per_seed": contrasts, "contrasts": contrast_aggregates,
        "ages_per_seed": ages, "age_aggregate": age_aggregates,
    }
    for name, rows in tables.items():
        write_rows(output, name, rows)
    atomic_bytes(output / "accounting.json", (json.dumps(counts, indent=2) + "\n").encode())
    report = render_report(
        statuses, interval_aggregates, contrast_aggregates, intervals,
        {**counts, "writing": write_aggregates}, horizon, final,
    )
    atomic_bytes(output / "report.md", report.encode())
    if mode_rows:
        from figures import render

        render(output, tables, horizon)
    print(f"Analysis written to {output}", flush=True)
