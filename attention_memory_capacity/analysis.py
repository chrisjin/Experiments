"""Read a consistent committed snapshot per run and regenerate CSVs and figures."""

from collections import Counter, defaultdict
import json

import numpy as np

from metrics import MODES, age_curve, capacity, decode, plateau
from storage import TERMINAL_STATUSES, Journal, atomic_bytes, csv_bytes, db_path, status_at


CHANCE = 1 / 16
CURVES = ("R", "R_old", "M", "M_adjusted", "old_loss_rate", "old_recovered",
          "attention_l1_mean", "logit_l2_mean")


def describe(values):
    values = [value for value in values if value is not None]
    return {"mean": float(np.mean(values)) if values else None, "seeds": len(values)}


def read_trajectory(root, condition, horizon):
    path = db_path(root, condition)
    if not path.exists():
        return "unstarted", [], None, None
    with Journal.open(path, readonly=True) as journal:
        journal.db.execute("BEGIN")
        state = journal.state()
        if state is None:
            return "unstarted", [], None, None
        if json.loads(state["protocol"])["device"] != "mps":
            raise ValueError(f"Results require MPS data, but {path} used another device")
        reason = status_at(state, horizon)
        diagnostic = json.loads(state["diagnostics"]) if state["diagnostics"] and reason != "horizon" else None
        records = [
            (row["position"], json.loads(row["record"]), decode(row["history"], row["position"]))
            for row in journal.records(horizon)
        ]
        return reason, records, diagnostic, state["pending_steps"] if reason != "horizon" else None


def summarize_curves(rows, keys, measures):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for group, points in groups.items():
        summary = dict(zip(keys, group))
        for measure in measures:
            for stat, value in describe([point[measure] for point in points]).items():
                summary[f"{measure}_{stat}"] = value
        output.append(summary)
    return sorted(output, key=lambda row: tuple(row[key] for key in keys))


def summarize_capacities(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["function"], row["width"], row["mode"]].append(row)
    output = []
    for (name, width, mode), runs in groups.items():
        summary = {"function": name, "width": width, "mode": mode, "planned_seeds": len(runs)}
        counts = Counter(run["stop_reason"] for run in runs)
        for reason in ("horizon", "write_failure", "numerical_error", "unresolved_write",
                       "incomplete_prefix", "unstarted"):
            summary[f"runs_{reason}"] = counts[reason]
        summary["write_failure_fraction_of_planned"] = counts["write_failure"] / len(runs)
        summary["write_failure_fraction_of_terminal"] = (
            counts["write_failure"] / finished
            if (finished := counts["write_failure"] + counts["horizon"] + counts["numerical_error"])
            else None
        )
        for metric in ("C_100", "C_95"):
            exact = [run[metric] for run in runs if not run[f"{metric}_right_censored"]]
            summary[f"{metric}_exact_seeds"] = len(exact)
            summary[f"{metric}_exact_median"] = float(np.median(exact)) if exact else None
            summary[f"{metric}_censored_seeds"] = len(runs) - len(exact)
        for key in ("M_steady", "adjusted_tail_mean"):
            description = describe([run[key] for run in runs])
            summary[f"{key}_seeds"] = description["seeds"]
            summary[f"{key}_mean"] = description["mean"]
        output.append(summary)
    return output


def steady_section(horizon, capacities, *, with_figures=False):
    eligible = [row for row in capacities if row["plateau_status"] != "unavailable"]
    passed = [row for row in eligible if row["plateau_status"] == "plateau"]
    both = sum(row["adjusted_plateau_status"] == "plateau" for row in passed)
    lines = ["## Sustained recall (`M_steady`)", ""]
    if horizon < 128:
        lines.append(f"`M_steady` is unavailable at horizon {horizon}. The metric requires 128 checkpoints.")
    else:
        first, middle = horizon - 127, horizon - 64
        lines.append(
            f"The tail mean uses checkpoints {first}–{horizon}. The two half means use "
            f"{first}–{middle} and {middle + 1}–{horizon}. The tail mean qualifies as `M_steady` "
            "when the half means differ by at most the larger of one item and 5% of the tail mean."
        )
        lines.append("")
        if not eligible:
            longest = max((row["L"] for row in capacities), default=0)
            lines.append(f"`M_steady` and both half means are unavailable in both modes. "
                         f"No trajectory reached {horizon} writes. The longest prefix is {longest}.")
        else:
            lines.append(
                f"The plateau rule passed for {len(passed)}/{len(eligible)} eligible run and mode "
                f"observations. The chance-adjusted curve passed for {both} of those {len(passed)}. "
                "Tail and half means below weight every horizon-reaching seed equally. "
                "`M_steady` averages the seeds that passed the plateau rule."
            )
            lines.extend([
                "",
                "| Mode | Attention | Width | Eligible seeds | Tail mean | First 64 | Last 64 | "
                "`M_steady` | Passed | Unresolved | Adjusted passed |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            by_condition = defaultdict(list)
            for row in eligible:
                by_condition[row["mode"], row["function"], row["width"]].append(row)
            for (mode, function, width), rows in sorted(by_condition.items()):
                tail, first_half, second_half, steady = (
                    describe([row[key] for row in rows])["mean"]
                    for key in ("tail_mean", "first_half", "second_half", "M_steady")
                )
                steady_text = f"{steady:.2f}" if steady is not None else "—"
                passes = sum(row["plateau_status"] == "plateau" for row in rows)
                adjusted_passes = sum(row["adjusted_plateau_status"] == "plateau" for row in rows)
                label = function.replace("_", " ").title().replace("Relu", "ReLU")
                lines.append(f"| {mode.title()} | {label} | {width} | {len(rows)} | "
                             f"{tail:.2f} | {first_half:.2f} | {second_half:.2f} | {steady_text} | "
                             f"{passes} | {len(rows) - passes} | {adjusted_passes} |")
    lines.extend(["", "[Per-seed tail means, half means and plateau status](capacities.csv) · "
                  "[Per-checkpoint raw and chance-adjusted counts](recall.csv)"])
    if with_figures:
        lines.append("[Causal M(N)](causal_M.png) · [Full M(N)](full_M.png) · "
                     "[Causal chance-adjusted curve](causal_M_adjusted.png) · "
                     "[Full chance-adjusted curve](full_M_adjusted.png)")
    return lines


def analyze_results(root, config, grid, horizon, tables_only, *, requested_horizon, stopped=False):
    primary_horizon = horizon == requested_horizon
    if stopped and not primary_horizon:
        raise ValueError("A stopped sweep export uses the requested horizon.")
    curves, ages, paired, capacities, writing, failures, statuses, failure_pairs = (
        [] for _ in range(8)
    )
    by_condition = {}
    for condition in grid:
        reason, records, failure, pending = read_trajectory(root, condition, horizon)
        key = {"run": condition.name, "width": condition.width,
               "function": condition.function, "seed": condition.seed}
        parameter_count = 2 * config["input_width"] * condition.width + config["input_width"] * config["classes"]
        latest = records[-1][1]["modes"] if records else None
        statuses.append({
            **key, "stop_reason": reason, "successful_writes": len(records),
            **{f"{mode}_M": latest[mode]["M"] if latest else None for mode in MODES},
            "first_unwritable": failure["position"] if reason == "write_failure" else None,
            "numerical_error_position": failure["position"] if reason == "numerical_error" else None,
            "pending_steps": pending,
        })
        by_condition[condition.width, condition.seed, condition.function] = statuses[-1]
        if failure:
            failures.append({**key, "stop_reason": reason, **failure})
        counts, history = ({mode: [] for mode in MODES} for _ in range(2))
        for position, record, items in records:
            writing.append({
                **key, "N": position,
                **{field: value for field, value in record.items()
                   if field not in ("modes", "position")},
            })
            current = {}
            for index, mode in enumerate(MODES):
                row = record["modes"][mode]
                counts[mode].append(row["M"])
                history[mode].append(items[index]["correct"])
                adjusted = (row["M"] - position * CHANCE) / (1 - CHANCE)
                current[mode] = {
                    **key, "mode": mode, "N": position, "M_adjusted": adjusted,
                    **{field: value for field, value in row.items() if not isinstance(value, dict)},
                    **{f"{metric}_{stat}": value for metric in ("attention_l1", "logit_l2")
                       for stat, value in row[metric].items()},
                }
                curves.append(current[mode])
            paired.append({
                **key, "N": position,
                **{metric: current["full"][metric] - current["causal"][metric]
                   if current["causal"][metric] is not None else None
                   for metric in ("M", "R", "R_old")},
            })

        for mode in MODES:
            for age, correct, samples, recall in age_curve(history[mode]):
                ages.append({**key, "mode": mode, "age": age, "correct": correct,
                             "samples": samples, "R_age": recall})
            raw = plateau(counts[mode], horizon)
            adjusted = plateau([(value - n * CHANCE) / (1 - CHANCE)
                                for n, value in enumerate(counts[mode], start=1)], horizon)
            result = {
                **key, "mode": mode, "P": parameter_count, "L": len(records),
                "requested_horizon": horizon, "stop_reason": reason,
                "M_steady": raw["tail_mean"] if raw["status"] == "plateau" else None,
                "tail_mean": raw["tail_mean"], "first_half": raw["first_half"],
                "second_half": raw["second_half"], "plateau_status": raw["status"],
                "adjusted_plateau_status": adjusted["status"],
                **{f"adjusted_{field}": adjusted[field]
                   for field in ("tail_mean", "first_half", "second_half")},
            }
            for threshold in (100, 95):
                cap = capacity(counts[mode], threshold, reason)
                metric = f"C_{threshold}"
                result[metric] = cap.pop("value")
                result.update({f"{metric}_{field}": value for field, value in cap.items()})
                result[f"4x{metric}_per_parameter"] = 4 * result[metric] / parameter_count
            capacities.append(result)

    for width in config["widths"]:
        for seed in config["seeds"]:
            row = {"width": width, "seed": seed}
            for function in ("relu", "leaky_relu"):
                status = by_condition[width, seed, function]
                for key in ("stop_reason", "successful_writes", "first_unwritable"):
                    row[f"{function}_{key}"] = status[key]
            failure_pairs.append(row)

    summary = summarize_capacities(capacities)
    curve_summary = summarize_curves(curves, ("mode", "function", "width", "N"), CURVES)
    age_summary = summarize_curves(ages, ("mode", "function", "width", "age"), ("R_age",))
    paired_summary = summarize_curves(paired, ("function", "width", "N"), ("M", "R", "R_old"))
    cost_summary = summarize_curves(writing, ("function", "width", "N"),
                                    ("steps", "cumulative_updates", "elapsed_seconds"))
    open_runs = sum(row["stop_reason"] not in TERMINAL_STATUSES for row in statuses)
    final = primary_horizon and open_runs == 0
    outputs = root / "reports" / ("final" if final or stopped else "preliminary")
    if not primary_horizon:
        outputs /= f"horizon_{horizon}"
    tables = {
        "capacities": capacities, "capacity_summary": summary, "recall": curves,
        "recall_summary": curve_summary, "age": ages, "age_summary": age_summary,
        "paired_visibility": paired, "paired_visibility_summary": paired_summary,
        "write_cost": writing, "write_cost_summary": cost_summary, "status": statuses,
        "relu_failure_pairs": failure_pairs,
    }
    for name, rows in tables.items():
        atomic_bytes(outputs / f"{name}.csv", csv_bytes(rows))
    diagnostics = "".join(json.dumps(row, allow_nan=False) + "\n" for row in failures)
    atomic_bytes(outputs / "failure_diagnostics.jsonl", diagnostics.encode())
    if (final or stopped) and not tables_only:
        import figures
        plot_label = (f"Stopped sweep, {open_runs} unfinished, requested horizon {horizon}"
                      if stopped else f"Final sweep at horizon {horizon}")
        figures.render(outputs, config, tables, plot_label=plot_label)
    atomic_bytes(outputs / "report.md",
                 report(horizon, statuses, capacities, summary, failure_pairs, paired_summary,
                        config["pilot"], final=final, stopped=stopped,
                        with_figures=(outputs / "causal_M.png").is_file()).encode())
    label = "stopped sweep" if stopped else ("final sweep" if final else "preliminary")
    print(f"Saved {label} analysis of {len(grid)} conditions to {outputs}",
          flush=True)
    if not (final or stopped or tables_only):
        print(f"PNG export requires terminal results at the requested horizon {requested_horizon}. "
              f"Open trajectories at the analyzed horizon {horizon}: {open_runs}.", flush=True)


def report(horizon, statuses, capacities, summary, failure_pairs, visibility, pilot, *,
           final=False, stopped=False, with_figures=False):
    stop = Counter(row["stop_reason"] for row in statuses)
    seeds = len(statuses)
    writes = sum(row["successful_writes"] for row in statuses)
    completed = stop["horizon"]
    total_fail = stop["write_failure"]
    pending = stop["unresolved_write"] + stop["incomplete_prefix"] + stop["unstarted"]
    heading = "Stopped MPS sweep" if stopped else ("Final MPS results" if final else "Preliminary MPS snapshot")
    pending_description = (f"{pending} were unfinished when the scheduler stopped."
                           if stopped else f"{pending} were in progress or unstarted.")
    lines = [
        "# Online memory capacity of one attention head",
        "",
        f"{heading} at requested horizon {horizon}. "
        f"Across {seeds} planned trajectories, "
        f"{completed} reached the horizon, {total_fail} had a proved write failure, "
        f"{stop['numerical_error']} ended with a numerical error, and {pending_description} "
        f"The results include {writes:,} successful writes.",
    ]
    if stopped:
        lines.extend(["", "Pending writes were checkpointed. Any capacity threshold still unobserved "
                      "at the stop is reported as a right-censored lower bound."])
    lines.extend([
        "",
        "## Current correct recall (`M(N)`)",
        "",
        "`M(N)` counts correct predictions among the first N items at checkpoint N. "
        "The [run status table](status.csv) gives the latest checkpoint and both counts for every run. "
        "Use the [per-checkpoint recall table](recall.csv) to compare counts at the same N.",
        "",
        f"Latest checkpoints for the pilot conditions at width {pilot['width']} and seed {pilot['seed']}.",
        "",
        "| Attention | Successful writes (N) | Causal correct | Full correct |",
        "|---|---:|---:|---:|",
    ])
    for row in statuses:
        if row["width"] == pilot["width"] and row["seed"] == pilot["seed"]:
            label = row["function"].replace("_", " ").title().replace("Relu", "ReLU")
            causal, full = (row[f"{mode}_M"] if row[f"{mode}_M"] is not None else "—" for mode in MODES)
            lines.append(f"| {label} | {row['successful_writes']} | {causal} | {full} |")
    lines.extend([
        "",
        "## Capacity by attention function and width",
        "",
        "Each entry gives the median exact causal C₁₀₀ and its exact-seed count. "
        "Censored observations contribute lower bounds in the per-seed table.",
        "",
    ])
    widths = sorted({row["width"] for row in summary})
    names = list(dict.fromkeys(row["function"] for row in summary))
    lines.extend(["| Attention | " + " | ".join(map(str, widths)) + " |",
                  "|---|" + "---:|" * len(widths)])
    summary_map = {(row["function"], row["width"]): row for row in summary if row["mode"] == "causal"}
    for name in names:
        entries = []
        for width in widths:
            row = summary_map[name, width]
            exact = row["C_100_exact_seeds"]
            value = row["C_100_exact_median"]
            entries.append(f"{value:g} ({exact}/{row['planned_seeds']})" if exact else "—")
        label = name.replace("_", " ").title().replace("Relu", "ReLU")
        lines.append(f"| {label} | " + " | ".join(entries) + " |")
    n95 = sum(row["mode"] == "causal" and not row["C_95_right_censored"] for row in capacities)
    lines.extend([
        "",
        f"Exact causal C₉₅ was available for {n95}/{seeds} planned runs. The per-seed capacity "
        "tables distinguish recall crossings, write failures and lower bounds.",
        "",
        "## Writing and visibility",
        "",
    ])
    for function in ("relu", "leaky_relu"):
        observed = [row[f"{function}_first_unwritable"] for row in failure_pairs
                    if row[f"{function}_first_unwritable"] is not None]
        reached = sum(row[f"{function}_stop_reason"] == "horizon" for row in failure_pairs)
        status = ""
        if observed:
            first, last = min(observed), max(observed)
            status = (f" All observed failures occurred at write {first}." if first == last else
                      f" Failure positions ranged from {first} to {last}, with a median of "
                      f"{np.median(observed):g}.")
        label = function.replace("_", " ").title().replace("Relu", "ReLU")
        lines.append(f"{label} had {len(observed)}/{len(failure_pairs)} proved failures among "
                     f"planned pairs and {reached} reached the horizon.{status}")
    joint = [pair for pair in failure_pairs
             if pair["relu_first_unwritable"] is not None and pair["leaky_relu_first_unwritable"] is not None]
    if joint:
        delays = [pair["leaky_relu_first_unwritable"] - pair["relu_first_unwritable"] for pair in joint]
        lines.append(f"In {len(joint)} pairs with both failures observed, the median Leaky ReLU "
                     f"minus ReLU failure position was {np.median(delays):g} writes.")
    elif failure_pairs:
        relu_only = sum(pair["relu_first_unwritable"] is not None for pair in failure_pairs)
        leaky_only = sum(pair["leaky_relu_first_unwritable"] is not None for pair in failure_pairs)
        lines.append(f"Failure had been observed on just the ReLU side in {relu_only} pairs "
                     f"and on just the Leaky ReLU side in {leaky_only} pairs.")
    if visibility:
        last = max(row["N"] for row in visibility)
        observed_groups = [row for row in visibility if row["N"] == last]
        means = [row["R_mean"] for row in observed_groups]
        lines.append(f"At the latest shared checkpoint (N = {last}), full minus causal recall "
                     f"ranged from {100 * min(means):+.1f} to {100 * max(means):+.1f} percentage points "
                     f"across {len(means)} contributing width and function combinations.")
    lines.extend(["", *steady_section(horizon, capacities, with_figures=with_figures)])
    lines.extend([
        "", "## Limits", "",
        "Age curves report both contributing seeds and within-seed item counts.",
        "",
        "Long-stream means describe surviving trajectories, so their composition can change "
        "over time. Each condition uses five seeds and one Adam configuration. "
        "Logit and attention norms show how output scale changes across conditions. "
        "Attributing effects to scale or optimizer sensitivity would require varying those factors. "
        "Payload ratios are nominal random-label bits per parameter for this writing protocol.",
    ])
    return "\n".join(lines) + "\n"
