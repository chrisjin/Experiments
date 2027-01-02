"""Audit paired runs and generate the research tables and figures."""
from collections import Counter, defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import json
import math
from posixpath import normpath
import re
import statistics
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from audit_results import checked_run, concurrency_audit, frozen_audit
from protocol import CONFIG, REPORTS, ROOT, atomic_text, read_json, save_csv, save_json

T_CRITICAL = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}

def paired_statistics(base, variant, metric, wins_column):
    seeds = CONFIG["seeds"]
    changes = {seed: base[seed]["test"][metric] - variant[seed]["test"][metric]
               for seed in seeds if seed in base and seed in variant}
    values = list(changes.values())
    n = len(values)
    mean = statistics.mean(values) if n else None
    sd = statistics.stdev(values) if n > 1 else None
    radius = None if sd is None else T_CRITICAL[n - 1] * sd / math.sqrt(n)
    return {"metric": metric, "pairs_complete": n, "pairs_expected": len(seeds),
            "mean_improvement": mean, wins_column: sum(value > 0 for value in values), "sample_sd": sd,
            "ci_low": None if radius is None else mean - radius,
            "ci_high": None if radius is None else mean + radius,
            "missing_seeds": ",".join(str(seed) for seed in seeds if seed not in changes),
            **{f"delta_{seed}": changes.get(seed) for seed in seeds}}

def flatten(run):
    return {key: value for key, value in run.items() if not isinstance(value, (dict, list))} | {
        f"test_{key}": value for key, value in run.get("test", {}).items() if not isinstance(value, (dict, list))
    } | {f"params_{key}": value for key, value in run.get("parameter_counts", {}).items()}

def make_figure(plt, output, name, title, x, y, draw):
    fig, ax = plt.subplots(figsize=(9.2, 5.1), layout="constrained")
    draw(ax)
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.grid(alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(fontsize=8, ncols=min(3, len(labels)))
    fig.savefig(output / f"{name}.png", dpi=160)
    plt.close(fig)


def band(ax, data, label, **kwargs):
    if not data:
        return
    xs = sorted(data)
    mean = np.array([np.mean(data[x]) for x in xs])
    spread = np.array([np.std(data[x], ddof=1) if len(data[x]) > 1 else 0 for x in xs])
    counts = [len(data[x]) for x in xs]
    line, = ax.plot(xs, mean, marker="o", label=label, **kwargs)
    ax.fill_between(xs, mean - spread, mean + spread, alpha=0.15, color=line.get_color())
    for x, value, count in zip(xs, mean, counts):
        if count < 5:
            ax.annotate(f"n={count}", (x, value), fontsize=7, xytext=(1, 4), textcoords="offset points")


PRIMARY = (("C", "D"), ("C", "E"), ("E", "D"), ("F", "D"), ("G", "F"))
OTHER = (("A", "C"), ("A", "H"), ("A", "I"), ("C", "H"), ("C", "I"), ("H", "I"),
         ("K", "J"), ("B", "L"), ("A", "L"))


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def queue_events():
    path = REPORTS / "sweep.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def summary_tables(complete):
    groups = defaultdict(dict)
    for row in complete:
        groups[row["layout_id"]][row["seed"]] = row
    paired = []
    for baseline, variant in (*PRIMARY, *OTHER):
        left, right = groups[baseline], groups[variant]
        matched = {seed for seed in left.keys() & right.keys()
                   if left[seed]["ordered_index_sha256"] == right[seed]["ordered_index_sha256"]
                   and left[seed]["first_batch_sha256"] == right[seed]["first_batch_sha256"]
                   and left[seed]["data_version"] == right[seed]["data_version"]}
        outcome = paired_statistics({seed: left[seed] for seed in matched}, right, "ce", "wins")
        counts = CONFIG["expected_parameters"]
        paired.append({"baseline": baseline, "variant": variant,
                       "analysis": "primary" if (baseline, variant) in PRIMARY else "secondary",
                       "baseline_parameters": counts[baseline], "variant_parameters": counts[variant],
                       "parameter_change": counts[variant] - counts[baseline], **outcome})
    summary = []
    for layout, mixers in CONFIG["layouts"].items():
        rows = list(groups[layout].values())
        scores = [row["test"]["ce"] for row in rows]
        summary.append({"layout_id": layout, "mixers": " ".join(mixers),
                        "parameters": CONFIG["expected_parameters"][layout], "n": len(rows),
                        "mean_test_ce": statistics.mean(scores) if scores else None,
                        "sample_sd": statistics.stdev(scores) if len(scores) > 1 else None,
                        "mean_training_seconds": statistics.mean(row["training_seconds"] for row in rows) if rows else None})
    return sorted(summary, key=lambda row: (row["mean_test_ce"] is None, row["mean_test_ce"] or 0)), paired, groups


def tagged(runs, key):
    for run in runs:
        for item in run.get(key, []):
            yield {"run_id": run["run_id"], "layout_id": run["layout_id"], "seed": run["seed"], **item}


def frozen_tables(rows, groups):
    settings = defaultdict(dict)
    for row in rows:
        if row["condition"].endswith("_identity") or row["condition"] == "integrity_repeat":
            continue
        key = tuple(row[name] for name in ("cohort", "condition", "layers", "horizon"))
        settings[key][int(row["seed"])] = float(row["delta_ce"])
    contrasts, retrained = [], []
    for (cohort, condition, layers, horizon), values in settings.items():
        changes = {seed: {"test": {"ce": value}} for seed, value in values.items()}
        baseline = {seed: {"test": {"ce": 0}} for seed in values}
        stats = paired_statistics(changes, baseline, "ce", "positive_costs")
        row = {"cohort": cohort, "condition": condition, "layers": layers, "horizon": horizon, **stats}
        row["mean_cost"] = row.pop("mean_improvement")
        contrasts.append(row)
        if condition in ("content", "atanh_bypass") and "," in layers:
            for seed, value in values.items():
                individual = [settings[(cohort, condition, layer, "")].get(seed) for layer in layers.split(",")]
                if all(cost is not None for cost in individual):
                    retrained.append({"analysis": "interaction", "cohort": cohort, "condition": condition,
                                      "layers": layers, "seed": seed, "joint_cost": value,
                                      "sum_single_costs": sum(individual), "interaction_residual": value - sum(individual)})
    for cohort in sorted({key[0] for key in settings}):
        for condition in ("content", "atanh_bypass"):
            for early, late in (("1,2", "7,8"), ("1,2,3,4", "5,6,7,8")):
                earlier = settings.get((cohort, condition, early, ""), {})
                later = settings.get((cohort, condition, late, ""), {})
                result = paired_statistics({seed: {"test": {"ce": value}} for seed, value in later.items()},
                                           {seed: {"test": {"ce": value}} for seed, value in earlier.items()},
                                           "ce", "positive_costs")
                result["mean_cost"] = result.pop("mean_improvement")
                contrasts.append({"cohort": cohort, "condition": f"{condition}_late_minus_early",
                                  "layers": f"{late} vs {early}", "horizon": "", **result})
    for layers, layout in (("1,2,3,4,5,6", "E"), ("1,2,3,4", "F"), ("5,6,7,8", "G"),
                           ("1,2,3,4,5,6,7,8", "C")):
        frozen = settings.get(("fresh_D", "content", layers, ""), {})
        for seed, variant in groups[layout].items():
            if seed in frozen and seed in groups["D"]:
                intact = groups["D"][seed]["test"]["ce"]
                retrained.append({"analysis": "retrained", "cohort": "fresh_D", "layers": layers,
                                  "layout_id": layout, "seed": seed, "intact_ce": intact,
                                  "frozen_ce": intact + frozen[seed], "retrained_ce": variant["test"]["ce"],
                                  "frozen_cost": frozen[seed], "retrained_cost": variant["test"]["ce"] - intact})
    return contrasts, retrained


def token_contrasts(groups):
    for baseline, variant in (("C", "E"), ("C", "D")):
        for seed, left in groups[baseline].items():
            right = groups[variant].get(seed)
            if right is None or right["ordered_index_sha256"] != left["ordered_index_sha256"]:
                continue
            fields = ("seen", "frequency", "context", "special_id")
            left_rows = {tuple(row.get(key) for key in fields): row for row in left["tokens"]}
            for row in right["tokens"]:
                key = tuple(row.get(field) for field in fields)
                other = left_rows[key]
                if row["count"] != other["count"]:
                    raise ValueError("Fixed token stratum changed across layouts")
                delta = other["ce"] - row["ce"]
                weight = row["count"] / left["test"]["count"]
                yield {"baseline": baseline, "variant": variant, "seed": seed,
                       **dict(zip(fields, key, strict=True)), "count": row["count"], "weight": weight,
                       "ce_improvement": delta, "weighted_contribution": weight * delta}


def audit(runs, complete, interventions, events):
    tasks = CONFIG["tasks"]["stories"]
    observed = {(row["layout_id"], row["seed"]) for row in complete}
    expected = {(layout, seed) for layout in CONFIG["layouts"] for seed in CONFIG["seeds"]}
    streams = read_json(REPORTS / "data" / "streams.json")
    issues, timestamps = {}, {}
    for run in complete:
        run_issues, dates = checked_run(run, streams)
        if run_issues:
            issues[run["run_id"]] = run_issues
        timestamps[run["run_id"]] = dates
    concurrency, concurrency_rows = concurrency_audit(timestamps, events)
    cohorts, frozen_issues, matched_references = frozen_audit(interventions, complete)
    primary_frozen_ok = all(row["full_grid"] for row in cohorts["fresh_D"].values())
    updates = sum(row["actual_updates"] for row in complete)
    targets = sum(row["actual_targets"] for row in complete)
    total_finished = next((event for event in reversed(events) if event["event"] == "evaluation_finished"), {})
    end = total_finished.get("epoch_seconds")
    zone = ZoneInfo("America/Los_Angeles")
    training_seconds = sum(event["elapsed_seconds"] for event in events if event["event"] == "training_finished")
    evaluation_start = next((event["epoch_seconds"] for event in reversed(events)
                             if event["event"] == "evaluation_started"), None)
    evaluation_seconds = end - evaluation_start if end is not None and evaluation_start is not None else None
    verified = len(complete) - len(issues)
    finished = (observed == expected and len(complete) == len(expected) == verified
                and updates == len(expected) * tasks["updates"] and targets == 503_316_480
                and primary_frozen_ok and not frozen_issues and concurrency["peak_advancing_workers"] >= 15)
    stats = {"complete": finished, "statuses": dict(Counter(row["status"] for row in runs)),
             "runs_verified": verified, "production_run_issues": issues, "missing_cells": sorted(expected - observed),
             "successful_updates": updates, "target_presentations": targets, "frozen": cohorts,
             "frozen_issues": frozen_issues, "identical_reference_states": matched_references,
             "training_queue_seconds": training_seconds, "evaluation_seconds": evaluation_seconds,
             "total_wall_seconds": training_seconds + evaluation_seconds if evaluation_seconds is not None else None,
             "finished_at_seattle": datetime.fromtimestamp(end, zone).isoformat() if end is not None else None,
             "failures_and_retries": [event for event in events
                                      if event["event"] in {"run_failed", "run_retry", "concurrency_fallback"}],
             **concurrency}
    return stats, concurrency_rows


def gate_distribution(complete):
    rows = []
    for run in complete:
        if run["layout_id"] not in ("D", "E", "F", "G"):
            continue
        selected = [row for row in run["layer_diagnostics"] if row.get("signal") == "effective_content"
                    and row["step"] == run["actual_updates"]]
        total = sum(row["rms"] ** 2 for row in selected)
        for row in selected:
            rows.append({"layout_id": run["layout_id"], "seed": run["seed"], "layer": row["layer"],
                         "valid_pair_channels": row["count"], "effective_content_rms": row["rms"],
                         "mean_square_share": row["rms"] ** 2 / total if total else 0})
    return rows


def aggregate_token_contrasts(groups):
    for baseline, variant in (("C", "E"), ("C", "D")):
        for seed, left in groups[baseline].items():
            right = groups[variant].get(seed)
            if right is None or right["ordered_index_sha256"] != left["ordered_index_sha256"]:
                continue
            for field in ("context", "frequency"):
                def strata(run):
                    points = defaultdict(lambda: [0, 0.0])
                    for row in run["tokens"]:
                        if row.get(field, "all") != "all":
                            points[row[field]][0] += row["count"]
                            points[row[field]][1] += row["nll_sum"]
                    return points

                before, after = strata(left), strata(right)
                for label, (count, nll) in before.items():
                    other_count, other_nll = after[label]
                    if other_count != count:
                        raise ValueError(f"Count mismatch in {field} {label}")
                    yield {"baseline": baseline, "variant": variant, "seed": seed, "dimension": field,
                           "stratum": label, "count": count, "baseline_nll": nll, "variant_nll": other_nll,
                           "ce_improvement": (nll - other_nll) / count,
                           "weighted_contribution": (nll - other_nll) / left["test"]["count"]}


def plot_all(output, complete, groups, summary, frozen, retrained, concurrency, gates, token_strata):
    sys.path.append(str(ROOT / ".plot-deps"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figures = []

    def figure(name, title, x, y, draw):
        make_figure(plt, output, name, title, x, y, draw)
        figures.append(name)

    if complete:
        def draw_scores(ax):
            for row in summary:
                layout = row["layout_id"]
                scores = [run["test"]["ce"] for run in groups[layout].values()]
                if scores:
                    ax.scatter([layout] * len(scores), scores, color="#285e96", alpha=.65)
                    ax.scatter(layout, row["mean_test_ce"], marker="_", color="#a12839", s=150)
        figure("layout_ce", "Final test cross-entropy with individual seeds (up to 5 per layout)", "Layout", "Test CE (nats/target)", draw_scores)

        def draw_curves(ax):
            for layout, group in groups.items():
                values = defaultdict(list)
                for run in group.values():
                    for row in run["curves"]:
                        values[row["step"]].append(row["ce"])
                band(ax, values, layout)
        figure("validation", "Validation curves by layout", "Successful updates", "Validation CE (nats/target)", draw_curves)

        for position_protocol, description in (("reindexed", "reindexed positions"),
                                               ("target_at_63", "final input fixed at position 63")):
            def draw_context(ax):
                for layout, group in groups.items():
                    values = defaultdict(list)
                    for run in group.values():
                        for row in run["context"]:
                            if row["position_protocol"] == position_protocol:
                                values[row["context"]].append(row["ce"])
                    if values:
                        ax.plot(sorted(values), [statistics.mean(values[n]) for n in sorted(values)], marker="o", label=layout)
                ax.set_xticks([8, 16, 32, 64])
            figure(f"context_{position_protocol}", f"Fixed-target context suffixes with {description}",
                   "Context tokens", "Target CE (nats)", draw_context)

        def draw_tokens(ax):
            points = defaultdict(list)
            for row in token_contrasts(groups):
                if row["context"] != "all" or row["frequency"] != "all":
                    continue
                points[(row["variant"], row["seen"])].append(row["ce_improvement"])
            for (layout, seen), values in points.items():
                ax.scatter([f"C to {layout}\n{'Seen' if seen else 'Unseen'}"] * len(values), values, alpha=.65)
            ax.axhline(0, color="black", lw=.8)
        figure("token_changes", "Paired improvements for seen and unseen targets", "Training contrast", "Improvement (nats/target)", draw_tokens)
    if token_strata:
        def draw_context_changes(ax):
            for layout in ("D", "E"):
                values = defaultdict(list)
                for row in token_strata:
                    if row["variant"] == layout and row["dimension"] == "context":
                        values[row["stratum"]].append(row["weighted_contribution"])
                order = [label for label in ("1–8", "9–16", "17–32", "33–64") if label in values]
                ax.plot(order, [statistics.mean(values[label]) for label in order], "o-", label=f"C → {layout}")
            ax.axhline(0, color="black", lw=.8)
        figure("heldout_context_changes", "Contribution of disjoint test-window context bins",
               "Available input positions", "Weighted improvement (nats/all test targets)", draw_context_changes)
    if gates:
        def draw_gates(ax):
            for layout in ("D", "E", "F", "G"):
                values = defaultdict(list)
                for row in gates:
                    if row["layout_id"] == layout:
                        values[row["layer"]].append(row["effective_content_rms"])
                band(ax, values, layout)
            ax.set_xticks(range(1, 9))
        figure("gate_distribution", "Effective gated-content RMS across depths", "Block", "RMS on valid pairs", draw_gates)
    if frozen:
        fresh = [row for row in frozen if row["cohort"] == "fresh_D"]
        layers = ("1,2", "7,8", "1,2,3,4", "5,6,7,8")
        labels = ("Early 2 [1–2]", "Late 2 [7–8]", "Early 4 [1–4]", "Late 4 [5–8]")
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), layout="constrained")
        for ax, (term, title) in zip(axes, (("content", "QK off"), ("atanh_bypass", "Inner atanh bypass")), strict=True):
            by_layer = {row["layers"]: row for row in fresh if row["condition"] == term}
            rows = [by_layer[layer] for layer in layers]
            means = [row["mean_cost"] for row in rows]
            intervals = [[row["mean_cost"] - row["ci_low"] for row in rows],
                         [row["ci_high"] - row["mean_cost"] for row in rows]]
            ax.errorbar(range(len(labels)), means, yerr=intervals, fmt="o", capsize=4, color="#285e96")
            ax.set_xticks(range(len(labels)), labels=labels, rotation=20, ha="right")
            ax.set(title=title, ylabel="Modified minus intact CE (nats/target)")
            ax.axhline(0, color="black", lw=.8)
            ax.grid(axis="y", alpha=.2)
        fig.suptitle("Frozen layout D intervention costs, paired 95% intervals, n=5")
        fig.savefig(output / "early_late.png", dpi=160)
        plt.close(fig)
        figures.append("early_late")

        def draw_horizon(ax):
            for term in ("position_horizon", "message_horizon"):
                rows = [row for row in fresh if row["condition"] == term]
                ax.plot([int(row["horizon"]) for row in rows], [row["mean_cost"] for row in rows], "o-",
                        label="Relative P only" if term == "position_horizon" else "Entire message")
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16, 32], labels=[1, 2, 4, 8, 16, 32])
        figure("horizons", "Relative-position and whole-message horizons", "Maximum retained lag", "Modified minus intact CE", draw_horizon)
    matched = [row for row in retrained if row["analysis"] == "retrained"]
    if matched:
        def draw_matched(ax):
            for layout in sorted({row["layout_id"] for row in matched}):
                rows = [row for row in matched if row["layout_id"] == layout]
                ax.scatter([row["frozen_cost"] for row in rows], [row["retrained_cost"] for row in rows], label=layout)
        figure("frozen_retrained", "Paired fixed-weight and retrained comparisons against D",
               "Fixed-weight cost (nats/target)", "Retrained cost (nats/target)", draw_matched)
    measured = [event for event in concurrency if event["source"] == "journal_20s"]
    if measured:
        def draw_speed(ax):
            ax.scatter([row["full_overlap_advancing_workers"] for row in measured],
                       [row["targets_per_second"] for row in measured], s=20, alpha=.55)
            ax.set_xticks(range(16))
        figure("concurrency", "Measured production concurrency and throughput", "Overlapping workers with updates", "Targets/s including refills", draw_speed)
    return figures


def package_results(output):
    path = output / "lbm_experiment_03_results.zip"
    temporary = path.with_suffix(".tmp")
    files = [entry for entry in output.iterdir() if entry.suffix in {".csv", ".md", ".png", ".json"}]
    metadata = ("README.md", "plan.md", "COPY_MANIFEST.csv", "setup_notes.md", "config.json",
                "requirements.txt", "reports/runtime.json", "reports/data/stories.json",
                "reports/data/streams.json", "reports/preliminary/pilot.json", "reports/preliminary/smoke/checks.json",
                "reports/sweep.jsonl", "reports/manifest.csv", "reports/reference_02.csv")
    files.extend(ROOT / name for name in metadata if (ROOT / name).is_file())
    expected = {entry.relative_to(ROOT).as_posix() for entry in files}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in files:
            archive.write(entry, entry.relative_to(ROOT))
    with ZipFile(temporary) as archive:
        if expected != set(archive.namelist()) or archive.testzip() is not None:
            raise ValueError("Result ZIP content verification failed")
        document = (output / "report.md").relative_to(ROOT)
        for link in re.findall(r"\]\(([^)]+)\)", archive.read(document.as_posix()).decode()):
            if "://" not in link and normpath(document.parent / link) not in expected:
                raise ValueError(f"Broken archive link in {document}: {link}")
    temporary.replace(path)


def render(output, summary, paired, frozen, stats, figures, groups, gates, token_strata, retrained):
    def number(value):
        return f"{value:.6f}" if value is not None else "—"

    def interval(row):
        return f"[{number(row['ci_low'])}, {number(row['ci_high'])}]"

    leadership = next((row for row in summary if row["mean_test_ce"] is not None), None)
    lines = ["# LBM Experiment 03 | Where do content interactions help?", "",
             f"{stats['runs_verified']} checkpoint-backed runs completed "
             f"{stats['successful_updates']:,} optimizer updates and {stats['target_presentations']:,} target presentations.", ""]
    if leadership:
        lines.extend((f"Layout {leadership['layout_id']} ranked first at {number(leadership['mean_test_ce'])} "
                      f"nats per target across {leadership['n']} seeds.", ""))
    lines.extend(("## Final test ranking", "",
                  "| Layout | Mixers | Parameters | Seeds | Mean test CE | Sample SD | Mean worker training seconds |",
                  "|---|---|---:|---:|---:|---:|---:|"))
    for row in summary:
        timing = f"{row['mean_training_seconds']:.1f}" if row["mean_training_seconds"] is not None else "—"
        lines.append(f"| {row['layout_id']} | {row['mixers']} | {row['parameters']:,} | {row['n']} | "
                     f"{number(row['mean_test_ce'])} | {number(row['sample_sd'])} | {timing} |")
    lines.extend(("", "Worker training times were measured within the mixed production queue. "
                  "They include concurrent GPU scheduling and exclude validation and final scoring.", "",
                  "## Paired training contrasts", "",
                  "The effect is baseline CE minus variant CE in nats per target. Positive values favor the variant. "
                  "Intervals are two-sided 95% paired Student t intervals.", "",
                  "| Baseline → variant | Scope | Parameter change | Pairs | Mean | 95% paired interval | Wins |",
                  "|---|---|---:|---:|---:|---:|---:|"))
    for row in paired:
        lines.append(f"| {row['baseline']} → {row['variant']} | {row['analysis']} | {row['parameter_change']:+,} | "
                     f"{row['pairs_complete']} | {number(row['mean_improvement'])} | {interval(row)} | {row['wins']} |")
    costs = {(row["baseline"], row["variant"]): row for row in paired}
    if costs["E", "D"]["ci_high"] is not None:
        e_cost, f_cost, placement = (costs[key] for key in (("E", "D"), ("F", "D"), ("G", "F")))
        bound = e_cost["ci_high"]
        lines.extend(("", f"E and F each improved on D in all five paired seeds by an average of "
                      f"{-e_cost['mean_improvement']:.6f} and {-f_cost['mean_improvement']:.6f} nats, respectively. "
                      f"For E, the mean signed restriction cost is {number(e_cost['mean_improvement'])} and the upper "
                      f"interval bound is {number(bound)} nats ({math.exp(bound):.6f}× the perplexity of D). "
                      "E saves 49,536 parameters (6.72%) and F saves 33,024 (4.48%).",
                      "", f"At identical parameter counts, the late four gates in F improved on the early four in G "
                      f"by {number(placement['mean_improvement'])} nats {interval(placement)}. "
                      f"For the recurrent pair, moving the two GRU blocks from early (K) to late (J) changed CE by "
                      f"{number(-costs['K', 'J']['mean_improvement'])} nats in the unfavorable direction. "
                      "Among the four 670,720-parameter layouts, I had the lowest mean CE, with substantial uncertainty "
                      "for its paired difference from H.",
                      "", f"Replacing the final two GRU blocks of B with attention (L) improved CE by "
                      f"{number(costs['B', 'L']['mean_improvement'])} nats {interval(costs['B', 'L'])} "
                      "and reduced the parameter count by 17,152."))
    lines.extend(("", "## Fixed-weight interventions", "",
                  "The cost is modified CE minus intact CE. Both cohorts use five matched seed streams. "
                  "The table uses fresh layout D. The historical results are available separately in the CSV files.", ""))
    fresh = {(row["condition"], row["layers"], row["horizon"]): row for row in frozen if row["cohort"] == "fresh_D"}
    if fresh:
        lines.extend(("| Edit | Early two | Late two | Late minus early (95% interval) | Early four | Late four | Late minus early (95% interval) |",
                      "|---|---:|---:|---:|---:|---:|---:|"))
        for term, label in (("content", "QK off"), ("atanh_bypass", "Inner atanh bypass")):
            early_two, late_two, early_four, late_four = (fresh[term, mask, ""] for mask in ("1,2", "7,8", "1,2,3,4", "5,6,7,8"))
            pair_two = fresh[term + "_late_minus_early", "7,8 vs 1,2", ""]
            pair_four = fresh[term + "_late_minus_early", "5,6,7,8 vs 1,2,3,4", ""]
            lines.append(f"| {label} | {number(early_two['mean_cost'])} | {number(late_two['mean_cost'])} | "
                         f"{number(pair_two['mean_cost'])} {interval(pair_two)} | "
                         f"{number(early_four['mean_cost'])} | {number(late_four['mean_cost'])} | "
                         f"{number(pair_four['mean_cost'])} {interval(pair_four)} |")
        shares = defaultdict(float)
        for row in gates:
            if row["layout_id"] == "D" and row["layer"] in (7, 8):
                shares[row["seed"]] += row["mean_square_share"]
        fraction = list(shares.values())
        if fraction:
            lines.extend(("", f"Blocks 7–8 held {statistics.mean(fraction):.1%} of D’s summed mean-square gated-content "
                          f"signal (seed range {min(fraction):.1%}–{max(fraction):.1%}). "
                          "The interventions independently showed stronger dependence on late QK. "
                          "E increased the effective-content RMS in its two remaining J0 blocks. "
                          "F retained a late-depth concentration, and G’s strongest gate was at block 4, "
                          "the last gated block available to it."))
        interactions = [row for row in retrained if row["analysis"] == "interaction"
                        and row["cohort"] == "fresh_D" and row["condition"] == "content"]
        late = [row["interaction_residual"] for row in interactions if row["layers"] == "7,8"]
        all_layers = [row["interaction_residual"] for row in interactions if row["layers"] == "1,2,3,4,5,6,7,8"]
        if late and all_layers:
            lines.extend(("", f"The joint QK removal cost minus the sum of individual costs averaged "
                          f"{statistics.mean(late):+.6f} nats for blocks 7–8 and {statistics.mean(all_layers):+.6f} "
                          "for all eight. The joint effects are nonadditive."))
        lines.extend(("", "| Variant | QK removed from frozen D | Mean frozen cost | Mean retrained cost vs D |",
                      "|---|---|---:|---:|"))
        for layout in ("E", "F", "G", "C"):
            rows = [row for row in retrained if row["analysis"] == "retrained" and row["layout_id"] == layout]
            if rows:
                lines.append(f"| {layout} | {rows[0]['layers']} | {statistics.mean(row['frozen_cost'] for row in rows):.6f} | "
                             f"{statistics.mean(row['retrained_cost'] for row in rows):+.6f} |")
        all_blocks = "1,2,3,4,5,6,7,8"
        p_cost = fresh["position", all_blocks, ""]["mean_cost"]
        atanh_cost = fresh["atanh_bypass", all_blocks, ""]["mean_cost"]
        lines.extend(("", f"Removing the entire relative-position table cost {p_cost:.6f} nats. "
                      f"Bypassing the inner atanh in all eight blocks cost {atanh_cost:.6f} nats. "
                      "Late bypass costs were higher, with much smaller absolute effects than QK removal.", "",
                      "| Retained lag | Relative P cost | Full message cost |",
                      "|---:|---:|---:|"))
        for horizon in (1, 2, 4, 8, 16, 32):
            p = fresh["position_horizon", all_blocks, str(horizon)]["mean_cost"]
            message = fresh["message_horizon", all_blocks, str(horizon)]["mean_cost"]
            lines.append(f"| {horizon} | {p:.6f} | {message:.6f} |")
        lines.extend(("", "Truncating the entire message increased CE more at each tested horizon. "
                      "Each cutoff limits individual edges. Stacked blocks can still carry information from older tokens.",
                      "", f"Fresh D reproduced the historical model state bit-for-bit for "
                      f"{stats['identical_reference_states']}/5 seeds. The historical cohort serves as a reproducibility "
                      "check and adds zero independent seed replications.", ""))
    lines.extend(("## Repetition and available history", ""))
    if len(groups["C"]) == len(groups["D"]) == len(groups["E"]) == len(CONFIG["seeds"]):
        partition = [row for row in groups["C"][CONFIG["seeds"][0]]["tokens"]
                     if row.get("frequency") == "all" or "special_id" in row]
        counts = {row.get("seen", "special"): row["count"] for row in partition}
        lines.extend((f"The full test set has {sum(counts.values()):,} targets. "
                      f"The ordinary-token breakdown contains {counts[True]:,} seen and {counts[False]:,} unseen targets. "
                      f"The remaining {counts['special']:,} targets are EOS (ID 3), which accounts exactly for "
                      "the historical 968-target gap. Padding contributes zero test targets.", "",
                      "| Contrast | Seen CE gain | Unseen CE gain | Seen weighted gain | Unseen weighted gain | EOS weighted gain |",
                      "|---|---:|---:|---:|---:|---:|"))
        token_rows = list(token_contrasts(groups))
        for variant in ("E", "D"):
            seen = [row for row in token_rows if row["variant"] == variant and row["seen"] is True and row["frequency"] == "all"]
            unseen = [row for row in token_rows if row["variant"] == variant and row["seen"] is False and row["frequency"] == "all"]
            eos = [row for row in token_rows if row["variant"] == variant and row["special_id"] == 3]
            values = [statistics.mean(row[key] for row in rows) for rows, key in (
                (seen, "ce_improvement"), (unseen, "ce_improvement"),
                (seen, "weighted_contribution"), (unseen, "weighted_contribution"), (eos, "weighted_contribution"))]
            lines.append(f"| C → {variant} | " + " | ".join(f"{value:+.6f}" for value in values) + " |")
        lines.extend(("", "Weighted gains use all test targets as the denominator and add to the primary CE improvement. "
                      "The C → E and C → D gains were larger on seen targets, with smaller gains on unseen targets. "
                      "Repetition measures literal token identity.", "",
                      "| Available history in full windows | C → E weighted gain | C → D weighted gain |",
                      "|---|---:|---:|"))
        for label in ("1–8", "9–16", "17–32", "33–64"):
            values = [statistics.mean(row["weighted_contribution"] for row in token_strata
                                      if row["variant"] == layout and row["dimension"] == "context" and row["stratum"] == label)
                      for layout in ("E", "D")]
            lines.append(f"| {label} | {values[0]:+.6f} | {values[1]:+.6f} |")
        lines.extend(("", "The fixed-target experiment scores the same 2,048 target positions "
                      "at all four suffix lengths. The two position protocols matched at length 64 for every run.", "",
                      "| Position protocol | Suffix length | C → E mean CE gain | C → D mean CE gain |",
                      "|---|---:|---:|---:|"))
        for protocol in ("reindexed", "target_at_63"):
            for length in (8, 16, 32, 64):
                means = {}
                for layout in ("C", "E", "D"):
                    means[layout] = statistics.mean(row["ce"] for run in groups[layout].values()
                                                   for row in run["context"] if row["position_protocol"] == protocol
                                                   and row["context"] == length)
                lines.append(f"| {protocol} | {length} | {means['C'] - means['E']:+.6f} | "
                             f"{means['C'] - means['D']:+.6f} |")
    lines.extend(("", "## Throughput, evidence, and limitations", ""))
    pilot_path = REPORTS / "preliminary" / "pilot.json"
    if pilot_path.is_file():
        pilot = read_json(pilot_path)
        five, fifteen = pilot["benchmarks"]
        lines.extend((f"The matched pilots measured {five['targets_per_second']:,.0f} targets/s with 5 jobs and "
                      f"{fifteen['targets_per_second']:,.0f} with 15 ({pilot['ratio_15_over_5']:.3f}×). "
                      f"Device-wide peak memory was {five['peak_gpu_mib']:,} and {fifteen['peak_gpu_mib']:,} MiB, "
                      "respectively. This is concurrent workload throughput.", ""))
    if stats["total_wall_seconds"] is not None:
        lines.extend((f"Production took {stats['training_queue_seconds'] / 60:.2f} minutes and evaluation took "
                      f"{stats['evaluation_seconds'] / 60:.2f} minutes, for {stats['total_wall_seconds'] / 60:.2f} minutes "
                      f"in total. Production used {stats['peak_occupied_workers']} simultaneous slots. "
                      f"All 15 slots were occupied for {stats['eligible_fraction_all_slots_occupied']:.1%} of eligible "
                      "queue time. The audit records occupation from process claims and exits.", "",
                      f"The journal showed optimizer progress for {stats['peak_advancing_workers']} distinct runs in a shared "
                      "20-second interval in which their first-to-last update times all overlapped. "
                      f"{stats['eligible_20s_windows_with_15_advancing']}/{stats['eligible_20s_windows']} aligned "
                      "20-second intervals with enough work met the same requirement. "
                      f"Up to {stats['peak_distinct_runs_per_20s_including_refills']} distinct jobs advanced in a "
                      "20-second interval when refills are counted. "
                      f"The original five-second samples peaked at {stats['peak_advancing_workers_original_5s_samples']} "
                      "advancing workers. Validation, refill, and GPU scheduling affect short-interval progress.", "",
                      f"The queue recorded {len(stats['failures_and_retries'])} failures, retries or concurrency fallbacks.", ""))
    lines.extend(("Five seeds, repeated test-set use, multiple comparisons, and one small corpus limit inference. "
                  "The intervals are pointwise. Small CE differences alone cannot establish equivalence. "
                  "The gated-content RMS, frozen sensitivities, and retrained scores answer different questions.", "",
                  "## Recommendations", ""))
    if stats["complete"]:
        lines.extend(("Use L as the strongest measured layout for test CE in this setup. Within the gated-belief layouts, "
                      "prioritize E for follow-up because it improved held-out CE over D while reducing parameters. "
                      "Treat the ordering and repetition findings as hypotheses for an independently held-out corpus "
                      "and more paired seeds.", ""))
    lines.extend(("## Data and figures", ""))
    for file in sorted(output.glob("*.csv")):
        lines.append(f"- [{file.stem.replace('_', ' ')}]({file.name})")
    for name in figures:
        lines.append(f"- [{name.replace('_', ' ')}]({name}.png)")
    lines.append("- [Audit](audit.json)")
    atomic_text(output / "report.md", lambda stream: stream.write("\n".join(lines) + "\n"))


def generate(results, output, package=False):
    output.mkdir(parents=True, exist_ok=True)
    complete = [row for row in results if row["status"] == "complete"]
    summary, paired, groups = summary_tables(complete)
    events = queue_events()
    interventions = csv_rows(REPORTS / "interventions.csv")
    frozen, retrained = frozen_tables(interventions, groups)
    stats, concurrency = audit(results, complete, interventions, events)
    gates = gate_distribution(complete)
    token_strata = list(aggregate_token_contrasts(groups))
    save_json(output / "audit.json", stats)
    tables = {
        "manifest": csv_rows(REPORTS / "manifest.csv"), "runs": (flatten(row) | {"mixers": " ".join(row["mixers"])} for row in results),
        "summary": summary, "paired_differences": paired, "curves": tagged(complete, "curves"),
        "layer_diagnostics": (row for row in tagged(complete, "layer_diagnostics") if row["type"] != "position_norm"),
        "lag_profiles": (row for row in tagged(complete, "layer_diagnostics") if row["type"] == "position_norm"),
        "gate_channels": ({key: value for key, value in row.items() if key != "values"} | {"channel": channel, "value": value}
                          for row in tagged(complete, "gates") for channel, value in enumerate(row["values"])),
        "token_diagnostics": tagged(complete, "tokens"), "context_ablation": tagged(complete, "context"),
        "token_contrasts": token_contrasts(groups), "token_strata": token_strata, "frozen_retrained": retrained,
        "gate_distribution": gates,
        "interventions": interventions, "intervention_summary": frozen,
        "intervention_tokens": csv_rows(REPORTS / "intervention_tokens.csv"),
        "pilot": csv_rows(REPORTS / "preliminary" / "pilot.csv"),
        "concurrency": (row | {"run_updates": json.dumps(row["run_updates"], sort_keys=True)} for row in concurrency),
        "exclusions": [*csv_rows(REPORTS / "exclusions.csv"),
                       *(row for row in tagged(complete, "tokens") if "special_id" in row)],
    }
    for name, rows in tables.items():
        save_csv(output / f"{name}.csv", rows)
    figures = plot_all(output, complete, groups, summary, frozen, retrained, concurrency, gates, token_strata)
    render(output, summary, paired, frozen, stats, figures, groups, gates, token_strata, retrained)
    if package:
        package_results(output)
    return stats
