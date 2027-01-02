"""Audit paired runs and generate the research tables and figures."""
from collections import Counter, defaultdict
import csv
import json
import math
from posixpath import normpath
import re
import statistics
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from protocol import CONFIG, REPORTS, ROOT, atomic_text, file_hash, read_json, save_csv, save_json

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
    expected_seeds = set(CONFIG["seeds"])
    identities = {(row["layout_id"], row["seed"]) for row in complete}
    expected = {(layout, seed) for layout in CONFIG["layouts"] for seed in expected_seeds}
    widths_ok = all(row["mixers"] == CONFIG["layouts"][row["layout_id"]] for row in complete)
    checkpoint_ok = [row["run_id"] for row in complete if (ROOT / row["weights"]).is_file()
                     and file_hash(ROOT / row["weights"]) == row["weights_sha256"]
                     and row["optimizer_counters"] == [row["actual_updates"]]]
    coverage_ok = all(row["test"]["count"] == 231715 and math.isfinite(row["test"]["ce"]) for row in complete)
    main = [row for row in interventions if row["cohort"] == "fresh_D"]
    settings = Counter(int(row["seed"]) for row in main if not row["condition"].endswith("_identity")
                       and row["condition"] != "integrity_repeat")
    state_hashes = defaultdict(set)
    for row in main:
        state_hashes[int(row["seed"])].add(row["frozen_state_sha256"])
    integrity = Counter(int(row["seed"]) for row in main if row["condition"] == "integrity_repeat"
                        and abs(float(row["delta_ce"])) <= 1e-7)
    evaluation_ok = (set(settings) == expected_seeds and set(integrity) == expected_seeds
                     and set(settings.values()) == {52} and set(integrity.values()) == {1}
                     and all(len(hashes) == 1 for hashes in state_hashes.values()))
    by_seed = defaultdict(set)
    for row in complete:
        by_seed[row["seed"]].add((row["data_version"], row["first_batch_sha256"], row["ordered_index_sha256"]))
    streams_ok = all(len(group) == 1 for group in by_seed.values())
    windows = [event for event in events if event["event"] == "concurrency"]
    eligible = [event for event in windows if event["eligible_jobs"] >= 15]
    sustained = [event for event in eligible if event["advancing_workers"] == 15]
    eligible_seconds = sum(event["interval_seconds"] for event in eligible)
    peak = max((event["advancing_workers"] for event in windows), default=0)
    updates = sum(row["actual_updates"] for row in complete)
    targets = sum(row["actual_targets"] for row in complete)
    finished = (identities == expected and len(complete) == len(expected) == len(checkpoint_ok)
                and updates == len(expected) * tasks["updates"] and targets == 503_316_480
                and widths_ok and streams_ok and coverage_ok and evaluation_ok and peak >= 15)
    return {"complete": finished, "statuses": dict(Counter(row["status"] for row in runs)),
            "runs_verified": len(checkpoint_ok), "missing_cells": sorted(expected - identities),
            "successful_updates": updates, "target_presentations": targets, "ordered_layouts_ok": widths_ok,
            "paired_streams_ok": streams_ok, "test_coverage_ok": coverage_ok, "fresh_frozen_grid_ok": evaluation_ok,
            "fresh_interventions_per_seed": dict(settings), "peak_advancing_workers": peak,
            "eligible_seconds_measured": eligible_seconds,
            "eligible_fraction_advancing_at_15": (sum(event["interval_seconds"] for event in sustained) / eligible_seconds
                                                   if eligible_seconds else None),
            "training_queue_seconds": sum(event["elapsed_seconds"] for event in events if event["event"] == "training_finished"),
            "failures_and_retries": [event for event in events
                                     if event["event"] in {"run_failed", "run_retry", "concurrency_fallback"}]}


def plot_all(output, complete, groups, summary, frozen, retrained, events):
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
        figure("layout_ce", "Final test cross-entropy with individual seeds", "Layout", "Test CE (nats/target)", draw_scores)

        def draw_curves(ax):
            for layout, group in groups.items():
                values = defaultdict(list)
                for run in group.values():
                    for row in run["curves"]:
                        values[row["step"]].append(row["ce"])
                band(ax, values, layout)
        figure("validation", "Validation curves by layout", "Successful updates", "Validation CE (nats/target)", draw_curves)

        def draw_context(ax):
            for layout, group in groups.items():
                values = defaultdict(list)
                for run in group.values():
                    for row in run["context"]:
                        if row["position_protocol"] == "reindexed":
                            values[row["context"]].append(row["ce"])
                if values:
                    ax.plot(sorted(values), [statistics.mean(values[n]) for n in sorted(values)], marker="o", label=layout)
        figure("context", "Fixed-target context suffixes with reindexed positions", "Context tokens", "Target CE (nats)", draw_context)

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
    if frozen:
        fresh = [row for row in frozen if row["cohort"] == "fresh_D"]
        def draw_depth(ax):
            for term in ("content", "atanh_bypass"):
                rows = [row for row in fresh if row["condition"] == term and "," in row["layers"]]
                ax.plot([row["layers"] for row in rows], [row["mean_cost"] for row in rows], "o-", label=term)
            ax.tick_params(axis="x", rotation=35)
        figure("early_late", "Fixed-weight intervention costs at different depths", "One-based blocks", "Modified minus intact CE", draw_depth)

        def draw_horizon(ax):
            for term in ("position_horizon", "message_horizon"):
                rows = [row for row in fresh if row["condition"] == term]
                ax.plot([int(row["horizon"]) for row in rows], [row["mean_cost"] for row in rows], "o-", label=term)
            ax.set_xscale("log", base=2)
        figure("horizons", "Relative-position and whole-message horizons", "Maximum retained lag", "Modified minus intact CE", draw_horizon)
    matched = [row for row in retrained if row["analysis"] == "retrained"]
    if matched:
        def draw_matched(ax):
            for layout in sorted({row["layout_id"] for row in matched}):
                rows = [row for row in matched if row["layout_id"] == layout]
                ax.scatter([row["frozen_cost"] for row in rows], [row["retrained_cost"] for row in rows], label=layout)
        figure("frozen_retrained", "Paired fixed-weight and retrained comparisons against D",
               "Fixed-weight cost (nats/target)", "Retrained cost (nats/target)", draw_matched)
    concurrency = [event for event in events if event["event"] == "concurrency"]
    if concurrency:
        def draw_speed(ax):
            ax.scatter([row["advancing_workers"] for row in concurrency],
                       [row["targets_per_second"] for row in concurrency], s=10, alpha=.35)
        figure("concurrency", "Measured production concurrency and throughput", "Advancing workers", "Targets/s", draw_speed)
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


def render(output, summary, paired, frozen, stats, figures):
    lines = ["# LBM Experiment 03 | Where do content interactions help?", "",
             f"{stats['runs_verified']} checkpoint-backed runs. {stats['successful_updates']:,} optimizer updates "
             f"and {stats['target_presentations']:,} target presentations.", "",
             "| Layout | Mixers | Parameters | Seeds | Mean test CE | SD |",
             "|---|---|---:|---:|---:|---:|"]

    def number(value):
        return f"{value:.6f}" if value is not None else "—"

    for row in summary:
        lines.append(f"| {row['layout_id']} | {row['mixers']} | {row['parameters']:,} | {row['n']} | "
                     f"{number(row['mean_test_ce'])} | {number(row['sample_sd'])} |")
    lines.extend(("", "## Paired training contrasts", "",
                  "Positive CE differences favor the variant, in nats per target.",
                  "", "| Baseline → variant | Pairs | Mean | 95% paired interval | Wins |",
                  "|---|---:|---:|---:|---:|"))
    for row in paired:
        lines.append(f"| {row['baseline']} → {row['variant']} | {row['pairs_complete']} | "
                     f"{number(row['mean_improvement'])} | [{number(row['ci_low'])}, {number(row['ci_high'])}] | {row['wins']} |")
    cost = next(row["ci_high"] for row in paired if (row["baseline"], row["variant"]) == ("E", "D"))
    if cost is not None:
        lines.extend(("", f"The upper paired interval bound for E → D is {cost:.6f} nats per target "
                      f"({math.exp(cost):.6f}× perplexity). Layout E saves 49,536 parameters relative to D."))
    lines.extend(("", "## Fixed-weight results", "",
                  "Positive intervention costs indicate higher CE after the edit. "
                  "The fresh D checkpoints and historical references are reported separately.", ""))
    for row in frozen:
        if row["cohort"] == "fresh_D" and "late_minus_early" in row["condition"]:
            lines.append(f"- {row['condition']}, layers {row['layers']}: {number(row['mean_cost'])} "
                         f"[{number(row['ci_low'])}, {number(row['ci_high'])}] nats per target.")
    lines.extend(("", "## Execution", "",
                  f"Peak observed simultaneous optimizer progress was {stats['peak_advancing_workers']} workers. "
                  f"Training queue wall time was {stats['training_queue_seconds'] / 3600:.2f} hours.",
                  "", "## Limits", "",
                  "Five paired seeds, repeated use of the same test set, multiple comparisons, and one small corpus "
                  "limit inference. A near-zero difference alone cannot establish equivalence. "
                  "The repetition split tracks literal token identity. Horizon edits apply to individual messages.",
                  "", "## Data and figures", ""))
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
    stats = audit(results, complete, interventions, events)
    save_json(output / "audit.json", stats)
    tables = {
        "manifest": csv_rows(REPORTS / "manifest.csv"), "runs": (flatten(row) | {"mixers": " ".join(row["mixers"])} for row in results),
        "summary": summary, "paired_differences": paired, "curves": tagged(complete, "curves"),
        "layer_diagnostics": (row for row in tagged(complete, "layer_diagnostics") if row["type"] != "position_norm"),
        "lag_profiles": (row for row in tagged(complete, "layer_diagnostics") if row["type"] == "position_norm"),
        "gate_channels": ({key: value for key, value in row.items() if key != "values"} | {"channel": channel, "value": value}
                          for row in tagged(complete, "gates") for channel, value in enumerate(row["values"])),
        "token_diagnostics": tagged(complete, "tokens"), "context_ablation": tagged(complete, "context"),
        "token_contrasts": token_contrasts(groups), "frozen_retrained": retrained,
        "interventions": interventions, "intervention_summary": frozen,
        "intervention_tokens": csv_rows(REPORTS / "intervention_tokens.csv"),
        "pilot": csv_rows(REPORTS / "preliminary" / "pilot.csv"),
        "concurrency": (event for event in events if event["event"] == "concurrency"),
        "exclusions": [*csv_rows(REPORTS / "exclusions.csv"),
                       *(row for row in tagged(complete, "tokens") if "special_id" in row)],
    }
    for name, rows in tables.items():
        save_csv(output / f"{name}.csv", rows)
    figures = plot_all(output, complete, groups, summary, frozen, retrained, events)
    render(output, summary, paired, frozen, stats, figures)
    if package:
        package_results(output)
    return stats
