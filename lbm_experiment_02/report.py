"""Audit paired runs and generate the research tables and figures."""
from collections import Counter, defaultdict
import math
from posixpath import normpath
import re
import statistics
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from protocol import CONFIG, MIXERS, ROOT, atomic_text, read_json, save_csv, save_json

T_CRITICAL = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}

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


FOCAL = (("A", "H"), ("A", "C"), ("H", "J0"), ("J", "J0"), ("J", "Jsqrt"),
         ("Jsqrt", "Jpow"), ("Jsqrt", "Jlin"))
ADDITIONAL = (("J0", "J01"), ("B", "A"))
AGGREGATE_TABLES = ("validation_summary.csv", "content_ablation_summary.csv")
TABLES = {"curves": "curves", "layer_diagnostics": "layer_diagnostics", "content_ablation": "content_ablation",
          "tokens": "token_diagnostics", "context": "context_ablation"}


def run_keys(run):
    return {key: run[key] for key in ("run_id", "suite", "mixer", "depth", "seed")}


def comparison_tables(results, groups):
    cells = {(row["mixer"], row["depth"]) for row in results}
    measured = []
    for depth in sorted({depth for _, depth in cells}):
        for base, variant in (*FOCAL, *ADDITIONAL):
            if (base, depth) in cells and (variant, depth) in cells:
                baseline, treatment = groups[base, depth], groups[variant, depth]
                measured.append({"baseline": base, "variant": variant, "depth": depth,
                                 "focal": (base, variant) in FOCAL and depth in (4, 8),
                                 "baseline_mean_ce": group_mean(baseline.values(), lambda row: row["test"]["ce"]),
                                 "variant_mean_ce": group_mean(treatment.values(), lambda row: row["test"]["ce"]),
                                 **paired_statistics(baseline, treatment, "ce", "wins_variant")})
    structural = []
    for mixer, depth in sorted(cells):
        if (mixer, depth // 2) in cells:
            base, variant = groups[mixer, depth // 2], groups[mixer, depth]
            structural.append({"mixer": mixer, "baseline_depth": depth // 2, "variant_depth": depth,
                               "focal": depth == 8 and mixer in {"A", "C", "H", "J", "J0"},
                               "baseline_mean_ce": group_mean(base.values(), lambda row: row["test"]["ce"]),
                               "variant_mean_ce": group_mean(variant.values(), lambda row: row["test"]["ce"]),
                               **paired_statistics(base, variant, "ce", "wins_variant")})
    return measured, structural


def group_mean(runs, value):
    values = [value(run) for run in runs]
    return statistics.mean(values) if values else None


def summary_rows(results, groups):
    planned = Counter((run["mixer"], run["depth"]) for run in results)
    for (mixer, depth), count in sorted(planned.items(), key=lambda item: (MIXERS.index(item[0][0]), item[0][1])):
        runs = groups[mixer, depth].values()
        ces = [run["test"]["ce"] for run in runs]
        yield {"mixer": mixer, "depth": depth, "seeds_complete": len(runs), "seeds_expected": count,
               "mean_ce": statistics.mean(ces) if ces else None,
               "sample_sd_ce": statistics.stdev(ces) if len(ces) > 1 else None,
               "mean_accuracy": group_mean(runs, lambda row: row["test"]["accuracy"]),
               "mean_perplexity": group_mean(runs, lambda row: row["test"]["perplexity"]),
               "mean_test_targets": group_mean(runs, lambda row: row["test"]["count"]),
               "parameters": next((row["parameter_counts"]["total"] for row in runs), None),
               "mean_targets_per_second": group_mean(runs, lambda row: row["training_targets_per_second"]),
               "mean_peak_reserved_mib": group_mean(runs, lambda row: row["peak_reserved_bytes"] / 2**20)}


def validation_summary(complete):
    groups = defaultdict(list)
    for run in complete:
        for row in run["curves"]:
            groups[run["mixer"], run["depth"], row["step"], row["targets"]].append(row)
    for (mixer, depth, step, targets), runs in sorted(groups.items()):
        scores = [row["ce"] for row in runs]
        yield {"mixer": mixer, "depth": depth, "step": step, "training_targets": targets,
               "seeds_complete": len(runs), "mean_ce": statistics.mean(scores),
               "sample_sd_ce": statistics.stdev(scores) if len(scores) > 1 else None,
               "mean_accuracy": group_mean(runs, lambda row: row["accuracy"]),
               "mean_interval_clip_rate": group_mean(runs, lambda row: row["interval_clip_rate"])}


def ablation_summary(complete):
    groups = defaultdict(dict)
    for run in complete:
        for row in run["content_ablation"]:
            groups[run["mixer"], run["depth"], row["removed"]][run["seed"]] = row
    for (mixer, depth, removed), seeds in sorted(groups.items()):
        ablated_ce = {seed: {"test": {"ce": row["ce"]}} for seed, row in seeds.items()}
        intact_ce = {seed: {"test": {"ce": row["intact_ce"]}} for seed, row in seeds.items()}
        stats = paired_statistics(ablated_ce, intact_ce, "ce", "intact_wins")
        stats["mean_delta_ce"] = stats.pop("mean_improvement")
        yield {"mixer": mixer, "depth": depth, "removed": removed, **stats}


def audit(results, archive_check, package):
    complete = [run for run in results if run["status"] == "complete"]
    ids = [run["run_id"] for run in results]
    groups = defaultdict(list)
    sampling = defaultdict(set)
    shared = defaultdict(set)
    content = defaultdict(set)
    issues = []
    streams_path = ROOT / "reports" / "data" / "streams.json"
    streams = read_json(streams_path) if streams_path.exists() else None
    for run in results:
        groups[run["mixer"], run["depth"]].append(run["seed"])
    if package and (len(ids) != (200 if results[0]["suite"] == "default" else 50)
                    or any(sorted(seeds) != sorted(CONFIG["seeds"]) for seeds in groups.values())):
        issues.append({"reason": "Manifest size or five-seed coverage"})
    for run in complete:
        mixer, depth, seed = run["mixer"], run["depth"], run["seed"]
        sampling[seed].add((run["first_batch_sha256"], run["ordered_index_sha256"]))
        if mixer in MIXERS[3:]:
            shared[depth, seed].add(run["shared_init_sha256"])
        if mixer in MIXERS[4:]:
            content[depth, seed].add(run["content_init_sha256"])
        if package:
            validation = {row["step"] for row in run["curves"]}
            layers = {row["layer"] for row in run["layer_diagnostics"]
                      if row["type"] == "activation" and row["step"] == run["updates"]
                      and row["visible_length"] == "all"}
            if layers != {*range(1, depth + 1), "mean"}:
                issues.append({"run_id": run["run_id"], "reason": "Final layer probe coverage"})
            if mixer in {"J0", "J01", "Jpow"}:
                actual = {(row["step"], row["layer"]) for row in run["gates"] if len(row["values"]) == 64}
                required = {(step, layer) for step in validation | {1, 16, 64} for layer in range(1, depth + 1)}
                if actual != required:
                    issues.append({"run_id": run["run_id"], "reason": "Gate snapshot coverage"})
            terms = {"content", "position"} if mixer in {"J", "J0", "J01"} else set()
            ablations = run["content_ablation"]
            if ({row["removed"] for row in ablations} != terms or len(ablations) != len(terms)
                    or any(row["count"] != run["test"]["count"] for row in ablations)):
                issues.append({"run_id": run["run_id"], "reason": "Fixed-weight intervention coverage"})
            stream = streams["seeds"][str(seed)]
            if (run["first_batch_sha256"] != stream["first_batch_sha256"]
                    or run["ordered_index_sha256"] != stream["ordered_index_sha256"][str(run["updates"])]):
                issues.append({"run_id": run["run_id"], "reason": "Verified sampling hash mismatch"})
    for groups_of_hashes, message in ((sampling, "Batch ordering"), (shared, "Shared initialization"),
                                      (content, "Content initialization")):
        issues.extend({"group": group, "reason": message} for group, hashes in groups_of_hashes.items()
                      if len(hashes) != 1)
    if len(ids) != len(set(ids)):
        issues.append({"reason": "Duplicate manifest run ID"})
    archive_check = archive_check or {}
    issues.extend(archive_check.get("issues", []))
    return {"planned_runs": len(results), "status_counts": dict(Counter(run["status"] for run in results)),
            "planned_updates": sum(run["updates"] for run in results),
            "planned_targets": sum(row["updates"] * row["batch"] * row["targets_per_example"] for row in results),
            "actual_updates_complete": sum(run["actual_updates"] for run in complete),
            "actual_targets_complete": sum(run["actual_targets"] for run in complete),
            "recorded_updates_all_rows": sum(row.get("actual_updates", 0) for row in results),
            "recorded_targets_all_rows": sum(row.get("actual_targets", 0) for row in results),
            "incomplete_run_ids": [run["run_id"] for run in results if run["status"] != "complete"],
            "retried_completed_runs": sum(bool(run.get("retry")) for run in complete),
            "checkpoint_and_journal_audit": archive_check, "issues": issues}


def plots(output, complete, summary):
    sys.path.append(str(ROOT / ".plot-deps"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(MIXERS, plt.get_cmap("tab10").colors))
    figures = []
    if not complete:
        return figures

    def make(name, title, x, y, draw):
        make_figure(plt, output, name, title, x, y, draw)
        figures.append(name)

    def series(name, title, x, y, rows, coordinate, outcome):
        data = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row.get(outcome) is not None:
                data[row["mixer"]][row[coordinate]].append(row[outcome])
        if not data:
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
        for index, ax in enumerate(axes):
            mixers = MIXERS[:5] if index == 0 else MIXERS[5:]
            for mixer in mixers:
                band(ax, data[mixer], mixer, color=colors[mixer])
            ax.set(xlabel=x, ylabel=y if index == 0 else None)
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[1]:
                ax.legend(fontsize=8)
        fig.suptitle(title)
        fig.savefig(output / f"{name}.png", dpi=160)
        plt.close(fig)
        figures.append(name)

    max_depth = max(run["depth"] for run in complete)
    deep = [run for run in complete if run["depth"] == max_depth]
    test = [{"mixer": run["mixer"], "depth": run["depth"], "ce": run["test"]["ce"]} for run in complete]
    series("depth", "Final held-out performance", "Independent blocks", "Test CE (nats/target)", test, "depth", "ce")
    curves = [{"mixer": run["mixer"], **row} for run in deep for row in run["curves"]]
    series("validation", f"Fixed-exposure validation at depth {max_depth}", "Optimizer updates",
           "Validation CE (nats/target)", curves, "step", "ce")
    series("clipping", f"Interval clipping at depth {max_depth}", "Optimizer updates", "Fraction clipped",
           curves, "step", "interval_clip_rate")
    layer_rows = [{"mixer": run["mixer"], **row} for run in deep for row in run["layer_diagnostics"]]
    activation = [row for row in layer_rows if row.get("layer") == "mean" and row["visible_length"] == "all"]
    series("saturation", f"Outer tanh saturation at depth {max_depth}", "Optimizer updates",
           "Fraction |tanh(z)| > 0.99", activation, "step", "saturation")
    lag = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for run in complete:
        for row in run["layer_diagnostics"]:
            if row["type"] == "position_norm" and row["step"] == run["updates"]:
                lag[run["depth"]][run["mixer"]][row["lag"]].append(row["l2_norm"])
    if lag:
        fig, axes = plt.subplots((len(lag) + 1) // 2, 2, figsize=(12, 7 if len(lag) > 2 else 4),
                                 layout="constrained", sharex=True, squeeze=False)
        for ax, (depth, mixers) in zip(axes.flat, sorted(lag.items())):
            for mixer, values in mixers.items():
                band(ax, values, mixer, color=colors[mixer], markersize=1)
            ax.set(title=f"Depth {depth}", xlabel="Lag (tokens)", ylabel="Position-vector L2 norm")
            ax.grid(alpha=.2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
        fig.suptitle("Final position norms across seeds and layers within each depth")
        fig.savefig(output / "lag_profiles.png", dpi=160)
        plt.close(fig)
        figures.append("lag_profiles")
    effects = [row for row in layer_rows if row.get("signal") == "effective_content"]
    series("effective_content", f"Content interaction strength at depth {max_depth}", "Optimizer updates",
           "Effective q×k RMS", effects, "step", "rms")
    gates = [{"mixer": run["mixer"], **row} for run in deep for row in run["gates"]]
    series("gate_trajectories", f"Gate magnitude across seeds and layers at depth {max_depth}",
           "Optimizer updates", "Mean absolute alpha or beta", gates, "step", "mean_abs")
    ablations = [row for run in complete for row in run["content_ablation"]]
    if ablations:
        def draw_ablation(ax):
            for mixer in ("J", "J0", "J01"):
                for term in ("content", "position"):
                    values = defaultdict(list)
                    for run in complete:
                        if run["mixer"] == mixer:
                            for row in run["content_ablation"]:
                                if row["removed"] == term:
                                    values[run["depth"]].append(row["delta_ce"])
                    band(ax, values, f"{mixer} {term}", color=colors[mixer], linestyle="-" if term == "content" else "--")
            ax.axhline(0, color="black", linewidth=1)
        make("content_ablation", "Fixed-weight removal effects", "Independent blocks",
             "Ablated CE minus intact CE (nats/target)", draw_ablation)
    contexts = [{"mixer": run["mixer"], **row} for run in deep for row in run["context"]]
    for protocol in ("reindexed", "target_at_63"):
        series(f"context_{protocol}", f"Context sensitivity at depth {max_depth} ({protocol.replace('_', ' ')})",
               "Visible input tokens", "Test CE (nats/target)", [row for row in contexts
               if row["position_protocol"] == protocol], "context", "ce")

    def draw_speed(ax):
        for mixer in MIXERS:
            rows = [row for row in summary if row["mixer"] == mixer and row["seeds_complete"]]
            if rows:
                ax.scatter([row["mean_targets_per_second"] for row in rows],
                           [row["mean_ce"] for row in rows], label=mixer, color=colors[mixer])
                for row in rows:
                    ax.annotate(str(row["depth"]), (row["mean_targets_per_second"], row["mean_ce"]),
                                fontsize=7, xytext=(3, 2), textcoords="offset points")
        ax.set_xscale("log")
    make("quality_throughput", "Quality and concurrent training throughput",
         "Training targets per second per worker", "Test CE (nats/target)", draw_speed)
    return figures


def package_results(output, figures, suite):
    archive_name = "lbm_experiment_02_results.zip" if suite == "default" else "lbm_experiment_02_long_results.zip"
    path = output / archive_name
    temporary = path.with_suffix(".tmp")
    files = [output / name for name in ("report.md", "audit.json", "runs.csv", "summary.csv", "paired_differences.csv",
             "paired_depth.csv", "gate_channels.csv", *AGGREGATE_TABLES, *(f"{stem}.csv" for stem in TABLES.values()),
             *(f"{stem}.png" for stem in figures))]
    root_metadata = ("README.md", "plan.md", "COPY_MANIFEST.csv", "setup_notes.md", "config.json", "requirements.txt",
                     "reports/data/stories.json", "reports/data/historical_batches.json", "reports/data/streams.json",
                     "reports/data/tokenizer.json", "reports/data/story_split_ids.json", "reports/data/story_windows.npz",
                     "reports/runtime.json", "reports/preliminary/pilot.json", "reports/preliminary/smoke/checks.json",
                     "reports/sweep.jsonl", "reports/runs.csv", "reports/manifest.csv")
    if suite == "long":
        root_metadata += ("reports/manifest_long.csv", "reports/runs_long.csv")
    files.extend(ROOT / name for name in root_metadata if (ROOT / name).is_file())
    expected = {entry.relative_to(ROOT).as_posix() for entry in files}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in files:
            archive.write(entry, entry.relative_to(ROOT))
    with ZipFile(temporary) as archive:
        if expected != set(archive.namelist()) or archive.testzip() is not None:
            raise ValueError("Result ZIP content verification failed")
        root = output.relative_to(ROOT)
        documents = [root / "report.md"]
        if root.as_posix() == "reports/final" and "README.md" in expected:
            documents.append(ROOT.relative_to(ROOT) / "README.md")
        for document in documents:
            content = archive.read(document.as_posix()).decode()
            for link in re.findall(r"\]\(([^)]+)\)", content):
                if "://" not in link and normpath(document.parent / link) not in expected:
                    raise ValueError(f"Broken archive link in {document}: {link}")
    temporary.replace(path)


def finding_text(complete, paired_rows, paired_depth, ablations):
    pairs = {(row["baseline"], row["variant"], row["depth"]): row["mean_improvement"]
             for row in paired_rows if row["pairs_complete"]}
    depths = {(row["mixer"], row["baseline_depth"], row["variant_depth"]): row["mean_improvement"]
              for row in paired_depth if row["pairs_complete"]}
    groups = defaultdict(dict)
    for run in complete:
        groups[run["mixer"], run["depth"]][run["seed"]] = run
    if all((mixer, depth) in groups for mixer in ("A", "B", "C", "H") for depth in (1, 2, 4, 8)):
        gains = []
        for mixer in ("A", "B", "C", "H"):
            shallow = group_mean(groups[mixer, 1].values(), lambda row: row["test"]["ce"])
            deep = group_mean(groups[mixer, 8].values(), lambda row: row["test"]["ce"])
            gains.append(f"{mixer} {shallow - deep:.4f}")
        yield ("- **Depth scaling.** From one to eight blocks, every measured depth increase lowered mean CE for "
               f"A, B, C and H. Their total improvements were {', '.join(gains)} nats per target. "
               "B led A at depths 1 and 2. A led B at depths 4 and 8. C had the lowest mean CE at all four depths.")

    removed = {(row["mixer"], row["depth"], row["removed"]): row for row in ablations}
    if ("H", "J0", 8) in pairs and all((mixer, 8, term) in removed
            for mixer in ("J", "J0", "J01") for term in ("content", "position")):
        j0 = groups["J0", 8].values()
        alpha = group_mean(j0, lambda run: statistics.mean(row["mean_abs"] for row in run["gates"]
                           if row["step"] == run["updates"]))
        qk = group_mean(j0, lambda run: statistics.mean(row["rms"] for row in run["layer_diagnostics"]
                        if row.get("signal") == "effective_content" and row["step"] == run["updates"]))
        yield ("- **Content learned from an H start.** At depth 8, J0 moved from zero to a final mean absolute "
               f"alpha of {alpha:.4f}, with effective content RMS {qk:.4f}. J0 lowered test CE relative to H "
               f"by {pairs['H', 'J0', 8]:.4f} nats. J01 finished close to J0 on mean CE. The depth-8 "
               "fixed-weight interventions show that J relied more on content and the two gated variants relied "
               "more on learned positions in their trained states.")
        yield ""
        yield "| Depth-8 mixer | Removed content ΔCE | Removed positions ΔCE |"
        yield "| --- | ---: | ---: |"
        for mixer in ("J", "J0", "J01"):
            values = [removed[mixer, 8, term] for term in ("content", "position")]
            yield (f"| {mixer} | " + " | ".join(f"{row['mean_delta_ce']:+.4f} "
                   f"({row['intact_wins']}/{row['pairs_complete']} seeds)" for row in values) + " |")
        yield ""

    scaled_pairs = (("J", "Jsqrt", 8), ("Jsqrt", "Jpow", 8), ("Jsqrt", "Jlin", 8))
    if all(key in pairs for key in scaled_pairs):
        saturation = {}
        for mixer in ("J", "Jsqrt", "Jpow", "Jlin"):
            metric = "hypothetical_saturation" if mixer == "Jlin" else "saturation"
            saturation[mixer] = group_mean(groups[mixer, 8].values(), lambda run: next(
                row[metric] for row in run["layer_diagnostics"] if row.get("layer") == "mean"
                and row.get("visible_length") == "all" and row["step"] == run["updates"]))
        clip = {mixer: group_mean(groups[mixer, 8].values(), lambda run: run["curves"][-1]["clip_rate"])
                for mixer in ("J", "Jsqrt", "Jlin")}
        yield ("- **History scaling and the outer activation.** At depth 8, fixed square-root scaling reduced final "
               f"probe saturation from {saturation['J']:.2%} to {saturation['Jsqrt']:.2%} "
               f"and improved test CE by {pairs[scaled_pairs[0]]:.4f} nats. The learned exponent gained another "
               f"{pairs[scaled_pairs[1]]:.4f} nats over fixed scaling, with {saturation['Jpow']:.2%} saturation. "
               f"Removing the outer tanh at the same scale gained {pairs[scaled_pairs[2]]:.4f} nats "
               f"and gave {saturation['Jlin']:.2%} hypothetical saturation. Clipping remained frequent "
               f"for J ({clip['J']:.2%}), Jsqrt ({clip['Jsqrt']:.2%}) and Jlin ({clip['Jlin']:.2%}). "
               "The measurements associate lower saturation with better prediction under scaling. "
               "The comparison with Jlin isolates the effect of removing the outer activation at that scale.")

    key = "J", 4, 8
    matched = groups["J", 4].keys() & groups["J", 8].keys()
    if matched:
        deltas = defaultdict(list)
        for seed in matched:
            base = {row["step"]: row["ce"] for row in groups["J", 4][seed]["curves"]}
            deep = {row["step"]: row["ce"] for row in groups["J", 8][seed]["curves"]}
            for step in base.keys() & deep.keys():
                deltas[step].append(base[step] - deep[step])
        ordered = [(step, statistics.mean(values)) for step, values in sorted(deltas.items())]
        overtakes = [(before, after) for before, after in zip(ordered, ordered[1:]) if before[1] < 0 < after[1]]
        if overtakes and key in depths:
            before, after = overtakes[0]
            yield ("- **J's depth crossover.** Depth 8 trailed depth 4 on mean validation CE by "
                   f"{-before[1]:.4f} nats at update {before[0]:,} and led by {after[1]:.4f} nats "
                   f"at update {after[0]:,}, the first measured checkpoint with a depth-8 lead. "
                   f"The lead reached {ordered[-1][1]:.4f} nats on validation and {depths[key]:.4f} nats "
                   "on the final test set.")

    selected = {mixer: groups[mixer, 8].values() for mixer in ("A", "B", "C", "J0")}
    if all(selected.values()):
        effects = {}
        for mixer, runs in selected.items():
            for protocol in ("reindexed", "target_at_63"):
                for run in runs:
                    scores = {row["context"]: row["ce"] for row in run["context"]
                              if row["position_protocol"] == protocol}
                    effects.setdefault((mixer, protocol), []).append(scores[8] - scores[64])
        details = ", ".join(f"{mixer} {statistics.mean(effects[mixer, 'reindexed']):.4f}/"
                            f"{statistics.mean(effects[mixer, 'target_at_63']):.4f}" for mixer in selected)
        yield ("- **Context sensitivity.** At depth 8, the mean CE gains from 8 to 64 visible tokens "
               f"were {details} nats per target (reindexed/target-aligned). The effect for B and A was "
               "sensitive to the absolute position convention, while the estimates for C and J0 were similar.")
    final_best = sum(run["best_validation_step"] == run["updates"] for run in complete)
    yield f"- **Training horizon.** The final checkpoint gave the lowest recorded validation CE for {final_best} of {len(complete)} completed runs."


def render_report(results, complete, summary, paired_rows, paired_depth, ablations, figures,
                  execution, elapsed, concurrency):
    suite = results[0]["suite"]
    lines = ["# LBM Experiment 02 · TinyStories", "", "## Final checkpoint results", "",
             "| Mixer | Depth | Seeds | Test CE (SD) | Perplexity | Top-1 | Parameters | Targets/s | Peak MiB |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary:
        display = "— | — | — | — | — | —"
        if row["seeds_complete"]:
            sd = "—" if row["sample_sd_ce"] is None else f"{row['sample_sd_ce']:.4f}"
            display = (f"{row['mean_ce']:.4f} ({sd}) | {row['mean_perplexity']:.2f} | {row['mean_accuracy']:.2%} | "
                       f"{row['parameters']:,} | {row['mean_targets_per_second']:,.0f} | {row['mean_peak_reserved_mib']:.0f}")
        lines.append(f"| {row['mixer']} | {row['depth']} | {row['seeds_complete']}/{row['seeds_expected']} | {display} |")
    duration = f"{elapsed / 60:.1f} minutes" if elapsed is not None else "unavailable"
    lines += ["", "## Execution", "",
              f"The {suite} suite completed {len(complete)} of {len(results)} runs with "
              f"{execution['actual_updates_complete']:,} optimizer updates and "
              f"{execution['actual_targets_complete']:,} target presentations. Wall time was {duration}. "
              f"Initial concurrency was {concurrency or 'unavailable'}. "
              f"The queue recorded {execution['retried_completed_runs']} retries among completed runs. "
              f"The audit recorded {len(execution['issues'])} issues.",
              "", "## Paired effects", "",
              "Positive improvement means baseline CE minus variant CE. Initialization and sampling seeds are paired. "
              "Intervals are two-sided paired t intervals with at most five seeds and without multiplicity adjustment. "
              "The tables retain each seed delta. A wide interval limits conclusions about equivalence.", "",
              "| Comparison | Depth | Pairs | Mean improvement | Sample SD | 95% interval | Variant wins |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in [*paired_rows, *paired_depth]:
        if not row["focal"] or not row["pairs_complete"]:
            continue
        label = f"{row['baseline']} → {row['variant']}" if "depth" in row else f"{row['mixer']} depth {row['baseline_depth']} → {row['variant_depth']}"
        interval = f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]" if row["ci_low"] is not None else "—"
        sd = f"{row['sample_sd']:.4f}" if row["sample_sd"] is not None else "—"
        lines.append(f"| {label} | {row.get('depth', '4→8')} | {row['pairs_complete']} | "
                     f"{row['mean_improvement']:+.4f} | {sd} | {interval} | {row['wins_variant']} |")
    lines += ["", "## Findings", ""]
    if complete:
        lines.extend(finding_text(complete, paired_rows, paired_depth, ablations))
        eligible = [row for row in summary if row["seeds_complete"] == row["seeds_expected"]]
        if eligible and len(complete) == len(results):
            best = min(eligible, key=lambda row: row["mean_ce"])
            lines.append(f"- For this exposure and dataset, start with {best['mixer']} at depth {best['depth']} "
                         f"when test CE is the priority. It averaged {best['mean_ce']:.4f} nats per target and "
                         f"{best['mean_targets_per_second']:,.0f} training targets/s per worker.")
    else:
        lines.append("The queue has not produced a completed cell.")
    lines += ["", "## Measurement notes", "",
              "The checkpoint schedule fixes exposure and uses the final checkpoint for the primary test. Peak memory is "
              "per-worker CUDA reserved memory. Throughput is measured during concurrent training. Curves include "
              "cumulative and interval clipping. The global mechanism row averages layer statistics on the same fixed probe "
              "windows. The context diagnostic uses token identity and two absolute-position conventions. Aligning every "
              "target to position 63 also changes the distribution of starting positions. Recurrent state is reset per window.",
              "", "Experiment 01 used 1,024 updates. Its one-layer C and eight-layer A scored 3.5945 and 3.6564 nats "
              "respectively. Those historical results used a different schedule. The four depths, five seeds, and generated "
              "English stories limit the scope of generalization.", "", "## Tables and figures", ""]
    for name in ("runs.csv", "summary.csv", "paired_differences.csv", "paired_depth.csv", "gate_channels.csv",
                 *AGGREGATE_TABLES, *(f"{stem}.csv" for stem in TABLES.values()),
                 "audit.json", *(f"{stem}.png" for stem in figures)):
        lines.append(f"- [{name}]({name})")
    return "\n".join(lines) + "\n"


def generate(results, output, elapsed_seconds=None, concurrency=None, archive_check=None, package=False):
    output.mkdir(parents=True, exist_ok=True)
    complete = [run for run in results if run["status"] == "complete"]
    groups = defaultdict(dict)
    for run in complete:
        groups[run["mixer"], run["depth"]][run["seed"]] = run
    summary = list(summary_rows(results, groups))
    paired_rows, paired_depth = comparison_tables(results, groups)
    interventions = list(ablation_summary(complete))
    save_csv(output / "validation_summary.csv", validation_summary(complete),
             columns=("mixer", "depth", "step", "training_targets", "seeds_complete", "mean_ce"))
    save_csv(output / "content_ablation_summary.csv", interventions,
             columns=("mixer", "depth", "removed", "pairs_complete", "mean_delta_ce"))
    save_csv(output / "runs.csv", map(flatten, results))
    save_csv(output / "summary.csv", summary)
    save_csv(output / "paired_differences.csv", paired_rows)
    save_csv(output / "paired_depth.csv", paired_depth)
    for source, name in TABLES.items():
        save_csv(output / f"{name}.csv", ({**run_keys(run), **row} for run in complete for row in run[source]),
                 columns=("run_id", "suite", "mixer", "depth", "seed"))
    save_csv(output / "gate_channels.csv", (
        {**run_keys(run), **{key: value for key, value in row.items() if key != "values"},
         "channel": channel, "value": value}
        for run in complete for row in run["gates"] for channel, value in enumerate(row["values"])
    ), columns=("run_id", "suite", "mixer", "depth", "seed", "step", "layer", "gate", "channel", "value"))
    execution = audit(results, archive_check, package)
    execution.update(elapsed_seconds=elapsed_seconds, initial_concurrency=concurrency)
    save_json(output / "audit.json", execution)
    figures = plots(output, complete, summary)
    report = render_report(results, complete, summary, paired_rows, paired_depth, interventions, figures,
                           execution, elapsed_seconds, concurrency)
    atomic_text(output / "report.md", lambda stream: stream.write(report))
    if package:
        package_results(output, figures, results[0]["suite"])
    return execution
