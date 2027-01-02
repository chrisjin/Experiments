"""Audit paired runs and generate the research tables and figures."""
from collections import Counter, defaultdict
import math
import statistics
import sys

import numpy as np

from protocol import CONFIG, ROOT, atomic_text, save_csv, save_json

T_CRITICAL = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
LABELS = {"noise": "Two-stage noisy evidence", "shakespeare": "Tiny Shakespeare", "stories": "TinyStories"}
KEYS = ("dataset", "tier", "depth", "mixer")
METRIC = {"noise": "excess_mse", "shakespeare": "ce", "stories": "ce"}


def complete_rows(results):
    return [(run, {key: run[key] for key in ("run_id", "stage", *KEYS, "seed")})
            for run in results if run["status"] == "complete"]


def summarize(complete, planned):
    grouped = defaultdict(list)
    for run, _ in complete:
        grouped[tuple(run[key] for key in KEYS)].append(run)
    rows = []
    for key in sorted({tuple(run[field] for field in KEYS) for run in planned}):
        runs = grouped[key]
        metric = METRIC[key[0]]
        values = [result["test"][metric] for result in runs]
        rates = [result["training_targets_per_second"] for result in runs]
        rows.append({**dict(zip(KEYS, key)), "metric": metric, "seeds_complete": len(values),
                     "seeds_expected": 5, "mean": statistics.mean(values) if values else None,
                     "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                     "mean_training_targets_per_second": statistics.mean(rates) if rates else None})
    return rows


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


def paired(complete, planned):
    groups = defaultdict(dict)
    for run, _ in complete:
        groups[tuple(run[key] for key in KEYS)][run["seed"]] = run
    variants = {tuple(run[key] for key in KEYS) for run in planned}
    settings = sorted({(dataset, tier, depth) for dataset, tier, depth, _ in variants})
    rows = []
    for dataset, tier, depth in settings:
        for baseline in "AFG":
            base = groups[dataset, tier, depth, baseline]
            lbm = groups[dataset, tier, depth, "J"]
            rows.append({"dataset": dataset, "tier": tier, "depth": depth, "baseline": baseline,
                         **paired_statistics(base, lbm, METRIC[dataset], "wins_j")})
    structural = []
    for dataset, tier, depth, mixer in sorted(variants):
        if tier > 1 and (dataset, tier - 1, depth, mixer) in variants:
            baseline = (dataset, tier - 1, depth, mixer)
            structural.append((baseline, (dataset, tier, depth, mixer), "tier"))
        if depth > 1 and (dataset, tier, depth // 2, mixer) in variants:
            baseline = (dataset, tier, depth // 2, mixer)
            structural.append((baseline, (dataset, tier, depth, mixer), "depth"))
    structural_rows = [
        {"dataset": variant[0], "mixer": variant[3], "factor": factor, "baseline_tier": base[1],
         "baseline_depth": base[2], "variant_tier": variant[1], "variant_depth": variant[2],
         **paired_statistics(groups[base], groups[variant], METRIC[variant[0]], "wins_variant")}
        for base, variant, factor in structural
    ]
    return rows, structural_rows


def flatten(run):
    return {key: value for key, value in run.items() if not isinstance(value, (dict, list))} | {
        f"test_{key}": value for key, value in run.get("test", {}).items() if not isinstance(value, (dict, list))
    } | {f"params_{key}": value for key, value in run.get("parameter_counts", {}).items()}


def audit(results):
    complete = [run for run in results if run["status"] == "complete"]
    counts = dict(Counter(run["status"] for run in results))
    ids = [run["run_id"] for run in results]
    issues = []
    pairing = defaultdict(dict)
    sampler = defaultdict(set)
    for run in complete:
        key = (run["dataset"], run["tier"], run["depth"], run["seed"])
        if run["mixer"] in "FGJ":
            pairing[key][run["mixer"]] = (run["init_sha256"], run["first_batch_sha256"])
        sampler[run["dataset"], run["seed"]].add(run["first_batch_sha256"])
        if run["optimizer_counters"] != [run["updates"]]:
            issues.append({"run_id": run["run_id"], "reason": "optimizer counters"})
    for key, mixture in sorted(pairing.items()):
        if len(set(mixture.values())) != 1:
            issues.append({"matched_group": key, "reason": "F/G/J initialization or first-batch mismatch"})
    for key, hashes in sampler.items():
        if len(hashes) != 1:
            issues.append({"matched_group": key, "reason": "first-batch hash mismatch"})
    if len(ids) != len(set(ids)):
        issues.append({"reason": "duplicate manifest ID"})
    return {"planned_runs": len(results), "status_counts": counts,
            "planned_updates": sum(row["updates"] for row in results),
            "actual_updates_complete": sum(row["actual_updates"] for row in complete),
            "actual_targets_complete": sum(row["actual_targets"] for row in complete),
            "recorded_updates_all_rows": sum(row.get("actual_updates", 0) for row in results),
            "recorded_targets_all_rows": sum(row.get("actual_targets", 0) for row in results),
            "incomplete_run_ids": [run["run_id"] for run in results if run["status"] != "complete"],
            "issues": issues}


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


def plots(output, complete, summary):
    sys.path.append(str(ROOT / ".plot-deps"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not complete:
        return []
    names = []
    for dataset in LABELS:
        chosen = [run for run, _ in complete if run["dataset"] == dataset and run["depth"] == 1]
        if not chosen:
            continue
        metric = METRIC[dataset]
        units = "Excess MSE" if dataset == "noise" else "CE (nats/target)"

        def validation(ax):
            for mixer in "AFGJ":
                groups = defaultdict(list)
                for run in chosen:
                    if run["mixer"] == mixer and run["tier"] == 3:
                        for evaluation in run["curves"]:
                            groups[evaluation["step"]].append(evaluation[metric])
                band(ax, groups, mixer, color=plt.get_cmap("tab10")("AFGJ".index(mixer)))
        if any(run["tier"] == 3 and run["mixer"] in "AFGJ" for run in chosen):
            name = f"{dataset}_validation"
            make_figure(plt, output, name, f"{LABELS[dataset]} T3 depth 1 validation",
                        "Optimizer updates", units, validation)
            names.append(name)

        def tiers(ax):
            for mixer in "AEFGJ":
                groups = {row["tier"]: [run["test"][metric] for run in chosen
                                         if run["mixer"] == mixer and run["tier"] == row["tier"]]
                          for row in summary if row["dataset"] == dataset and row["depth"] == 1
                          and row["mixer"] == mixer and row["seeds_complete"]}
                band(ax, groups, mixer)
            ax.set_xticks([1, 2, 3], ["T1", "T2", "T3"])
        name = f"{dataset}_tiers"
        make_figure(plt, output, name, f"{LABELS[dataset]} at depth 1", "Tier", units, tiers)
        names.append(name)
    for regime in ("broad", "weak"):
        def noise_plot(ax):
            for mixer in "AFGJ":
                groups = defaultdict(list)
                for run, _ in complete:
                    if (run["dataset"], run["tier"], run["mixer"]) != ("noise", 1, mixer):
                        continue
                    for row in run["noise"]:
                        if row["regime"] == regime and row["evidence"] == "all":
                            groups[row["length"]].append(row["excess_mse"])
                band(ax, groups, mixer)
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16, 32, 64], [1, 2, 4, 8, 16, 32, 64])
        if any(run["dataset"] == "noise" and run["tier"] == 1 for run, _ in complete):
            name = f"noise_length_{regime}"
            make_figure(plt, output, name, f"Noise T1 by length, {regime} regime", "Observations", "Excess MSE", noise_plot)
            names.append(name)
    stories = [run for run, _ in complete if run["dataset"] == "stories"]
    if stories:
        def depths(ax):
            for mixer in "AEFGJ":
                for tier in (2, 3):
                    groups = defaultdict(list)
                    for run in stories:
                        if run["tier"] == tier and run["mixer"] == mixer:
                            groups[run["depth"]].append(run["test"]["ce"])
                    band(ax, groups, f"{mixer} T{tier}", linestyle="--" if tier == 2 else "-")
            ax.set_xticks([1, 2, 4, 8])
        def diagnostic(ax):
            for mixer in "AEFGJ":
                groups = defaultdict(list)
                for run in stories:
                    if (run["mixer"], run["tier"], run["depth"]) == (mixer, 3, 1):
                        for row in run["tokens"]:
                            if row["frequency"] == "all" and row["context"] == "all":
                                groups[int(row["seen"])].append(row["ce"])
                band(ax, groups, mixer)
            ax.set_xticks([0, 1], ["Unseen", "Seen"])
        def context(ax):
            for mixer in "AEFGJ":
                groups = defaultdict(list)
                for run in stories:
                    if (run["mixer"], run["tier"], run["depth"]) == (mixer, 3, 1):
                        for row in run["context"]:
                            groups[row["context"]].append(row["ce"])
                band(ax, groups, mixer)
            ax.set_xticks([8, 16, 32, 64])
        def throughput(ax):
            for mixer in "ABCDEFGHIJ":
                selected = [run for run in stories if run["depth"] == 1 and run["tier"] == 3 and run["mixer"] == mixer]
                if selected:
                    ax.scatter([run["training_targets_per_second"] for run in selected],
                               [run["test"]["ce"] for run in selected], label=mixer, alpha=0.65)
        for name, title, x, draw in (
            ("stories_depth", "TinyStories T2 and T3 depth", "Independent blocks", depths),
            ("stories_seen", "TinyStories T3 depth 1 repetition", "Target occurrence in window", diagnostic),
            ("stories_context", "TinyStories T3 depth 1 matched targets", "Visible tokens", context),
            ("stories_throughput", "TinyStories T3 depth 1 loss and throughput", "Training targets/second", throughput),
        ):
            make_figure(plt, output, name, title, x, "CE (nats/target)", draw)
            names.append(name)
    return names


def diagnostics_text(complete):
    def select(dataset, tier, mixer):
        return [run for run, _ in complete if (run["dataset"], run["tier"], run["depth"], run["mixer"])
                == (dataset, tier, 1, mixer)]

    def mean_test(runs, key):
        return statistics.mean(run["test"][key] for run in runs)

    observations = []
    noise = select("noise", 1, "J")
    noise_g = select("noise", 1, "G")
    if len(noise) == len(noise_g) == 5:
        order = statistics.mean(row["mean_abs_order_delta"] for run in noise for row in run["noise"]
                                if (row["regime"], row["length"], row["evidence"]) == ("broad", 32, "all"))
        observations.append(
            f"- At 64 observations the mean excess MSE was {mean_test(noise, 'excess_mse_n64'):.5f} for J "
            f"and {mean_test(noise_g, 'excess_mse_n64'):.5f} for G. Permuting 32 broad-regime observations "
            f"changed J's prediction by {order:.4f} on average in absolute value."
        )
    stories = select("stories", 3, "J")
    if len(stories) == 5:
        context = {length: statistics.mean(row["ce"] for run in stories for row in run["context"]
                                          if row["context"] == length)
                   for length in (8, 16, 32, 64)}
        delta = statistics.stdev(run["test"]["ce8_minus_ce64"] for run in stories)
        seen, unseen = (statistics.mean(row["ce"] for run in stories for row in run["tokens"]
                                        if row["seen"] == value and row["frequency"] == row["context"] == "all")
                        for value in (True, False))
        observations.append(
            f"- For J on TinyStories T3 at depth 1, context CE was "
            f"{', '.join(f'{length} tokens {ce:.4f}' for length, ce in context.items())} nats. "
            f"The 8-to-64-token reduction averaged {mean_test(stories, 'ce8_minus_ce64'):.4f} nats "
            f"(seed SD {delta:.4f}). Seen and unseen target CE averaged {seen:.4f} and {unseen:.4f} nats."
        )
    attention = select("stories", 3, "A")
    if len(stories) == len(attention) == 5:
        j_rate = statistics.mean(run["training_targets_per_second"] for run in stories)
        a_rate = statistics.mean(run["training_targets_per_second"] for run in attention)
        j_params = stories[0]["parameter_counts"]["total"]
        a_params = attention[0]["parameter_counts"]["total"]
        observations.append(
            f"- On TinyStories T3 at depth 1, J used {j_params:,} parameters and averaged {j_rate:,.0f} "
            f"training targets/s. A used {a_params:,} parameters and averaged {a_rate:,.0f} targets/s. "
            "These rates describe the concurrent sweep on this workstation."
        )
    shakespeare = select("shakespeare", 3, "J")
    if len(shakespeare) == 5:
        observations.append(
            f"- Tiny Shakespeare T3 at depth 1 reached {mean_test(shakespeare, 'bits_per_character'):.3f} "
            "bits per character with J. The character-level task serves as a training and stability check."
        )
    return observations


def generate(results, output, elapsed_seconds=None, concurrency=None, archive_check=None):
    output.mkdir(parents=True, exist_ok=True)
    complete = complete_rows(results)
    summary = summarize(complete, results)
    pair_rows, structural_rows = paired(complete, results)
    check = audit(results)
    if archive_check is not None:
        check["archive"] = archive_check
        check["issues"].extend(archive_check["issues"])
    if elapsed_seconds is not None:
        check["elapsed_seconds"] = elapsed_seconds
    if concurrency is not None:
        check["concurrency"] = concurrency
    save_json(output / "completion_audit.json", check)
    save_csv(output / "runs.csv", map(flatten, results))
    save_csv(output / "summary.csv", summary, (*KEYS, "metric", "seeds_complete", "mean", "sample_sd"))
    save_csv(output / "paired_differences.csv", pair_rows, ("dataset", "tier", "depth", "baseline", "pairs_complete"))
    save_csv(output / "paired_tier_depth.csv", structural_rows, ("dataset", "mixer", "factor", "pairs_complete"))
    for name, key, columns in (
        ("curves", "curves", ("step", "targets")),
        ("noise_by_length", "noise", ("regime", "length", "evidence")),
        ("token_diagnostics", "tokens", ("seen", "frequency", "context")),
        ("context_ablation", "context", ("context", "ce")),
    ):
        save_csv(output / f"{name}.csv", ({**common, **row} for run, common in complete for row in run[key]),
                 ("run_id", *columns))
    oracle_rows = next((run["oracle"] for run, _ in complete if run["dataset"] == "noise"), [])
    save_csv(output / "oracle_reference.csv", oracle_rows, ("regime", "length", "evidence"))
    figures = plots(output, complete, summary)
    counts = check["status_counts"]
    lines = [
        "# Latent Belief Mixing for causal sequence models", "", "## Summary", "",
        f"{counts.get('complete', 0)} of {len(results)} planned runs completed. "
        f"{counts.get('failed', 0)} failed, {counts.get('blocked', 0)} were blocked, and "
        f"{counts.get('pending', 0) + counts.get('running', 0)} are pending or running.",
        f"Completed runs used {check['actual_updates_complete']:,} optimizer updates "
        f"out of {check['planned_updates']:,} planned, with {check['actual_targets_complete']:,} training targets.",
    ]
    if elapsed_seconds is not None:
        minutes, seconds = divmod(round(elapsed_seconds), 60)
        lines.append(f"Elapsed wall time was {minutes} min {seconds:02d} s.")
    if concurrency is not None:
        lines.append(f"The queue used up to {concurrency} concurrent jobs.")
    if archive_check is not None:
        lines.append(f"The archive audit verified {archive_check['runs_verified']} final checkpoints and "
                     f"{archive_check['journal_update_records']:,} journaled updates.")
    lines.extend(["", "## Primary comparisons", "",
                  "Positive paired differences favor J. CE is measured in nats per target. "
                  "The [paired results](paired_differences.csv) include all seed deltas and sample SDs.",
                  "",
                  "| Task | Comparison | Complete pairs | Mean difference | 95% paired t interval | J wins |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for dataset, tier, depth in (("noise", 1, 1), ("stories", 3, 1)):
        for baseline in ("F", "G", "A"):
            row = next((row for row in pair_rows if (row["dataset"], row["tier"], row["depth"], row["baseline"])
                        == (dataset, tier, depth, baseline)), None)
            if row is None or not row["pairs_complete"]:
                lines.append(f"| {LABELS[dataset]} T{tier} | J vs {baseline} | 0/5 | Pending | — | — |")
                continue
            mean = row["mean_improvement"]
            interval = "—" if row["ci_low"] is None else f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]"
            lines.append(f"| {LABELS[dataset]} T{tier} | J vs {baseline} | {row['pairs_complete']}/5 | "
                         f"{mean:+.5f} | {interval} | {row['wins_j']} |")
    primary_pairs = {(row["dataset"], row["tier"], row["depth"], row["baseline"]): row for row in pair_rows}
    required = [(dataset, tier, 1, mixer) for dataset, tier in (("noise", 1), ("stories", 3)) for mixer in "AFG"]
    if all(primary_pairs.get(key, {}).get("pairs_complete") == len(CONFIG["seeds"]) for key in required):
        notes = []
        for label, dataset, tier in (("Synthetic T1", "noise", 1), ("TinyStories T3 at depth 1", "stories", 3)):
            above, below, uncertain = [], [], []
            for mixer in "FGA":
                row = primary_pairs[dataset, tier, 1, mixer]
                if row["ci_low"] > 0:
                    above.append(mixer)
                elif row["ci_high"] < 0:
                    below.append(mixer)
                else:
                    uncertain.append(mixer)
            parts = []
            for models, direction in ((above, "lower"), (below, "higher")):
                if models:
                    names = " and ".join((", ".join(models[:-1]), models[-1])) if len(models) > 1 else models[0]
                    parts.append(f"J had {direction} loss than {names}.")
            if uncertain:
                names = " and ".join((", ".join(uncertain[:-1]), uncertain[-1])) if len(uncertain) > 1 else uncertain[0]
                parts.append(f"The paired interval included zero for each comparison with {names}." if len(uncertain) > 1
                             else f"The paired interval for the comparison with {names} included zero.")
            notes.append(f"- **{label}.** " + " ".join(parts))
        lines.extend(["", *notes])
    lines.extend(["", "## Tier and depth", "",
                  "These exploratory comparisons use the same seed and fixed budget on both sides. "
                  "The [paired tier and depth results](paired_tier_depth.csv) give the seed differences and intervals.", ""])
    groups = {(row["dataset"], row["tier"], row["depth"], row["baseline"]): row for row in pair_rows}
    for dataset in LABELS:
        for baseline in "FG":
            comparisons = [groups.get((dataset, tier, 1, baseline), {}) for tier in (1, 2, 3)]
            available = [(tier, row["mean_improvement"]) for tier, row in enumerate(comparisons, 1)
                         if row.get("pairs_complete") == 5]
            if available:
                change = ", ".join(f"T{tier} {mean:+.5f}" for tier, mean in available)
                text = f"- {LABELS[dataset]}, J versus {baseline} at depth 1. {change}."
                if len(available) == 3:
                    t2, t3 = available[1][1], available[2][1]
                    effect = "smaller" if abs(t3) < abs(t2) else "larger" if abs(t3) > abs(t2) else "the same size"
                    text += f" With the FFN the absolute gap was {effect}."
                lines.append(text)
    for tier in (2, 3):
        for mixer in "AEFGJ":
            rows = [row for row in summary if (row["dataset"], row["tier"], row["mixer"]) == ("stories", tier, mixer)
                    and row["seeds_complete"] == 5]
            if len(rows) > 1:
                description = ", ".join(f"{row['mean']:.4f} at depth {row['depth']}" for row in rows)
                best = min(rows, key=lambda row: row["mean"])
                lines.append(f"- TinyStories T{tier}, mixer {mixer}. Mean CE was {description} (nats per target). "
                             f"Depth {best['depth']} had the lowest mean among the completed depths.")
    story_steps = [run for run, _ in complete if (run["dataset"], run["tier"], run["depth"], run["mixer"])
                   == ("stories", 3, 1, "J")]
    if len(story_steps) == len(CONFIG["seeds"]):
        curve = [statistics.mean(run["curves"][index]["ce"] for run in story_steps) for index in (1, 2, 4)]
        lines.extend(["", "## Training progress", "",
                      f"TinyStories T3 J at depth 1 had mean validation CE of {curve[0]:.4f} at one quarter, "
                      f"{curve[1]:.4f} at half, and {curve[2]:.4f} at the full budget. "
                      "The checkpoints track learning at fixed exposure. The remaining decline over the measured "
                      "budget leaves open how the mixers would compare after longer training."])
    observations = diagnostics_text(complete)
    if observations:
        lines.extend(["", "## Held-out diagnostics", "", *observations])
    lines.extend([
        "", "## Methods and scope", "",
        "The fixed-width study pairs five initialization and sampling seeds. F, G, and J share their layouts, "
        "initialization and training schedule. A is the practical one-head attention reference. Each run uses the "
        "final fixed-budget checkpoint for the primary test. The best validation step is recorded separately.",
        "",
        "The noise score averages both regimes over 4, 8, 16 and 32 observations. The held-out 64-observation "
        "condition tests extrapolation with relative lags 33–64 left at initialization. The oracle uses the "
        "analytic posterior independently of learned training targets.",
        "",
        "T2 changes residuals and RMSNorm together. T3 adds an FFN and parameters. Parameter counts differ "
        "across mixer families. The common learning rate and short budgets can affect optimization and convergence. "
        "Mixed GPU scheduling affects throughput. TinyStories covers generated short English stories. The repetition "
        "diagnostic tracks token identity. Absolute positions are reindexed within each context window, so the context "
        "ablation combines shorter history with changed position inputs.",
        "",
        "Uncertainty uses paired seeds and a small-sample t interval. The intervals describe seed variation and are "
        "unadjusted for the number of comparisons. Figures show seed means and one sample standard "
        "deviation where available. Labels give the count for incomplete groups.",
        "", "## Figures", "",
    ])
    lines.extend(f"- [{name.replace('_', ' ')}]({name}.png)" for name in figures)
    lines.extend(["", "## Reproduce", "", "See the [README](../../README.md) for preparation, checks, "
                  "sweep, resume, and report regeneration.", ""])
    atomic_text(output / "report.md", lambda stream: stream.write("\n".join(lines)))
    return check
