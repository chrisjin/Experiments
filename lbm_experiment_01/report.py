"""Audit paired runs and generate the research tables and figures."""
from collections import Counter, defaultdict
import math
import statistics
import sys

import numpy as np

from protocol import REPORTS, ROOT, atomic_text, save_csv, save_json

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


def paired(complete, planned):
    groups = defaultdict(dict)
    for run, _ in complete:
        key = (run["dataset"], run["tier"], run["depth"], run["mixer"])
        groups[key][run["seed"]] = run
    settings = sorted({(run["dataset"], run["tier"], run["depth"]) for run in planned})
    rows = []
    for dataset, tier, depth in settings:
        metric = METRIC[dataset]
        for baseline in "AFG":
            base = groups[dataset, tier, depth, baseline]
            lbm = groups[dataset, tier, depth, "J"]
            changes = {seed: base[seed]["test"][metric] - lbm[seed]["test"][metric]
                       for seed in sorted(set(base) & set(lbm))}
            values = list(changes.values())
            n = len(changes)
            mean = statistics.mean(values) if n else None
            sd = statistics.stdev(values) if n > 1 else None
            radius = None if sd is None else T_CRITICAL[n - 1] * sd / math.sqrt(n)
            rows.append({"dataset": dataset, "tier": tier, "depth": depth, "baseline": baseline,
                         "metric": metric, "pairs_complete": n, "pairs_expected": 5, "mean_improvement": mean,
                         "wins_j": sum(value > 0 for value in values), "sample_sd": sd,
                         "ci_low": None if radius is None else mean - radius,
                         "ci_high": None if radius is None else mean + radius,
                         **{f"delta_{seed}": changes.get(seed) for seed in (101, 202, 303, 404, 505)}})
    return rows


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


def generate(results, output, elapsed_seconds=None, concurrency=None):
    output.mkdir(parents=True, exist_ok=True)
    complete = complete_rows(results)
    summary = summarize(complete, results)
    pair_rows = paired(complete, results)
    check = audit(results)
    if elapsed_seconds is not None:
        check["elapsed_seconds"] = elapsed_seconds
    if concurrency is not None:
        check["concurrency"] = concurrency
    save_json(output / "completion_audit.json", check)
    save_csv(output / "runs.csv", map(flatten, results))
    save_csv(output / "summary.csv", summary, (*KEYS, "metric", "seeds_complete", "mean", "sample_sd"))
    save_csv(output / "paired_differences.csv", pair_rows, ("dataset", "tier", "depth", "baseline", "pairs_complete"))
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
        f"out of {check['planned_updates']:,} planned.",
    ]
    if elapsed_seconds is not None:
        lines.append(f"Elapsed wall time was {elapsed_seconds / 3600:.2f} hours.")
    if concurrency is not None:
        lines.append(f"The queue used up to {concurrency} concurrent jobs.")
    lines.extend(["", "## Primary comparisons", "",
                  "Positive paired differences favor J. CE is measured in nats per target.",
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
    interpretations = []
    for row in pair_rows:
        if row["pairs_complete"] != 5:
            continue
        setting = (row["dataset"], row["tier"], row["depth"])
        if setting not in (("noise", 1, 1), ("stories", 3, 1)):
            continue
        mean = row["mean_improvement"]
        outcome = "Both models had the same mean loss."
        if mean:
            winner = "J" if mean > 0 else row["baseline"]
            outcome = f"{winner} had lower mean loss."
        interval = "The paired interval includes zero." if row["ci_low"] <= 0 <= row["ci_high"] else "The paired interval excludes zero."
        interpretations.append(f"- {LABELS[row['dataset']]} T{row['tier']}, J versus {row['baseline']}. {outcome} {interval}")
    if interpretations:
        lines.extend(["", *interpretations])
    lines.extend(["", "## Tier and depth", ""])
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
                description = ", ".join(f"depth {row['depth']} {row['mean']:.4f} nats" for row in rows)
                best = min(rows, key=lambda row: row["mean"])
                lines.append(f"- TinyStories T{tier}, mixer {mixer}. {description}. "
                             f"Depth {best['depth']} had the lowest mean among the completed depths.")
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
        "Uncertainty uses paired seeds and a small-sample t interval. Figures show seed means and one sample standard "
        "deviation where available. Labels give the count for incomplete groups.",
        "", "## Figures", "",
    ])
    lines.extend(f"- [{name.replace('_', ' ')}]({name}.png)" for name in figures)
    lines.extend(["", "## Reproduce", "", "See the [README](../../README.md) for preparation, checks, "
                  "sweep, resume, and report regeneration.", ""])
    atomic_text(output / "report.md", lambda stream: stream.write("\n".join(lines)))
    return check
