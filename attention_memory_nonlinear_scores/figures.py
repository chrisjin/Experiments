"""Publication-ready PNG figures generated from committed summary tables."""

from pathlib import Path
import sys

local_dependencies = Path(__file__).with_name(".plot_deps")
if local_dependencies.is_dir():
    sys.path.insert(0, str(local_dependencies))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import ARCHITECTURES


NAMES = tuple(ARCHITECTURES)
FAMILY_COLORS = {"A": "#465269", "B": "#007878", "C": "#98531C", "D": "#6C4698"}
STYLES = ("-", "--", "-.", ":")


def style(name):
    return {"color": FAMILY_COLORS[name[0]], "linestyle": STYLES[int(name[1]) - 1], "linewidth": 1.4}


def save(fig, output, filename):
    fig.savefig(output / (filename + ".png"), dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def lines(ax, rows, field, x, *, mode=None):
    for name in NAMES:
        pairs = [(r[x], r[field]) for r in rows if r["architecture"] == name
                 and (mode is None or r["mode"] == mode) and r.get(field) is not None]
        if pairs:
            a, b = zip(*sorted(pairs))
            ax.plot(a, b, label=name, **style(name))
    ax.grid(alpha=.20)


def legend(fig, axes):
    entries = {}
    for ax in np.asarray(axes).flat:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(dict(zip(labels, handles)))
    if entries:
        fig.legend(entries.values(), entries.keys(), loc="outside lower center", ncol=min(8, len(entries)), frameon=False)


def curve_grid(output, filename, rows, fields, *, x="n", modes=("causal", "full"), xlabel="Attempted keys"):
    fig, axs = plt.subplots(len(fields), len(modes), figsize=(6.2 * len(modes), 2.8 * len(fields) + .6),
                            squeeze=False, layout="constrained")
    for col, mode in enumerate(modes):
        if mode:
            axs[0, col].set_title(mode.title())
        for row, (field, ylabel) in enumerate(fields):
            ax = axs[row, col]
            lines(ax, rows, field, x, mode=mode)
            ax.set_ylabel(ylabel)
            if row == len(fields) - 1:
                ax.set_xlabel(xlabel)
    legend(fig, axs)
    save(fig, output, filename)


def intervals_plot(output, rows):
    available = [r for r in rows if r["interval"] == "tail_385_512"]
    if not available:
        return
    fig, axs = plt.subplots(1, 3, figsize=(14, 6.5), layout="constrained", sharey=True)
    for ax, (field, title) in zip(axs, (
        ("eta_CE", "Coding gain\n(bits per parameter)"),
        ("eta_M", "Adjusted recall\n(items per 1,000 parameters)"),
        ("eta_Fano", "Fano estimate\n(bits per parameter)"),
    )):
        for i, architecture in enumerate(NAMES):
            for mode, offset, color, marker in (("causal", -.17, "#006C73", "o"), ("full", .17, "#A54D24", "s")):
                record = next((r for r in available if r["architecture"] == architecture and r["mode"] == mode), None)
                if record is None:
                    continue
                ax.errorbar(
                    record[f"{field}_mean"], i + offset, xerr=record.get(f"{field}_sd"),
                    marker=marker, color=color, capsize=2, label=mode.title() if i == 0 else None,
                )
        ax.axvline(0, color="#788087", linewidth=.7)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=.2)
    names = []
    for name in NAMES:
        coverage = next((r["seeds"] for r in available if r["architecture"] == name and r["mode"] == "causal"), 0)
        names.append(f"{name}  (n={coverage})")
    axs[0].set_yticks(range(len(NAMES)), names)
    axs[0].invert_yaxis()
    fig.suptitle("Recall over attempts 385–512 · mean ± sample SD across seeds")
    legend(fig, axs)
    save(fig, output, "tail_comparison")


def contrasts_plot(output, rows):
    selected = [r for r in rows if r["interval"] == "tail_385_512" and r["budget"] == "matched"]
    if not selected:
        return
    names = sorted({r["contrast"] for r in selected})
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained", sharey=True)
    for col, (field, title) in enumerate((
        ("eta_CE", "Coding-gain difference (bits per parameter)"),
        ("eta_M", "Adjusted-recall difference (items per 1,000 parameters)"),
    )):
        ax = axs[col]
        for i, name in enumerate(names):
            for mode, offset, marker, color in (("causal", -.17, "o", "#006C73"), ("full", .17, "s", "#A54D24")):
                paired = [r for r in selected if r["contrast"] == name and r["mode"] == mode]
                if paired:
                    ax.scatter([r[field] for r in paired], [i + offset] * len(paired), marker=marker, s=14,
                               color=color, alpha=.7, label=mode.title() if i == 0 else None)
                    ax.plot(np.mean([r[field] for r in paired]), i + offset, marker="|",
                            color=color, markersize=11, markeredgewidth=1.5)
        ax.axvline(0, color="#788087", linewidth=.8)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=.2)
    labels = [f"{name}  (n={sum(r['contrast'] == name and r['mode'] == 'causal' for r in selected)})" for name in names]
    axs[0].set_yticks(range(len(names)), labels)
    axs[0].invert_yaxis()
    fig.suptitle("Matched parameter budgets · seed differences and means over attempts 385–512")
    legend(fig, axs)
    save(fig, output, "paired_contrasts")


def writing_plots(output, tables, horizon):
    curves = tables["write_curves"]
    for row in curves:
        row["exhausted_fraction_mean"] = row["cumulative_budget_exhausted_mean"] / row["n"]
        row["unwritable_fraction_mean"] = row["cumulative_proven_unwritable_mean"] / row["n"]
    curve_grid(output, "write_outcomes", curves, (
        ("gate_success_rate_mean", "Cumulative gate success (fraction)"),
        ("exhausted_fraction_mean", "Cumulative exhaustion (fraction)"),
        ("unwritable_fraction_mean", "Cumulative immobility proofs (fraction)"),
    ), modes=(None,))

    fig, axs = plt.subplots(2, 1, figsize=(8, 6.8), layout="constrained")
    lines(axs[0], curves, "steps_mean", "n")
    axs[0].set_ylabel("Mean Adam updates per attempt")
    axs[0].set_xlabel("Attempted keys")
    rows = {r["architecture"]: r for r in tables["write_aggregate"]}
    for i, name in enumerate(NAMES):
        if name not in rows:
            continue
        row = rows[name]
        for field, marker, color, label in (
            ("updates_median_mean", "o", "#006C73", "Median"),
            ("updates_p95_mean", "^", "#B46A28", "P95"),
            ("updates_p99_mean", "s", "#67438F", "P99"),
        ):
            axs[1].scatter(i, row[field], marker=marker, color=color, s=24, label=label if i == 0 else None)
    axs[1].set_xticks(range(len(NAMES)), [f"{name}\nn={rows.get(name, {}).get('seeds', 0)}" for name in NAMES])
    axs[1].set_ylabel("Adam updates")
    axs[1].set_title("Average of per-seed update quantiles")
    axs[1].grid(axis="y", alpha=.2)
    axs[1].legend(loc="upper left", frameon=False)
    legend(fig, axs[:1])
    save(fig, output, "update_cost")

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    coverage = [{**r, "coverage": r["seeds"]} for r in curves]
    for name in NAMES:
        observed = {r["n"]: r["coverage"] for r in coverage if r["architecture"] == name}
        coverage.extend({"architecture": name, "n": n, "coverage": 0}
                        for n in range(max(observed, default=0) + 1, horizon + 1))
    lines(ax, coverage, "coverage", "n")
    ax.set_xlabel("Attempted keys")
    ax.set_ylabel("Contributing seeds")
    ax.set_ylim(-.15, 5.2)
    legend(fig, [ax])
    save(fig, output, "coverage")


def render(output, tables, horizon):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    curve_grid(output, "memory_efficiency", tables["recall_aggregate"], (
        ("eta_CE_mean", "Coding gain\n(bits per parameter)"),
        ("eta_M_mean", "Adjusted recall\n(items per 1,000 parameters)"),
        ("eta_Fano_mean", "Fano estimate\n(bits per parameter)"),
    ))
    curve_grid(output, "attention_diagnostics", tables["recall_aggregate"], (
        ("score_std_mean", "Visible score SD"),
        ("attention_entropy_bits_mean", "Attention entropy (bits)"),
        ("logit_l2_mean", "Class-logit L2 norm"),
    ))
    curve_grid(output, "recall_by_age", tables["age_aggregate"], (
        ("all_recall_mean", "Recall of all items"),
        ("passed_recall_mean", "Recall of gate-passing items"),
        ("passed_recall_seeds", "Gate-passing cohort (seeds)"),
    ), x="age", xlabel="Subsequent attempts since the item was written")
    intervals_plot(output, tables["intervals_aggregate"])
    contrasts_plot(output, tables["contrasts_per_seed"])
    writing_plots(output, tables, horizon)
