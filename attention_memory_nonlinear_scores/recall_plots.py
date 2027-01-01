"""Export the requested recall figures from the final per-seed CSVs."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

LOCAL_PLOT_DEPS = Path(__file__).resolve().parent / ".plot_deps"
if LOCAL_PLOT_DEPS.is_dir():
    sys.path.insert(0, str(LOCAL_PLOT_DEPS))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


ARCHITECTURES = {
    "A1": ("Standard", "#242D37"),
    "A2": ("Wider standard (d=9)", "#3471BA"),
    "A3": ("Wider standard (d=10)", "#073D90"),
    "B1": ("GELU on Q", "#118673"),
    "B2": ("GELU on K", "#5F8A08"),
    "B3": ("GELU on Q and K", "#237D38"),
    "B4": ("Residual GELU on Q and K", "#008B9D"),
    "C1": ("Query MLP", "#C25513"),
    "C2": ("Key MLP", "#AC292A"),
    "C3": ("Independent Q and K MLPs", "#DD8130"),
    "C4": ("Shared Q and K MLP", "#86422A"),
    "D1": ("Concatenation scorer", "#A34493"),
    "D2": ("Hadamard scorer", "#7A53B5"),
    "D3": ("Residual concatenation scorer", "#552777"),
    "D4": ("Residual Hadamard scorer", "#AF346C"),
}
PANELS = (
    ("A  ·  Linear projections", ("A1", "A2", "A3")),
    ("B  ·  GELU transformations", ("A1", "B1", "B2", "B3", "B4")),
    ("C  ·  Residual MLP transformations", ("A1", "C1", "C2", "C3", "C4")),
    ("D  ·  Learned pairwise scores", ("A1", "D1", "D2", "D3", "D4")),
)
LINE_STYLES = ("-", (0, (5, 2)), (0, (3, 1.5, 1, 1.5)), (0, (1.4, 1.5)))
MODES = ("causal", "full")
SEEDS = tuple(range(5))
HORIZON = 512
DPI = 300
START_MARKER = "<!-- recall-plots:start -->"
END_MARKER = "<!-- recall-plots:end -->"


@dataclass(frozen=True)
class Measure:
    field: str
    stem: str
    title: str
    ylabel: str
    axis: str = "n"
    zero_line: bool = False


MEASURES = (
    Measure("M", "raw_recall", "Raw recall", "Correctly recalled items"),
    Measure("M_adj", "adjusted_recall", "Chance-adjusted recall", "Chance-adjusted items", zero_line=True),
    Measure("eta_M", "adjusted_recall_per_1000", "Chance-adjusted recall per 1,000 parameters",
            "Chance-adjusted items per 1,000 parameters", zero_line=True),
    Measure("eta_CE", "ce_coding_gain", "Cross-entropy coding gain", "Coding gain (bits per parameter)",
            zero_line=True),
    Measure("all_recall", "recall_by_age", "Recall by memory age", "Recall of all items", axis="age"),
)
CHECKPOINT_FIELDS = tuple(metric.field for metric in MEASURES if metric.axis == "n")


def load_series(path, axis, fields):
    offset = 1 if axis == "n" else 0
    data = defaultdict(lambda: np.full((len(SEEDS), HORIZON, len(fields)), np.nan))
    seen = set()
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            architecture, mode = row["architecture"], row["mode"]
            seed, x = int(row["seed"]), int(row[axis])
            index = architecture, mode, seed, x
            if (architecture not in ARCHITECTURES or mode not in MODES or seed not in SEEDS
                    or not offset <= x < offset + HORIZON or index in seen):
                raise ValueError(f"Invalid or duplicate row in {path.name}: {index}")
            data[mode, architecture][seed, x - offset, :] = [float(row[field]) for field in fields]
            seen.add(index)
    for key in product(MODES, ARCHITECTURES):
        if key not in data or not np.isfinite(data[key]).all():
            raise ValueError(f"Missing or nonfinite seed observations in {path.name}: {key}")
    return data


def parameter_counts(path):
    values = defaultdict(set)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            values[row["architecture"]].add(int(row["parameters"]))
    if set(values) != set(ARCHITECTURES) or any(len(counts) != 1 for counts in values.values()):
        raise ValueError("Manifest does not provide one parameter count per architecture")
    return {name: counts.pop() for name, counts in values.items()}


def export_summary(path, series, parameters):
    axes = {"n": CHECKPOINT_FIELDS, "age": ("all_recall",)}
    metrics = (*CHECKPOINT_FIELDS, "all_recall")
    columns = (
        "architecture", "architecture_name", "parameters", "mode", "axis", "n", "age", "seed_count",
        *(f"{field}_{stat}" for field in metrics for stat in ("mean", "sd")), "all_items",
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for mode, architecture, axis in product(MODES, ARCHITECTURES, axes):
            values = series[axis][mode, architecture]
            offset = 1 if axis == "n" else 0
            fields = axes[axis]
            recall = values[:, :, :len(fields)]
            mean, sd = recall.mean(axis=0), recall.std(axis=0, ddof=1)
            for column in range(HORIZON):
                stats = {
                    f"{field}_{stat}": summary[column, i]
                    for i, field in enumerate(fields)
                    for stat, summary in (("mean", mean), ("sd", sd))
                }
                if axis == "age":
                    stats["all_items"] = int(values[:, column, 1].sum())
                writer.writerow({
                    "architecture": architecture, "architecture_name": ARCHITECTURES[architecture][0],
                    "parameters": parameters[architecture], "mode": mode, "axis": axis,
                    axis: column + offset, "seed_count": len(SEEDS), **stats,
                })


def metric_series(measure, series):
    axes = {"n": CHECKPOINT_FIELDS, "age": ("all_recall", "all_items")}
    index = axes[measure.axis].index(measure.field)
    return {key: values[:, :, index] for key, values in series[measure.axis].items()}


def axis_limits(measure, data):
    if measure.axis == "age":
        return 0, 1
    low = min(0.0, min(float(values.min()) for values in data.values()))
    high = max(0.0, max(float(values.max()) for values in data.values()))
    margin = 0.04 * (high - low)
    return low - margin if low < 0 else 0, high + margin


def draw_curves(ax, architectures, mode, data, x, individual):
    for name in architectures:
        label, color = ARCHITECTURES[name]
        reference = name == "A1"
        linestyle = "--" if reference else LINE_STYLES[int(name[1]) - 1]
        values = data[mode, name]
        if individual:
            ax.plot(x, values.T, linewidth=0.65, color=color, alpha=0.17, zorder=2)
        ax.plot(
            x, values.mean(axis=0), color=color, linestyle=linestyle,
            linewidth=2.65 if reference else 2.15, zorder=4 if reference else 3,
            label=f"{name} · {label}",
        )


def decorate(ax, measure, limits):
    age = measure.axis == "age"
    ax.set_xticks((0, 128, 256, 384, 511) if age else (1, 128, 256, 384, 512))
    ax.set_xlim((0, 511) if age else (1, 512))
    ax.set_ylim(limits)
    ax.set_axisbelow(True)
    ax.grid(color="#DDE4EA", linewidth=.65)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)) if age else None
    if not age:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    if measure.zero_line:
        ax.axhline(0, color="#80909E", linewidth=0.95, zorder=1)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color("#A8B4BF")
    ax.tick_params(length=3, width=.65, color="#A8B4BF", labelcolor="#425162", labelsize=10)


def heading(fig, mode, measure, note, left):
    fig.text(left, .96, f"{mode.title()}  /  5 paired seeds", color="#366276", fontsize=12, weight="bold")
    fig.text(left, .91, measure.title, color="#1B2B3A", fontsize=24, weight="bold")
    fig.text(left, .872, note, color="#435565", fontsize=11)


def render_plot(path, mode, measure, data, limits, *, grouped):
    age = measure.axis == "age"
    x = np.arange(HORIZON) if age else np.arange(1, HORIZON + 1)
    xlabel = "Subsequent attempts since the item was written" if age else "Attempted keys (N)"
    if grouped:
        fig, panel_axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True, sharey=True)
        left = .08
        fig.subplots_adjust(left=left, right=.98, top=.809, bottom=.14, wspace=.15, hspace=.65)
        heading(fig, mode, measure, "Faint lines show individual seeds. Thick lines show five-seed means.", left)
        for index, (ax, (title, names)) in enumerate(zip(panel_axes.flat, PANELS)):
            draw_curves(ax, names, mode, data, x, individual=True)
            decorate(ax, measure, limits)
            ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#263848", pad=11)
            ax.tick_params(labelbottom=True, labelleft=True)
            if index % 2 == 0:
                ax.set_ylabel(measure.ylabel, fontsize=11)
            if index >= 2:
                ax.set_xlabel(xlabel, fontsize=11, labelpad=6)
            legend_top = -.245 if index >= 2 else -.135
            ax.legend(
                loc="upper left", bbox_to_anchor=(0, legend_top), ncols=2, frameon=False,
                fontsize=9.5, columnspacing=1.4, handlelength=2.7, borderaxespad=0,
            )
    else:
        fig, ax = plt.subplots(figsize=(14, 8.6))
        left = .085
        fig.subplots_adjust(left=left, right=.975, top=.823, bottom=.265)
        heading(fig, mode, measure, "Five-seed means for all 15 architectures. Dashed charcoal marks A1.", left)
        draw_curves(ax, ARCHITECTURES, mode, data, x, individual=False)
        decorate(ax, measure, limits)
        ax.set_xlabel(xlabel, fontsize=11, labelpad=8)
        ax.set_ylabel(measure.ylabel, fontsize=11, labelpad=8)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper left", bbox_to_anchor=(left, .175), ncols=3,
            frameon=False, fontsize=10.5, columnspacing=2.5, handlelength=2.8, borderaxespad=0,
        )
    fig.savefig(path, dpi=DPI, facecolor="white", metadata={"Title": f"{mode.title()} {measure.title}"})
    plt.close(fig)


def link_report(path):
    block = [
        START_MARKER, "## Recall figures", "",
        "The four-panel figures show individual seeds as faint lines and five-seed means as thick lines. "
        "A1 (Standard) is the common reference. The overall figures show the means for all 15 architectures. "
        "Each metric uses the same axis limits across panels and visibility modes.", "",
        "The age figures include all attempted items. Age 0 is the item's original write checkpoint. "
        "The [recall summary CSV](recall_summary.csv) contains seed counts, means, and sample standard deviations "
        "by attempted key or age. For age, it also counts the contributing items across seeds.", "",
        "| Metric | Causal panels | Causal overall | Full panels | Full overall |", "|---|---|---|---|---|",
    ]
    for measure in MEASURES:
        links = [
            f"[{view.title()} PNG](recall_figures/{mode}_{measure.stem}_{view}.png)"
            for mode, view in product(MODES, ("panels", "overall"))
        ]
        block.append(f"| {measure.title} | " + " | ".join(links) + " |")
    block.append(END_MARKER)
    report = path.read_text()
    updated = "\n".join(block)
    if START_MARKER in report:
        before, _, rest = report.partition(START_MARKER)
        _, found, after = rest.partition(END_MARKER)
        if not found:
            raise ValueError("Recall figures section is missing its end marker")
        report = before + updated + after
    else:
        report = report.rstrip() + "\n\n" + updated + "\n"
    path.write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "reports" / "final")
    args = parser.parse_args()
    final = args.results
    plots = final / "recall_figures"
    plots.mkdir(exist_ok=True)

    series = {
        "n": load_series(final / "checkpoint_metrics.csv", "n", CHECKPOINT_FIELDS),
        "age": load_series(final / "ages_per_seed.csv", "age", ("all_recall", "all_items")),
    }
    for items in series["age"].values():
        np.testing.assert_array_equal(items[:, :, 1], np.broadcast_to(np.arange(HORIZON, 0, -1), items.shape[:2]))
    for measure in MEASURES:
        curves = metric_series(measure, series)
        limits = axis_limits(measure, curves)
        for mode, view in product(MODES, ("panels", "overall")):
            name = f"{mode}_{measure.stem}_{view}.png"
            render_plot(plots / name, mode, measure, curves, limits, grouped=view == "panels")
    export_summary(final / "recall_summary.csv", series, parameter_counts(final.parent / "manifest.csv"))
    link_report(final / "report.md")
    print(f"Wrote 20 PNGs and recall_summary.csv under {final}")


if __name__ == "__main__":
    main()
