"""Seed traces, means, and coverage plotted from the same analysis snapshot."""

from collections import defaultdict
import io
import os

from storage import atomic_bytes


def render(output, config, tables, *, horizon):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    names, widths = config["functions"], config["widths"]
    colors = dict(zip(widths, plt.get_cmap("tab10").colors))
    seed_offset = {seed: (i - (len(config["seeds"]) - 1) / 2) * 0.09
                   for i, seed in enumerate(config["seeds"])}

    def panels(title, xlabel, ylabel):
        fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained", sharey=True)
        axes = axes.ravel()
        for axis, name in zip(axes, names):
            axis.set_title(name.replace("_", " ").title().replace("Relu", "ReLU"))
            axis.set_xlabel(xlabel)
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.2)
        axes[-1].axis("off")
        fig.suptitle(f"{title} | Final sweep at horizon {horizon}")
        return fig, dict(zip(names, axes)), axes[-1]

    def save(fig, name):
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=140)
        atomic_bytes(output / f"{name}.png", buffer.getvalue())
        plt.close(fig)

    def grouped(rows, keys):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[key] for key in keys)].append(row)
        return groups

    def trace_plot(title, file, rows, summary, x, metric, ylabel, *,
                   coverage=False, log_y=False, zero_line=False):
        xlabel = "Age in subsequent writes" if x == "age" else "Successful writes (N)"
        fig, axes, legend = panels(title, xlabel, ylabel)
        if not coverage:
            for (name, width, _), trace in grouped(rows, ("function", "width", "seed")).items():
                valid = [point for point in trace if point[metric] is not None]
                axes[name].plot([point[x] for point in valid], [point[metric] for point in valid],
                                color=colors[width], linewidth=0.55, alpha=0.18)
        summary_key = f"{metric}_seeds" if coverage else f"{metric}_mean"
        for (name, width), trace in grouped(summary, ("function", "width")).items():
            valid = [point for point in trace if point[summary_key] is not None]
            axes[name].plot([point[x] for point in valid], [point[summary_key] for point in valid],
                            color=colors[width], linewidth=1.3, marker=".", markersize=3,
                            markevery=max(1, len(valid) // 15))
        for axis in axes.values():
            if coverage:
                axis.set_ylim(-0.2, len(config["seeds"]) + 0.3)
                axis.set_yticks(range(len(config["seeds"]) + 1))
            if log_y:
                axis.set_yscale("log")
            if zero_line:
                axis.axhline(0, color="0.45", linewidth=0.8)
        legend.legend(handles=[Line2D([0], [0], color=colors[width], label=f"d = {width}")
                               for width in widths], loc="center", ncol=2, frameon=False)
        save(fig, file)

    for mode in ("causal", "full"):
        observations = [row for row in tables["recall"] if row["mode"] == mode]
        summary = [row for row in tables["recall_summary"] if row["mode"] == mode]
        for metric, label in (("R_old", "Old-item recall rate"), ("M", "Correct items"),
                              ("M_adjusted", "Chance-adjusted correct items")):
            trace_plot(f"{mode.title()} {label.lower()}", f"{mode}_{metric}", observations,
                       summary, "N", metric, label, zero_line=metric == "M_adjusted")
        trace_plot(f"{mode.title()} old-item recall coverage", f"{mode}_recall_coverage",
                   observations, summary, "N", "R_old", "Contributing seeds", coverage=True)
        ages = [row for row in tables["age"] if row["mode"] == mode]
        age_summary = [row for row in tables["age_summary"] if row["mode"] == mode]
        trace_plot(f"{mode.title()} recall by age", f"{mode}_age", ages, age_summary, "age",
                   "R_age", "Recall rate")
        trace_plot(f"{mode.title()} recall by age coverage", f"{mode}_age_coverage", ages,
                   age_summary, "age", "R_age", "Contributing seeds", coverage=True)

        for threshold in (100, 95):
            metric = f"C_{threshold}"
            title = f"{mode.title()} capacity at {threshold}% recall"
            fig, axes, legend = panels(title, "Q/K width (d)", "Writes before threshold")
            for row in tables["capacities"]:
                if row["mode"] != mode or row["stop_reason"] == "unstarted":
                    continue
                index = widths.index(row["width"]) + seed_offset[row["seed"]]
                censored = row[f"{metric}_right_censored"]
                write_fail = row[f"{metric}_cause"] == "write_failure"
                marker = "^" if censored else ("x" if write_fail else "o")
                axes[row["function"]].scatter(index, row[metric], marker=marker,
                                             color=colors[row["width"]], s=27)
            for axis in axes.values():
                axis.set_xticks(range(len(widths)), widths)
                axis.set_ylim(bottom=-0.5)
                axis.yaxis.set_major_locator(MaxNLocator(integer=True))
            legend.legend(handles=[
                Line2D([], [], color="0.3", linestyle="", marker="o", label="Recall crossing"),
                Line2D([], [], color="0.3", linestyle="", marker="x", label="Write failure"),
                Line2D([], [], color="0.3", linestyle="", marker="^", label="Censored lower bound"),
            ], loc="center", frameon=False)
            save(fig, f"{mode}_{metric}")

    trace_plot("Paired recall difference (full minus causal)", "paired_recall",
               tables["paired_visibility"], tables["paired_visibility_summary"], "N", "R",
               "Recall rate difference", zero_line=True)
    trace_plot("Paired recall coverage", "paired_coverage", tables["paired_visibility"],
               tables["paired_visibility_summary"], "N", "R", "Paired seeds", coverage=True)
    trace_plot("Updates required to write a new association", "writing_cost", tables["write_cost"],
               tables["write_cost_summary"], "N", "steps", "Adam updates", log_y=True)
    trace_plot("Writing cost coverage", "writing_coverage", tables["write_cost"],
               tables["write_cost_summary"], "N", "steps", "Contributing seeds", coverage=True)

    fig, axes, legend = panels("Write failures and observed prefixes", "Q/K width (d)", "Write position")
    for row in tables["status"]:
        if row["stop_reason"] == "unstarted":
            continue
        index = widths.index(row["width"]) + seed_offset[row["seed"]]
        failure = row["first_unwritable"]
        marker = "x" if failure is not None else ("s" if row["numerical_error_position"] else "o")
        value = failure or row["numerical_error_position"] or row["successful_writes"]
        axes[row["function"]].scatter(index, value, marker=marker, color=colors[row["width"]],
                                      s=24, alpha=0.85)
    for axis in axes.values():
        axis.set_xticks(range(len(widths)), widths)
        axis.set_yscale("symlog", linthresh=10)
        axis.set_ylim(bottom=-0.5)
    legend.legend(handles=[
        Line2D([], [], color="0.3", linestyle="", marker="x", label="First unwritable position"),
        Line2D([], [], color="0.3", linestyle="", marker="s", label="Numerical error position"),
        Line2D([], [], color="0.3", linestyle="", marker="o", label="Observed successful prefix"),
    ], loc="center", frameon=False)
    save(fig, "write_failures")
