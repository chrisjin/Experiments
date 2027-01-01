from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "M": ("Correct keys", "Correct keys M"),
    "M_adj": ("Chance-adjusted correct keys", "Chance-adjusted keys"),
    "eta_M": ("Recall efficiency", "Adjusted keys per 1,000 parameters"),
    "eta_CE": ("Coding gain", "Bits per parameter"),
    "eta_Fano": ("Accuracy-based Fano estimate", "Bits per parameter"),
    "R_all": ("All-item recall by age", "Correct fraction"),
}
PANELS = ("Controls", "Post", "Pre", "Mix")
PALETTE = (
    "#171d25", "#66717f", "#95682f", "#7c4456", "#b83c40", "#a35975", "#653c7b",
    "#127763", "#38974e", "#658323", "#518f90", "#4666a1", "#2369b2", "#6949a2", "#447691", "#9c4ead",
)


def traces(rows, field, coordinate):
    values = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            values[(row["architecture"], row["seed"])].append((row[coordinate], row[field]))
    return {key: np.asarray(sorted(points)) for key, points in values.items()}


def means(values):
    points = defaultdict(list)
    for curve in values:
        for coordinate, value in curve:
            points[int(coordinate)].append(value)
    coordinates = sorted(points)
    return coordinates, [np.mean(points[coordinate]) for coordinate in coordinates]


class FigureSet:
    def __init__(self, directory, cfg):
        self.directory = directory
        (directory / "figures").mkdir(exist_ok=True)
        self.cfg = cfg
        self.names = cfg["architectures"]
        self.colors = dict(zip(self.names, PALETTE))
        self.index = []
        plt.rcParams.update({
            "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10,
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": "#e1e6eb", "grid.linewidth": 0.6,
            "axes.axisbelow": True, "legend.frameon": False, "axes.labelcolor": "#192636",
        })

    def label(self, architecture):
        spec = self.names[architecture]
        return f"{architecture} · {spec['name']} ({spec['P']:,})"

    def save(self, figure, name, label):
        path = f"figures/{name}.png"
        figure.savefig(self.directory / path, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        self.index.append((path, label))

    def draw(self, axis, curves, architectures, seed_lines=False):
        for architecture in architectures:
            group = [curve for (name, _), curve in curves.items() if name == architecture]
            if not group:
                continue
            color = self.colors[architecture]
            if seed_lines:
                for curve in group:
                    axis.plot(curve[:, 0], curve[:, 1], lw=0.85, alpha=0.23, color=color)
            x, y = means(group)
            axis.plot(x, y, lw=2.1, color=color, label=f"{self.label(architecture)} · {len(group)} seeds")

    @staticmethod
    def axis_format(axis, field, limit):
        if field == "M":
            axis.plot([1, limit], [1 / 16, limit / 16], color="#7e8892", ls="--", lw=1, label="Chance N/16")
        elif field == "R_all":
            axis.axhline(1 / 16, color="#7e8892", ls="--", lw=1, label="Chance 1/16")
            axis.set_ylim(-0.025, 1.025)
        else:
            axis.axhline(0, color="#7e8892", ls="--", lw=1)
        axis.set_xlim((0, max(1, limit - 1)) if field == "R_all" else (1, max(2, limit)))

    def mandatory(self, seed_rows, age_rows):
        checkpoints = [row for row in seed_rows if row["kind"] == "checkpoint" and row["N"] <= 512]
        age = [row for row in age_rows if row["age"] < 512]
        for mode in ("Causal", "Full"):
            for field, (title, ylabel) in METRICS.items():
                rows = age if field == "R_all" else checkpoints
                coordinate = "age" if field == "R_all" else "N"
                xlabel = "Age in subsequent attempted keys" if field == "R_all" else "Attempted keys"
                curves = traces([row for row in rows if row["mode"] == mode], field, coordinate)
                figure, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True, layout="constrained")
                for ax, panel in zip(axes.flat, PANELS):
                    members = ["Ref"] + [name for name in self.names if name != "Ref" and (
                        (panel == "Controls" and name in ("Gain", "Temp")) or name.startswith(panel)
                    )]
                    self.draw(ax, curves, members, seed_lines=True)
                    self.axis_format(ax, field, 512)
                    ax.set(title=panel, xlabel=xlabel, ylabel=ylabel)
                    if ax.get_legend_handles_labels()[0]:
                        ax.legend(loc="best", fontsize=8)
                figure.suptitle(f"{mode} · {title} by architecture family", fontsize=17)
                self.save(figure, f"{mode.lower()}_{field}_panels", f"{mode} {title}, four panels")
                figure, ax = plt.subplots(figsize=(15, 7), layout="constrained")
                self.draw(ax, curves, self.names)
                self.axis_format(ax, field, 512)
                ax.set(title=f"{mode} · {title}", xlabel=xlabel, ylabel=ylabel)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
                self.save(figure, f"{mode.lower()}_{field}_overview", f"{mode} {title}, overlaid means")

    def grid(self, panels, name, description, coordinate, xlabel, members=None):
        figure, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6), squeeze=False, layout="constrained")
        for axis, (rows, field, title, zero) in zip(axes.flat, panels):
            self.draw(axis, traces(rows, field, coordinate), self.names if members is None else members)
            axis.set(xlabel=xlabel, ylabel=title, title=title)
            if zero:
                axis.axhline(0, color="#7e8892", ls="--", lw=0.8)
        handles = {}
        for axis in axes.flat:
            curves, labels = axis.get_legend_handles_labels()
            handles.update(zip(labels, curves))
        if handles:
            figure.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=4, fontsize=8)
        self.save(figure, name, description)

    def supplemental(self, seed_rows, age_rows, coefficients, write_curves, contrast_rows):
        checkpoints = [row for row in seed_rows if row["kind"] == "checkpoint"]
        for mode in ("Causal", "Full"):
            ages = [row for row in age_rows if row["mode"] == mode]
            self.grid(
                [(ages, "R_passed", "Gate-passing recall", False), (ages, "coverage", "Gate-passing coverage", False)],
                f"{mode.lower()}_gate_age", f"{mode} gate-passing recall and coverage", "age", "Age in subsequent attempts"
            )
            rows = [row for row in checkpoints if row["mode"] == mode]
            self.grid([
                (rows, "raw_score_sd", "Visible raw-score SD", False),
                (rows, "base_entropy_bits", "Base attention entropy (bits)", False),
                (rows, "logit_l2", "Mean logit L2 norm", False),
            ], f"{mode.lower()}_scale", f"{mode} base attention and logit scale", "N", "Attempted keys")
            self.grid([
                (rows, "final_score_sd", "Final input score SD", False),
                (rows, "final_entropy_bits", "Final attention entropy (bits)", False),
            ], f"{mode.lower()}_final_attention", f"{mode} final-softmax scale and entropy", "N", "Attempted keys")
            self.grid([
                (rows, "effective_row_sum", "Effective row sum", True),
                (rows, "negative_mass", "Mean negative mass per row", True),
            ], f"{mode.lower()}_signed", f"{mode} post-softmax weights", "N", "Attempted keys")
        figure, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained", sharex=True)
        raw = [row for row in coefficients if row["kind"] == "seed"]
        for axis, field in zip(axes.flat, ("a", "b", "c", "g", "inverse_temperature", "a_plus_b")):
            self.draw(axis, traces(raw, field, "N"), self.names, seed_lines=True)
            for level in (-1, 0, 1):
                axis.axhline(level, c="#939ba4", ls="--", lw=0.7)
            axis.set(title=field.replace("_", " "), xlabel="Attempted keys", ylabel="Coefficient value")
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=7)
        self.save(figure, "coefficients", "Learned coefficients and effective scale")
        self.grid([
            (write_curves, "success_rate", "Cumulative gate success rate", False),
            (write_curves, "exhausted_rate", "Cumulative budget exhaustion rate", False),
            (write_curves, "updates", "Adam updates per attempt", False),
        ], "write_costs", "Gate success, exhaustion and update cost", "N", "Attempted keys")
        self.grid([
            (write_curves, "seconds", "Elapsed seconds per attempt", False),
            (write_curves, "evaluation_seconds", "Evaluation seconds per attempt", False),
        ], "runtime", "Measured worker runtime and evaluation overhead", "N", "Attempted keys")
        causal = {(r["architecture"], r["seed"], r["N"]): r for r in checkpoints if r["mode"] == "Causal"}
        differences = []
        for row in checkpoints:
            key = (row["architecture"], row["seed"], row["N"])
            if row["mode"] == "Full" and key in causal:
                differences.append({**row, **{metric: row[metric] - causal[key][metric] for metric in ("eta_M", "eta_CE")}})
        self.grid([
            (differences, "eta_M", "Full minus Causal recall efficiency", True),
            (differences, "eta_CE", "Full minus Causal coding gain", True),
        ], "full_minus_causal", "Paired Full minus Causal effects", "N", "Attempted keys")
        kept = [row for row in contrast_rows if row["period"] == "tail_385_512"
                and row["left_mode"] == row["right_mode"] == "Causal" and row["kind"] == "summary"]
        figure, axes = plt.subplots(1, 2, figsize=(14, 10), layout="constrained")
        for axis, metric in zip(axes, ("eta_M", "eta_CE")):
            rows = [row for row in kept if row["metric"] == metric and row["count"]]
            y = np.arange(len(rows))
            axis.errorbar([row["mean"] for row in rows], y, xerr=[row["sd"] or 0 for row in rows], fmt="o", color="#2369b2")
            axis.set_yticks(y, [f"{row['left']} − {row['right']} ({row['count']} pairs)" for row in rows])
            axis.invert_yaxis()
            axis.axvline(0, c="#939ba4", ls="--", lw=0.8)
            axis.set(xlabel=f"{METRICS[metric][0]} difference", title=f"{METRICS[metric][0]} · mean ± sample SD")
        self.save(figure, "paired_tail", "Prespecified Causal paired tail contrasts")
