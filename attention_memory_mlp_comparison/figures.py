from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

PALETTE = ("#202024", "#8c2d91", "#165aa7", "#6aa9e6", "#a83b14",
           "#ef8953", "#1b7449", "#69af72", "#946400", "#dba928")
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def bounds(values, baseline=None):
    scores = list(values)
    if baseline is not None:
        scores.append(baseline)
    if not scores:
        return 0, 1
    low, high = min(scores), max(scores)
    margin = (high - low) * .08 or max(.1, abs(high) * .08)
    return low - margin, high + margin


class Figure:
    def __init__(self, title, subtitle, size=(1400, 800)):
        self.image = Image.new("RGB", size, "#ffffff")
        self.draw = ImageDraw.Draw(self.image, "RGBA")
        self.text(68, 45, title, 37, bold=True)
        self.text(70, 103, subtitle, 20, color="#4b5563")

    def text(self, x, y, text, size=18, *, color="#171b25", bold=False, anchor="la"):
        self.draw.text((x, y), str(text), fill=color, font=font(size, bold), anchor=anchor)

    def legend(self, labels, *, x=1140, y=190, width=140, columns=1):
        for index, (label, color) in enumerate(labels):
            dx = x + width * (index % columns)
            dy = y + 31 * (index // columns)
            self.draw.line((dx, dy + 9, dx + 24, dy + 9), fill=color, width=5)
            self.text(dx + 33, dy, label, 16)

    def axes(self, region, xlim, ylim, x_ticks, y_label, *, x_label="", baseline=None):
        x0, y0, x1, y1 = region
        x_low, x_high = xlim
        y_low, y_high = ylim

        def point(x, y):
            return x0 + (x - x_low) * (x1 - x0) / (x_high - x_low), y1 - (y - y_low) * (y1 - y0) / (y_high - y_low)

        for value in np.linspace(y_low, y_high, 6):
            _, y = point(x_low, value)
            self.draw.line((x0, y, x1, y), fill="#e1e5ea", width=1)
            self.text(x0 - 11, y, f"{value:.3g}", 15, anchor="rm")
        for value, label in x_ticks:
            x, _ = point(value, y_low)
            self.draw.line((x, y1, x, y1 + 5), fill="#65717e", width=1)
            self.text(x, y1 + 13, label, 15, anchor="mt")
        self.draw.line((x0, y0, x0, y1, x1, y1), fill="#65717e", width=2)
        self.text(x0, y0 - 31, y_label, 17, bold=True)
        if x_label:
            self.text((x0 + x1) / 2, y1 + 52, x_label, 17, anchor="mt")
        if baseline is not None:
            _, y = point(x_low, baseline)
            for x in range(x0, x1, 18):
                self.draw.line((x, y, min(x + 10, x1), y), fill="#565d68", width=2)
        return point

    def line(self, point, values, color, width=3):
        series = [point(x, y) for x, y in values]
        if len(series) > 1:
            self.draw.line(series, fill=color, width=width, joint="curve")
        elif series:
            x, y = series[0]
            self.draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)

    def band(self, point, values, color):
        if len(values) < 2:
            return
        polygon = [point(x, y + sd) for x, y, sd in values]
        polygon += [point(x, y - sd) for x, y, sd in reversed(values)]
        self.draw.polygon(polygon, fill=ImageColor.getrgb(color) + (43,))

    def save(self, output, name):
        self.image.save(output / name)


def make_figures(output, config, summary, endpoints, writes, age):
    names = list(config["architectures"])
    colors = dict(zip(names, PALETTE))
    groups = defaultdict(list)
    for row in summary:
        if row["summary_type"] == "checkpoint" and row["mode"] == "causal_or_independent":
            groups[row["architecture"]].append(row)
    if not groups:
        return []
    figures = []
    n_max = config["max_items"]
    interval = max(1, n_max // 4)
    checkpoint_ticks = [(1, "1")] + [(n, str(n)) for n in range(interval, n_max + 1, interval) if n > 1]
    metrics = [
        ("m", "Correctly recalled items", "Correct items", None),
        ("m_adj", "Chance-adjusted recall count", "Equivalent keys", 0),
        ("recall", "Recall among all attempted keys", "Fraction correct", 1 / config["classes"]),
        ("eta_m", "Parameter-normalized recall", "Equivalent keys per 1,000 parameters", None),
        ("eta_ce", "Coding gain relative to uniform prediction", "Bits per parameter", 0),
    ]
    for metric, title, axis, baseline in metrics:
        values = [row[f"{metric}_mean"] for group in groups.values() for row in group]
        figure = Figure(title, "Primary evaluation. Pointwise means across available seeds. Dashed line shows chance when applicable.")
        point = figure.axes((110, 200, 1095, 700), (1, n_max), bounds(values, baseline),
                            checkpoint_ticks, axis, x_label="Attempted writes", baseline=baseline)
        for name in names:
            figure.line(point, [(r["n"], r[f"{metric}_mean"]) for r in groups[name]], colors[name])
        figure.legend([(name, colors[name]) for name in names])
        filename = f"{metric}_curves.png"
        figure.save(output, filename)
        figures.append((filename, title))
    figure = Figure("Matched plain and residual MLPs",
                    "Causal attention appears in each panel. Shaded regions show one sample SD across seeds.", (1400, 1160))
    y = bounds([
        row["eta_m_mean"] + offset * (row["eta_m_sd"] or 0)
        for group in groups.values() for row in group for offset in (-1, 1)
    ])
    for index, layer in enumerate((2, 3, 4, 7)):
        plain, residual = f"MLP{layer}", f"RES{layer}"
        dx, dy = 650 * (index % 2), 464 * (index // 2)
        label = f"{plain} / {residual} · width {config['architectures'][plain]['width']}"
        point = figure.axes((106 + dx, 191 + dy, 660 + dx, 504 + dy), (1, n_max), y, checkpoint_ticks, label,
                            x_label="Attempted writes")
        for name in ("ATTN", plain, residual):
            values = [(r["n"], r["eta_m_mean"], r["eta_m_sd"] or 0) for r in groups[name]]
            figure.band(point, values, colors[name])
            figure.line(point, [(x, mean) for x, mean, _ in values], colors[name])
        figure.legend([(name, colors[name]) for name in ("ATTN", plain, residual)],
                      x=121 + dx, y=566 + dy, width=125, columns=3)
    figure.save(output, "matched_pairs.png")
    figures.append(("matched_pairs.png", "Matched primary retention in equivalent keys per 1,000 parameters"))
    tail = defaultdict(list)
    for row in endpoints:
        if row["mode"] == "causal_or_independent" and "tail_eta_m" in row:
            tail[row["architecture"]].append(row)
    if tail:
        figure = Figure("Late-interval retention by seed",
                        f"Checkpoints {config['tail_start']}–{n_max}. Circles show seeds and bars show the seed mean.")
        ranked = sorted(tail, key=lambda name: np.mean([r["tail_eta_m"] for r in tail[name]]), reverse=True)
        point = figure.axes((112, 200, 1300, 700), (-.5, len(ranked) - .5),
                            bounds(r["tail_eta_m"] for rows in tail.values() for r in rows),
                            list(enumerate(ranked)), "Equivalent keys per 1,000 parameters")
        for index, name in enumerate(ranked):
            mean = np.mean([row["tail_eta_m"] for row in tail[name]])
            x, y = point(index, mean)
            figure.draw.line((x - 27, y, x + 27, y), fill="#202024", width=4)
            for row in tail[name]:
                x, y = point(index + (row["seed"] - 2) * .075, row["tail_eta_m"])
                figure.draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colors[name], outline="#202024")
        figure.save(output, "tail_by_seed.png")
        figures.append(("tail_by_seed.png", "Primary endpoint with individual paired seeds"))
    pooled_writes = {row["architecture"]: row for row in writes if row["seed"] == "all"}
    figure = Figure("New-item writing cost and gate success",
                    "Pooled over committed attempts. The success rate includes all budget exhaustions.", (1400, 790))
    for index, (metric, axis, ylim) in enumerate((
        ("mean_updates", "Mean Adam updates per attempt", (0, max(r["mean_updates"] for r in pooled_writes.values()) * 1.12)),
        ("success_rate", "Fraction of attempts passing gate", (0, 1.05)),
    )):
        dx = index * 662
        point = figure.axes((102 + dx, 210, 664 + dx, 685), (-.5, 9.5), ylim, list(enumerate(names)), axis)
        for position, name in enumerate(names):
            if name in pooled_writes:
                x1, high = point(position + .31, pooled_writes[name][metric])
                x0, base = point(position - .31, 0)
                figure.draw.rectangle((x0, high, x1, base), fill=colors[name])
    figure.save(output, "write_cost.png")
    figures.append(("write_cost.png", "Mean optimizer cost and gate success by architecture"))
    binned = defaultdict(list)
    for row in age:
        if row["mode"] == "causal_or_independent":
            binned[row["architecture"], row["age_start"]].append(row["recall"])
    edges = config["age_edges"]
    bins = [(index, str(low) if high == low + 1 else f"{low}–{high - 1}")
            for index, (low, high) in enumerate(zip(edges, edges[1:]))]
    figure = Figure("Recall by association age",
                    "Equal-weight mean of per-seed bin recall. Each age is the number of subsequent attempts.")
    point = figure.axes((110, 200, 1095, 700), (0, len(bins) - 1), (0, 1), bins,
                        "Fraction correct", x_label="Age bin in attempted writes", baseline=1 / config["classes"])
    for name in names:
        series = [(i, float(np.mean(binned[name, low]))) for i, low in enumerate(edges[:-1]) if binned[name, low]]
        figure.line(point, series, colors[name])
    figure.legend([(name, colors[name]) for name in names])
    figure.save(output, "recall_by_age.png")
    figures.append(("recall_by_age.png", "Age-binned recall, with denominators in age_summary.csv"))
    return figures
