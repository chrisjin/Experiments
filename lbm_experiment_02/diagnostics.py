"""Detached fixed-window probes and fixed-weight interventions."""
from contextlib import contextmanager
import math

import torch

from data import to_device
from metrics import evaluate

BINS = (("1–8", 1, 8), ("9–16", 9, 16), ("17–32", 17, 32), ("33–64", 33, 64), ("all", 1, 64))
HISTOGRAM_LIMIT = 8


class LayerProbe:
    def __init__(self, device):
        self.device = device
        self.reductions = {}
        self.distributions = {}

    def record(self, name, values, selection, lengths):
        for label, low, high in BINS:
            mask = selection & (lengths >= low) & (lengths <= high)
            points = torch.stack(((values * mask[..., None]).sum(), mask.sum() * values.size(-1))).double()
            key = label, name
            self.reductions[key] = self.reductions.get(key, 0) + points

    def residual(self, residual, mixed, valid):
        lengths = valid.long().cumsum(1)
        self.record("residual_rms", residual.square(), valid, lengths)
        self.record("mixer_rms", mixed.square(), valid, lengths)

    def distribution(self, name, values):
        if not values.numel():
            return
        counts = torch.histc(values, bins=32, min=-HISTOGRAM_LIMIT, max=HISTOGRAM_LIMIT)
        points = torch.stack((values.sum(), values.square().sum(), values.new_tensor(values.numel()),
                              (values < -HISTOGRAM_LIMIT).sum(), (values > HISTOGRAM_LIMIT).sum()))
        old = self.distributions.get(name)
        if old is None:
            self.distributions[name] = (points.double(), counts.double(), values.min(), values.max())
        else:
            self.distributions[name] = (old[0] + points, old[1] + counts,
                                        torch.minimum(old[2], values.min()), torch.maximum(old[3], values.max()))

    def belief(self, mixer, valid, start, pre, history, scaled, direct, q, gated_q, k, b):
        from models import belief

        lengths = valid.long().cumsum(1)[:, start:]
        for name, values in (("pre_rms", pre), ("unscaled_history_rms", history),
                             ("scaled_history_rms", scaled), ("direct_rms", direct)):
            self.record(name, values.square(), valid[:, start:], lengths)
        label = "hypothetical_saturation" if mixer.kind == "Jlin" else "saturation"
        self.record(label, pre.tanh().abs().gt(0.99), valid[:, start:], lengths)
        t, i = torch.tril_indices(valid.shape[1], valid.shape[1], offset=-1, device=self.device)
        for queries, keys in zip(t.split(512), i.split(512)):
            mask = valid[:, queries] & valid[:, keys]
            pos = mixer.positions[queries - keys - 1][None].expand(len(valid), -1, -1)
            relation = pos
            if mixer.kind != "H":
                raw = q[:, queries] * k[:, keys]
                effective = gated_q[:, queries] * k[:, keys]
                self.distribution("raw_qk", raw[mask])
                self.distribution("effective_content", effective[mask])
                relation = pos + effective
            val = b[:, keys]
            message = belief(relation, val)
            bounded = relation.tanh() * val.tanh()
            for name, values in (("position", pos), ("relation", relation), ("bounded_abs", bounded.abs()),
                                 ("message", message), ("belief_minus_bounded", message - bounded)):
                self.distribution(name, values[mask])

    def rows(self, layer):
        rows = {}
        for (length, name), points in self.reductions.items():
            total, count = points.tolist()
            if count:
                value = total / count
                row = rows.setdefault(length, {"type": "activation", "layer": layer,
                                              "visible_length": length, "channel_count": int(count)})
                row[name] = math.sqrt(value) if name.endswith("_rms") else value
        for row in rows.values():
            if row["residual_rms"]:
                row["mixer_to_residual_rms"] = row["mixer_rms"] / row["residual_rms"]
        yield from rows.values()
        for name, (points, histogram, minimum, maximum) in self.distributions.items():
            total, squared, count, under, over = points.tolist()
            yield {"type": "pair_distribution", "layer": layer, "signal": name, "count": int(count),
                   "mean": total / count, "rms": math.sqrt(squared / count),
                   "min": float(minimum), "max": float(maximum), "below_histogram": int(under),
                   "above_histogram": int(over), "histogram": [int(x) for x in histogram.tolist()],
                   "histogram_min": -HISTOGRAM_LIMIT, "histogram_max": HISTOGRAM_LIMIT}


@torch.no_grad()
def probe(model, task, device, windows):
    probes = [LayerProbe(device) for _ in model.blocks]
    previous = model.training
    model.eval()
    try:
        for block, diagnostic in zip(model.blocks, probes):
            block.mixer.probe = diagnostic
        for (inputs, _, valid), _ in task.eval_batches("validation", 16, windows):
            model(*to_device((inputs, valid), device))
    finally:
        for block in model.blocks:
            block.mixer.probe = None
        model.train(previous)
    rows = [row for layer, diagnostic in enumerate(probes, 1) for row in diagnostic.rows(layer)]
    for label, _, _ in BINS:
        layers = [row for row in rows if row.get("visible_length") == label]
        if not layers:
            continue
        global_row = {"type": "activation", "layer": "mean", "visible_length": label,
                      "layers": len(layers), "channel_count": sum(row["channel_count"] for row in layers)}
        for name in ("pre_rms", "unscaled_history_rms", "scaled_history_rms", "direct_rms",
                     "residual_rms", "mixer_rms", "mixer_to_residual_rms", "saturation",
                     "hypothetical_saturation"):
            if name in layers[0]:
                global_row[name] = sum(row[name] for row in layers) / len(layers)
        rows.append(global_row)
    for layer, block in enumerate(model.blocks, 1):
        positions = getattr(block.mixer, "positions", None)
        if positions is not None:
            for lag, norm in enumerate(positions[:63].norm(dim=1).tolist(), 1):
                rows.append({"type": "position_norm", "layer": layer, "lag": lag, "l2_norm": norm})
    return rows


@torch.no_grad()
def gate_snapshot(model, step, gradients):
    rows = []
    for layer, block in enumerate(model.blocks, 1):
        mixer = block.mixer
        for name in ("alpha", "rho"):
            parameter = getattr(mixer, name, None)
            if parameter is None:
                continue
            vector = parameter.sigmoid() if name == "rho" else parameter
            values = vector.detach().cpu()
            rows.append({"step": step, "layer": layer, "gate": "beta" if name == "rho" else name,
                         "values": values.tolist(), "positive": int(values.gt(0).sum()),
                         "negative": int(values.lt(0).sum()), "mean_abs": float(values.abs().mean()),
                         "quantiles_0_25_50_75_100": torch.quantile(
                             values, values.new_tensor([0, .25, .5, .75, 1])).tolist(),
                         "data_gradient_l2": gradients.get((layer, name))})
    return rows


@torch.no_grad()
def layer_gradients(model, step):
    rows, gate_gradients = [], {}
    for layer, block in enumerate(model.blocks, 1):
        groups = {}
        for name, parameter in block.named_parameters():
            if parameter.grad is None:
                continue
            component = name.split(".")[1] if name.startswith("mixer.") else name.split(".")[0]
            group = "ffn" if component.startswith("ffn_") else component
            norm = parameter.grad.detach().square().sum()
            groups[group] = groups.get(group, 0) + norm
        values = torch.stack(list(groups.values()))
        norms = values.sqrt().tolist()
        rows.append({"type": "gradient", "step": step, "layer": layer, "gradient_l2": float(values.sum().sqrt()),
                     **{f"{name}_gradient_l2": norm for name, norm in zip(groups, norms)}})
        for name, norm in zip(groups, norms):
            if name in {"alpha", "rho"}:
                gate_gradients[layer, name] = norm
    return rows, gate_gradients


@contextmanager
def ablated(model, term):
    initial = model.training
    try:
        for block in model.blocks:
            block.mixer.intervention = term
        yield
    finally:
        for block in model.blocks:
            block.mixer.intervention = None
        model.train(initial)


def content_ablation(model, cell, task, intact, device, batch, limit):
    if cell.mixer not in {"J", "J0", "J01"}:
        return []
    rows = []
    for term in ("content", "position"):
        with ablated(model, term):
            measured, *_ = evaluate(model, task, "test", device, batch, limit=limit, diagnostics=False)
        if measured["count"] != intact["count"]:
            raise AssertionError("Ablation and intact test coverage differ")
        rows.append({"removed": term, "intact_ce": intact["ce"], **measured,
                     "delta_ce": measured["ce"] - intact["ce"]})
    return rows
