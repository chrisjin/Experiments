"""Bias-free single-head scorers and paired initialization on the CPU."""

import os

import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURES = {
    "A1": (8, 2048), "A2": (9, 2176), "A3": (10, 2304),
    "B1": (8, 2048), "B2": (8, 2048), "B3": (8, 2048), "B4": (8, 2048),
    "C1": (8, 2176), "C2": (8, 2176), "C3": (8, 2304), "C4": (8, 2176),
    "D1": (8, 2184), "D2": (8, 2120), "D3": (8, 2184), "D4": (8, 2120),
}
STREAM_NAMES = (
    "inputs", "labels", "V", "Q8", "K8", "Qwide", "Kwide",
    "matched_U", "matched_D", "query_U", "query_D", "key_U", "key_D",
    "shared_U", "shared_D", "concat_U", "concat_w", "product_U", "product_w",
)


def configure():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def seed_mapping(seed):
    return {name: 10_000 * seed + i for i, name in enumerate(STREAM_NAMES, 1)}


def initial_weights(architecture, seed):
    width, _ = ARCHITECTURES[architecture]
    seeds = seed_mapping(seed)
    weights, sources = {}, {}

    def draw(name, source, fan_in, fan_out, columns=None):
        rng = torch.Generator(device="cpu").manual_seed(seeds[source])
        tensor = torch.randn(fan_in, fan_out, generator=rng, dtype=torch.float32) / fan_in ** 0.5
        weights[name] = tensor[:, :columns].contiguous().clone()
        sources[name] = {
            "stream": source, "seed": seeds[source], "draw_shape": [fan_in, fan_out],
            "columns": weights[name].shape[1],
        }

    wide = width > 8
    draw("Q", "Qwide" if wide else "Q8", 64, 10 if wide else 8, width)
    draw("K", "Kwide" if wide else "K8", 64, 10 if wide else 8, width)
    draw("V", "V", 64, 16)
    branches = {
        "C1": (("q", "matched"),), "C2": (("k", "matched"),),
        "C3": (("q", "query"), ("k", "key")), "C4": (("s", "shared"),),
    }
    for side, stream in branches.get(architecture, ()):
        for matrix in ("U", "D"):
            draw(f"{side}{matrix}", f"{stream}_{matrix}", 8, 8)
    if architecture in ("D1", "D3"):
        draw("U", "concat_U", 16, 8)
        draw("w", "concat_w", 8, 1)
    if architecture in ("D2", "D4"):
        draw("U", "product_U", 8, 8)
        draw("w", "product_w", 8, 1)
    return weights, sources


class Head(nn.Module):
    def __init__(self, architecture, initial, device):
        super().__init__()
        self.architecture = architecture
        self.width, expected = ARCHITECTURES[architecture]
        self.shapes = {name: tensor.shape for name, tensor in initial.items()}
        self.parameters_flat = nn.Parameter(torch.cat([p.flatten() for p in initial.values()]).to(device))
        assert sum(p.numel() for p in self.parameters()) == expected

    def weights(self):
        views = self.parameters_flat.split([shape.numel() for shape in self.shapes.values()])
        return {name: part.view(shape) for (name, shape), part in zip(self.shapes.items(), views)}

    def projections(self, queries, keys):
        p = self.weights()
        q, k, v = queries @ p["Q"], keys @ p["K"], keys @ p["V"]
        name = self.architecture
        if name in ("B1", "B3"):
            q = F.gelu(q)
        if name in ("B2", "B3"):
            k = F.gelu(k)
        if name == "B4":
            q, k = q + F.gelu(q), k + F.gelu(k)
        if name in ("C1", "C3", "C4"):
            side = "s" if name == "C4" else "q"
            q = q + F.gelu(q @ p[f"{side}U"]) @ p[f"{side}D"]
        if name in ("C2", "C3", "C4"):
            side = "s" if name == "C4" else "k"
            k = k + F.gelu(k @ p[f"{side}U"]) @ p[f"{side}D"]
        return q, k, v, p

    def scores(self, q, k, p):
        name = self.architecture
        if name in ("D1", "D3"):
            hidden = (q @ p["U"][:8])[:, None, :] + (k @ p["U"][8:])[None, :, :]
            learned = (F.gelu(hidden) @ p["w"]).squeeze(-1)
        if name in ("D2", "D4"):
            hidden = (q[:, None, :] * k[None, :, :]) @ p["U"]
            learned = (F.gelu(hidden) @ p["w"]).squeeze(-1)
        if name in ("D1", "D2"):
            return learned
        dot = q @ k.T / self.width ** 0.5
        return dot + learned if name in ("D3", "D4") else dot

    def newest(self, x):
        q, k, v, p = self.projections(x[-1:], x)
        scores = self.scores(q, k, p)
        return torch.softmax(scores, dim=1) @ v
