import hashlib
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn


def configure_cuda(expected_device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != expected_device:
        raise RuntimeError(f"Expected one {expected_device} on CUDA device 0")


def tensor_hash(*values):
    digest = hashlib.sha256()
    for tensor in values:
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f"{tuple(tensor.shape)} {tensor.dtype}\n".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def data_seed(config, seed):
    return config["data_seed_base"] + seed


def init_seed(config, architecture, seed):
    return config["init_seed_base"] + 1024 * architecture["init_group"] + seed


def generate_data(config, seed):
    random = torch.Generator(device="cpu").manual_seed(data_seed(config, seed))
    items = config["max_items"]
    keys = torch.randn(items, config["input_dim"], generator=random, dtype=torch.float32)
    labels = torch.randint(config["classes"], (items,), generator=random, dtype=torch.int64)
    return keys, labels


class Attention(nn.Module):
    def __init__(self, config, random):
        super().__init__()
        d = config["input_dim"]
        qk = config["attention_qk_dim"]
        self.scale = 1 / math.sqrt(qk)
        self.q, self.k, self.v = (
            nn.Parameter(torch.randn(d, width, generator=random, dtype=torch.float32) / math.sqrt(d))
            for width in (qk, qk, config["classes"])
        )

    def forward(self, keys, *, full=False):
        q, k, v = keys @ self.q, keys @ self.k, keys @ self.v
        scores = (q @ k.T) * self.scale
        if not full:
            scores = scores.masked_fill(
                torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf
            )
        return scores.softmax(dim=-1) @ v

    def latest(self, keys, current, visible):
        q, k, v = current @ self.q, keys @ self.k, keys @ self.v
        scores = ((q @ k.T) * self.scale).masked_fill(~visible, -torch.inf)
        return scores.softmax(dim=-1) @ v

    def states(self, keys):
        return [keys @ self.q, keys @ self.k, keys @ self.v]


class MLP(nn.Module):
    def __init__(self, config, architecture, random):
        super().__init__()
        d = config["input_dim"]
        h = architecture["width"]
        k = architecture["transforms"]
        self.residual = architecture["family"] == "residual"
        shapes = [(d, h)] + [(h, h)] * k + [(h, config["classes"])]
        scales = [1 / math.sqrt(d)] + [math.sqrt(2 / h)] * (k + 1)
        self.weights = nn.ParameterList(
            nn.Parameter(torch.randn(shape, generator=random, dtype=torch.float32) * scale)
            for shape, scale in zip(shapes, scales)
        )

    def states(self, keys):
        hidden = keys @ self.weights[0]
        states = [hidden]
        for weight in self.weights[1:-1]:
            transformed = hidden.relu() @ weight
            hidden = (hidden + transformed) * (1 / math.sqrt(2)) if self.residual else transformed
            states.append(hidden)
        return states

    def forward(self, keys):
        return self.states(keys)[-1].relu() @ self.weights[-1]


def make_model(config, name, seed):
    architecture = config["architectures"][name]
    random = torch.Generator(device="cpu").manual_seed(init_seed(config, architecture, seed))
    model = (
        Attention(config, random)
        if architecture["family"] == "attention"
        else MLP(config, architecture, random)
    )
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == architecture["parameters"]
    return model
