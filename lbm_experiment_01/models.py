"""Causal mixers and paired, named parameter initialization."""
import math

import torch
from torch import nn
from torch.nn import functional as fn

from protocol import CONFIG, stable_seed

WIDTH = CONFIG["width"]
COUNTS = dict(zip("ABCDEFGHIJ", (16384, 16384, 24576, 16384, 12288,
                                  24576, 24576, 16384, 16384, 24576)))


def belief(u, v):
    plus, minus = u + v, u - v
    return 0.5 * (torch.logaddexp(plus, -plus) - torch.logaddexp(minus, -minus))


def lag_mask(length, start, device, inclusive=False):
    query = torch.arange(start, length, device=device)
    lag = query[:, None] - torch.arange(length, device=device)
    return lag, (lag >= 0 if inclusive else lag > 0)


def pair_reference(q, k, b, positions, valid, kind, start):
    """Small eager reference with query chunks for CPU and float64 checks."""
    length = b.size(1)
    lag, visible = lag_mask(length, start, b.device)
    outputs = []
    for offset in range(0, length - start, 8):
        section = slice(offset, offset + 8)
        mask = visible[section][None, :, :] & valid[:, None, :]
        relative = positions[(lag[section] - 1).clamp(0, 63)] if kind != "I" else 0
        interaction = relative
        if kind != "H":
            interaction = q[:, start + offset:start + offset + 8, None, :] * k[:, None, :, :]
            interaction = interaction + relative
        value = b[:, None, :, :]
        if kind == "F":
            message = interaction * value
        elif kind == "G":
            message = interaction.tanh() * value.tanh()
        else:
            message = belief(interaction, value)
        outputs.append(message.masked_fill(~mask[..., None], 0).sum(dim=2))
    return torch.cat(outputs, dim=1)


class Mixer(nn.Module):
    def __init__(self, kind, optimized=True):
        super().__init__()
        self.kind = kind
        self.optimized = optimized
        maps = {
            "A": "qkvo", "B": "qkvo", "C": "", "D": "", "E": "abo",
            "F": "qkabo", "G": "qkabo", "H": "abo", "I": "cabo", "J": "qkabo",
        }
        for name in maps[kind]:
            setattr(self, name, nn.Linear(WIDTH, WIDTH, bias=False))
        if kind == "C":
            self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
        if kind == "D":
            self.first = nn.Sequential(nn.Linear(WIDTH, WIDTH, bias=False), nn.SiLU(),
                                       nn.Linear(WIDTH, WIDTH, bias=False))
            self.second = nn.Sequential(nn.Linear(WIDTH, WIDTH, bias=False), nn.SiLU(),
                                        nn.Linear(WIDTH, WIDTH, bias=False))
        if kind in "FGHJ":
            self.positions = nn.Parameter(torch.zeros(64, WIDTH))
        count = sum(p.numel() for name, p in self.named_parameters() if "bias" not in name)
        if count != COUNTS[kind]:
            raise AssertionError((kind, count))

    def forward(self, x, valid, start):
        kind = self.kind
        query = x[:, start:]
        if kind == "A":
            if start == 0:
                value = fn.scaled_dot_product_attention(
                    self.q(x)[:, None], self.k(x)[:, None], self.v(x)[:, None],
                    is_causal=True,
                )[:, 0]
            else:
                _, visible = lag_mask(x.size(1), start, x.device, inclusive=True)
                mask = visible[None, None] & valid[:, None, None, :]
                value = fn.scaled_dot_product_attention(
                    self.q(query)[:, None], self.k(x)[:, None], self.v(x)[:, None],
                    attn_mask=mask,
                )[:, 0]
            return self.o(value), None
        if kind == "B":
            _, visible = lag_mask(x.size(1), start, x.device, inclusive=True)
            q = fn.elu(self.q(query)) + 1
            k = fn.elu(self.k(x)) + 1
            weights = (q @ k.transpose(-1, -2)).masked_fill(
                ~(visible[None] & valid[:, None, :]), 0)
            return self.o((weights @ self.v(x)) / (weights.sum(-1, keepdim=True) + 1e-6)), None
        if kind == "C":
            return self.gru(x)[0][:, start:], None
        if kind == "D":
            values = self.first(x).masked_fill(~valid[..., None], 0)
            return self.second(values.cumsum(dim=1)[:, start:]), None
        b = self.b(x)
        if kind == "E":
            values = b.masked_fill(~valid[..., None], 0)
            history = fn.pad(values[:, :-1].cumsum(1), (0, 0, 1, 0))[:, start:]
        else:
            q, k = b, b
            if kind == "I":
                q = k = self.c(x)
            elif kind != "H":
                q, k = self.q(x), self.k(x)
            positions = self.positions if kind != "I" else b.new_empty(0)
            if self.optimized and b.is_cuda and b.dtype == torch.float32:
                from pair_kernel import PairSum
                history = PairSum.apply(q, k, b, positions, valid, kind, start)
            else:
                history = pair_reference(q, k, b, positions, valid, kind, start)
        pre = self.a(query) + history
        activated = pre.tanh()
        return self.o(activated), (pre.detach(), activated.detach())


class Block(nn.Module):
    def __init__(self, kind, tier, optimized):
        super().__init__()
        self.tier = tier
        self.mixer = Mixer(kind, optimized)
        if tier >= 2:
            self.norm1 = nn.RMSNorm(WIDTH, eps=1e-5)
        if tier == 3:
            self.norm2 = nn.RMSNorm(WIDTH, eps=1e-5)
            hidden = CONFIG["ffn_width"]
            self.ffn_gate = nn.Linear(WIDTH, hidden, bias=False)
            self.ffn_up = nn.Linear(WIDTH, hidden, bias=False)
            self.ffn_down = nn.Linear(hidden, WIDTH, bias=False)

    def forward(self, x, valid, start):
        if self.tier == 1:
            return self.mixer(x, valid, start)
        mixed, stats = self.mixer(self.norm1(x), valid, start)
        x = x[:, start:] + mixed
        if self.tier == 3:
            normal = self.norm2(x)
            x = x + self.ffn_down(fn.silu(self.ffn_gate(normal)) * self.ffn_up(normal))
        return x, stats


class Model(nn.Module):
    def __init__(self, cell, vocab_size, optimized=True):
        super().__init__()
        self.synthetic = cell.dataset == "noise"
        if self.synthetic:
            self.encoder = nn.Linear(3, WIDTH, bias=False)
        else:
            self.encoder = nn.Embedding(vocab_size, WIDTH)
            self.absolute = nn.Embedding(64, WIDTH)
        self.blocks = nn.ModuleList(Block(cell.mixer, cell.tier, optimized)
                                    for _ in range(cell.depth))
        self.head = nn.Linear(WIDTH, 1 if self.synthetic else vocab_size)
        self.initialize(cell.dataset, cell.seed)

    def initialize(self, dataset, seed):
        with torch.no_grad():
            for module_name, module in self.named_modules():
                for name, param in module.named_parameters(recurse=False):
                    rng = torch.Generator().manual_seed(stable_seed(dataset, seed, module_name, name))
                    if isinstance(module, nn.GRU):
                        bound = 1 / math.sqrt(WIDTH)
                        param.uniform_(-bound, bound, generator=rng)
                    elif isinstance(module, nn.Embedding):
                        param.normal_(std=0.01 if module_name == "absolute" else 0.1, generator=rng)
                    elif isinstance(module, nn.Linear) and name == "weight":
                        nn.init.xavier_uniform_(param, generator=rng)
                    elif isinstance(module, nn.RMSNorm):
                        param.fill_(1)
                    else:
                        param.zero_()

    def parameter_counts(self):
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "mixers": sum(p.numel() for block in self.blocks for p in block.mixer.parameters()),
            "gru_biases": sum(p.numel() for name, p in self.named_parameters() if ".gru.bias" in name),
            "relative": sum(p.numel() for name, p in self.named_parameters() if name.endswith(".positions")),
            "absolute": 0 if self.synthetic else self.absolute.weight.numel(),
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "ffn": sum(p.numel() for name, p in self.named_parameters() if ".ffn_" in name),
            "norms": sum(p.numel() for name, p in self.named_parameters() if ".norm" in name),
            "head": sum(p.numel() for p in self.head.parameters()),
        }

    def forward(self, inputs, valid=None, query_only=None):
        if query_only is None:
            query_only = self.synthetic
        if valid is None:
            valid = torch.ones(inputs.shape[:2], dtype=torch.bool, device=inputs.device)
        # All data use a valid left prefix. Zero pad values before the causal blocks.
        x = self.encoder(inputs)
        if not self.synthetic:
            x = x + self.absolute.weight[:inputs.size(1)]
        x = x.masked_fill(~valid[..., None], 0)
        diagnostics = []
        states = []
        for index, block in enumerate(self.blocks):
            start = inputs.size(1) - 1 if query_only and index == len(self.blocks) - 1 else 0
            x, stats = block(x, valid, start)
            x = x.masked_fill(~valid[:, start:, None], 0)
            states.append(torch.isfinite(x).all())
            if stats is not None:
                pre, activated = stats
                states.append(torch.isfinite(pre).all())
                mask = valid[:, start:, None]
                diagnostics.append(torch.stack(((pre.square() * mask).sum(),
                                                ((activated.abs() > 0.99) & mask).sum(),
                                                mask.sum() * WIDTH)))
        return self.head(x), diagnostics, torch.stack(states).all()
