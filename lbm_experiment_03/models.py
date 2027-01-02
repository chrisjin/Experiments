"""Causal mixers and paired, named parameter initialization."""
import math

import torch
from torch import nn
from torch.nn import functional as fn

from protocol import BELIEF_MIXERS, CONFIG, MIXER_IMPLEMENTATIONS, stable_seed

WIDTH = CONFIG["width"]
COUNTS = {
    "A": 16384, "B": 16384, "C": 24576, "H": 16384, "J": 24576,
    "J0": 24640, "J01": 24640, "Jsqrt": 24576, "Jpow": 24640, "Jlin": 24576,
}

def belief(u, v):
    plus, minus = u + v, u - v
    return 0.5 * (torch.logaddexp(plus, -plus) - torch.logaddexp(minus, -minus))


def lag_mask(length, start, device, inclusive=False):
    query = torch.arange(start, length, device=device)
    lag = query[:, None] - torch.arange(length, device=device)
    return lag, (lag >= 0 if inclusive else lag > 0)


def pair_reference(q, k, b, positions, valid, kind, start, *, message_horizon=None, bypass=False):
    """Small eager reference with query chunks for CPU and float64 checks."""
    length = b.size(1)
    lag, visible = lag_mask(length, start, b.device)
    if message_horizon is not None:
        visible &= lag <= message_horizon
    outputs = []
    for offset in range(0, length - start, 8):
        section = slice(offset, offset + 8)
        mask = visible[section][None, :, :] & valid[:, None, :]
        # The sentinel holds zero and never indexes a nonhistorical table entry.
        table = torch.cat((positions[:63], positions.new_zeros(1, positions.size(1))))
        relative = table[torch.where(visible[section], lag[section] - 1, 63)]
        interaction = relative
        if kind != "H":
            interaction = q[:, start + offset:start + offset + 8, None, :] * k[:, None, :, :]
            interaction = interaction + relative
        value = b[:, None, :, :]
        message = interaction.tanh() * value.tanh() if bypass else belief(interaction, value)
        outputs.append(message.masked_fill(~mask[..., None], 0).sum(dim=2))
    return torch.cat(outputs, dim=1)


class Mixer(nn.Module):
    def __init__(self, kind, optimized=True):
        super().__init__()
        self.kind = kind
        self.optimized = optimized
        maps = {"A": "qkvo", "B": "qkvo", "C": "", "H": "abo"}
        for name in maps.get(kind, "qkabo"):
            setattr(self, name, nn.Linear(WIDTH, WIDTH, bias=False))
        if kind == "C":
            self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
        if kind in BELIEF_MIXERS:
            self.positions = nn.Parameter(torch.zeros(64, WIDTH))
        if kind in {"J0", "J01"}:
            self.alpha = nn.Parameter(torch.zeros(WIDTH))
        if kind == "Jpow":
            self.rho = nn.Parameter(torch.zeros(WIDTH))
        self.intervention = None
        self.position_horizon = None
        self.message_horizon = None
        self.probe = None
        count = sum(p.numel() for name, p in self.named_parameters() if "bias" not in name)
        if count != COUNTS[kind]:
            raise AssertionError((kind, count))

    def forward(self, x, valid, start, fully_valid=False):
        kind = self.kind
        query = x[:, start:]
        if kind == "A":
            if start == 0 and fully_valid:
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
        b = self.b(x)
        q, k = b, b
        kernel_kind = "H" if kind == "H" or self.intervention == "content" else "J"
        if kernel_kind == "J":
            q, k = self.q(x), self.k(x)
        alpha = getattr(self, "alpha", None)
        gated_q = q * alpha if alpha is not None and kernel_kind == "J" else q
        positions = self.positions if self.intervention != "position" else torch.zeros_like(self.positions)
        if self.position_horizon is not None:
            active_lags = torch.arange(len(positions), device=positions.device) < self.position_horizon
            positions = positions.masked_fill(~active_lags[:, None], 0)
        bypass = self.intervention == "atanh_bypass"
        if (self.optimized and b.is_cuda and b.dtype == torch.float32
                and self.message_horizon is None and not bypass):
            from pair_kernel import PairSum
            history = PairSum.apply(gated_q, k, b, positions, valid, kernel_kind, start)
        else:
            history = pair_reference(gated_q, k, b, positions, valid, kernel_kind, start,
                                     message_horizon=self.message_horizon, bypass=bypass)
        direct = self.a(query)
        scaled = history
        if kind in {"Jsqrt", "Jpow", "Jlin"}:
            length = fn.pad(valid[:, :-1].cumsum(1), (1, 0))[:, start:].clamp_min(1)
            exponent = self.rho.sigmoid() if kind == "Jpow" else 0.5
            scaled = history * torch.exp(-exponent * length[..., None].float().log())
        pre = direct + scaled
        activated = pre if kind == "Jlin" else pre.tanh()
        if self.probe is not None:
            self.probe.belief(self, valid, start, pre, history, scaled, direct, q, gated_q, k, b)
        return self.o(activated), (pre.detach(), activated.detach())



class Block(nn.Module):
    def __init__(self, kind, tier, optimized):
        super().__init__()
        if tier != 3:
            raise ValueError("Experiment 03 uses Tier 3")
        self.mixer = Mixer(kind, optimized)
        self.norm1 = nn.RMSNorm(WIDTH, eps=1e-5)
        self.norm2 = nn.RMSNorm(WIDTH, eps=1e-5)
        hidden = CONFIG["ffn_width"]
        self.ffn_gate = nn.Linear(WIDTH, hidden, bias=False)
        self.ffn_up = nn.Linear(WIDTH, hidden, bias=False)
        self.ffn_down = nn.Linear(hidden, WIDTH, bias=False)

    def forward(self, x, valid, start, fully_valid):
        mixed, stats = self.mixer(self.norm1(x), valid, start, fully_valid)
        residual = x[:, start:]
        if self.mixer.probe is not None:
            self.mixer.probe.residual(residual, mixed, valid[:, start:])
        x = residual + mixed
        normal = self.norm2(x)
        x = x + self.ffn_down(fn.silu(self.ffn_gate(normal)) * self.ffn_up(normal))
        return x, stats


class Model(nn.Module):
    def __init__(self, cell, vocab_size, optimized=True):
        super().__init__()
        self.synthetic = False
        self.encoder = nn.Embedding(vocab_size, WIDTH)
        self.absolute = nn.Embedding(64, WIDTH)
        self.mixer_codes = cell.mixers
        if len(self.mixer_codes) != cell.depth:
            raise ValueError("The ordered layout must match the configured depth")
        self.blocks = nn.ModuleList(Block(MIXER_IMPLEMENTATIONS[code], cell.tier, optimized)
                                    for code in self.mixer_codes)
        self.head = nn.Linear(WIDTH, vocab_size)
        self.initialize(cell.dataset, cell.seed)
        expected = CONFIG["expected_parameters"][cell.layout_id]
        if self.parameter_counts()["total"] != expected:
            raise AssertionError(f"Unexpected parameter count for layout {cell.layout_id}")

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
                    elif name == "alpha" and module.kind == "J01":
                        param.fill_(0.01)
                    else:
                        param.zero_()

    def parameter_counts(self):
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "mixers": sum(p.numel() for block in self.blocks for p in block.mixer.parameters()),
            "gru_biases": sum(p.numel() for name, p in self.named_parameters() if ".gru.bias" in name),
            "relative": sum(p.numel() for name, p in self.named_parameters() if name.endswith(".positions")),
            "absolute": self.absolute.weight.numel(),
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "ffn": sum(p.numel() for name, p in self.named_parameters() if ".ffn_" in name),
            "norms": sum(p.numel() for name, p in self.named_parameters() if ".norm" in name),
            "head": sum(p.numel() for p in self.head.parameters()),
        }

    def forward(self, inputs, valid=None, query_only=False, position_offset=0, fully_valid=False):
        if valid is None:
            fully_valid = True
            valid = torch.ones(inputs.shape[:2], dtype=torch.bool, device=inputs.device)
        # All data use a valid left prefix. Zero pad values before the causal blocks.
        x = self.encoder(inputs)
        x = x + self.absolute.weight[position_offset:position_offset + inputs.size(1)]
        x = x.masked_fill(~valid[..., None], 0)
        diagnostics = []
        states = []
        for index, block in enumerate(self.blocks):
            start = inputs.size(1) - 1 if query_only and index == len(self.blocks) - 1 else 0
            x, stats = block(x, valid, start, fully_valid)
            x = x.masked_fill(~valid[:, start:, None], 0)
            states.append(torch.isfinite(x).all())
            if stats is not None:
                pre, activated = stats
                states.append(torch.isfinite(pre).all())
                mask = valid[:, start:, None]
                if not self.training and block.mixer.kind != "Jlin":
                    diagnostics.append(torch.stack(((pre.square() * mask).sum(),
                                                    ((activated.abs() > 0.99) & mask).sum(),
                                                    mask.sum() * WIDTH)))
            elif not self.training:
                diagnostics.append(x.new_zeros(3))
        return self.head(x), diagnostics, torch.stack(states).all()
