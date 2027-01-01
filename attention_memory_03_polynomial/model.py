import math

import torch
from torch import nn


SCALE = math.sqrt(8)
NEWEST_EQUAL = {"Ref", "Gain", "Temp", "Mix1", "Mix2", "Mix3", "MixK"}
FINAL_SOFTMAX = {"Temp", "Pre1", "Pre2", "Pre3", "Pre4", "Mix1", "Mix2", "Mix3", "Mix4", "MixK"}
ROW_WEIGHT_DIAGNOSTICS = {"Gain", "Post1", "Post2", "Post3", "Post4"}


def visible_softmax(scores, mask):
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    return scores.softmax(dim=-1)


class Attention(nn.Module):
    def __init__(self, architecture, specification, initial, device, dtype):
        super().__init__()
        self.architecture = architecture
        self.scalar_names = tuple(specification["scalars"])
        pieces = [torch.as_tensor(initial[name]).reshape(-1) for name in ("W_Q", "W_K", "W_V")]
        pieces.append(torch.tensor(list(specification["scalars"].values()), dtype=dtype))
        self.weights = nn.Parameter(torch.cat(pieces).to(device=device, dtype=dtype))
        assert sum(p.numel() for p in self.parameters()) == specification["P"]

    def project(self, x):
        q, k, v, _ = self.weights.split((512, 512, 1024, len(self.scalar_names)))
        return x @ q.view(64, 8), x @ k.view(64, 8), x @ v.view(64, 16)

    def coefficients(self):
        return dict(zip(self.scalar_names, self.weights[2048:].unbind()))

    def coefficient_record(self):
        with torch.no_grad():
            values = dict(zip(self.scalar_names, self.weights[2048:].tolist()))
        effective = dict(values)
        if "u" in values:
            effective = {"inverse_temperature": math.exp(values["u"])}
        if "b" in values:
            effective["a_plus_b"] = values["a"] + values["b"]
        if "c" in values:
            effective["a_plus_b_plus_c"] = effective["a_plus_b"] + values["c"]
        return {"raw": values, "effective": effective}

    def forward(self, x, mask, newest=False):
        return self.from_projections(*self.project(x), mask, newest)[0]

    def from_projections(self, q, k, v, mask, newest=False, raw_scores=None, block=512):
        architecture = self.architecture
        coeff = self.coefficients()
        earlier_attention = architecture.startswith("Post") or architecture == "Mix4"
        all_scores = not newest or earlier_attention or architecture.startswith("Pre")
        q_last = q[-1:] if newest else q
        raw = raw_scores if raw_scores is not None else (q if all_scores else q_last) @ k.T / SCALE
        last_mask = None if newest else mask
        scores = raw[-1:] if newest else raw
        base = None
        if architecture in {"Ref", "Gain"} or architecture.startswith(("Post", "Mix")) or not newest:
            base = visible_softmax(raw, mask if all_scores else last_mask)
        final_scores = None
        final_weights = None

        if architecture == "Ref":
            logits = (base[-1:] if newest else base) @ v
        elif architecture == "Gain":
            logits = coeff["g"] * ((base[-1:] if newest else base) @ v)
        elif architecture == "Temp":
            final_scores = coeff["u"].exp() * scores
        elif architecture.startswith("Post"):
            last = base[-1:] if newest else base
            y1 = base @ v
            y2 = last @ y1
            y1_output = y1[-1:] if newest else y1
            if architecture == "Post1":
                logits = y2
            elif architecture == "Post2":
                logits = 2 * y1_output - y2
            else:
                logits = coeff["a"] * y1_output + coeff["b"] * y2
                if architecture == "Post4":
                    logits = logits + coeff["c"] * (last @ (base @ y1) if newest else base @ y2)
        elif architecture.startswith("Pre"):
            visible = raw if mask is None else raw.masked_fill(~mask, 0)
            if newest:
                squared = visible[-1:] @ visible
            else:
                squared = torch.cat([rows @ visible for rows in visible.split(block, dim=0)])
            if newest or mask is None:
                count = q.shape[0]
            else:
                count = torch.arange(1, q.shape[0] + 1, device=q.device, dtype=q.dtype)[:, None]
            divisor = count if architecture == "Pre4" else (
                count.sqrt() if isinstance(count, torch.Tensor) else math.sqrt(count)
            )
            second = squared / divisor
            if architecture == "Pre1":
                final_scores = second
            elif architecture == "Pre2":
                final_scores = 2 * scores - second
            else:
                final_scores = coeff["a"] * scores + coeff["b"] * second
        else:
            last = base[-1:] if newest else base
            if architecture == "MixK":
                queries = coeff["a"] * q_last + coeff["b"] * (last @ k)
            elif architecture == "Mix4":
                q1 = base @ q
                queries = coeff["a"] * q_last + coeff["b"] * (q1[-1:] if newest else q1)
                queries = queries + coeff["c"] * (last @ q1)
            else:
                q1 = last @ q
                if architecture == "Mix1":
                    queries = q1
                elif architecture == "Mix2":
                    queries = 2 * q_last - q1
                else:
                    queries = coeff["a"] * q_last + coeff["b"] * q1
            final_scores = queries @ k.T / SCALE

        if final_scores is not None:
            final_weights = visible_softmax(final_scores, last_mask)
            logits = final_weights @ v
        return logits, (raw, base, final_scores, final_weights)

    def row_weights(self, base):
        architecture = self.architecture
        coeff = self.coefficients()
        if architecture == "Gain":
            return coeff["g"] * base
        square = base @ base
        if architecture == "Post1":
            return square
        if architecture == "Post2":
            return 2 * base - square
        result = coeff["a"] * base + coeff["b"] * square
        if architecture == "Post4":
            result = result + coeff["c"] * (square @ base)
        return result


def dense_reference(model, x, causal):
    """Independent dense implementation used only by the correctness suite."""
    flat = model.weights
    projection_q = x.mm(flat[:512].reshape(64, 8))
    projection_k = x.mm(flat[512:1024].reshape(64, 8))
    projection_v = x.mm(flat[1024:2048].reshape(64, 16))
    scores = projection_q.mm(projection_k.transpose(0, 1)) / (8 ** 0.5)
    n = x.shape[0]
    visible = torch.tensor(
        [[not causal or j <= i for j in range(n)] for i in range(n)], device=x.device
    )

    def normalize(matrix):
        return torch.where(visible, matrix, -torch.inf).softmax(1)

    attention = normalize(scores)
    restricted = torch.where(visible, scores, 0)
    square = restricted.mm(restricted)
    counts = visible.sum(1, keepdim=True).to(scores.dtype)
    h_sqrt = square / counts.sqrt()
    h_mean = square / counts
    j = attention.mm(scores)
    j2 = attention.mm(j)
    d = attention.mm(projection_k).mm(projection_k.T) / (8 ** 0.5)
    a2 = attention.mm(attention)
    a3 = a2.mm(attention)
    scalars = flat[2048:]
    architecture = model.architecture
    if architecture == "Ref":
        weights = attention
    elif architecture == "Gain":
        weights = scalars[0] * attention
    elif architecture == "Temp":
        weights = normalize(scalars[0].exp() * scores)
    elif architecture == "Post1":
        weights = a2
    elif architecture == "Post2":
        weights = 2 * attention - a2
    elif architecture == "Post3":
        weights = scalars[0] * attention + scalars[1] * a2
    elif architecture == "Post4":
        weights = scalars[0] * attention + scalars[1] * a2 + scalars[2] * a3
    elif architecture == "Pre1":
        weights = normalize(h_sqrt)
    elif architecture == "Pre2":
        weights = normalize(2 * scores - h_sqrt)
    elif architecture == "Pre3":
        weights = normalize(scalars[0] * scores + scalars[1] * h_sqrt)
    elif architecture == "Pre4":
        weights = normalize(scalars[0] * scores + scalars[1] * h_mean)
    elif architecture == "Mix1":
        weights = normalize(j)
    elif architecture == "Mix2":
        weights = normalize(2 * scores - j)
    elif architecture == "Mix3":
        weights = normalize(scalars[0] * scores + scalars[1] * j)
    elif architecture == "Mix4":
        weights = normalize(scalars[0] * scores + scalars[1] * j + scalars[2] * j2)
    elif architecture == "MixK":
        weights = normalize(scalars[0] * scores + scalars[1] * d)
    else:
        raise ValueError(architecture)
    terms = dict(S=scores, H=square, Hs=h_sqrt, Hm=h_mean, A=attention, J=j, J2=j2, D=d)
    return weights.mm(projection_v), weights, terms
