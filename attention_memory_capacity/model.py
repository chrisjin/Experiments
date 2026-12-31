"""One head with a shared last-query training path and two readout masks."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def attention_weights(scores, name, visible=None, *, epsilon=1e-8, slope=0.01):
    if name == "softmax":
        if visible is not None:
            scores = scores.masked_fill(~visible, -torch.inf)
        return scores.softmax(dim=-1)

    if name == "linear":
        weights = scores
    elif name in ("relu", "normalized_relu"):
        weights = scores.relu()
    elif name in ("sigmoid", "normalized_sigmoid"):
        weights = scores.sigmoid()
    elif name == "leaky_relu":
        weights = F.leaky_relu(scores, negative_slope=slope)
    else:
        raise ValueError(f"Unknown attention function {name}")

    if visible is not None:
        weights = weights.masked_fill(~visible, 0.0)
    if name in ("normalized_relu", "normalized_sigmoid"):
        weights = weights / (weights.sum(dim=-1, keepdim=True) + epsilon)
    return weights


class Head(nn.Module):
    def __init__(self, initial, function, device, config):
        super().__init__()
        self.w_q, self.w_k, self.w_v = [
            nn.Parameter(weight.to(device=device, dtype=torch.float32).clone())
            for weight in initial
        ]
        self.divisor = math.sqrt(self.w_q.shape[1])
        self.function = function
        self.epsilon = config["attention_epsilon"]
        self.slope = config["leaky_relu_slope"]

    def weights(self, scores, visible=None):
        return attention_weights(
            scores, self.function, visible, epsilon=self.epsilon, slope=self.slope
        )

    def last_query(self, x):
        scores = ((x[-1:] @ self.w_q) @ (x @ self.w_k).T) / self.divisor
        weights = self.weights(scores)
        return weights @ (x @ self.w_v), scores, weights

    def projections(self, x):
        scores = ((x @ self.w_q) @ (x @ self.w_k).T) / self.divisor
        return scores, x @ self.w_v


def write_succeeded(predicted, target, probability, steps, threshold):
    # Compare the float32 probability to the float32 representation of the gate.
    return steps > 0 and predicted == target and probability >= threshold


def readout(logits, weights, labels):
    probabilities = logits.softmax(dim=-1)
    maxima, predictions = logits.max(dim=-1)  # The first maximum wins a tie.
    true_probabilities = probabilities.gather(1, labels[:, None]).squeeze(1)
    ties = (logits == maxima[:, None]).sum(dim=-1) > 1
    logit_norms = torch.linalg.vector_norm(logits, dim=-1)
    weight_norms = weights.abs().sum(dim=-1)
    return predictions, true_probabilities, predictions == labels, ties, logit_norms, weight_norms


@torch.no_grad()
def evaluate(head, x, labels, newest_logits, tolerance):
    scores, values = head.projections(x)
    visible = torch.ones_like(scores, dtype=torch.bool).tril()
    rows = {}
    differences = {}
    for mode, mask in (("causal", visible), ("full", None)):
        weights = head.weights(scores, mask)
        logits = weights @ values
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError(f"Nonfinite {mode} readout")
        torch.testing.assert_close(logits[-1:], newest_logits, **tolerance)
        differences[mode] = (logits[-1:] - newest_logits).abs().max().item()
        rows[mode] = [tensor.cpu().numpy() for tensor in readout(logits, weights, labels)]
    return rows, differences


def max_abs(tensors):
    return torch.stack([tensor.detach().abs().amax() for tensor in tensors])


def first_moments(parameters, optimizer):
    return [
        state["exp_avg"]
        for param in parameters
        if "exp_avg" in (state := optimizer.state.get(param, {}))
    ]
