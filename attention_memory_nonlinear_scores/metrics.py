"""Compact readout history and per-checkpoint recall and information metrics."""

import math
import zlib

import numpy as np


MODES = ("causal", "full")
ITEM_DTYPE = np.dtype([
    ("prediction", "u1"), ("correct", "?"), ("tie", "?"),
    ("p_true", "<f4"), ("log_p_true", "<f4"),
])


def encode(readouts):
    data = np.empty((2, len(readouts["causal"])), dtype=ITEM_DTYPE)
    for i, mode in enumerate(MODES):
        for j, name in enumerate(ITEM_DTYPE.names):
            data[i][name] = readouts[mode][:, j]
    return zlib.compress(data.tobytes(), level=1)


def decode(blob, n):
    return np.frombuffer(zlib.decompress(blob), dtype=ITEM_DTYPE).reshape(2, n)


def rate(correct, selected):
    count = int(selected.sum())
    return float(correct[selected].mean()) if count else None


def information(n, correct, ce, parameters):
    adjusted = (correct - n / 16) / (1 - 1 / 16)
    error = (n - correct) / n
    binary_entropy = -sum(p * math.log2(p) for p in (error, 1 - error) if p)
    return {
        "M_adj": adjusted, "eta_M": 1000 * adjusted / parameters, "CE": ce,
        "eta_CE": n * (4 - ce / math.log(2)) / parameters,
        "eta_Fano": n * (4 - binary_entropy - error * math.log2(15)) / parameters,
        "label_budget_ceiling": 4 * n / parameters,
    }


def recall(history, previous, prior_passed, parameters):
    correct = history["correct"]
    n, total = len(correct), int(correct.sum())
    old = correct[:-1]
    lost = int((previous & ~old).sum())
    recovered = int((~previous & old).sum())
    assert total == int(previous.sum()) + int(correct[-1]) - lost + recovered
    return {
        "M": total, "R": total / n, "R_old": float(old.mean()) if len(old) else None,
        "R_old_gate_passed": rate(old, prior_passed),
        "R_old_gate_missed": rate(old, ~prior_passed),
        "old_lost": lost, "old_recovered": recovered, "ties": int(history["tie"].sum()),
        **information(n, total, float(-history["log_p_true"].mean(dtype=np.float64)), parameters),
    }


def capacity(counts, threshold):
    for n, hits in enumerate(counts, 1):
        if 100 * hits < threshold * n:
            return {"value": n - 1, "right_censored": False, "crossing": n}
    return {"value": len(counts), "right_censored": True, "crossing": None}


def plateau(tail):
    first, second = float(np.mean(tail[:64])), float(np.mean(tail[64:]))
    mean = (first + second) / 2
    qualifies = abs(first - second) <= max(1, 0.05 * abs(mean))
    return {
        "tail_mean": mean, "first_half": first, "second_half": second,
        "plateau_status": "candidate" if qualifies else "unresolved",
        "steady": mean if qualifies else None,
    }


def age_curve(history, passed):
    size = len(history)
    all_hits = np.zeros(size, dtype=np.int64)
    gated_hits = np.zeros_like(all_hits)
    gated_items = np.zeros_like(all_hits)
    for idx, correct in enumerate(history, 1):
        eligible = passed[:idx][::-1]
        age_order = correct[::-1]
        all_hits[:idx] += age_order
        gated_hits[:idx] += age_order & eligible
        gated_items[:idx] += eligible
    return [
        (age, int(all_hits[age]), size - age, int(gated_hits[age]), int(gated_items[age]))
        for age in range(size)
    ]
