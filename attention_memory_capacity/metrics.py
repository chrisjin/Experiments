"""Storage format and boundary conventions for the two recall histories."""

import zlib

import numpy as np


MODES = ("causal", "full")
ITEM_DTYPE = np.dtype([
    ("prediction", "u1"), ("p_true", "<f4"), ("correct", "?"), ("tie", "?")
])


def encode(rows):
    record = np.empty((len(MODES), len(rows["causal"][0])), dtype=ITEM_DTYPE)
    for index, mode in enumerate(MODES):
        for key, array in zip(ITEM_DTYPE.names, rows[mode]):
            record[index][key] = array
    return zlib.compress(record.tobytes(), level=1)


def decode(blob, position):
    return np.frombuffer(zlib.decompress(blob), dtype=ITEM_DTYPE).reshape(len(MODES), position)


def recall_counts(correct, previous):
    position = len(correct)
    total = int(correct.sum())
    prior_correct = int(previous.sum())
    old = correct[:-1]
    lost = int((previous & ~old).sum())
    recovered = int((~previous & old).sum())
    return {
        "M": total,
        "R": total / position,
        "R_old": int(old.sum()) / len(old) if len(old) else None,
        "previously_correct_old": prior_correct,
        "old_lost": lost,
        "old_loss_rate": lost / prior_correct if prior_correct else None,
        "old_recovered": recovered,
    }


def capacity(counts, threshold_percent, stop_reason):
    horizon = len(counts)
    for n, correct in enumerate(counts, start=1):
        if 100 * correct < threshold_percent * n:
            return {
                "value": n - 1, "cause": "recall_failure",
                "right_censored": False, "recall_crossing": n,
            }
    return {
        "value": horizon, "cause": stop_reason,
        "right_censored": stop_reason != "write_failure", "recall_crossing": None,
    }


def plateau(counts, requested_horizon):
    if len(counts) < requested_horizon or requested_horizon < 128:
        return {"tail_mean": None, "first_half": None, "second_half": None, "status": "unavailable"}
    tail = counts[requested_horizon - 128:requested_horizon]
    first = float(np.mean(tail[:64]))
    second = float(np.mean(tail[64:]))
    mean = (first + second) / 2
    return {
        "tail_mean": mean, "first_half": first, "second_half": second,
        "status": "plateau" if abs(first - second) <= max(1, 0.05 * mean) else "unresolved",
    }


def age_curve(history):
    totals = np.zeros(len(history), dtype=np.int64)
    for correct in history:
        totals[:len(correct)] += correct[::-1]
    return [
        (age, int(correct), len(history) - age, int(correct) / (len(history) - age))
        for age, correct in enumerate(totals)
    ]
