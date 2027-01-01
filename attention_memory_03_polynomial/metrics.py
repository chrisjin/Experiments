import math

import numpy as np


def information(correct, log_probabilities, parameters):
    n = len(correct)
    count = int(np.count_nonzero(correct))
    adjusted = (count - n / 16) / (15 / 16)
    ce = float(-np.mean(log_probabilities, dtype=np.float64))
    error = (n - count) / n
    entropy = -sum(p * math.log2(p) for p in (error, 1 - error) if p > 0)
    return {
        "M": count, "R": count / n, "M_adj": adjusted, "eta_M": 1000 * adjusted / parameters,
        "CE": ce, "eta_CE": n * (4 - ce / math.log(2)) / parameters,
        "eta_Fano": n * (4 - entropy - error * math.log2(15)) / parameters,
        "label_budget": 4 * n / parameters,
    }


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def checkpoint_metrics(correct, log_probabilities, parameters, passed, previous):
    metrics = information(correct, log_probabilities, parameters)
    old = correct[:-1].astype(bool)
    cohort = passed[:-1].astype(bool)
    lost = int(np.count_nonzero(previous & ~old))
    recovered = int(np.count_nonzero(~previous & old))
    assert metrics["M"] == int(previous.sum()) + int(correct[-1]) - lost + recovered
    metrics.update(
        R_old=fraction(int(old.sum()), len(old)), old_count=len(old),
        R_old_passed=fraction(int(old[cohort].sum()), int(cohort.sum())), old_passed_count=int(cohort.sum()),
        R_old_missed=fraction(int(old[~cohort].sum()), int((~cohort).sum())), old_missed_count=int((~cohort).sum()),
        R_missed=fraction(int(correct[~passed].sum()), int((~passed).sum())),
        missed_count=int((~passed).sum()), lost=lost, recovered=recovered,
    )
    return metrics


def crossing(counts, numerator, denominator):
    for n, correct in enumerate(counts, 1):
        if denominator * correct < numerator * n:
            return n - 1, False
    return len(counts), True


def tail_summary(values):
    if len(values) != 128:
        return dict(mean=None, first_half=None, second_half=None, plateau=None, steady=None)
    mean = float(np.mean(values))
    first, second = float(np.mean(values[:64])), float(np.mean(values[64:]))
    plateau = abs(second - first) <= max(1, 0.05 * abs(mean))
    return dict(mean=mean, first_half=first, second_half=second, plateau=plateau, steady=mean if plateau else None)
