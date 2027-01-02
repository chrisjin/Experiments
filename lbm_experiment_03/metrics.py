"""Held-out metrics and diagnostics. Training only uses the observed labels."""
from collections import defaultdict
import math
import time

import numpy as np
import torch
from torch.nn import functional as fn

from data import TEST_LENGTHS, TRAIN_LENGTHS, to_device
from protocol import stable_seed


def loss_sum(logits, labels, valid, synthetic):
    if synthetic:
        return fn.mse_loss(logits[:, 0, 0].float(), labels, reduction="sum")
    losses = fn.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
    return (losses * valid).sum()


def language_row(loss, correct, count, shakespeare=False):
    ce = float(loss / count)
    result = {"ce": ce, "perplexity": math.exp(ce), "accuracy": float(correct / count), "count": int(count),
              "nll_sum": float(loss), "correct": int(correct)}
    if shakespeare:
        result["bits_per_character"] = ce / math.log(2)
    return result


class NoiseMetrics:
    def __init__(self):
        self.groups = defaultdict(lambda: np.zeros(6, dtype=np.float64))
        self.calibration = defaultdict(lambda: np.zeros((10, 3), dtype=np.float64))
        self.order = defaultdict(lambda: np.zeros(3, dtype=np.float64))

    def add(self, predictions, labels, posterior, conflicting, regime, length):
        predictions = predictions.astype(np.float64)
        group_values = {
            "all": np.ones_like(conflicting),
            "conflicting": conflicting,
            "unanimous": ~conflicting,
        }
        raw = (1 + predictions) / 2
        probabilities = np.clip(raw, 0, 1)
        outcome = labels == 1
        bins = np.minimum((probabilities * 10).astype(np.int64), 9)
        for group, mask in group_values.items():
            key = (regime, length, group)
            self.groups[key] += (
                np.count_nonzero(mask), np.square(predictions[mask] - posterior[mask]).sum(),
                np.square(predictions[mask] - labels[mask]).sum(),
                (1 - np.square(posterior[mask])).sum(),
                np.square(labels[mask] - posterior[mask]).sum(),
                ((raw[mask] < 0) | (raw[mask] > 1)).sum(),
            )
            for column, weights in enumerate((None, probabilities[mask], outcome[mask])):
                self.calibration[key][:, column] += np.bincount(bins[mask], weights=weights, minlength=10)

    def add_order(self, delta, regime, length):
        order = self.order[regime, length]
        order[:2] += len(delta), np.abs(delta).sum()
        order[2] = max(order[2], np.abs(delta).max())

    def result(self):
        rows, oracle = [], []
        for (regime, length, group), values in sorted(self.groups.items()):
            count, excess, mse, bayes, oracle_mse, outside = values
            if not count:
                continue
            bins = self.calibration[regime, length, group]
            ece = np.abs(bins[:, 1] - bins[:, 2]).sum() / count
            record = {"regime": ("broad", "weak")[regime], "length": length, "evidence": group,
                      "count": int(count)}
            row = {**record, "excess_mse": float(excess / count), "mse": float(mse / count),
                   "ece": float(ece), "out_of_range_fraction": float(outside / count)}
            count_order, delta_sum, maximum = self.order[regime, length]
            if group == "all" and count_order:
                row.update(permutation_count=int(count_order), mean_abs_order_delta=float(delta_sum / count_order),
                           max_abs_order_delta=float(maximum))
            rows.append(row)
            oracle.append({**record, "conditional_bayes_mse": float(bayes / count),
                           "sampled_oracle_mse": float(oracle_mse / count)})
        primary = [row for row in rows if row["evidence"] == "all" and row["length"] in TRAIN_LENGTHS]
        result = {key: float(np.mean([row[key] for row in primary])) for key in
                  ("excess_mse", "mse", "ece", "out_of_range_fraction")}
        result["count"] = sum(row["count"] for row in primary)
        result["evaluated_count"] = sum(row["count"] for row in rows if row["evidence"] == "all")
        length64 = [row["excess_mse"] for row in rows if row["length"] == 64 and row["evidence"] == "all"]
        if length64:
            result["excess_mse_n64"] = float(np.mean(length64))
        return result, rows, oracle


@torch.no_grad()
def evaluate(model, task, split, device, batch, limit=None, diagnostics=True):
    model.eval()
    started = time.monotonic()
    synthetic = task.dataset == "noise"
    noise = NoiseMetrics() if synthetic else None
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    stat_totals = torch.zeros((len(model.blocks), 3), dtype=torch.float64, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    token_groups = torch.zeros((42 + len(task.specials), 3), dtype=torch.float64, device=device)
    if task.dataset == "stories":
        frequency_bins = torch.as_tensor(
            np.searchsorted([1, 10, 100, 1000], task.frequencies, side="right"), device=device)
    for host_batch, meta in task.eval_batches(split, batch, limit):
        inputs, labels, valid = to_device(host_batch, device)
        logits, stats, finite_layers = model(inputs, valid)
        finite &= finite_layers & torch.isfinite(logits).all()
        if stats:
            stat_totals += torch.stack(stats)
        if synthetic:
            prediction = logits[:, 0, 0].cpu().numpy()
            noise.add(prediction, host_batch[1], **{key: meta[key] for key in
                      ("posterior", "conflicting", "regime", "length")})
            if split == "test" and diagnostics and meta["offset"] < 128:
                count = min(128 - meta["offset"], len(prediction))
                length = meta["length"]
                rng = np.random.default_rng(stable_seed("permutation", meta["regime"], length, meta["offset"]))
                orders = np.argsort(rng.random((count, length)), axis=1)
                permuted = host_batch[0][:count].copy()
                permuted[:, :length] = permuted[np.arange(count)[:, None], orders]
                changed, _, changed_finite = model(torch.as_tensor(permuted, device=device), valid[:count])
                finite &= changed_finite & torch.isfinite(changed).all()
                noise.add_order(changed[:, 0, 0].cpu().numpy() - prediction[:count], meta["regime"], length)
            continue
        losses = fn.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
        correct = logits.argmax(-1) == labels
        values = torch.stack((losses, correct, torch.ones_like(correct)), dim=-1).double()
        totals += (values * valid[..., None]).sum((0, 1))
        if split == "test" and diagnostics:
            positions = torch.arange(labels.size(1), device=device)
            causal = positions[None, :] <= positions[:, None]
            seen = ((labels[:, :, None] == inputs[:, None, :]) & causal[None] & valid[:, None, :]).any(-1)
            eligible = valid.clone()
            for offset, special in enumerate(task.specials):
                selected = valid & (labels == special)
                token_groups[42 + offset] += values[selected].sum(0)
                eligible &= ~selected
            token_groups.index_add_(0, seen[eligible].long(), values[eligible])
            if task.dataset == "stories":
                contexts = torch.bucketize(positions + 1, torch.tensor([8, 16, 32], device=device))
                index = 2 + (seen.long() * 5 + frequency_bins[labels]) * 4 + contexts[None]
                token_groups.index_add_(0, index[eligible], values[eligible])
    if not bool(finite.item()):
        raise FloatingPointError(f"Nonfinite {split} activations or logits")
    token_rows, noise_rows, oracle = [], [], []
    if synthetic:
        result, noise_rows, oracle = noise.result()
    else:
        result = language_row(*totals.tolist(), shakespeare=task.dataset == "shakespeare")
        for index, points in enumerate(token_groups.tolist()):
            if not points[2]:
                continue
            if index >= 42:
                token_rows.append({"special_id": task.specials[index - 42], **language_row(*points)})
                continue
            strata = {"frequency": "all", "context": "all"}
            if index < 2:
                seen = bool(index)
            else:
                seen, rest = divmod(index - 2, 20)
                frequency, context = divmod(rest, 4)
                strata = {"frequency": ("0", "1–9", "10–99", "100–999", "1000+")[frequency],
                          "context": ("1–8", "9–16", "17–32", "33–64")[context]}
            token_rows.append({"seen": bool(seen), **strata, **language_row(*points)})
        if split == "test" and diagnostics and task.dataset == "stories":
            partition = [row for row in token_rows if "special_id" in row or row["frequency"] == "all"]
            assert sum(row["count"] for row in partition) == result["count"]
            assert math.isclose(sum(row["nll_sum"] for row in partition), result["nll_sum"], abs_tol=1e-6)
    elapsed = time.monotonic() - started
    result.update(eval_seconds=elapsed, targets_per_second=result.get("evaluated_count", result["count"]) / elapsed)
    sums = stat_totals.sum(0).tolist()
    if sums[2]:
        result["pre_activation_rms"] = math.sqrt(sums[0] / sums[2])
        result["saturation_fraction"] = sums[1] / sums[2]
        result["mixer_layer_stats"] = [
            {"layer": layer + 1, "pre_activation_rms": math.sqrt(row[0] / row[2]),
             "saturation_fraction": row[1] / row[2]}
            for layer, row in enumerate(stat_totals.tolist()) if row[2]
        ]
    return result, noise_rows, oracle, token_rows


@torch.no_grad()
def context_evaluation(model, task, device, batch, limit=None, protocol="reindexed"):
    model.eval()
    results = []
    for context in (8, 16, 32, 64):
        total = torch.zeros(3, dtype=torch.float64, device=device)
        for inputs, labels in task.context_batches(context, batch, limit):
            inputs, labels = to_device((inputs, labels), device)
            position_offset = 64 - context if protocol == "target_at_63" else 0
            logits, _, finite = model(inputs, query_only=True, position_offset=position_offset)
            logits = logits[:, 0]
            losses = fn.cross_entropy(logits.float(), labels, reduction="none")
            if not bool((finite & torch.isfinite(losses).all()).item()):
                raise FloatingPointError("Nonfinite context ablation logits")
            total += torch.stack((losses.double().sum(), (logits.argmax(-1) == labels).sum(),
                                  torch.ones_like(labels).sum()))
        results.append({"position_protocol": protocol, "context": context, **language_row(*total.tolist())})
    return results
