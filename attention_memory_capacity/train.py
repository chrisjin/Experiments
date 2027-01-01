"""Write one association at a time and yield unfinished writes to the scheduler."""

from dataclasses import dataclass
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from metrics import MODES, decode, encode, recall_counts
from model import Head, evaluate, first_moments, max_abs, write_succeeded
from storage import Journal, db_path, protocol, unpack


@dataclass(frozen=True)
class Reading:
    prediction: int
    probability: float
    loss: float
    score_max: float
    weight_max: float
    logit_max: float

    @property
    def finite(self):
        return all(math.isfinite(number) for number in vars(self).values())


def inspect(logits, scores, weights, loss, y):
    with torch.no_grad():
        prediction = logits.detach().argmax(dim=-1)[0]
        p = logits.detach().softmax(dim=-1).gather(1, y[:, None])[0, 0]
        values = torch.stack((
            prediction.to(torch.float32), p, loss.detach(), scores.detach().abs().amax(),
            weights.detach().abs().amax(), logits.detach().abs().amax(),
        )).cpu().tolist()
    return Reading(int(values[0]), *values[1:])


def rng_state(device):
    states = {"cpu": torch.get_rng_state()}
    if device.type == "mps":
        states["mps"] = torch.mps.get_rng_state()
    elif device.type == "cuda":
        states["cuda"] = torch.cuda.get_rng_state(device)
    return states


def restore_rng(states, device):
    torch.set_rng_state(states["cpu"])
    if device.type == "mps":
        torch.mps.set_rng_state(states["mps"])
    elif device.type == "cuda":
        torch.cuda.set_rng_state(states["cuda"], device)


def reduced_stats(tensors):
    return max_abs(tensors).cpu().tolist() if tensors else []


def brief_norms(tensors):
    # Compute diagnostics in float64 on CPU to avoid squaring overflow and underflow.
    return [tensor.detach().cpu().double().norm().item() for tensor in tensors]


def summarize_norms(values):
    return {"mean": float(values.mean(dtype=np.float64)), "max": float(values.max()),
            "newest": float(values[-1])}


class Trajectory:
    def __init__(self, journal, condition, data, config, device, signature):
        self.journal = journal
        self.condition = condition
        self.data = data
        self.device = device
        self.config = config
        self.threshold = torch.tensor(config["write_probability"], dtype=torch.float32).item()
        self.head = Head(
            data.initial[condition.seed, condition.width], condition.function, device, config
        )
        self.parameters = tuple(self.head.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, foreach=False, **config["adam"])
        state = journal.state(with_checkpoints=True)
        if state is None:
            self.position, self.updates, self.write = 0, 0, None
            journal.initialize(signature, self.checkpoint())
        else:
            blob = state["pending"] if state["pending"] is not None else state["successful"]
            checkpoint = unpack(blob)
            self.position = state["position"]
            self.updates = checkpoint["updates"]
            self.write = checkpoint["write"]
            expected_position = self.position + (self.write is not None)
            if (checkpoint["position"] != self.position
                    or (self.write and self.write["position"] != expected_position)
                    or data.data_hash(condition.seed, expected_position) != checkpoint["data_sha256"]):
                raise ValueError(f"Saved stream or position changed for {condition.name}")
            self.head.load_state_dict(checkpoint["head"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            restore_rng(checkpoint["rng"], device)
        self.previous = (
            decode(journal.history_at(self.position), self.position)
            if self.position else np.empty((len(MODES), 0), dtype=[("correct", "?")])
        )

    def checkpoint(self):
        stream_length = self.position + (self.write is not None)
        return {
            "head": self.head.state_dict(), "optimizer": self.optimizer.state_dict(),
            "position": self.position, "updates": self.updates, "write": self.write,
            "rng": rng_state(self.device),
            "data_sha256": self.data.data_hash(self.condition.seed, stream_length),
        }

    def numerical_error(self, position, stage, elapsed_start, **details):
        def finite_or_none(value):
            if isinstance(value, dict):
                return {key: finite_or_none(number) for key, number in value.items()}
            if isinstance(value, list):
                return [finite_or_none(number) for number in value]
            return None if isinstance(value, float) and not math.isfinite(value) else value

        diagnostic = {
            "position": position, "stage": stage, "steps": self.write["steps"],
            "cumulative_updates_attempted": self.updates,
            "elapsed_seconds": self.write["elapsed_seconds"] + time.monotonic() - elapsed_start,
            **details,
        }
        self.journal.stop("numerical_error", finite_or_none(diagnostic))
        print(f"{self.condition.name} numerical error at write {position} ({stage})", flush=True)

    def run_slice(self, x, labels, horizon, should_yield):
        schedule = self.config["schedule"]
        updates_remaining = schedule["updates_per_slice"]
        successes_remaining = schedule["writes_per_slice"]
        while self.position < horizon and successes_remaining > 0 and updates_remaining > 0:
            if should_yield():
                return False
            position = self.position + 1
            prefix, target = x[:position], labels[position - 1:position]
            expected = int(target.item())
            started = time.monotonic()
            logits, scores, weights = self.head.last_query(prefix)
            loss = F.cross_entropy(logits, target)
            reading = inspect(logits, scores, weights, loss, target)
            if self.write is None:
                self.write = {
                    "position": position, "steps": 0, "elapsed_seconds": 0.0,
                    "pre_prediction": reading.prediction, "pre_p_true": reading.probability,
                }
            if not reading.finite:
                self.numerical_error(position, "forward", started, reading=vars(reading))
                return True

            while updates_remaining > 0 and not should_yield():
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients = [param.grad for param in self.parameters]
                gradient_max = reduced_stats(gradients)
                if not all(map(math.isfinite, gradient_max)):
                    self.numerical_error(position, "backward", started, reading=vars(reading),
                                         gradient_max=gradient_max)
                    return True
                if self.write["steps"] and not any(gradient_max):
                    moments = first_moments(self.parameters, self.optimizer)
                    moment_max = reduced_stats(moments)
                    if not any(moment_max):
                        self.write["elapsed_seconds"] += time.monotonic() - started
                        diagnostic = {
                            **self.write, "cumulative_updates": self.updates,
                            "prediction": reading.prediction, "p_true": reading.probability,
                            "loss": reading.loss, "scores": scores.detach().cpu().view(-1).tolist(),
                            "positive_score_fraction": (scores > 0).float().mean().item(),
                            "nonzero_weight_fraction": (weights != 0).float().mean().item(),
                            "gradient_l2": brief_norms(gradients),
                            "adam_first_moment_l2": brief_norms(moments),
                        }
                        self.journal.stop("write_failure", diagnostic, self.checkpoint())
                        print(f"{self.condition.name} proved unwritable at write {position}", flush=True)
                        return True

                self.optimizer.step()
                self.updates += 1
                self.write["steps"] += 1
                updates_remaining -= 1
                logits, scores, weights = self.head.last_query(prefix)
                loss = F.cross_entropy(logits, target)
                reading = inspect(logits, scores, weights, loss, target)
                adam = [
                    self.optimizer.state[param][key]
                    for param in self.parameters for key in ("exp_avg", "exp_avg_sq")
                ]
                optimizer_max = reduced_stats([*self.parameters, *adam])
                if not reading.finite or not all(map(math.isfinite, optimizer_max)):
                    self.numerical_error(position, "post_update", started, reading=vars(reading),
                                         parameter_and_adam_max=optimizer_max)
                    return True
                if write_succeeded(
                    reading.prediction, expected, reading.probability, self.write["steps"],
                    self.threshold,
                ):
                    try:
                        rows, differences = evaluate(
                            self.head, prefix, labels[:position], logits.detach(),
                            self.config["newest_tolerance"],
                        )
                    except FloatingPointError as error:
                        self.numerical_error(position, "evaluation", started, detail=str(error))
                        return True
                    record = {
                        **self.write, "cumulative_updates": self.updates, "target": expected,
                        "prediction": reading.prediction, "p_true": reading.probability,
                        "loss": reading.loss, "parameter_count": sum(p.numel() for p in self.parameters),
                    }
                    record["elapsed_seconds"] += time.monotonic() - started
                    record["modes"] = {}
                    for index, mode in enumerate(MODES):
                        pred, p_true, correct, ties, logit_norm, weight_norm = rows[mode]
                        if not correct[-1]:
                            raise AssertionError(f"{mode} disagrees with the successful newest write")
                        record["modes"][mode] = {
                            **recall_counts(correct, self.previous[index]["correct"]),
                            "tie_count": int(ties.sum()), "newest_p_true": float(p_true[-1]),
                            "newest_logit_max_error": differences[mode],
                            "logit_l2": summarize_norms(logit_norm),
                            "attention_l1": summarize_norms(weight_norm),
                        }
                    history = encode(rows)
                    self.position = position
                    self.write = None
                    self.journal.success(position, self.checkpoint(), record, history)
                    self.previous = decode(history, position)
                    successes_remaining -= 1
                    break

            if self.write is not None:
                self.write["elapsed_seconds"] += time.monotonic() - started
                self.journal.save_pending(self.checkpoint())
                return False
        return self.position >= horizon


def execute_slice(root, config, condition, data, device, horizon, should_yield=lambda: False):
    with Journal.open(db_path(root, condition)) as journal:
        state = journal.state()
        signature = protocol(config, condition, device, data)
        if state is not None:
            if state["protocol"] != signature:
                raise ValueError(f"Incompatible resume for {condition.name}")
            if state["terminal"] or state["position"] >= horizon:
                return True
        trajectory = Trajectory(journal, condition, data, config, device, signature)
        x, labels = data.streams[condition.seed]
        return trajectory.run_slice(
            x[:horizon].to(device), labels[:horizon].to(device), horizon, should_yield
        )
