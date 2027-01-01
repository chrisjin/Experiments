import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from model import Attention, NEWEST_EQUAL, ROW_WEIGHT_DIAGNOSTICS, SCALE
from storage import ITEM, JOURNALS, MODES, append, json_save, load_checkpoint, reconcile, save_checkpoint


class NumericalError(RuntimeError):
    pass


class Paused(RuntimeError):
    pass


def outcome(observation, target, step, cap, threshold, immobile=False):
    if observation["prediction"] == target and observation["probability"] >= threshold:
        return "success"
    if immobile:
        return "proven_unwritable"
    if step == cap:
        return "budget_exhausted"
    return None


def prediction(logits, target):
    log_probs = logits.log_softmax(dim=-1)
    true = log_probs.gather(-1, target)
    best = logits.argmax(dim=-1)
    return true, best


def observe(logits, target, finite, immobile, step):
    true, best = prediction(logits, target)
    packed = torch.cat((
        best.reshape(1).to(logits), true.exp().reshape(1), true.reshape(1),
        finite.reshape(1).to(logits), immobile.reshape(1).to(logits), logits.flatten(),
    )).tolist()
    predicted, probability, log_probability, valid, still, *values = packed
    if not valid or not all(math.isfinite(x) for x in (*values, probability, log_probability)):
        raise NumericalError("Nonfinite loss, logits, gradients, parameters or Adam state")
    record = {
        "step": step, "prediction": int(predicted), "probability": probability,
        "log_probability": log_probability, "cross_entropy": -log_probability,
    }
    return record, values, bool(still)


@dataclass
class Write:
    n: int
    target: int
    trace: list
    steps: int = 0
    outcome: str | None = None
    last_logits: list | None = None
    proof: dict | None = None
    training_seconds: float = 0.0
    started: float = field(default_factory=time.perf_counter, repr=False)

    def record(self):
        return {
            "n": self.n, "target": self.target, "trace": self.trace, "steps": self.steps,
            "outcome": self.outcome, "last_logits": self.last_logits, "proof": self.proof,
            "training_seconds": self.training_seconds,
        }

    def check(self, observation, logits, stationary, cap, threshold):
        self.steps += 1
        self.last_logits = logits
        self.outcome = outcome(observation, self.target, self.steps, cap, threshold, stationary)
        if self.steps & (self.steps - 1) == 0 or self.outcome:
            self.trace.append(observation)
        if self.outcome == "proven_unwritable":
            self.proof = {
                "steps": self.steps, "all_pre_step_gradients_exactly_zero": True,
                "all_pre_step_first_moments_exactly_zero": True,
                "all_post_step_first_moments_exactly_zero": True,
                "all_parameters_exactly_unchanged": True,
                "post_step_gradient_same_at_identical_weights": True,
                "deterministic_algorithms": True, "weight_decay": 0,
            }


def stationary_candidate(gradient, first_moment):
    return (gradient == 0).all() & (first_moment == 0).all()


def mean_dispersion(scores, mask):
    if mask is None:
        return scores.std(dim=-1, correction=0).mean()
    counts = mask.sum(dim=-1, keepdim=True)
    points = scores.masked_fill(~mask, 0)
    mean = points.sum(dim=-1, keepdim=True) / counts
    deviations = (points - mean).masked_fill(~mask, 0)
    return (deviations.square().sum(dim=-1, keepdim=True) / counts).sqrt().mean()


def mean_entropy(weights):
    return -torch.special.xlogy(weights, weights).sum(dim=-1).mean() / math.log(2)


@torch.no_grad()
def evaluate(model, x, labels, causal_mask, check_weights, block=512):
    q, k, v = model.project(x)
    raw = q @ k.T / SCALE
    n = len(x)
    metrics, items, newest = {}, {}, {}
    for mode in MODES:
        mask = causal_mask if mode == "Causal" else None
        logits, (_, base, final_scores, final_weights) = model.from_projections(
            q, k, v, mask, raw_scores=raw, block=block
        )
        if block < n:
            # The sample axis is independent once the logits have been computed.
            parts = [prediction(rows, target) for rows, target in zip(logits.split(block), labels.split(block))]
            true = torch.cat([part[0] for part in parts])
            best = torch.cat([part[1] for part in parts])
        else:
            true, best = prediction(logits, labels)
        best_values = logits.gather(-1, best[:, None])
        tie = (logits == best_values).sum(dim=-1) > 1
        stats = {
            "raw_score_sd": mean_dispersion(raw, mask), "base_entropy_bits": mean_entropy(base),
            "logit_l2": logits.norm(dim=-1).mean(), "ties": tie.sum(),
            "finite": torch.isfinite(logits).all().to(logits),
        }
        if final_scores is not None:
            stats["final_score_sd"] = mean_dispersion(final_scores, mask)
            stats["final_entropy_bits"] = mean_entropy(final_weights)
        if check_weights and model.architecture in ROW_WEIGHT_DIAGNOSTICS:
            weights = model.row_weights(base)
            stats["effective_row_sum"] = weights.sum(dim=-1).mean()
            stats["negative_mass"] = (-weights).clamp_min(0).sum(dim=-1).mean()
        stats.update({f"newest_{i}": value for i, value in enumerate(logits[-1].unbind())})
        packed = torch.cat((
            torch.stack(tuple(stats.values())).to(logits),
            best.to(logits), (best == labels[:, 0]).to(logits), true.flatten().exp(), true.flatten(),
        )).cpu().numpy()
        metadata = dict(zip(stats, packed[:len(stats)].tolist()))
        if metadata.pop("finite") != 1 or not np.isfinite(packed).all():
            raise NumericalError(f"Nonfinite {mode} evaluation")
        metadata["ties"] = int(metadata["ties"])
        newest[mode] = [metadata.pop(f"newest_{i}") for i in range(16)]
        metrics[mode] = metadata
        item = np.empty(n, dtype=ITEM)
        for field_name, numbers in zip(ITEM.names, packed[len(stats):].reshape(4, n)):
            item[field_name] = numbers
        items[mode] = item
    return items, metrics, newest


class Trajectory:
    def __init__(self, folder, architecture, seed, cfg, fingerprint, data, metadata, device):
        self.folder = folder
        self.id = f"{architecture}_s{seed}"
        self.architecture, self.seed, self.cfg = architecture, seed, cfg
        self.fingerprint, self.metadata, self.device = fingerprint, metadata, device
        self.folder.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.folder / "checkpoint.pt"
        dtype = torch.float32 if device.type == "cuda" else torch.float64
        self.x = torch.as_tensor(data["X"], device=device, dtype=dtype)
        self.y = torch.as_tensor(data["y"], device=device).view(-1, 1)
        self.targets = data["y"]
        self.mask = torch.ones((len(self.x), len(self.x)), dtype=torch.bool, device=device).tril()
        self.model = Attention(architecture, cfg["architectures"][architecture], data, device, dtype)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), **cfg["adam"], fused=device.type == "cuda"
        )
        self.initial = self.model.coefficient_record()
        self.offsets = dict.fromkeys(JOURNALS, 0)
        self.summary = {
            "attempted": 0, "success": 0, "budget_exhausted": 0, "proven_unwritable": 0,
            "updates": 0, "training_seconds": 0.0, "evaluation_seconds": 0.0,
        }
        self.pending = None
        self.last_committed = None
        self.torch_rng = torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        if self.checkpoint_path.exists():
            self.restore()
        reconcile(self.folder, self.offsets)
        if not self.checkpoint_path.exists():
            self.save()

    def restore(self):
        state = load_checkpoint(self.checkpoint_path)
        if state["id"] != self.id or state["fingerprint"] != self.fingerprint:
            raise ValueError(f"Incompatible checkpoint in {self.folder}")
        if state["data_identity"] != self.metadata["arrays"]:
            raise ValueError(f"Checkpoint data identity differs in {self.folder}")
        self.model.load_state_dict(state["parameters"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.summary, self.offsets = state["summary"], state["offsets"]
        self.torch_rng, self.cuda_rng = state["torch_rng"], state["cuda_rng"]
        self.initial, self.last_committed = state["initial"], state["last_committed"]
        self.pending = Write(**state["pending"]) if state["pending"] is not None else None
        # This model has no stochastic training operations. RNG states are provenance.
        expected_steps = self.summary["updates"] + (self.pending.steps if self.pending else 0)
        optimizer_state = self.optimizer.state.get(self.model.weights)
        actual_steps = int(optimizer_state["step"].item()) if optimizer_state else 0
        if actual_steps != expected_steps:
            raise ValueError(f"Adam update count mismatch in {self.folder}")

    def save(self):
        save_checkpoint(self.checkpoint_path, {
            "id": self.id, "fingerprint": self.fingerprint, "data_identity": self.metadata["arrays"],
            "input_rng_states": self.metadata["rng_states"], "torch_rng": self.torch_rng,
            "cuda_rng": self.cuda_rng, "parameters": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "summary": self.summary,
            "offsets": self.offsets, "initial": self.initial, "last_committed": self.last_committed,
            "pending": self.pending.record() if self.pending else None,
        })

    def step(self, prefix, mask, y, step_index):
        weights = self.model.weights
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(prefix, mask, newest=True)
        loss = F.cross_entropy(logits, y.flatten())
        loss.backward()
        with torch.no_grad():
            moment = self.optimizer.state.get(weights, {}).get("exp_avg", torch.zeros_like(weights))
            stationary = stationary_candidate(weights.grad, moment)
            before = weights.detach().clone()
            valid = torch.isfinite(loss) & torch.isfinite(logits).all() & torch.isfinite(weights.grad).all()
        self.optimizer.step()
        with torch.no_grad():
            updated = self.model(prefix, mask, newest=True)
            state = self.optimizer.state[weights]
            stationary = stationary & (state["exp_avg"] == 0).all() & (before == weights).all()
            finite = valid & torch.isfinite(
                torch.cat((weights, state["exp_avg"], state["exp_avg_sq"], state["step"].reshape(1)))
            ).all()
            return observe(updated, y, finite, stationary, step_index)

    def run_key(self, stop, after_step=None, eval_block=512):
        n = self.summary["attempted"] + 1
        prefix, mask, y = self.x[:n], self.mask[:n, :n], self.y[n - 1:n]
        if self.pending is None:
            with torch.no_grad():
                start = time.perf_counter()
                prior = self.model(prefix, mask, newest=True)
                flag = torch.isfinite(prior).all()
                initial, _, _ = observe(prior, y, flag, torch.zeros_like(flag), 0)
                self.pending = Write(n, int(self.targets[n - 1]), [initial])
                self.pending.training_seconds += time.perf_counter() - start
        writing = self.pending
        while writing.outcome is None:
            if stop.is_set():
                self.save()
                raise Paused
            start = time.perf_counter()
            observation, logits, proof = self.step(prefix, mask, y, writing.steps + 1)
            writing.check(observation, logits, proof, self.cfg["max_updates"], self.cfg["gate_probability"])
            writing.training_seconds += time.perf_counter() - start
            if writing.steps == 1 or writing.steps % self.cfg["checkpoint_stride"] == 0:
                if writing.outcome is None:
                    self.save()
            if after_step is not None:
                after_step(writing)
        if stop.is_set():
            self.save()
            raise Paused
        start = time.perf_counter()
        histories, metrics, newest = evaluate(
            self.model, prefix, self.y[:n], mask, n in self.cfg["diagnostic_keys"], eval_block
        )
        # Dense matrix multiplication and associative newest-row paths round differently.
        tolerance = (3e-4, 3e-4) if self.device.type == "cuda" else (1e-10, 1e-10)
        if not np.allclose(newest["Causal"], writing.last_logits, rtol=tolerance[0], atol=tolerance[1]):
            raise RuntimeError(f"Causal training/evaluation mismatch in {self.id} at N={n}")
        if self.architecture in NEWEST_EQUAL and not np.allclose(
            newest["Causal"], newest["Full"], rtol=tolerance[0], atol=tolerance[1]
        ):
            raise RuntimeError(f"Newest-row mode mismatch in {self.id} at N={n}")
        evaluation_seconds = time.perf_counter() - start
        result = {
            "n": n, "target": writing.target, "outcome": writing.outcome, "updates": writing.steps,
            "cumulative_updates": self.summary["updates"] + writing.steps,
            "pre": writing.trace[0], "terminal": writing.trace[-1], "proof": writing.proof,
            "training_seconds": writing.training_seconds, "evaluation_seconds": evaluation_seconds,
            "elapsed_seconds": time.perf_counter() - writing.started,
            "diagnostics": metrics, "coefficients": self.model.coefficient_record(),
            "newest_max_abs_error": max(abs(a - b) for a, b in zip(newest["Causal"], writing.last_logits)),
        }
        self.offsets = append(self.folder, self.offsets, result, {"n": n, "steps": writing.trace}, histories)
        self.summary["attempted"] = n
        self.summary[writing.outcome] += 1
        self.summary["updates"] += writing.steps
        self.summary["training_seconds"] += writing.training_seconds
        self.summary["evaluation_seconds"] += evaluation_seconds
        self.pending = None
        self.last_committed = {"n": n, "outcome": result["outcome"], "terminal": result["terminal"]}
        self.save()
        return result

    def failure(self, error):
        checkpoint = load_checkpoint(self.checkpoint_path)
        json_save(self.folder / "failure.json", {
            "type": type(error).__name__, "detail": str(error), "summary": checkpoint["summary"],
            "key": self.summary["attempted"] + 1,
            "last_finite_pending_steps": checkpoint["pending"]["steps"] if checkpoint["pending"] else 0,
            "numerical_error": isinstance(error, NumericalError),
        })
