"""A trajectory owns its model, Adam state, CUDA context and SQLite journal."""

import json
import math
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from metrics import MODES, decode, encode, recall
from model import Head, configure, initial_weights
from storage import Journal, db_path, protocol, tensor_hash, unpack


class NumericalError(Exception):
    pass


def succeeded(reading, target, steps, threshold):
    return steps >= 1 and reading["prediction"] == target and reading["p_true"] >= threshold


def immobile(grad_max, first_moment_max):
    return grad_max == 0.0 and first_moment_max == 0.0


def step_record(step, values):
    prediction, loss, logit_max, probability = values[:4]
    if not all(map(math.isfinite, (prediction, loss, logit_max, probability))):
        raise NumericalError("nonfinite logits or cross-entropy")
    return {
        "step": step, "prediction": int(prediction), "p_true": probability,
        "log_p_true": -loss, "loss": loss,
    }


def sampled(step):
    return step == 0 or step & (step - 1) == 0


def logits_stats(logits, loss):
    values = logits.detach()
    return values.argmax().float(), loss.detach(), values.abs().amax(), (-loss.detach()).exp()


def finish(write, reading, outcome, evidence=None):
    if write["trace"][-1]["step"] != reading["step"]:
        write["trace"].append(reading)
    write["terminal"] = reading
    write["outcome"] = outcome
    if evidence is not None:
        write["proof"] = evidence


@torch.no_grad()
def evaluate(head, x, labels, chunk, newest, tolerance):
    q, k, v, p = head.projections(x, x)
    n = len(x)
    columns = torch.arange(n, device=x.device)
    chunks = {mode: [] for mode in MODES}
    diagnostics = {mode: [] for mode in MODES}
    newest_scores = []
    finite = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        scores = head.scores(q[start:end], k, p)
        causal = columns[None, :] <= columns[start:end, None]
        finite.append(torch.isfinite(scores).all())
        for mode in MODES:
            visible = causal if mode == "causal" else torch.ones_like(causal)
            attention = torch.softmax(scores.masked_fill(~visible, -torch.inf), dim=1)
            logits = attention @ v
            logp = torch.log_softmax(logits, dim=1)
            true_logp = logp.gather(1, labels[start:end, None]).squeeze(1)
            prediction = logits.argmax(dim=1)
            ties = (logits == logits.amax(dim=1, keepdim=True)).sum(dim=1) > 1
            chunks[mode].append(torch.stack((
                prediction, prediction == labels[start:end], ties, true_logp.exp(), true_logp,
            ), dim=1))
            counts = visible.sum(dim=1, keepdim=True)
            mean = scores.masked_fill(~visible, 0).sum(1, keepdim=True) / counts
            deviations = (scores - mean).masked_fill(~visible, 0)
            std = (deviations.square().sum(dim=1) / counts.squeeze(1)).sqrt()
            entropy = -torch.special.xlogy(attention, attention).sum(1) / math.log(2)
            diagnostics[mode].append(torch.stack((std, entropy, logits.norm(dim=1)), dim=1))
            finite.append(torch.isfinite(logits).all() & torch.isfinite(true_logp).all())
            if end == n:
                newest_scores.append(logits[-1:])
    if not torch.stack(finite).all().item():
        raise NumericalError("nonfinite evaluation score, logits or log probability")
    for scores in newest_scores:
        torch.testing.assert_close(scores, newest, **tolerance)
    torch.testing.assert_close(*newest_scores, **tolerance)
    details = {}
    for mode in MODES:
        mean = torch.cat(diagnostics[mode]).mean(dim=0).tolist()
        if not all(map(math.isfinite, mean)):
            raise NumericalError("nonfinite evaluation diagnostics")
        details[mode] = dict(zip(("score_std", "attention_entropy_bits", "logit_l2"), mean))
    return {mode: torch.cat(chunks[mode]).cpu().numpy() for mode in MODES}, details


class Trajectory:
    def __init__(self, journal, condition, config, data, device):
        self.journal = journal
        self.config = config
        self.device = device
        self.x_cpu, self.y_cpu = data.streams[condition.seed]
        self.x = self.x_cpu.to(device)
        self.y = self.y_cpu.to(device)
        initial, _ = initial_weights(condition.architecture, condition.seed)
        self.head = Head(condition.architecture, initial, device)
        self.parameter = self.head.parameters_flat
        self.optimizer = torch.optim.Adam(
            self.head.parameters(), **config["adam"], fused=device.type == "cuda",
        )
        self.identity = protocol(config, condition, device, initial)
        self.position, self.total_updates, self.write = 0, 0, None
        self.data_prefix = tensor_hash(self.x_cpu[:0], self.y_cpu[:0])
        state = journal.state(with_checkpoints=True)
        self.passed = []
        self.previous = np.zeros((2, 0), dtype=bool)
        self.terminal_error = state["terminal"] if state is not None else None
        if state is None:
            journal.initialize(self.identity, self.checkpoint())
            return
        if state["protocol"] != self.identity:
            raise ValueError("Checkpoint fingerprint mismatch. Use a separate results root.")
        saved = unpack(state["pending"] or state["committed"])
        self.position, self.total_updates = saved["position"], saved["total_updates"]
        self.write = saved["write"]
        n = self.position + int(self.write is not None)
        if tensor_hash(self.x_cpu[:n], self.y_cpu[:n]) != saved["data_prefix_sha256"]:
            raise ValueError("Checkpoint data-prefix hash mismatch")
        self.data_prefix = saved["data_prefix_sha256"]
        self.head.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"]["cpu"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(saved["rng"]["cuda"], self.device)
        self.passed = [
            json.loads(row["record"])["outcome"] == "success"
            for row in self.journal.records(self.position)
        ]
        if self.position:
            self.previous = decode(journal.history_at(self.position), self.position)["correct"]

    def checkpoint(self):
        rng = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(self.device)
        return {
            "model": self.head.state_dict(), "optimizer": self.optimizer.state_dict(), "rng": rng,
            "position": self.position, "total_updates": self.total_updates,
            "write": self.write, "data_prefix_sha256": self.data_prefix,
        }

    def backup(self):
        state = self.optimizer.state.get(self.parameter, {})
        return self.parameter.detach().clone(), {name: tensor.clone() for name, tensor in state.items()}

    @torch.no_grad()
    def restore(self, backup):
        parameter, state = backup
        self.parameter.copy_(parameter)
        if state:
            self.optimizer.state[self.parameter] = state
        else:
            self.optimizer.state.pop(self.parameter, None)

    def update(self, x, target_gpu):
        backup = self.backup()
        self.optimizer.step()
        logits = self.head.newest(x)
        next_loss = F.cross_entropy(logits, target_gpu)
        adam = self.optimizer.state[self.parameter]
        stats = torch.stack((
            *logits_stats(logits, next_loss),
            self.parameter.grad.abs().amax(),
            self.parameter.detach().abs().amax(),
            adam["exp_avg"].abs().amax(),
            adam["exp_avg_sq"].abs().amax(),
            adam["step"],
        )).tolist()
        if not all(map(math.isfinite, stats)):
            self.restore(backup)
            fields = ("prediction", "loss", "logits", "probability", "gradient", "weights", "exp_avg", "exp_avg_sq", "Adam counter")
            bad = [name for name, value in zip(fields, stats) if not math.isfinite(value)]
            raise NumericalError("nonfinite " + ", ".join(bad))
        return logits, next_loss, stats

    def run(self, horizon, stopping, after_step=lambda write: None):
        if self.terminal_error:
            return
        cfg = self.config
        while self.position < horizon and not stopping():
            n = self.position + 1
            x, target_gpu = self.x[:n], self.y[n - 1:n]
            target = int(self.y_cpu[n - 1])
            started = time.perf_counter()
            stage = "training"
            try:
                self.data_prefix = tensor_hash(self.x_cpu[:n], self.y_cpu[:n])
                logits = self.head.newest(x)
                loss = F.cross_entropy(logits, target_gpu)
                if self.write is None:
                    reading = step_record(0, torch.stack(logits_stats(logits, loss)).tolist())
                    self.write = {
                        "n": n, "target": target, "steps": 0, "trace": [reading],
                        "train_seconds": 0.0, "outcome": None,
                    }
                write = self.write
                reading = write.get("latest", write["trace"][-1])
                while not write["outcome"]:
                    steps = write["steps"]
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if steps and write["first_moment_max"] == 0:
                        grad_max = float(self.parameter.grad.abs().amax())
                        if not math.isfinite(grad_max):
                            raise NumericalError("nonfinite checked-state gradient")
                        if immobile(grad_max, write["first_moment_max"]):
                            finish(write, reading, "proven_unwritable", {
                                "at_step": steps, "gradient_max_abs": grad_max, "adam_first_moment_max_abs": 0.0,
                            })
                            break
                    if steps == cfg["updates_per_write"]:
                        finish(write, reading, "budget_exhausted")
                        break
                    logits, loss, stats = self.update(x, target_gpu)
                    steps += 1
                    reading = step_record(steps, stats)
                    write.update(steps=steps, latest=reading, first_moment_max=stats[6])
                    if sampled(steps):
                        write["trace"].append(reading)
                    if succeeded(reading, target, steps, cfg["write_probability"]):
                        finish(write, reading, "success")
                    elif steps == cfg["updates_per_write"] and stats[6] != 0:
                        finish(write, reading, "budget_exhausted")
                    after_step(write)
                    if stopping() or (steps % cfg["checkpoint_interval"] == 0 and not write["outcome"]):
                        write["train_seconds"] += time.perf_counter() - started
                        self.journal.save_pending(self.checkpoint())
                        if stopping():
                            return
                        started = time.perf_counter()
                write["train_seconds"] += time.perf_counter() - started
                stage = "evaluation"
                eval_started = time.perf_counter()
                items, diag = evaluate(
                    self.head, x, self.y[:n], cfg["eval_chunk"], logits.detach(), cfg["newest_tolerance"],
                )
                blob = encode(items)
                histories = decode(blob, n)
                passed = np.array(self.passed, dtype=bool)
                modes = {
                    mode: {
                        **diag[mode],
                        **recall(histories[i], self.previous[i], passed, self.parameter.numel()),
                    }
                    for i, mode in enumerate(MODES)
                }
                evaluation_seconds = time.perf_counter() - eval_started
                self.position = n
                self.total_updates += write["steps"]
                record = {
                    **write, "cumulative_updates": self.total_updates, "evaluation_seconds": evaluation_seconds,
                    "elapsed_seconds": write["train_seconds"] + evaluation_seconds, "modes": modes,
                }
                self.write = None
                self.journal.commit(n, self.checkpoint(), record, blob)
                self.previous = histories["correct"]
                self.passed.append(record["outcome"] == "success")
            except NumericalError as error:
                self.journal.stop("numerical_error", {
                    "n": n, "stage": stage, "last_finite_steps": self.write["steps"] if self.write else 0,
                    "message": str(error),
                }, self.checkpoint() if self.write else None)
                self.terminal_error = "numerical_error"
                return


def worker(root, condition, config, data, horizon):
    configure()
    device = torch.device("cuda:0")
    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        with Journal.open(db_path(root, condition)) as journal:
            run = Trajectory(journal, condition, config, data, device)
            run.run(horizon, lambda: stopped)
            print(
                f"{condition.name} evaluated={run.position} "
                f"peak_allocated_mib={torch.cuda.max_memory_allocated(device) / 2 ** 20:.1f} "
                f"peak_reserved_mib={torch.cuda.max_memory_reserved(device) / 2 ** 20:.1f}",
                flush=True,
            )
    except torch.cuda.OutOfMemoryError as error:
        print(f"{condition.name} CUDA out of memory: {error}", flush=True)
        raise SystemExit(42) from None
