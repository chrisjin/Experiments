import argparse
import io
import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models import Attention, configure_cuda, data_seed, init_seed, make_model, tensor_hash

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS writes (
    n INTEGER PRIMARY KEY, metrics TEXT NOT NULL, correct BLOB NOT NULL, full_correct BLOB
);
CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK (id = 1), n INTEGER, state BLOB);
CREATE TABLE IF NOT EXISTS errors (
    stamp TEXT DEFAULT CURRENT_TIMESTAMP, n INTEGER, uncommitted_updates INTEGER, error TEXT
);
"""


def get_config():
    return json.loads(CONFIG_PATH.read_text())


def save_blob(state):
    handle = io.BytesIO()
    torch.save(state, handle)
    return handle.getvalue()


def pack(correct):
    return np.packbits(correct, bitorder="little").tobytes()


def unpack(packed, n):
    return np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=n, bitorder="little").astype(bool)


def open_trajectory(path, identity):
    db = sqlite3.connect(path)
    db.execute("PRAGMA synchronous=FULL")
    db.executescript(SCHEMA)
    with db:
        previous = dict(db.execute("SELECT key, value FROM metadata"))
        for key, value in identity.items():
            encoded = json.dumps(value, sort_keys=True)
            if key in previous and previous[key] != encoded:
                raise RuntimeError(f"Resume identity mismatch for {key}")
            db.execute("INSERT OR IGNORE INTO metadata VALUES (?, ?)", (key, encoded))
    return db


class Writer:
    """Capture a single update and its post-update gate with fixed tensor addresses."""

    def __init__(self, model, optimizer, keys, completed=0):
        self.model, self.optimizer = model, optimizer
        self.prefix = torch.zeros_like(keys)
        self.prefix[:completed].copy_(keys[:completed])
        self.current = torch.zeros_like(keys[:1])
        self.target = torch.zeros(1, dtype=torch.long, device=keys.device)
        self.indices = torch.arange(len(keys), device=keys.device)
        self.visible = self.indices == 0

        params = tuple(model.parameters())
        initial_params = [parameter.detach().clone() for parameter in params]
        initial_state = {
            parameter: {key: value.clone() for key, value in state.items()}
            for parameter, state in optimizer.state.items()
        }
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            self.step()
            self.step()
        torch.cuda.current_stream().wait_stream(capture_stream)
        optimizer.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=capture_stream):
            self.result = self.step()
        with torch.no_grad():
            for parameter, saved in zip(params, initial_params):
                parameter.copy_(saved)
                for name, value in optimizer.state[parameter].items():
                    if parameter in initial_state:
                        value.copy_(initial_state[parameter][name])
                    else:
                        value.zero_()

    def logits(self):
        if isinstance(self.model, Attention):
            return self.model.latest(self.prefix, self.current, self.visible)
        return self.model(self.current)

    def step(self):
        self.optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.logits(), self.target)
        loss.backward()
        with torch.no_grad():
            grad_norm = sum(p.grad.square().sum() for p in self.model.parameters()).sqrt()
        self.optimizer.step()
        with torch.no_grad():
            logits = self.logits()
            probability = logits.softmax(-1).gather(1, self.target.view(1, 1)).reshape(())
            return torch.stack((
                probability, logits.argmax(-1).reshape(()).float(), grad_norm,
                (logits == logits.amax()).sum().float(), loss,
                logits.isfinite().all().float(),
            ))

    def reveal(self, index, key, label):
        self.current.copy_(key)
        self.target.fill_(label)
        if isinstance(self.model, Attention):
            self.prefix[index:index + 1].copy_(key)
            torch.le(self.indices, index, out=self.visible)

    def update(self):
        self.graph.replay()
        return self.result.tolist()


@torch.no_grad()
def evaluate(logits, labels, previous, params):
    n = len(labels)
    log_probs = logits.log_softmax(dim=-1)
    true_log_probs = log_probs.gather(1, labels.view(-1, 1)).squeeze(1)
    probabilities = true_log_probs.exp()
    correct = (logits.argmax(dim=-1) == labels).cpu().numpy()
    m = int(correct.sum())
    adjusted = (16 * m - n) / 15
    ce = -true_log_probs.mean()
    max_values = logits.amax(dim=-1, keepdim=True)
    wrong_confidence_sum = (log_probs.amax(dim=-1).exp() * torch.as_tensor(~correct, device=logits.device)).sum()
    values = torch.stack((
        ce, probabilities.mean(), probabilities.min(), probabilities.max(),
        logits.norm(dim=-1).mean(), logits[-1].norm(),
        ((logits == max_values).sum(dim=-1) > 1).sum().float(),
        wrong_confidence_sum, logits.isfinite().all().float(),
    )).tolist()
    if not values[-1] or not all(math.isfinite(v) for v in values):
        raise FloatingPointError("Nonfinite evaluation")
    metrics = dict(zip(
        ("ce", "true_prob_mean", "true_prob_min", "true_prob_max", "logit_norm_mean",
         "latest_logit_norm", "ties", "wrong_confidence_sum"), values[:-1]
    ))
    old = correct[:-1]
    metrics.update(
        m=m, recall=m / n, m_adj=adjusted, eta_m=1000 * adjusted / params,
        eta_ce=n * (4 - metrics["ce"] / math.log(2)) / params,
        old_recall=float(old.mean()) if len(old) else None,
        forgotten=int((previous & ~old).sum()),
        recovered=int((~previous & old).sum()),
    )
    metrics["ties"] = int(metrics["ties"])
    return metrics, correct


@torch.no_grad()
def initial_diagnostics(config, name, seed, keys):
    model = make_model(config, name, seed).to(keys.device)

    def norms(tensor):
        values = tensor.cpu().numpy()
        return dict(zip(
            ("min", "q25", "median", "q75", "max"), np.quantile(values, [0, .25, .5, .75, 1]).tolist()
        )) | {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else None}

    return {
        "logits_l2": norms(model(keys).norm(dim=-1)),
        "hidden_l2_per_key": [norms(state.norm(dim=-1)) for state in model.states(keys)],
        "weight_l2_per_matrix": [p.norm().item() for p in model.parameters()],
        "weight_l2_per_row": [norms(p.norm(dim=-1)) for p in model.parameters()],
    }


def work(output, name, seed, limit, pause_after=None):
    config = get_config()
    configure_cuda(config["device"])
    architecture = config["architectures"][name]
    params = architecture["parameters"]
    keys, labels = torch.load(output / "data" / f"seed_{seed}.pt", weights_only=True)
    model = make_model(config, name, seed)
    identity = {
        "architecture": name, "seed": seed, "data_seed": data_seed(config, seed),
        "init_seed": init_seed(config, architecture, seed), "data_hash": tensor_hash(keys, labels),
        "init_hash": tensor_hash(*model.parameters()), "config": config, "limit": limit,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
    }
    directory = output / "trajectories" / f"{name.lower()}_seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    db = open_trajectory(directory / "trajectory.sqlite", identity)
    model = model.cuda()
    keys = keys.cuda()
    labels_cuda = labels.cuda()
    gate = config["gate_probability"]
    cap = config["max_updates_per_write"]
    full = isinstance(model, Attention) and config["full_visibility"]
    optimizer = torch.optim.Adam(model.parameters(), capturable=True, foreach=False, **config["adam"])
    elapsed_before = completed = cumulative = 0
    previous = previous_full = np.zeros(0, dtype=bool)
    checkpoint = db.execute("SELECT n, state FROM checkpoint").fetchone()
    if checkpoint:
        completed, blob = checkpoint
        state = torch.load(io.BytesIO(blob), weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        cumulative, elapsed_before = state["updates"], state["elapsed"]
        packed, packed_full = db.execute(
            "SELECT correct, full_correct FROM writes WHERE n = ?", (completed,)
        ).fetchone()
        previous = unpack(packed, completed)
        if full:
            previous_full = unpack(packed_full, completed)
        assert all(s["step"].item() == cumulative for s in optimizer.state.values())
    index, update = completed, 0
    started = time.monotonic()
    try:
        run_until = pause_after or limit
        if completed < run_until:
            writer = Writer(model, optimizer, keys, completed)
        for index in range(completed, run_until):
            update = 0
            tick = time.monotonic()
            label = labels[index].item()
            writer.reveal(index, keys[index:index + 1], label)
            for update in range(1, cap + 1):
                prob, pred, norm, ties, loss, finite = writer.update()
                if not finite or not all(math.isfinite(x) for x in (prob, norm, loss)):
                    raise FloatingPointError("Nonfinite writing update")
                if update == 1:
                    first_norm = norm
                # Compare against the same representable float32 threshold as CUDA.
                success = pred == label and prob >= np.float32(gate)
                if success:
                    break
            after_train = time.monotonic()
            n = index + 1
            with torch.no_grad():
                prefix, targets = keys[:n], labels_cuda[:n]
                primary, correct = evaluate(model(prefix), targets, previous, params)
                full_metrics = full_correct = None
                if full:
                    full_metrics, full_correct = evaluate(model(prefix, full=True), targets, previous_full, params)
            after_eval = time.monotonic()
            cumulative += update
            adam_steps = {int(s["step"].item()) for s in optimizer.state.values()}
            if adam_steps != {cumulative}:
                raise RuntimeError(f"Adam counter {adam_steps} disagrees with {cumulative} committed updates")
            elapsed = elapsed_before + after_eval - started
            row = {
                "primary": primary, "full": full_metrics, "updates": update, "cumulative_updates": cumulative,
                "gate_passed": bool(success), "gate_probability": prob if success else None,
                "post_probability": prob, "post_prediction": int(pred), "target": label,
                "post_tie": ties > 1, "train_seconds": after_train - tick,
                "eval_seconds": after_eval - after_train, "first_grad_l2": first_norm,
                "last_grad_l2": norm, "last_pre_update_loss": loss, "elapsed_seconds": elapsed,
            }
            state = save_blob({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "updates": cumulative, "elapsed": elapsed,
            })
            with db:
                db.execute("INSERT INTO writes VALUES (?, ?, ?, ?)", (
                    n, json.dumps(row, allow_nan=False), pack(correct), pack(full_correct) if full else None
                ))
                db.execute("INSERT OR REPLACE INTO checkpoint VALUES (1, ?, ?)", (n, state))
            update = 0
            previous, previous_full = correct, full_correct
            if n == 1 or n % 16 == 0 or n == run_until:
                print(f"N={n}/{limit} cumulative_updates={cumulative} recall={primary['recall']:.4f} "
                      f"gate={int(success)} elapsed_s={elapsed:.2f}", flush=True)
        if run_until < limit:
            print(f"paused at committed write {run_until}", flush=True)
            return
        if not db.execute("SELECT 1 FROM metadata WHERE key = 'initial_diagnostics'").fetchone():
            diag = initial_diagnostics(config, name, seed, keys)
            with db:
                db.execute("INSERT INTO metadata VALUES (?, ?)", ("initial_diagnostics", json.dumps(diag)))
        print(f"complete updates={cumulative} peak_allocated_mib={torch.cuda.max_memory_allocated() / 2**20:.2f} "
              f"peak_reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.2f}", flush=True)
    except Exception as error:
        with db:
            db.execute("INSERT INTO errors(n, uncommitted_updates, error) VALUES (?, ?, ?)",
                       (min(index + 1, limit), update, f"{type(error).__name__}: {error}"))
        raise
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--items", type=int, required=True)
    parser.add_argument("--pause-after", type=int)
    args = parser.parse_args()
    if args.pause_after is not None and not 1 <= args.pause_after < args.items:
        parser.error("--pause-after must be positive and smaller than --items")
    work(args.output, args.architecture, args.seed, args.items, args.pause_after)
