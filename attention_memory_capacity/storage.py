"""Paired inputs and initialization, with a transactional journal per trajectory."""

import csv
import hashlib
import io
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
import sqlite3
import tempfile

import torch


TERMINAL_STATUSES = frozenset({"horizon", "write_failure", "numerical_error"})


@dataclass(frozen=True)
class Condition:
    width: int
    function: str
    seed: int

    @property
    def name(self):
        return f"d{self.width:03}_{self.function}_s{self.seed}"


def conditions(config):
    return [
        Condition(width, function, seed)
        for seed in config["seeds"]
        for width in config["widths"]
        for function in config["functions"]
    ]


def atomic_bytes(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def csv_bytes(rows):
    if not rows:
        return b""
    output = io.StringIO(newline="")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def pack(state):
    output = io.BytesIO()
    torch.save(state, output)
    return output.getvalue()


def unpack(blob):
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def seed_mapping(seed, width):
    base = 10_000 * seed
    return {
        "input_seed": base + 1,
        "label_seed": base + 2,
        "v_seed": base + 3,
        "q_seed": base + 100 + 2 * width,
        "k_seed": base + 101 + 2 * width,
    }


def generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def tensor_hash(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(repr((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


class PairedData:
    def __init__(self, root, config, horizon):
        self.streams = {}
        self.initial = {}
        data_dir = root / "data"
        dims = config["input_width"], config["classes"]
        for seed in config["seeds"]:
            mapping = seed_mapping(seed, 0)
            path = data_dir / f"stream_s{seed}.pt"
            state = unpack(path.read_bytes()) if path.exists() else None
            x_rand = generator(mapping["input_seed"])
            y_rand = generator(mapping["label_seed"])
            if state is None:
                x = torch.empty((0, dims[0]), dtype=torch.float32)
                y = torch.empty(0, dtype=torch.int64)
            else:
                if state["dims"] != dims or state["seed"] != seed:
                    raise ValueError(f"Incompatible saved stream {path}")
                x, y = state["x"], state["y"]
                if tensor_hash(x, y) != state["digest"]:
                    raise ValueError(f"Stream checksum mismatch in {path}")
                x_rand.set_state(state["input_rng"])
                y_rand.set_state(state["label_rng"])
            if horizon > len(x):
                extra = horizon - len(x)
                new_x = torch.stack([
                    torch.randn(dims[0], generator=x_rand, dtype=torch.float32)
                    for _ in range(extra)
                ])
                new_y = torch.stack([
                    torch.randint(dims[1], (), generator=y_rand) for _ in range(extra)
                ])
                x, y = torch.cat((x, new_x)), torch.cat((y, new_y))
                atomic_bytes(path, pack({
                    "dims": dims, "seed": seed, "x": x, "y": y, "digest": tensor_hash(x, y),
                    "input_rng": x_rand.get_state(), "label_rng": y_rand.get_state(),
                }))
            self.streams[seed] = x, y

            def gaussian(width, random_seed):
                return torch.randn(
                    (dims[0], width), generator=generator(random_seed), dtype=torch.float32
                ) / dims[0] ** 0.5

            w_v = gaussian(dims[1], mapping["v_seed"])
            for width in config["widths"]:
                mapping = seed_mapping(seed, width)
                self.initial[seed, width] = (
                    gaussian(width, mapping["q_seed"]), gaussian(width, mapping["k_seed"]), w_v
                )

    def data_hash(self, seed, position):
        x, y = self.streams[seed]
        return tensor_hash(x[:position], y[:position])

    def manifest(self, config, horizon):
        rows = []
        stream_hashes = {seed: self.data_hash(seed, horizon) for seed in config["seeds"]}
        for condition in conditions(config):
            weights = self.initial[condition.seed, condition.width]
            rows.append({
                "run": condition.name, **asdict(condition), "device": config["device"],
                "horizon": horizon, "parameters": sum(weight.numel() for weight in weights),
                **seed_mapping(condition.seed, condition.width),
                "data_sha256": stream_hashes[condition.seed],
                **{f"{name}_sha256": tensor_hash(weight) for name, weight in zip("qkv", weights)},
            })
        return rows


def protocol(config, condition, device, data):
    excluded = {"horizon", "pilot", "schedule", "seeds", "widths", "functions"}
    return json.dumps({
        "schema": 1, "config": {key: value for key, value in config.items() if key not in excluded},
        "condition": asdict(condition), "device": str(device), "torch": str(torch.__version__),
        "initial_sha256": tensor_hash(*data.initial[condition.seed, condition.width]),
    }, sort_keys=True)


class Journal:
    def __init__(self, db):
        self.db = db
        self.db.row_factory = sqlite3.Row

    @classmethod
    @contextmanager
    def open(cls, path, *, readonly=False):
        if not readonly:
            path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro" if readonly else path,
            uri=readonly, timeout=30,
        )
        try:
            journal = cls(db)
            if not readonly:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=FULL")
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS run_state (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        protocol TEXT NOT NULL, position INTEGER NOT NULL,
                        successful BLOB NOT NULL, pending BLOB,
                        pending_steps INTEGER, terminal TEXT, diagnostics TEXT
                    );
                    CREATE TABLE IF NOT EXISTS writes (
                        position INTEGER PRIMARY KEY, record TEXT NOT NULL, history BLOB NOT NULL
                    );
                """)
            yield journal
        finally:
            db.close()

    def state(self, *, with_checkpoints=False):
        columns = "*" if with_checkpoints else "protocol, position, pending_steps, terminal, diagnostics"
        return self.db.execute(f"SELECT {columns} FROM run_state WHERE id = 1").fetchone()

    def initialize(self, signature, checkpoint):
        with self.db:
            self.db.execute(
                "INSERT INTO run_state (id, protocol, position, successful) VALUES (1, ?, 0, ?)",
                (signature, pack(checkpoint)),
            )

    def save_pending(self, checkpoint):
        with self.db:
            self.db.execute(
                "UPDATE run_state SET pending = ?, pending_steps = ? WHERE id = 1",
                (pack(checkpoint), checkpoint["write"]["steps"]),
            )

    def success(self, position, checkpoint, record, history):
        with self.db:
            self.db.execute(
                "INSERT INTO writes VALUES (?, ?, ?)", (position, json.dumps(record), history)
            )
            self.db.execute("""
                UPDATE run_state SET position = ?, successful = ?, pending = NULL,
                                     pending_steps = NULL WHERE id = 1
            """, (position, pack(checkpoint)))

    def stop(self, reason, diagnostics, checkpoint=None):
        with self.db:
            if checkpoint is not None:
                self.db.execute(
                    "UPDATE run_state SET pending = ?, pending_steps = ? WHERE id = 1",
                    (pack(checkpoint), checkpoint["write"]["steps"]),
                )
            self.db.execute(
                "UPDATE run_state SET terminal = ?, diagnostics = ? WHERE id = 1",
                (reason, json.dumps(diagnostics, allow_nan=False)),
            )

    def history_at(self, position):
        row = self.db.execute("SELECT history FROM writes WHERE position = ?", (position,)).fetchone()
        return row["history"]

    def records(self, horizon):
        return self.db.execute(
            "SELECT * FROM writes WHERE position <= ? ORDER BY position", (horizon,)
        )


def db_path(root, condition):
    name = f"{condition.name}.sqlite"
    journal = root / "reports" / "journals" / name
    legacy = root / "runs" / name
    return legacy if not journal.exists() and legacy.exists() else journal


def status_at(state, horizon):
    if state is None:
        return "unstarted"
    if state["position"] >= horizon:
        return "horizon"
    if state["terminal"]:
        return state["terminal"]
    return "unresolved_write" if state["pending_steps"] is not None else "incomplete_prefix"
