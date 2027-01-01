import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
STREAM_IDS = {"X": 1, "y": 2, "W_Q": 3, "W_K": 4, "W_V": 5}
MODES = ("Causal", "Full")
ITEM = np.dtype([
    ("prediction", "u1"), ("correct", "u1"),
    ("probability", "<f4"), ("log_probability", "<f4"),
])
OUTCOMES = ("success", "budget_exhausted", "proven_unwritable")
JOURNALS = ("attempts.jsonl", "traces.jsonl", "causal.items", "full.items")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_config():
    cfg = json.loads((ROOT / "config.json").read_text())
    # Scalar order is part of the on-disk flat parameter layout.
    for specification in cfg["architectures"].values():
        specification["scalars"] = dict(sorted(specification["scalars"].items()))
    return cfg, digest(canonical(cfg))


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as file:
        write(file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def json_save(path, record):
    atomic(path, lambda file: file.write(json.dumps(record, indent=2, allow_nan=False).encode() + b"\n"))


def json_read(path):
    return json.loads(path.read_text())


def line(record):
    return canonical(record) + b"\n"


def array_id(arrays):
    return {
        name: {
            "sha256": digest(np.ascontiguousarray(array).tobytes()),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
        for name, array in arrays.items()
    }


def generate(seed, length):
    generators = {
        name: np.random.default_rng(np.random.SeedSequence([seed, stream_id]))
        for name, stream_id in STREAM_IDS.items()
    }
    arrays = {
        "X": generators["X"].standard_normal((length, 64)).astype("<f4"),
        "y": generators["y"].integers(0, 16, size=length, dtype="<i8"),
    }
    for name, dims in (("W_Q", (64, 8)), ("W_K", (64, 8)), ("W_V", (64, 16))):
        arrays[name] = generators[name].normal(0, 1 / 8, size=dims).astype("<f4")
    return arrays, {name: generator.bit_generator.state for name, generator in generators.items()}


def data_for(folder, seed, length, reference=None):
    folder.mkdir(parents=True, exist_ok=True)
    data_path = folder / f"seed_{seed}.npz"
    manifest_path = folder / f"seed_{seed}.json"
    arrays, states = generate(seed, length)
    expected = array_id(arrays)
    if reference is not None:
        with np.load(reference / data_path.name, allow_pickle=False) as original:
            old_length = len(original["X"])
            prefix = {name: array[:old_length] if name in ("X", "y") else array for name, array in arrays.items()}
            if array_id(prefix) != array_id(original):
                raise ValueError(f"Extension would change the saved prefix for seed {seed}")
    if data_path.exists():
        with np.load(data_path, allow_pickle=False) as saved:
            if array_id(saved) != expected:
                raise ValueError(f"Data checksum mismatch in {data_path}")
    else:
        atomic(data_path, lambda file: np.savez(file, **arrays))
    metadata = {"seed": seed, "arrays": expected, "stream_ids": STREAM_IDS, "rng_states": states}
    if manifest_path.exists() and json_read(manifest_path) != metadata:
        raise ValueError(f"Input manifest mismatch in {manifest_path}")
    json_save(manifest_path, metadata)
    return arrays, metadata


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(path, state):
    atomic(path, lambda file: torch.save(state, file))


def reconcile(folder, offsets):
    for name in JOURNALS:
        path = folder / name
        with path.open("a+b") as file:
            file.seek(0, os.SEEK_END)
            if file.tell() < offsets[name]:
                raise ValueError(f"Journal shorter than committed offset in {path}")
            if file.tell() != offsets[name]:
                file.truncate(offsets[name])
                os.fsync(file.fileno())


def append(folder, offsets, attempt, trace, histories):
    records = {
        "attempts.jsonl": line(attempt),
        "traces.jsonl": line(trace),
        "causal.items": histories["Causal"].tobytes(),
        "full.items": histories["Full"].tobytes(),
    }
    next_offsets = {}
    for name in JOURNALS:
        with (folder / name).open("ab") as file:
            if file.tell() != offsets[name]:
                raise ValueError(f"Unreconciled journal in {file.name}")
            file.write(records[name])
            file.flush()
            os.fsync(file.fileno())
            next_offsets[name] = file.tell()
    return next_offsets


def read_records(path, limit=None):
    if not path.exists():
        return []
    with path.open("rb") as file:
        return [json.loads(record) for record in file.read(limit).splitlines()]
