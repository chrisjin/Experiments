"""Experiment configuration, stable cell identities, and atomic artifacts."""
from functools import lru_cache
import csv
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
DATA = ROOT / "data"
CONFIG = json.loads((ROOT / "config.json").read_text())
DATASETS = ("stories",)
MIXERS = ("A", "B", "C", "H", "J", "J0", "J01", "Jsqrt", "Jpow", "Jlin")
BELIEF_MIXERS = MIXERS[3:]
DEPTHS = (1, 2, 4, 8)


def hash_bytes(bytestring):
    return hashlib.sha256(bytestring).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stable_seed(*parts):
    return int(hash_bytes(json.dumps(parts).encode())[:15], 16)


def atomic_text(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        write(stream)
    temporary.replace(path)


def save_json(path, data):
    atomic_text(path, lambda stream: json.dump(data, stream, indent=2, allow_nan=False))


def read_json(path):
    return json.loads(path.read_text())


def save_csv(path, rows, columns=()):
    rows = list(rows)
    columns = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))

    def write(stream):
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    atomic_text(path, write)


@lru_cache(maxsize=1)
def training_fingerprint():
    names = ("protocol.py", "train.py", "models.py", "metrics.py", "data.py", "pair_kernel.py",
             "diagnostics.py", "provenance.py")
    hashes = {name: file_hash(ROOT / name) for name in names}
    return hash_bytes(json.dumps(hashes, sort_keys=True).encode())


@dataclass(frozen=True)
class Cell:
    dataset: str
    mixer: str
    tier: int
    depth: int
    seed: int
    stage: int
    data_version: str
    suite: str = "default"

    @property
    def run_id(self):
        key = hash_bytes(json.dumps([
            CONFIG, training_fingerprint(), self.budget, self.data_version, self.suite,
            self.dataset, self.mixer, self.tier, self.depth, self.seed,
        ]).encode())[:16]
        return f"lbm02-{self.suite}-{self.dataset}-{self.mixer}-T{self.tier}-d{self.depth}-s{self.seed}-{key}"

    @property
    def budget(self):
        budget = CONFIG["tasks"][self.dataset]
        if self.suite == "long":
            return {**budget, "updates": CONFIG["long_updates"]}
        return budget

    def row(self):
        return {"run_id": self.run_id, "training_sha256": training_fingerprint(), **asdict(self), **self.budget}


def validation_steps(updates):
    if updates == CONFIG["tasks"]["stories"]["updates"]:
        return CONFIG["validation_steps"]
    if updates == CONFIG["long_updates"]:
        return [*CONFIG["validation_steps"], 6144, updates]
    return sorted({0, updates, *((updates * part + 3) // 4 for part in (1, 2, 3))})


def manifest(suite, versions):
    if suite == "default":
        mixers, depths = MIXERS, DEPTHS
    elif suite == "long":
        mixers, depths = ("A", "C", "H", "J", "J0"), (4, 8)
    else:
        raise ValueError(f"Unknown suite {suite}")
    cells = [
        Cell("stories", mixer, 3, depth, seed, 1 if index == 0 else 2, versions["stories"], suite)
        for index, seed in enumerate(CONFIG["seeds"])
        for depth in depths
        for mixer in mixers
    ]
    assert len(cells) == (200 if suite == "default" else 50)
    assert len({cell.run_id for cell in cells}) == len(cells)
    return cells
