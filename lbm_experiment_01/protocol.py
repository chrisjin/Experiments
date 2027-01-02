"""Experiment configuration, stable cell identities, and atomic artifacts."""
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
DATASETS = ("shakespeare", "noise", "stories")
MIXERS = "ABCDEFGHIJ"
CORE = "AEFGJ"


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


@dataclass(frozen=True)
class Cell:
    dataset: str
    mixer: str
    tier: int
    depth: int
    seed: int
    stage: int
    data_version: str

    @property
    def run_id(self):
        key = hash_bytes(json.dumps([
            CONFIG["version"], CONFIG["tasks"][self.dataset], self.data_version,
            self.dataset, self.mixer, self.tier, self.depth, self.seed,
        ]).encode())[:16]
        return f"{self.dataset}-{self.mixer}-T{self.tier}-d{self.depth}-s{self.seed}-{key}"

    @property
    def budget(self):
        return CONFIG["tasks"][self.dataset]

    def row(self):
        return {"run_id": self.run_id, **asdict(self), **self.budget}


def manifest(suite, versions):
    cells = []

    def add(stage, tier, depth, datasets, mixers):
        for dataset in datasets:
            for seed in CONFIG["seeds"]:
                for mixer in mixers:
                    cells.append(Cell(dataset, mixer, tier, depth, seed, stage, versions[dataset]))

    for tier in (1, 2, 3):
        add(tier, tier, 1, DATASETS, MIXERS)
    for tier in (2, 3):
        for depth in (2, 4):
            add(4, tier, depth, ("stories",), CORE)
    add(5, 3, 8, ("stories",), CORE)
    assert len(cells) == 575
    if suite == "full-grid":
        for tier, depths in ((2, (2, 4)), (3, (2, 4, 8))):
            for depth in depths:
                add(6, tier, depth, ("shakespeare", "noise"), MIXERS)
                add(6, tier, depth, ("stories",), "".join(m for m in MIXERS if m not in CORE))
        assert len(cells) == 1200
    assert len({cell.run_id for cell in cells}) == len(cells)
    return cells
