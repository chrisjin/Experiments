"""Copy Experiment 02 inputs once and verify source and destination provenance."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "lbm_experiment_02"
MANIFEST = ROOT / "COPY_MANIFEST.csv"
SOURCES = (
    ".gitignore", "README.md", "config.json", "models.py", "pair_kernel.py",
    "data.py", "metrics.py", "diagnostics.py", "protocol.py", "provenance.py", "train.py",
    "sweep.py", "pilot.py", "checks.py", "independence.py", "report.py", "requirements.txt",
)
COLUMNS = ("source", "destination", "source_sha256", "pre_edit_sha256", "final_sha256", "status", "reason")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def copy(source, destination, reason):
    original = digest(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copy2(source, destination)
    copied = digest(destination)
    if original != copied or source.samefile(destination):
        raise ValueError(f"Copy was not independent and byte-identical: {source}")
    return dict(zip(COLUMNS, (str(source.relative_to(SOURCE)), str(destination.relative_to(ROOT)),
                              original, copied, copied, "unchanged", reason), strict=True))


def initialize():
    if MANIFEST.exists():
        raise FileExistsError(MANIFEST)
    rows = [copy(SOURCE / name, ROOT / name, "Experiment 02 implementation") for name in SOURCES]
    for directory in ("data/prepared/stories", "reports/data"):
        rows.extend(copy(path, ROOT / path.relative_to(SOURCE), "Frozen TinyStories input")
                    for path in sorted((SOURCE / directory).iterdir()) if path.is_file())
    references = []
    for row in read_rows(SOURCE / "reports/runs.csv"):
        if (row["status"], row["depth"], row["mixer"], row["suite"]) != ("complete", "8", "J0", "default"):
            continue
        original = SOURCE / row["weights"]
        destination = ROOT / "reference_02" / f"{row['seed']}.pt"
        if original.is_file() and digest(original) == row["weights_sha256"]:
            rows.append(copy(original, destination, "Verified frozen Experiment 02 J0 reference"))
            status = "available"
        else:
            status = "missing" if not original.is_file() else "hash_mismatch"
        references.append({"seed": row["seed"], "data_version": row["data_version"], "status": status,
                           "source_run": row["run_id"], "weights": str(destination.relative_to(ROOT)),
                           "weights_sha256": row["weights_sha256"], "test_ce": row["test_ce"]})
    write_rows(ROOT / "reports/reference_02.csv", tuple(references[0]), references)
    write_rows(MANIFEST, COLUMNS, rows)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    (ROOT / "setup_notes.md").write_text(f"# Source provenance\n\nExperiment 02 repository revision `{revision}`.\n"
                                         "Copies were verified byte-for-byte and by distinct file identity before editing.\n")


def verify(refresh):
    rows = read_rows(MANIFEST)
    for row in rows:
        source = SOURCE / row["source"]
        destination = ROOT / row["destination"]
        if source.is_file() and (digest(source) != row["source_sha256"] or source.samefile(destination)):
            raise ValueError(f"Source changed: {source}")
        actual = digest(destination)
        if refresh:
            row["final_sha256"] = actual
            if actual != row["pre_edit_sha256"] and row["status"] != "adapted":
                row["status"] = "adapted"
                row["reason"] += ". Adapted for the frozen Experiment 03 protocol"
        elif row["final_sha256"] != actual:
            raise ValueError(f"Destination changed: {destination}")
    if refresh:
        write_rows(MANIFEST, COLUMNS, rows)
    print(f"Verified {len(rows)} copied artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("initialize", "verify", "refresh"))
    action = parser.parse_args().action
    if action == "initialize":
        initialize()
    else:
        verify(action == "refresh")
