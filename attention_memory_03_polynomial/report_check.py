"""End-to-end non-measured smoke test of the audit, exports, figures and archive."""

import sys
import threading
from tempfile import TemporaryDirectory
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from study import analyze
from engine import Trajectory
from storage import ROOT, data_for, json_save, load_config
from sweep import configure

import torch


def main():
    configure()
    cfg, fingerprint = load_config()
    fixture_cfg = {**cfg, "max_updates": 4, "gate_probability": 1.0, "seeds": [0]}
    preliminary = ROOT / "reports" / "preliminary"
    preliminary.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="report_fixture_", dir=preliminary) as temporary:
        folder = Path(temporary)
        arrays, metadata = data_for(folder / "data", 0, 3)
        manifest = {
            "configuration": fixture_cfg, "configuration_sha256": fingerprint, "length": 3,
            "order": ["Ref_s0", "Post3_s0", "Pre3_s0", "Mix3_s0"],
            "data": {"s0": metadata["arrays"]},
        }
        json_save(folder / "reports" / "run_manifest.json", manifest)
        for architecture in ("Ref", "Post3", "Pre3", "Mix3"):
            trajectory = Trajectory(
                folder / "reports" / "trajectories" / f"{architecture}_s0", architecture, 0,
                fixture_cfg, fingerprint, arrays, metadata, torch.device("cpu")
            )
            for _ in range(3):
                trajectory.run_key(threading.Event())
        result = analyze(folder)
        assert result["complete"] and result["actual"]["mode_checkpoints"] == 24
        assert result["actual"]["item_predictions"] == 48
        final = folder / "reports" / "final"
        json_save(preliminary / "report_pipeline_check.json", {
            "fixture_only": True, "passed": True, "audit_checks": result["checks"],
            "pngs_validated": len(list((final / "figures").glob("*.png"))),
            "archive_validated": True,
        })


if __name__ == "__main__":
    main()
