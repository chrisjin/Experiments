"""Stage Experiment 03 outside the repository and verify its normal entry points."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from protocol import ROOT, read_json, save_json


def main():
    sources = [*sorted(ROOT.glob("*.py")), ROOT / "config.json"]
    sources.extend(path for path in (ROOT / "reports" / "data").iterdir() if path.is_file())
    sources.extend(path for path in (ROOT / "data" / "prepared" / "stories").iterdir() if path.is_file())
    sources.extend(ROOT / name for name in ("README.md", "COPY_MANIFEST.csv", "requirements.txt", "plan.md"))
    with TemporaryDirectory(prefix="lbm03-independence-", dir="/tmp") as location:
        staged = Path(location)
        for source in sources:
            destination = staged / source.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        plotting = ROOT / ".plot-deps"
        if plotting.is_dir():
            shutil.copytree(plotting, staged / plotting.name)
        env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   TOKENIZERS_PARALLELISM="false", PYTHONSAFEPATH="0",
                   TRITON_CACHE_DIR=str(staged / ".triton"), MPLCONFIGDIR=str(staged / ".matplotlib"))
        env.pop("PYTHONSAFEPATH")
        check_origins = """
import json
from pathlib import Path
import data, diagnostics, metrics, models, pair_kernel, protocol, provenance, report, train
root = Path.cwd()
modules = (data, diagnostics, metrics, models, pair_kernel, protocol, provenance, report, train)
paths = {module.__name__: str(Path(module.__file__).resolve().relative_to(root)) for module in modules}
paths["prepared_data"] = str(data.PREP.resolve().relative_to(root))
paths["fixed_indices"] = str(data.PROVENANCE.resolve().relative_to(root))
assert protocol.ROOT == root
print(json.dumps(paths))
"""
        origins = subprocess.check_output([sys.executable, "-c", check_origins], cwd=staged, env=env, text=True)
        subprocess.run([sys.executable, "checks.py"], cwd=staged, env=env, check=True)
        smoke = read_json(staged / "reports" / "preliminary" / "smoke" / "checks.json")
        smoke["independence"] = {"status": "pass", "outside_repository": True, "origins": json.loads(origins)}
        save_json(ROOT / "reports" / "preliminary" / "smoke" / "checks.json", smoke)


if __name__ == "__main__":
    main()
