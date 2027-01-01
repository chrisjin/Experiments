import argparse
import fcntl
import os
import signal
import site
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

# python3 -I excludes the working directory and inherited PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, site.getusersitepackages())
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".mpl-cache")

import torch

from checks import correctness
from storage import ROOT, json_read, load_config
from sweep import configure, run_sweep


def gpu(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run the portable correctness suite with test --device cpu.")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if name != cfg["device_name"]:
        raise RuntimeError(f"Measured sweeps require {cfg['device_name']}, found {name}")
    return device


@contextmanager
def lock(path):
    with path.open("a+") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"An active process already holds {path}")
        yield


def test(cfg, device, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    result = correctness(cfg, device, output)
    print(f"{device} correctness {'passed' if result['passed'] else 'failed'} in {result['seconds']:.2f}s. {output}", flush=True)
    return result["passed"]


def paths(length, cfg):
    if length is None:
        return ROOT, None
    if length <= cfg["keys"]:
        raise SystemExit(f"Extension length must be greater than {cfg['keys']}")
    return ROOT / "extensions" / f"n{length}", ROOT


def analyze(destination):
    dependencies = ROOT / ".plot-deps"
    if dependencies.is_dir():
        sys.path.append(str(dependencies))
    from analysis import analyze_sweep

    with lock(destination / ".analysis.lock"):
        return analyze_sweep(destination)


def commit(destination):
    generated = [str(path) for name in ("data", "reports") if (path := destination / name).exists()]
    subprocess.run(["git", "add", "--", *generated], cwd=ROOT, check=True)
    result = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *generated], cwd=ROOT)
    if result.returncode == 1:
        subprocess.run(
            ["git", "commit", "--only", "-m", "Record polynomial attention memory sweep artifacts", "--", *generated],
            cwd=ROOT, check=True
        )
    elif result.returncode:
        result.check_returncode()


def execute(args, cfg, fingerprint):
    destination, original = paths(args.extend_to, cfg)
    destination.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with lock(destination / ".launch.lock"):
        preliminary = destination / "reports" / "preliminary"
        manifest = destination / "reports" / "run_manifest.json"
        if not manifest.exists():
            if not test(cfg, torch.device("cpu"), preliminary / "correctness_cpu.json"):
                raise SystemExit("CPU correctness failure")
            device = gpu(cfg)
            if not test(cfg, device, preliminary / "correctness_cuda.json"):
                raise SystemExit("CUDA correctness failure")
        else:
            device = gpu(cfg)
        if stop.is_set():
            return
        state = run_sweep(
            cfg, fingerprint, device, stop, destination, args.extend_to, original, args.retry_failures
        )
        if state != "paused":
            accounting = analyze(destination)
            if args.commit_artifacts:
                commit(destination)
            if not accounting["complete"]:
                raise SystemExit("Sweep ended with missing or invalid records; see accounting.json")


def detach(args, cfg):
    destination, _ = paths(args.extend_to, cfg)
    reports = destination / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-I", "-u", str(ROOT / "study.py"), "run"]
    if args.extend_to is not None:
        command.extend(("--extend-to", str(args.extend_to)))
    if args.retry_failures:
        command.append("--retry-failures")
    if args.commit_artifacts:
        command.append("--commit-artifacts")
    logfile = reports / "sweep.log"
    status_file = reports / "status.json"
    old_status_time = status_file.stat().st_mtime_ns if status_file.exists() else 0
    old_log_size = logfile.stat().st_size if logfile.exists() else 0
    with logfile.open("ab", buffering=0) as file:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=file, stderr=subprocess.STDOUT,
            cwd=ROOT, start_new_session=True
        )
    print(f"PID {process.pid}\nJournal {logfile}\nStatus {status_file}", flush=True)
    until = time.monotonic() + 12
    while time.monotonic() < until:
        if process.poll() is not None:
            with logfile.open() as file:
                file.seek(old_log_size)
                print(file.read())
            raise SystemExit(f"Background process exited during startup with status {process.returncode}")
        if status_file.exists() and status_file.stat().st_mtime_ns != old_status_time:
            print("Background sweep entered its running state.", flush=True)
            break
        time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description="Polynomial attention memory experiment")
    commands = parser.add_subparsers(dest="action", required=True)
    validate = commands.add_parser("test")
    validate.add_argument("--device", choices=("cpu", "cuda"), required=True)
    for command in ("start", "run"):
        action = commands.add_parser(command)
        action.add_argument("--extend-to", type=int)
        action.add_argument("--retry-failures", action="store_true")
        action.add_argument("--commit-artifacts", action="store_true")
    for command in ("analyze", "status"):
        commands.add_parser(command).add_argument("--extend-to", type=int)
    args = parser.parse_args()
    cfg, fingerprint = load_config()
    if args.action not in ("status", "start"):
        configure()
    if args.action == "test":
        device = torch.device("cpu") if args.device == "cpu" else gpu(cfg)
        if not test(cfg, device, ROOT / "reports" / "preliminary" / f"correctness_{args.device}.json"):
            raise SystemExit(1)
    elif args.action == "start":
        detach(args, cfg)
    elif args.action == "run":
        execute(args, cfg, fingerprint)
    else:
        destination, _ = paths(args.extend_to, cfg)
        if args.action == "analyze":
            analyze(destination)
        else:
            import json

            print(json.dumps(json_read(destination / "reports" / "status.json"), indent=2))


if __name__ == "__main__":
    main()
