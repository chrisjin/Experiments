# Online memory capacity of one attention head

The experiment compares six Q/K projection widths, seven attention weight functions, and five paired seeds. Each trajectory trains on the newest association only. Causal and full recall use the same parameters and are measured immediately after every successful write. See [the experiment brief](experiment_plan.md) and [the configuration](config.json).

## Setup and verification

Use an arm64 Python 3.13 installation on an Apple Silicon Mac with Metal access. Run these commands from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -u test_experiment.py -v
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -u test_experiment.py --device mps -v
```

The tests cover attention weights, frozen causal prefixes, newest-query logits and gradients, dead ReLU with and without optimizer momentum, first crossings, and checkpoint recovery. They print maximum absolute differences by tensor at `rtol=2e-5` and `atol=2e-6`. The live run checks newest logits at `rtol=3e-4` and `atol=3e-4` to accommodate shape-dependent float32 rounding. Both tests passed on this Mac under PyTorch 2.9.1. If the restricted shell reports MPS unavailable while the same command works in Terminal, launch from a Metal-enabled session.

## Launch, inspect, resume, and extend

```sh
# Start or resume on MPS. An existing scheduler holds an exclusive workspace lock.
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -u experiment.py run

# Inspect while it runs.
.venv/bin/python experiment.py status --verbose
tail -f runs/launch.log

# Request a larger full horizon after gracefully stopping the active scheduler.
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -u experiment.py run --horizon 768

# Regenerate tables and report from committed data. PNGs require terminal results.
.venv/bin/python experiment.py analyze
.venv/bin/python experiment.py analyze --tables-only

# Export plots and right-censored results after a graceful stop.
.venv/bin/python experiment.py analyze --stopped
```

The default launch runs the seven pilot trajectories at width 16 and seed 0 for up to 32 writes each. After two minutes of pilot scheduling, the same scheduler switches to all 210 conditions, carrying the pilot checkpoints forward. It rotates every 128 updates or eight successful writes. These limits schedule work only. An unresolved write can continue indefinitely and is revisited in future rounds. For a foreground launch, press Ctrl-C for a graceful stop. For the initial detached launch, run `kill -TERM "$(cat runs/scheduler.pid)"` only while that PID belongs to the scheduler. A stopped or interrupted scheduler can resume with the original launch command. If the Mac sleeps, the detached process can continue when it wakes.

## Data and output

- `data/stream_s*.pt` holds the prefix and the two independent generator states per seed. The manifest records the seed mapping, parameter counts, and SHA-256 hashes for stream and weight pairing. Seeds are drawn from independent CPU generators, and weights are cloned before being moved to MPS.
- `runs/manifest.csv` lists all planned conditions. `runs/environment.json` records the runtime, and `runs/pilot.json` records pilot coverage, pending updates, time, and Metal memory.
- Each `reports/journals/*.sqlite` contains the last successful and optional pending checkpoint, including optimizer and RNG states. Each successful write and its triangular history are committed in the same SQLite transaction. Copy a live database with SQLite's backup command to capture its WAL safely.
- `writes.record` is JSON with training confidences, costs, and paired readout metrics. `writes.history` is a compressed structured array for causal and full recall, decoded by `metrics.decode`. It stores predicted class, float32 true-class probability, correctness, and a tie flag for every visible query row. Ties choose the lowest class index.
- `reports/preliminary/` contains interim tables and snapshots, which can include trajectories at different checkpoints. The scheduler exports the final report, plots, and tables to `reports/final/` after every trajectory reaches the requested horizon, has a proved write failure, or ends with a numerical error. An unresolved write keeps the sweep open. After a graceful stop, `analyze --stopped` writes a labeled export to `reports/final/` with capacity bounds for unfinished trajectories whose recall thresholds remain unobserved. Curves at later checkpoints and ages use the surviving runs. An undefined rate or unavailable plateau estimate is blank in CSV.

## CUDA timing pilot

Use a CUDA-enabled PyTorch build with support for your GPU. For the RTX 5090,
verify that the build supports Blackwell (SM 120). The default run device
remains MPS. Run these commands from this directory to verify CUDA and time
the original width-16, seed-0 pilot in a separate workspace.

```sh
python3 -u test_experiment.py --device cuda -v
python3 -u experiment.py --root reports/preliminary/cuda_pilot run --device cuda --pilot-only
```

For a matched Mac timing, run the same pilot from a fresh workspace using
`--root reports/preliminary/mps_pilot run --device mps --pilot-only`.
Compare elapsed time if both pilots finish the same work. If either hits the
time budget, compare optimizer updates per second alongside the per-condition
write counts and statuses. The pilot uses short prefixes and one width, so
its rate is only a rough guide to full-sweep runtime.

For a full CUDA run, use a separate workspace with
`--root cuda_sweep run --device cuda`. Use the same root for status, analysis,
and resume commands. Checkpoints are tied to the backend and PyTorch version.
