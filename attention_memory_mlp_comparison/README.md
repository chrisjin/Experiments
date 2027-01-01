# Parameter-matched MLPs and attention for online associative memory

The [experiment brief](plan.md) specifies ten architectures, five paired seeds and 512 sequential writes per trajectory. The full sweep runs on one RTX 5090 with ten independent worker processes when enough trajectories remain.

## Reproduce

Run from this directory with Python 3.12, CUDA-enabled PyTorch with RTX 5090 support, NumPy, Pillow and NVIDIA's `nvidia-smi`. The exact Python, torch, CUDA and driver versions used by each run are recorded in `reports/events.jsonl`.

```sh
CUDA_VISIBLE_DEVICES=0 python3 check_protocol.py
CUDA_VISIBLE_DEVICES=0 python3 -u sweep.py --output reports/preliminary/smoke --smoke-items 48
python3 analyze.py --smoke-items 48
CUDA_VISIBLE_DEVICES=0 python3 -u sweep.py
python3 analyze.py
```

Re-run `sweep.py` with the same command to resume. Each trajectory's SQLite database atomically commits the current write, its correctness bitset and the latest model and Adam state. Interrupted in-flight writes repeat from the last committed checkpoint. The scheduler skips completed trajectories and refuses a concurrent scheduler on the same output directory. Per-trajectory logs are appended across restarts.

On a host with a systemd user service, the following runs the sweep and reports in the background. The wrapper retries failed workers once via the scheduler and commits available experiment artifacts. Manual foreground commands leave Git commits to the caller.

```sh
systemd-run --user --unit=attention-memory-mlp-comparison --property=Type=exec /bin/bash "$PWD/launch.sh"
```

## Run records

- [Configuration](config.json) contains the model shapes, budgets, writing protocol, seeds and analysis intervals.
- [Sweep journal](reports/sweep.log) and [structured events](reports/events.jsonl) record the background run.
- `reports/data/seed_N.pt` stores the paired datasets. The seed-indexed CPU data generator draws all Gaussian keys first, then independent uniform integer targets. A separate CPU generator initializes weights with `init_seed_base + 1024 × init_group + seed`. Plain and residual matched variants have the same initial weight hashes and independent parameters and Adam states.
- `reports/trajectories/*/trajectory.sqlite` stores identity and data and initialization hashes, write rows, packed item-level recall and the latest checkpoint. `journal.log` beside each database records progress and peak PyTorch worker allocations. Device memory is sampled across the sweep through `nvidia-smi`.
- `reports/preliminary/smoke/` holds smoke-only runs, reports and plots. Its curves cover one seed and 48 items. The smoke run completed 480 attempts in 8.03 seconds with 22,296 updates, or 46.45 updates per attempt. Extrapolation from measured wall throughput gives about 7 minutes. The launch estimate is 7–15 minutes to allow for later writing costs and reporting.
- [Final report](reports/final/report.md), [figure index](reports/final/figures.md) and the audit CSVs and JSON appear after analysis.

## Numerical protocol

All model math uses CUDA float32 with TF32 and mixed precision disabled. A CUDA graph captures one optimizer update followed by its success check. Replay stops at the first gate pass after an update or at the cap. The attention writer uses a fixed-size buffer with the revealed prefix and zero padding masked out as negative infinity. The last-row implementation is checked against the complete causal matrix for outputs and gradients. Full-visibility attention is evaluated only after writing, alongside the primary causal result. PyTorch's argmax resolves exact ties using the first class index.

Initial norm diagnostics are computed with a freshly reconstructed initialization after a trajectory finishes. They summarize the fixed key dataset without touching the training model or seeing its targets. Recall age bins in the configuration are left-closed and right-open. Each per-seed denominator counts item-checkpoint exposures, including items that failed their writing gate.
