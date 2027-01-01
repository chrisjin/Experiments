# Online memory in single-head polynomial attention

[Experiment plan](experiment_plan.md) · [Configuration and formulas](config.json)

The sweep compares sixteen single-head attention architectures across five paired seeds.
Each trajectory makes 512 Causal write attempts with a cap of 512 Adam steps per attempt.
The same checkpoint is evaluated under Causal and Full visibility. The 80 trajectories
share one RTX 5090 and use up to ten independently scheduled worker slots.

## Commands

Run these commands from the experiment folder with Python 3.12, NumPy and a CUDA-capable
PyTorch build installed. The measured sweep requires the RTX 5090. If the machine
exposes multiple GPUs, set CUDA_VISIBLE_DEVICES to the desired RTX 5090 before launch.

    cd /home/shikaijin/PPP/Experiments/attention_memory_03_polynomial
    python3 -m pip install --target .plot-deps 'matplotlib==3.11.2'
    python3 -I study.py test --device cpu
    python3 -I study.py test --device cuda
    python3 -I report_check.py
    python3 -I study.py start --commit-artifacts

The start command prints the detached PID and the logs. A fresh run executes both
correctness suites before training. The first ten runs cover all families, continue
on the original grid, and emit their first gate outcomes in the execution journal.
The runner generates the report after the queue drains and commits its artifacts
when launched with the commit flag.

    python3 -I study.py status
    tail -f reports/sweep.log

Use SIGTERM with the printed PID for a checkpointed pause. Resume with the same start
command. If you have resolved a trajectory failure and want to retry that trajectory,
use the explicit retry flag. Completed trajectories are retained.

    python3 -I study.py start --commit-artifacts
    python3 -I study.py start --commit-artifacts --retry-failures

After a complete base sweep, the extension command copies its committed prefix into
an independent folder before generating new data and continuing the trajectories.
Reusing the same extension length resumes that extension. The base report retains
its original 512-key horizon.

    python3 -I study.py start --commit-artifacts --extend-to 640
    python3 -I study.py analyze
    python3 -I study.py analyze --extend-to 640

The analyze command reads committed records and regenerates all tables and figures
without training. It reports unfinished and invalid trajectories explicitly.

## State and outputs

| Path | Contents |
| --- | --- |
| data/ | Five PCG64 seed bundles, stream IDs and RNG states, array shapes and SHA-256 checksums |
| reports/preliminary/ | CPU float64, CUDA float32 and report-pipeline correctness results |
| reports/environment.json | GPU, driver, PyTorch, CUDA, precision and deterministic settings |
| reports/run_manifest.json | Immutable configuration digest, seed identities, horizon and submission order |
| reports/sweep.log | Background process log |
| reports/status.json | Latest attempts, outcomes, Adam steps, worker slots, measured throughput, memory and ETA |
| reports/execution.jsonl | Time-stamped execution events, launch prefixes and progress snapshots |
| reports/trajectories/ | Per-attempt journals, traces, item histories and atomic checkpoints |
| reports/final/ | Report, audit, figures, CSVs, data dictionary and portable ZIP |

Each item record uses little-endian fields prediction (uint8), correct (uint8),
probability (float32), and log_probability (float32). Each mode stores triangular,
checkpoint-major records. The zero-based record offset of the first item at
checkpoint N is N(N−1)/2. Checkpoint byte offsets delimit committed data.

The portable dense reference suite uses absolute tolerance 2e-11 and relative
tolerance 2e-10. CUDA float32 comparisons use 2e-5 absolute and 2e-4 relative on
the small fixtures. The sweep uses 3e-4 absolute and relative for the newest-logit
check because matrix products can reduce in different orders on long prefixes.
TF32 and mixed precision are disabled. Optimizer steps, weights and moments live
in independent state per trajectory. Checkpoints include the first pending update,
periodic pending updates, graceful interruption state and each completed
evaluation. A hard kill can lose work after its last atomic checkpoint.
