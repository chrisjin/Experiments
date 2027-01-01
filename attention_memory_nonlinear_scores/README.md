# Online memory with nonlinear attention scores

This experiment compares 15 single-head designs using five paired random streams. Each trajectory attempts 512 sequential writes, with a maximum of 512 Adam updates per write. Causal and Full recall use the same trained checkpoints. The [experiment plan](experiment_plan.md) defines the models, gates, metrics, and comparisons. The [configuration](config.json) records the grid and execution limits.

## Verify and launch

Use Python 3.12 with NumPy, Matplotlib, and a CUDA-enabled PyTorch build with Blackwell support (SM 120). The verified host uses PyTorch `2.8.0.dev20250607+cu128`, CUDA 12.8, and one RTX 5090. The runner saves the effective environment. Install reporting dependencies with `python3 -m pip install -r requirements.txt` in the same environment as PyTorch. A local `.plot_deps` installation is also supported.

Run these commands from this folder.

```sh
python3 -u test_experiment.py -v
CUDA_VISIBLE_DEVICES=0 python3 -u test_experiment.py --device cuda -v

mkdir -p reports
CUDA_VISIBLE_DEVICES=0 nohup python3 -u experiment.py run >> reports/sweep.log 2>&1 </dev/null &
echo "$!" > reports/sweep.pid
```

The launcher checks for the RTX 5090, uses float32, disables TF32 and autocast, and enables deterministic PyTorch algorithms. Each worker runs one trajectory in its own process with one Adam state and counter. It uses the fused PyTorch Adam implementation on CUDA. The launcher starts with four pilot trajectories on seed 0 through key 16 and advances automatically to the 75-run grid. The grid reuses those pilot prefixes and schedules up to ten workers. A CUDA out-of-memory error reduces the worker limit and retries from the affected journal.

The prelaunch estimate was 3–8 hours based on short single-trajectory CUDA fixtures. Long prefixes, write difficulty, and GPU contention can change this materially. During the sweep, the runner records measured aggregate attempts and updates per second, plus a remaining-time estimate recalculated from completed attempts. Early estimates reflect mostly short prefixes.

## Inspect, resume, and extend

```sh
tail -f reports/sweep.log
python3 experiment.py status

# After verifying the saved PID still belongs to this scheduler, request a checkpointed stop.
kill -TERM "$(cat reports/sweep.pid)"

# Once the previous scheduler has stopped, use the launch command above to resume.
# To continue the same grid beyond 512 keys, pass a larger horizon when launching.
CUDA_VISIBLE_DEVICES=0 nohup python3 -u experiment.py run --horizon 768 >> reports/sweep.log 2>&1 </dev/null &
echo "$!" > reports/sweep.pid

python3 experiment.py analyze
```

A scheduler lock prevents duplicate launches. Each SQLite journal stores the last committed evaluation and the latest pending write. A commit saves both visibility histories and the corresponding model, optimizer, RNG, and progress counters in one transaction. Long writes save a pending checkpoint every 32 successful Adam updates. After an abrupt interruption, resume may recalculate work performed since the last durable checkpoint. The durable step index, gate status, and trace prevent duplicate records or extra updates within the write budget. Graceful stop saves the latest checked step. Passing a new larger horizon preserves the paired prefix and optimizer state. Existing 385–512 comparisons and the checkpoint-512 snapshot remain anchored at their original indices. To start a separate set of results, use `--root /path/to/new/results`.

## Files

| Path | Contents |
|---|---|
| `data/stream_s*.pt` | Verified CPU inputs and labels, prefix hashes, and stream RNG states |
| `reports/manifest.csv` | 75 conditions, data digests, parameter counts, named initialization streams, and tensor hashes |
| `reports/environment.json` | Recorded runtime, CUDA device, driver, and precision |
| `reports/sweep.log`, `reports/progress.json` | Timestamped run progress, throughput, ETA, and per-trajectory state |
| `reports/journals/*.sqlite` | Checkpoints, per-attempt records, confidence traces, and packed triangular items for both modes |
| `reports/preliminary/` | Correctness logs, pilot status, and on-demand analysis while runs are active |
| `reports/final/` | Final Markdown report, PNG figures, accounting, individual-seed and aggregate CSVs |

`metrics.decode(blob, position)` returns a two-row array in Causal, Full order. Each item contains a prediction, correctness and tie flags, true-class probability, and true-class log probability. An SQLite read transaction or backup is the safest way to copy a live journal alongside its WAL. Per-attempt CSVs use evaluated writes. A numerical failure is flagged separately with its pending key, last finite step, and failure stage. Time in the attempt tables measures synchronized training and evaluation. Use the sweep log for wall time including checkpoint and scheduling overhead.

Fixture comparisons use `rtol=3e-5` and `atol=4e-6`. Live readouts check newest-logit agreement at `rtol=3e-4` and `atol=3e-4` across the training forward, Causal evaluation, and Full evaluation. This accommodates shape-dependent float32 rounding. The report pipeline reads committed data and generates results automatically after all trajectories reach their horizon or end with a recorded numerical error.

The repository includes the final recall plots and the per-seed exports that
feed them. To regenerate the 20 PNGs and the aggregate CSV from those exports,
run `python3 recall_plots.py` from this folder.
