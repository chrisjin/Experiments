# RTX 5090 attention-memory timing benchmark

The primary phase observes the five seed-0 width-16 trajectories for up to 900 seconds.
The width phase observes the same functions at widths 4 and 128 for up to 900 seconds.
Each trajectory targets 512 successful writes. The CUDA pilot provides the eager training
path, round-robin scheduling, and SQLite WAL journals with full synchronous durability.
The warm-up uses separate disposable journals. Each measured trajectory starts with its
own fresh cloned weights and Adam state.

Pass an NPZ fixture with `--fixture PATH`, or place it beside the runner as
`paired_fixture.npz`. With no fixture, the runner copies the seed-0 pilot stream into
its own workspace and regenerates the initial weights using the pilot's CPU generator.
It records verification hashes for the stream and each set of weights. Matched speedups
require verified pairing and a reached Mac checkpoint.

- `reports/launch_command.txt` records the detached launch and `reports/launch.log`
  records scheduler progress.
- `reports/runs/` holds the measured SQLite journals and resumable checkpoints.
- `reports/per_write.csv` and `reports/phases.json` are refreshed after each phase.
- `reports/preliminary/` holds the smoke and first-phase exports.
- `reports/final/` holds the final comparison, checkpoint ranges, and summary.
