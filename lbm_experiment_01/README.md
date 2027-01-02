# Experiment 01 · Latent Belief Mixing

The [experiment brief](plan.md) defines ten causal mixers, three block tiers, three datasets and five paired seeds. The default queue contains 575 runs and 377,600 optimizer updates. The optional full grid adds 625 cells.

## Setup

Run these commands from this folder on a CUDA-capable workstation with Python 3.12. The [recorded runtime](reports/runtime.json) gives the exact PyTorch, CUDA, NumPy, Tokenizers and Triton versions used in preflight. Use a CUDA build of PyTorch and a matching Triton version for the GPU.

```bash
python3 -m pip install --target .plot-deps matplotlib==3.11.2
python3 sweep.py prepare
python3 sweep.py manifest
```

Preparation downloads the pinned original source files when the cache is missing. The [Shakespeare provenance](reports/data/shakespeare.json), [TinyStories provenance](reports/data/stories.json) and [noise provenance](reports/data/noise.json) record the sources, hashes, sample counts and seeds. The folder also contains the TinyStories tokenizer, split IDs and fixed window indices. The original corpora, encoded caches, Triton binaries and weights are local.

## Verify and measure

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR="$PWD/.triton"
python3 checks.py
python3 pilot.py
```

The [smoke checks](reports/preliminary/smoke/checks.json) cover causal and padding invariants, mixer counts, GPU forward and backward agreement, the noise oracle, matched seeding, learning and interrupted resume. The [GPU pilot](reports/preliminary/pilot.json) records mixed throughput and memory at 1, 2, 5 and 10 jobs. Its chosen concurrency and duration estimate are used for the initial sweep.

The run uses FP32 master parameters and activations with CUDA TF32 enabled for supported matrix operations. The fused pairwise kernel accumulates in FP32. Each single-GPU worker uses one CPU thread. Language batches use up to 32 windows per microbatch and noise batches accumulate four microbatches of up to 32 sequences. The queue lowers concurrency first on GPU memory errors and then reduces microbatch size while keeping the effective batch fixed. A numerical retry resumes from the last finite checkpoint with TF32 disabled.

## Launch, resume and report

Launch or resume the default stages in the background with the same command.

```bash
python3 sweep.py launch --suite default --commit-results
```

The queue owns an exclusive lock. Each completed cell is verified against the fixed budgets, split counts and final weight hash before reuse. Interrupted cells resume from their rolling checkpoint. The queue writes stage summaries in `reports/preliminary` and a final audit, report and figures in `reports/final`. The `--commit-results` flag commits generated text and figure artifacts in this experiment folder after the queue finishes. Checkpoints are retained locally. Add `--retry-failed` if a previously terminal failure can now be retried.

Inspect the [manifest](reports/manifest.csv), [run table](reports/runs.csv) and `reports/sweep.jsonl` for the planned cells and queue journal. Per-run journals and worker logs are in `reports/journals`, and the launcher writes output to `reports/sweep.log`.

Run these separately when the queue is idle.

```bash
python3 sweep.py report --suite default
python3 sweep.py launch --suite full-grid --commit-results
python3 sweep.py report --suite full-grid
```

The default runs are reused by the full grid. Use `python3 sweep.py run` with the same flags to run in the foreground.

Report regeneration checks final weights and journals against the manifest and fixed evaluation counts. The [completion audit](reports/final/completion_audit.json) records the verified totals. The [research report](reports/final/report.md) links the figures and the matched seed tables.
