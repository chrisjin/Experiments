# Experiment 02 · Latent Belief Mixing depth and content gates

The [experiment specification](plan.md) compares ten causal mixers on TinyStories using width 64, context 64 and independent Tier 3 blocks at depths 1, 2, 4 and 8. The default queue has 200 fresh runs with five paired seeds and 4,096 updates per run. It finishes seed 101 across all 40 configurations before scheduling the remaining 160. The [copy manifest](COPY_MANIFEST.csv) and [setup notes](setup_notes.md) document the independent implementation and data provenance.

## Environment and data

Run from this directory with Python 3.12, a compatible NVIDIA driver and the CUDA build of PyTorch recorded in [runtime metadata](reports/runtime.json). The runtime matches the recorded CUDA 12.8 build on the experiment workstation. Install the pinned plotting dependency locally, then prepare or validate TinyStories.

```bash
python3 -m pip install --target .plot-deps matplotlib==3.11.2
python3 sweep.py prepare
python3 sweep.py manifest
```

Preparation uses a local verified cache when present and downloads the original pinned TinyStories files when it has to rebuild. Original data and checkpoints stay local. The loader memory-maps verified token and paired training-index arrays so workers share read-only pages. The [data fingerprint and ordered sample hashes](reports/data/streams.json) record how each seed pairs across runs.

## Smoke tests and pilot

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR="$PWD/.triton"
export MPLCONFIGDIR="$PWD/.matplotlib"
python3 independence.py
python3 checks.py
python3 pilot.py
```

The independence test stages only Experiment 02 inputs outside the repository, clears project import paths and exercises imports, forward and backward checks, learning, checkpoint replay and report/ZIP generation. The [pilot](reports/preliminary/pilot.json) measures one, two and five GPU workers. Its estimate includes validation, test and diagnostics and uses the highest-throughput concurrency below the pilot's memory threshold.

## Start or resume

```bash
python3 sweep.py launch --suite default --commit-results
```

This command detaches the queue and also resumes compatible checkpoints after interruption. Use `--retry-failed` to retry a previously terminal cell. A queue lock protects run claims. The experiment uses FP32 training with TF32 enabled, an effective batch of 32, and AdamW. On CUDA memory failure the queue lowers concurrency and then microbatch size if needed. Numerical failures get one retry from the last finite checkpoint with the same precision and optimizer. Reported effective targets exclude replayed updates.

The queue journal is [reports/sweep.jsonl](reports/sweep.jsonl), the initial manifest is [reports/manifest.csv](reports/manifest.csv), and the status table is [reports/runs.csv](reports/runs.csv). Per-run JSONL and worker logs live in `reports/journals/`. The queue writes [reports/final/report.md](reports/final/report.md) and `reports/final/lbm_experiment_02_results.zip` after the default sweep. With `--commit-results`, it commits generated experiment artifacts to the local repository.

Regenerate the report with the queue idle.

```bash
python3 sweep.py report --suite default
```

The optional 50-cell suite uses fresh initialization and an 8,192-update schedule. Its IDs and final report are separate.

```bash
python3 sweep.py launch --suite long --commit-results
python3 sweep.py report --suite long
```

## Measurement details

The CUDA belief kernel reduces strict-history messages in FP32 and uses an analytic backward. Content gates multiply query channels before the channelwise product with keys, an equivalent factorization with FP32 rounding. Right padding is masked, and every TinyStories window starts a fresh recurrent state. The final relative-position row is preserved and unused. Every held-out window uses the original paired split and boundary convention.

Checkpoints retain optimizer, scheduler, RNG, next sampler position and diagnostics. Per-update journals record successful targets, pre-clip gradient norm, actual clip coefficient and learning rate. Layerwise gradient norms are sampled before clipping every 64 updates and at gate snapshot steps. Activation summaries and pair distributions use the same fixed subset of up to 128 validation windows. Pair histograms retain explicit underflow and overflow counts. Global activation metrics are arithmetic means of per-layer metrics. Jlin records hypothetical outer saturation.

For context sensitivity, the original protocol reindexes absolute positions. The target-aligned protocol ends at position 63 and shifts the distribution of starting positions. The intervention passes remove either content or position contributions in the forward path and restore the model mode after each pass.
