# LBM Experiment 03 | Where do content interactions help?

The [experiment specification](plan.md) freezes 12 eight-block TinyStories layouts and five paired seeds. Layout IDs A–L identify the ordered model configurations. Mixer codes AT, GR, H, and J0 identify the single-head attention, GRU, position-only belief, and gated-content belief mixers. Production trains 60 independent models for 4,096 successful updates each using an effective batch of 32 at context 64.

Run the commands from this directory on an Ubuntu workstation with a compatible CUDA PyTorch build and an RTX 5090. The [copy manifest](COPY_MANIFEST.csv) and [source notes](setup_notes.md) document the Experiment 02 files copied before adaptation. The prepared dataset, tokenizer, sample streams, and reference weights are local regular files. Experiment 02 is unnecessary after setup. Install the versions in the [requirements file](requirements.txt) in a fresh environment when the pinned runtime is unavailable.

## Prepare and verify

```bash
python3 copy_inputs.py verify
python3 sweep.py prepare
python3 sweep.py manifest
python3 independence.py
```

`copy_inputs.py initialize` is the one-time bootstrap for a fresh, empty experiment staging directory with an Experiment 02 sibling. It refuses to overwrite existing copies. `python3 sweep.py prepare --force` rebuilds TinyStories from the pinned source when reconstruction is needed. The run identity includes the data fingerprint, layout, budget, and training-code fingerprint. Preserve an existing run directory when changing inputs or code.

The isolation check stages the project under `/tmp`, removes inherited project import paths, checks module origins, and exercises data loading, optimizer updates, restart, fixed-weight interventions, report generation, and ZIP validation. For the same smoke checks in place, run `python3 checks.py` with `TRITON_CACHE_DIR` and `MPLCONFIGDIR` rooted in this project.

## Pilot, reference, and production

```bash
python3 evaluation.py --reference-preflight
python3 evaluation.py --reference-only
python3 pilot.py
python3 sweep.py launch
```

Running `python3 sweep.py` uses the default sequence of preparation, isolation checks, the matched pilot, reference reproduction, and a background launch. The pilot uses five representative layouts once at concurrency 5 and three times at concurrency 15, with independent state for each worker and the same synchronized timing window. The measured ratio informs the ETA. Production defaults to 15 workers. On a resource failure the worker first retries with smaller microbatches while keeping the effective target count and learning-rate schedule fixed. A persistent failure at the minimum microbatch is logged with the resulting concurrency shortfall.

The queue journal is `reports/sweep.jsonl`, the run status table is `reports/runs.csv`, and each worker writes progress to `reports/journals/`. The queue fills slots as jobs finish and records five-second intervals with the exact IDs advancing optimizer steps. After training drains, a separate evaluation pass scores the full test set, context suffixes, and frozen interventions. Evaluation caches are keyed by weights, input manifest, and implementation hashes.

## Resume and generate the report

```bash
python3 sweep.py launch
python3 sweep.py launch --retry-failed
python3 sweep.py evaluate
python3 copy_inputs.py verify
python3 sweep.py report
```

The queue lock prevents a second launch while the first is active. Atomic rolling checkpoints include sampler, optimizer, scheduler, diagnostics, and RNG state. Resume discards journal updates beyond the last durable step and replays their training inputs. Use `--retry-failed` after resolving a terminal worker failure. Use `evaluate` to resume evaluation after training ends. After the experiment is complete, `report` writes the audit, paired comparisons, tables, figures, and verified ZIP under `reports/final/`. Checkpoints, raw data, and worker logs stay on the workstation.
