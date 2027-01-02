# LBM Experiment 03 | Where do content interactions help?

Implement, run, monitor, audit and analyze this experiment on one Ubuntu workstation with one NVIDIA RTX 5090. Produce English code, documentation, plots and a measured English report. Work through completion in this session, including training and evaluation. Use the shell, repository files and direct data access. Avoid GUI automation and Computer Use. This specification is sufficient for a fresh session.

**Run 15 independent training jobs concurrently on the same GPU.** This is a fixed production request. Keep 15 training slots occupied while enough runnable jobs remain. A job is one independently initialized eight-block language model with its own seed, parameters, optimizer and journal. The suite contains 12 layouts × 5 paired seeds = 60 fresh trainings. Frozen-checkpoint evaluations are separate. A short 5-versus-15 throughput comparison must never auto-select 5 for production.

## 1. Questions and scope

Experiment 02 used eight-layer TinyStories models at width and context 64. Mean test cross-entropy (CE in natural-log units per target) was 2.9925 for single-head attention, 2.8086 for GRU, 2.9357 for position-only H and 2.9193 for gated J0. In J0, layers 7–8 accounted for about 81% of the sum of layerwise mean-square gated content signals. That statistic measures magnitude. The effect on prediction requires interventions.

Freeze the layouts, contrasts, data, seed streams and evaluation masks before looking at new results. Run the frozen analyses and all training layouts regardless of intermediate rankings.

1. **Frozen weights.** How much does prediction change if we remove gated QK in specific layers, truncate learned relative positions, or remove the inner atanh correction? Compare shallow and deep interventions of equal size.
2. **Retraining.** Can an eight-layer model using gated QK in only the last two or four blocks retain the accuracy of training with gated QK everywhere? Does ordering matter at identical parameter counts? How do hybrids with attention or GRU compare?
3. **Repetition and context.** Measure changes on seen and unseen targets and on fixed targets with different available history. Treat repetition as token identity. It does not establish semantic inference or retrieval.
4. **Throughput.** Measure whether increasing simultaneous jobs from 5 to 15 changes total training targets per wall-clock second. Report results even if the speedup is negative.

TinyStories only. Tier 3 only. Eight blocks, width 64, context 64, seeds 101, 202, 303, 404, 505. No extra depth, context-training, learning-rate or architecture sweeps. Retain all outcomes.

## 2. Create an independent sibling project

Locate the local Experiments repository, usually ~/PPP/Experiments, using the current directory, Git and the directory tree. Read the applicable project instructions. Create lbm_experiment_03/ beside lbm_experiment_02/. Preserve existing work and resume only compatible Experiment 03 runs. Keep all experiment files inside 03 except disposable isolation-test staging. Leave all earlier experiments untouched. Do not push or publish.

- Inspect the actual Experiment 02 sources, tests, README, configuration, runs.csv, manifests, queue, evaluators and data paths. Record the revision and hashes of reused sources. Treat 02 as read-only, including its caches and checkpoints.
- **Physically copy reusable files first.** Copy unchanged code byte-for-byte, including the data pipeline, sampler, model components, initialization, optimizer, training loop, queue, kernels, evaluators, checkpoint logic, tests and reporting as applicable. Adapt only the copies, especially the heterogeneous block constructor, scheduling, interventions and aggregation. Preserve original kernels where compatible. Do not rewrite identical functions. Never import from 02 or link the folders via symlinks, hardlinks, editable installs, parent path hacks or subprocess calls. No old results as new measurements.
- Create COPY_MANIFEST.csv with relative source and destination, original SHA-256, pre-edit copy SHA-256, final SHA-256, status and reason. Verify matching hashes and distinct inodes before changes. Copy the needed dataset artifacts, splits, tokenizer, evaluation indices and metadata as regular files into 03. Copy only the five relevant old final checkpoints if available, isolated under reference_02/. Keep raw data, weights and logs out of Git. Store portable paths relative to 03.
- If 02 is missing, check local Git history and other local project copies. Use the standalone protocol below for missing pieces. Document provenance and any comparability gaps. Never require the old directory after setup.
- Before production, stage just the new project and its needed local inputs in a temporary directory outside the repository. Clear inherited project import paths. Verify module origins, data loading, an optimizer update, reload, a frozen intervention and report generation with no reads from older experiments. Recheck original source hashes at completion. Keep a copy of this specification, tested commands, dependency versions, configs and data manifests in 03.

## 3. Model definitions and layouts

Use four mixer codes AT, GR, H, J0. Their Experiment 02 identifiers were A, C, H, J0 respectively. Keep **layout_id** separate from **mixer_code** throughout. In particular, layout B below uses GRU. In the table, left to right means earliest to latest, and × denotes repetition of independent blocks. Each row has eight blocks.

| Layout | Blocks 1–8 | Total trainable parameters | Role |
|---|---|---:|---|
| A | AT×8 | 670720 | Single-head attention |
| B | GR×8 | 739328 | Recurrent reference |
| C | H×8 | 670720 | Position-only reference |
| D | J0×8 | 736768 | Full gated reference |
| E | H×6 J0×2 | 687232 | Late two content blocks |
| F | H×4 J0×4 | 703744 | Late four content blocks |
| G | J0×4 H×4 | 703744 | Early four, reverse of F |
| H | H×6 AT×2 | 670720 | Late two attention blocks |
| I | H×4 AT×4 | 670720 | Late four attention blocks |
| J | H×6 GR×2 | 687872 | Late two recurrent blocks |
| K | GR×2 H×6 | 687872 | Early two, reverse of J |
| L | GR×6 AT×2 | 722176 | Recurrent prefix and attention suffix |

Use the table exactly. G reverses F. Comparing G to E changes both placement and number of gated blocks. Save the expanded ordered list in every run config and reconstruct it from the checkpoint for verification.

Inputs have shape [batch,time,64]. Add learned token embeddings for 2,048 symbols and learned absolute positions 0–63 once. Use an untied linear vocabulary head with bias, no final norm and no dropout. Each pre-norm block has separate RMSNorm gains initialized to one, epsilon 1e-5, no norm bias. FFN hidden width 176. All maps except the vocabulary bias and standard GRU biases are bias-free.

```text
x = RMSNorm1(X)
U = X + Mixer(x)
v = RMSNorm2(U)
Y = U + (SiLU(v W1) * (v W2)) W3
```

Here * is elementwise multiplication. All mixer projections map 64 channels to 64 channels. Reset all states per window, mask padding and preserve causality at every layer.

- **AT** uses Q=xWq, K=xWk, V=xWv. For valid i <= t apply the causal mask before softmax over dot(Q_t,K_i)/8, sum weighted V_i, then apply Wo. Include the diagonal. One head.
- **GR** uses one standard batch-first unidirectional PyTorch GRU with input and hidden size 64, both biases enabled, zero initial state and whole-sequence output. No extra projection. Each GR has its own state and parameters.
- **H and J0** use a=xWa, b=xWb, independent Wo and a trainable per-layer zero-initialized table P of shape [64,64]. For strict history i < t, lag=t-i and P_lag=P[lag-1,:] in zero-based code. Only rows 0–62 can be reached. Retain row 63 for compatibility and exclude it from lag summaries. H uses no Q/K parameters. J0 also has q=xWq, k=xWk and one free signed 64-vector alpha per layer, initialized exactly to zero. Wq and Wk have nonzero random initialization. There is no dot product or normalization over time in these mixers.

```text
content_ti  = alpha * q_t * k_i                  (J0 only)
R_ti        = P_lag                              (H)
R_ti        = P_lag + content_ti                 (J0)
u(r,b)      = tanh(r) * tanh(b)
F(r,b)      = atanh(u(r,b))
            = 0.5 * (logcosh(r+b) - logcosh(r-b))
logcosh(z)  = logaddexp(z,-z) - log(2)
S_t         = sum over valid i < t of F(R_ti,b_i)
Mixer(x)_t  = tanh(a_t + S_t) Wo
```

Empty history gives S_t=0. Use the stable logcosh identity or the numerically equivalent tested Experiment 02 FP32 kernel. No arbitrary atanh clipping. Use verified query chunking when needed. Verify reference parity for outputs and derivatives including large arguments.

Expected shared embedding, positions and head total 268,288. A single AT or H block adds 50,304, GR adds 58,880 and J0 adds 58,560. Check actual counts and optimizer groups for each layout. Verify no accidental weight sharing, dormant Q/K in H, leakage or padding effects.

## 4. Data, paired initialization and training

Prefer the exact copied Experiment 02 inputs. Check actual hashes against the reference fingerprints at the end using the original serialization. Record actual hashes independently. Diagnose mismatches before production. If exact replication is impossible, use one documented, internally consistent rebuilt dataset for all new runs and keep incompatible historical comparisons separate.

Rebuild procedure when needed:

1. Take the original TinyStories training and validation text from https://huggingface.co/datasets/roneneldan/TinyStories at the locally pinned revision when available. Use TinyStories-train.txt and TinyStories-valid.txt, excluding V2. Parse whole stories, convert CRLF to LF, strip outer whitespace and deduplicate by SHA-256 of canonical text.
2. Sort distinct official validation stories by digest. First 2,000 are validation, next 2,000 test. Exclude the whole official validation pool from training. Take the first 50,000 eligible distinct training stories in original source order. Record story IDs and split hashes.
3. Train one deterministic byte-level BPE only on training text. Vocabulary 2,048 includes all bytes, BOS and EOS. Encode stories independently with BOS/EOS. Draw 65-token spans uniformly over valid within-story training starts with replacement. The first 64 are inputs and the shifted 64 are targets. No padding in training.
4. Validation and test use sequential windows of 64 nonoverlapping targets per story, masking tails. Use copied evaluation indices or choose up to 1,024 validation and 4,096 test windows without replacement with seed 20270102. The matching historical test set contains 231,715 valid targets. Freeze windows, masks and order across all evaluations. Never cross stories.

Each seed gets a single ordered training-index stream shared across all 12 layouts, independent of worker assignment, evaluation, restart and microbatching. Precompute or use a deterministic counter-based sampler. Hash the executed order. Use named initialization streams by seed, absolute block depth and tensor role, preserving Experiment 02 streams when compatible. Match all common initial tensors bit-for-bit, including embeddings, head, FFNs, norms and homologous mixer weights at matching depths. Adding Q/K must not shift other RNG. Ensure layouts C, D, E, F and G give the same initial logits within numerical tolerance. At zero gate check zero first data gradients on J0 Wq/Wk, an accessible alpha gradient, then later nonzero Q/K gradients on a nondegenerate batch. Separate AdamW decay from data gradients.

- Train each of 60 fresh runs for exactly 4,096 successful optimizer updates. Effective batch 32 × 64 = 2,048 valid target tokens per update. Each run sees 8,388,608 target presentations. The full production ledger must have 245,760 updates and 503,316,480 presentations. Exclude pilots, frozen evaluations and replayed work.
- Use FP32 with TF32 enabled as in 02. Start with microbatch 32. AdamW betas (0.9,0.95), eps 1e-8, matrix decay 0.01 excluding embeddings, P, norms, biases and alpha. Peak LR 1e-3 with 205 linear warmup updates then cosine to 1e-4 at step 4096. Match 02's step convention, log LR checkpoints and clip the global gradient norm to 1.0 once after accumulation. Log pre-clip norm, clip coefficient and clipping rate.
- Xavier-uniform linear weights, zero linear biases, token embedding SD 0.1 and absolute position SD 0.01 with normal draws. Standard GRU initialization. Apply the norm, P and alpha exceptions above.
- Validate at 0, 256, 512, 768, 1024, 1536, 2048, 3072, 4096. Use the final checkpoint for all primary comparisons. Record the best validation step separately. Never select checkpoints, prune layouts or adjust the suite by test performance.
- Test the twelve constructions, causal prefix invariance, strict lag indexing, GRU resets, padding, finite gradients, tiny-batch overfit, chunked/reference agreement, microbatch weighting and exact sampler resume. Compare uninterrupted and resumed runs including optimizer counters. Verify manual interventions against reference computations on small tensors before scoring.

## 5. Single-GPU execution with 15 concurrent runs

Set the default production CLI, scheduler, configuration, launch script and README to **15 active independent training jobs** on the same physical 5090. Remove inherited caps of 5 or 10, throughput-based downselection, one-seed barriers and tiny queue partitions. A list of 15 submitted jobs with five active trainers does not satisfy this protocol.

1. Run a brief matched pilot at 5 and 15. Use a representative mix of five jobs (A, B, C, D, L), repeated three times concurrently at 15 with distinct pilot IDs. Use disposable independent states, the real batch, optimizer and kernels. Exclude compilation and startup from steady-state throughput. Use a readiness barrier and warmup, then a common timed window of about 10–20 seconds with all workers advancing. Synchronize GPU work at measurement boundaries. Count completed training targets over the shared wall interval, with matching work mix. Include per-worker counts, interval length, startup costs and any imbalance. Keep pilots separate from production RNG, checkpoints and metrics.
2. Report aggregate targets/s, updates/s, per-worker median and range, 15/5 aggregate speed ratio and approximate ETA from measured work. Sample device-wide used/total VRAM and GPU utilization using NVML or nvidia-smi where available, plus CPU utilization, host RAM and per-worker allocated/reserved peaks. Avoid double-counting overlapping intervals or interpreting per-process averages as device throughput. Prior observations of 11% memory use and 99% GPU utilization at five workers are context only. Do not assume a threefold speedup or linear VRAM scaling.
3. **Run production at 15 even if five benchmarks faster.** Use 15 spawned workers or an equivalent implementation with 15 live independent model/optimizer states making concurrent progress. All use the same GPU. No DDP synchronization of gradients. Limit CPU threads per worker, avoid nested loader pools, memory-map read-only input arrays, prebuild shared kernels safely, and use unique logs and writable paths. Stagger expensive setup if useful. Avoid a global per-step barrier during training.
4. Create one durable 60-job queue. Interleave families and seeds. For example enqueue layouts A–L for seed 101 then A–C for 202 in the first 15 slots, continuing round-robin as slots open. Refill immediately until the queue drains. Defer heavy final evaluation and report generation to a separate pass when useful. Record job claims, start and finish times, heartbeats, progress and active training counts. Verify at least one common interval with **15 distinct production run IDs all advancing optimizer steps**. Report peak and sustained concurrency, the share of eligible time at 15, and any shortfall. Separate training time, queue wall time, pilots and inference.
5. If a real resource failure occurs, record the failed jobs and telemetry. First address duplicate allocations, compilation and loader contention, then try verified query chunking or smaller microbatches with exact token-weighted accumulation at batch 32, preserving 15 jobs. Keep all optimizer updates, LR and data unchanged. Never hide a fallback. If 15 remains technically impossible after recovery, preserve compatible progress, run the highest demonstrated stable concurrency, flag the 15-job requirement as unmet and give the exact retry command. Low throughput alone is never a fallback reason. Avoid retry loops.
6. Use atomic rolling checkpoints at least every 256 steps and preserve final weights for all 60 jobs. Include optimizer, scheduler, RNGs, sampler cursor, progress, diagnostic accumulators and config/data hashes. Keep journals idempotent across restart, reconcile durable steps with optimizer counters, and prevent duplicate claims. Retry interrupted work from the last finite compatible state. Preserve reproducible numerical failures with exact inputs and continue independent work. Check disk space first. Never overwrite unrelated work or change hyperparameters to turn a failed job into a success.

## 6. Frozen interventions

Start with a reference pass on the five matching depth-8 Experiment 02 J0 final checkpoints when locally available. Verify each copied file against its original runs.csv or the fingerprints below, including model, ordered layers, tokenizer, split, step and seed. Reproduce intact CE on the frozen test windows. Investigate absolute differences above 1e-4 before using a reference. Keep a separate provenance field. Omit unavailable or incompatible references with reasons and proceed with the fresh suite. Never initialize new training from old weights.

**The primary intervention cohort is always the five fresh layout D checkpoints.** Apply the same intervention grid to both cohorts when available. The old and new checkpoints share seed streams. Report them separately and avoid pooling or treating replicated results as independent samples. Cache completed evaluations by weights hash, input hashes, intervention and evaluation implementation version.

Use eval mode, inference only and full identical test windows. Implement nonpersistent forward overrides. Restart each condition from intact behavior. Verify state hashes unchanged and repeat the intact pass after all edits. A positive intervention cost is CE(modified) − CE(intact). Log counts, sums of token NLL, CE, delta, accuracy, seen/unseen breakdown and timing for every condition and seed.

Use these 15 sets of one-based block indices: the eight individual layers, and seven joint sets {1,2}, {7,8}, {1,2,3,4}, {5,6,7,8}, {1,…,6}, {3,…,8}, {1,…,8}. The dots denote inclusive ranges. Apply each intervention independently.

| Condition | Count per checkpoint | Exact edit |
|---|---:|---|
| Intact | 1 | Normal forward pass |
| QK off | 15 | On each specified layer set only alpha*q*k to zero. Keep P, a, b and Wo. |
| Inner atanh bypass | 15 | Replace F(r,b) by tanh(r)*tanh(b) on specified layers. Preserve the outer tanh, P and QK. |
| Relative P off | 9 | For each single layer and separately all eight, set P_lag=0. Preserve content and absolute positions. |
| P horizon | 6 | For each k in 1,2,4,8,16,32 and all layers, zero P_lag only when lag>k. Retain distant content. |
| Message horizon | 6 | For the same k and all layers, remove the entire pair message when lag>k. Keep the direct path. |

Expect 52 distinct settings per complete D checkpoint, 260 settings across the five fresh checkpoints. Count the repeated integrity pass separately. Check k=63 as an identity test. Message truncation limits individual edges, while stacked blocks can still propagate older information. Avoid describing either horizon as the entire model's context length.

Compare removal of layers 7–8 against 1–2, and 5–8 against 1–4. Compare joint costs with sums of single-layer costs for the same group. Report signed interaction residuals. A nonadditive result is possible. Compare D with QK disabled in 1–6 to fresh E, D disabled in 1–4 to F, D disabled in 5–8 to G, and D disabled everywhere to C. Keep frozen sensitivity and achievable retrained performance in separate columns. The trained layouts can compensate. Report only what these measurements establish.

## 7. Diagnostics and interpretation

- Retain Experiment 02 fixed validation probes (up to 128 windows). Use detached aggregates with explicit counts and stable window IDs. Record per-layer residual RMS, mixer/residual ratio, gradient norms before clipping and interval clipping. For H/J0 log direct term, history, pre-tanh RMS, fraction abs(tanh(a+S))>0.99, P row norms by lag 1–63, u, F and F−u RMS. For J0 save signed per-channel alpha and effective alpha*q*k RMS. Keep inapplicable metrics empty. Collect probes at validation steps and inexpensive gate snapshots additionally at steps 1,16,64. Avoid altering training RNG.
- For D compute each seed's sum of squared gated-content RMS in layers 7–8 divided by that sum across all eight layers on identical valid pairs. Report mean and range across seeds. Compare with the actual joint removal cost. Avoid labeling signal fractions as shares of predictive value. Inspect how gate magnitudes redistribute in E, F and G.
- On the final full test set for all 60 runs, seen means the target token ID is already present among valid input positions through the current input t in that window. Unseen is the complement among eligible ordinary targets. Count special targets by ID separately. Include all valid targets in primary CE, excluding only masked padding. Reconcile counts and summed NLL exactly up to rounding across seen, unseen and exclusions. Investigate the previous gap between 231,715 total and 230,747 grouped targets (968). Show actual counts and verified reasons. Never force reproduction of an unexplained gap.
- Keep mutually exclusive context bins 1–8, 9–16, 17–32, 33–64 and training-frequency bins 0, 1–9, 10–99, 100–999, 1000+. Record stratum counts. Use target-weighted CE and show stratum contributions as weight × paired CE change. If showing percentages, state the denominator and avoid unstable ratios near zero. Never double-count aggregate and stratum rows.
- For every layout evaluate the same up to 2,048 valid test targets with 64 available preceding inputs within their story. Use the exact copied target IDs or a reproducible fixed subset, record its hash, and score only the final target. Test suffix lengths 8,16,32,64 both with absolute positions reindexed from 0 and with the final input fixed at position 63. Recompute states from scratch for every suffix. Preserve relative lags. The two 64-token scores must agree. Keep these target-subset scores separate from full-test CE.

## 8. Statistical plan and deliverables

Primary outcome is step-4096 test CE. For a training contrast X → Y report improvement CE(X) − CE(Y). Positive favors Y. For interventions always use modified minus intact, where positive indicates damage. Use paired seed differences, show all five values, mean, sample SD, wins and two-sided 95% paired Student t interval. Pair only matching streams and report missing IDs. State the limitations of five seeds, repeated test-set use, multiple comparisons and a single small corpus. Never treat individual tokens as independent training replications.

- Main contrasts are C → D (full gate benefit), C → E (late two gain), E → D (cost of restricting gates to the last two), F → D (last four cost) and G → F (matched placement). Give the paired interval for each. A near-zero difference alone cannot establish equivalence. Show the upper uncertainty bound on the E → D cost in nats and as a perplexity ratio exp(cost). Report parameter savings and measured timing separately.
- Also compare A, C, H and I at exactly 670,720 parameters, K → J for recurrent placement, and B → L and A → L for the recurrent-attention hybrid. Report all 12 layouts including unfavorable outcomes. State which comparisons vary parameter counts. Show C → E and C → D changes by repetition and context. Mark exploratory findings clearly.
- Report whether the full model actually depends more on late content, whether limiting QK changes performance after retraining, whether removing atanh is more disruptive late, and how relative-position truncation differs from truncating whole messages. Show a fixed-weight result beside the corresponding trained alternative wherever available. Distinguish concurrent throughput from isolated kernel speed.

Create an English README with runnable commands for setup, copying and validation, data preparation, tests, reference-only evaluation, the 5/15 pilot, full production with 15 jobs, resume, primary interventions, audit, report regeneration and packaging. Provide a single default command covering the whole suite with production concurrency 15. Execute it and monitor through completion. On a genuine interruption preserve outputs and give a tested resume command with pending IDs.

Under reports/final/ create report.md with portable relative links and a complete ranking, uncertainty, conclusions, limitations and recommendations. Include machine-readable manifest, runs.csv, summary.csv, curves.csv, paired_differences.csv, layer_diagnostics.csv, gate_channels.csv, lag_profiles.csv, interventions.csv, intervention_summary.csv, token_diagnostics.csv, context_ablation.csv, pilot.csv, concurrency.csv, exclusions.csv and audit.json. Include enough counts and unrounded values to recompute every table. Plot layout CE with individual seed points, validation curves, early/late QK and atanh costs, the two horizon curves, frozen versus retrained results, token/context changes and measured concurrency versus aggregate speed. Label units, sample sizes and signs.

Audit all 60 unique layouts-by-seed jobs, exact update and target totals, 60 final checkpoints, layout lists, stream hashes, final test counts, finite metrics, intervention counts, unchanged frozen weights, observed simultaneous progress, failures and retries. Create lbm_experiment_03_results.zip containing the report, tables, plots, audit, configs, environment record, README and copy manifest. Exclude credentials, raw stories and checkpoints. Verify ZIP integrity and relative links. Final response should give measured results, any deviations, observed production concurrency, pilot speed ratio, total wall time, and exact local report and ZIP paths.

## Appendix | Experiment 02 fingerprints

The original data_version was f91a9c95665a79bf2a18. Resolve reference weight paths from the weights column of the original 02 runs.csv, relative to 02, during setup. The CSV contains only original depth-8 J0 runs. The last two columns identify the corresponding Experiment 02 reference checkpoint and intact score. Use the Experiment 02 hash functions and original final.pt files for these checks. These are reference measurements only. Newly trained checkpoints receive their own computed hashes.

```csv
seed,first_batch_sha256,ordered_index_sha256,weights_sha256,test_ce
101,385bcfd1bd83527311a1ae04a8c04a6e3e2148aa4b155d95347cb400d2a37263,6ae096f0c9f98c608f33e5164a5be7b0f3a92e9946a543ebda62727e43de9826,9c91e7003eb61e3244a4c05c819da38432458275e9eb9d97457151d236baee6b,2.924626967148622
202,68c6b6081d50ecbc077477a0075b96420ca8ca9362312c6c05130015201e8b30,bfebfc63ed57ddc563aac2d1a629a591249c2d498642fbfee270fdeb5dd59f94,17ae980e443a7a8c473f1853c2878d5e1614a4664f6d8b01e7ab9b9fb685f460,2.920671303195489
303,6b7a6195f6ec6f2fe2220a9e7319fb36a0597acd8eebdae70adedc33c18730c5,70c93b2f84c9aa17ae7ecb909af689d626130f3792bd83f286cca822f0feeeb3,7d36616515cf4baede75342f4f00d05acb8bb1ca7c9f3a250e1418fa4f1e17c0,2.9162285418304603
404,1bf5c053b68405ed4a3e73de1ce49073c7e8910c9cdf712b66f628d08377d846,51c2138e8216cad25c927ce2b13712402fb9e4294468b7e9193c3085a3a6f44f,4df353ce46ae6e8866d0df8221ffbf7f701101b59bc445926afe6b0bf0e90dc2,2.9164924241683496
505,690be39345c773b469f14b5076374c8fe68a28a6e202b38902b1ec895ef369f6,69fdd9aaf312959c7480a8ca19bbeb63cb3805ad1116f32edac3244e4badde0a,379524dcd045498c4ef0c292788f6b32a3b5ad9e82c7f1e207bd65f86bdd81dd,2.9186015767113846
```
