# LBM Experiment 02 | Depth, content gates and evidence scaling on TinyStories

You are responsible for the entire experiment on a single Ubuntu workstation with an NVIDIA RTX 5090. Implement, test, run, monitor, audit and analyze the default suite below. Write the code, documentation and report in English. Continue through the measured results without waiting for approval between stages. A fresh session can use this specification without any previous conversation. Use local files, shell tools and direct dataset downloads. Do not use GUI automation or Computer Use.

## 1. Start in a new, independent directory

The repository is normally called `Experiments`. The previous experiment lives in `lbm_experiment_01/`. The destination is its **sibling** `lbm_experiment_02/`. Determine the repository root from the current directory, Git and the existing folder structure. If started in Experiment 01, create the new directory beside it. If Experiment 02 already holds this prompt or partial work, preserve that work and resume compatible runs, keeping incompatible artifacts separate.

1. Read the applicable project instructions. Inspect Experiment 01's actual README, tree, source, tests, configurations, local data manifests and summary before coding. Treat that directory as read-only. Record its revision if available and a pre-run inventory of the source files used. Preserve all existing changes in the repository.
2. **Physically copy every reusable implementation into Experiment 02 before adapting it.** Reuse the existing TinyStories preprocessing, tokenizer and sampler, A/B/C/H/J modules, Tier 3 block, initialization, optimizer, checkpoint and resume machinery, queue, evaluation, tests and reporting wherever compatible. Copy actual regular files with independent inodes, preserving their directory layout where useful. Reuse unchanged files byte-for-byte. Edit only the new copies of files needing changes. Do not reimplement working identical code just to rename it.
3. Create `COPY_MANIFEST.csv` with source and destination relative paths, source SHA-256, initial copy SHA-256, final SHA-256, status (unchanged, adapted, new) and reason for adaptations. Check source and copy hashes before editing. Make a short list of intentionally excluded components. Do not recursively clone old checkpoints, outputs, logs, environments, Git metadata, caches or unrelated tasks. Never use old weights, optimizer states or reports as new measurements.
4. No runtime dependencies on Experiment 01. No symlinks, hardlinks, imports across the two folders, parent-directory import tricks, editable installs pointing to 01, calls to its scripts, or reads of its data paths after setup. Copy the necessary matching prepared TinyStories artifacts into 02, including the tokenizer, splits and evaluation indices. If needed, regenerate locally from the exact source. Store paths relative to 02. Shared system packages and the GPU driver are fine. Keep source and output paths disjoint, use a dedicated package namespace when needed, and give all job IDs an Experiment 02 prefix.
5. Verify independence before the main sweep. In a temporary location outside the project, stage only the files needed from 02, clear inherited project paths and run import, data, one-update, checkpoint/reload and report-generation smoke tests there. Check module origins and resolved file paths. Never move or hide 01 for this test. Repeat a source-integrity check at the end. If 01 is missing, search the local project and available local Git history for it before using the standalone definitions below. In that fallback, use the current project root as the parent of 02. Document any component that could not be copied, and do not claim copied-code parity without evidence.
6. Put this specification, a self-contained README, dependency versions, configuration files, tests, data manifests and all new outputs in 02. Keep large data and weights out of Git. Do not publish or push anything.

## 2. Research motivation and fixed comparisons

The prior screening used 1,024 updates. On TinyStories with a full block, one-layer GRU averaged 3.5945 test CE, eight-layer single-head attention 3.6564, and one-layer H, A and J averaged 3.7915, 3.9681 and 3.9700. One-layer H had about 1.73% outer tanh saturation versus 86.96% for J. J improved up to four layers and lost ground at eight, even though the deeper model's average saturation was lower. Every measured TinyStories Tier 3 run reached its lowest recorded validation CE at the last checkpoint. These are historical observations, not acceptance thresholds.

Test four questions.

- At 4,096 updates, how do GRU, linear attention, standard attention and the position-only H scale through eight independent blocks?
- When a model starts with H's exact function, does it learn to use content interactions, and do those interactions improve held-out prediction?
- Does scaling the accumulated history reduce saturation and improve optimization? What changes if only the final mixer tanh is removed at the same scale?
- Does J's eight-layer deficit relative to four layers persist after longer training? Track when any crossover occurs.

**Default suite** — TinyStories only, Tier 3 only, width 64, context 64, ten mixers, depths {1, 2, 4, 8}, paired seeds {101, 202, 303, 404, 505}. No architecture selection based on pilot scores. All 200 cells train from scratch with 4,096 optimizer updates per cell. No additional Tier 1, Tier 2, Shakespeare or synthetic training jobs. Small synthetic tensors for correctness checks are allowed.

## 3. Model and exact operations

All tensors use batch-first layout [batch, time, 64]. Use learned token embeddings and learned absolute position embeddings for indices 0–63, added once at the input. Keep the prior language model's 2,048-token BPE vocabulary, untied output head, previous positional convention, and masked next-token objective. Each layer has independent parameters. For input X, use

```text
U = X + Mixer(RMSNorm1(X))
Y = U + FFN(RMSNorm2(U))
FFN(u) = (SiLU(u W1) * (u W2)) W3
```

The FFN hidden width is 176. Each RMSNorm is over channels with learned gain initialized to one, epsilon 1e-5 and no bias. No extra final norm. Use a linear vocabulary head with bias. No dropout. Mixer and FFN maps are bias-free except standard GRU biases. No additional hidden projections, residual scales or information paths. If a copied baseline disagrees with these definitions, inspect the cause, preserve the original source, document the discrepancy and run one consistent documented protocol in 02.

Let x denote the normalized input of one mixer. All projected vectors below have 64 channels. Each indicated projection is a distinct learned matrix. The operator * is channelwise multiplication. In QK dot products use the explicit dot operation. Reset every state at example boundaries and ignore padding. Apply causality at every layer.

### Standard mixers

- **A, single-head softmax attention**. Q=xWq, K=xWk, V=xWv. For i <= t use logits dot(Q_t,K_i)/sqrt(64), mask before softmax, weight V_i and apply Wo. Include the current token.
- **B, normalized linear attention**. Use the same maps. phi(u)=ELU(u)+1. For i <= t use w_i=dot(phi(Q_t),phi(K_i)). Return (sum_i w_i V_i)/(sum_i w_i + 1e-6), followed by Wo. Match the original implementation.
- **C, GRU**. One standard unidirectional PyTorch GRU per block, input and hidden size 64, standard biases, zero initial state, whole-sequence output and no extra Wo. Depth 4 means four separate residual GRU-plus-FFN blocks.

### Seven belief mixers

Use a=xWa and b=xWb in all seven. Every mixer except H additionally uses q=xWq and k=xWk. The pairwise signal is q_t * k_i, a length-64 vector with no dot product. For all seven, P is a separate trainable 64 by 64 table in each layer, initialized to zero. For a valid historical pair i < t, **lag = t-i** and **P_lag = P[lag-1, :]** in zero-based code. This is a learned relative-position vector. With 64 input positions the largest used lag is 63. Keep the final unused row for Experiment 01 compatibility. Never look up the diagonal or a future lag.

```text
belief(u,v) = atanh(tanh(u) * tanh(v))
            = 0.5 * (logcosh(u+v) - logcosh(u-v))
logcosh(z)  = logaddexp(z, -z) - log(2)

S_t = sum over valid i < t of belief(R_ti, b_i)
n_t = max(1, number of valid historical tokens strictly before t)
z_t = a_t + scale(n_t) * S_t
output_t = outer(z_t) Wo
```

The empty sum is zero. Scale the history only. Keep the current-token term a_t unchanged. Use the stable logcosh form in FP32 with gradients, without silently clamping atanh. Keep the usual causal order for every layer. Use chunked query blocks or validated kernels if necessary.

| ID | R_ti | scale(n) | outer | What varies |
|---|---|---|---|---|
| H | P_lag | 1 | tanh | Original LBM-A, omit q and k entirely |
| J | P_lag + q_t * k_i | 1 | tanh | Original LBM-C |
| J0 | P_lag + alpha * q_t * k_i | 1 | tanh | Learned per-channel alpha initialized to 0 |
| J01 | P_lag + alpha * q_t * k_i | 1 | tanh | Same alpha initialized to 0.01 |
| Jsqrt | P_lag + q_t * k_i | 1/sqrt(n) | tanh | Fixed length scaling |
| Jpow | P_lag + q_t * k_i | exp(-beta * log(n)) | tanh | Learned per-channel exponent beta initialized to 0.5 |
| Jlin | P_lag + q_t * k_i | 1/sqrt(n) | identity | Remove only the outer tanh of Jsqrt |

Use a free signed 64-vector alpha in each J0 and J01 layer. No sigmoid, clipping or tying across layers. Use identical nonzero random q and k projection weights in all content variants. Jpow uses a separate 64-vector beta per layer, implemented as sigmoid(rho) with rho initialized to zero. Do not confuse the length exponent with the content gate. Jpow starts as Jsqrt. n is a per-position count, never a function of future sequence length. Jlin retains the nonlinear belief function inside the sum. Initialize H and the J family with bit-identical shared tensors at matched depths and seeds, including a, b, P, Wo, embeddings, FFNs, norms and heads. Use the same q/k initialization across the J family. Preserve Experiment 01 named RNG streams where possible and use separate streams for new parameters.

Before training check these identities on valid random examples with shared weights in FP32. H and J0 have the same initial output. With alpha forced to one, J0 equals J. Jpow equals Jsqrt initially. At alpha=0 the gradients through the content branch to Wq and Wk should be zero at first, while the alpha gradient can be nonzero. Verify that gates move and a later backward pass can reach Wq and Wk. Check this on a nondegenerate batch with at least two positions. Log any optimizer weight decay separately from data gradients.

## 4. Data and reproducibility

Prefer independent local copies of the verified Experiment 01 TinyStories tokenizer, token arrays, training-window index, split IDs, validation and test windows and context diagnostic indices. Verify their hashes before using them. Resolve embedded paths to 02. The historical data_version in runs.csv was `f91a9c95665a79bf2a18`. Historical seed 101 first_batch_sha256 was `385bcfd1bd83527311a1ae04a8c04a6e3e2148aa4b155d95347cb400d2a37263`. Compare with the old hashing method and check other seeds against available 01 metadata during setup. Derive new hashes from the actual files. Where versions differ, diagnose the reason and label cross-experiment comparability. Do not manufacture matching hashes.

If rebuilding is necessary, follow this protocol.

1. Use the original TinyStories dataset from https://huggingface.co/datasets/roneneldan/TinyStories with the pinned Experiment 01 revision if available. Read TinyStories-train.txt and TinyStories-valid.txt or equivalent original records. Exclude V2. Parse whole stories, normalize CRLF to LF, strip outer whitespace and deduplicate by SHA-256 of canonical text. Never cross story boundaries.
2. Sort distinct official validation stories by digest. The first 2,000 form validation and the next 2,000 form test. Exclude the entire validation pool from training. Take the first 50,000 eligible distinct training stories in source order. Record IDs and hashes.
3. Use one deterministic training-only byte-level BPE tokenizer, total vocabulary 2,048 including full byte coverage, BOS and EOS. Encode each story independently with BOS and EOS. Sample 65 consecutive tokens uniformly over valid training starts. Use the first 64 as inputs and the last 64 as shifted targets. No target leakage or padding in training.
4. For validation and test use sequential windows of 64 nonoverlapping targets within each story, with masked tails. Select up to 1,024 validation and 4,096 test windows without replacement using the previous fixed evaluation indices or seed 20270102 if unavailable. Reuse the same held-out windows across all 200 jobs. The previous test score covered 231,715 valid targets. Evaluate mean token CE in nats, perplexity, top-1 and counts. Do not fit the tokenizer or tune hyperparameters on held-out data.

For a seed, ensure the same training examples in the same order at every step across all depths and mixers, independent of worker scheduling and microbatch sizes. Precompute compact index streams or use a deterministic counter-based sampler. Verify hashes of the first batch and of the full ordered index sequence by seed. Keep pilot RNG independent of the main runs.

## 5. Training and execution

- Train all models from fresh initialization. Each optimizer update uses 32 windows of 64 valid targets. Each run sees 8,388,608 target presentations, with repeats allowed. Expected totals are 200 unique runs, 819,200 optimizer updates and 1,677,721,600 training targets. Count only successful updates. Exclude pilot, evaluation and replayed work from this accounting.
- Use AdamW with betas (0.9, 0.95), epsilon 1e-8 and matrix weight decay 0.01. Exclude embeddings, P, norms, biases, alpha and rho from decay. Use a common peak LR of 1e-3, linear warmup over the first 205 updates and cosine decay to 1e-4 by update 4,096. Clip the global gradient norm at 1.0 after accumulation. Log the norm before clipping and the actual clip coefficient. Use Xavier uniform for linear maps, zero linear biases, normal token embeddings with SD 0.1 and absolute positions with SD 0.01, standard GRU initialization and the explicit exceptions above.
- Match the original FP32 training mode with TF32 enabled on the RTX 5090. Keep microbatch 32 when feasible. If memory requires smaller microbatches, accumulate with exact per-target weighting and keep the same effective batch. Avoid reduced precision substitutions in the default suite. Log device, framework, precision, kernels and deterministic settings.
- Evaluate fixed validation data at steps 0, 256, 512, 768, 1024, 1536, 2048, 3072 and 4096. Retain learning curves and numeric diagnostics. The new 1,024-step checkpoint uses a longer LR schedule and is not a reproduction of an original 1,024-step run. Use the final 4,096-step checkpoint as the primary test endpoint. Record best validation separately. Never select a checkpoint by test CE.
- Before the sweep, generate a manifest and run correctness tests. Check model counts, parameter groups, masks, position indexing, n=1, empty history, padding, absence of future leakage, GRU resets, stable belief forward/backward and chunked/reference parity. Verify a tiny overfit run, finite activations and gradients, exact data stream resume, and checkpoint-reload consistency. Verify all 10 mixers at depths 1 and 8. Expected one-layer counts are 318,592 for A/B/H, 327,168 for C, 326,784 for J/Jsqrt/Jlin, and 326,848 for J0/J01/Jpow. Investigate any discrepancy before production.
- Benchmark the queue briefly on representative shallow and deep jobs. Experiment 01 used up to five concurrent jobs. Start by testing 1, 2 and 5 workers, trying up to 10 only if useful and safe. Select concurrency from aggregate throughput and available memory. Include deep GRU, attention and belief workloads. Avoid extreme CPU thread contention and simultaneous redundant dataset loading. Report a measured ETA, actual wall time and per-family throughput. Distinguish mixed-queue timing from isolated speed.
- Schedule one paired seed across the 40 architecture-depth combinations before remaining seeds when practical. Run the remaining 160 jobs automatically after technical checks. Do not prune poor performers. For OOM reduce concurrency before changing microbatch size. Retry from the last finite state and log retries. For reproducible numerical failures, preserve the offending step and diagnostics and continue independent jobs. Never disguise changes of optimizer settings as baseline runs.
- Write atomic rolling restart checkpoints at least every 256 updates with model, optimizer, scheduler, RNG, sampler, diagnostics and progress state. Verify available disk and preserve final weights for all jobs. Use stable configuration hashes and unique IDs, prevent duplicate claims, and resume only compatible artifacts. Reconcile step journals with optimizer counters. If execution is interrupted by a real external limit, retain completed work, remaining IDs and tested resume instructions.
- Provide an optional, separately named 8,192-update suite for A, C, H, J and J0 at depths 4 and 8 with all five seeds. Leave it unlaunched unless requested. These are 50 fresh runs with a full 8,192-step cosine schedule, not silent extensions of the default schedule.

## 6. Mechanism diagnostics

Use detached reductions and fixed validation probes that do not perturb training RNG. Keep only aggregated diagnostics and compact parameter snapshots. Cover every layer. For expensive pairwise diagnostics use a reproducible fixed subset of up to 128 validation windows with explicit counts. Use the same window IDs across models.

1. At each validation checkpoint, record pre-outer-activation RMS, history contribution RMS before and after scaling, direct-term RMS, and saturation fraction abs(tanh(z)) > 0.99. For Jlin report hypothetical saturation separately, never as actual tanh saturation. For A/B/C use missing values where the diagnostic is inapplicable. Report per-layer values and a clearly defined global average. Break down by visible lengths 1–8, 9–16, 17–32 and 33–64.
2. Log distributions of raw q*k, gated q*k, P_lag, total relation R, abs(tanh(R)*tanh(b)) and the resulting belief messages where defined. Measure the difference between belief and the bounded product. For H and the J family, plot learned P norms by lag and depth, omitting the unused final row from summaries.
3. Save the individual 64-channel alpha or beta vectors for every applicable layer over training. Include gate snapshots at steps 0, 1, 16, 64 and all regular checkpoints. Report signs, quantiles, magnitudes, per-layer gradient norms and RMS of the effective content term. Alpha alone is scale-dependent because q/k weights can rescale. Verify actual content use with the interventions below.
4. Track global clipping rate, pre-clip norm, layerwise gradient norms, residual-stream RMS and mixer-to-residual RMS ratio. Sample expensive per-layer gradient statistics at a documented cadence before clipping. Include Q/K, P, gate, output projection and FFN where applicable. Distinguish interval statistics from cumulative statistics. Test whether training slows or saturates without attributing causality solely to correlations.
5. **Content ablation at fixed weights.** On the same held-out windows at the final checkpoint, evaluate J, J0 and J01 normally, with only the content term zeroed, and with only P zeroed. Restore the exact original weights and mode after each intervention. Report CE(ablated) minus CE(intact) per seed and depth. Positive values indicate that the removed term helped that trained model. Compare separately with H trained from scratch. Use paired full-test windows for these forward-only diagnostics. Do not count these passes as training runs.
6. For all primary models report CE and top-1 by target token already seen versus unseen in the current visible prefix, excluding special IDs in this breakdown. Retain counts, training-frequency and context-length strata. On up to 2,048 identical held-out targets with 64 preceding input tokens in their own story, evaluate context lengths 8/16/32/64. Report the original reindexed absolute-position protocol and a second protocol taking suffixes of position IDs 0–63 so the target-aligned final input remains at position 63. Preserve relative lags and reset GRU state for each window. Explain that the second protocol also changes the distribution of starting positions. Treat repetition as a token identity diagnostic.

## 7. Analysis, outputs and completion

Primary outcome is final TinyStories test CE. Use positive improvement = baseline CE minus variant CE. Pair the same seed across conditions. Predeclare these focal comparisons at depths 4 and 8.

- A versus H, A versus C, and H versus J0.
- J versus J0, J versus Jsqrt, Jsqrt versus Jpow, and Jsqrt versus Jlin.
- Depth 4 versus depth 8 for A, C, H, J and J0.

For each show means, sample SD, individual paired deltas, wins and 95% paired t intervals over seeds. Report the small sample and multiple-comparison limitations. Use the original sign convention consistently. Report J0 versus J01, B versus A, other depths, and all intervention effects as additional analyses. Keep a separate table of paired CE changes for the fixed-weight interventions. Include a fixed-exposure learning-curve comparison at each validation step. Distinguish CE, accuracy, speed, parameter count and compute. Discuss whether reduced saturation actually coincides with improved performance. Avoid inferring unrestricted scaling laws from four depths or declaring equivalence from a wide interval.

Create an English report at `reports/final/report.md` inside 02 with relative links that work from the repository. Lead with complete 10-model by 4-depth results, including H, B and C. Include test CE, perplexity, accuracy, model size, throughput, memory, validation curves, seed variation, gate trajectories, ablations, limitations and a recommendation backed by measured data. Label historical results separately. Explain mixed or unfavorable findings. Answer all four research questions.

Save the following as local machine-readable artifacts with stable run IDs and explicit units.

- Manifest and per-run status, updates, targets, parameter breakdown, seeds, timings, data and initialization hashes, precision, concurrency and failure records.
- Under `reports/final/` write `runs.csv`, `summary.csv`, `curves.csv`, `paired_differences.csv`, `paired_depth.csv`, `layer_diagnostics.csv`, `gate_channels.csv`, `content_ablation.csv`, `token_diagnostics.csv`, `context_ablation.csv` and `audit.json`. Include enough raw values to reproduce every reported comparison.
- Readable PNG plots for depth, training progress, clipping and saturation, gate and lag profiles, effective content contribution, ablation effects, context sensitivity and quality versus throughput. Use consistent colors, legible error bars and explicit axis labels. Separate panels when ten lines would obscure results.
- A portable `lbm_experiment_02_results.zip` with the report, CSVs, plots, audit, copy manifest, reproducibility metadata and README. Exclude raw data, large checkpoints and credentials. Open the archive programmatically and verify expected files and internal links.

Provide executable commands in the README for environment setup, data preparation, independence checks, tests, pilot, default sweep, automatic resume, report regeneration and optional longer runs. The default command should complete all 200 cells in a fresh session with no access to 01 after setup. Audit the manifest, unique IDs, five seeds per cell, all counters, finite metrics and 200 final checkpoints. Report actual completion, omissions, retries, elapsed time, headline comparisons, and exact local paths to the report and portable ZIP in your final response.
