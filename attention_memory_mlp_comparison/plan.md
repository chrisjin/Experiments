# Experiment 04 — Parameter-matched MLPs versus single-head attention for online associative memory

## Objective

Implement, run, audit, and report a standalone experiment comparing the online memory retention of ordinary feed-forward MLPs, residual MLPs, and standard single-head softmax attention under nearly identical trainable-parameter budgets (approximately 2,048 scalar parameters).

The key question is whether attention provides an advantage for learning and retaining independent random key–label associations when the input tokens contain no underlying semantic, temporal, or label-related structure. Compare depth, width, and residual connections while holding the data, online writing protocol, optimizer, and evaluation metrics fixed.

Measure online retention with no replay, not offline memorization capacity, generalization to unseen labels, or reasoning ability. The attention architecture receives the available input prefix as context; the MLP receives only the queried key. No past labels are supplied to either model in the forward pass. This difference is intentional and must be made explicit when interpreting results.

## 1. Standalone implementation and execution

- Create a new independent subdirectory, e.g. `attention_memory_mlp_comparison`, in the current working directory. Do not import, copy, modify, or depend on code or artifacts from earlier experiments. Do not change unrelated repository files.
- Use Python and PyTorch on a single NVIDIA RTX 5090.
- Execute exactly 10 architectures, each with 5 paired seeds (0, 1, 2, 3, 4), for 50 independent trajectories. Run up to 10 trajectories concurrently on the single GPU; target 10 active trajectories when the queue permits. A trajectory is one architecture–seed pair, not one training step.
- Use CUDA float32 throughout training and evaluation. Disable TF32 and mixed precision. Keep independent model parameters, optimizer states, random generators, and artifacts for all trajectories. No cross-trajectory gradient aggregation.
- Test the implementation before the full sweep. A short smoke test may validate concurrency, correctness, memory usage, and throughput; do not use it to select architecture-dependent hyperparameters or replace the planned experiment. Estimate runtime using measured throughput and actual average updates, not the maximum update cap as an expected workload.
- Implement robust per-trajectory checkpointing and resumption. Run the full sweep within the available execution environment; if interrupted, preserve progress and document precisely which trajectories and attempts remain incomplete.
- Save the exact configuration, software/device information, source code, commands, seed-generation procedure, results, plots, and an English report.

## 2. Data and paired experimental design

For each seed s in {0, 1, 2, 3, 4}, generate a fixed sequence of N_max = 512 independent key–label pairs:

- x_i ~ N(0, I_64), independently for i = 1, ..., 512; x_i is a 64-dimensional row vector, stored as float32.
- y_i ~ Uniform{0, 1, ..., 15}, independently of every x_j, of other labels, and of sequence position.
- Generate the complete data before training using a dedicated seeded RNG, and persist it. Use exactly the same key vectors, labels, ordering, and prefix lengths for every architecture with the same seed. Use separate explicitly recorded RNG streams for data and parameter initialization.
- Do not normalize, rescale, augment, shuffle, or otherwise preprocess the keys. Do not introduce positional encoding or any relationship between labels and inputs.
- All forward passes receive key vectors only. Labels are used solely for the current writing loss, success-gate checking, and evaluation. In particular, never put target labels into V, the input features, a lookup table, the context, or any other model-visible state.
- All output vectors have dimension 16 and are interpreted directly as class logits. There is no learned embedding table or extra output head outside the architectures specified below.
- These are independent experimental data from any prior run. Only the within-run comparisons are guaranteed to be paired.

## 3. Architectures

Use 64 input dimensions and 16 output dimensions for every model. Every weight is trainable. No biases, learned normalization, layer normalization, batch normalization, dropout, positional encodings, or auxiliary objectives. Count all trainable scalar parameters, including all input/output projections. The fixed residual scaling below has no trainable parameters.

### 3.1 Standard attention reference (ATTN)

For a prefix X in R^(N x 64):

```text
Q = X W_Q                   W_Q: 64 x 8
K = X W_K                   W_K: 64 x 8
V = X W_V                   W_V: 64 x 16
S = Q K^T / sqrt(8)        S: N x N
A = row_softmax(S + causal_mask)
Z = A V                    Z: N x 16
```

The causal mask is zero for j <= i and negative infinity for j > i. The softmax is along the key-token dimension j. This reference is strictly a single-head attention layer: no MLP, residual, output projection, or extra scaling parameter.

Initialize W_Q, W_K, and W_V independently as normal random matrices with mean zero and standard deviation 1/8. Total parameters: 64(8 + 8 + 16) = 2,048.

For the primary evaluation, each query i can see keys x_1 through x_i. During writing of item N, compute the logits for the last row only, or use the complete masked prefix calculation and select the last row. Any optimized last-row implementation must be mathematically equivalent to the full calculation, including its gradients through the visible K and V. Do not detach or freeze old key/value projections.

An optional secondary Full-visibility evaluation uses the same trained parameters and sets the attention mask to zero for all entries over the current prefix. It is evaluation-only and must never be used in training or in the gate.

### 3.2 MLP family with and without residual connections

Use a single fixed activation function, ReLU, in all MLPs:

```text
phi(t) = max(t, 0)
```

The purpose of this sweep is to isolate depth/width and residual connectivity, not compare activation functions. Define the following exact row-vector architecture for a single key x:

```text
h_0 = x W_in                              # W_in: 64 x h

for r = 1, ..., k:
    F_r = phi(h_(r-1)) W_r                 # W_r: h x h
    plain:    h_r = F_r
    residual: h_r = (h_(r-1) + F_r) / sqrt(2)

z = phi(h_k) W_out                         # W_out: h x 16
```

Here h is the hidden width and k is the number of hidden-to-hidden transformations. There are k+1 hidden representations and k+2 trainable weight matrices in total. In the residual family, the identity skip is added around each nonlinear hidden transformation; no extra parameters are introduced. Use a fixed 1/sqrt(2) factor to keep residual-stream variance from systematically exploding at initialization. This is a variance-scaled residual architecture, not an unscaled identity block. The k=0 network is the ordinary one-hidden-layer MLP.

Each key is processed independently; batched evaluation may compute many keys at once, but there must be no interaction between rows. Do not feed any previous hidden state, labels, other keys, position information, or context into an MLP.

Initialization:
- W_in entries independently Normal(0, 1/64) where the second argument is variance (standard deviation 1/sqrt(64) = 1/8).
- W_r entries independently Normal(0, 2/h) (He variance for a ReLU preceded affine transformation).
- W_out entries independently Normal(0, 2/h) (standard deviation sqrt(2/h)).
- For each seed and matched width/depth pair, initialize the plain and residual MLP with exactly the same tensors for W_in, W_1, ..., W_k, W_out. They must begin with independently allocated parameters and separate optimizer states.
- Distinct shapes/architectures may use independent deterministic initialization streams. Do not tune initialization after examining retention results.
- Record initial logit norms and the distributions of weight and hidden-state norms to help interpret any optimization differences. The reference attention intentionally uses the fixed initialization given above.

The MLP parameter count is:

```text
P = 64h + k h^2 + 16h = 80h + k h^2
```

### 3.3 Exact architecture sweep (10 configurations, 50 trajectories)

| ID | Family | Hidden width h | Hidden-to-hidden transforms k | Hidden representations | Trainable parameters P |
| --- | --- | ---: | ---: | ---: | ---: |
| ATTN | Standard single-head attention | QK=8, V=16 | — | — | 2048 |
| MLP1 | Plain | 25 | 0 | 1 | 2000 |
| MLP2 | Plain | 20 | 1 | 2 | 2000 |
| RES2 | Residual | 20 | 1 | 2 | 2000 |
| MLP3 | Plain | 18 | 2 | 3 | 2088 |
| RES3 | Residual | 18 | 2 | 3 | 2088 |
| MLP4 | Plain | 16 | 3 | 4 | 2048 |
| RES4 | Residual | 16 | 3 | 4 | 2048 |
| MLP7 | Plain | 13 | 6 | 7 | 2054 |
| RES7 | Residual | 13 | 6 | 7 | 2054 |

Assert the parameter count in code for each architecture. All budgets are within 2.4% of the 2,048-parameter attention reference. The paired plain/residual comparisons have exactly equal widths, depths, and parameter counts. Width and depth necessarily co-vary across most configurations because the total parameter budget is fixed; do not interpret differences across depths as an isolated causal effect of depth.

## 4. Online writing protocol

Use this exact protocol for every trajectory.

Initialize a model and one Adam optimizer. Adam configuration:
- learning rate = 0.001;
- betas = (0.9, 0.999);
- epsilon = 1e-8;
- weight_decay = 0;
- no scheduler, gradient clipping, optimizer resets, separate group learning rates, or early stopping of the complete trajectory.

For N = 1, ..., 512:

1. Reveal x_N and its target y_N for this write. The available prefix is X[1:N].
2. Train only on the cross-entropy loss for the newly revealed item N. For ATTN, obtain z_N from the last row of causal attention on X[1:N]. For an MLP, obtain z_N directly from x_N. Older labels must never contribute to this loss or be replayed; for attention, old input vectors may participate in the forward and backward pass as context, but their labels may not.
3. Perform at least one Adam update, recompute the current logits after the update, and stop writing this item as soon as both conditions hold:
   - argmax(z_N) == y_N;
   - softmax(z_N)[y_N] >= 0.8.
4. Allow at most 512 optimizer updates per item. The gate is tested after each update. Do not silently count a pre-update check as a successful write, and do not run more updates after the first successful post-update gate.
5. Preserve the parameters and Adam state across writes, including failed writes. If the update budget is exhausted, record the item as an unsuccessful attempted write, retain it in the key prefix, and continue to N+1. Neither the input nor the attempted item is removed or skipped.
6. Evaluate the newly updated model on every item i=1,...,N, using no further optimization. Attention uses causal visibility for the primary measurement; MLPs use independent per-key predictions. Evaluate by argmax only, regardless of whether an item's current true-class confidence reaches 0.8.
7. Log all required metrics, update the per-item recall history, and checkpoint sufficient state to resume.

All training is sequential within a trajectory. No replay, batching several new labels into a single writing loss, freezing earlier layers, rehearsing old associations, jointly training on all 512 labels, or replacing unsuccessful items.

The 512-step cap is a maximum budget, not a target. The average update count means the number of steps needed to reach the write gate (or hit the cap); it is not evidence that the optimizer or weights have converged.

## 5. Evaluation metrics

Evaluate at every attempted write N; the denominator includes all attempted items even if writing failed. Include all five seeds in descriptive comparisons, not only seeds with perfect gate success.

Let P be the verified trainable parameter count, M(N) be the number of the first N items whose current argmax equals the corresponding stored target, and CE(N) be the mean cross-entropy in natural logarithm units over all current N items.

Calculate:

```text
M(N)          = count(correct predictions among all N attempted keys)
R(N)          = M(N) / N
M_adj(N)      = (M(N) - N/16) / (1 - 1/16) = (16 M(N) - N)/15
eta_M(N)      = 1000 * M_adj(N)/P
eta_CE(N)     = N * (4 - CE(N)/ln(2)) / P
```

M_adj is a signed chance-corrected count, not a literal number of perfectly stored keys; do not clamp negative values. eta_M reports chance-corrected equivalent keys per 1,000 parameters. eta_CE is empirical coding gain in bits per parameter relative to a uniform 16-class predictor and can be negative even when argmax accuracy exceeds chance. The maximum label-information budget is 4N/P bits per parameter. None of these metrics is a direct measure of all information contained in model weights.

Also record:
- C_100 and C_95: the number of initial consecutive attempts before the first checkpoint with recall below 100% or 95%, respectively (a never-crossed threshold is right-censored at 512).
- At each checkpoint, old-item recall excluding item N, number of previously correct items now incorrect, number of previously incorrect items now correct, and the latest item's gate status. Evaluate all items, including items that previously failed the gate.
- Recall by age: for an item written at i and evaluated at N, age = N-i. Use available per-item correctness histories and report age-binned recall, including the number of observations; preserve per-seed aggregates.
- Per-write optimizer steps, success/failure, first gate-passing probability if any, training time, evaluation time, gradient norm diagnostics (e.g. at first/last update, if feasible without distorting timing), logit norms, true-label probability statistics, and nonfinite/error flags.
- Use exactly the same tie-handling rule in all cases. Record actual numerical ties if present.
- Secondary Full visibility for ATTN (optional but recommended): compute the same recall metrics on the current prefix with all keys visible; do not retrain. An MLP is identically context-independent under either mode, so avoid duplicating its evaluation. If including Full tables, explicitly label that the MLP data equal its primary data.

Save enough per-item and per-seed information to reproduce the curves, compare forgetting over time, and audit gate and optimizer counts.

## 6. Analysis and statistical comparisons

Primary endpoint: the mean eta_M across checkpoints N=385,...,512, computed first within each seed and then averaged across the five seeds. Also report:
- Mean M(N), M_adj(N), R(N), CE(N), eta_CE(N) over the same tail interval.
- Exact values at N=512, separate from tail averages.
- Early and midrange recall trajectories, and C_100/C_95.
- Mean and sample SD across seeds; expose individual seed results rather than treating the 512 highly correlated checkpoints as independent repetitions.

Rank all ten architectures by primary tail eta_M. Provide a separate ranking by tail eta_CE. Also display gate success rate and writing cost because rapid new-item fitting can coexist with poor retention.

For the following prespecified paired comparisons, compute the same-seed differences in tail eta_M, tail eta_CE, final eta_M, and final eta_CE. Report the mean difference, sample SD, number of paired seeds, and wins/ties/losses for the left architecture:
- Every MLP/RES architecture minus ATTN.
- RES2 minus MLP2, RES3 minus MLP3, RES4 minus MLP4, RES7 minus MLP7.
- The plain MLP depth/width sequence (MLP1, MLP2, MLP3, MLP4, MLP7) and the residual sequence (RES2, RES3, RES4, RES7), using the complete curves and seed-level results.

Compare the first and second halves of the late interval (385–448 versus 449–512) separately for M and M_adj. A seed is a candidate plateau for a metric only when the absolute difference of its two half-means is <= max(1, 0.05 * abs(tail mean)). Report the number of candidate plateaus out of the eligible seeds. Do not claim that an asymptotic memory limit was measured merely because a finite-horizon curve is flattening.

Analyze reasons for any differences in a restrained manner:
- Are residual MLPs better than their strictly matched plain MLPs at a given width/depth?
- Do wider/shallow versus narrower/deep models differ in recall and write cost under the fixed budget?
- Do MLPs retain more random labels per parameter than attention despite lacking access to other keys?
- Is the ranking by accuracy different from the ranking by cross-entropy? Are wrong predictions excessively confident?
- Does any observed advantage depend on gate failures, write speed, initial scale, or the particular optimizer?
- Does attention's Full evaluation change its ranking? Distinguish this from a trained causal result.

The sweep tests the stated protocols only. Attention can use a non-label input prefix as an external bank of features, whereas an MLP has no such context. Do not equate a difference with a universal advantage of either model, a measure of exact parametric information capacity, or evidence about real-language modeling. Note fixed optimizer/activation, residual normalization convention, unequal initialization dynamics, small seed count, multiple comparisons, and the width–depth tradeoff under fixed budget.

## 7. Required plots

Generate actual figures (PNG and, if practical, PDF or SVG). Include legible labels, clear units, meaningful legends, and 5-seed mean curves. Use raw checkpoint values for CSVs. If smoothing figures, disclose the exact rule and preserve unsmoothed data. For crowded comparisons, use panels and consistent axes rather than omitting architectures.

At minimum:
1. **M(N) versus N** — all ten architectures, primary evaluation. This is mandatory.
2. **M_adj(N) versus N** — all ten architectures with a chance-adjusted zero baseline.
3. **Recall R(N) versus N** — include the random-guess baseline 1/16.
4. **eta_M(N) versus N** — parameter-normalized retention.
5. **eta_CE(N) versus N** (or CE(N) as an additional plot) — include the zero coding-gain or uniform-prediction baseline.
6. Matched plain/residual plots for each of the four width/depth pairs, with ATTN overlaid as a reference. Include seed-level variability (e.g. mean ± sample SD or individual trajectories). Use equivalent axes when comparing panels.
7. A late-interval comparison chart, including mean and individual seed values for the primary metric.
8. Per-write update summary, gate success rate, and recall by age; if showing aggregate age-binned curves, document bin boundaries and denominators.

Do not substitute only a final ranking chart for the full memory-capacity curves.

## 8. Deliverables and audit

Produce at least:
- `README.md`: how to reproduce, run, resume and analyze.
- Source code and a machine-readable experiment configuration listing the ten architectures and all hyperparameters.
- Persisted per-seed datasets and initial-model identifiers or checksums, plus reproducible seed and RNG details.
- Per-trajectory logs/checkpoints with committed optimizer-update counts, every attempt's gate record, and per-item recall histories (compressed is acceptable).
- `per_seed.csv`: per-seed, per-architecture, per-checkpoint primary metrics; clearly identify mode.
- `recall_summary.csv`: aggregated checkpoint values (all N=1..512), seed count, mean, sample SD; identify checkpoint rows separately from tail and final summary rows to prevent duplicate counting.
- `write_summary.csv`, `contrasts.csv`, `age_summary.csv`, and any diagnostic CSVs used in the report.
- Figures and a figure index.
- `accounting.json`: device, wall time, peak active workers, memory, total attempts, updates, gate successes, budget exhaustions, nonfinite/error counts and list of missing/incomplete trajectories or checkpoints.
- `report.md`: an English report with the numerical results, complete architecture ranking, key curves, paired comparisons, writing cost, limitations, and restrained interpretation.

Verify:
- 50 intended trajectories; 25,600 intended attempted writes (50 x 512); 5 paired seeds for each architecture; 512 checkpoints per complete trajectory.
- All complete trajectories evaluate all attempted keys after each write (6,566,400 primary item predictions if all trajectories complete: 50 x 512 x 513 / 2).
- Data hashes match for all ten architectures within the same seed, and initial tensor hashes match within each plain/residual pair.
- Attention's causal mask, latest-row equivalence (both output and gradient), MLP row independence, activation, residual formulas, parameter counts, and label isolation are tested.
- Gate records agree with committed updates and saved Adam counters; failures have not been silently excluded, and stopping gates are checked after updates.
- Correct-item counts agree with history; metrics and age denominators are internally consistent.
- Summary values and all plots are generated from the actual saved results, not from a synthetic result or a smoke test. Include uncertainties and incomplete seeds transparently.

Finish by reporting the key measured results and artifact paths, including the primary ranking, whether residual connections improve retention in matched comparisons, whether any MLP beats standard attention, gate successes and failures, wall-clock runtime, and the status of the audit. Do not stop after implementation or smoke testing if the full experiment can be completed.
