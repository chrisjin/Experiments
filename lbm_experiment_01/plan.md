# Experiment 01 — Latent Belief Mixing for causal sequence models

You are the implementation and experiment lead. Work in a fresh session on a single Ubuntu workstation with an NVIDIA RTX 5090. Build, test, run, audit and analyze the following experiment in English. Produce runnable code, measured results, plots and a concise research report. Start from this document alone. No previous chats, datasets, checkpoints, code or experiments are required.

Use the current project root and create an isolated directory named `lbm_experiment_01`. Respect applicable project instructions, preserve unrelated work, use a project-local environment as needed, and keep large downloads and checkpoints out of Git. Do not publish anything. Resolve routine implementation choices autonomously and log them. Continue through all default stages after successful verification. A plan, smoke run or launcher by itself is incomplete.

## 1. Research questions

1. Does the two-input function below improve evidence aggregation compared with a product or a bounded product when the projections, positions, data, initialization and optimization match?
2. Does any improvement transfer to causal next-token prediction on short English stories?
3. How do residual connections plus RMSNorm, adding a position-wise FFN, and increasing depth change the outcome?

Use “LBM” as a working name for Latent Belief Mixing. Treat superiority as an open question. The primary comparisons are J versus F and J versus G. A versus J is the practical attention comparison. E is the simplest additive reference. Distinguish function approximation, optimization, sample efficiency, computational cost and generalization.

## 2. Run plan

Generate a machine-readable manifest before training. Use seeds 101, 202, 303, 404 and 505 in paired comparisons. Train a fresh model per row. Use depth for the number of independent mixer blocks, with no parameter sharing between layers.

| Stage | Tier | Depth | Mixers | Datasets | Seeds | Runs |
|---|---|---|---|---|---:|---:|
| 1 | T1 | 1 | A through J | All three | 5 | 150 |
| 2 | T2 | 1 | A through J | All three | 5 | 150 |
| 3 | T3 | 1 | A through J | All three | 5 | 150 |
| 4 | T2 and T3 | 2 and 4 | A, E, F, G, J | TinyStories | 5 | 100 |
| 5 | T3 | 8 | A, E, F, G, J | TinyStories | 5 | 25 |

The default suite has **575 unique training runs**. Run all five stages, with stage-level summaries and automatic resume. Run the Shakespeare smoke cells early within each of stages 1–3. Finish a paired seed across architectures before filling the remaining seeds where practical. Stage 4 and 5 membership is fixed in advance. Keep pilot runs, tests and any optional studies separate from the 575.

Also implement an optional `--suite full-grid` covering A–J on all three datasets with T1 depth 1, T2 depths 1/2/4 and T3 depths 1/2/4/8. This totals 1,200 cells including the default suite. Reuse exact matching completed runs. Leave the 625 additional cells unlaunched by default.

## 3. Common model interface

Use PyTorch. Let X have shape [batch, time, d], d = 64. Each mixer returns [batch, time, d]. All displayed vectors are row vectors. Products between two channel vectors are elementwise unless explicitly identified as a dot product. Use one attention head. All linear maps inside mixers are bias-free except the standard GRU biases. All trainable projections are distinct unless explicitly tied. Use the same input encoder design and the same type of untied linear prediction head with bias across architectures on a given task. No additional nonlinear head, dropout, hidden skip, global feature pooling or auxiliary loss.

For both language tasks, use 64 input positions and next-token targets at every valid position. Add the same kind of learned absolute position embedding to every architecture at the input once. Reset indices at each window. This gives order information to the otherwise permutation-invariant mixers. Preserve any intrinsic relative tables defined below and count them separately. Use no absolute position embedding for the exchangeable synthetic task.

Use these block definitions, with R = RMSNorm over channels, learned gain initially one, epsilon 1e-5 and no bias. Each occurrence has its own parameters.

- **T1** — H = Mixer(X). Exactly one mixer, no external residual, norm or extra FFN.
- **T2** — H = X + Mixer(R(X)). No extra FFN.
- **T3** — U = X + Mixer(R1(X)), then H = U + FFN(R2(U)). Use bias-free SwiGLU, FFN(x) = (SiLU(x W1) * (x W2)) W3, with hidden width 176 for every mixer.

Apply the common linear head directly to the last block output in every tier. No final norm. D retains its two internal MLPs in every tier. C retains its internal recurrence. T2 versus T1 changes both residuals and normalization. T3 versus T2 isolates the addition of the FFN branch at equal depth, including its extra parameters. Use separate initializations for different layers and match shared components across tiers at the same seed.

## 4. Exact mixer definitions

All matrices below map d to d unless otherwise specified. Use Q = X Wq, K = X Wk, V = X Wv, A = X Wa, B = X Wb, C = X Wc only where needed. The letter A as a projection is local to the formula. For F, G, H and J use a learned per-channel relative table P with 64 rows indexed by lags 1 through 64, initialized to zero. Use P[t-i-1] in zero-based code. A positive lag always points into the past. No attention to padding. Reset all states and sums between examples.

| ID | Mixer | Definition at position t |
|---|---|---|
| A | Standard attention | Softmax over i <= t of dot(Q_t,K_i)/sqrt(d), weighted sum of V_i, then Wo. Mask before normalization. |
| B | Normalized linear attention | phi(x) = ELU(x)+1. Let w_i = dot(phi(Q_t),phi(K_i)). Return (sum w_i V_i)/(sum w_i + 1e-6) then Wo, using i <= t. |
| C | GRU | Use torch.nn.GRU with input and hidden width 64, one unidirectional layer, standard PyTorch gate equations, biases enabled, initial state zero. Return the whole sequence without an extra Wo. |
| D | Causal Deep Sets | MLP2(sum over i <= t of MLP1(X_i)). Each independent MLP is Linear(d,d), SiLU, Linear(d,d). |
| E | Sum + Tanh | tanh(A_t + sum over i < t of B_i) Wo. |
| F | Product | Use the shared equation below, with R_ti = Q_t * K_i + P_lag and f(u,v) = u * v. |
| G | Bounded product | Same R_ti as F, with f(u,v) = tanh(u) * tanh(v). |
| H | LBM-A | R_ti = P_lag, with f = belief. No Q or K. |
| I | LBM-B | R_ti = C_t * C_i with one shared Wc, with f = belief. No P. |
| J | LBM-C | Same R_ti as F and G, with f = belief. |

For F through J, use exactly

```text
H_t = tanh(A_t + sum_{i < t} f(R_ti, B_i)) Wo
belief(u,v) = atanh(tanh(u) * tanh(v))
            = 0.5 * [logcosh(u+v) - logcosh(u-v)]
```

For t = 0 the history sum is zero. Include the current position through A_t only in E–J. A–D include the current position in their usual operations. Do not divide sums by length, add a learned temperature, or silently clamp the argument of atanh. Use a stable differentiable logcosh implementation such as logaddexp(x,-x) - log(2) in FP32 for training. Check both values and gradients. If using optimized kernels, compare against a simple PyTorch reference. Chunk the query dimension or checkpoint pairwise computations when needed to control memory. For T1 synthetic data it is safe to compute only the final queried output if equivalent, preserving the whole history as input.

Expected mixer-only counts per layer at d = 64, excluding biases, norms, embeddings, FFNs and heads, are A/B/D/I = 16,384, C/F/G/J = 24,576 and E = 12,288, H = 16,384. Assert these counts and report exact totals including GRU biases and every other trainable component. F/G/J must have identical parameter layouts, identical initial tensor values for matched runs, and identical optimizer settings. Their only architectural difference is f. Use independent named RNG streams so changing construction order cannot break pairing. This is a fixed-width study. Avoid claiming all architectures are parameter matched.

## 5. Datasets

Use exactly the following three tasks. Record source URL, resolved revision when possible, file hashes, preprocessing version, vocabulary, example counts, split hashes and sampling seeds. Cache prepared data locally. Reuse a verified local copy or fetch from the listed public source. If access fails, try the same corpus from a verified mirror. Continue independent tasks if one is blocked. Never relabel a substitute corpus as the requested data.

### 5.1 Two-stage noisy evidence, controlled mechanism test

Generate independent examples. Draw Z uniformly from {-1,+1}. For each observation i independently draw p_i and q_i, independently of Z. For training use a 50/50 mixture at the example level of the two regimes below. For each probability draw a magnitude r uniformly over the indicated interval and choose r or 1-r with equal probability independently. Thus anti-correlated evidence is present. Use independent sign choices for the two channels.

- Broad regime uses r in [0.01, 0.49].
- Weak regime uses r in [0.25, 0.49].

Draw independent flips e_i and d_i with probabilities p_i and q_i of being -1. Compute S_i = Z e_i and X_i = S_i d_i. Reveal only two features derived from the available observations, plus a query flag. Give all ten models the identical features.

```text
j_i = 0.5 * (log(1-p_i) - log(p_i))
b_i = 0.5 * X_i * (log(1-q_i) - log(q_i))
observation token = [j_i, b_i, 0]
terminal query    = [0, 0, 1]
```

Use a shared-design learned bias-free 3-to-d linear input map. The order of observations is random. Draw the number of observations n uniformly per training batch from {4, 8, 16, 32}. Append the query after n observations. Use n+1 positions with no padding. The maximum evaluation case is 64 observations plus one query, so allocate 65 slots for this task. Do not expose the regime, Z, S_i, noiseless flips, per-example posterior or combined reliability as features. Giving every model log-odds isolates fusion and makes no claim about learning the feature transform from raw probabilities.

Use only the query output, with a scalar linear head and MSE against sampled Z. Leave predictions unclipped for MSE. Compute the following analytic oracle in float64 outside training using a second direct derivation wherever possible.

```text
c_i = X_i * (1-2*p_i) * (1-2*q_i)
m = tanh(sum_i atanh(c_i)) = tanh(sum_i belief(j_i, b_i))
P(Z=+1 | observations) = (1+m)/2
conditional Bayes MSE = 1 - m*m
primary excess MSE = mean((prediction - m)^2)
```

The oracle has no learned weights. Report it separately. Never feed the oracle answer to any trainable model or optimize against m. Verify it by enumerating the latent signs on small examples. For a diagnostic of probability calibration only, map predictions to (1+prediction)/2, clip to [0,1], and report the original out-of-range fraction and ten-bin equal-width ECE.

Use fixed disjoint validation and test banks shared across seeds and models. For validation use 512 examples per regime and training length. For test use 4,096 per regime at n = 1, 2, 4, 8, 16, 32, 64. Use the equally weighted mean over the two regimes and four training lengths as the primary score. Report n = 64 separately as extrapolation. Lags 33–64 never train, so keep their initialized zero values and flag this limitation. Show results by length, regime and conflicting versus unanimous nonzero signs of c_i, with counts. Test order sensitivity on a fixed subset using permuted copies of the same evidence. No queries are duplicated in the main metric.

### 5.2 Tiny Shakespeare, character-level smoke test

Source: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

Read UTF-8, normalize CRLF to LF and split the contiguous character stream in order at floor(0.90 N) and floor(0.95 N). Use the first 90% for training, 5% for validation and the remaining 5% for test. Build a sorted character vocabulary from training only with one UNK, report its usage, and never cross a split boundary. Sample 65 consecutive characters to obtain 64 inputs and 64 one-step-shifted targets. Evaluate fixed non-overlapping target windows in order, reporting dropped tails. Use this task to check correctness, learning curves and stability. Keep conclusions about language quality modest.

### 5.3 TinyStories, primary language task

Source: https://huggingface.co/datasets/roneneldan/TinyStories

Use the original TinyStories-train.txt and TinyStories-valid.txt from one pinned revision, or the equivalent original train/validation story records. Avoid mixing in V2 or other variants. Process whole stories using the source story boundaries. Verify parsing by inspecting lengths and several records. Record the exact choice. TinyStories consists of generated English stories. Restrict conclusions to this scale and domain.

To bound costs, use 50,000 distinct training stories and 2,000 each for validation and test. Canonicalize line endings and trim outer whitespace. Deduplicate by SHA-256 of canonical text. Reserve the official validation pool for evaluation, sort unique stories there by digest and take the first 2,000 for validation and the next 2,000 for test. Exclude the entire reserve pool from training. Take the first 50,000 eligible unique training stories in pinned source order. If the evaluation pool is smaller than 4,000, use equal disjoint halves and report counts. Save split IDs. Keep test targets out of model selection and tokenizer fitting.

Train one deterministic byte-level BPE tokenizer of vocabulary size 2,048 with full byte coverage and BOS/EOS on training stories only. Save and reuse it across all models, tiers and seeds. Encode each story separately with BOS and EOS. Sample length-65 windows uniformly over valid starts for training. For evaluation, form sequential windows of 64 non-overlapping targets per story, allow a masked tail, and use a fixed seed to select up to 1,024 validation and 4,096 test windows without replacement. Never allow one story to condition another. Use one fixed validation/test set for all runs. Save the window indices.

For both language datasets, use next-token cross-entropy in nats on valid targets. Report mean CE, perplexity exp(CE), top-1 accuracy, valid target count and throughput. Report bits per character on Shakespeare. Never compare raw perplexities between tokenizers.

As a diagnostic, partition targets by whether the same token ID occurred in the visible input of that window through position t when predicting t+1. Exclude special IDs from this diagnostic and report each group's CE, top-1 and count. Stratify the TinyStories result by training-token frequency and visible context length. This split is a repetition diagnostic, not a semantic reasoning label.

For a stronger context test on TinyStories, select up to 2,048 fixed test targets with 64 available preceding tokens in the same story. Recompute the loss on the identical targets using the last 8, 16, 32 and 64 visible tokens. Report CE(8) minus CE(64) and the full curve. Reindex windows consistently and mention the absolute-position confound. Keep this diagnostic separate from the primary score.

## 6. Fixed training budget and fairness

Use the following defaults for each run, independent of mixer, depth and tier. These are small-model screening budgets. Treat undertraining as a possible limitation.

| Task | Optimizer updates | Effective batch per update | Total training exposure per run |
|---|---:|---:|---:|
| Two-stage noise | 512 | 128 sequences | 65,536 supervised queries |
| Shakespeare | 128 | 32 windows | 262,144 character targets |
| TinyStories | 1,024 | 32 windows | 2,097,152 BPE targets |

- AdamW with betas (0.9, 0.95), epsilon 1e-8, weight decay 0.01 on matrix weights only. Exclude biases, norms, embedding tables and relative positions. Use a peak LR of 1e-3, linear warmup for ceil(5% of updates) and cosine decay to 1e-4. Clip global gradient norm at 1.0. Record pre-clip norms. Use the same effective batch through gradient accumulation when needed, averaging by valid target count.
- Use Xavier uniform for linear maps and zero linear biases. Use independent normal initialization with standard deviation 0.1 for token embeddings and 0.01 for absolute positions. Keep standard GRU initialization. Keep all settings fixed after preflight. Run paired jobs on identical data orders indexed by dataset, seed and optimizer update, independent of parallel scheduling. Log initial tensor and first-batch hashes for F/G/J.
- Use FP32 master parameters. Start with FP32 or validated BF16 autocast on CUDA. Accumulate evidence, normalization, attention denominators, stable belief math and losses in FP32 or higher. Record precision and TF32 settings. Check finite activations, loss, gradients and optimizer state. No silent skipped steps.
- Evaluate before training, at 25%, 50%, 75% and 100%. Use the **final fixed-budget checkpoint** for primary test metrics. Report best-validation step and score separately. Evaluate held-out test data after training without tuning on it. No early stopping or selective restarts. Never drop failed seeds from the manifest.
- Record mean saturation fractions for applicable tanh outputs, abs(output) > 0.99, RMS of pre-activation values and gradient clipping rate at checkpoints. Separate intrinsic instability from implementation and memory failures.

## 7. Tests, scheduling and recovery

Before the main sweep, run automated checks and save the results.

1. Check shapes, parameter counts, temporal causality by perturbing future tokens, padding isolation, strict versus inclusive prefix bounds, t = 0, relative-lag indexing, query-only loss, target shift and absence of cross-split or cross-story leakage.
2. Check the stable belief formula against direct float64 atanh on moderate inputs and log-domain references on large inputs. Verify gradients by float64 gradcheck including zeros and equal inputs. Compare optimized forward and backward implementations to naive references on small batches. At (2,2) and (8,-0.5) the product messages cancel, while the exact posterior probability for +1 is approximately 0.90947.
3. Test the oracle and sampler against explicit enumeration and empirical flip rates. Confirm that F/G/J initialization and data hashes match and that no trainable run sees m. Check short-batch learning, serialization and interrupted/resumed equivalence. Validate every mixer in every tier with finite forward and backward passes, including one depth-8 stress test.
4. Probe actual GPU, PyTorch CUDA support, free VRAM, disk and host RAM. Benchmark 1, 2, 5 and 10 concurrent jobs when feasible, using a representative mixture including J and a deep run. Aim for up to 10 concurrent jobs on the single GPU. Select safe concurrency by measured aggregate throughput and memory headroom. Control CPU thread counts and concurrent compilation. Cache datasets once and use bounded workers. Do not extrapolate solely from one fast architecture. Record throughput and an updated ETA after real runs.
5. Use an automatic queue. On OOM, reduce concurrent jobs first, then use smaller microbatches plus accumulation or equivalent chunking. Preserve examples, budget and model semantics. Retry numerical failures from the last finite checkpoint in FP32 and record the retry. If a reproducible failure remains, retain logs and mark the run failed. Fix genuine code bugs, identify affected runs and invalidate stale results. Continue independent work.
6. Use stable run IDs based on task, architecture, tier, depth, seed and the configuration/data version. Save atomic checkpoints with model, optimizer, scheduler, step, RNG streams and sampler state. Include progress journals and exact target counts. Resume automatically, prevent concurrent duplicate claims and verify completed rows before reuse. Keep a rolling restart checkpoint for active jobs. Estimate storage and retain final model weights where practical. If interrupted by a real external limit, preserve all completed results, report exact remaining cells and provide a tested resume command.

## 8. Analysis and deliverables

Write code and artifacts under the experiment directory. Provide a README with exact commands for setup, dataset preparation, tests, pilot, default sweep, resume, optional full grid and report regeneration. Save versioned configs, dependency versions, source provenance, split/tokenizer manifests, test results and per-run logs.

Produce at least the following outputs.

- `manifest.csv` and `runs.csv` with one unique row per planned training cell, status, failure reason, seed, counts, precision, timings, peak memory, update/target accounting, final metrics and artifact paths.
- `curves.csv`, `summary.csv`, `paired_differences.csv`, `noise_by_length.csv`, `token_diagnostics.csv`, `context_ablation.csv` and a machine-readable completion audit. Keep the oracle in a separate reference table.
- Readable figures with units, legends and seed variation. Cover validation curves, synthetic excess MSE versus length by regime, T1/T2/T3 at depth 1, TinyStories depth curves, seen/unseen CE, context ablation and quality versus throughput. Label incomplete cells explicitly.
- `report.md` in English with a short executive summary, methods, result tables, key plots, limitations and reproducibility commands. State which observations favor which model, including null or negative results. Separate measured findings from hypotheses.

For every comparison, match dataset, split, seed, budget, tier and depth except the factor being studied. Report mean, sample standard deviation, all five per-seed paired deltas and wins. Define improvements as baseline loss minus J loss so positive values favor J. Use paired differences for uncertainty, e.g. a 95% paired t interval over seed differences with its small-sample caveat. Report the number of complete pairs. Avoid treating tokens as independent training replicates. Label exploratory comparisons clearly.

Prioritize T1 synthetic excess MSE and T3 depth-1 TinyStories CE for J versus F and G. Use A as an external reference. Explain whether extra FFNs narrow gaps and whether depth helps. Discuss different parameter counts, fixed learning rate, compute, short budgets, position information and study scope. A success on the matched synthetic model alone cannot establish a general language-model advantage.

At completion reconcile each manifest row against the real optimizer counters, data counts and stored metrics. Check for duplicate, missing, truncated and nonfinite runs. The planned 575 runs comprise 150 synthetic, 150 Shakespeare and 275 TinyStories runs, totaling 377,600 optimizer updates. Report actual counts separately. In the final response include the measured headline comparisons, completion and failure counts, total elapsed time, chosen concurrency, report location, plot paths and exact resume command if needed.
