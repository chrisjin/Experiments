# Experiment 2. Online memory efficiency of nonlinear queries, keys and pairwise scores

Implement, test and run this experiment in Python and PyTorch on the NVIDIA RTX 5090 using CUDA. Produce an English report from the measured results. The entire study has **15 architectures × 5 paired seeds = 75 training runs**. Each run attempts **512 associations**, with at most **512 Adam updates per association**. These two limits are independent. A missed write must never stall the stream.

## CUDA execution

Use one RTX 5090 with 32 GB VRAM and float32. Disable TF32 and mixed precision. Run up to ten independent trajectories concurrently with automatic fallback on CUDA out-of-memory. Keep optimizer states and stopping decisions independent. After the required test and pilot phases, advance directly into the grid. The runner records aggregate throughput and remaining-time estimates periodically.

## 1. Research questions

With a fixed 64-dimensional input and 16 output classes, which single-head attention design retains the most independent random labels per trainable parameter? Compare wider linear projections, nonlinear query/key transformations and learned pairwise scores. Evaluate both recall with the original input prefix and recall with the expanded context. Measure how much training each architecture needs to acquire new labels.

The target is memory under sequential writing without label replay. Include only the 15 conditions below. Use one training trajectory for both evaluation modes. Do not run a second training sweep, joint fitting, a hyperparameter search or additional architecture baselines.

## 2. Data, pairing and optimization

- Use five seeds, 0 through 4. For each seed generate 512 independent rows of 64 standard normal coordinates and 512 independent uniform integer labels in 0 through 15. Labels may repeat. Each row is one input key. A label represents a one-hot target with four bits of prior entropy.
- Use independent reproducible RNG streams for inputs, labels and initialization. Precompute on CPU, save and hash the paired data, then move tensors to CUDA. Every architecture uses the identical ordered data for the same seed. Preserve the prefix exactly if the horizon is later extended.
- The labels enter only the newest loss, gate checks and measurement. Do not put label information into inputs, attention values or the forward pass. Keep all input rows fixed. The stream contains no trainable embeddings.
- Use float32 on CUDA, no autocast. Use Adam with learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8, zero weight decay, no scheduler and no gradient clipping. Preserve Adam state across keys, including missed writes. Each trajectory owns its own parameters and optimizer state.
- Use one attention layer and one head. No biases, positional encoding, dropout, layer normalization, output projection or extra residual path. Include only residuals explicitly defined below.
- Initialize each independent weight with zero-mean Gaussian entries of standard deviation 1/sqrt(fan_in). Use the same initial W_V across all conditions per seed. Share identical initial W_Q and W_K across all d=8 conditions. For d=9 and 10 use nested prefixes of separate 64-by-10 master draws for Q and K. Use independently named random streams so initialization does not depend on run order. Clone matched weights across variants, including D1/D3 and D2/D4. For C1 and C2 use the same initial MLP values on their respective sides. C3 has independent Q and K branches. C4 shares one physical MLP between Q and K. Record the actual initialization mapping and check it.
- Use exact GELU, with no tanh approximation. Treat vectors as rows. Matrix dimensions in the definitions below are input width by output width.

## 3. Exact model definitions

For the first N rows, compute

    X = [x_1, ..., x_N] stacked as rows                 # N × 64
    Q = X @ W_Q, K = X @ W_K                           # each N × d
    V = X @ W_V                                        # N × 16
    W_Q, W_K each have shape 64 × d, W_V has shape 64 × 16
    A = row_softmax(masked_scores, over visible keys)
    Z = A @ V                                          # N × 16 raw class logits

The inner softmax runs over keys. The classification softmax runs over the 16 output classes. For each score S_ij below, q and k denote the unmodified rows Q_i and K_j. Define

    g(x)       = GELU(x)                               # elementwise
    r(x)       = x + g(x)
    F(x; U,D)  = x + g(x @ U) @ D                      # U and D each 8 × 8
    b_d(q,k)   = dot(q,k) / sqrt(d)
    c(q,k)     = g(concat(q,k) @ U_c) @ w_c            # U_c 16 × 8, w_c 8 × 1
    m(q,k)     = g((q * k) @ U_m) @ w_m                # U_m 8 × 8, w_m 8 × 1

Here * means elementwise multiplication. Each pairwise scorer returns one scalar and uses the same weights at every pair of positions. Different runs never share mutable parameters. F_Q and F_K denote independent branches within C3. In C4, both calls to F_S use the identical U and D.

| ID | Architecture | d | Score S_ij | Trainable scalars P |
|---|---|---:|---|---:|
| A1 | Standard | 8 | b_8(q,k) | 2048 |
| A2 | Wider standard | 9 | b_9(q,k) | 2176 |
| A3 | Wider standard | 10 | b_10(q,k) | 2304 |
| B1 | GELU on Q | 8 | b_8(g(q),k) | 2048 |
| B2 | GELU on K | 8 | b_8(q,g(k)) | 2048 |
| B3 | GELU on Q and K | 8 | b_8(g(q),g(k)) | 2048 |
| B4 | Residual GELU on Q and K | 8 | b_8(r(q),r(k)) | 2048 |
| C1 | Query MLP | 8 | b_8(F_Q(q),k) | 2176 |
| C2 | Key MLP | 8 | b_8(q,F_K(k)) | 2176 |
| C3 | Independent Q and K MLPs | 8 | b_8(F_Q(q),F_K(k)) | 2304 |
| C4 | Shared Q and K MLP | 8 | b_8(F_S(q),F_S(k)) | 2176 |
| D1 | Concatenation scorer | 8 | c(q,k) | 2184 |
| D2 | Hadamard scorer | 8 | m(q,k) | 2120 |
| D3 | Residual concatenation scorer | 8 | b_8(q,k) + c(q,k) | 2184 |
| D4 | Residual Hadamard scorer | 8 | b_8(q,k) + m(q,k) | 2120 |

Use the scores exactly as written. Do not divide the learned scalar by sqrt(d), add a temperature, normalize the Q/K vectors, or add an implicit dot product to D1 or D2. Assert P using unique trainable scalars, including W_V and all scorer parameters. Count C4's shared MLP once. Exclude optimizer state and fixed inputs.

## 4. Sequential writing with a finite budget

Index keys starting at 1. N always means **keys attempted**, regardless of whether previous writes met the gate. Append each x_N once. The newest query sees all N keys, including itself. Compute only the last query in training, using the complete prefix for K and V. A naive 1-by-N triangular mask would hide most keys, so use all N columns. Recompute all relevant projections after updates and allow gradients through all visible K and V rows.

For each key, log the pre-update prediction, target probability and loss. Train exclusively on raw newest logits with standard cross-entropy against y_N, no label smoothing. At least one update is mandatory even when the pre-update prediction passes. Clear gradients before every backward pass.

    for step in 1..512:
        take one Adam update using the newest label only
        recompute newest logits at the updated weights
        check finiteness and log the requested diagnostics
        if argmax equals y_N and p_true >= 0.80:
            status = success
            break
        if the next identical optimization steps provably cannot change weights:
            status = proven_unwritable
            break
    if neither event occurred:
        status = budget_exhausted

The gate check after update 512 takes precedence over exhaustion. A correct argmax with probability 0.79 misses the gate. A sufficient proof of immobility is exact zero current gradients for all trainable scalars at the checked state and absent or exactly zero Adam first moments, with deterministic computation and zero weight decay. A stale gradient from before an update is insufficient. A plateau, a small gradient, a single unchanged step or exhaustion alone is insufficient. Save evidence for any proof. Do not force an expensive additional backward pass at every step solely to test immobility.

**For all three outcomes, keep the appended row, current weights and Adam moments. Evaluate the complete prefix immediately, record the outcome, then attempt the next key.** Do not roll back, skip, resample, retry beyond the budget, reset Adam, replay an old label or stop after a recall error. A proof applies only to this write under the current optimizer state. Future keys may move the parameters.

Handle nonfinite loss, logits, gradients, weights or optimizer state as a separate numerical error. Preserve the last finite checkpoint, flag the run and proceed with the other runs. Never silently classify numerical errors or interrupted writes as exhausted.

Record step 0, each reached power of two from 1 to 512, and the terminal step, without duplicates. Store true-class probability, log probability, cross-entropy, predicted class and update index. Never run extra steps to fill a trace after success. Log total updates, per-key elapsed time, outcome and final confidence for every attempt.

## 5. Two evaluations after every attempted key

Use the same parameters, input rows and scores under no_grad. Recompute projections from current weights. Never append duplicate queries.

- **Causal** is primary. Row i can see only columns 1 through i. Mask later columns with negative infinity before softmax. This keeps each old query's input prefix fixed.
- **Full** is secondary. Every query can see all N columns. Measure Full minus Causal on paired checkpoints.

Store a compact triangular history per seed and mode. For every i <= N record the prediction, correctness, true-class probability and true-class log probability. Compute log probabilities directly with log_softmax for stability. Use deterministic first-index argmax and count ties. Recall depends only on argmax. A missed gate can still yield correct recall. The newest logits must match across both modes and the final training forward pass within documented tolerance.

For each mode record mean per-row standard deviation of visible scores (population convention), attention entropy in bits, and mean logit L2 norm. These diagnostics help distinguish changes in score scale and concentration. Compute entropy safely on visible weights.

## 6. Metrics

Compute each metric separately per seed, architecture and evaluation mode before aggregating. Let w_i indicate write success at its original gate check. Let b(N,i) indicate correct argmax at checkpoint N. Let P be the verified parameter count and q_i the current probability of the true class. Use all attempted keys for the primary metrics, including exhausted and proven-unwritable keys.

### Information and memory per parameter

    M(N)       = sum_i b(N,i)
    R(N)       = M(N) / N
    M_adj(N)   = (M(N) - N/16) / (1 - 1/16)
    eta_M(N)   = 1000 * M_adj(N) / P
    CE(N)      = -mean_i log(q_i)                         # natural logs, current prefix
    eta_CE(N)  = N * (4 - CE(N)/ln(2)) / P               # bits per parameter
    e(N)       = 1 - R(N)
    H2(e)      = -e*log2(e) - (1-e)*log2(1-e)
    eta_Fano(N)= N * (4 - H2(e) - e*log2(15)) / P        # plug-in estimate

Use 0 log 0 = 0. Primary comparison is the mean eta_CE over N=385..512, with eta_M and eta_Fano alongside it. Also report each metric at N=512. Compute the metrics at each checkpoint before averaging. Do not sum information across checkpoints, clip negatives or replace current prefix loss with acquisition loss. Report uncalibrated eta_CE, including negative values caused by confidently wrong predictions. Do not tune temperatures on measured labels.

Interpret eta_CE as empirical coding savings relative to a uniform 16-class predictor. Its expectation under the random-label protocol gives a decoder-based lower bound on label information. eta_Fano is a finite-sample estimate from accuracy, not a certified per-run information bound. eta_M counts chance-adjusted correct items per 1,000 parameters. None measures exact intrinsic storage capacity. Report 4N/P as the finite label budget ceiling. If rankings differ across metrics, explain the measured differences.

### Writing, retention and age

- Report cumulative attempted, successful, exhausted and proven-unwritable counts, gate success rate, and first index of each miss type. Separately report numerical errors and unfinished runs. Show the fraction of exhausted writes whose terminal argmax was correct.
- Report R_old(N) over i < N. Separately report retention among previously gate-passing old keys, sum over i < N of w_i*b(N,i) divided by sum over i < N of w_i. Track recall for missed writes as a separate cohort. Leave empty denominators undefined.
- Count old correct-to-incorrect transitions and incorrect-to-correct recoveries per attempt. The count identity is M(N) = M(N-1) + b(N,N) - lost + recovered. The newest term can be zero.
- For t=0..L-1, average b(i+t,i) over 1 <= i <= L-t, where L is the attempted and evaluated prefix length. Age counts subsequent attempts. Report both all-item and gate-passing-only curves, with contributing seed and item counts. All-item age-zero recall may be below 1.
- Compute C_100 and C_95 from the first R(N) strictly below 1 or 0.95 respectively, using exact integer counts and recording N-1. Include all attempted rows. A gate miss alone does not end either recall metric. Later recovery does not reset it. If no crossing is observed, mark a right-censored lower bound >= L. Record the first gate miss separately.
- For both M and M_adj, report the mean over 385..512 and the two half means over 385..448 and 449..512. Independently label each series as a candidate plateau if the absolute half-mean difference is at most max(1, 0.05 * abs(tail mean)). Report the qualifying mean as M_steady or M_adj_steady, otherwise mark it unresolved. Keep all horizon-reaching seeds in tail comparisons and show plateau counts separately. Do not infer saturation from the tail mean alone.
- Report mean, median, P95 and P99 updates per attempt, cumulative Adam steps, elapsed time and evaluation overhead. Report terminal M_adj per million scalar parameter updates as 1e6 * M_adj(L) / (P * total_Adam_steps). This is an update-efficiency measure. Pairwise scorers can require more computation per update.

## 7. Runtime, checkpointing and verification

Minimize CUDA overhead without changing the protocol. Reuse a post-update forward pass for the next training loss when safe. For evaluation compute each score block once and reuse it for both masks. Chunk query rows if needed. For concatenation, splitting U_c into its Q and K blocks permits exact computation of the hidden preactivation by broadcast addition. Avoid materializing large repeated pair tensors when possible. Do not reuse stale projected keys or values across parameter updates. Time synchronized work in batches and separate training from evaluation costs.

Use a new result directory and a machine-readable configuration fingerprint. Save the model, optimizer, RNG states, data identity, counters, pending key, completed updates on that key, trace state and committed metric offsets. Checkpoint atomically at regular intervals, on interruption and inside long writes. Resume without duplicating records, resetting the 512-update allowance or repeating the mandatory first update. Support extending a completed prefix without retraining it. Keep incompatible checkpoints separate.

Before the sweep, test all 15 architectures on small deterministic fixtures.

1. Check parameter counts, intended weight sharing, input pairing and exact agreement of the score definitions with direct pairwise calculations.
2. Compare last-query-only, dense Causal and dense Full newest logits, loss and parameter gradients. Verify old Causal logits remain unchanged after appending rows with frozen weights. Test chunked evaluation and any optimized scorer against direct implementations.
3. Test forced first update, success exactly at step 512, correct argmax below 0.80, exhaustion with incorrect argmax, zero-gradient cases with and without Adam momentum, and continuation after both miss types. Use small fixtures or mocked gate sequences for boundary cases.
4. Verify threshold crossings, equality at 19/20, censored runs, empty cohorts, age zero and the count identity. Uniform logits must give zero eta_CE. Verify Fano endpoints, a negative coding gain and the adjusted-count formula.
5. Compare uninterrupted and resumed runs, including interruption during an exhausted write and extension beyond a completed prefix. Record tolerances, errors and test results.

Run a short CUDA pilot on seed 0 for A1, C4, D1 and D2 through 16 attempted keys. Check runtime, memory and logs, then automatically complete the 75-run grid using compatible pilot prefixes. Schedule runs fairly and save progress. If the RTX 5090 is unavailable, run portable correctness tests and report the blocker. Include only CUDA trajectories in the empirical study.

## 8. Analysis and deliverables

Compare B1–B4 against A1, C1/C2/C4 against A2, C3 against A3, D1 against D3 and D2 against D4 at identical parameter counts. Compare the D groups with A1 and the nearest wider baselines using both raw and per-parameter results. Label unequal budgets explicitly. Use paired seed differences, report individual values, mean and sample standard deviation, and show how many seeds contributed. Avoid treating successive checkpoints as independent replicates.

Deliver runnable code, automated tests, config, environment details and a README with commands for testing, launching, checking progress, resuming, extending and regenerating the analysis. Save a 75-run manifest, per-attempt records, confidence traces, compact item histories, per-seed and aggregate CSVs, and resumable checkpoints. Verify that a completed grid accounts for 38,400 attempts and at most 19,660,800 Adam steps across all runs, counting each pilot prefix once.

Plot per-parameter information and adjusted recall versus attempted keys, paired architecture contrasts, Causal and Full tail results, gate success and miss rates, update cost, age curves and coverage. Include score-scale and attention-entropy diagnostics. Keep axes, units and sample counts explicit.

Write a concise English report with the measured rankings, strongest matched-budget comparisons, uncertainty across seeds, write costs, and any unresolved plateaus or runs. Separate measured outcomes from hypotheses about nonlinear features, attention concentration or optimizer sensitivity. State which design yields the largest coding gain per parameter and which retains the most chance-adjusted items per parameter under this protocol. If the evidence is inconclusive, say so.
