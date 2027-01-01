# Experiment 03 — Online memory in single-head polynomial attention

Implement, test, execute and analyze the entire study in Python and PyTorch on one NVIDIA RTX 5090 (32 GB). Use **10 concurrent training trajectories**. Write the measured report in English. The grid is **16 architectures × 5 paired seeds = 80 trajectories**, each with **512 attempted keys** and up to **512 Adam updates per key**. Start the full sweep automatically after correctness tests. A gate miss must never stall the stream.

## 1. Project isolation and research question

Create a new child directory named `attention_memory_03_polynomial` under the initial working directory. If it already exists, create a fresh sibling with a timestamp suffix. Print the absolute project path. Keep source code, tests, configs, data, checkpoints, plots, run logs and reports inside the new project. Do not modify any other project. Write the implementation from scratch using this specification. Do not inspect, copy, link, import or execute earlier experiment code, or use earlier configurations, data, weights, checkpoints or results. A working system Python/CUDA environment and standard installed packages may be reused. Isolate Python imports from sibling projects. Explicit resume commands issued inside this project should continue only this study's own compatible runs.

Which placement of a polynomial relative to the attention softmax best retains independent random labels per trainable parameter under online writing? Compare signed combinations of attention transitions, polynomials of raw scores, and queries updated by attention. Include controls for output scale and score temperature. The dataset has no planted multi-hop chain. This is a memory and forgetting experiment. Do not extrapolate results to reasoning ability. Run only the grid below, without label replay, joint fitting, tuning, or concurrency benchmarks.

## 2. Paired inputs and training configuration

- Use seeds 0, 1, 2, 3, 4. For each seed generate a fixed ordered stream of 512 independent 64-dimensional standard Gaussian rows, with independent uniform integer labels in 0..15. Labels may repeat. One input row is one key. Each one-hot target carries 4 bits of prior entropy. Labels enter only the newest loss, gate checks and evaluation.
- Precompute the data and initial weights on CPU with independent named RNG streams for X, y, W_Q, W_K and W_V. Use a documented deterministic mapping from (seed, stream name) to RNG state, independent of scheduling and Python's randomized hash. Save the generated arrays, initialization mapping and checksums. Append future extension data reproducibly without changing the saved prefix.
- For each seed, all 16 architectures start with **identical copies** of the same X, y, W_Q, W_K and W_V. Initialize each projection independently with Gaussian entries of mean 0 and standard deviation 1/sqrt(64). Clone all mutable state. Only the specified scalar initializations differ. Pairing is within this study. Identical seed numbers alone cannot establish pairing with separate studies.
- Use one head, one layer, d_model = 64, d_k = 8, d_v = 16. Keep inputs fixed. No trainable embeddings, positional encodings, biases, layer normalization, dropout, extra residual paths, output projection, or additional classifier. The 16 columns of Z are raw class logits.
- Use CUDA float32 for the measured sweep. Disable mixed precision and TF32 for matrix multiplication and cuDNN. Record hardware, software, precision and determinism settings. Use Adam with lr 0.001, betas (0.9, 0.999), eps 1e-8, no weight decay, no clipping and no schedule. Carry optimizer state across the entire stream. Use the same settings for trainable scalar coefficients and projection matrices.

## 3. Exact mathematical definitions

At attempted prefix length N, use row vectors and compute

    X: N × 64
    Q = X @ W_Q,   K = X @ W_K,   V = X @ W_V
    W_Q, W_K: 64 × 8 each,        W_V: 64 × 16
    S = (Q @ K.T) / sqrt(8)                             # finite, unmasked N × N
    L[i,j] = (j <= i) for Causal, or True for Full       # one-based indexing
    m[i] = sum_j L[i,j]                                 # i in Causal, N in Full
    F(R) = row_softmax(R.masked_fill(~L, -inf))          # last dimension, over keys
    A = F(S)
    T = where(L, S, 0)                                  # mask before raw-score multiplication
    H = T @ T
    Hs[i,:] = H[i,:] / sqrt(m[i])
    Hm[i,:] = H[i,:] / m[i]
    J = A @ S
    J2 = A @ J
    D = ((A @ K) @ K.T) / sqrt(8)

All products between matrices are ordinary matrix multiplication. A² means A @ A. Keep S finite in J and J2, including its upper triangle. Apply the visibility mask again inside every final F. This implements J = (A @ Q) @ K.T / sqrt(8). In contrast, H uses **two zero-masked factors** to restrict paths to j ≤ k ≤ i in Causal. Never multiply matrices containing a masking infinity. Use row-local m in Causal so appending future rows at fixed weights leaves past outputs invariant. Rebuild all mode-dependent objects separately for Full.

Each row below specifies B. The output is always **Z = B @ V**. Real scalar coefficients a, b, c and g are unconstrained, trainable and shared across tokens in their own trajectory. Initialize every listed a or g to 1 and b or c to 0. The temperature control learns a single real u initialized at 0, with inverse temperature exp(u). All constants in fixed formulas stay fixed. No coefficient sharing between runs.

| ID | Architecture | B | P |
|---|---|---|---:|
| Ref | Standard | A | 2048 |
| Gain | Output gain | g A | 2049 |
| Temp | Learned inverse temperature | F(exp(u) S) | 2049 |
| Post1 | Two transitions | A² | 2048 |
| Post2 | Fixed signed correction | 2A − A² | 2048 |
| Post3 | Learned two-term transitions | a A + b A² | 2050 |
| Post4 | Learned three-term transitions | a A + b A² + c A³ | 2051 |
| Pre1 | Two score steps | F(Hs) | 2048 |
| Pre2 | Fixed score correction | F(2S − Hs) | 2048 |
| Pre3 | Learned score mix, square-root scaling | F(a S + b Hs) | 2050 |
| Pre4 | Learned score mix, mean scaling | F(a S + b Hm) | 2050 |
| Mix1 | Query from attended queries | F(J) | 2048 |
| Mix2 | Fixed query correction | F(2S − J) | 2048 |
| Mix3 | Learned query correction | F(a S + b J) | 2050 |
| Mix4 | Learned three-term query mix | F(a S + b J + c J2) | 2051 |
| MixK | Query from attended keys | F(a S + b D) | 2050 |

Post rows and Gain act directly on V. **Do not apply another softmax, clamp, normalize, or take absolute values of those weights.** Negative entries and nonunit row sums are intentional. The classification softmax used in cross-entropy and gate measurements is separate from F. Verify P by counting unique trainable scalar parameters, including W_V and excluding optimizer state.

### Exact efficient implementations

Write a tiny dense reference independently of the production paths. For production use associative products where possible.

- Post: form Y1 = A @ V, Y2 = A @ Y1, Y3 = A @ Y2 only as needed. Combine the Y tensors with the specified coefficients. Avoid dense A @ A in production.
- Mix: form Q1 = A @ Q and Q2 = A @ Q1, or K1 = A @ K for MixK. Combine query vectors as specified, then multiply by K.T, divide by sqrt(8) once for the final scores and apply F. The first A is still based on S. Keep gradients through every branch, even when a branch coefficient starts at zero.
- Pre: for newest-row training only, H[N,:] = T[N,:] @ T. For dense evaluation H = T @ T is valid. Do not apply the unmasked low-rank identity to causal T.
- Restrict the loss to the newest output. Optimize intermediate calculations only where mathematically equivalent. Old rows may be required by the newest output and must remain differentiable. Never detach intermediate projections, reuse stale projections after an update, or use a naive 1 × N triangular mask for the last query. No need to store an explicit B for every training step.

## 4. Sequential writing with a finite budget

Index keys starting at 1. N always means **keys attempted**, regardless of whether previous writes met the gate. Append each x_N once. The newest query sees all N keys, including itself. **Train in Causal mode throughout**, including every intermediate transition. Use the complete prefix and current weights. Check the gate using only the newest Causal logits. Never train a separate Full model.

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

Use the same parameters, input rows and raw S under no_grad. Recompute projections from current weights. Never append duplicate queries.

- **Causal** is primary. Row i can see only columns 1 through i. Mask later columns with negative infinity before softmax. This keeps each old query's input prefix fixed.
- **Full** is secondary. Every query can see all N columns. Measure Full minus Causal on paired checkpoints.

Store a compact triangular history per seed and mode. For every i <= N record the prediction, correctness, true-class probability and true-class log probability. Compute log probabilities directly with log_softmax for stability. Use deterministic first-index argmax and count ties. Recall depends only on argmax. A missed gate can still yield correct recall. The newest Causal logits must match the final Causal training forward pass within documented tolerance. Require newest-row Full/Causal equality for Ref, Gain, Temp, Mix1, Mix2, Mix3 and MixK. For the last four, the newest row uses the same A[N,:] and unmasked projections in both modes. For Post1–4, Pre1–4 and Mix4, earlier masked rows can feed back into the newest output, so equality is not guaranteed. Do not require a difference either, especially at initialization. Full minus Causal measures the total effect of changing visibility through all stages.

For each mode record mean row-wise standard deviation of visible raw scores S (population convention), entropy in bits of the base A, and mean logit L2 norm. Where there is a final F, also log its input score dispersion over visible columns and output entropy. Never take the entropy of signed or unnormalized weights. For signed combinations record the effective row sum and mean negative mass per row, sum_j max(0, −B_ij), at least at N = 64, 128, 256 and 512. Exact dense B for these sparse diagnostics is fine. Save each learned scalar, its effective value and a+b or a+b+c where applicable at initialization and after every attempt. Track whether the two-step contribution becomes positive or negative across seeds.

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

Use 0 log 0 = 0. Report two prespecified rankings over N=385..512, one for Causal mean eta_M (recall efficiency) and one for Causal mean eta_CE (coding gain). Show raw M, M_adj and eta_Fano alongside them. Use Full as the paired secondary evaluation. Also report each metric at N=512. Compute the metrics at each checkpoint before averaging. Do not sum information across checkpoints, clip negatives or replace current prefix loss with acquisition loss. Report uncalibrated eta_CE, including negative values caused by confidently wrong predictions. Do not tune temperatures on measured labels.

Interpret eta_CE as empirical coding savings relative to a uniform 16-class predictor. Its expectation under the random-label protocol gives a decoder-based lower bound on label information. eta_Fano is a finite-sample estimate from accuracy, not a certified per-run information bound. eta_M counts chance-adjusted correct items per 1,000 parameters. None measures exact intrinsic storage capacity. Report 4N/P as the finite label budget ceiling. If rankings differ across metrics, explain the measured differences.

### Writing, retention and age

- Report cumulative attempted, successful, exhausted and proven-unwritable counts, gate success rate, and first index of each miss type. Separately report numerical errors and unfinished runs. Show the fraction of exhausted writes whose terminal argmax was correct.
- Report R_old(N) over i < N. Separately report retention among previously gate-passing old keys, sum over i < N of w_i*b(N,i) divided by sum over i < N of w_i. Track recall for missed writes as a separate cohort. Leave empty denominators undefined.
- Count old correct-to-incorrect transitions and incorrect-to-correct recoveries per attempt. The count identity is M(N) = M(N-1) + b(N,N) - lost + recovered. The newest term can be zero.
- For t=0..L-1, average b(i+t,i) over 1 <= i <= L-t, where L is the attempted and evaluated prefix length. Age counts subsequent attempts. Report both all-item and gate-passing-only curves, with contributing seed and item counts. All-item age-zero recall may be below 1.
- Compute C_100 and C_95 from the first R(N) strictly below 1 or 0.95 respectively, using exact integer counts and recording N-1. Include all attempted rows. A gate miss alone does not end either recall metric. Later recovery does not reset it. If no crossing is observed, mark a right-censored lower bound >= L. Record the first gate miss separately.
- For both M and M_adj, report the mean over 385..512 and the two half means over 385..448 and 449..512. Independently label each series as a candidate plateau if the absolute half-mean difference is at most max(1, 0.05 * abs(tail mean)). Report the qualifying mean as M_steady or M_adj_steady, otherwise mark it unresolved. Keep all horizon-reaching seeds in tail comparisons and show plateau counts separately. Do not infer saturation from the tail mean alone.
- Report mean, median, P95 and P99 updates per attempt, cumulative Adam steps, elapsed time and evaluation overhead. Report terminal M_adj per million scalar parameter updates as 1e6 * M_adj(L) / (P * total_Adam_steps). This is an update-efficiency measure. Also report wall-clock throughput. A multi-step update can cost more than a standard update.

## 7. Execution, independence and recovery

- Target one NVIDIA RTX 5090 with **10 simultaneously active independent trajectories** while at least 10 remain. Each slot is one architecture–seed pair. Use one CUDA device and a work-conserving queue. Refill slots as soon as a run finishes. Log the actual concurrency, worker IDs, timestamps and any deviations. Ten slots do not require ten CUDA contexts. Use a simple reliable worker, stream or batched implementation. Do not conduct a concurrency search or delay the sweep for speculative optimizations.
- Never update inactive trajectories, including Adam moments and step counters. A zero gradient alone is insufficient. No gradient averaging across runs, shared optimizer state, synchronized stopping conditions, or extra training steps to align workers. Verify asynchronous gate completion. If memory runs short, first reduce temporary evaluation memory or chunk work. If ten slots truly cannot fit, record the failure, recover from checkpoints, use the largest safe lower concurrency and disclose it. Do not change formulas or precision.
- Run the small correctness suite first. Start the full sweep immediately after it passes. Use the first ten real runs as a launch check, including at least one from each family, and continue their prefixes. Report progress regularly with attempted keys, successful and missed writes, cumulative Adam updates, trajectories completed, measured aggregate throughput, peak GPU memory and remaining-time estimate. Estimate time from observed per-key costs, prefix lengths and family mix. Treat 512 updates as a cap. Measure elapsed wall time separately from summed concurrent worker times. Save logs and a machine-readable status file.
- If the requested GPU cannot be used, run portable correctness checks, diagnose the issue and provide the exact CUDA launch command. Keep only RTX 5090 results in the measured study.
- Use an immutable configuration fingerprint and atomic per-trajectory checkpoints. Save parameters, Adam tensors and counters, RNG states, data identities, last committed evaluation, pending key, steps already spent on it, gate/trace state, and journal offsets. Save periodically, on interruption and inside long writes. Support restart mid-key without repeating the first update, resetting the budget, duplicating data or losing the last gate result. Reconcile logs with committed state. Support later extension of a finished prefix without retraining or overwriting the 512-key report. Do not extend automatically.

## 8. Correctness tests and final accounting

Before training, use small deterministic fixtures, explicit dense products and documented absolute/relative tolerances. Save measured errors and pass/fail results. CPU float64 is fine for reference tests. Also check the actual CUDA float32 path. Fix implementation errors before proceeding.

1. Test all 16 parameter counts and initializations. Verify identical paired inputs, labels and projection copies, with no mutable aliasing. On fixed inputs every learned variant at the specified initial coefficients must reproduce Ref logits. Test nontrivial positive and negative coefficients separately so a missing branch cannot pass.
2. Compare optimized newest logits, loss and every trainable gradient against a full dense Causal reference, including coefficient gradients. Compare all rows of each evaluation mode to its own dense reference. Include N=1 and asymmetric multi-row fixtures. Verify H, Hs and Hm against explicit visible-path sums, and J, J2, D against their query-space equivalents. Verify causal prefix invariance after appending rows at frozen parameters. Perturb future inputs and confirm zero influence on older Causal outputs. Check newest-row equality for the seven specified IDs and show a counterexample for each remaining ID with nonzero higher-order coefficients.
3. Verify the one-row identities A = A² = [1] and Post2 = Ref, and the Post2 row sums at larger N. Check negative coefficients without accidental normalization. Verify that Causal masking uses m[i]=i and that future entries receive exactly zero final weight.
4. Test mandatory first update, success exactly on update 512, correct argmax below 0.80, exhaustion with incorrect prediction, immobility with and without prior momentum, and continuation after misses. Use synthetic stopping sequences if needed. Compare sequential and concurrent execution including divergent update counts, inactive slots and worker reassignment. Test restart inside a long pending write and extension of a completed prefix.
5. Verify C_100, equality at 19/20 for C_95, censoring, empty cohorts, age zero, lost/recovered identities, negative coding gain, uniform predictions, Fano endpoints and the adjusted-count formula. Recompute key metrics independently from item histories.
6. After execution, audit each trajectory's journal, optimizer counters, gate checks and termination reasons. A complete study has **80 runs, 40,960 evaluated attempts, 81,920 mode-specific checkpoints, at most 20,971,520 Adam updates and 21,012,480 item predictions across both modes**. Count each launch prefix once. For every seed and mode check sum_N M(N) = sum_t (L−t) R_age(t) for the all-item curve. Count success on the last allowed update separately from budget exhaustion. Reconcile attempts with outcomes and list missing or invalid records explicitly. Never infer completion from files existing.

## 9. Analysis, figures and deliverables

Report measured results in English. Use attempted keys for all horizontal write axes. Preserve the entire stream, including misses. For each architecture/mode take the per-seed mean over attempts 385–512 before aggregating across seeds. Show every paired difference, mean, sample SD, number of available pairs and paired wins/ties/losses. Use seeds as replicates. Do not count correlated checkpoints as independent evidence. Report incomplete pairs explicitly. With five seeds and multiple comparisons, distinguish descriptive ranks from a reliable improvement.

Prioritize these comparisons for both tail metrics and the final checkpoint.

- Post3, Pre3 and Mix3 have equal parameter counts. Compare them directly and against Ref, Gain and Temp. Report coefficient sign, magnitude and variability. For Post3 report a+b to assess overall logit scale.
- Compare Post2 versus Ref and Post1, and learned versus fixed corrections within each family. Check whether the fitted coefficients approach (2, −1). Compare Post4 with Post3 and Mix4 with Mix3.
- Compare Pre3 versus Pre4 for length scaling and Mix3 versus MixK for attended queries versus attended keys. Report the tradeoff between memory, gate success, update count and measured runtime. Controls help identify alternative explanations, but a signed coefficient alone cannot establish a mechanism.

Save all of the following under the new directory.

1. Runnable code, automated tests, machine-readable formulas/configuration, environment manifest, seed mapping and input checksums. Include a README with exact commands to test, launch, monitor, resume, extend and regenerate all statistics and plots from saved records without training.
2. A run manifest, per-attempt journals, power-of-two traces, compact per-item histories, checkpoints, execution logs, test results, and final `accounting.json` with expected and actual counts, measured wall time, throughput, concurrency and audit checks.
3. Export `per_seed.csv`, `write_summary.csv`, `contrasts.csv`, `coefficients.csv`, `age_summary.csv` and `recall_summary.csv`. Include architecture ID, readable name, P, mode where applicable, seed or contributing seed count, attempted N or age t, and clearly named metric columns. Save actual per-seed trajectories as well as means and sample SDs. Supply a data dictionary.
4. **Mandatory M curves.** For each of Causal and Full, generate separate high-resolution PNG figures of raw correct count M(N), chance-adjusted count M_adj(N), eta_M(N) per 1,000 parameters, eta_CE(N) in bits/parameter, eta_Fano(N), and all-item recall by age. Use N=1..512 or t=0..511. For each metric and mode produce a four-panel figure and an overview of all 16 means. The panels are controls (Ref, Gain, Temp), Post, Pre and Mix including MixK. Repeat Ref in every panel. Show actual faint seed curves and bold means in panels. Use consistent axes within each metric, readable names, counts and units. Include N/16 on raw M plots, 1/16 on recall-by-age plots and zero on adjusted or signed plots. Show negative values. Do not smooth away the raw data.
5. Plot gate-passing-only age curves and coverage, signed coefficient traces with reference lines at 0, 1 and −1, scale and entropy diagnostics, paired tail comparisons, Full minus Causal, gate success, budget exhaustion and update costs. Keep a concise visual index. Verify that plots render, labels fit and relative links resolve.
6. Write `report.md` with an executive summary, measured rankings, raw and adjusted tail means, plateau checks, paired comparisons, timing, accounting and limitations. Embed the Causal and Full raw M and adjusted efficiency figures prominently. Link every other figure and data table with relative paths, directly or through the index. Bundle the report, figures and CSV summaries in a portable ZIP. Clearly distinguish incomplete results, observed outcomes and possible explanations. Finish the work by running the analysis and validating all deliverables.

