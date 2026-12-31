# Experiment: Online memory capacity of a single attention head

Implement, test, and run the experiment using Python and PyTorch on an Apple Silicon Mac with MPS.

## 1. Research question

How many independent random associations can one attention head retain when it learns one new association at a time and never trains on an old label again? How do the Q/K projection width and the function that converts attention scores to weights change the answer?

The primary measure is **online capacity under this specific writing procedure**. Count the first loss of perfect recall even if accuracy later recovers. Also measure how many items remain correct over long streams and how recall decays with age. Distinguish forgetting a previously learned item from failing to write a new one.

## 2. Fixed design

| Setting | Specification |
|---|---|
| Input | One fixed random row x_i per association, 64 independent standard normal coordinates |
| Target | One independent uniform class y_i in 0 through 15, equivalent to a 16-way one-hot vector |
| Architecture | One layer, one head, only W_Q, W_K, W_V trainable |
| Q/K width d | 4, 8, 16, 32, 64, 128 |
| Attention functions | Softmax, Linear, ReLU, Normalized ReLU, Sigmoid, Normalized Sigmoid, Leaky ReLU |
| Data and initialization replicates | Five paired seeds, 0 through 4 |
| Initial stream length | 512 associations per run, extendable from checkpoint |
| Device and precision | MPS, float32, autocast disabled |
| Optimizer | Adam, learning rate 0.001, betas (0.9, 0.999), eps 1e-8, zero weight decay, no scheduler or gradient clipping |
| Write success | At least one optimizer update, correct argmax, and true-class probability at least 0.80 |
| Recall success | Correct argmax, regardless of confidence |

Run the full factorial grid of 6 widths × 7 functions × 5 seeds = 210 independent training trajectories. Each trajectory has two evaluation modes sharing all parameters and optimizer history. The horizon of 512 counts input rows. **There is no maximum number of training steps per association.**

For each seed, share exactly the same ordered inputs and targets across all conditions. Generate them with separate reproducible random streams, independent of model initialization. Save them once. Extending a stream must preserve its existing prefix bit for bit. Generate independent Gaussian entries with standard deviation 1/sqrt(64) for each weight matrix. For each (seed, d), clone identical starting weights across functions. Share the initial W_V across widths for a given seed. Use separate optimizer states for independent runs. Record the seed mapping and verify pairing.

The target y_i is used only for supervision and scoring. Never insert a target into X, K, or V. Allow repeated target classes. Do not train embeddings or use biases, positional information, residuals, normalization layers, dropout, MLPs, an output projection, additional heads, or a label replay buffer.

## 3. Exact forward computation

Use one-based mathematical row indices. At write N append x_N once to the previous input matrix. Keep all earlier rows fixed and in order. For the current parameters compute

```text
X           [N, 64]
W_Q, W_K    [64, d] each
W_V         [64, 16]
Q = X @ W_Q
K = X @ W_K
V = X @ W_V
S = (Q @ K.T) / sqrt(d)
A = attention_weights(S, visibility)
Z = A @ V                         # [N, 16] class logits
P = 2 * 64 * d + 64 * 16          # trainable scalar count
```

For each query row let J be its visible key indices. Apply the following definitions only over J. Set every excluded weight to zero.

| Name | Weight at visible column j, with s the current score row |
|---|---|
| Softmax | exp(s_j) / sum over J of exp(s_k), implemented stably |
| Linear | s_j |
| ReLU | max(0, s_j) |
| Normalized ReLU | ReLU(s_j) / (sum over J of ReLU(s_k) + 1e-8) |
| Sigmoid | sigmoid(s_j) |
| Normalized Sigmoid | sigmoid(s_j) / (sum over J of sigmoid(s_k) + 1e-8) |
| Leaky ReLU | s_j if nonnegative, otherwise 0.01 times s_j |

For Softmax mask excluded scores with negative infinity before the row softmax. For the other functions compute finite pointwise weights, zero excluded entries, then normalize over the visible entries only if specified. A fully inactive normalized ReLU row is zero. Preserve the stated unnormalized variants, including their scale dependence on N. Log output norms and attention row L1 norms so scale effects can be interpreted.

## 4. Sequential writing

Start each run with an empty stream. At write N train exclusively on the new target. The newest query can see all N rows, including itself. Compute only the final query during optimization for efficiency.

```text
q = X[-1:] @ W_Q
K = X @ W_K
V = X @ W_V
s = (q @ K.T) / sqrt(d)
z = attention_weights(s, all_N_columns_visible) @ V
loss = cross_entropy(z, y_N)
p_true = softmax(z over the 16 classes)[y_N]
```

Use integer class labels with standard cross-entropy on raw logits, no label smoothing. The class softmax remains the same in all seven conditions. Its axis is the 16 classes. Attention Softmax uses the key axis. With a single query row, a naive 1-by-N lower triangular mask would hide most keys. Use all columns for that row.

1. Log pre-write prediction and probability. Keep Adam's moments across writes within the same run.
2. Clear gradients, backpropagate the newest loss, and update all three matrices. Gradients must flow through every visible K and V row. Recompute projections with current weights after each update. Never reuse stale or detached KV projections.
3. Check the updated logits. Finish the write at the first update for which argmax equals y_N and p_true >= 0.80. Apply at least one update even if the initial prediction meets both criteria.
4. Evaluate all rows immediately after each successful write. Then append the next input. Do not retrain old labels or stop at the first recall error.

### First unwritable item and resumability

- When success is still unmet and the optimizer provably cannot move under repeated identical input, record the **first unwritable position** (one-based), stop this trajectory, and continue the other conditions. A sufficient case is exactly zero gradients on all trainable parameters and absent or exactly zero Adam first moments, with no weight decay or stochastic components. Check finiteness first. Log the evidence, including scores, active fraction, loss, p_true, gradient norms and Adam first-moment norms.
- An all-inactive ReLU row on the first write can satisfy this condition. On a later write, nonzero Adam momentum can move the parameters even with zero current gradients. Do not declare failure from an inactive row alone. Do not resample, restart, skip the item, or switch this run to Leaky ReLU. Leaky ReLU is a separate paired condition.
- Slow progress, a tiny gradient, a plateau, elapsed time, or any step count cannot establish impossibility. Never convert them into a failed write. Report numerical errors separately. Save the last good checkpoint on interruption. Use resumable scheduling so one unresolved item cannot block the other runs. For example, yield long writes periodically, save their state, and revisit them in round-robin order. Scheduling intervals are never stopping thresholds.
- Keep both the last successful state and any in-progress state, including optimizer moments, counters, RNG state, data identity, configuration, and pending write index. Use atomic saves, save after successful writes and periodically inside long writes, and avoid duplicate metrics on resume. Preserve stopped trajectories and support extending completed streams without retraining their prefixes.

## 5. Two evaluations of each successful state

Under no_grad, compute Q, K, V, S once from the current parameters. Evaluate the same X twice without appending any duplicate query or updating parameters.

- **Causal (primary)**. Row i sees columns 1 through i. Each old item is tested with exactly the input prefix available at its original write. Changes at that row across checkpoints reflect parameter changes under fixed inputs.
- **Full (secondary)**. Row i sees columns 1 through N. This tests recall in the expanded context. The paired difference at the same checkpoint describes the effect of changing visibility under those weights. This effect can help or hurt.

The newest logits must agree in both evaluations and with the training computation within floating-point tolerance. The gradient of the newest loss is identical for both visibility rules in this single-layer setup. Never train a second model for the alternative mask.

For each successful N, mode m, and i <= N store the predicted class, true-class probability, and correctness b_m(N,i) = 1[argmax Z_i = y_i]. Use a deterministic tie rule and log ties. A formerly learned item with p_true = 0.55 and correct argmax still counts as remembered. Save a compact triangular history for offline analysis.

## 6. Metrics and boundary conventions

Compute the following separately for each mode and seed. Let L be the final successfully written prefix length.

```text
M(N)        = sum of b(N,i) for i = 1..N
R(N)        = M(N) / N
R_old(N)    = sum of b(N,i) for i = 1..N-1, divided by N-1
```

R_old is undefined at N = 1. Plot R_old(N) against N. Also report the fraction of previously correct old items lost on this write and the number recovered. Leave rates undefined for empty denominators. Use all N items for the four primary metrics below.

1. **C_100**. Number of consecutive successful writes before the first R(N) < 1. If the first recall error occurs at N = 4, C_100 = 3, even if full recall returns at N = 5.
2. **C_95**. Same first-crossing rule using R(N) < 0.95. Equality at 95% passes. Use exact integer counts. A later recovery never resets either capacity.
3. **M_steady**. Estimate the sustained number of correct associations from M(N). For the initial 512-write horizon, use the final 128 successful checkpoints ending at 512. Report their mean, the means of the first and second 64-point halves, and the curve. Use the tail mean as a descriptive plateau estimate only if the two half means differ by at most max(1 item, 5% of the tail mean). Otherwise mark the plateau unresolved. For extensions apply the same trailing window at the new horizon. For trajectories ending early, leave this metric unavailable at the requested horizon.
4. **R_age(t)**. For t = 0..L-1 average b(i+t,i) over i = 1..L-t. Age counts subsequent successful writes. Include age zero, show sample counts, and report the curve even when recall later recovers.

If an unwritable item occurs at N before a capacity threshold has been crossed, the operational capacity for that threshold is N-1, with cause "write failure". If write 1 fails, both operational capacities are zero. For a threshold still uncrossed when the write fails, keep the recall-only crossing separately as unobserved. Never score an unsuccessful write as a successful checkpoint. If the horizon ends or work is interrupted without crossing, report a lower bound >= L and flag right-censoring. Distinguish write failure, recall failure, horizon, unresolved write and numerical error in the data and report.

Random guessing has accuracy 1/16. The raw expected count from guessing grows with N, so also plot the descriptive chance-adjusted count (M(N) - N/16) / (1 - 1/16) without clipping. Discuss whether the adjusted curve supports a plateau. Raw correct counts alone cannot establish stored bits. Include P and 4*C_100/P and 4*C_95/P as nominal random-label payload per parameter, preserving bound flags. These ratios describe this protocol and do not establish an intrinsic information limit.

## 7. Verification and execution

Before the full sweep, run automated tests on small, deterministic examples.

- Check all seven functions against explicit per-prefix computations. Test that appending rows with frozen weights preserves old causal outputs and can change full outputs.
- Compare newest logits, loss and gradients for W_Q, W_K, W_V in last-query-only, dense causal and dense full implementations. Use a nontrivial multirow fixture and report tolerances and errors.
- Exercise an all-negative ReLU row with fresh Adam and with nonzero momentum. Verify the separate Leaky ReLU gradient path, normalized zero-row handling, and finite outputs.
- Test the 0.80 gate, forced initial update, ordinary recall below 0.80, a first error at 4 followed by recovery, exactly 19/20 correct, first-write failure, censoring, and age indexing. Verify interrupted and uninterrupted trajectories agree within documented tolerances, including a mid-write resume and a stream extension.
- Verify data pairing, parameter counts, and that changing an earlier label at a fixed model state cannot change the current training loss or gradient.

Run a short MPS pilot with all seven functions at d = 16, seed 0, up to 32 associations. Check correctness, timing, checkpointing and resource use, then automatically run the full grid. Resume compatible pilot prefixes. A verified dead ReLU write is a valid outcome. If a pilot write remains unresolved, carry its checkpoint into the sweep scheduler while allowing all other runs to proceed. If MPS is unavailable, run portable correctness tests where possible and report the specific blocker and exact MPS launch command. Use only MPS runs for the reported experimental results.

## 8. Deliverables

- Source, automated tests, machine-readable config, environment details, and a README with exact commands to test, launch, inspect progress, resume, extend the horizon, and regenerate plots without retraining.
- A run manifest for all 210 conditions, append-safe per-write records, compact per-item histories, failure diagnostics, checkpoints, and CSV tables for capacities, age curves and summary statistics. Log write steps, cumulative optimizer updates, confidence, loss, elapsed time, and both recall modes.
- Figures for capacity versus width, old-key recall versus N, M(N) and its chance-adjusted counterpart, age curves, paired causal versus full differences, and writing cost and failure positions. Show individual seeds, coverage and censoring. At each N or t, average per-seed rates with equal seed weight and give the number of contributing seeds. For paired differences use only matched observations and show how many were paired. Compare functions at fixed d and widths within each function. Do not silently omit early failures or treat a censored lower bound as an exact observation.
- A concise English report comparing recall across widths and attention functions. Report write failure rates and compare the timing and frequency of failures for ReLU and Leaky ReLU on paired runs. Distinguish measured effects from possible explanations such as output scale or optimizer sensitivity. Discuss the limits of using a single optimizer configuration and five seeds, survivor bias in long streams, and any unresolved runs.
