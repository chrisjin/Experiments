# Run the attention-memory timing benchmark on an RTX 5090

Execute a matched benchmark on this RTX 5090 and report how much faster it processes the same successful writes as the Apple M3 Pro run below. Use the existing CUDA pilot implementation if present. Keep benchmark outputs in a dedicated `rtx_5090_attention_benchmark` folder with fresh journals. When working inside the original repository, put that folder under `attention_memory_capacity/benchmarks/`. Leave any production run and pilot checkpoints intact.

## Workload

1. **Primary comparison.** Run seed 0 at Q/K width 16 for Softmax, Linear, Sigmoid, Normalized Sigmoid, and Leaky ReLU. Start each model with fresh weights and Adam state. Use a target of 512 successful writes per trajectory.
2. **Width comparison.** Repeat the five functions at widths 4 and 128 for a better sweep-wide estimate. Run the primary and width comparisons with one trajectory executing on the GPU at a time, as in the Mac scheduler. Preserve round-robin scheduling if a trajectory needs to yield.
3. **Optional batched comparison.** If the CUDA project already has a validated batched path, run the same workload with it and report that timing separately. Batch independent trajectories. Give each trajectory its own model, Adam moments, Adam step counter, and 80% gate. Verify that frozen or inactive lanes retain their parameters and optimizer state.

Allow a 15-minute observation window for each of the first two phases. If a phase still has open trajectories, save their checkpoints, record their observed prefixes and pending updates, and proceed to the next phase. This window bounds the benchmark measurement. The underlying write protocol still has no per-write update cap. Keep open observations marked unresolved or right-censored.

## Pair the inputs and initial weights

Prefer the accompanying `paired_fixture.npz`. Its file SHA-256 is `45b6197ae1ecc2433a14f6431825e21d51dd302e83303f28aae7c6e325ffa8bb`. Load it with `numpy.load(..., allow_pickle=False)`. It contains `x` with shape `[512, 64]` in float32, `y` with shape `[512]` in int64, one shared `w_v` with shape `[64, 16]`, and `w_q_d004` and `w_k_d004` with shape `[64, 4]`, plus the corresponding `d016` and `d128` arrays. Clone the starting weights per trajectory.

If the fixture is absent, use the existing pilot's saved seed-0 data and initial weights, or regenerate on CPU. Draw each row with a separate `torch.randn(64, generator=x_rng, dtype=torch.float32)` call using seed 1. Draw each label with `torch.randint(16, (), generator=y_rng)` using seed 2. Draw each matrix with a fresh CPU generator, independent float32 Gaussian entries and scale by dividing by 8. Use seed 3 for W_V, `100 + 2*d` for W_Q, and `101 + 2*d` for W_K.

Verify the fallback with the hashes below. For an ordered list of tensors, feed SHA-256 the UTF-8 encoding of `repr((str(t.dtype), tuple(t.shape)))` followed by `t.contiguous().numpy().tobytes()` for each CPU tensor in order.

| Tensors | Expected SHA-256 |
|---|---|
| X, y | `a01406d1ffbdc8d6291aae23ec0337d94f8d9cf4d17ec374875fe769bdb585a0` |
| W_Q, W_K, W_V at d=4 | `c9479e882e75ba2fafc7d58e618c99321af0f70c2d50b87035c3c34b1b41b545` |
| W_Q, W_K, W_V at d=16 | `b783c9c1c22d293c29cf339ebf4828c413dd3e206400a65db4b3ad6885b1d5c9` |
| W_Q, W_K, W_V at d=128 | `fe98b2e4f6a0bdf5b27356189786fed70cfd9830d217a64cbddff8f30a6aa295` |

If data or weights differ, report any resulting timings as unpaired and flag the discrepancy. Compute matched speedups only for verified inputs and weights.

## Keep the write and recall protocol fixed

Use the RTX 5090 through PyTorch CUDA in float32 with autocast and TF32 disabled. Use one head and train only W_Q, W_K, W_V with Adam at learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8, and zero weight decay. Preserve optimizer state between writes. For the primary comparison use the existing one-trajectory eager execution path and keep optimizer implementation settings consistent where supported.

At write N, append row `x[N-1]` once. The newest query attends to the full prefix, including itself. Compute `Q = X @ W_Q`, `K = X @ W_K`, `V = X @ W_V`, and scores `Q @ K.T / sqrt(d)`. During optimization compute only the newest query and recompute projections after each update. Convert scores to weights with the selected function, multiply by V, and apply cross-entropy to the raw 16-class logits for the newest label. The label supplies supervision and scoring only.

- Softmax normalizes over visible key scores. Linear uses the raw scores.
- Sigmoid uses the elementwise sigmoid. Normalized Sigmoid divides those weights by their visible row sum plus 1e-8.
- Leaky ReLU uses slope 0.01 for negative scores.

Take at least one update for each write. Finish it at the first update with the correct argmax and at least 0.80 true-class probability. After every successful write, read out all rows twice from the same parameters. Causal row i sees rows through i. Full recall sees the entire prefix. Mask excluded Softmax scores with negative infinity and zero excluded weights for the other functions before any normalization. A recall hit requires only the correct argmax. Resolve ties to the lowest class index. Commit the per-write history and checkpoint with the normal per-write durability settings. Use schedule slices of 128 updates or eight successful writes as in the Mac run. Numerical errors and provably unwritable writes are distinct terminal outcomes. Exactly zero gradients and absent or exactly zero Adam first moments with finite state suffice to prove that an unmet write cannot move.

If implementing a CUDA port or a standalone runner, verify that newest logits agree with the dense causal and full computations and that a checkpointed pending write can resume before timing.

## Time and report the comparison

Warm up CUDA on a disposable short run, then start the measured benchmark with fresh trajectories. Synchronize CUDA at the boundaries of the phase wall-clock timer. Keep the normal success checks and checkpoint cadence.

For each case record successful writes, cumulative optimizer updates, active seconds, and status at the relevant checkpoints. Active seconds follow the existing `writes.record.elapsed_seconds` definition. Sum the elapsed time from each write's training and recall evaluation through the record timer, excluding the journal commit. Measure phase wall-clock seconds separately, including scheduler, evaluation, and checkpoint work. Report the checkpoint ranges 1–128, 129–384, and 385–512 so the workload at longer prefixes is visible.

Use this Mac baseline from an Apple M3 Pro with PyTorch 2.9.1 and MPS. All rows are seed 0. Times are active seconds through the listed checkpoint. The primary five rows total approximately 504.19 active seconds.

| Width | Attention | Mac checkpoint | Mac updates | Mac active seconds |
|---:|---|---:|---:|---:|
| 16 | softmax | 512 | 12423 | 77.490 |
| 16 | linear | 512 | 3417 | 256.194 |
| 16 | sigmoid | 512 | 4557 | 18.033 |
| 16 | normalized_sigmoid | 512 | 32936 | 141.122 |
| 16 | leaky_relu | 512 | 4136 | 11.350 |
| 4 | softmax | 512 | 16636 | 99.316 |
| 4 | linear | 512 | 5335 | 60.224 |
| 4 | sigmoid | 512 | 5665 | 29.395 |
| 4 | normalized_sigmoid | 384 | 38125 | 146.298 |
| 4 | leaky_relu | 512 | 5785 | 18.908 |
| 128 | softmax | 512 | 11778 | 75.784 |
| 128 | linear | 512 | 2712 | 89.001 |
| 128 | sigmoid | 512 | 4088 | 31.836 |
| 128 | normalized_sigmoid | 512 | 28514 | 139.533 |
| 128 | leaky_relu | 512 | 3416 | 11.749 |

For each matched case, divide Mac active seconds by CUDA active seconds at the same checkpoint. Compare the d=4 Normalized Sigmoid row at write 384 even if CUDA reaches 512. For the overall primary speedup, divide the sum of Mac seconds by the sum of CUDA seconds across matched cases. Report coverage, per-case speedups, and the optimizer update counts so differences in the number of updates needed per write are visible. If both machines have wall-clock observations for identical subsets, compare those separately.

Save `comparison.csv`, per-write timing records, the actual launch command, hardware and software details, and a short `summary.md`. Estimate total time for the progressing portion of the sweep from the matched results and state the assumptions. The pilot's roughly 5.8× pending-update speedup is already measured for the ReLU case. Treat unresolved writes as open when reporting the time to finish all 210 trajectories.
