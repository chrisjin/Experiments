# Latent Belief Mixing for causal sequence models

## Summary

575 of 575 planned runs completed. 0 failed, 0 were blocked, and 0 are pending or running.
Completed runs used 377,600 optimizer updates out of 377,600 planned, with 625,868,800 training targets.
Elapsed wall time was 17 min 04 s.
The queue used up to 5 concurrent jobs.
The archive audit verified 575 final checkpoints and 377,600 journaled updates.

## Primary comparisons

Positive paired differences favor J. CE is measured in nats per target. The [paired results](paired_differences.csv) include all seed deltas and sample SDs.

| Task | Comparison | Complete pairs | Mean difference | 95% paired t interval | J wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Two-stage noisy evidence T1 | J vs F | 5/5 | +0.00232 | [-0.00222, +0.00686] | 4 |
| Two-stage noisy evidence T1 | J vs G | 5/5 | +0.00112 | [+0.00052, +0.00171] | 5 |
| Two-stage noisy evidence T1 | J vs A | 5/5 | +0.19282 | [+0.18647, +0.19918] | 5 |
| TinyStories T3 | J vs F | 5/5 | +0.02852 | [+0.02517, +0.03188] | 5 |
| TinyStories T3 | J vs G | 5/5 | +0.00066 | [-0.00223, +0.00355] | 3 |
| TinyStories T3 | J vs A | 5/5 | -0.00190 | [-0.04447, +0.04068] | 2 |

- **Synthetic T1.** J had lower loss than G and A. The paired interval for the comparison with F included zero.
- **TinyStories T3 at depth 1.** J had lower loss than F. The paired interval included zero for each comparison with G and A.

## Tier and depth

These exploratory comparisons use the same seed and fixed budget on both sides. The [paired tier and depth results](paired_tier_depth.csv) give the seed differences and intervals.

- Two-stage noisy evidence, J versus F at depth 1. T1 +0.00232, T2 +0.00206, T3 +0.00330. With the FFN the absolute gap was larger.
- Two-stage noisy evidence, J versus G at depth 1. T1 +0.00112, T2 -0.00008, T3 +0.00071. With the FFN the absolute gap was larger.
- Tiny Shakespeare, J versus F at depth 1. T1 -0.00191, T2 +0.01721, T3 +0.00380. With the FFN the absolute gap was smaller.
- Tiny Shakespeare, J versus G at depth 1. T1 +0.00002, T2 -0.00002, T3 +0.00014. With the FFN the absolute gap was larger.
- TinyStories, J versus F at depth 1. T1 -0.00550, T2 +0.05853, T3 +0.02852. With the FFN the absolute gap was smaller.
- TinyStories, J versus G at depth 1. T1 +0.00138, T2 -0.01449, T3 +0.00066. With the FFN the absolute gap was smaller.
- TinyStories T2, mixer A. Mean CE was 4.1278 at depth 1, 4.0105 at depth 2, 3.9582 at depth 4 (nats per target). Depth 4 had the lowest mean among the completed depths.
- TinyStories T2, mixer E. Mean CE was 4.5931 at depth 1, 4.4817 at depth 2, 4.4963 at depth 4 (nats per target). Depth 2 had the lowest mean among the completed depths.
- TinyStories T2, mixer F. Mean CE was 4.2437 at depth 1, 4.2835 at depth 2, 4.3801 at depth 4 (nats per target). Depth 1 had the lowest mean among the completed depths.
- TinyStories T2, mixer G. Mean CE was 4.1707 at depth 1, 4.1967 at depth 2, 4.1952 at depth 4 (nats per target). Depth 1 had the lowest mean among the completed depths.
- TinyStories T2, mixer J. Mean CE was 4.1851 at depth 1, 4.2014 at depth 2, 4.2025 at depth 4 (nats per target). Depth 1 had the lowest mean among the completed depths.
- TinyStories T3, mixer A. Mean CE was 3.9681 at depth 1, 3.8266 at depth 2, 3.7380 at depth 4, 3.6564 at depth 8 (nats per target). Depth 8 had the lowest mean among the completed depths.
- TinyStories T3, mixer E. Mean CE was 4.3449 at depth 1, 4.2756 at depth 2, 4.2442 at depth 4, 4.2551 at depth 8 (nats per target). Depth 4 had the lowest mean among the completed depths.
- TinyStories T3, mixer F. Mean CE was 3.9985 at depth 1, 3.9936 at depth 2, 4.0309 at depth 4, 4.4704 at depth 8 (nats per target). Depth 2 had the lowest mean among the completed depths.
- TinyStories T3, mixer G. Mean CE was 3.9707 at depth 1, 3.9487 at depth 2, 3.9119 at depth 4, 3.9926 at depth 8 (nats per target). Depth 4 had the lowest mean among the completed depths.
- TinyStories T3, mixer J. Mean CE was 3.9700 at depth 1, 3.9574 at depth 2, 3.9160 at depth 4, 4.0032 at depth 8 (nats per target). Depth 4 had the lowest mean among the completed depths.

## Training progress

TinyStories T3 J at depth 1 had mean validation CE of 4.4578 at one quarter, 4.1303 at half, and 3.9926 at the full budget. The checkpoints track learning at fixed exposure. The remaining decline over the measured budget leaves open how the mixers would compare after longer training.

## Held-out diagnostics

- At 64 observations the mean excess MSE was 0.01510 for J and 0.01484 for G. Permuting 32 broad-regime observations changed J's prediction by 0.0149 on average in absolute value.
- For J on TinyStories T3 at depth 1, context CE was 8 tokens 4.1627, 16 tokens 4.1504, 32 tokens 4.1481, 64 tokens 4.1524 nats. The 8-to-64-token reduction averaged 0.0103 nats (seed SD 0.0065). Seen and unseen target CE averaged 3.1150 and 4.2758 nats.
- On TinyStories T3 at depth 1, J used 326,784 parameters and averaged 273,975 training targets/s. A used 318,592 parameters and averaged 308,291 targets/s. These rates describe the concurrent sweep on this workstation.
- Tiny Shakespeare T3 at depth 1 reached 3.730 bits per character with J. The character-level task serves as a training and stability check.

## Methods and scope

The fixed-width study pairs five initialization and sampling seeds. F, G, and J share their layouts, initialization and training schedule. A is the practical one-head attention reference. Each run uses the final fixed-budget checkpoint for the primary test. The best validation step is recorded separately.

The noise score averages both regimes over 4, 8, 16 and 32 observations. The held-out 64-observation condition tests extrapolation with relative lags 33–64 left at initialization. The oracle uses the analytic posterior independently of learned training targets.

T2 changes residuals and RMSNorm together. T3 adds an FFN and parameters. Parameter counts differ across mixer families. The common learning rate and short budgets can affect optimization and convergence. Mixed GPU scheduling affects throughput. TinyStories covers generated short English stories. The repetition diagnostic tracks token identity. Absolute positions are reindexed within each context window, so the context ablation combines shorter history with changed position inputs.

Uncertainty uses paired seeds and a small-sample t interval. The intervals describe seed variation and are unadjusted for the number of comparisons. Figures show seed means and one sample standard deviation where available. Labels give the count for incomplete groups.

## Figures

- [noise validation](noise_validation.png)
- [noise tiers](noise_tiers.png)
- [shakespeare validation](shakespeare_validation.png)
- [shakespeare tiers](shakespeare_tiers.png)
- [stories validation](stories_validation.png)
- [stories tiers](stories_tiers.png)
- [noise length broad](noise_length_broad.png)
- [noise length weak](noise_length_weak.png)
- [stories depth](stories_depth.png)
- [stories seen](stories_seen.png)
- [stories context](stories_context.png)
- [stories throughput](stories_throughput.png)

## Reproduce

See the [README](../../README.md) for preparation, checks, sweep, resume, and report regeneration.
