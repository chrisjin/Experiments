# Latent Belief Mixing for causal sequence models

## Summary

575 of 575 planned runs completed. 0 failed, 0 were blocked, and 0 are pending or running.
Completed runs used 377,600 optimizer updates out of 377,600 planned.
Elapsed wall time was 0.28 hours.
The queue used up to 5 concurrent jobs.

## Primary comparisons

Positive paired differences favor J. CE is measured in nats per target.

| Task | Comparison | Complete pairs | Mean difference | 95% paired t interval | J wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Two-stage noisy evidence T1 | J vs F | 5/5 | +0.00232 | [-0.00222, +0.00686] | 4 |
| Two-stage noisy evidence T1 | J vs G | 5/5 | +0.00112 | [+0.00052, +0.00171] | 5 |
| Two-stage noisy evidence T1 | J vs A | 5/5 | +0.19282 | [+0.18647, +0.19918] | 5 |
| TinyStories T3 | J vs F | 5/5 | +0.02852 | [+0.02517, +0.03188] | 5 |
| TinyStories T3 | J vs G | 5/5 | +0.00066 | [-0.00223, +0.00355] | 3 |
| TinyStories T3 | J vs A | 5/5 | -0.00190 | [-0.04447, +0.04068] | 2 |

- Two-stage noisy evidence T1, J versus A. J had lower mean loss. The paired interval excludes zero.
- Two-stage noisy evidence T1, J versus F. J had lower mean loss. The paired interval includes zero.
- Two-stage noisy evidence T1, J versus G. J had lower mean loss. The paired interval excludes zero.
- TinyStories T3, J versus A. A had lower mean loss. The paired interval includes zero.
- TinyStories T3, J versus F. J had lower mean loss. The paired interval excludes zero.
- TinyStories T3, J versus G. J had lower mean loss. The paired interval includes zero.

## Tier and depth

- Two-stage noisy evidence, J versus F at depth 1. T1 +0.00232, T2 +0.00206, T3 +0.00330. With the FFN the absolute gap was larger.
- Two-stage noisy evidence, J versus G at depth 1. T1 +0.00112, T2 -0.00008, T3 +0.00071. With the FFN the absolute gap was larger.
- Tiny Shakespeare, J versus F at depth 1. T1 -0.00191, T2 +0.01721, T3 +0.00380. With the FFN the absolute gap was smaller.
- Tiny Shakespeare, J versus G at depth 1. T1 +0.00002, T2 -0.00002, T3 +0.00014. With the FFN the absolute gap was larger.
- TinyStories, J versus F at depth 1. T1 -0.00550, T2 +0.05853, T3 +0.02852. With the FFN the absolute gap was smaller.
- TinyStories, J versus G at depth 1. T1 +0.00138, T2 -0.01449, T3 +0.00066. With the FFN the absolute gap was smaller.
- TinyStories T2, mixer A. depth 1 4.1278 nats, depth 2 4.0105 nats, depth 4 3.9582 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T2, mixer E. depth 1 4.5931 nats, depth 2 4.4817 nats, depth 4 4.4963 nats. Depth 2 had the lowest mean among the completed depths.
- TinyStories T2, mixer F. depth 1 4.2437 nats, depth 2 4.2835 nats, depth 4 4.3801 nats. Depth 1 had the lowest mean among the completed depths.
- TinyStories T2, mixer G. depth 1 4.1707 nats, depth 2 4.1967 nats, depth 4 4.1952 nats. Depth 1 had the lowest mean among the completed depths.
- TinyStories T2, mixer J. depth 1 4.1851 nats, depth 2 4.2014 nats, depth 4 4.2025 nats. Depth 1 had the lowest mean among the completed depths.
- TinyStories T3, mixer A. depth 1 3.9681 nats, depth 2 3.8266 nats, depth 4 3.7380 nats, depth 8 3.6564 nats. Depth 8 had the lowest mean among the completed depths.
- TinyStories T3, mixer E. depth 1 4.3449 nats, depth 2 4.2756 nats, depth 4 4.2442 nats, depth 8 4.2551 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T3, mixer F. depth 1 3.9985 nats, depth 2 3.9936 nats, depth 4 4.0309 nats, depth 8 4.4704 nats. Depth 2 had the lowest mean among the completed depths.
- TinyStories T3, mixer G. depth 1 3.9707 nats, depth 2 3.9487 nats, depth 4 3.9119 nats, depth 8 3.9926 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T3, mixer J. depth 1 3.9700 nats, depth 2 3.9574 nats, depth 4 3.9160 nats, depth 8 4.0032 nats. Depth 4 had the lowest mean among the completed depths.

## Methods and scope

The fixed-width study pairs five initialization and sampling seeds. F, G, and J share their layouts, initialization and training schedule. A is the practical one-head attention reference. Each run uses the final fixed-budget checkpoint for the primary test. The best validation step is recorded separately.

The noise score averages both regimes over 4, 8, 16 and 32 observations. The held-out 64-observation condition tests extrapolation with relative lags 33–64 left at initialization. The oracle uses the analytic posterior independently of learned training targets.

T2 changes residuals and RMSNorm together. T3 adds an FFN and parameters. Parameter counts differ across mixer families. The common learning rate and short budgets can affect optimization and convergence. Mixed GPU scheduling affects throughput. TinyStories covers generated short English stories. The repetition diagnostic tracks token identity. Absolute positions are reindexed within each context window, so the context ablation combines shorter history with changed position inputs.

Uncertainty uses paired seeds and a small-sample t interval. Figures show seed means and one sample standard deviation where available. Labels give the count for incomplete groups.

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
