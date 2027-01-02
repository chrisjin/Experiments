# Latent Belief Mixing for causal sequence models

## Summary

150 of 150 planned runs completed. 0 failed, 0 were blocked, and 0 are pending or running.
Completed runs used 83,200 optimizer updates out of 83,200 planned.
Elapsed wall time was 0.18 hours.
The queue used up to 5 concurrent jobs.

## Primary comparisons

Positive paired differences favor J. CE is measured in nats per target.

| Task | Comparison | Complete pairs | Mean difference | 95% paired t interval | J wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Two-stage noisy evidence T1 | J vs F | 0/5 | Pending | — | — |
| Two-stage noisy evidence T1 | J vs G | 0/5 | Pending | — | — |
| Two-stage noisy evidence T1 | J vs A | 0/5 | Pending | — | — |
| TinyStories T3 | J vs F | 5/5 | +0.02852 | [+0.02517, +0.03188] | 5 |
| TinyStories T3 | J vs G | 5/5 | +0.00066 | [-0.00223, +0.00355] | 3 |
| TinyStories T3 | J vs A | 5/5 | -0.00190 | [-0.04447, +0.04068] | 2 |

- TinyStories T3, J versus A. A had lower mean loss. The paired interval includes zero.
- TinyStories T3, J versus F. J had lower mean loss. The paired interval excludes zero.
- TinyStories T3, J versus G. J had lower mean loss. The paired interval includes zero.

## Tier and depth

- Two-stage noisy evidence, J versus F at depth 1. T3 +0.00330.
- Two-stage noisy evidence, J versus G at depth 1. T3 +0.00071.
- Tiny Shakespeare, J versus F at depth 1. T3 +0.00380.
- Tiny Shakespeare, J versus G at depth 1. T3 +0.00014.
- TinyStories, J versus F at depth 1. T3 +0.02852.
- TinyStories, J versus G at depth 1. T3 +0.00066.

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
- [stories depth](stories_depth.png)
- [stories seen](stories_seen.png)
- [stories context](stories_context.png)
- [stories throughput](stories_throughput.png)

## Reproduce

See the [README](../../README.md) for preparation, checks, sweep, resume, and report regeneration.
