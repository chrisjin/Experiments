# Latent Belief Mixing for causal sequence models

## Summary

100 of 100 planned runs completed. 0 failed, 0 were blocked, and 0 are pending or running.
Completed runs used 102,400 optimizer updates out of 102,400 planned.
Elapsed wall time was 0.25 hours.
The queue used up to 5 concurrent jobs.

## Primary comparisons

Positive paired differences favor J. CE is measured in nats per target.

| Task | Comparison | Complete pairs | Mean difference | 95% paired t interval | J wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Two-stage noisy evidence T1 | J vs F | 0/5 | Pending | — | — |
| Two-stage noisy evidence T1 | J vs G | 0/5 | Pending | — | — |
| Two-stage noisy evidence T1 | J vs A | 0/5 | Pending | — | — |
| TinyStories T3 | J vs F | 0/5 | Pending | — | — |
| TinyStories T3 | J vs G | 0/5 | Pending | — | — |
| TinyStories T3 | J vs A | 0/5 | Pending | — | — |

## Tier and depth

- TinyStories T2, mixer A. depth 2 4.0105 nats, depth 4 3.9582 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T2, mixer E. depth 2 4.4817 nats, depth 4 4.4963 nats. Depth 2 had the lowest mean among the completed depths.
- TinyStories T2, mixer F. depth 2 4.2835 nats, depth 4 4.3801 nats. Depth 2 had the lowest mean among the completed depths.
- TinyStories T2, mixer G. depth 2 4.1967 nats, depth 4 4.1952 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T2, mixer J. depth 2 4.2014 nats, depth 4 4.2025 nats. Depth 2 had the lowest mean among the completed depths.
- TinyStories T3, mixer A. depth 2 3.8266 nats, depth 4 3.7380 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T3, mixer E. depth 2 4.2756 nats, depth 4 4.2442 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T3, mixer F. depth 2 3.9936 nats, depth 4 4.0309 nats. Depth 2 had the lowest mean among the completed depths.
- TinyStories T3, mixer G. depth 2 3.9487 nats, depth 4 3.9119 nats. Depth 4 had the lowest mean among the completed depths.
- TinyStories T3, mixer J. depth 2 3.9574 nats, depth 4 3.9160 nats. Depth 4 had the lowest mean among the completed depths.

## Methods and scope

The fixed-width study pairs five initialization and sampling seeds. F, G, and J share their layouts, initialization and training schedule. A is the practical one-head attention reference. Each run uses the final fixed-budget checkpoint for the primary test. The best validation step is recorded separately.

The noise score averages both regimes over 4, 8, 16 and 32 observations. The held-out 64-observation condition tests extrapolation with relative lags 33–64 left at initialization. The oracle uses the analytic posterior independently of learned training targets.

T2 changes residuals and RMSNorm together. T3 adds an FFN and parameters. Parameter counts differ across mixer families. The common learning rate and short budgets can affect optimization and convergence. Mixed GPU scheduling affects throughput. TinyStories covers generated short English stories. The repetition diagnostic tracks token identity. Absolute positions are reindexed within each context window, so the context ablation combines shorter history with changed position inputs.

Uncertainty uses paired seeds and a small-sample t interval. Figures show seed means and one sample standard deviation where available. Labels give the count for incomplete groups.

## Figures

- [stories depth](stories_depth.png)
- [stories seen](stories_seen.png)
- [stories context](stories_context.png)
- [stories throughput](stories_throughput.png)

## Reproduce

See the [README](../../README.md) for preparation, checks, sweep, resume, and report regeneration.
