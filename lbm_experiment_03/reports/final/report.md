# LBM Experiment 03 | Where do content interactions help?

60 checkpoint-backed runs completed 245,760 optimizer updates and 503,316,480 target presentations.

Layout L ranked first at 2.785392 nats per target across 5 seeds.

## Final test ranking

| Layout | Mixers | Parameters | Seeds | Mean test CE | Sample SD | Mean worker training seconds |
|---|---|---:|---:|---:|---:|---:|
| L | GR GR GR GR GR GR AT AT | 722,176 | 5 | 2.785392 | 0.002074 | 142.8 |
| B | GR GR GR GR GR GR GR GR | 739,328 | 5 | 2.808599 | 0.004111 | 151.1 |
| I | H H H H AT AT AT AT | 670,720 | 5 | 2.876086 | 0.003637 | 140.1 |
| H | H H H H H H AT AT | 670,720 | 5 | 2.879320 | 0.006827 | 142.1 |
| K | GR GR H H H H H H | 687,872 | 5 | 2.888566 | 0.002242 | 140.6 |
| J | H H H H H H GR GR | 687,872 | 5 | 2.897762 | 0.004667 | 142.2 |
| E | H H H H H H J0 J0 | 687,232 | 5 | 2.915767 | 0.003461 | 145.7 |
| F | H H H H J0 J0 J0 J0 | 703,744 | 5 | 2.916151 | 0.002815 | 145.2 |
| D | J0 J0 J0 J0 J0 J0 J0 J0 | 736,768 | 5 | 2.919324 | 0.003466 | 143.2 |
| G | J0 J0 J0 J0 H H H H | 703,744 | 5 | 2.930954 | 0.001966 | 141.4 |
| C | H H H H H H H H | 670,720 | 5 | 2.935668 | 0.006097 | 145.0 |
| A | AT AT AT AT AT AT AT AT | 670,720 | 5 | 2.992518 | 0.005917 | 151.0 |

Worker training times were measured within the mixed production queue. They include concurrent GPU scheduling and exclude validation and final scoring.

## Paired training contrasts

The effect is baseline CE minus variant CE in nats per target. Positive values favor the variant. Intervals are two-sided 95% paired Student t intervals.

| Baseline → variant | Scope | Parameter change | Pairs | Mean | 95% paired interval | Wins |
|---|---|---:|---:|---:|---:|---:|
| C → D | primary | +66,048 | 5 | 0.016344 | [0.008944, 0.023744] | 5 |
| C → E | primary | +16,512 | 5 | 0.019901 | [0.013344, 0.026459] | 5 |
| E → D | primary | +49,536 | 5 | -0.003557 | [-0.004551, -0.002563] | 0 |
| F → D | primary | +33,024 | 5 | -0.003173 | [-0.004032, -0.002314] | 0 |
| G → F | primary | +0 | 5 | 0.014803 | [0.013254, 0.016352] | 5 |
| A → C | secondary | +0 | 5 | 0.056850 | [0.044983, 0.068718] | 5 |
| A → H | secondary | +0 | 5 | 0.113199 | [0.105931, 0.120466] | 5 |
| A → I | secondary | +0 | 5 | 0.116433 | [0.107829, 0.125037] | 5 |
| C → H | secondary | +0 | 5 | 0.056349 | [0.041826, 0.070871] | 5 |
| C → I | secondary | +0 | 5 | 0.059582 | [0.049763, 0.069402] | 5 |
| H → I | secondary | +0 | 5 | 0.003234 | [-0.006573, 0.013041] | 3 |
| K → J | secondary | +0 | 5 | -0.009197 | [-0.014940, -0.003453] | 0 |
| B → L | secondary | -17,152 | 5 | 0.023206 | [0.016309, 0.030104] | 5 |
| A → L | secondary | +51,456 | 5 | 0.207126 | [0.198587, 0.215666] | 5 |

E and F each improved on D in all five paired seeds by an average of 0.003557 and 0.003173 nats, respectively. For E, the mean signed restriction cost is -0.003557 and the upper interval bound is -0.002563 nats (0.997440× the perplexity of D). E saves 49,536 parameters (6.72%) and F saves 33,024 (4.48%).

At identical parameter counts, the late four gates in F improved on the early four in G by 0.014803 nats [0.013254, 0.016352]. For the recurrent pair, moving the two GRU blocks from early (K) to late (J) changed CE by 0.009197 nats in the unfavorable direction. Among the four 670,720-parameter layouts, I had the lowest mean CE, with substantial uncertainty for its paired difference from H.

Replacing the final two GRU blocks of B with attention (L) improved CE by 0.023206 nats [0.016309, 0.030104] and reduced the parameter count by 17,152.

## Fixed-weight interventions

The cost is modified CE minus intact CE. Both cohorts use five matched seed streams. The table uses fresh layout D. The historical results are available separately in the CSV files.

| Edit | Early two | Late two | Late minus early (95% interval) | Early four | Late four | Late minus early (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| QK off | 0.002468 | 0.063362 | 0.060894 [0.051087, 0.070701] | 0.010491 | 0.116331 | 0.105839 [0.099865, 0.111814] |
| Inner atanh bypass | 0.000037 | 0.001077 | 0.001039 [0.000571, 0.001508] | 0.000293 | 0.001881 | 0.001588 [0.001342, 0.001834] |

Blocks 7–8 held 80.6% of D’s summed mean-square gated-content signal (seed range 71.2%–87.9%). The interventions independently showed stronger dependence on late QK. E increased the effective-content RMS in its two remaining J0 blocks. F retained a late-depth concentration, and G’s strongest gate was at block 4, the last gated block available to it.

The joint QK removal cost minus the sum of individual costs averaged +0.010161 nats for blocks 7–8 and +0.053985 for all eight. The joint effects are nonadditive.

| Variant | QK removed from frozen D | Mean frozen cost | Mean retrained cost vs D |
|---|---|---:|---:|
| E | 1,2,3,4,5,6 | 0.045386 | -0.003557 |
| F | 1,2,3,4 | 0.010491 | -0.003173 |
| G | 5,6,7,8 | 0.116331 | +0.011630 |
| C | 1,2,3,4,5,6,7,8 | 0.142112 | +0.016344 |

Removing the entire relative-position table cost 0.908654 nats. Bypassing the inner atanh in all eight blocks cost 0.002389 nats. Late bypass costs were higher, with much smaller absolute effects than QK removal.

| Retained lag | Relative P cost | Full message cost |
|---:|---:|---:|
| 1 | 0.172128 | 0.341177 |
| 2 | 0.079340 | 0.229939 |
| 4 | 0.025509 | 0.140641 |
| 8 | 0.005410 | 0.070982 |
| 16 | 0.001829 | 0.023652 |
| 32 | 0.000434 | 0.001619 |

Truncating the entire message increased CE more at each tested horizon. Each cutoff limits individual edges. Stacked blocks can still carry information from older tokens.

Fresh D reproduced the historical model state bit-for-bit for 5/5 seeds. The historical cohort serves as a reproducibility check and adds zero independent seed replications.

## Repetition and available history

The full test set has 231,715 targets. The ordinary-token breakdown contains 63,313 seen and 167,434 unseen targets. The remaining 968 targets are EOS (ID 3), which accounts exactly for the historical 968-target gap. Padding contributes zero test targets.

| Contrast | Seen CE gain | Unseen CE gain | Seen weighted gain | Unseen weighted gain | EOS weighted gain |
|---|---:|---:|---:|---:|---:|
| C → E | +0.045318 | +0.012246 | +0.012383 | +0.008849 | -0.001330 |
| C → D | +0.046643 | +0.007315 | +0.012744 | +0.005286 | -0.001686 |

Weighted gains use all test targets as the denominator and add to the primary CE improvement. The C → E and C → D gains were larger on seen targets, with smaller gains on unseen targets. Repetition measures literal token identity.

| Available history in full windows | C → E weighted gain | C → D weighted gain |
|---|---:|---:|
| 1–8 | +0.000311 | -0.000474 |
| 9–16 | +0.002352 | +0.001716 |
| 17–32 | +0.007259 | +0.006692 |
| 33–64 | +0.011309 | +0.010096 |

The fixed-target experiment scores the same 2,048 target positions at all four suffix lengths. The two position protocols matched at length 64 for every run.

| Position protocol | Suffix length | C → E mean CE gain | C → D mean CE gain |
|---|---:|---:|---:|
| reindexed | 8 | +0.003047 | -0.002787 |
| reindexed | 16 | +0.009250 | +0.004871 |
| reindexed | 32 | +0.022243 | +0.018196 |
| reindexed | 64 | +0.018277 | +0.017345 |
| target_at_63 | 8 | +0.002154 | -0.003140 |
| target_at_63 | 16 | +0.008441 | +0.003935 |
| target_at_63 | 32 | +0.022681 | +0.017821 |
| target_at_63 | 64 | +0.018277 | +0.017345 |

## Throughput, evidence, and limitations

The matched pilots measured 591,872 targets/s with 5 jobs and 595,968 with 15 (1.007×). Device-wide peak memory was 4,463 and 13,354 MiB, respectively. This is concurrent workload throughput.

Production took 16.76 minutes and evaluation took 3.22 minutes, for 19.99 minutes in total. Production used 15 simultaneous slots. All 15 slots were occupied for 99.1% of eligible queue time. The audit records occupation from process claims and exits.

The journal showed optimizer progress for 15 distinct runs in a shared 20-second interval in which their first-to-last update times all overlapped. 9/43 aligned 20-second intervals with enough work met the same requirement. Up to 18 distinct jobs advanced in a 20-second interval when refills are counted. The original five-second samples peaked at 14 advancing workers. Validation, refill, and GPU scheduling affect short-interval progress.

The queue recorded 0 failures, retries or concurrency fallbacks.

Five seeds, repeated test-set use, multiple comparisons, and one small corpus limit inference. The intervals are pointwise. Small CE differences alone cannot establish equivalence. The gated-content RMS, frozen sensitivities, and retrained scores answer different questions.

## Recommendations

Use L as the strongest measured layout for test CE in this setup. Within the gated-belief layouts, prioritize E for follow-up because it improved held-out CE over D while reducing parameters. Treat the ordering and repetition findings as hypotheses for an independently held-out corpus and more paired seeds.

## Data and figures

- [concurrency](concurrency.csv)
- [context ablation](context_ablation.csv)
- [curves](curves.csv)
- [exclusions](exclusions.csv)
- [frozen retrained](frozen_retrained.csv)
- [gate channels](gate_channels.csv)
- [gate distribution](gate_distribution.csv)
- [intervention summary](intervention_summary.csv)
- [intervention tokens](intervention_tokens.csv)
- [interventions](interventions.csv)
- [lag profiles](lag_profiles.csv)
- [layer diagnostics](layer_diagnostics.csv)
- [manifest](manifest.csv)
- [paired differences](paired_differences.csv)
- [pilot](pilot.csv)
- [runs](runs.csv)
- [summary](summary.csv)
- [token contrasts](token_contrasts.csv)
- [token diagnostics](token_diagnostics.csv)
- [token strata](token_strata.csv)
- [layout ce](layout_ce.png)
- [validation](validation.png)
- [context reindexed](context_reindexed.png)
- [context target at 63](context_target_at_63.png)
- [token changes](token_changes.png)
- [heldout context changes](heldout_context_changes.png)
- [gate distribution](gate_distribution.png)
- [early late](early_late.png)
- [horizons](horizons.png)
- [frozen retrained](frozen_retrained.png)
- [concurrency](concurrency.png)
- [Audit](audit.json)
