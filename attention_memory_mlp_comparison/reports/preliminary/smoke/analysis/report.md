# Online associative memory under matched parameter budgets

**Smoke test output for pipeline validation. The full sweep is reported separately.**

10 of 10 trajectories completed. The run committed 480 attempts and 22,296 Adam updates in 8.0 seconds of completed scheduler time.

The post-update gate passed on 474 writes and 6 writes exhausted the budget. The primary audit covered 11,760 item predictions and recorded 26 numerical argmax ties and 0 nonfinite errors. See [accounting.json](accounting.json) for any missing attempts and worker errors.

## Primary retention over attempts 33–48

Means and sample SDs use seed-level averages over all late checkpoints. A late endpoint requires a complete trajectory. Checkpoint curves include available committed writes and list their seed counts.

| Rank | Architecture | Seeds | Equivalent keys / 1,000 params | Sample SD | Count M | Adjusted count | Recall | CE (nats) | Coding gain (bits/param) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | MLP1 | 1 | 19.4833 | — | 39.0625 | 38.9667 | 0.9642 | 0.2245 | 0.0744 |
| 2 | RES2 | 1 | 16.9500 | — | 34.3125 | 33.9000 | 0.8528 | 0.4425 | 0.0676 |
| 3 | MLP2 | 1 | 14.7500 | — | 30.1875 | 29.5000 | 0.7538 | 0.7452 | 0.0585 |
| 4 | ATTN | 1 | 11.1165 | — | 23.8750 | 22.7667 | 0.5922 | 1.3535 | 0.0403 |
| 5 | RES4 | 1 | 10.7585 | — | 23.1875 | 22.0333 | 0.5700 | 1.3398 | 0.0409 |
| 6 | RES3 | 1 | 9.6584 | — | 21.4375 | 20.1667 | 0.5309 | 1.4922 | 0.0355 |
| 7 | MLP3 | 1 | 8.7644 | — | 19.6875 | 18.3000 | 0.4889 | 2.0669 | 0.0188 |
| 8 | MLP4 | 1 | 5.8105 | — | 13.6875 | 11.9000 | 0.3421 | 2.7804 | -0.0009 |
| 9 | RES7 | 1 | 3.4567 | — | 9.1875 | 7.1000 | 0.2313 | 4.1383 | -0.0405 |
| 10 | MLP7 | 1 | 0.9250 | — | 4.3125 | 1.9000 | 0.1115 | 6.7898 | -0.1139 |

Late coding-gain ranking, highest first.

MLP1 (0.0744), RES2 (0.0676), MLP2 (0.0585), RES4 (0.0409), ATTN (0.0403), RES3 (0.0355), MLP3 (0.0188), MLP4 (-0.0009), RES7 (-0.0405), MLP7 (-0.1139).

## Final checkpoint at attempt 48

| Architecture | Count M | Adjusted count | Recall | CE (nats) | Equivalent keys / 1,000 params | Bits/param |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP1 | 46.0000 | 45.8667 | 0.9583 | 0.2294 | 22.9333 | 0.0881 |
| RES2 | 38.0000 | 37.3333 | 0.7917 | 0.6556 | 18.6667 | 0.0733 |
| MLP2 | 34.0000 | 33.0667 | 0.7083 | 1.0380 | 16.5333 | 0.0601 |
| ATTN | 25.0000 | 23.4667 | 0.5208 | 1.4168 | 11.4583 | 0.0458 |
| RES4 | 31.0000 | 29.8667 | 0.6458 | 1.1946 | 14.5833 | 0.0534 |
| RES3 | 26.0000 | 24.5333 | 0.5417 | 1.4040 | 11.7497 | 0.0454 |
| MLP3 | 28.0000 | 26.6667 | 0.5833 | 1.5656 | 12.7714 | 0.0400 |
| MLP4 | 19.0000 | 17.0667 | 0.3958 | 2.3675 | 8.3333 | 0.0137 |
| RES7 | 14.0000 | 11.7333 | 0.2917 | 2.7370 | 5.7124 | 0.0012 |
| MLP7 | 5.0000 | 2.1333 | 0.1042 | 5.5950 | 1.0386 | -0.0952 |

## Paired comparisons

The values below are left-architecture minus right-architecture late retention in equivalent keys per 1,000 parameters. Wins, ties and losses count exact seed-level signs. The contrast CSV includes the late coding gain and both final metrics, plus each paired difference.

| Left | Right | Mean difference | Sample SD | Paired seeds | Wins / ties / losses |
| --- | --- | ---: | ---: | ---: | ---: |
| MLP1 | ATTN | 8.3668 | — | 1 | 1 / 0 / 0 |
| MLP2 | ATTN | 3.6335 | — | 1 | 1 / 0 / 0 |
| RES2 | ATTN | 5.8335 | — | 1 | 1 / 0 / 0 |
| MLP3 | ATTN | -2.3522 | — | 1 | 0 / 0 / 1 |
| RES3 | ATTN | -1.4582 | — | 1 | 0 / 0 / 1 |
| MLP4 | ATTN | -5.3060 | — | 1 | 0 / 0 / 1 |
| RES4 | ATTN | -0.3581 | — | 1 | 0 / 0 / 1 |
| MLP7 | ATTN | -10.1915 | — | 1 | 0 / 0 / 1 |
| RES7 | ATTN | -7.6599 | — | 1 | 0 / 0 / 1 |
| RES2 | MLP2 | 2.2000 | — | 1 | 1 / 0 / 0 |
| RES3 | MLP3 | 0.8940 | — | 1 | 1 / 0 / 0 |
| RES4 | MLP4 | 4.9479 | — | 1 | 1 / 0 / 0 |
| RES7 | MLP7 | 2.5316 | — | 1 | 1 / 0 / 0 |
| MLP2 | MLP1 | -4.7333 | — | 1 | 0 / 0 / 1 |
| MLP3 | MLP2 | -5.9856 | — | 1 | 0 / 0 / 1 |
| MLP4 | MLP3 | -2.9538 | — | 1 | 0 / 0 / 1 |
| MLP7 | MLP4 | -4.8855 | — | 1 | 0 / 0 / 1 |
| RES3 | RES2 | -7.2916 | — | 1 | 0 / 0 / 1 |
| RES4 | RES3 | 1.1001 | — | 1 | 1 / 0 / 0 |
| RES7 | RES4 | -7.3018 | — | 1 | 0 / 0 / 1 |

Higher mean paired retention occurred in 4 of 4 residual comparisons (RES2, RES3, RES4, RES7).

3 of 9 MLP variants had higher mean paired retention than causal attention (MLP1, MLP2, RES2).

Full-visibility evaluation used the causal-trained attention weights. MLP full-visibility values equal their primary values. Attention scored 8.3171 equivalent keys per 1,000 parameters (rank 7) and 0.0183 bits per parameter (rank 7).

## Writing cost and late-interval behavior

| Architecture | Attempts | Gate failures | Gate success | Mean updates | C100 by seed | C95 by seed | Candidate plateaus M / adjusted M | Wrong prediction confidence |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| ATTN | 48 | 0 | 100.00% | 31.31 | 3 | 3 | 0/1 and 0/1 | 0.7188 |
| MLP1 | 48 | 0 | 100.00% | 27.04 | 22 | 37 | 0/1 and 0/1 | 0.3530 |
| MLP2 | 48 | 0 | 100.00% | 32.29 | 15 | 15 | 1/1 and 1/1 | 0.6399 |
| MLP3 | 48 | 0 | 100.00% | 43.08 | 12 | 12 | 0/1 and 1/1 | 0.6517 |
| MLP4 | 48 | 2 | 95.83% | 62.27 | 6 | 6 | 1/1 and 1/1 | 0.6003 |
| MLP7 | 48 | 2 | 95.83% | 76.62 | 1 | 1 | 0/1 and 0/1 | 0.6518 |
| RES2 | 48 | 0 | 100.00% | 31.85 | 20 | 24 | 0/1 and 0/1 | 0.4929 |
| RES3 | 48 | 0 | 100.00% | 34.67 | 9 | 9 | 0/1 and 0/1 | 0.6179 |
| RES4 | 48 | 0 | 100.00% | 41.17 | 10 | 10 | 0/1 and 0/1 | 0.6198 |
| RES7 | 48 | 2 | 95.83% | 84.19 | 4 | 4 | 0/1 and 0/1 | 0.5613 |

MLP1 used the fewest updates per attempt (27.04) and RES7 the most (84.19).

A plus sign marks right censoring. Candidate plateau counts use the prespecified tolerance on the means for 33–40 and 41–48. Values and seed-level initial logit and hidden norms are available in [seed_endpoints.csv](seed_endpoints.csv) and [initial_diagnostics.json](initial_diagnostics.json). Wrong prediction confidence is the mean predicted-class probability on misclassified key exposures in the late interval, averaged across seeds.

## Figures

- [Correctly recalled items](m_curves.png)
- [Chance-adjusted recall count](m_adj_curves.png)
- [Recall among all attempted keys](recall_curves.png)
- [Parameter-normalized recall](eta_m_curves.png)
- [Coding gain relative to uniform prediction](eta_ce_curves.png)
- [Matched primary retention in equivalent keys per 1,000 parameters](matched_pairs.png)
- [Primary endpoint with individual paired seeds](tail_by_seed.png)
- [Mean optimizer cost and gate success by architecture](write_cost.png)
- [Age-binned recall, with denominators in age_summary.csv](recall_by_age.png)

Curves are unsmoothed. Recall by age bins use inclusive lower bounds and exclusive upper bounds. Each seed's denominator counts all item-checkpoint exposures in the bin. The curve gives equal weight to each available seed. Bin counts are in [age_summary.csv](age_summary.csv).

## Interpretation

Each architecture was evaluated for online retention of independent random associations. Attention received the available key prefix as features. An MLP received the query key alone. Gate success and update counts measure new-item fitting, while the recall curves measure retention of all attempted items. Coding gain also depends on probability calibration and can be negative when recall exceeds chance.

The comparisons use one Adam configuration, one ReLU activation for MLPs, variance-scaled residual blocks and architecture-specific initialization. Width and depth co-vary at this parameter budget. The seed count and multiple descriptive contrasts limit generalization. Plateau counts describe the measured interval. The results apply to this finite online protocol and these random labels.
