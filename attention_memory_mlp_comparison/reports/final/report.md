# Online associative memory under matched parameter budgets

50 of 50 trajectories completed. The run committed 25,600 attempts and 2,412,236 Adam updates in 659.5 seconds of completed scheduler time.

The post-update gate passed on 23,002 writes and 2,598 writes exhausted the budget. The primary audit covered 6,566,400 item predictions and recorded 613,227 numerical argmax ties and 0 nonfinite errors. See [accounting.json](accounting.json) for any missing attempts and worker errors.

## Primary retention over attempts 385–512

Means and sample SDs use seed-level averages over all late checkpoints. A late endpoint requires a complete trajectory. Checkpoint curves include available committed writes and list their seed counts.

| Rank | Architecture | Seeds | Equivalent keys / 1,000 params | Sample SD | Count M | Adjusted count | Recall | CE (nats) | Coding gain (bits/param) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | MLP1 | 5 | 63.1750 | 4.8733 | 146.4844 | 126.3500 | 0.3284 | 3.1273 | -0.1196 |
| 2 | RES2 | 5 | 29.6442 | 3.4234 | 83.6141 | 59.2883 | 0.1878 | 4.1383 | -0.4461 |
| 3 | MLP2 | 5 | 26.4300 | 2.8280 | 77.5875 | 52.8600 | 0.1741 | 4.1998 | -0.4703 |
| 4 | ATTN | 5 | 24.0072 | 3.0725 | 74.1250 | 49.1667 | 0.1659 | 3.9585 | -0.3764 |
| 5 | RES4 | 5 | 17.6904 | 2.4308 | 61.9969 | 36.2300 | 0.1391 | 5.1527 | -0.7555 |
| 6 | RES3 | 5 | 17.6724 | 4.1175 | 62.6250 | 36.9000 | 0.1411 | 4.5632 | -0.5582 |
| 7 | MLP3 | 5 | 14.3806 | 5.0234 | 56.1812 | 30.0267 | 0.1260 | 4.2693 | -0.4618 |
| 8 | MLP4 | 5 | 8.8224 | 3.2319 | 44.9703 | 18.0683 | 0.1006 | 5.1338 | -0.7494 |
| 9 | RES7 | 5 | 5.7498 | 4.1171 | 39.1031 | 11.8100 | 0.0876 | 5.7220 | -0.9311 |
| 10 | MLP7 | 5 | 2.9341 | 0.5115 | 33.6812 | 6.0267 | 0.0751 | 4.8670 | -0.6517 |

Late coding-gain ranking, highest first.

MLP1 (-0.1196), ATTN (-0.3764), RES2 (-0.4461), MLP3 (-0.4618), MLP2 (-0.4703), RES3 (-0.5582), MLP7 (-0.6517), MLP4 (-0.7494), RES4 (-0.7555), RES7 (-0.9311).

## Final checkpoint at attempt 512

| Architecture | Count M | Adjusted count | Recall | CE (nats) | Equivalent keys / 1,000 params | Bits/param |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP1 | 147.8000 | 123.5200 | 0.2887 | 3.4229 | 61.7600 | -0.2402 |
| RES2 | 82.4000 | 53.7600 | 0.1609 | 4.2579 | 26.8800 | -0.5486 |
| MLP2 | 81.8000 | 53.1200 | 0.1598 | 4.5417 | 26.5600 | -0.6534 |
| ATTN | 77.4000 | 48.4267 | 0.1512 | 4.0493 | 23.6458 | -0.4605 |
| RES4 | 65.0000 | 35.2000 | 0.1270 | 5.6291 | 17.1875 | -1.0303 |
| RES3 | 61.4000 | 31.3600 | 0.1199 | 4.7481 | 15.0192 | -0.6989 |
| MLP3 | 58.2000 | 27.9467 | 0.1137 | 4.1472 | 13.3844 | -0.4863 |
| MLP4 | 48.2000 | 17.2800 | 0.0941 | 5.1705 | 8.4375 | -0.8648 |
| RES7 | 45.0000 | 13.8667 | 0.0879 | 4.0941 | 6.7511 | -0.4752 |
| MLP7 | 37.4000 | 5.7600 | 0.0730 | 4.7086 | 2.8043 | -0.6962 |

## Paired comparisons

The values below are left-architecture minus right-architecture late retention in equivalent keys per 1,000 parameters. Wins, ties and losses count exact seed-level signs. The contrast CSV includes the late coding gain and both final metrics, plus each paired difference.

| Left | Right | Mean difference | Sample SD | Paired seeds | Wins / ties / losses |
| --- | --- | ---: | ---: | ---: | ---: |
| MLP1 | ATTN | 39.1678 | 6.0371 | 5 | 5 / 0 / 0 |
| MLP2 | ATTN | 2.4228 | 4.5924 | 5 | 3 / 0 / 2 |
| RES2 | ATTN | 5.6370 | 3.5869 | 5 | 5 / 0 / 0 |
| MLP3 | ATTN | -9.6266 | 3.9229 | 5 | 0 / 0 / 5 |
| RES3 | ATTN | -6.3347 | 6.3771 | 5 | 1 / 0 / 4 |
| MLP4 | ATTN | -15.1847 | 5.4017 | 5 | 0 / 0 / 5 |
| RES4 | ATTN | -6.3167 | 1.4240 | 5 | 0 / 0 / 5 |
| MLP7 | ATTN | -21.0730 | 2.8740 | 5 | 0 / 0 / 5 |
| RES7 | ATTN | -18.2574 | 5.0927 | 5 | 0 / 0 / 5 |
| RES2 | MLP2 | 3.2142 | 4.3080 | 5 | 4 / 0 / 1 |
| RES3 | MLP3 | 3.2918 | 5.5004 | 5 | 3 / 0 / 2 |
| RES4 | MLP4 | 8.8680 | 4.4942 | 5 | 5 / 0 / 0 |
| RES7 | MLP7 | 2.8156 | 4.3157 | 5 | 3 / 0 / 2 |
| MLP2 | MLP1 | -36.7450 | 4.5397 | 5 | 0 / 0 / 5 |
| MLP3 | MLP2 | -12.0494 | 4.6131 | 5 | 0 / 0 / 5 |
| MLP4 | MLP3 | -5.5582 | 6.1572 | 5 | 1 / 0 / 4 |
| MLP7 | MLP4 | -5.8883 | 3.6808 | 5 | 0 / 0 / 5 |
| RES3 | RES2 | -11.9718 | 6.0552 | 5 | 0 / 0 / 5 |
| RES4 | RES3 | 0.0180 | 5.9317 | 5 | 3 / 0 / 2 |
| RES7 | RES4 | -11.9407 | 4.9510 | 5 | 0 / 0 / 5 |

Higher mean paired retention occurred in 4 of 4 residual comparisons (RES2, RES3, RES4, RES7).

3 of 9 MLP variants had higher mean paired retention than causal attention (MLP1, MLP2, RES2).

Full-visibility evaluation used the causal-trained attention weights. MLP full-visibility values equal their primary values. Attention scored 21.0368 equivalent keys per 1,000 parameters (rank 4) and -0.4116 bits per parameter (rank 2).

## Writing cost and late-interval behavior

| Architecture | Attempts | Gate failures | Gate success | Mean updates | C100 by seed | C95 by seed | Candidate plateaus M / adjusted M | Wrong prediction confidence |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| ATTN | 2560 | 0 | 100.00% | 28.37 | 3, 3, 3, 2, 2 | 3, 3, 3, 2, 2 | 3/5 and 2/5 | 0.5969 |
| MLP1 | 2560 | 0 | 100.00% | 24.28 | 22, 28, 31, 27, 23 | 37, 36, 38, 32, 42 | 4/5 and 4/5 | 0.5732 |
| MLP2 | 2560 | 107 | 95.82% | 61.36 | 15, 14, 14, 10, 7 | 15, 14, 14, 10, 7 | 2/5 and 1/5 | 0.4959 |
| MLP3 | 2560 | 331 | 87.07% | 102.77 | 12, 5, 12, 8, 5 | 12, 5, 12, 8, 5 | 2/5 and 3/5 | 0.3915 |
| MLP4 | 2560 | 300 | 88.28% | 104.72 | 6, 7, 3, 5, 2 | 6, 7, 3, 5, 2 | 1/5 and 2/5 | 0.4336 |
| MLP7 | 2560 | 696 | 72.81% | 189.99 | 1, 0, 2, 3, 2 | 1, 0, 2, 3, 2 | 0/5 and 3/5 | 0.2769 |
| RES2 | 2560 | 86 | 96.64% | 59.02 | 20, 15, 12, 18, 18 | 24, 15, 12, 18, 18 | 4/5 and 1/5 | 0.5210 |
| RES3 | 2560 | 169 | 93.40% | 79.53 | 9, 8, 13, 7, 8 | 9, 8, 13, 7, 8 | 1/5 and 1/5 | 0.4690 |
| RES4 | 2560 | 106 | 95.86% | 75.91 | 10, 6, 7, 7, 5 | 10, 6, 7, 7, 5 | 3/5 and 1/5 | 0.5038 |
| RES7 | 2560 | 803 | 68.63% | 216.32 | 4, 3, 1, 6, 4 | 4, 3, 1, 6, 4 | 3/5 and 2/5 | 0.2968 |

MLP1 used the fewest updates per attempt (24.28) and RES7 the most (216.32).

A plus sign marks right censoring. Candidate plateau counts use the prespecified tolerance on the means for 385–448 and 449–512. Values and seed-level initial logit and hidden norms are available in [seed_endpoints.csv](seed_endpoints.csv) and [initial_diagnostics.json](initial_diagnostics.json). Wrong prediction confidence is the mean predicted-class probability on misclassified key exposures in the late interval, averaged across seeds.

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

MLP1 averaged 63.17 equivalent keys per 1,000 parameters. Causal attention averaged 24.01. Their gate success rates were 100.00% and 100.00%, and they averaged 24.28 and 28.37 updates per write. MLP1 led on 5 of 5 paired seeds, with every attempted write reaching the gate in both models.

Causal attention ranked 4 on adjusted retention and 2 on coding gain. Residual variants improved mean coding gain in 1 of the four matched comparisons. All architectures had negative late coding gain. Over these checkpoints the assigned probabilities incurred a higher average log loss than a uniform 16-class predictor.

Primary evaluation recorded exact ties in the maximum logit for MLP7 (215,477), RES7 (179,323), MLP4 (87,804), MLP3 (81,204), RES3 (24,651), RES4 (12,217), MLP2 (8,114), RES2 (4,437). These are item-checkpoint exposures. Every architecture uses the lowest class index on a tie. The counts help contextualize near-chance recall.

Mean correct-item counts at selected early and middle checkpoints.

| Architecture | Write 32 | Write 128 | Write 256 |
| --- | ---: | ---: | ---: |
| ATTN | 17.2 | 40.0 | 54.6 |
| MLP1 | 31.2 | 92.8 | 122.4 |
| MLP2 | 27.4 | 59.4 | 72.8 |
| MLP3 | 19.6 | 40.4 | 46.2 |
| MLP4 | 12.0 | 28.4 | 34.2 |
| MLP7 | 7.8 | 12.8 | 26.0 |
| RES2 | 28.2 | 66.2 | 77.8 |
| RES3 | 22.4 | 48.4 | 58.6 |
| RES4 | 19.6 | 39.2 | 47.0 |
| RES7 | 10.6 | 21.2 | 32.8 |

The comparisons use one Adam configuration, one ReLU activation for MLPs, variance-scaled residual blocks and architecture-specific initialization. Width and depth co-vary at this parameter budget. The seed count and multiple descriptive contrasts limit generalization. Plateau counts describe the measured interval. The results apply to this finite online protocol and these random labels.
