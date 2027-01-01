# Final measured report

The RTX 5090 sweep evaluated 38,400 of 38,400 planned keys through horizon 512, using 1,128,999 Adam updates on evaluated attempts. 75 of 75 trajectories reached the horizon. 0 ended in a numerical error and 0 are unfinished.

Each seed used the same ordered keys and labels across architectures. Both visibility modes read the same checkpoints. The tables weight seeds equally and report sample standard deviations.

## Recall and coding gain over attempts 385–512

A3 had the largest observed mean Causal coding gain (-0.28937 bits per parameter). A3 had the largest observed mean Causal adjusted recall (27.119 items per 1,000 parameters).

| Architecture | Paired seeds | Causal coding gain, mean ± SD | Causal adjusted recall, mean ± SD | Causal Fano estimate | Full coding gain |
|---|---:|---:|---:|---:|---:|
| A3 | 5 | -0.28937 ± 0.05459 | 27.119 ± 4.0195 | 0.02768 | -0.28486 |
| D3 | 5 | -0.2989 ± 0.056259 | 26.123 ± 3.0981 | 0.024895 | -0.30941 |
| A2 | 5 | -0.3402 ± 0.025192 | 24.671 ± 1.8644 | 0.022365 | -0.34573 |
| A1 | 5 | -0.37011 ± 0.045915 | 26.075 ± 3.6876 | 0.023754 | -0.39516 |
| C1 | 5 | -0.41021 ± 0.028746 | 18.519 ± 1.6644 | 0.01362 | -0.42141 |
| D4 | 5 | -0.4379 ± 0.034677 | 22.34 ± 2.5737 | 0.018705 | -0.31516 |
| C4 | 5 | -0.44195 ± 0.044481 | 15.297 ± 1.7482 | 0.0097881 | -0.51374 |
| C3 | 5 | -0.45713 ± 0.048132 | 12.418 ± 2.0278 | 0.0071557 | -0.47262 |
| C2 | 5 | -0.45765 ± 0.059934 | 16.865 ± 2.1556 | 0.011638 | -0.46949 |
| B4 | 5 | -0.46169 ± 0.041833 | 21.379 ± 1.9054 | 0.016834 | -0.52167 |
| B2 | 5 | -0.47764 ± 0.033864 | 21.049 ± 3.6122 | 0.016429 | -0.49878 |
| D2 | 5 | -0.51803 ± 0.058411 | 19.175 ± 3.4083 | 0.014395 | -0.35268 |
| B1 | 5 | -0.56526 ± 0.057959 | 16.452 ± 2.2654 | 0.010613 | -0.57164 |
| D1 | 5 | -0.63316 ± 0.066732 | 5.0252 ± 1.3618 | 0.0014876 | -0.40193 |
| B3 | 5 | -0.63838 ± 0.020937 | 12.082 ± 2.5311 | 0.0062566 | -0.67903 |

Against the next-highest mean, D3, A3 led on 2 of 5 shared seeds (mean paired difference 0.0095362 bits per parameter).
The paired seeds give mixed evidence about the top ranking.

## Matched-budget comparisons

| Causal contrast | Seed pairs | Mean coding-gain difference | Sample SD | Mean adjusted-recall difference |
|---|---:|---:|---:|---:|
| D1 - D3 | 5 | -0.33425 | 0.097486 | -21.098 |
| B3 - A1 | 5 | -0.26826 | 0.062483 | -13.993 |
| B1 - A1 | 5 | -0.19514 | 0.036324 | -9.6232 |
| C3 - A3 | 5 | -0.16777 | 0.035403 | -14.701 |
| C2 - A2 | 5 | -0.11746 | 0.061431 | -7.8056 |
| B2 - A1 | 5 | -0.10752 | 0.043839 | -5.026 |
| C4 - A2 | 5 | -0.10175 | 0.048353 | -9.3735 |
| B4 - A1 | 5 | -0.091575 | 0.072521 | -4.6965 |
| D2 - D4 | 5 | -0.080133 | 0.079488 | -3.1651 |
| C1 - A2 | 5 | -0.070009 | 0.050153 | -6.152 |

Checkpoint 512 results, Full comparisons, and separately labeled unequal-budget D-versus-A comparisons are in [contrasts.csv](contrasts.csv).

## Write costs and plateaus

| Architecture | Seeds | Mean gate success | Mean updates per write | Mean of per-seed P95 updates | Mean evaluation share | Causal plateau candidates M / adjusted M |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 5 | 1 | 28.082 | 51.89 | 0.2413 | 0 / 3 (5 tail seeds) |
| A2 | 5 | 1 | 27.767 | 50.89 | 0.24223 | 2 / 2 (5 tail seeds) |
| A3 | 5 | 1 | 27.084 | 49.38 | 0.24346 | 3 / 2 (5 tail seeds) |
| B1 | 5 | 0.99883 | 34.438 | 70.05 | 0.20587 | 0 / 1 (5 tail seeds) |
| B2 | 5 | 1 | 32.169 | 65.27 | 0.21531 | 0 / 1 (5 tail seeds) |
| B3 | 5 | 0.99609 | 39.479 | 85.57 | 0.17846 | 0 / 1 (5 tail seeds) |
| B4 | 5 | 1 | 28.797 | 50.58 | 0.23455 | 1 / 2 (5 tail seeds) |
| C1 | 5 | 1 | 28.356 | 52.67 | 0.23187 | 2 / 3 (5 tail seeds) |
| C2 | 5 | 1 | 28.275 | 52.29 | 0.22217 | 2 / 2 (5 tail seeds) |
| C3 | 5 | 1 | 28.702 | 54.96 | 0.21884 | 3 / 0 (5 tail seeds) |
| C4 | 5 | 1 | 29.267 | 54 | 0.21302 | 1 / 0 (5 tail seeds) |
| D1 | 5 | 1 | 29.771 | 55.09 | 0.20993 | 1 / 2 (5 tail seeds) |
| D2 | 5 | 1 | 25.533 | 48.49 | 0.25307 | 1 / 2 (5 tail seeds) |
| D3 | 5 | 1 | 27.555 | 52.58 | 0.22817 | 1 / 2 (5 tail seeds) |
| D4 | 5 | 1 | 25.74 | 49.69 | 0.24088 | 3 / 0 (5 tail seeds) |

The evaluated prefix records include 38,387 successful writes, 13 exhausted writes and 0 provably immobile writes. The tail test identifies candidate plateaus and leaves other tails unresolved. Timing covers synchronized training and evaluation. Scheduler logs include process and checkpoint overhead.

## Interpretation

Uncalibrated coding gain measures empirical savings relative to uniform predictions. Its expectation under the random-label protocol is a decoder-based information lower bound. The Fano quantity is a finite-sample plug-in estimate. The finite label budget is 4N/P bits per parameter. Adjusted recall counts chance-adjusted correct items per 1,000 parameters. These are measurements of this write protocol and decoder. The score-scale and entropy plots describe the measured attention distributions. A causal explanation for differences between architectures would require further work.

The [per-seed tables](per_seed.csv) retain censored capacity crossings and unresolved plateau states. The [visibility differences](visibility_differences.csv) use Full minus Causal at each shared checkpoint.

<!-- recall-plots:start -->
## Recall figures

The four-panel figures show individual seeds as faint lines and five-seed means as thick lines. A1 (Standard) is the common reference. The overall figures show the means for all 15 architectures. Each metric uses the same axis limits across panels and visibility modes.

The age figures include all attempted items. Age 0 is the item's original write checkpoint. The [recall summary CSV](recall_summary.csv) contains seed counts, means, and sample standard deviations by attempted key or age. For age, it also counts the contributing items across seeds.

| Metric | Causal panels | Causal overall | Full panels | Full overall |
|---|---|---|---|---|
| Raw recall | [Panels PNG](recall_figures/causal_raw_recall_panels.png) | [Overall PNG](recall_figures/causal_raw_recall_overall.png) | [Panels PNG](recall_figures/full_raw_recall_panels.png) | [Overall PNG](recall_figures/full_raw_recall_overall.png) |
| Chance-adjusted recall | [Panels PNG](recall_figures/causal_adjusted_recall_panels.png) | [Overall PNG](recall_figures/causal_adjusted_recall_overall.png) | [Panels PNG](recall_figures/full_adjusted_recall_panels.png) | [Overall PNG](recall_figures/full_adjusted_recall_overall.png) |
| Chance-adjusted recall per 1,000 parameters | [Panels PNG](recall_figures/causal_adjusted_recall_per_1000_panels.png) | [Overall PNG](recall_figures/causal_adjusted_recall_per_1000_overall.png) | [Panels PNG](recall_figures/full_adjusted_recall_per_1000_panels.png) | [Overall PNG](recall_figures/full_adjusted_recall_per_1000_overall.png) |
| Cross-entropy coding gain | [Panels PNG](recall_figures/causal_ce_coding_gain_panels.png) | [Overall PNG](recall_figures/causal_ce_coding_gain_overall.png) | [Panels PNG](recall_figures/full_ce_coding_gain_panels.png) | [Overall PNG](recall_figures/full_ce_coding_gain_overall.png) |
| Recall by memory age | [Panels PNG](recall_figures/causal_recall_by_age_panels.png) | [Overall PNG](recall_figures/causal_recall_by_age_overall.png) | [Panels PNG](recall_figures/full_recall_by_age_panels.png) | [Overall PNG](recall_figures/full_recall_by_age_overall.png) |
<!-- recall-plots:end -->
