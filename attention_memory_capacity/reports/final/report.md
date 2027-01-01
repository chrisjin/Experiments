# Online memory capacity of one attention head

Stopped MPS sweep at requested horizon 512. Across 210 planned trajectories, 150 reached the horizon, 34 had a proved write failure, 0 ended with a numerical error, and 26 were unfinished when the scheduler stopped. The results include 76,815 successful writes.

Pending writes were checkpointed. Any capacity threshold still unobserved at the stop is reported as a right-censored lower bound.

## Current correct recall (`M(N)`)

`M(N)` counts correct predictions among the first N items at checkpoint N. The [run status table](status.csv) gives the latest checkpoint and both counts for every run. Use the [per-checkpoint recall table](recall.csv) to compare counts at the same N.

Latest checkpoints for the pilot conditions at width 16 and seed 0.

| Attention | Successful writes (N) | Causal correct | Full correct |
|---|---:|---:|---:|
| Softmax | 512 | 114 | 108 |
| Linear | 512 | 59 | 60 |
| ReLU | 0 | — | — |
| Normalized ReLU | 1 | 1 | 1 |
| Sigmoid | 512 | 70 | 63 |
| Normalized Sigmoid | 512 | 97 | 96 |
| Leaky ReLU | 512 | 78 | 77 |

## Capacity by attention function and width

Each entry gives the median exact causal C₁₀₀ and its exact-seed count. Censored observations contribute lower bounds in the per-seed table.

| Attention | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| Softmax | 6 (5/5) | 6 (5/5) | 11 (5/5) | 9 (5/5) | 9 (5/5) | 6 (5/5) |
| Linear | 7 (5/5) | 6 (5/5) | 9 (5/5) | 12 (5/5) | 13 (5/5) | 12 (5/5) |
| ReLU | 0 (4/5) | 0 (4/5) | 0 (4/5) | 0 (2/5) | 0 (2/5) | 0 (1/5) |
| Normalized ReLU | 0 (4/5) | 0 (4/5) | 0 (4/5) | 0 (2/5) | 1 (4/5) | 0 (1/5) |
| Sigmoid | 4 (5/5) | 2 (5/5) | 8 (5/5) | 3 (5/5) | 6 (5/5) | 2 (3/5) |
| Normalized Sigmoid | 5 (5/5) | 7 (5/5) | 10 (5/5) | 7 (5/5) | 10 (5/5) | 6 (5/5) |
| Leaky ReLU | 2 (5/5) | 2 (5/5) | 2 (5/5) | 3 (5/5) | 2 (5/5) | 2 (5/5) |

Exact causal C₉₅ was available for 184/210 planned runs. The per-seed capacity tables distinguish recall crossings, write failures and lower bounds.

## Writing and visibility

ReLU had 17/30 proved failures among planned pairs and 0 reached the horizon. All observed failures occurred at write 1.
Leaky ReLU had 0/30 proved failures among planned pairs and 30 reached the horizon.
Failure had been observed on just the ReLU side in 17 pairs and on just the Leaky ReLU side in 0 pairs.
At the latest shared checkpoint (N = 512), full minus causal recall ranged from -1.7 to +0.6 percentage points across 31 contributing width and function combinations.

## Sustained recall (`M_steady`)

The tail mean uses checkpoints 385–512. The two half means use 385–448 and 449–512. The tail mean qualifies as `M_steady` when the half means differ by at most the larger of one item and 5% of the tail mean.

The plateau rule passed for 89/300 eligible run and mode observations. The chance-adjusted curve passed for 24 of those 89. Tail and half means below weight every horizon-reaching seed equally. `M_steady` averages the seeds that passed the plateau rule.

| Mode | Attention | Width | Eligible seeds | Tail mean | First 64 | Last 64 | `M_steady` | Passed | Unresolved | Adjusted passed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Causal | Leaky ReLU | 4 | 5 | 37.08 | 34.91 | 39.24 | 38.42 | 1 | 4 | 2 |
| Causal | Leaky ReLU | 8 | 5 | 46.97 | 46.13 | 47.81 | 49.26 | 2 | 3 | 0 |
| Causal | Leaky ReLU | 16 | 5 | 60.83 | 59.83 | 61.83 | 60.12 | 4 | 1 | 3 |
| Causal | Leaky ReLU | 32 | 5 | 72.98 | 71.41 | 74.55 | 70.73 | 2 | 3 | 2 |
| Causal | Leaky ReLU | 64 | 5 | 77.51 | 77.51 | 77.52 | 77.29 | 2 | 3 | 2 |
| Causal | Leaky ReLU | 128 | 5 | 81.39 | 79.67 | 83.11 | 83.04 | 3 | 2 | 2 |
| Causal | Linear | 4 | 5 | 34.30 | 31.84 | 36.75 | 34.55 | 1 | 4 | 0 |
| Causal | Linear | 8 | 5 | 43.07 | 41.25 | 44.90 | 42.73 | 2 | 3 | 1 |
| Causal | Linear | 16 | 5 | 56.79 | 56.72 | 56.87 | 56.79 | 5 | 0 | 0 |
| Causal | Linear | 32 | 5 | 64.05 | 61.60 | 66.49 | 66.82 | 2 | 3 | 0 |
| Causal | Linear | 64 | 5 | 71.21 | 70.51 | 71.92 | — | 0 | 5 | 2 |
| Causal | Linear | 128 | 5 | 74.82 | 72.93 | 76.71 | 76.06 | 1 | 4 | 0 |
| Causal | Normalized ReLU | 64 | 2 | 77.43 | 75.10 | 79.77 | — | 0 | 2 | 2 |
| Causal | Normalized Sigmoid | 4 | 5 | 44.56 | 42.39 | 46.73 | 42.31 | 1 | 4 | 3 |
| Causal | Normalized Sigmoid | 8 | 5 | 67.75 | 66.46 | 69.03 | — | 0 | 5 | 2 |
| Causal | Normalized Sigmoid | 16 | 5 | 78.43 | 75.10 | 81.76 | 76.85 | 1 | 4 | 3 |
| Causal | Normalized Sigmoid | 32 | 5 | 81.95 | 77.81 | 86.08 | 85.18 | 1 | 4 | 0 |
| Causal | Normalized Sigmoid | 64 | 5 | 84.93 | 81.08 | 88.79 | 94.38 | 1 | 4 | 1 |
| Causal | Normalized Sigmoid | 128 | 5 | 86.23 | 81.63 | 90.84 | — | 0 | 5 | 1 |
| Causal | Sigmoid | 4 | 5 | 41.61 | 39.60 | 43.61 | 41.32 | 1 | 4 | 3 |
| Causal | Sigmoid | 8 | 5 | 51.98 | 50.28 | 53.68 | 49.88 | 1 | 4 | 3 |
| Causal | Sigmoid | 16 | 5 | 61.46 | 59.66 | 63.27 | 60.47 | 2 | 3 | 0 |
| Causal | Sigmoid | 32 | 5 | 72.40 | 69.22 | 75.58 | — | 0 | 5 | 1 |
| Causal | Sigmoid | 64 | 5 | 75.96 | 74.33 | 77.59 | 76.71 | 2 | 3 | 3 |
| Causal | Sigmoid | 128 | 3 | 78.89 | 76.70 | 81.08 | — | 0 | 3 | 0 |
| Causal | Softmax | 4 | 5 | 54.84 | 51.38 | 58.31 | 51.06 | 1 | 4 | 0 |
| Causal | Softmax | 8 | 5 | 76.78 | 73.95 | 79.61 | 65.15 | 1 | 4 | 1 |
| Causal | Softmax | 16 | 5 | 95.40 | 91.88 | 98.92 | 99.09 | 2 | 3 | 0 |
| Causal | Softmax | 32 | 5 | 106.95 | 102.29 | 111.61 | 106.15 | 1 | 4 | 1 |
| Causal | Softmax | 64 | 5 | 116.03 | 112.85 | 119.21 | 107.78 | 1 | 4 | 2 |
| Causal | Softmax | 128 | 5 | 114.16 | 111.22 | 117.10 | 112.39 | 3 | 2 | 4 |
| Full | Leaky ReLU | 4 | 5 | 36.28 | 33.92 | 38.64 | 36.60 | 1 | 4 | 2 |
| Full | Leaky ReLU | 8 | 5 | 43.83 | 43.07 | 44.60 | 43.20 | 2 | 3 | 0 |
| Full | Leaky ReLU | 16 | 5 | 57.26 | 55.89 | 58.63 | 57.53 | 3 | 2 | 1 |
| Full | Leaky ReLU | 32 | 5 | 67.96 | 65.29 | 70.63 | 65.87 | 2 | 3 | 1 |
| Full | Leaky ReLU | 64 | 5 | 73.83 | 72.31 | 75.36 | 74.31 | 3 | 2 | 2 |
| Full | Leaky ReLU | 128 | 5 | 77.04 | 74.44 | 79.64 | 77.43 | 1 | 4 | 3 |
| Full | Linear | 4 | 5 | 34.06 | 31.11 | 37.01 | — | 0 | 5 | 2 |
| Full | Linear | 8 | 5 | 42.26 | 40.37 | 44.14 | 41.84 | 1 | 4 | 3 |
| Full | Linear | 16 | 5 | 54.92 | 54.59 | 55.26 | 55.35 | 4 | 1 | 1 |
| Full | Linear | 32 | 5 | 63.07 | 60.27 | 65.88 | 65.05 | 2 | 3 | 1 |
| Full | Linear | 64 | 5 | 68.20 | 66.91 | 69.48 | 62.90 | 1 | 4 | 1 |
| Full | Linear | 128 | 5 | 73.25 | 70.52 | 75.97 | 74.49 | 1 | 4 | 1 |
| Full | Normalized ReLU | 64 | 2 | 74.02 | 69.80 | 78.24 | — | 0 | 2 | 0 |
| Full | Normalized Sigmoid | 4 | 5 | 42.57 | 40.50 | 44.63 | 39.77 | 1 | 4 | 1 |
| Full | Normalized Sigmoid | 8 | 5 | 63.46 | 62.95 | 63.97 | 66.61 | 1 | 4 | 2 |
| Full | Normalized Sigmoid | 16 | 5 | 75.09 | 71.40 | 78.78 | 73.83 | 1 | 4 | 0 |
| Full | Normalized Sigmoid | 32 | 5 | 77.48 | 74.27 | 80.69 | 76.78 | 2 | 3 | 2 |
| Full | Normalized Sigmoid | 64 | 5 | 80.45 | 76.22 | 84.68 | 89.40 | 1 | 4 | 0 |
| Full | Normalized Sigmoid | 128 | 5 | 81.75 | 77.53 | 85.97 | — | 0 | 5 | 0 |
| Full | Sigmoid | 4 | 5 | 37.05 | 35.84 | 38.25 | 37.52 | 3 | 2 | 0 |
| Full | Sigmoid | 8 | 5 | 46.21 | 43.62 | 48.80 | 46.64 | 1 | 4 | 2 |
| Full | Sigmoid | 16 | 5 | 54.21 | 51.64 | 56.77 | 52.62 | 1 | 4 | 1 |
| Full | Sigmoid | 32 | 5 | 63.47 | 58.64 | 68.30 | 62.45 | 2 | 3 | 0 |
| Full | Sigmoid | 64 | 5 | 67.86 | 65.73 | 69.98 | 68.32 | 2 | 3 | 1 |
| Full | Sigmoid | 128 | 3 | 70.98 | 66.86 | 75.10 | — | 0 | 3 | 1 |
| Full | Softmax | 4 | 5 | 49.43 | 46.91 | 51.95 | — | 0 | 5 | 1 |
| Full | Softmax | 8 | 5 | 71.42 | 68.43 | 74.41 | 71.58 | 1 | 4 | 1 |
| Full | Softmax | 16 | 5 | 90.72 | 86.82 | 94.62 | 91.93 | 3 | 2 | 3 |
| Full | Softmax | 32 | 5 | 99.98 | 95.00 | 104.97 | 97.91 | 1 | 4 | 0 |
| Full | Softmax | 64 | 5 | 110.00 | 106.67 | 113.33 | 123.09 | 1 | 4 | 1 |
| Full | Softmax | 128 | 5 | 106.91 | 103.55 | 110.27 | 102.65 | 3 | 2 | 4 |

[Per-seed tail means, half means and plateau status](capacities.csv) · [Per-checkpoint raw and chance-adjusted counts](recall.csv)
[Causal M(N)](causal_M.png) · [Full M(N)](full_M.png) · [Causal chance-adjusted curve](causal_M_adjusted.png) · [Full chance-adjusted curve](full_M_adjusted.png)

## Limits

Age curves report both contributing seeds and within-seed item counts.

Long-stream means describe surviving trajectories, so their composition can change over time. Each condition uses five seeds and one Adam configuration. Logit and attention norms show how output scale changes across conditions. Attributing effects to scale or optimizer sensitivity would require varying those factors. Payload ratios are nominal random-label bits per parameter for this writing protocol.
