# Online memory capacity of one attention head

Preliminary MPS snapshot at horizon 512. Across 210 planned trajectories, 0 reached the horizon, 34 had a proved write failure, 0 ended with a numerical error, and 176 were still in progress or unstarted. The snapshot includes 32,879 successful writes.

## Current correct recall (`M(N)`)

`M(N)` counts correct predictions among the first N items at checkpoint N. The [run status table](status.csv) gives the latest checkpoint and both counts for every run. Use the [per-checkpoint recall table](recall.csv) to compare counts at the same N.

Latest checkpoints for the pilot conditions at width 16 and seed 0.

| Attention | Successful writes (N) | Causal correct | Full correct |
|---|---:|---:|---:|
| Softmax | 219 | 74 | 62 |
| Linear | 328 | 51 | 46 |
| ReLU | 0 | — | — |
| Normalized ReLU | 1 | 1 | 1 |
| Sigmoid | 328 | 59 | 48 |
| Normalized Sigmoid | 109 | 31 | 27 |
| Leaky ReLU | 328 | 54 | 50 |

## Capacity by attention function and width

Each entry gives the median exact causal C₁₀₀ and its exact-seed count. Censored observations contribute lower bounds in the per-seed table.

| Attention | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| Softmax | 6 (5/5) | 6 (5/5) | 11 (5/5) | 9 (5/5) | 9 (5/5) | 6 (5/5) |
| Linear | 7 (5/5) | 6 (5/5) | 9 (5/5) | 12 (5/5) | 13 (5/5) | 12 (5/5) |
| ReLU | 0 (4/5) | 0 (4/5) | 0 (4/5) | 0 (2/5) | 0 (2/5) | 0 (1/5) |
| Normalized ReLU | 0 (4/5) | 0 (4/5) | 0 (4/5) | 0 (2/5) | 1 (4/5) | 0 (1/5) |
| Sigmoid | 4 (5/5) | 2 (5/5) | 8 (5/5) | 5 (4/5) | 7 (4/5) | 2 (3/5) |
| Normalized Sigmoid | 5 (5/5) | 7 (5/5) | 10 (5/5) | 7 (5/5) | 10 (5/5) | 6 (5/5) |
| Leaky ReLU | 2 (5/5) | 2 (5/5) | 2 (5/5) | 3 (5/5) | 2 (5/5) | 2 (5/5) |

Exact causal C₉₅ was available for 182/210 planned runs. The per-seed capacity tables distinguish recall crossings, write failures and lower bounds.

## Writing and visibility

ReLU had 17/30 proved failures among planned pairs and 0 reached the horizon. All observed failures occurred at write 1.
Leaky ReLU had 0/30 proved failures among planned pairs and 0 reached the horizon.
Failure had been observed on just the ReLU side in 17 pairs and on just the Leaky ReLU side in 0 pairs.
At the latest shared checkpoint (N = 328), full minus causal recall ranged from -3.4 to -1.2 percentage points across 3 contributing width and function combinations.

## Sustained recall (`M_steady`)

The tail mean uses checkpoints 385–512. The two half means use 385–448 and 449–512. The tail mean qualifies as `M_steady` when the half means differ by at most the larger of one item and 5% of the tail mean.

`M_steady` and both half means are unavailable in both modes. No trajectory reached 512 writes. The longest prefix is 328.

[Per-seed tail means, half means and plateau status](capacities.csv) · [Per-checkpoint raw and chance-adjusted counts](recall.csv)

## Limits

Age curves report both contributing seeds and within-seed item counts.

Long-stream means describe surviving trajectories, so their composition can change over time. Each condition uses five seeds and one Adam configuration. Logit and attention norms show how output scale changes across conditions. Attributing effects to scale or optimizer sensitivity would require varying those factors. Payload ratios are nominal random-label bits per parameter for this writing protocol.
