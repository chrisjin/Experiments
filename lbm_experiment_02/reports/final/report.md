# LBM Experiment 02 · TinyStories

## Final checkpoint results

| Mixer | Depth | Seeds | Test CE (SD) | Perplexity | Top-1 | Parameters | Targets/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 5/5 | 3.3622 (0.0353) | 28.87 | 30.93% | 318,592 | 269,112 | 182 |
| A | 2 | 5/5 | 3.2390 (0.0165) | 25.51 | 33.13% | 368,896 | 265,808 | 186 |
| A | 4 | 5/5 | 3.1149 (0.0103) | 22.53 | 35.23% | 469,504 | 219,568 | 198 |
| A | 8 | 5/5 | 2.9925 (0.0059) | 19.94 | 37.20% | 670,720 | 153,287 | 222 |
| B | 1 | 5/5 | 3.1922 (0.0046) | 24.34 | 34.08% | 318,592 | 268,074 | 182 |
| B | 2 | 5/5 | 3.1660 (0.0089) | 23.71 | 34.36% | 368,896 | 264,109 | 190 |
| B | 4 | 5/5 | 3.1353 (0.0114) | 23.00 | 34.80% | 469,504 | 214,874 | 206 |
| B | 8 | 5/5 | 3.0880 (0.0160) | 21.94 | 35.50% | 670,720 | 149,503 | 238 |
| C | 1 | 5/5 | 3.0732 (0.0090) | 21.61 | 36.29% | 327,168 | 269,358 | 188 |
| C | 2 | 5/5 | 3.0172 (0.0050) | 20.43 | 37.09% | 386,048 | 260,658 | 196 |
| C | 4 | 5/5 | 2.9197 (0.0079) | 18.54 | 38.85% | 503,808 | 218,131 | 204 |
| C | 8 | 5/5 | 2.8086 (0.0041) | 16.59 | 40.52% | 739,328 | 153,865 | 254 |
| H | 1 | 5/5 | 3.2511 (0.0066) | 25.82 | 33.41% | 318,592 | 271,132 | 182 |
| H | 2 | 5/5 | 3.1529 (0.0053) | 23.40 | 34.82% | 368,896 | 260,645 | 186 |
| H | 4 | 5/5 | 3.0387 (0.0030) | 20.88 | 36.61% | 469,504 | 214,124 | 194 |
| H | 8 | 5/5 | 2.9357 (0.0061) | 18.83 | 38.21% | 670,720 | 157,444 | 214 |
| J | 1 | 5/5 | 3.6594 (0.0263) | 38.85 | 25.60% | 326,784 | 270,028 | 186 |
| J | 2 | 5/5 | 3.5022 (0.0143) | 33.19 | 28.45% | 385,280 | 255,036 | 188 |
| J | 4 | 5/5 | 3.3713 (0.0093) | 29.12 | 30.60% | 502,272 | 209,526 | 198 |
| J | 8 | 5/5 | 3.3050 (0.0042) | 27.25 | 31.64% | 736,256 | 148,925 | 224 |
| J0 | 1 | 5/5 | 3.2340 (0.0084) | 25.38 | 34.08% | 326,848 | 269,777 | 186 |
| J0 | 2 | 5/5 | 3.1265 (0.0033) | 22.79 | 35.71% | 385,408 | 252,970 | 190 |
| J0 | 4 | 5/5 | 3.0177 (0.0050) | 20.44 | 37.32% | 502,528 | 205,808 | 200 |
| J0 | 8 | 5/5 | 2.9193 (0.0035) | 18.53 | 38.68% | 736,768 | 147,471 | 228 |
| J01 | 1 | 5/5 | 3.2337 (0.0102) | 25.38 | 34.12% | 326,848 | 282,086 | 186 |
| J01 | 2 | 5/5 | 3.1270 (0.0078) | 22.81 | 35.71% | 385,408 | 248,997 | 190 |
| J01 | 4 | 5/5 | 3.0181 (0.0037) | 20.45 | 37.32% | 502,528 | 200,159 | 200 |
| J01 | 8 | 5/5 | 2.9192 (0.0026) | 18.53 | 38.69% | 736,768 | 142,173 | 228 |
| Jsqrt | 1 | 5/5 | 3.4763 (0.0128) | 32.34 | 28.78% | 326,784 | 277,575 | 186 |
| Jsqrt | 2 | 5/5 | 3.3793 (0.0038) | 29.35 | 30.34% | 385,280 | 244,147 | 190 |
| Jsqrt | 4 | 5/5 | 3.3009 (0.0043) | 27.14 | 31.57% | 502,272 | 194,930 | 200 |
| Jsqrt | 8 | 5/5 | 3.2125 (0.0046) | 24.84 | 33.00% | 736,256 | 142,216 | 224 |
| Jpow | 1 | 5/5 | 3.4798 (0.0134) | 32.46 | 28.70% | 326,848 | 271,914 | 186 |
| Jpow | 2 | 5/5 | 3.3728 (0.0034) | 29.16 | 30.42% | 385,408 | 240,017 | 190 |
| Jpow | 4 | 5/5 | 3.2931 (0.0043) | 26.93 | 31.67% | 502,528 | 168,909 | 202 |
| Jpow | 8 | 5/5 | 3.2040 (0.0072) | 24.63 | 33.13% | 736,768 | 165,937 | 230 |
| Jlin | 1 | 5/5 | 3.4133 (0.0094) | 30.37 | 29.51% | 326,784 | 273,841 | 184 |
| Jlin | 2 | 5/5 | 3.3422 (0.0093) | 28.28 | 30.79% | 385,280 | 231,954 | 188 |
| Jlin | 4 | 5/5 | 3.2530 (0.0048) | 25.87 | 32.31% | 502,272 | 164,023 | 198 |
| Jlin | 8 | 5/5 | 3.1727 (0.0040) | 23.87 | 33.72% | 736,256 | 183,210 | 222 |

## Execution

The default suite completed 200 of 200 runs with 819,200 optimizer updates and 1,677,721,600 target presentations. Wall time was 39.6 minutes. Initial concurrency was 5. The queue recorded 0 retries among completed runs. The audit recorded 0 issues.

## Paired effects

Positive improvement means baseline CE minus variant CE. Initialization and sampling seeds are paired. Intervals are two-sided paired t intervals with at most five seeds and without multiplicity adjustment. The tables retain each seed delta. A wide interval limits conclusions about equivalence.

| Comparison | Depth | Pairs | Mean improvement | Sample SD | 95% interval | Variant wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A → H | 4 | 5 | +0.0762 | 0.0111 | [+0.0624, +0.0900] | 5 |
| A → C | 4 | 5 | +0.1952 | 0.0075 | [+0.1858, +0.2046] | 5 |
| H → J0 | 4 | 5 | +0.0210 | 0.0051 | [+0.0147, +0.0274] | 5 |
| J → J0 | 4 | 5 | +0.3536 | 0.0089 | [+0.3425, +0.3647] | 5 |
| J → Jsqrt | 4 | 5 | +0.0704 | 0.0067 | [+0.0621, +0.0787] | 5 |
| Jsqrt → Jpow | 4 | 5 | +0.0078 | 0.0017 | [+0.0057, +0.0099] | 5 |
| Jsqrt → Jlin | 4 | 5 | +0.0479 | 0.0038 | [+0.0432, +0.0526] | 5 |
| A → H | 8 | 5 | +0.0569 | 0.0096 | [+0.0450, +0.0687] | 5 |
| A → C | 8 | 5 | +0.1839 | 0.0058 | [+0.1768, +0.1911] | 5 |
| H → J0 | 8 | 5 | +0.0163 | 0.0060 | [+0.0089, +0.0237] | 5 |
| J → J0 | 8 | 5 | +0.3857 | 0.0024 | [+0.3828, +0.3886] | 5 |
| J → Jsqrt | 8 | 5 | +0.0925 | 0.0076 | [+0.0831, +0.1019] | 5 |
| Jsqrt → Jpow | 8 | 5 | +0.0085 | 0.0033 | [+0.0045, +0.0126] | 5 |
| Jsqrt → Jlin | 8 | 5 | +0.0398 | 0.0048 | [+0.0339, +0.0457] | 5 |
| A depth 4 → 8 | 4→8 | 5 | +0.1224 | 0.0115 | [+0.1081, +0.1367] | 5 |
| C depth 4 → 8 | 4→8 | 5 | +0.1111 | 0.0062 | [+0.1035, +0.1188] | 5 |
| H depth 4 → 8 | 4→8 | 5 | +0.1031 | 0.0073 | [+0.0939, +0.1122] | 5 |
| J depth 4 → 8 | 4→8 | 5 | +0.0663 | 0.0100 | [+0.0538, +0.0788] | 5 |
| J0 depth 4 → 8 | 4→8 | 5 | +0.0984 | 0.0053 | [+0.0917, +0.1050] | 5 |

## Findings

- **Depth scaling.** From one to eight blocks, every measured depth increase lowered mean CE for A, B, C and H. Their total improvements were A 0.3697, B 0.1041, C 0.2646, H 0.3154 nats per target. B led A at depths 1 and 2. A led B at depths 4 and 8. C had the lowest mean CE at all four depths.
- **Content learned from an H start.** At depth 8, J0 moved from zero to a final mean absolute alpha of 0.0272, with effective content RMS 0.0641. J0 lowered test CE relative to H by 0.0163 nats. J01 finished close to J0 on mean CE. The depth-8 fixed-weight interventions show that J relied more on content and the two gated variants relied more on learned positions in their trained states.

| Depth-8 mixer | Removed content ΔCE | Removed positions ΔCE |
| --- | ---: | ---: |
| J | +0.5873 (5/5 seeds) | +0.2670 (5/5 seeds) |
| J0 | +0.1421 (5/5 seeds) | +0.9087 (5/5 seeds) |
| J01 | +0.1446 (5/5 seeds) | +0.9053 (5/5 seeds) |

- **History scaling and the outer activation.** At depth 8, fixed square-root scaling reduced final probe saturation from 60.58% to 4.80% and improved test CE by 0.0925 nats. The learned exponent gained another 0.0085 nats over fixed scaling, with 4.79% saturation. Removing the outer tanh at the same scale gained 0.0398 nats and gave 2.14% hypothetical saturation. Clipping remained frequent for J (100.00%), Jsqrt (99.75%) and Jlin (100.00%). The measurements associate lower saturation with better prediction under scaling. The comparison with Jlin isolates the effect of removing the outer activation at that scale.
- **J's depth crossover.** Depth 8 trailed depth 4 on mean validation CE by 0.0399 nats at update 1,024 and led by 0.0081 nats at update 1,536, the first measured checkpoint with a depth-8 lead. The lead reached 0.0643 nats on validation and 0.0663 nats on the final test set.
- **Context sensitivity.** At depth 8, the mean CE gains from 8 to 64 visible tokens were A 0.1831/0.3192, B 0.1446/0.7590, C 0.1251/0.1245, J0 0.1261/0.1260 nats per target (reindexed/target-aligned). The effect for B and A was sensitive to the absolute position convention, while the estimates for C and J0 were similar.
- **Training horizon.** The final checkpoint gave the lowest recorded validation CE for 200 of 200 completed runs.
- For this exposure and dataset, start with C at depth 8 when test CE is the priority. It averaged 2.8086 nats per target and 153,865 training targets/s per worker.

## Measurement notes

The checkpoint schedule fixes exposure and uses the final checkpoint for the primary test. Peak memory is per-worker CUDA reserved memory. Throughput is measured during concurrent training. Curves include cumulative and interval clipping. The global mechanism row averages layer statistics on the same fixed probe windows. The context diagnostic uses token identity and two absolute-position conventions. Aligning every target to position 63 also changes the distribution of starting positions. Recurrent state is reset per window.

Experiment 01 used 1,024 updates. Its one-layer C and eight-layer A scored 3.5945 and 3.6564 nats respectively. Those historical results used a different schedule. The four depths, five seeds, and generated English stories limit the scope of generalization.

## Tables and figures

- [runs.csv](runs.csv)
- [summary.csv](summary.csv)
- [paired_differences.csv](paired_differences.csv)
- [paired_depth.csv](paired_depth.csv)
- [gate_channels.csv](gate_channels.csv)
- [validation_summary.csv](validation_summary.csv)
- [content_ablation_summary.csv](content_ablation_summary.csv)
- [curves.csv](curves.csv)
- [layer_diagnostics.csv](layer_diagnostics.csv)
- [content_ablation.csv](content_ablation.csv)
- [token_diagnostics.csv](token_diagnostics.csv)
- [context_ablation.csv](context_ablation.csv)
- [audit.json](audit.json)
- [depth.png](depth.png)
- [validation.png](validation.png)
- [clipping.png](clipping.png)
- [saturation.png](saturation.png)
- [lag_profiles.png](lag_profiles.png)
- [effective_content.png](effective_content.png)
- [gate_trajectories.png](gate_trajectories.png)
- [content_ablation.png](content_ablation.png)
- [context_reindexed.png](context_reindexed.png)
- [context_target_at_63.png](context_target_at_63.png)
- [quality_throughput.png](quality_throughput.png)
