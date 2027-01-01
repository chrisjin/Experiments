# Online memory in single-head polynomial attention

**Complete.** The audit found 80 complete trajectories of 80, 40,960 evaluated attempts and 21,012,480 item predictions.
Across N=385–512, Temp led the Causal recall-efficiency rank at 25.646 adjusted keys per 1,000 parameters. Gain led the Causal coding-gain rank at -0.247 bits per parameter.
Temp averaged 77.295 correct keys and 3.828 nats of loss per key, compared with 72.267 correct keys and 3.549 nats for Gain. Recall efficiency credits argmax matches, while coding gain also responds to confidence on every label.

## Correct counts and adjusted recall efficiency

![Causal raw correct counts](figures/causal_M_panels.png)

![Causal adjusted recall efficiency](figures/causal_eta_M_panels.png)

![Full raw correct counts](figures/full_M_panels.png)

![Full adjusted recall efficiency](figures/full_eta_M_panels.png)

## Measured rankings

Entries are means ± sample SD across seeds. Tail metrics average the checkpoint values within each seed before aggregation. Causal is primary and Full is the paired visibility evaluation.

### Causal tail ranked by recall efficiency

| Rank | Architecture | P | Seeds | M | M_adj | eta_M | eta_CE | eta_Fano | Label budget |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Temp · Inverse temperature | 2,049 | 5 | 77.295 ± 3.034 | 52.548 ± 3.236 | 25.646 ± 1.579 | -0.334 ± 0.029 | 0.023 ± 0.003 | 0.876 |
| 2 | Ref · Standard | 2,048 | 5 | 76.609 ± 5.075 | 51.817 ± 5.414 | 25.301 ± 2.643 | -0.364 ± 0.032 | 0.022 ± 0.004 | 0.876 |
| 3 | Mix2 · Fixed query correction | 2,048 | 5 | 73.505 ± 4.553 | 48.505 ± 4.857 | 23.684 ± 2.372 | -0.377 ± 0.045 | 0.020 ± 0.003 | 0.876 |
| 4 | Gain · Output gain | 2,049 | 5 | 72.267 ± 8.049 | 47.185 ± 8.585 | 23.028 ± 4.190 | -0.247 ± 0.046 | 0.019 ± 0.006 | 0.876 |
| 5 | MixK · Attended keys | 2,050 | 5 | 72.216 ± 4.144 | 47.130 ± 4.421 | 22.990 ± 2.156 | -0.428 ± 0.038 | 0.019 ± 0.003 | 0.875 |
| 6 | Post2 · Fixed signed transitions | 2,048 | 5 | 71.831 ± 1.534 | 46.720 ± 1.636 | 22.812 ± 0.799 | -0.481 ± 0.072 | 0.019 ± 0.001 | 0.876 |
| 7 | Pre4 · Learned score mix, mean | 2,050 | 5 | 68.794 ± 6.821 | 43.480 ± 7.276 | 21.210 ± 3.549 | -0.431 ± 0.106 | 0.017 ± 0.004 | 0.875 |
| 8 | Mix3 · Learned query correction | 2,050 | 5 | 63.855 ± 5.458 | 38.212 ± 5.822 | 18.640 ± 2.840 | -0.428 ± 0.076 | 0.013 ± 0.004 | 0.875 |
| 9 | Pre3 · Learned score mix, sqrt | 2,050 | 5 | 62.270 ± 4.313 | 36.522 ± 4.601 | 17.815 ± 2.244 | -0.421 ± 0.031 | 0.012 ± 0.003 | 0.875 |
| 10 | Mix4 · Two query updates | 2,051 | 5 | 61.927 ± 10.554 | 36.155 ± 11.258 | 17.628 ± 5.489 | -0.466 ± 0.091 | 0.013 ± 0.006 | 0.875 |
| 11 | Post4 · Cubic transitions | 2,051 | 5 | 55.550 ± 7.661 | 29.353 ± 8.171 | 14.312 ± 3.984 | -0.425 ± 0.068 | 0.009 ± 0.004 | 0.875 |
| 12 | Mix1 · Attended queries | 2,048 | 5 | 52.941 ± 2.807 | 26.570 ± 2.995 | 12.974 ± 1.462 | -0.594 ± 0.047 | 0.007 ± 0.001 | 0.876 |
| 13 | Post1 · Two transitions | 2,048 | 5 | 52.862 ± 3.044 | 26.487 ± 3.247 | 12.933 ± 1.585 | -0.573 ± 0.067 | 0.007 ± 0.002 | 0.876 |
| 14 | Post3 · Learned transitions | 2,050 | 5 | 51.822 ± 5.185 | 25.377 ± 5.531 | 12.379 ± 2.698 | -0.429 ± 0.042 | 0.007 ± 0.003 | 0.875 |
| 15 | Pre2 · Fixed score correction | 2,048 | 5 | 42.259 ± 1.815 | 15.177 ± 1.936 | 7.410 ± 0.945 | -0.562 ± 0.042 | 0.003 ± 0.000 | 0.876 |
| 16 | Pre1 · Two score steps | 2,048 | 5 | 41.888 ± 3.673 | 14.780 ± 3.918 | 7.217 ± 1.913 | -0.567 ± 0.049 | 0.003 ± 0.001 | 0.876 |

### Causal tail ranked by coding gain

| Rank | Architecture | P | Seeds | M | M_adj | eta_M | eta_CE | eta_Fano | Label budget |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Gain · Output gain | 2,049 | 5 | 72.267 ± 8.049 | 47.185 ± 8.585 | 23.028 ± 4.190 | -0.247 ± 0.046 | 0.019 ± 0.006 | 0.876 |
| 2 | Temp · Inverse temperature | 2,049 | 5 | 77.295 ± 3.034 | 52.548 ± 3.236 | 25.646 ± 1.579 | -0.334 ± 0.029 | 0.023 ± 0.003 | 0.876 |
| 3 | Ref · Standard | 2,048 | 5 | 76.609 ± 5.075 | 51.817 ± 5.414 | 25.301 ± 2.643 | -0.364 ± 0.032 | 0.022 ± 0.004 | 0.876 |
| 4 | Mix2 · Fixed query correction | 2,048 | 5 | 73.505 ± 4.553 | 48.505 ± 4.857 | 23.684 ± 2.372 | -0.377 ± 0.045 | 0.020 ± 0.003 | 0.876 |
| 5 | Pre3 · Learned score mix, sqrt | 2,050 | 5 | 62.270 ± 4.313 | 36.522 ± 4.601 | 17.815 ± 2.244 | -0.421 ± 0.031 | 0.012 ± 0.003 | 0.875 |
| 6 | Post4 · Cubic transitions | 2,051 | 5 | 55.550 ± 7.661 | 29.353 ± 8.171 | 14.312 ± 3.984 | -0.425 ± 0.068 | 0.009 ± 0.004 | 0.875 |
| 7 | Mix3 · Learned query correction | 2,050 | 5 | 63.855 ± 5.458 | 38.212 ± 5.822 | 18.640 ± 2.840 | -0.428 ± 0.076 | 0.013 ± 0.004 | 0.875 |
| 8 | MixK · Attended keys | 2,050 | 5 | 72.216 ± 4.144 | 47.130 ± 4.421 | 22.990 ± 2.156 | -0.428 ± 0.038 | 0.019 ± 0.003 | 0.875 |
| 9 | Post3 · Learned transitions | 2,050 | 5 | 51.822 ± 5.185 | 25.377 ± 5.531 | 12.379 ± 2.698 | -0.429 ± 0.042 | 0.007 ± 0.003 | 0.875 |
| 10 | Pre4 · Learned score mix, mean | 2,050 | 5 | 68.794 ± 6.821 | 43.480 ± 7.276 | 21.210 ± 3.549 | -0.431 ± 0.106 | 0.017 ± 0.004 | 0.875 |
| 11 | Mix4 · Two query updates | 2,051 | 5 | 61.927 ± 10.554 | 36.155 ± 11.258 | 17.628 ± 5.489 | -0.466 ± 0.091 | 0.013 ± 0.006 | 0.875 |
| 12 | Post2 · Fixed signed transitions | 2,048 | 5 | 71.831 ± 1.534 | 46.720 ± 1.636 | 22.812 ± 0.799 | -0.481 ± 0.072 | 0.019 ± 0.001 | 0.876 |
| 13 | Pre2 · Fixed score correction | 2,048 | 5 | 42.259 ± 1.815 | 15.177 ± 1.936 | 7.410 ± 0.945 | -0.562 ± 0.042 | 0.003 ± 0.000 | 0.876 |
| 14 | Pre1 · Two score steps | 2,048 | 5 | 41.888 ± 3.673 | 14.780 ± 3.918 | 7.217 ± 1.913 | -0.567 ± 0.049 | 0.003 ± 0.001 | 0.876 |
| 15 | Post1 · Two transitions | 2,048 | 5 | 52.862 ± 3.044 | 26.487 ± 3.247 | 12.933 ± 1.585 | -0.573 ± 0.067 | 0.007 ± 0.002 | 0.876 |
| 16 | Mix1 · Attended queries | 2,048 | 5 | 52.941 ± 2.807 | 26.570 ± 2.995 | 12.974 ± 1.462 | -0.594 ± 0.047 | 0.007 ± 0.001 | 0.876 |

### Causal at attempt 512

| Rank | Architecture | P | Seeds | M | M_adj | eta_M | eta_CE | eta_Fano | Label budget |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | MixK · Attended keys | 2,050 | 5 | 86.200 ± 7.328 | 57.813 ± 7.817 | 28.202 ± 3.813 | -0.469 ± 0.058 | 0.024 ± 0.006 | 0.999 |
| 2 | Ref · Standard | 2,048 | 5 | 84.600 ± 8.142 | 56.107 ± 8.685 | 27.396 ± 4.241 | -0.443 ± 0.060 | 0.023 ± 0.006 | 1.000 |
| 3 | Gain · Output gain | 2,049 | 5 | 79.400 ± 8.081 | 50.560 ± 8.620 | 24.675 ± 4.207 | -0.315 ± 0.096 | 0.019 ± 0.006 | 1.000 |
| 4 | Temp · Inverse temperature | 2,049 | 5 | 79.000 ± 6.000 | 50.133 ± 6.400 | 24.467 ± 3.123 | -0.463 ± 0.049 | 0.019 ± 0.004 | 1.000 |
| 5 | Post2 · Fixed signed transitions | 2,048 | 5 | 77.200 ± 7.791 | 48.213 ± 8.310 | 23.542 ± 4.058 | -0.618 ± 0.227 | 0.018 ± 0.005 | 1.000 |
| 6 | Mix2 · Fixed query correction | 2,048 | 5 | 74.800 ± 9.471 | 45.653 ± 10.102 | 22.292 ± 4.933 | -0.468 ± 0.089 | 0.016 ± 0.006 | 1.000 |
| 7 | Pre4 · Learned score mix, mean | 2,050 | 5 | 74.000 ± 8.803 | 44.800 ± 9.390 | 21.854 ± 4.581 | -0.483 ± 0.079 | 0.016 ± 0.006 | 0.999 |
| 8 | Mix4 · Two query updates | 2,051 | 5 | 71.800 ± 7.362 | 42.453 ± 7.853 | 20.699 ± 3.829 | -0.602 ± 0.197 | 0.014 ± 0.005 | 0.999 |
| 9 | Mix3 · Learned query correction | 2,050 | 5 | 69.200 ± 9.176 | 39.680 ± 9.788 | 19.356 ± 4.775 | -0.514 ± 0.070 | 0.013 ± 0.006 | 0.999 |
| 10 | Mix1 · Attended queries | 2,048 | 5 | 61.800 ± 7.294 | 31.787 ± 7.780 | 15.521 ± 3.799 | -0.666 ± 0.080 | 0.009 ± 0.004 | 1.000 |
| 11 | Pre3 · Learned score mix, sqrt | 2,050 | 5 | 61.200 ± 10.986 | 31.147 ± 11.719 | 15.193 ± 5.716 | -0.602 ± 0.174 | 0.009 ± 0.006 | 0.999 |
| 12 | Post4 · Cubic transitions | 2,051 | 5 | 59.600 ± 14.135 | 29.440 ± 15.077 | 14.354 ± 7.351 | -0.552 ± 0.138 | 0.008 ± 0.006 | 0.999 |
| 13 | Post3 · Learned transitions | 2,050 | 5 | 57.400 ± 5.857 | 27.093 ± 6.247 | 13.216 ± 3.047 | -0.587 ± 0.164 | 0.006 ± 0.003 | 0.999 |
| 14 | Post1 · Two transitions | 2,048 | 5 | 56.600 ± 7.232 | 26.240 ± 7.714 | 12.812 ± 3.767 | -0.651 ± 0.056 | 0.006 ± 0.003 | 1.000 |
| 15 | Pre1 · Two score steps | 2,048 | 5 | 44.600 ± 9.990 | 13.440 ± 10.656 | 6.562 ± 5.203 | -0.706 ± 0.065 | 0.002 ± 0.003 | 1.000 |
| 16 | Pre2 · Fixed score correction | 2,048 | 5 | 39.800 ± 8.228 | 8.320 ± 8.777 | 4.062 ± 4.285 | -0.713 ± 0.043 | 0.001 ± 0.002 | 1.000 |

### Full tail ranked by recall efficiency

| Rank | Architecture | P | Seeds | M | M_adj | eta_M | eta_CE | eta_Fano | Label budget |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Ref · Standard | 2,048 | 5 | 74.145 ± 4.251 | 49.188 ± 4.534 | 24.018 ± 2.214 | -0.346 ± 0.039 | 0.020 ± 0.003 | 0.876 |
| 2 | Temp · Inverse temperature | 2,049 | 5 | 72.683 ± 4.388 | 47.628 ± 4.680 | 23.245 ± 2.284 | -0.355 ± 0.043 | 0.020 ± 0.003 | 0.876 |
| 3 | Gain · Output gain | 2,049 | 5 | 70.328 ± 6.151 | 45.117 ± 6.561 | 22.019 ± 3.202 | -0.275 ± 0.042 | 0.018 ± 0.004 | 0.876 |
| 4 | Mix2 · Fixed query correction | 2,048 | 5 | 68.500 ± 5.115 | 43.167 ± 5.456 | 21.077 ± 2.664 | -0.415 ± 0.065 | 0.016 ± 0.004 | 0.876 |
| 5 | MixK · Attended keys | 2,050 | 5 | 68.078 ± 3.153 | 42.717 ± 3.363 | 20.837 ± 1.641 | -0.379 ± 0.013 | 0.016 ± 0.002 | 0.875 |
| 6 | Post2 · Fixed signed transitions | 2,048 | 5 | 66.248 ± 2.447 | 40.765 ± 2.611 | 19.905 ± 1.275 | -0.539 ± 0.074 | 0.015 ± 0.002 | 0.876 |
| 7 | Mix3 · Learned query correction | 2,050 | 5 | 61.167 ± 4.424 | 35.345 ± 4.719 | 17.241 ± 2.302 | -0.420 ± 0.032 | 0.012 ± 0.003 | 0.875 |
| 8 | Pre4 · Learned score mix, mean | 2,050 | 5 | 58.684 ± 10.609 | 32.697 ± 11.317 | 15.950 ± 5.520 | -0.429 ± 0.140 | 0.011 ± 0.006 | 0.875 |
| 9 | Mix4 · Two query updates | 2,051 | 5 | 56.392 ± 9.387 | 30.252 ± 10.013 | 14.750 ± 4.882 | -0.420 ± 0.079 | 0.009 ± 0.006 | 0.875 |
| 10 | Pre3 · Learned score mix, sqrt | 2,050 | 5 | 54.102 ± 5.470 | 27.808 ± 5.835 | 13.565 ± 2.846 | -0.477 ± 0.082 | 0.008 ± 0.003 | 0.875 |
| 11 | Mix1 · Attended queries | 2,048 | 5 | 51.208 ± 2.033 | 24.722 ± 2.168 | 12.071 ± 1.059 | -0.559 ± 0.032 | 0.006 ± 0.001 | 0.876 |
| 12 | Post4 · Cubic transitions | 2,051 | 5 | 51.020 ± 7.955 | 24.522 ± 8.485 | 11.956 ± 4.137 | -0.327 ± 0.048 | 0.007 ± 0.003 | 0.875 |
| 13 | Post3 · Learned transitions | 2,050 | 5 | 48.523 ± 4.907 | 21.858 ± 5.234 | 10.663 ± 2.553 | -0.347 ± 0.038 | 0.005 ± 0.002 | 0.875 |
| 14 | Post1 · Two transitions | 2,048 | 5 | 46.530 ± 1.246 | 19.732 ± 1.329 | 9.635 ± 0.649 | -0.449 ± 0.058 | 0.004 ± 0.001 | 0.876 |
| 15 | Pre2 · Fixed score correction | 2,048 | 5 | 38.913 ± 1.295 | 11.607 ± 1.381 | 5.667 ± 0.674 | -0.603 ± 0.034 | 0.002 ± 0.000 | 0.876 |
| 16 | Pre1 · Two score steps | 2,048 | 5 | 38.622 ± 2.536 | 11.297 ± 2.705 | 5.516 ± 1.321 | -0.580 ± 0.071 | 0.002 ± 0.001 | 0.876 |

### Full tail ranked by coding gain

| Rank | Architecture | P | Seeds | M | M_adj | eta_M | eta_CE | eta_Fano | Label budget |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Gain · Output gain | 2,049 | 5 | 70.328 ± 6.151 | 45.117 ± 6.561 | 22.019 ± 3.202 | -0.275 ± 0.042 | 0.018 ± 0.004 | 0.876 |
| 2 | Post4 · Cubic transitions | 2,051 | 5 | 51.020 ± 7.955 | 24.522 ± 8.485 | 11.956 ± 4.137 | -0.327 ± 0.048 | 0.007 ± 0.003 | 0.875 |
| 3 | Ref · Standard | 2,048 | 5 | 74.145 ± 4.251 | 49.188 ± 4.534 | 24.018 ± 2.214 | -0.346 ± 0.039 | 0.020 ± 0.003 | 0.876 |
| 4 | Post3 · Learned transitions | 2,050 | 5 | 48.523 ± 4.907 | 21.858 ± 5.234 | 10.663 ± 2.553 | -0.347 ± 0.038 | 0.005 ± 0.002 | 0.875 |
| 5 | Temp · Inverse temperature | 2,049 | 5 | 72.683 ± 4.388 | 47.628 ± 4.680 | 23.245 ± 2.284 | -0.355 ± 0.043 | 0.020 ± 0.003 | 0.876 |
| 6 | MixK · Attended keys | 2,050 | 5 | 68.078 ± 3.153 | 42.717 ± 3.363 | 20.837 ± 1.641 | -0.379 ± 0.013 | 0.016 ± 0.002 | 0.875 |
| 7 | Mix2 · Fixed query correction | 2,048 | 5 | 68.500 ± 5.115 | 43.167 ± 5.456 | 21.077 ± 2.664 | -0.415 ± 0.065 | 0.016 ± 0.004 | 0.876 |
| 8 | Mix4 · Two query updates | 2,051 | 5 | 56.392 ± 9.387 | 30.252 ± 10.013 | 14.750 ± 4.882 | -0.420 ± 0.079 | 0.009 ± 0.006 | 0.875 |
| 9 | Mix3 · Learned query correction | 2,050 | 5 | 61.167 ± 4.424 | 35.345 ± 4.719 | 17.241 ± 2.302 | -0.420 ± 0.032 | 0.012 ± 0.003 | 0.875 |
| 10 | Pre4 · Learned score mix, mean | 2,050 | 5 | 58.684 ± 10.609 | 32.697 ± 11.317 | 15.950 ± 5.520 | -0.429 ± 0.140 | 0.011 ± 0.006 | 0.875 |
| 11 | Post1 · Two transitions | 2,048 | 5 | 46.530 ± 1.246 | 19.732 ± 1.329 | 9.635 ± 0.649 | -0.449 ± 0.058 | 0.004 ± 0.001 | 0.876 |
| 12 | Pre3 · Learned score mix, sqrt | 2,050 | 5 | 54.102 ± 5.470 | 27.808 ± 5.835 | 13.565 ± 2.846 | -0.477 ± 0.082 | 0.008 ± 0.003 | 0.875 |
| 13 | Post2 · Fixed signed transitions | 2,048 | 5 | 66.248 ± 2.447 | 40.765 ± 2.611 | 19.905 ± 1.275 | -0.539 ± 0.074 | 0.015 ± 0.002 | 0.876 |
| 14 | Mix1 · Attended queries | 2,048 | 5 | 51.208 ± 2.033 | 24.722 ± 2.168 | 12.071 ± 1.059 | -0.559 ± 0.032 | 0.006 ± 0.001 | 0.876 |
| 15 | Pre1 · Two score steps | 2,048 | 5 | 38.622 ± 2.536 | 11.297 ± 2.705 | 5.516 ± 1.321 | -0.580 ± 0.071 | 0.002 ± 0.001 | 0.876 |
| 16 | Pre2 · Fixed score correction | 2,048 | 5 | 38.913 ± 1.295 | 11.607 ± 1.381 | 5.667 ± 0.674 | -0.603 ± 0.034 | 0.002 ± 0.000 | 0.876 |

### Full at attempt 512

| Rank | Architecture | P | Seeds | M | M_adj | eta_M | eta_CE | eta_Fano | Label budget |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Ref · Standard | 2,048 | 5 | 78.400 ± 7.925 | 49.493 ± 8.453 | 24.167 ± 4.127 | -0.428 ± 0.073 | 0.019 ± 0.006 | 1.000 |
| 2 | Temp · Inverse temperature | 2,049 | 5 | 77.400 ± 6.229 | 48.427 ± 6.644 | 23.634 ± 3.243 | -0.463 ± 0.075 | 0.018 ± 0.004 | 1.000 |
| 3 | Gain · Output gain | 2,049 | 5 | 75.800 ± 7.190 | 46.720 ± 7.670 | 22.801 ± 3.743 | -0.352 ± 0.094 | 0.017 ± 0.005 | 1.000 |
| 4 | MixK · Attended keys | 2,050 | 5 | 74.200 ± 9.524 | 45.013 ± 10.159 | 21.958 ± 4.955 | -0.457 ± 0.052 | 0.016 ± 0.007 | 0.999 |
| 5 | Mix2 · Fixed query correction | 2,048 | 5 | 73.400 ± 8.905 | 44.160 ± 9.499 | 21.562 ± 4.638 | -0.492 ± 0.088 | 0.015 ± 0.006 | 1.000 |
| 6 | Post2 · Fixed signed transitions | 2,048 | 5 | 73.400 ± 11.524 | 44.160 ± 12.292 | 21.562 ± 6.002 | -0.651 ± 0.197 | 0.016 ± 0.008 | 1.000 |
| 7 | Mix3 · Learned query correction | 2,050 | 5 | 68.800 ± 9.884 | 39.253 ± 10.543 | 19.148 ± 5.143 | -0.459 ± 0.057 | 0.013 ± 0.006 | 0.999 |
| 8 | Mix4 · Two query updates | 2,051 | 5 | 61.400 ± 4.980 | 31.360 ± 5.312 | 15.290 ± 2.590 | -0.556 ± 0.168 | 0.008 ± 0.003 | 0.999 |
| 9 | Mix1 · Attended queries | 2,048 | 5 | 58.800 ± 5.404 | 28.587 ± 5.764 | 13.958 ± 2.814 | -0.639 ± 0.040 | 0.007 ± 0.003 | 1.000 |
| 10 | Pre4 · Learned score mix, mean | 2,050 | 5 | 58.800 ± 12.050 | 28.587 ± 12.853 | 13.945 ± 6.270 | -0.543 ± 0.157 | 0.008 ± 0.005 | 0.999 |
| 11 | Pre3 · Learned score mix, sqrt | 2,050 | 5 | 54.400 ± 11.480 | 23.893 ± 12.246 | 11.655 ± 5.974 | -0.631 ± 0.203 | 0.006 ± 0.005 | 0.999 |
| 12 | Post4 · Cubic transitions | 2,051 | 5 | 53.400 ± 13.777 | 22.827 ± 14.695 | 11.130 ± 7.165 | -0.416 ± 0.126 | 0.006 ± 0.006 | 0.999 |
| 13 | Post1 · Two transitions | 2,048 | 5 | 52.000 ± 6.557 | 21.333 ± 6.995 | 10.417 ± 3.415 | -0.513 ± 0.126 | 0.004 ± 0.002 | 1.000 |
| 14 | Post3 · Learned transitions | 2,050 | 5 | 50.800 ± 6.380 | 20.053 ± 6.805 | 9.782 ± 3.319 | -0.493 ± 0.180 | 0.004 ± 0.003 | 0.999 |
| 15 | Pre1 · Two score steps | 2,048 | 5 | 43.200 ± 10.710 | 11.947 ± 11.424 | 5.833 ± 5.578 | -0.685 ± 0.111 | 0.002 ± 0.002 | 1.000 |
| 16 | Pre2 · Fixed score correction | 2,048 | 5 | 43.000 ± 10.583 | 11.733 ± 11.289 | 5.729 ± 5.512 | -0.783 ± 0.093 | 0.002 ± 0.002 | 1.000 |

## Tail plateau checks

The first and second halves span 385–448 and 449–512. A candidate plateau requires an absolute half-mean difference at most max(1, 5% of the absolute tail mean), evaluated separately per seed and series.

| Mode | Architecture | Eligible seeds | M first half | M second half | M plateaus | M_adj first half | M_adj second half | M_adj plateaus |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal | Ref | 5 | 72.350 | 80.869 | 1 | 49.407 | 54.227 | 3 |
| Full | Ref | 5 | 69.537 | 78.753 | 1 | 46.407 | 51.970 | 1 |
| Causal | Gain | 5 | 67.834 | 76.700 | 1 | 44.590 | 49.780 | 1 |
| Full | Gain | 5 | 66.756 | 73.900 | 1 | 43.440 | 46.793 | 0 |
| Causal | Temp | 5 | 75.722 | 78.869 | 2 | 53.003 | 52.093 | 1 |
| Full | Temp | 5 | 71.247 | 74.119 | 3 | 48.230 | 47.027 | 2 |
| Causal | Post1 | 5 | 49.503 | 56.222 | 0 | 25.037 | 27.937 | 1 |
| Full | Post1 | 5 | 43.712 | 49.347 | 1 | 18.860 | 20.603 | 1 |
| Causal | Post2 | 5 | 69.662 | 74.000 | 3 | 46.540 | 46.900 | 1 |
| Full | Post2 | 5 | 63.609 | 68.888 | 1 | 40.083 | 41.447 | 2 |
| Causal | Post3 | 5 | 49.237 | 54.406 | 1 | 24.753 | 26.000 | 0 |
| Full | Post3 | 5 | 47.409 | 49.638 | 2 | 22.803 | 20.913 | 0 |
| Causal | Pre1 | 5 | 39.047 | 44.728 | 0 | 13.883 | 15.677 | 0 |
| Full | Pre1 | 5 | 35.987 | 41.256 | 2 | 10.620 | 11.973 | 0 |
| Causal | Pre3 | 5 | 60.462 | 64.078 | 1 | 36.727 | 36.317 | 1 |
| Full | Pre3 | 5 | 53.819 | 54.384 | 3 | 29.640 | 25.977 | 0 |
| Causal | Mix1 | 5 | 49.684 | 56.197 | 1 | 25.230 | 27.910 | 0 |
| Full | Mix1 | 5 | 48.141 | 54.275 | 1 | 23.583 | 25.860 | 0 |
| Causal | Mix4 | 5 | 60.659 | 63.194 | 0 | 36.937 | 35.373 | 0 |
| Full | Mix4 | 5 | 55.706 | 57.078 | 2 | 31.653 | 28.850 | 2 |
| Causal | Post4 | 5 | 52.559 | 58.541 | 0 | 28.297 | 30.410 | 0 |
| Full | Post4 | 5 | 49.719 | 52.322 | 0 | 25.267 | 23.777 | 2 |
| Causal | Pre2 | 5 | 41.522 | 42.997 | 3 | 16.523 | 13.830 | 0 |
| Full | Pre2 | 5 | 37.816 | 40.009 | 3 | 12.570 | 10.643 | 0 |
| Causal | Pre4 | 5 | 66.416 | 71.172 | 1 | 43.077 | 43.883 | 0 |
| Full | Pre4 | 5 | 57.350 | 60.019 | 1 | 33.407 | 31.987 | 0 |
| Causal | Mix2 | 5 | 72.619 | 74.391 | 0 | 49.693 | 47.317 | 3 |
| Full | Mix2 | 5 | 67.222 | 69.778 | 1 | 43.937 | 42.397 | 4 |
| Causal | Mix3 | 5 | 60.575 | 67.134 | 1 | 36.847 | 39.577 | 1 |
| Full | Mix3 | 5 | 56.578 | 65.756 | 1 | 32.583 | 38.107 | 0 |
| Causal | MixK | 5 | 69.975 | 74.456 | 2 | 46.873 | 47.387 | 1 |
| Full | MixK | 5 | 65.447 | 70.709 | 1 | 42.043 | 43.390 | 1 |

## Prespecified paired comparisons

Each difference is left minus right for the same seed. The table reports mean ± sample SD and wins/ties/losses from the perspective of the left architecture. Use the separate CSV for each seed-level difference, Full contrasts, and incomplete pairs.

| Period | Causal comparison | eta_M delta (pairs, W/T/L) | eta_CE delta (pairs, W/T/L) |
| --- | --- | ---: | ---: |
| tail 385 512 | Post3 − Pre3 | -5.437 ± 4.399 (5, 1/0/4) | -0.008 ± 0.035 (5, 3/0/2) |
| final 512 | Post3 − Pre3 | -1.977 ± 5.822 (5, 2/0/3) | 0.015 ± 0.270 (5, 3/0/2) |
| tail 385 512 | Post3 − Mix3 | -6.261 ± 3.500 (5, 0/0/5) | -0.001 ± 0.097 (5, 2/0/3) |
| final 512 | Post3 − Mix3 | -6.140 ± 5.362 (5, 1/0/4) | -0.073 ± 0.156 (5, 1/0/4) |
| tail 385 512 | Pre3 − Mix3 | -0.824 ± 4.778 (5, 3/0/2) | 0.007 ± 0.099 (5, 4/0/1) |
| final 512 | Pre3 − Mix3 | -4.163 ± 7.558 (5, 1/0/4) | -0.087 ± 0.223 (5, 3/0/2) |
| tail 385 512 | Post3 − Ref | -12.922 ± 1.287 (5, 0/0/5) | -0.065 ± 0.034 (5, 0/0/5) |
| final 512 | Post3 − Ref | -14.180 ± 5.146 (5, 0/0/5) | -0.144 ± 0.139 (5, 1/0/4) |
| tail 385 512 | Post3 − Gain | -10.649 ± 4.154 (5, 0/0/5) | -0.182 ± 0.069 (5, 0/0/5) |
| final 512 | Post3 − Gain | -11.459 ± 3.717 (5, 0/0/5) | -0.272 ± 0.218 (5, 0/0/5) |
| tail 385 512 | Post3 − Temp | -13.267 ± 2.650 (5, 0/0/5) | -0.094 ± 0.025 (5, 0/0/5) |
| final 512 | Post3 − Temp | -11.251 ± 1.898 (5, 0/0/5) | -0.124 ± 0.163 (5, 1/0/4) |
| tail 385 512 | Pre3 − Ref | -7.486 ± 4.098 (5, 0/0/5) | -0.057 ± 0.035 (5, 0/0/5) |
| final 512 | Pre3 − Ref | -12.202 ± 8.478 (5, 0/0/5) | -0.158 ± 0.219 (5, 1/0/4) |
| tail 385 512 | Pre3 − Gain | -5.213 ± 5.747 (5, 1/0/4) | -0.175 ± 0.060 (5, 0/0/5) |
| final 512 | Pre3 − Gain | -9.482 ± 5.488 (5, 0/0/5) | -0.287 ± 0.196 (5, 0/0/5) |
| tail 385 512 | Pre3 − Temp | -7.830 ± 3.623 (5, 0/0/5) | -0.087 ± 0.035 (5, 0/0/5) |
| final 512 | Pre3 − Temp | -9.274 ± 5.597 (5, 0/0/5) | -0.139 ± 0.167 (5, 1/0/4) |
| tail 385 512 | Mix3 − Ref | -6.661 ± 3.432 (5, 0/0/5) | -0.064 ± 0.070 (5, 1/0/4) |
| final 512 | Mix3 − Ref | -8.040 ± 6.100 (5, 0/0/5) | -0.071 ± 0.068 (5, 1/0/4) |
| tail 385 512 | Mix3 − Gain | -4.388 ± 2.590 (5, 0/0/5) | -0.181 ± 0.071 (5, 0/0/5) |
| final 512 | Mix3 − Gain | -5.319 ± 2.739 (5, 0/0/5) | -0.199 ± 0.080 (5, 0/0/5) |
| tail 385 512 | Mix3 − Temp | -7.006 ± 1.443 (5, 0/0/5) | -0.094 ± 0.073 (5, 1/0/4) |
| final 512 | Mix3 − Temp | -5.111 ± 5.788 (5, 1/0/4) | -0.052 ± 0.091 (5, 1/0/4) |
| tail 385 512 | Post2 − Ref | -2.489 ± 2.603 (5, 1/0/4) | -0.117 ± 0.078 (5, 0/0/5) |
| final 512 | Post2 − Ref | -3.854 ± 4.459 (5, 1/0/4) | -0.175 ± 0.216 (5, 1/0/4) |
| tail 385 512 | Post2 − Post1 | 9.880 ± 1.272 (5, 5/0/0) | 0.092 ± 0.095 (5, 4/0/1) |
| final 512 | Post2 − Post1 | 10.729 ± 5.203 (5, 5/0/0) | 0.033 ± 0.208 (5, 3/0/2) |
| tail 385 512 | Post3 − Post2 | -10.434 ± 2.826 (5, 0/0/5) | 0.052 ± 0.099 (5, 3/0/2) |
| final 512 | Post3 − Post2 | -10.325 ± 5.986 (5, 0/0/5) | 0.031 ± 0.300 (5, 3/0/2) |
| tail 385 512 | Pre3 − Pre2 | 10.405 ± 2.959 (5, 5/0/0) | 0.141 ± 0.023 (5, 5/0/0) |
| final 512 | Pre3 − Pre2 | 11.131 ± 9.446 (5, 5/0/0) | 0.112 ± 0.195 (5, 3/0/2) |
| tail 385 512 | Mix3 − Mix2 | -5.044 ± 3.157 (5, 0/0/5) | -0.051 ± 0.081 (5, 1/0/4) |
| final 512 | Mix3 − Mix2 | -2.936 ± 7.096 (5, 3/0/2) | -0.046 ± 0.107 (5, 2/0/3) |
| tail 385 512 | Post4 − Post3 | 1.933 ± 2.776 (5, 3/0/2) | 0.004 ± 0.046 (5, 3/0/2) |
| final 512 | Post4 − Post3 | 1.138 ± 5.968 (5, 3/0/2) | 0.035 ± 0.204 (5, 4/0/1) |
| tail 385 512 | Mix4 − Mix3 | -1.012 ± 5.603 (5, 3/0/2) | -0.038 ± 0.132 (5, 2/0/3) |
| final 512 | Mix4 − Mix3 | 1.343 ± 5.171 (5, 4/0/1) | -0.088 ± 0.213 (5, 2/0/3) |
| tail 385 512 | Pre3 − Pre4 | -3.394 ± 4.295 (5, 1/0/4) | 0.010 ± 0.121 (5, 2/0/3) |
| final 512 | Pre3 − Pre4 | -6.660 ± 6.050 (5, 1/0/4) | -0.119 ± 0.202 (5, 1/0/4) |
| tail 385 512 | Mix3 − MixK | -4.350 ± 1.002 (5, 0/0/5) | 0.000 ± 0.086 (5, 2/0/3) |
| final 512 | Mix3 − MixK | -8.846 ± 5.045 (5, 0/1/4) | -0.045 ± 0.031 (5, 1/0/4) |

## Coefficients and write costs

The coefficient table uses the checkpoint at attempt 512. Compare a and b with the fixed correction values 2 and −1 and use a+b to inspect the overall scale of Post3.

| Architecture | Seeds | a | b | c | a+b | b positive / zero / negative | gain | inverse temperature |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gain | 5 | — ± — | — ± — | — ± — | — ± — | — | 0.451 ± 0.015 | — ± — |
| Temp | 5 | — ± — | — ± — | — ± — | — ± — | — | — ± — | 0.611 ± 0.044 |
| Post3 | 5 | 0.085 ± 0.377 | -0.411 ± 0.203 | — ± — | -0.326 ± 0.545 | 0/0/5 | — ± — | — ± — |
| Pre3 | 5 | 0.864 ± 0.071 | -0.018 ± 0.050 | — ± — | 0.847 ± 0.043 | 1/0/4 | — ± — | — ± — |
| Mix4 | 5 | 0.713 ± 0.124 | -0.194 ± 0.203 | -0.484 ± 0.095 | 0.519 ± 0.286 | 1/0/4 | — ± — | — ± — |
| Post4 | 5 | 0.125 ± 0.350 | -0.093 ± 0.362 | -0.068 ± 0.424 | 0.032 ± 0.326 | 1/0/4 | — ± — | — ± — |
| Pre4 | 5 | 0.671 ± 0.056 | -0.341 ± 0.169 | — ± — | 0.330 ± 0.190 | 0/0/5 | — ± — | — ± — |
| Mix3 | 5 | 0.603 ± 0.130 | -0.547 ± 0.086 | — ± — | 0.056 ± 0.212 | 0/0/5 | — ± — | — ± — |
| MixK | 5 | 1.245 ± 0.071 | -0.306 ± 0.057 | — ± — | 0.938 ± 0.098 | 0/0/5 | — ± — | — ± — |

| Architecture | Seeds | Gate success | Mean updates | Worker s/key | Eval s/key |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ref | 5 | 1.000 | 28.016 | 0.325 | 0.002 |
| Gain | 5 | 1.000 | 38.621 | 0.284 | 0.002 |
| Temp | 5 | 1.000 | 28.385 | 0.329 | 0.003 |
| Post1 | 5 | 1.000 | 28.775 | 0.242 | 0.002 |
| Post2 | 5 | 1.000 | 21.666 | 0.062 | 0.002 |
| Post3 | 5 | 1.000 | 34.819 | 0.112 | 0.002 |
| Post4 | 5 | 1.000 | 34.621 | 0.181 | 0.003 |
| Pre1 | 5 | 1.000 | 29.914 | 0.105 | 0.003 |
| Pre2 | 5 | 1.000 | 29.170 | 0.100 | 0.003 |
| Pre3 | 5 | 1.000 | 27.717 | 0.076 | 0.003 |
| Pre4 | 5 | 1.000 | 28.616 | 0.070 | 0.003 |
| Mix1 | 5 | 1.000 | 31.313 | 0.088 | 0.003 |
| Mix2 | 5 | 1.000 | 26.876 | 0.080 | 0.003 |
| Mix3 | 5 | 1.000 | 28.244 | 0.083 | 0.003 |
| Mix4 | 5 | 1.000 | 28.039 | 0.121 | 0.003 |
| MixK | 5 | 1.000 | 27.471 | 0.062 | 0.003 |

## Timing and accounting

The measured wall time was 0.17 hours. The sum of worker times spent training was 1.62 hours and evaluating was 0.03 hours.
Aggregate throughput was 65.390 attempts/s and 1,930.071 Adam updates/s. Peak active trajectories were 10 of 10 requested. Peak allocated GPU memory was 3.45 GiB.
There were 40,960 successes, 0 budget exhaustions, 0 proven-unwritable attempts, and 0 successes on the final allowed update. Numerical errors occurred in 0 trajectories.
The audit counted 81,920 mode-specific checkpoints and 1,208,988 committed Adam updates. It checked trace coverage, item histories, Adam counters and the recall-by-age identity.

[Accounting and incomplete record list](accounting.json)

## Scope and interpretation

The fixed Gaussian keys and independent labels measure online writing and forgetting under this protocol. The finite label budget is 4N/P. Recall efficiency counts chance-adjusted correct items per 1,000 parameters. Empirical coding gain is uncalibrated savings relative to a uniform 16-class predictor, and its expectation under the random-label protocol gives a decoder-based information lower bound. The Fano column is an accuracy-based finite-sample plug-in estimate. The experiment estimates protocol-specific retention, with five paired seeds and multiple comparisons. Treat the ranks as descriptive. The effect of Full visibility passes through all applicable attention stages. Coefficient signs support comparisons with the gain and temperature controls but can have multiple explanations.

## Data and figures

[Figure index](figure_index.md) · [Data dictionary](data_dictionary.md)

[Per-seed metrics](per_seed.csv) · [Recall summaries](recall_summary.csv) · [Write summaries](write_summary.csv) · [Write curves](write_curves.csv) · [Paired contrasts](contrasts.csv) · [Learned coefficients](coefficients.csv) · [Age summaries](age_summary.csv)
