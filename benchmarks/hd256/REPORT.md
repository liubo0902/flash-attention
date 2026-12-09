# FA3 HD256 split PR validation

Baseline compiled from upstream v2.8.2 at da6a7bd9fb6123a1821f0adfc96f2adc184fa78f. All compared builds pin Actlize to 26f785df6c3056d411a070cde6ce99981ba0de7a.

The backward upstream timing is from the preceding clean-mainline run on the original 38 workloads. Five deterministic cases also have same-card ABBA pairs.

Tests used ZW-M890P and the SM89-compatible compiler route. The original 38 BF16 training configurations use 16 query heads, 2 key-value heads, head dimension 256 and a full causal window.

Speedup divides upstream time by candidate time. Geometric mean averages log speedups. Total-time divides the sum of upstream times by the sum of candidate times. Device events time the synthetic cases. Peak allocated memory includes the tensors supplied by the caller.

## Forward

- Deterministic 1.34× geometric mean and 1.39× total-time across 19 cases. Nondeterministic 1.34× geometric mean and 1.40× total-time across 19 cases.
- CUDA Graph bitwise replay 3/3. CPU FP32 sampled precision 6/6.

| OpenOPForge workload | Phase | Matched | Geometric mean | Total-time |
| --- | --- | ---: | ---: | ---: |
| Diffusers (HD128) | fwd | 264/270 | 1.002× | 1.000× |

| Workload | Deterministic | Forward ms (upstream / opt-in) | Speedup | Peak GiB (upstream / opt-in) |
| --- | --- | ---: | ---: | ---: |
| THD 32,768 | true | 37.314 / 27.547 | 1.35× | 0.814 / 0.814 |
| THD 32,768 | false | 37.373 / 27.841 | 1.34× | 0.814 / 0.814 |
| THD 65,536 | true | 150.273 / 108.441 | 1.39× | 1.629 / 1.629 |
| THD 65,536 | false | 148.997 / 108.428 | 1.37× | 1.629 / 1.629 |
| THD 98,304 | true | 339.142 / 244.994 | 1.38× | 2.443 / 2.443 |
| THD 98,304 | false | 339.703 / 243.347 | 1.40× | 2.443 / 2.443 |
| THD 98,554 | true | 338.196 / 246.503 | 1.37× | 2.450 / 2.450 |
| THD 98,554 | false | 341.495 / 246.297 | 1.39× | 2.450 / 2.450 |
| Fixed B=1 × 2,048 | true | 0.239 / 0.223 | 1.07× | 0.051 / 0.051 |
| Fixed B=1 × 2,048 | false | 0.238 / 0.215 | 1.10× | 0.051 / 0.051 |
| Fixed B=2 × 2,049 | true | 0.440 / 0.375 | 1.17× | 0.102 / 0.102 |
| Fixed B=2 × 2,049 | false | 0.438 / 0.373 | 1.17× | 0.102 / 0.102 |
| Fixed B=2 × 131,072 | true | 1236.261 / 873.508 | 1.42× | 6.516 / 6.516 |
| Fixed B=2 × 131,072 | false | 1249.348 / 872.998 | 1.43× | 6.516 / 6.516 |
| Fixed B=2 × 131,073 | true | 1247.010 / 877.613 | 1.42× | 6.516 / 6.516 |
| Fixed B=2 × 131,073 | false | 1249.002 / 870.695 | 1.43× | 6.516 / 6.516 |
| THD 129, 513, 2,048 | true | 0.281 / 0.250 | 1.12× | 0.069 / 0.069 |
| THD 129, 513, 2,048 | false | 0.254 / 0.233 | 1.09× | 0.069 / 0.069 |
| THD 32,768, 65,536, 32,769 | true | 232.573 / 162.984 | 1.43× | 3.258 / 3.258 |
| THD 32,768, 65,536, 32,769 | false | 233.142 / 163.118 | 1.43× | 3.258 / 3.258 |
| THD 97,902 | true | 336.176 / 244.176 | 1.38× | 2.434 / 2.434 |
| THD 97,902 | false | 336.258 / 243.793 | 1.38× | 2.434 / 2.434 |
| THD 97,805 | true | 334.554 / 241.261 | 1.39× | 2.432 / 2.432 |
| THD 97,805 | false | 335.854 / 243.555 | 1.38× | 2.432 / 2.432 |
| THD 97,800 | true | 335.672 / 244.167 | 1.37× | 2.432 / 2.432 |
| THD 97,800 | false | 334.791 / 241.258 | 1.39× | 2.432 / 2.432 |
| THD 97,869 | true | 336.781 / 243.922 | 1.38× | 2.433 / 2.433 |
| THD 97,869 | false | 336.556 / 242.795 | 1.39× | 2.433 / 2.433 |
| THD 97,883 | true | 335.685 / 242.860 | 1.38× | 2.434 / 2.434 |
| THD 97,883 | false | 336.641 / 244.962 | 1.37× | 2.434 / 2.434 |
| THD 97,927 | true | 333.502 / 244.811 | 1.36× | 2.437 / 2.437 |
| THD 97,927 | false | 334.285 / 243.092 | 1.38× | 2.437 / 2.437 |
| THD 97,855 | true | 335.867 / 244.665 | 1.37× | 2.433 / 2.433 |
| THD 97,855 | false | 335.551 / 243.858 | 1.38× | 2.433 / 2.433 |
| THD 131,072 | true | 603.762 / 439.572 | 1.37× | 3.258 / 3.258 |
| THD 131,072 | false | 597.665 / 439.374 | 1.36× | 3.258 / 3.258 |
| THD 131,073 | true | 602.962 / 435.486 | 1.38× | 3.258 / 3.258 |
| THD 131,073 | false | 602.928 / 436.166 | 1.38× | 3.258 / 3.258 |

## Backward

- Deterministic 8.96× geometric mean and 9.90× total-time across 19 cases. Nondeterministic 1.39× geometric mean and 1.42× total-time across 19 cases.
- CUDA Graph bitwise replay 3/3. CPU FP32 sampled precision 16/16.
- Eager deterministic bitwise repeats 31/31.

| OpenOPForge workload | Phase | Matched | Geometric mean | Total-time |
| --- | --- | ---: | ---: | ---: |
| Training | bwd | 180/180 | 1.000× | 0.998× |
| Paged prefill | fwd | 26/26 | 1.000× | 1.000× |
| Mixed prefill/decode | fwd | 30/30 | 1.004× | 1.001× |
| Paged decode | fwd | 30/30 | 0.998× | 1.002× |

| Workload | Deterministic | Backward ms (upstream / opt-in) | Speedup | Peak GiB (upstream / opt-in) |
| --- | --- | ---: | ---: | ---: |
| THD 32,768 | true | 1099.241 / 106.621 | 10.31× | 2.573 / 2.572 |
| THD 32,768 | false | 120.379 / 86.471 | 1.39× | 2.573 / 1.758 |
| THD 65,536 | true | 4130.691 / 404.717 | 10.21× | 5.141 / 5.140 |
| THD 65,536 | false | 483.881 / 340.277 | 1.42× | 5.141 / 3.514 |
| THD 98,304 | true | 9091.177 / 904.147 | 10.05× | 7.709 / 7.709 |
| THD 98,304 | false | 1083.249 / 761.640 | 1.42× | 7.709 / 5.270 |
| THD 98,554 | true | 9172.380 / 909.095 | 10.09× | 7.729 / 7.730 |
| THD 98,554 | false | 1088.794 / 765.738 | 1.42× | 7.729 / 5.284 |
| Fixed B=1 × 2,048 | true | 5.764 / 1.550 | 3.72× | 0.110 / 0.110 |
| Fixed B=1 × 2,048 | false | 0.655 / 0.627 | 1.04× | 0.110 / 0.110 |
| Fixed B=2 × 2,049 | true | 11.915 / 1.894 | 6.29× | 0.330 / 0.223 |
| Fixed B=2 × 2,049 | false | 1.839 / 1.125 | 1.63× | 0.330 / 0.223 |
| Fixed B=2 × 131,072 | true | 32461.216 / 3196.928 | 10.15× | 14.047 / 11.422 |
| Fixed B=2 × 131,072 | false | 3821.400 / 2701.698 | 1.41× | 14.047 / 14.047 |
| Fixed B=2 × 131,073 | true | 32504.964 / 3203.106 | 10.15× | 20.557 / 11.428 |
| Fixed B=2 × 131,073 | false | 3829.100 / 2702.848 | 1.42× | 20.556 / 14.050 |
| THD 129, 513, 2,048 | true | 9.223 / 1.280 | 7.20× | 0.223 / 0.153 |
| THD 129, 513, 2,048 | false | 0.934 / 0.829 | 1.13× | 0.223 / 0.153 |
| THD 32,768, 65,536, 32,769 | true | 6363.403 / 996.028 | 6.39× | 10.283 / 7.032 |
| THD 32,768, 65,536, 32,769 | false | 725.714 / 513.749 | 1.41× | 10.283 / 7.031 |
| THD 97,902 | true | 9026.128 / 896.807 | 10.06× | 7.683 / 7.682 |
| THD 97,902 | false | 1076.174 / 755.528 | 1.42× | 7.683 / 5.251 |
| THD 97,805 | true | 8996.192 / 896.115 | 10.04× | 7.674 / 7.677 |
| THD 97,805 | false | 1073.240 / 754.570 | 1.42× | 7.674 / 5.247 |
| THD 97,800 | true | 8998.380 / 896.720 | 10.03× | 7.674 / 7.677 |
| THD 97,800 | false | 1074.570 / 754.612 | 1.42× | 7.674 / 5.246 |
| THD 97,869 | true | 9021.488 / 897.017 | 10.06× | 7.682 / 7.681 |
| THD 97,869 | false | 1075.579 / 755.514 | 1.42× | 7.682 / 5.250 |
| THD 97,883 | true | 9022.628 / 895.042 | 10.08× | 7.683 / 7.681 |
| THD 97,883 | false | 1074.862 / 755.491 | 1.42× | 7.682 / 5.251 |
| THD 97,927 | true | 9026.586 / 899.885 | 10.03× | 7.688 / 7.689 |
| THD 97,927 | false | 1076.795 / 756.487 | 1.42× | 7.688 / 5.256 |
| THD 97,855 | true | 9013.037 / 896.890 | 10.05× | 7.677 / 7.678 |
| THD 97,855 | false | 1074.946 / 754.545 | 1.42× | 7.677 / 5.248 |
| THD 131,072 | true | 16040.366 / 1601.921 | 10.01× | 10.278 / 10.277 |
| THD 131,072 | false | 1919.468 / 1350.174 | 1.42× | 10.278 / 7.026 |
| THD 131,073 | true | 16091.162 / 1603.027 | 10.04× | 10.278 / 10.282 |
| THD 131,073 | false | 1919.454 / 1351.400 | 1.42× | 10.278 / 7.027 |
