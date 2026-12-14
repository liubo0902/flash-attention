# FA3 HD256 split PR validation

## Backward #109 at 3293481

This retest on 2026-12-10 uses #109 at 32934812b12d1ab650335e9d673a4209bd8548fd and upstream v2.8.2 compiled from 01983decf4242997106bf5200df05797117f25cd. Runtime measurements used ZW-M890P with the default QSA-disabled build and the SM89-compatible compiler route.

### Packed Q and fixed-length K/V

The regression test uses BF16 causal GQA with packed Q (257, 16, 256) and fixed-length K and V (1, 257, 2, 256). The test reproduces the undefined-tensor storage error on the prior opt-in build and passes on the fixed opt-in build. Output and gradients agree with a full CPU FP32 reference. Output, LSE, dQ, dK and dV match bitwise across repeats. Autograd and the public backward operator return bitwise-identical gradients, and the public operator returns the expected eight slots.

All 18 public-operator controls passed across both determinism settings, fixed QKV, packed QKV and mixed layouts, on upstream and the fixed ON and OFF builds. The dispatch guard requires packed K/V before reading the K/V offsets. Mixed layouts use the general backward path.

The mixed-layout timing uses same-card A/B/B/A order with 41 samples per round. Each pair is upstream / fixed #109.

| Deterministic | Forward ms | Backward ms | Peak MiB |
| --- | ---: | ---: | ---: |
| true | 0.191 / 0.139 | 0.711 / 0.327 | 25.38 / 25.38 |
| false | 0.173 / 0.135 | 0.371 / 0.290 | 25.37 / 25.37 |

### Precision and determinism

68 selected pytest checks passed with the optimization enabled. This includes the new mixed-layout test and the public backward schema. The disabled build passed 18 selected checks.

All 38 original training cases passed sampled-row CPU FP32 comparisons for output, LSE and all three gradients. The largest relative L2 errors were 0.00127 for output, 1.15e-07 for LSE, 0.00426 for dQ, 0.00583 for dK and 0.00199 for dV.

All 31/31 original eager bitwise checks passed, including all seven sliding-window cases. Their tensor digests matched 12b3ff0. The ON build also passed 17/17 focused FP32 checks and 3/3 deterministic CUDA Graph cases.

In the ON build, 34 link-input objects were reused from 12b3ff0, including the HD256 and HD128 device objects. Only the C++ dispatch translation unit was rebuilt.

### Original 38 training configurations

All 38 cases use BF16 causal GQA with 16 query heads and two key-value heads. Device events record forward and backward within each training call in same-card A/B/B/A order. Peak allocated memory covers both phases and includes caller tensors. Geometric mean weights each case equally. Total-time divides the sum of upstream times by the sum of candidate times.

| Mode | Cases | Geometric mean speedup | Total-time speedup |
| --- | ---: | ---: | ---: |
| Forward control | 38 | 0.983× | 1.000× |
| Deterministic backward | 19 | 9.193× | 9.908× |
| Nondeterministic backward | 19 | 1.399× | 1.418× |

Nondeterministic packed THD (129, 513, 2048) took 0.674 ms versus 0.937 ms on upstream (1.391×). Peak allocated including inputs was 157.03 MiB versus 228.53 MiB.

Peak allocation decreased in 29 cases, matched upstream in 3, and increased in 6 by up to 4.21 MiB. Peak bytes matched 12b3ff0 in 38/38 cases. Deterministic fixed B=2 at 131,073 tokens per sequence used 11.428 GiB versus 20.557 GiB on upstream.

![FA3 HD256 backward after the mixed-layout fix](hd256-bwd.png)

| Workload | Deterministic | Forward ms (upstream / #109) | Backward ms (upstream / #109) | Backward speedup | Peak GiB (upstream / #109) |
| --- | --- | ---: | ---: | ---: | ---: |
| THD 32,768 | true | 37.325 / 37.189 | 1094.631 / 107.015 | 10.229× | 2.573 / 2.572 |
| THD 32,768 | false | 36.947 / 37.181 | 120.426 / 86.505 | 1.392× | 2.573 / 1.758 |
| THD 65,536 | true | 148.929 / 149.686 | 4137.761 / 405.846 | 10.195× | 5.141 / 5.140 |
| THD 65,536 | false | 148.956 / 150.627 | 483.818 / 340.459 | 1.421× | 5.141 / 3.514 |
| THD 98,304 | true | 335.777 / 336.292 | 9085.046 / 902.911 | 10.062× | 7.709 / 7.709 |
| THD 98,304 | false | 337.483 / 338.274 | 1083.885 / 761.757 | 1.423× | 7.709 / 5.270 |
| THD 98,554 | true | 337.526 / 337.164 | 9141.551 / 909.294 | 10.053× | 7.729 / 7.730 |
| THD 98,554 | false | 339.920 / 338.472 | 1089.655 / 765.869 | 1.423× | 7.729 / 5.284 |
| Fixed B=1 × 2,048 | true | 0.285 / 0.418 | 5.806 / 1.072 | 5.415× | 0.110 / 0.110 |
| Fixed B=1 × 2,048 | false | 0.263 / 0.297 | 0.661 / 0.677 | 0.977× | 0.110 / 0.110 |
| Fixed B=2 × 2,049 | true | 0.453 / 0.479 | 11.750 / 1.890 | 6.217× | 0.330 / 0.223 |
| Fixed B=2 × 2,049 | false | 0.496 / 0.517 | 1.840 / 1.126 | 1.635× | 0.330 / 0.223 |
| Fixed B=2 × 131,072 | true | 1243.147 / 1243.745 | 32519.007 / 3201.811 | 10.156× | 14.047 / 11.422 |
| Fixed B=2 × 131,072 | false | 1242.999 / 1232.408 | 3815.229 / 2701.769 | 1.412× | 14.047 / 14.047 |
| Fixed B=2 × 131,073 | true | 1240.598 / 1248.330 | 32512.846 / 3207.596 | 10.136× | 20.557 / 11.428 |
| Fixed B=2 × 131,073 | false | 1239.052 / 1243.000 | 3827.897 / 2703.590 | 1.416× | 20.556 / 14.050 |
| THD 129, 513, 2,048 | true | 0.299 / 0.306 | 9.144 / 1.131 | 8.088× | 0.223 / 0.153 |
| THD 129, 513, 2,048 | false | 0.295 / 0.298 | 0.937 / 0.674 | 1.391× | 0.223 / 0.153 |
| THD 32,768, 65,536, 32,769 | true | 231.509 / 230.868 | 6357.645 / 996.553 | 6.380× | 10.283 / 7.032 |
| THD 32,768, 65,536, 32,769 | false | 229.872 / 229.884 | 724.524 / 513.973 | 1.410× | 10.283 / 7.031 |
| THD 97,902 | true | 335.371 / 336.350 | 9044.853 / 897.394 | 10.079× | 7.683 / 7.682 |
| THD 97,902 | false | 335.042 / 337.373 | 1074.893 / 755.985 | 1.422× | 7.683 / 5.251 |
| THD 97,805 | true | 334.231 / 333.898 | 9006.511 / 893.981 | 10.075× | 7.674 / 7.677 |
| THD 97,805 | false | 335.016 / 335.954 | 1073.075 / 754.928 | 1.421× | 7.674 / 5.247 |
| THD 97,800 | true | 331.632 / 335.103 | 9040.230 / 895.275 | 10.098× | 7.674 / 7.677 |
| THD 97,800 | false | 333.348 / 335.965 | 1072.997 / 754.977 | 1.421× | 7.674 / 5.246 |
| THD 97,869 | true | 332.094 / 331.626 | 9037.718 / 893.872 | 10.111× | 7.682 / 7.681 |
| THD 97,869 | false | 335.046 / 337.030 | 1074.333 / 755.924 | 1.421× | 7.682 / 5.250 |
| THD 97,883 | true | 335.706 / 336.413 | 9056.555 / 899.001 | 10.074× | 7.683 / 7.681 |
| THD 97,883 | false | 334.688 / 334.942 | 1074.645 / 755.750 | 1.422× | 7.682 / 5.251 |
| THD 97,927 | true | 331.871 / 335.417 | 9052.239 / 900.520 | 10.052× | 7.688 / 7.689 |
| THD 97,927 | false | 335.836 / 336.766 | 1075.562 / 756.916 | 1.421× | 7.688 / 5.256 |
| THD 97,855 | true | 335.060 / 333.605 | 9046.510 / 897.238 | 10.083× | 7.677 / 7.678 |
| THD 97,855 | false | 334.981 / 335.005 | 1072.682 / 754.913 | 1.421× | 7.677 / 5.248 |
| THD 131,072 | true | 600.758 / 595.335 | 16035.613 / 1598.037 | 10.035× | 10.278 / 10.277 |
| THD 131,072 | false | 601.532 / 596.896 | 1918.644 / 1351.018 | 1.420× | 10.278 / 7.026 |
| THD 131,073 | true | 601.235 / 596.672 | 16090.598 / 1595.751 | 10.083× | 10.278 / 10.282 |
| THD 131,073 | false | 602.874 / 600.412 | 1918.807 / 1351.670 | 1.420× | 10.278 / 7.027 |

### Short-sequence timing follow-up

The original 38 cases include a lowest forward speedup of 0.682× for Fixed B=1 × 2,048 in deterministic mode. Five cases below 0.98× in either phase were retimed on one card with at least 31 samples per round in upstream / pre-fix / fixed / fixed / pre-fix / upstream order. The lowest retest ratios versus 12b3ff0 were 0.914× forward and 0.962× backward.

| Workload | Deterministic | Forward ms (upstream / pre-fix / fixed) | Backward ms (upstream / pre-fix / fixed) |
| --- | --- | ---: | ---: |
| Fixed B=1 × 2,048 | true | 0.297 / 0.260 / 0.281 | 5.773 / 0.942 / 0.979 |
| Fixed B=1 × 2,048 | false | 0.289 / 0.256 / 0.280 | 0.706 / 0.612 / 0.637 |
| Fixed B=2 × 2,049 | true | 0.474 / 0.450 / 0.477 | 11.659 / 1.888 / 1.892 |
| Fixed B=2 × 2,049 | false | 0.475 / 0.445 / 0.467 | 1.838 / 1.127 / 1.127 |
| THD 129, 513, 2,048 | true | 0.331 / 0.300 / 0.313 | 9.180 / 1.146 / 1.184 |

The direct fixed / pre-fix / pre-fix / fixed retest used at least 61 samples per round. Ratios versus 12b3ff0 ranged from 0.942× to 0.982× for forward and 0.973× to 1.001× for backward.

For deterministic fixed B=1 × 2,048, Asys recorded median main forward kernel time of 173.07 µs before the fix and 172.59 µs after it. The main backward kernel took 794.16 and 790.94 µs, respectively.

## OpenOPForge and ablation evidence at 12b3ff0

### OpenOPForge replay

| OpenOPForge workload | Phase | Matched | Geometric mean | Total-time |
| --- | --- | ---: | ---: | ---: |
| Training | bwd | 180/180 | 1.000× | 1.000× |
| HD128 training controls | bwd | 12/12 | 1.000× | 1.000× |
| Diffusers (HD128) | fwd | 6/6 | 1.019× | 1.011× |
| Paged prefill | fwd | 26/26 | 0.997× | 0.999× |
| Mixed prefill/decode | fwd | 30/30 | 0.998× | 0.999× |
| Paged decode | fwd | 30/30 | 0.997× | 0.991× |

All 11 cases below 0.98× in the first replay were retimed on one card in A/B/B/A order. 0 remained below 0.98× and the minimum was 0.9838×. The main table retains first-run paired timing.

| Phase | Retimed | Below 0.98× after retest | Minimum |
| --- | ---: | ---: | ---: |
| fwd | 7 | 0 | 0.9852× |
| bwd | 4 | 0 | 0.9838× |

### Short packed profiling

The compact scheduler maps only the valid per-sequence K tiles. The short packed grid fell from 768 to 384 CTAs. The current and previous opt-in kernels retain the same static count of FP32 atomic-add instructions.

| Build | CTA grid | Main kernel (µs) | Vector registers per thread | Dynamic shared memory (bytes) | Stack (bytes) | Static FP32 atomic adds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Upstream | 16 × 16 × 3 | 673.6 | 240 | 230,016 | 0 | 128 |
| #109 before compaction | 16 × 16 × 3 | 528.4 | 248 | 262,144 | 0 | 192 |
| #109 current | 16 × 24 × 1 | 505.3 | 248 | 262,144 | 0 | 192 |

ACU returned 'Device is not ready for profiling' on the current kernel. The grid and timing use Asys, and the instruction counts are static SASS counts.

### Phased dispatch ablation

The four deterministic workloads use the same full-build device objects and A/B/B/A timing. The OFF control bypasses phased dispatch and uses the existing pipelined path. Effective throughput counts ten operations per head dimension per valid causal pair.

| Workload | Phased dispatch OFF / ON (ms) | Speedup | Peak GiB (OFF / ON) | Effective TFLOPS (OFF / ON) |
| --- | ---: | ---: | ---: | ---: |
| THD 32,768 | 167.877 / 107.076 | 1.568× | 1.758 / 2.572 | 130.99 / 205.38 |
| THD 65,536 | 626.606 / 405.872 | 1.544× | 3.514 / 5.140 | 140.38 / 216.72 |
| THD 98,304 | 1373.315 / 906.911 | 1.514× | 5.270 / 7.709 | 144.11 / 218.23 |
| Fixed B=2 × 131,073 | 5009.160 / 3209.602 | 1.561× | 14.050 / 11.428 | 140.48 / 219.25 |

### Default-build timing

Five deterministic workloads use full builds in Upstream / OFF / ON / ON / OFF / Upstream order.

| Workload | Upstream / OFF / ON (ms) | OFF speedup |
| --- | ---: | ---: |
| THD 32,768 | 1100.445 / 1097.585 / 107.437 | 1.003× |
| THD 98,304 | 9077.771 / 9082.452 / 907.218 | 0.999× |
| Fixed B=1 × 2,048 | 5.735 / 5.861 / 1.300 | 0.979× |
| Fixed B=2 × 131,073 | 32532.518 / 32514.372 / 3205.763 | 1.001× |
| THD 32,768, 65,536, 32,769 | 6349.633 / 6333.648 / 995.197 | 1.003× |

The shortest default-build control, Fixed B=1 × 2,048, measured 0.979× with the opt-in disabled. The timings in this table include normal host dispatch.

## Forward #108

[PR #108](https://github.com/t-head/flash-attention-for-sail/pull/108) at [c0466a4](https://github.com/liubo0902/flash-attention/commit/c0466a4b5a21ebf63bbda66035e342cddb691016) improves all 38 original forward cases and preserves the measured forward peak in every case.

![PR 108 forward performance and skewed batches](hd256-fwd.png)

### Training matrix

The control is a clean FA3 build of `t-head/flash-attention-for-sail` at `v2.8.2@f0b5ad8`. The opt-in build uses `c0466a4` with `FLASH_ATTENTION_ENABLE_D256_TRAINING_FWD=TRUE`. Both used Actlize `6f21eb9`, the same SDK and a single ZW-M890P per measurement. The HD256 backward optimization was disabled. Both builds included HD128 and HD256 in BF16 and FP16.

The training matrix uses BF16, causal attention, 16 Q heads, 2 KV heads, head dimension 256, scale 0.0625 and one split. Timings are the median of two same-device passes in reverse order, using device events. The geometric mean weights each case equally. The total time ratio divides the sum of upstream medians by the sum of opt-in medians. Peak allocated memory includes the inputs.

| Forward cases | Faster | Geometric mean | Total time ratio | Peak allocated unchanged |
| --- | ---: | ---: | ---: | ---: |
| Deterministic | 19/19 | 1.331× | 1.395× | 19/19 |
| Non-deterministic | 19/19 | 1.332× | 1.398× | 19/19 |
| All | 38/38 | 1.331× | 1.396× | 38/38 |

| Workload | Deterministic | Upstream ms | Opt-in ms | Speedup | Peak GiB (upstream / opt-in) |
| --- | :---: | ---: | ---: | ---: | ---: |
| THD 32,768 | true | 37.654 | 27.719 | 1.358× | 0.814 / 0.814 |
| THD 32,768 | false | 37.274 | 27.725 | 1.344× | 0.814 / 0.814 |
| THD 65,536 | true | 150.862 | 108.460 | 1.391× | 1.629 / 1.629 |
| THD 65,536 | false | 150.360 | 108.367 | 1.388× | 1.629 / 1.629 |
| THD 98,304 | true | 339.415 | 245.262 | 1.384× | 2.443 / 2.443 |
| THD 98,304 | false | 339.754 | 244.886 | 1.387× | 2.443 / 2.443 |
| THD 98,554 | true | 339.944 | 246.852 | 1.377× | 2.450 / 2.450 |
| THD 98,554 | false | 339.620 | 245.802 | 1.382× | 2.450 / 2.450 |
| Fixed B=1 × 2,048 | true | 0.230 | 0.228 | 1.010× | 0.051 / 0.051 |
| Fixed B=1 × 2,048 | false | 0.230 | 0.220 | 1.045× | 0.051 / 0.051 |
| Fixed B=2 × 2,049 | true | 0.418 | 0.375 | 1.115× | 0.102 / 0.102 |
| Fixed B=2 × 2,049 | false | 0.418 | 0.380 | 1.101× | 0.102 / 0.102 |
| Fixed B=2 × 131,072 | true | 1245.763 | 872.859 | 1.427× | 6.516 / 6.516 |
| Fixed B=2 × 131,072 | false | 1246.670 | 870.015 | 1.433× | 6.516 / 6.516 |
| Fixed B=2 × 131,073 | true | 1239.092 | 871.354 | 1.422× | 6.516 / 6.516 |
| Fixed B=2 × 131,073 | false | 1248.657 | 874.414 | 1.428× | 6.516 / 6.516 |
| THD 129 + 513 + 2,048 | true | 0.253 | 0.230 | 1.099× | 0.069 / 0.069 |
| THD 129 + 513 + 2,048 | false | 0.250 | 0.231 | 1.084× | 0.069 / 0.069 |
| THD 32,768 + 65,536 + 32,769 | true | 232.529 | 163.156 | 1.425× | 3.258 / 3.258 |
| THD 32,768 + 65,536 + 32,769 | false | 232.287 | 163.093 | 1.424× | 3.258 / 3.258 |
| THD 97,902 | true | 336.396 | 245.891 | 1.368× | 2.434 / 2.434 |
| THD 97,902 | false | 336.828 | 244.114 | 1.380× | 2.434 / 2.434 |
| THD 97,805 | true | 335.564 | 244.275 | 1.374× | 2.432 / 2.432 |
| THD 97,805 | false | 336.026 | 245.539 | 1.369× | 2.432 / 2.432 |
| THD 97,800 | true | 333.171 | 242.086 | 1.376× | 2.432 / 2.432 |
| THD 97,800 | false | 332.678 | 240.974 | 1.381× | 2.432 / 2.432 |
| THD 97,869 | true | 333.106 | 244.207 | 1.364× | 2.433 / 2.433 |
| THD 97,869 | false | 336.926 | 242.612 | 1.389× | 2.433 / 2.433 |
| THD 97,883 | true | 332.959 | 241.497 | 1.379× | 2.434 / 2.434 |
| THD 97,883 | false | 336.854 | 245.463 | 1.372× | 2.434 / 2.434 |
| THD 97,927 | true | 337.276 | 245.876 | 1.372× | 2.437 / 2.437 |
| THD 97,927 | false | 336.326 | 243.072 | 1.384× | 2.437 / 2.437 |
| THD 97,855 | true | 336.197 | 243.226 | 1.382× | 2.433 / 2.433 |
| THD 97,855 | false | 333.853 | 242.483 | 1.377× | 2.433 / 2.433 |
| THD 131,072 | true | 602.372 | 438.158 | 1.375× | 3.258 / 3.258 |
| THD 131,072 | false | 598.738 | 438.967 | 1.364× | 3.258 / 3.258 |
| THD 131,073 | true | 605.171 | 435.113 | 1.391× | 3.258 / 3.258 |
| THD 131,073 | false | 604.047 | 435.873 | 1.386× | 3.258 / 3.258 |

### Short queries and skewed packed batches

The dispatch uses batch size, maximum lengths and total row counts already available to the host. When short queries leave most of a tile unused, automatic PackGQA can use the existing persistent schedule. The four-team kernel remains useful if the longest segment supplies enough complete tiles and the remaining segments average 32–64 rows. No device-to-host read of cumulative lengths is needed.

The table reports CUDA Graph forward time in microseconds. The upstream and opt-in columns come from the new builds. The earlier PR column uses the same-device measurements at `4c803e2`. Each build ran two passes of 25 samples per case. The five cases average 1.090× versus upstream and 0.999× versus the earlier PR. The time saved applies to forward only.

| Packed THD segments | Upstream (µs) | Earlier PR (µs) | This revision (µs) | vs upstream |
| --- | ---: | ---: | ---: | ---: |
| 63 × 64 + 1,536 | 190.28 | 176.08 | 175.93 | 1.082× |
| 63 × 32 + 2,048 | 225.05 | 206.62 | 206.80 | 1.088× |
| 63 × 64 + 2,048 | 255.82 | 231.56 | 232.35 | 1.101× |
| 255 × 32 + 4,096 | 792.46 | 731.64 | 731.38 | 1.084× |
| 255 × 64 + 4,096 | 912.02 | 833.19 | 832.98 | 1.095× |

In a three-pass sweep over 216 single-long-segment configurations, the count below 0.95× relative to `4c803e2` went from five in the intermediate dispatch to zero. The minimum was 0.955×. On the two-pass Graph comparison, 28 fixed and variable-length short-query cases averaged 1.947× versus `4c803e2`. Six batches with 127 or 255 three-token segments and a long segment averaged 1.415×.

### Validation and scope

- The upstream and opt-in builds each passed 51 selected tests. The selection includes the HD128 backward sequence-length coverage from upstream.
- On all 38 training cases, the maximum relative L2 error against sampled FP32 reference rows was 0.001373 for output and 1.19e-7 for log-sum-exp (LSE). All 19 deterministic forward cases repeated bitwise. The 38 output and LSE hashes match the pre-merge candidate tested on `6c0088f`.
- All 70 full CPU FP32 cases passed for output, LSE and dQ/dK/dV, including the 28 short-query cases and the five skewed batches in both long-segment orders. All 70 also repeated bitwise. For each of the five skewed batches, three inputs repeated 16 times each with bitwise-identical output, LSE and gradients that matched the earlier PR at `4c803e2`.

The 216-case packed sweep is a fixed set. The dispatch cannot distinguish distributions with identical host metadata. In a separate pre-merge stress sweep, two synthetic batches with several short spikes were 5–7% slower than the intermediate dispatch while matching `4c803e2`. Of 840 stress cases, 232 were below 0.95× versus `4c803e2` on unchanged routes.

This PR leaves backward kernels unchanged. Determinism results for the target cases do not cover every backward layout. Earlier broad testing reproduced backward differences for local windows and mixed layouts, including dK/dV accuracy failures with B=2 packed Q and fixed K/V. A separate sliding-window probe on the merged revision still showed dQ bit differences. The measured speedups are specific to ZW-M890P.

### OpenOPForge

OpenOPForge `36b62b3` replayed the same 16 list shards on both builds with ASys. The training list does not include the target 16/2 head ratio. The totals below use all first-pass results, including the slowest cases.

| OpenOPForge forward workload | Cases | Geometric mean | Total time ratio |
| --- | ---: | ---: | ---: |
| Training | 180 | 0.998× | 0.999× |
| HD128 Diffusers | 264 | 0.999× | 1.000× |
| Paged prefill | 26 | 0.999× | 0.998× |
| Mixed prefill/decode | 42 | 1.005× | 1.002× |
| Paged decode | 72 | 1.000× | 1.002× |
| All | 584 | 0.999× | 1.000× |

[Earlier forward ablation, default-build timings and watchlist rechecks](https://github.com/liubo0902/flash-attention/blob/cb715bb0fc358d0edce5ed89ac50fc2eb09ae670/benchmarks/hd256/sdk-sync/REPORT.md#forward-108)
