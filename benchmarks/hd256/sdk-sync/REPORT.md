# FA3 HD256 split PR validation

Baseline compiled from upstream v2.8.2 at 01983decf4242997106bf5200df05797117f25cd. All compared builds pin Actlize to 6f21eb9206629c0abd1bee454157a1958ba7a9fe.

The 38 synthetic training cases use same-card A/B/B/A timing with builds restricted to BF16 HD256 training. The compatibility tests, feature ablations and OpenOPForge replay use full SM89-compatible builds of the current split PRs and upstream. OpenOPForge batch pairs alternate variant order and use Asys operator time.

Tests used ZW-M890P and the SM89-compatible compiler route. The original 38 BF16 training configurations use 16 query heads, 2 key-value heads, head dimension 256 and a full causal window.

Speedup divides upstream time by candidate time. Geometric mean averages log speedups. Total-time divides the sum of upstream times by the sum of candidate times. Device events time the synthetic cases. Peak allocated memory includes the tensors supplied by the caller.

## Forward

- Deterministic 1.35× geometric mean and 1.40× total-time across 19 cases. Nondeterministic 1.35× geometric mean and 1.40× total-time across 19 cases.
- Eager deterministic bitwise repeats 19/19.
- The full OFF and ON builds each passed 21 selected tests. The ON build passed 3/3 CUDA Graph replays and 6/6 CPU FP32 reference cases, with sampled rows for long sequences.

| OpenOPForge workload | Phase | Matched | Geometric mean | Total-time |
| --- | --- | ---: | ---: | ---: |
| Training | fwd | 180/180 | 1.001× | 1.001× |
| Diffusers (HD128) | fwd | 264/264 | 0.999× | 1.000× |
| Paged prefill | fwd | 26/26 | 1.001× | 1.002× |
| Mixed prefill/decode | fwd | 42/42 | 1.000× | 0.999× |
| Paged decode | fwd | 72/72 | 0.997× | 1.000× |

| Workload | Deterministic | Forward ms (upstream / opt-in) | Speedup | Peak GiB (upstream / opt-in) |
| --- | --- | ---: | ---: | ---: |
| THD 32,768 | true | 37.874 / 27.782 | 1.36× | 0.814 / 0.814 |
| THD 32,768 | false | 37.777 / 27.695 | 1.36× | 0.814 / 0.814 |
| THD 65,536 | true | 149.527 / 108.788 | 1.37× | 1.629 / 1.629 |
| THD 65,536 | false | 150.549 / 108.789 | 1.38× | 1.629 / 1.629 |
| THD 98,304 | true | 339.117 / 245.557 | 1.38× | 2.443 / 2.443 |
| THD 98,304 | false | 339.280 / 243.248 | 1.39× | 2.443 / 2.443 |
| THD 98,554 | true | 341.725 / 245.334 | 1.39× | 2.450 / 2.450 |
| THD 98,554 | false | 340.751 / 245.574 | 1.39× | 2.450 / 2.450 |
| Fixed B=1 × 2,048 | true | 0.244 / 0.205 | 1.19× | 0.051 / 0.051 |
| Fixed B=1 × 2,048 | false | 0.234 / 0.206 | 1.14× | 0.051 / 0.051 |
| Fixed B=2 × 2,049 | true | 0.413 / 0.353 | 1.17× | 0.102 / 0.102 |
| Fixed B=2 × 2,049 | false | 0.433 / 0.357 | 1.21× | 0.102 / 0.102 |
| Fixed B=2 × 131,072 | true | 1244.549 / 873.262 | 1.43× | 6.516 / 6.516 |
| Fixed B=2 × 131,072 | false | 1246.699 / 872.613 | 1.43× | 6.516 / 6.516 |
| Fixed B=2 × 131,073 | true | 1247.894 / 870.520 | 1.43× | 6.516 / 6.516 |
| Fixed B=2 × 131,073 | false | 1249.174 / 871.837 | 1.43× | 6.516 / 6.516 |
| THD 129, 513, 2,048 | true | 0.274 / 0.240 | 1.14× | 0.069 / 0.069 |
| THD 129, 513, 2,048 | false | 0.264 / 0.246 | 1.07× | 0.069 / 0.069 |
| THD 32,768, 65,536, 32,769 | true | 231.918 / 163.096 | 1.42× | 3.258 / 3.258 |
| THD 32,768, 65,536, 32,769 | false | 233.838 / 163.115 | 1.43× | 3.258 / 3.258 |
| THD 97,902 | true | 335.964 / 243.269 | 1.38× | 2.434 / 2.434 |
| THD 97,902 | false | 335.830 / 243.059 | 1.38× | 2.434 / 2.434 |
| THD 97,805 | true | 332.659 / 242.425 | 1.37× | 2.432 / 2.432 |
| THD 97,805 | false | 334.957 / 242.941 | 1.38× | 2.432 / 2.432 |
| THD 97,800 | true | 335.095 / 242.470 | 1.38× | 2.432 / 2.432 |
| THD 97,800 | false | 335.435 / 243.041 | 1.38× | 2.432 / 2.432 |
| THD 97,869 | true | 336.076 / 244.175 | 1.38× | 2.433 / 2.433 |
| THD 97,869 | false | 332.807 / 241.841 | 1.38× | 2.433 / 2.433 |
| THD 97,883 | true | 335.972 / 244.941 | 1.37× | 2.434 / 2.434 |
| THD 97,883 | false | 335.781 / 244.810 | 1.37× | 2.434 / 2.434 |
| THD 97,927 | true | 336.058 / 244.057 | 1.38× | 2.437 / 2.437 |
| THD 97,927 | false | 336.540 / 244.438 | 1.38× | 2.437 / 2.437 |
| THD 97,855 | true | 332.789 / 243.056 | 1.37× | 2.433 / 2.433 |
| THD 97,855 | false | 334.510 / 242.801 | 1.38× | 2.433 / 2.433 |
| THD 131,072 | true | 601.896 / 437.847 | 1.37× | 3.258 / 3.258 |
| THD 131,072 | false | 597.669 / 439.519 | 1.36× | 3.258 / 3.258 |
| THD 131,073 | true | 603.745 / 436.036 | 1.38× | 3.258 / 3.258 |
| THD 131,073 | false | 604.180 / 436.370 | 1.38× | 3.258 / 3.258 |

## Backward

- Deterministic 9.15× geometric mean and 9.93× total-time across 19 cases. Nondeterministic 1.42× geometric mean and 1.42× total-time across 19 cases.
- The full OFF build passed 18 selected tests and skipped the 49 opt-in cases. The full ON build passed all 67 selected tests, all 31 eager bitwise repeat checks including seven sliding-window cases, and all three CUDA Graph replays. All 16 CPU FP32 reference cases passed, with sampled rows for long sequences.

| OpenOPForge workload | Phase | Matched | Geometric mean | Total-time |
| --- | --- | ---: | ---: | ---: |
| Training | bwd | 180/180 | 0.999× | 0.999× |
| Diffusers (HD128) | fwd | 6/6 | 1.005× | 0.996× |
| Paged prefill | fwd | 26/26 | 0.998× | 0.999× |
| Mixed prefill/decode | fwd | 30/30 | 1.000× | 1.000× |
| Paged decode | fwd | 30/30 | 1.000× | 1.002× |
| Training controls (HD128) | bwd | 12/12 | 0.999× | 0.995× |

| Workload | Deterministic | Backward ms (upstream / opt-in) | Speedup | Peak GiB (upstream / opt-in) |
| --- | --- | ---: | ---: | ---: |
| THD 32,768 | true | 1101.218 / 107.031 | 10.29× | 2.573 / 2.572 |
| THD 32,768 | false | 120.552 / 86.505 | 1.39× | 2.573 / 1.758 |
| THD 65,536 | true | 4151.247 / 405.925 | 10.23× | 5.141 / 5.140 |
| THD 65,536 | false | 483.245 / 340.475 | 1.42× | 5.141 / 3.514 |
| THD 98,304 | true | 9139.988 / 904.051 | 10.11× | 7.709 / 7.709 |
| THD 98,304 | false | 1084.063 / 761.962 | 1.42× | 7.709 / 5.270 |
| THD 98,554 | true | 9186.879 / 910.926 | 10.09× | 7.729 / 7.730 |
| THD 98,554 | false | 1090.830 / 765.770 | 1.42× | 7.729 / 5.284 |
| Fixed B=1 × 2,048 | true | 5.850 / 1.008 | 5.80× | 0.110 / 0.110 |
| Fixed B=1 × 2,048 | false | 0.789 / 0.625 | 1.26× | 0.110 / 0.110 |
| Fixed B=2 × 2,049 | true | 11.928 / 1.894 | 6.30× | 0.330 / 0.223 |
| Fixed B=2 × 2,049 | false | 1.952 / 1.130 | 1.73× | 0.330 / 0.223 |
| Fixed B=2 × 131,072 | true | 32595.336 / 3204.841 | 10.17× | 14.047 / 11.422 |
| Fixed B=2 × 131,072 | false | 3814.849 / 2702.359 | 1.41× | 14.047 / 14.047 |
| Fixed B=2 × 131,073 | true | 32614.985 / 3206.451 | 10.17× | 20.557 / 11.428 |
| Fixed B=2 × 131,073 | false | 3830.215 / 2703.552 | 1.42× | 20.556 / 14.050 |
| THD 129, 513, 2,048 | true | 9.644 / 1.461 | 6.60× | 0.223 / 0.153 |
| THD 129, 513, 2,048 | false | 1.226 / 0.923 | 1.33× | 0.223 / 0.153 |
| THD 32,768, 65,536, 32,769 | true | 6369.774 / 996.428 | 6.39× | 10.283 / 7.032 |
| THD 32,768, 65,536, 32,769 | false | 725.990 / 514.012 | 1.41× | 10.283 / 7.031 |
| THD 97,902 | true | 9067.498 / 895.409 | 10.13× | 7.683 / 7.682 |
| THD 97,902 | false | 1074.006 / 755.807 | 1.42× | 7.683 / 5.251 |
| THD 97,805 | true | 9073.871 / 897.487 | 10.11× | 7.674 / 7.677 |
| THD 97,805 | false | 1072.757 / 754.906 | 1.42× | 7.674 / 5.247 |
| THD 97,800 | true | 9035.988 / 897.304 | 10.07× | 7.674 / 7.677 |
| THD 97,800 | false | 1073.619 / 755.033 | 1.42× | 7.674 / 5.246 |
| THD 97,869 | true | 9068.406 / 896.614 | 10.11× | 7.682 / 7.681 |
| THD 97,869 | false | 1073.563 / 755.803 | 1.42× | 7.682 / 5.250 |
| THD 97,883 | true | 9063.070 / 895.368 | 10.12× | 7.683 / 7.681 |
| THD 97,883 | false | 1074.650 / 756.037 | 1.42× | 7.682 / 5.251 |
| THD 97,927 | true | 9067.004 / 902.610 | 10.05× | 7.688 / 7.689 |
| THD 97,927 | false | 1074.686 / 756.835 | 1.42× | 7.688 / 5.256 |
| THD 97,855 | true | 9034.787 / 898.662 | 10.05× | 7.677 / 7.678 |
| THD 97,855 | false | 1072.667 / 754.917 | 1.42× | 7.677 / 5.248 |
| THD 131,072 | true | 16103.677 / 1600.764 | 10.06× | 10.278 / 10.277 |
| THD 131,072 | false | 1915.883 / 1351.441 | 1.42× | 10.278 / 7.026 |
| THD 131,073 | true | 16093.830 / 1599.409 | 10.06× | 10.278 / 10.282 |
| THD 131,073 | false | 1916.837 / 1352.127 | 1.42× | 10.278 / 7.027 |

## Compatibility checks

The separate backward interface build passed both compatibility tests.

The physical comparison of the audited BF16 HD128 forward object matched all 111 kernel resource records. The HD128 backward comparison found three of 84 SM89 records with eight additional vector registers and matching stack sizes. On the current SDK, all 34 selected translation-unit builds passed, including the native dual-architecture, trimmed, Holmes and HLLM raw-address configurations. Runtime validation used ZW-M890P.

The runtime matrix covers the default QSA-disabled configuration. The 14 selected QSA cases in each build require the QSA-enabled configuration.

## Feature ablation on full builds

The four deterministic shapes were timed in same-card A/B/B/A order. Each table reports the ablated configuration followed by the enabled configuration. Effective throughput counts the causal query/key pairs and uses four operations per head dimension for forward and ten for backward.

| Forward workload | Early Q/K only / late Q/K (ms) | Speedup | Peak GiB | Effective TFLOPS |
| --- | ---: | ---: | ---: | ---: |
| THD 32,768 | 28.113 / 27.465 | 1.024× | 0.814 / 0.814 | 312.89 / 320.28 |
| THD 65,536 | 111.207 / 108.700 | 1.023× | 1.629 / 1.629 | 316.39 / 323.69 |
| THD 98,304 | 249.364 / 243.622 | 1.024× | 2.443 / 2.443 | 317.47 / 324.95 |
| Fixed B=2 × 131,073 | 884.178 / 864.603 | 1.023× | 6.516 / 6.516 | 318.35 / 325.56 |

The inspected four-team forward kernels use 256 vector registers, 256 scalar registers and zero stack bytes in both builds. The early-only build emits three variants and the build with both schedules emits six.

| Backward workload | Full ordered partitions / phased (ms) | Speedup | Peak GiB | Effective TFLOPS |
| --- | ---: | ---: | ---: | ---: |
| THD 32,768 | 167.632 / 106.618 | 1.572× | 1.758 / 2.572 | 131.19 / 206.26 |
| THD 65,536 | 626.989 / 405.489 | 1.546× | 3.514 / 5.140 | 140.29 / 216.93 |
| THD 98,304 | 1372.847 / 906.049 | 1.515× | 5.270 / 7.709 | 144.16 / 218.44 |
| Fixed B=2 × 131,073 | 5016.812 / 3196.388 | 1.570× | 14.050 / 11.428 | 140.27 / 220.16 |

The backward ablation changes only the host dispatch and links the same device objects. The phased workspace raises peak allocation on these single-sequence THD shapes relative to full ordered partitions and reduces the peak on the fixed two-sequence workload.

## Default-build timing controls

Five deterministic workloads use full builds in Upstream / OFF / ON / ON / OFF / Upstream order.

| Phase | Workload | Upstream / OFF / ON (ms) | OFF speedup |
| --- | --- | ---: | ---: |
| fwd | thd gqa 32768 | 37.482 / 37.424 / 27.805 | 1.002× |
| fwd | thd gqa 98304 | 340.840 / 339.339 / 243.214 | 1.004× |
| fwd | fixed b1 2048 | 0.249 / 0.238 / 0.220 | 1.047× |
| fwd | fixed b2 131073 | 1250.571 / 1248.280 / 864.900 | 1.002× |
| fwd | thd packed total 131073 | 232.491 / 233.345 / 163.177 | 0.996× |
| bwd | thd gqa 32768 | 1102.457 / 1098.488 / 106.627 | 1.004× |
| bwd | thd gqa 98304 | 9093.601 / 9107.439 / 901.167 | 0.998× |
| bwd | fixed b1 2048 | 6.148 / 6.243 / 1.263 | 0.985× |
| bwd | fixed b2 131073 | 32530.401 / 32599.863 / 3187.480 | 0.998× |
| bwd | thd packed total 131073 | 6347.630 / 6353.436 / 993.900 | 0.999× |

## OpenOPForge tail retests

Each case below 0.98× in the first replay was retimed on one card in A/B/B/A order. The main replay tables retain the first-run paired timings.

| Replay subset | Retimed | Below 0.98× after retest | Minimum |
| --- | ---: | ---: | ---: |
| Forward | 27 | 2 | 0.9718× |
| Backward | 5 | 0 | 0.9851× |
| Backward PR forward controls | 5 | 0 | 1.0057× |

The two remaining forward cases are a mixed prefill/decode case at 0.9718× and a paged decode case at 0.9768×.
