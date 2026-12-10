# FA3 HD256 split PR validation

Backward evidence was refreshed on 2026-12-10 using #109 at 12b3ff050b69b73cb6b6d583ccf0852671383fe4 and upstream v2.8.2 at 01983decf4242997106bf5200df05797117f25cd. All builds pin Actlize to 6f21eb9206629c0abd1bee454157a1958ba7a9fe. Runtime measurements used ZW-M890P and the SM89-compatible compiler route.

The 38 synthetic training cases use BF16, 16 query heads, two key-value heads, head dimension 256 and full causal attention. The benchmark calls the FlashAttention operator and measures the forward and backward portions with device events. It reports the median of the same-card A/B/B/A rounds and the maximum allocated memory during the forward/backward call, including caller inputs. OpenOPForge replays the public Python operator/autograd path with the full builds and alternates pair order. Its latency comes from Asys operator time.

Speedup divides upstream time by candidate time. Geometric mean averages log speedups. Total-time divides the sum of upstream times by the sum of candidate times.

## Backward #109

Across 19 deterministic workloads, backward speedup was **9.11×** geometric mean and **9.92×** total-time. Across 19 nondeterministic workloads, it was **1.44×** geometric mean and **1.46×** total-time.

Nondeterministic packed THD (129, 513, 2048) took **0.690 ms** versus **0.974 ms** on upstream (**1.412×**). Peak allocated memory including inputs was **157.03 MiB** versus **228.53 MiB**.

Peak allocated memory decreased in 29 of 38 cases, matched upstream in 3, and increased in 6 by up to 4.21 MiB. Peak bytes matched the preceding run of this head in 38/38 cases.

![Current FA3 HD256 backward performance on ZW-M890P](hd256-bwd.png)

### Original 38 training configurations

The forward portion of the same 38 training calls measured 1.007× geometric mean and 1.000× total-time versus upstream.

| Workload | Deterministic | Backward ms (upstream / #109) | Speedup | Peak GiB (upstream / #109) | Forward ms (upstream / #109) |
| --- | --- | ---: | ---: | ---: | ---: |
| THD 32,768 | true | 1098.809 / 106.913 | 10.278× | 2.573 / 2.572 | 37.331 / 37.046 |
| THD 32,768 | false | 120.700 / 86.499 | 1.395× | 2.573 / 1.758 | 37.201 / 37.130 |
| THD 65,536 | true | 4134.554 / 406.801 | 10.164× | 5.141 / 5.140 | 148.979 / 149.943 |
| THD 65,536 | false | 483.687 / 340.353 | 1.421× | 5.141 / 3.514 | 149.410 / 148.171 |
| THD 98,304 | true | 9102.611 / 906.538 | 10.041× | 7.709 / 7.709 | 337.598 / 337.471 |
| THD 98,304 | false | 1083.653 / 775.068 | 1.398× | 7.709 / 5.270 | 338.508 / 333.446 |
| THD 98,554 | true | 9165.553 / 907.099 | 10.104× | 7.729 / 7.730 | 340.019 / 336.984 |
| THD 98,554 | false | 1089.214 / 765.804 | 1.422× | 7.729 / 5.284 | 339.117 / 336.876 |
| Fixed B=1 × 2,048 | true | 5.797 / 1.024 | 5.660× | 0.110 / 0.110 | 0.313 / 0.328 |
| Fixed B=1 × 2,048 | false | 0.702 / 0.661 | 1.063× | 0.110 / 0.110 | 0.299 / 0.296 |
| Fixed B=2 × 2,049 | true | 11.722 / 2.299 | 5.099× | 0.330 / 0.223 | 0.484 / 0.484 |
| Fixed B=2 × 2,049 | false | 1.880 / 1.162 | 1.618× | 0.330 / 0.223 | 0.524 / 0.521 |
| Fixed B=2 × 131,072 | true | 32558.954 / 3190.517 | 10.205× | 14.047 / 11.422 | 1241.816 / 1236.694 |
| Fixed B=2 × 131,072 | false | 3818.180 / 2702.532 | 1.413× | 14.047 / 14.047 | 1242.401 / 1243.927 |
| Fixed B=2 × 131,073 | true | 32602.571 / 3212.923 | 10.147× | 20.557 / 11.428 | 1241.319 / 1246.393 |
| Fixed B=2 × 131,073 | false | 3832.004 / 2703.516 | 1.417× | 20.556 / 14.050 | 1234.039 / 1243.530 |
| THD 129, 513, 2,048 | true | 9.211 / 1.158 | 7.952× | 0.223 / 0.153 | 0.339 / 0.300 |
| THD 129, 513, 2,048 | false | 0.974 / 0.690 | 1.412× | 0.223 / 0.153 | 0.330 / 0.294 |
| THD 32,768, 65,536, 32,769 | true | 6345.922 / 996.177 | 6.370× | 10.283 / 7.032 | 231.047 / 231.331 |
| THD 32,768, 65,536, 32,769 | false | 725.511 / 513.922 | 1.412× | 10.283 / 7.031 | 229.683 / 230.200 |
| THD 97,902 | true | 9058.845 / 895.353 | 10.118× | 7.683 / 7.682 | 333.819 / 333.627 |
| THD 97,902 | false | 1075.428 / 755.959 | 1.423× | 7.683 / 5.251 | 335.146 / 335.277 |
| THD 97,805 | true | 9040.489 / 897.677 | 10.071× | 7.674 / 7.677 | 334.749 / 334.396 |
| THD 97,805 | false | 1072.913 / 754.915 | 1.421× | 7.674 / 5.247 | 333.664 / 332.254 |
| THD 97,800 | true | 9026.503 / 897.893 | 10.053× | 7.674 / 7.677 | 334.534 / 331.586 |
| THD 97,800 | false | 1073.522 / 755.040 | 1.422× | 7.674 / 5.246 | 332.198 / 335.464 |
| THD 97,869 | true | 9037.469 / 898.454 | 10.059× | 7.682 / 7.681 | 334.868 / 335.104 |
| THD 97,869 | false | 1767.054 / 755.837 | 2.338× | 7.682 / 5.250 | 335.978 / 335.284 |
| THD 97,883 | true | 9037.311 / 899.819 | 10.043× | 7.683 / 7.681 | 334.043 / 335.189 |
| THD 97,883 | false | 1075.864 / 755.804 | 1.423× | 7.682 / 5.251 | 335.285 / 332.705 |
| THD 97,927 | true | 9054.730 / 897.081 | 10.094× | 7.688 / 7.689 | 335.529 / 332.713 |
| THD 97,927 | false | 1076.458 / 756.939 | 1.422× | 7.688 / 5.256 | 332.578 / 336.693 |
| THD 97,855 | true | 9027.847 / 898.136 | 10.052× | 7.677 / 7.678 | 334.752 / 334.302 |
| THD 97,855 | false | 1074.073 / 754.896 | 1.423× | 7.677 / 5.248 | 334.690 / 333.221 |
| THD 131,072 | true | 16065.971 / 1593.134 | 10.085× | 10.278 / 10.277 | 598.697 / 593.081 |
| THD 131,072 | false | 1914.586 / 1351.350 | 1.417× | 10.278 / 7.026 | 595.516 / 602.157 |
| THD 131,073 | true | 16083.431 / 1599.090 | 10.058× | 10.278 / 10.282 | 601.396 / 600.356 |
| THD 131,073 | false | 1920.101 / 1351.830 | 1.420× | 10.278 / 7.027 | 604.310 / 604.293 |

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

### Precision, determinism and HD128

- #109 with the opt-in enabled passed 67 pytest checks, 17/17 focused CPU FP32 references, 31/31 eager bitwise repeats and 3/3 deterministic CUDA Graph cases. The 31 repeated cases cover 19 full-window training, seven sliding-window and five dispatch and boundary cases. Their output and gradient digests matched the previous run of this head.
- #108 and #109 enabled together passed 71 pytest checks, 17/17 focused CPU FP32 references, 31/31 eager bitwise repeats and 3/3 deterministic CUDA Graph cases.
- With the backward opt-in disabled, 18 pytest checks passed and 49 opt-in cases were skipped.
- All 38 training cases passed the CPU FP32 comparison for output, LSE and all three gradients. This sweep uses sampled query and key rows. Maximum relative L2 across the 38 cases was 0.00127 for output, 1.15e-07 for LSE, 0.00426 for dQ, 0.00583 for dK and 0.00199 for dV.
- The nondeterministic packed path passed three CUDA Graph replays with varying device-side offsets, including a zero-length packed member. The worst gradient relative L2 against the eager results was 1.68e-05.

All 16 audited HD128 BF16/FP16 forward and backward objects matched upstream SASS and resource records. In 16 runtime cases, the 64 tensors that repeated bitwise on upstream also matched upstream bitwise in #109 and in the combined build. Peak allocated bytes matched upstream in 16/16. The same two HD128 sliding-window MQA softcap cases (BF16 and FP16) showed dK/dV repeat differences on upstream, #109 and the combined build.

All 17 selected translation-unit builds passed, including native dual-architecture, trimmed, Holmes and HLLM raw-address configurations. Runtime tests used ZW-M890P with QSA disabled.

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

This section records the separate published #108 run at d76543d382f74b3b7dcacb5525bdd606868f4dee.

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

### Forward scheduling ablation

| Forward workload | Early Q/K only / late Q/K (ms) | Speedup | Peak GiB | Effective TFLOPS |
| --- | ---: | ---: | ---: | ---: |
| THD 32,768 | 28.113 / 27.465 | 1.024× | 0.814 / 0.814 | 312.89 / 320.28 |
| THD 65,536 | 111.207 / 108.700 | 1.023× | 1.629 / 1.629 | 316.39 / 323.69 |
| THD 98,304 | 249.364 / 243.622 | 1.024× | 2.443 / 2.443 | 317.47 / 324.95 |
| Fixed B=2 × 131,073 | 884.178 / 864.603 | 1.023× | 6.516 / 6.516 | 318.35 / 325.56 |

The inspected four-team forward kernels use 256 vector registers, 256 scalar registers and zero stack bytes in both builds. The early-only build emits three variants and the build with both schedules emits six.

### Forward default-build timing

| Phase | Workload | Upstream / OFF / ON (ms) | OFF speedup |
| --- | --- | ---: | ---: |
| fwd | thd gqa 32768 | 37.482 / 37.424 / 27.805 | 1.002× |
| fwd | thd gqa 98304 | 340.840 / 339.339 / 243.214 | 1.004× |
| fwd | fixed b1 2048 | 0.249 / 0.238 / 0.220 | 1.047× |
| fwd | fixed b2 131073 | 1250.571 / 1248.280 / 864.900 | 1.002× |
| fwd | thd packed total 131073 | 232.491 / 233.345 / 163.177 | 0.996× |

The earlier forward tail retest covered 27 OpenOPForge cases. Two measured below 0.98× after retesting, a mixed prefill/decode case at 0.9718× and a paged decode case at 0.9768×.
