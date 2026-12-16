# HD256 forward on ZW-M890P

[PR #108](https://github.com/t-head/flash-attention-for-sail/pull/108) · [Tested revision](https://github.com/liubo0902/flash-attention/commit/240a8eb6c10f4fe076655e025c962b87c05a1667) · [Upstream](https://github.com/t-head/flash-attention-for-sail/commit/f0b5ad8ea82bffc25ce551a698317c30b533ad14)

16 December 2026. Build with `FLASH_ATTENTION_ENABLE_D256_TRAINING_FWD=TRUE` and `FLASH_ATTENTION_ENABLE_D256_TRAINING_BWD=FALSE`. Both builds use SM89, Actlize 6f21eb9, HGGC 13.3 and PyTorch 2.11. The test extension SHA-256 is `1d6bc33d00f69d0dddda089848ab8ce10fc4f1069b433506e97f982b26f7a80d`.

![Training matrix and GQA watchlist speedups](forward.png)

## Forward training matrix

Each cell gives upstream ms / PR ms / common peak allocated GiB. The two peak byte counts match for every configuration. Inputs include the live dOut tensor. No backward execution is timed in this matrix.

Causal BF16 GQA, 16 Q heads and 2 KV heads, D=256, no dropout, scale 0.0625, one split. Two warmups per case precede device-event sampling. Each pass takes the median of 3 samples for long cases and more samples for short inputs. The table uses the median of two passes in opposite orders on the same card.

| Layout and lengths | Deterministic on | Deterministic off |
| --- | ---: | ---: |
| THD 32,768 | 37.319 / 27.153 / 0.814 | 37.119 / 27.109 / 0.814 |
| THD 65,536 | 147.815 / 110.577 / 1.629 | 147.828 / 110.016 / 1.629 |
| THD 98,304 | 334.063 / 243.701 / 2.443 | 337.277 / 253.288 / 2.443 |
| THD 98,554 | 337.800 / 249.850 / 2.450 | 337.138 / 254.019 / 2.450 |
| Fixed 1 × 2,048 | 0.217 / 0.202 / 0.051 | 0.217 / 0.202 / 0.051 |
| Fixed 2 × 2,049 | 0.400 / 0.353 / 0.102 | 0.406 / 0.359 / 0.102 |
| Fixed 2 × 131,072 | 1235.850 / 894.730 / 6.516 | 1233.746 / 892.657 / 6.516 |
| Fixed 2 × 131,073 | 1239.441 / 894.449 / 6.516 | 1242.576 / 892.958 / 6.516 |
| THD 129 + 513 + 2,048 | 0.240 / 0.214 / 0.069 | 0.239 / 0.213 / 0.069 |
| THD 32,768 + 65,536 + 32,769 | 232.060 / 170.150 / 3.258 | 230.728 / 169.940 / 3.258 |
| THD 97,902 | 334.349 / 249.886 / 2.434 | 334.448 / 247.448 / 2.434 |
| THD 97,805 | 334.764 / 247.255 / 2.432 | 333.695 / 247.828 / 2.432 |
| THD 97,800 | 334.076 / 245.264 / 2.432 | 334.453 / 249.123 / 2.432 |
| THD 97,869 | 334.714 / 250.140 / 2.433 | 334.468 / 248.774 / 2.433 |
| THD 97,883 | 334.659 / 249.382 / 2.434 | 334.459 / 248.950 / 2.434 |
| THD 97,927 | 334.933 / 248.972 / 2.437 | 331.547 / 248.104 / 2.437 |
| THD 97,855 | 332.651 / 248.019 / 2.433 | 331.835 / 245.766 / 2.433 |
| THD 131,072 | 600.575 / 443.948 / 3.258 | 601.980 / 446.298 / 3.258 |
| THD 131,073 | 602.021 / 442.867 / 3.258 | 598.205 / 437.581 / 3.258 |

[Device-event timings and exact peak bytes](forward-38.csv)

## OpenOPForge at 36b62b3

All numbers use the first pass, with ASys operator times on identical cards per shard. The 101 added GQA cases form a subset of the 180 training entries.

| OpenOPForge forward | Cases | Faster | Geometric mean | Total time ratio |
| --- | ---: | ---: | ---: | ---: |
| Training | 180 | 154 | 1.296× | 1.514× |
| ↳ Added GQA subset | 101 | 101 | 1.512× | 1.556× |
| 　↳ Causal | 47 | 47 | 1.364× | 1.379× |
| 　↳ Bidirectional | 54 | 54 | 1.653× | 1.641× |
| HD128 Diffusers | 264 | 129 | 1.000× | 1.000× |
| Paged prefill | 26 | 19 | 1.002× | 1.002× |
| Mixed prefill/decode | 42 | 16 | 0.999× | 1.000× |
| Paged decode | 72 | 32 | 1.003× | 0.998× |
| All forward cases | 584 | 350 | 1.084× | 1.012× |

[Per-case measurements, including the 17 retests](watchlists.csv)

## Synchronization and correctness

The fully synchronized GQA implementation took 10,761.67 ms over the 38 cases. Alternating the V tail reduced this to 10,437.75 ms (−3.01%). Two further interleaved comparisons were within 0.14% of the timing before the GQA expansion. The short packed result was checked in four extra rounds. Its deterministic median was 208.37 µs versus 209.19 µs with the full drain.

For dense causal 16K GQA, ASys measured 7.163 → 6.894 ms for the main kernel. The ACU synchronization-stall ratio fell from 0.219 to 0.115. SASS retains the team barrier with six or seven tail reads allowed in flight. Across 44 profiled cases, nine changed instruction bytes and the other 35 were identical to the fully synchronized build.

Tested `240a8eb` against `v2.8.2@f0b5ad8` with Actlize `6f21eb9`, HGGC 13.3 and PyTorch 2.11 on ZW-M890P. Both revisions were built from source. The backward optimization was disabled.

- **77 selected tests passed**, including HD128, backward sequence lengths and the low-level interface. All 70 full CPU FP32 checks passed for O, LSE and dQ/dK/dV. In the original 38 cases, the maximum relative L2 errors on 570 sampled CPU FP32 rows were 0.001373 for O and 1.19e−7 for LSE.
- All 19 deterministic forward cases repeated bitwise. Full O and LSE matched the fully synchronized implementation on 38 training cases, 256 additional head configurations and 20 layout and boundary cases. Alternating eager and Graph calls over four streams produced zero bit differences in the 6,144-call race test.
- All 840 stress cases passed 16 forward repeats. On five uneven packed shapes with three seeds each, O, LSE and all gradients repeated bitwise in 16 trials per input.

## Risks and compatibility

- On the affected long causal path, dynamic shared memory rises from 224 to 240 KiB per CTA with one resident CTA per CU. No new global workspace or public interface is required. QSA, FP8 and ZW-810E were outside the test configuration.
- Shape-only dispatch cannot distinguish every packed distribution. In the 244-case short-query and packed sweep, the slowest relative result versus the fully synchronized build was 0.986×.
- The generic backward path still showed dQ bit differences for the 64K single-head window (512, 0), even with fixed forward outputs. The upstream build reproduced this. Earlier B=2 packed-Q / fixed-KV backward accuracy failures are also outside this forward change. See #109 for backward coverage.
