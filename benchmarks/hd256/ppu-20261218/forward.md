# OperatorsForge forward measurements for FA3 PR #108

[Pull request](https://github.com/t-head/flash-attention-for-sail/pull/108) · [Upstream 45dfd055](https://github.com/t-head/flash-attention-for-sail/commit/45dfd055547b70a268fd36d2b88f9e271c6ea412) · [PR 81e9879](https://github.com/liubo0902/flash-attention/commit/81e9879f96e7425f90b9dd603fca3dde0a343737)

OpenOPForge `36b62b3` · ZW-M890P · BF16 · FA3 forward · ASys operator time · 16 shards · 18 Dec 2026

**101 of 101 added GQA cases** ran faster, with a **1.515×** geometric mean. The 320 HD256 cases measured **1.158×** and all 584 cases measured **1.085×** by geometric mean.

[584 measurements](watchlists.csv) · [Individual retest passes](retests.csv) · [38 training measurements](forward-38.csv)

## OperatorsForge results

| Watchlist | Cases | Faster | Geomean | Total time ratio | Upstream ms | PR ms | Below 0.98× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HD256 training | 180 | 153 | 1.299× | 1.520× | 8,248.264 | 5,425.727 | 4 |
| ↳ Added GQA | 101 | 101 | 1.515× | 1.560× | 6,824.134 | 4,373.350 | 0 |
| 　↳ Causal | 47 | 47 | 1.368× | 1.385× | 1,978.334 | 1,428.478 | 0 |
| 　↳ Bidirectional | 54 | 54 | 1.655× | 1.646× | 4,845.799 | 2,944.872 | 0 |
| HD256 paged prefill | 26 | 13 | 1.000× | 1.003× | 1,217.858 | 1,214.252 | 0 |
| HD256 mixed prefill/decode | 42 | 13 | 0.996× | 0.997× | 159.173 | 159.630 | 2 |
| HD256 paged decode | 72 | 35 | 1.000× | 0.998× | 56.370 | 56.504 | 6 |
| **All HD256** | 320 | 214 | 1.158× | 1.412× | 9,681.665 | 6,856.114 | 12 |
| HD128 Diffusers | 264 | 150 | 1.002× | 1.000× | 237,000.792 | 237,007.991 | 4 |
| **All forward cases** | 584 | 364 | 1.085× | 1.012× | 246,682.456 | 243,864.104 | 16 |

The GQA rows are subsets of the 180 training cases. The HD256 subtotal includes training and the three paged workloads. Ratios above 1× are faster. The geomean weights each case equally. The total time ratio divides summed upstream time by summed PR time. HD128 Diffusers accounts for 96.1% of upstream operator time.

![Forward ratios across the 584 OperatorsForge cases](watchlists.png)

## Measurement protocol

- We used the same 584 distinct requests, split across the same 16 shards, as the earlier PR watchlist. The FA3 extension was built from the indicated upstream and PR sources, targeting SM89 with Actlize `6f21eb9`, HGGC 13.3 and PyTorch 2.11. Both incremental builds reused 48 compiled generic objects per revision. The API, preparation scheduler and combine objects were recompiled and each extension relinked. We checked the source files and the SHA-256 of each loaded library.
- The PR enabled `FLASH_ATTENTION_ENABLE_D256_TRAINING_FWD=TRUE`. Upstream kept its default dispatch. Both builds disabled QSA, FP8 and the HD256 backward optimization. The two ZW-M890P cards ran disjoint shards. Each shard stayed on its assigned card, alternating which build ran first across shards.
- OpenOPForge ran with `--backend fa3 --dev-type 890P --repeat 1 --skip-pmu --skip-theory --profile-with-asys --split-kernel`. We used the ASys `op time in us` column, derived from PPU active time across the operator range. Each shard had to return a successful exit, exactly the requested cases and finite positive timings. Each case was timed on both builds. The watchlist covers forward performance only. The separate 38-case matrix below also includes backward and memory measurements.
- The CSV identifies each case by its original shard and one-based row. Times are in microseconds except in the training matrix, which uses milliseconds. Raw operator inputs and device paths are omitted. Blank retest cells indicate a first-pass ratio of at least 0.98×.

## Retests

All 16 first-pass cases below 0.98× were rerun on the same cards in upstream / PR / PR / upstream order. 15 reached at least 0.98× on retest. The lowest retest ratio was 0.968× (diffusers-gpu1-block0 / 68). The table and figures retain all first-pass measurements. Ratios below use the mean of the two operator times for each build.

| Shard / row | First pass | Upstream µs | PR µs | Retest |
| --- | ---: | ---: | ---: | ---: |
| diffusers-gpu1-block0 / 68 | 0.977× | 9.275 | 9.580 | 0.968× |
| decode-01 / 5 | 0.978× | 78.960 | 79.470 | 0.994× |
| diffusers-gpu1-block1 / 34 | 0.980× | 45.445 | 45.719 | 0.994× |
| training-02 / 12 (4,096 tokens, 2/1 heads, windowed) | 0.980× | 43.085 | 43.260 | 0.996× |
| pnd-01 / 9 | 0.952× | 326.084 | 327.139 | 0.997× |
| diffusers-gpu1-block1 / 50 | 0.965× | 150,994.377 | 150,891.448 | 1.001× |
| decode-00 / 2 | 0.970× | 5,197.315 | 5,189.681 | 1.001× |
| pnd-00 / 25 | 0.972× | 1,799.802 | 1,794.250 | 1.003× |
| decode-02 / 7 | 0.944× | 30.845 | 30.610 | 1.008× |
| training-03 / 12 (65,536 tokens, 1/1 heads, windowed) | 0.958× | 366.923 | 363.964 | 1.008× |
| diffusers-gpu0-block1 / 41 | 0.972× | 1,176.243 | 1,165.546 | 1.009× |
| decode-02 / 10 | 0.978× | 584.154 | 577.203 | 1.012× |
| decode-00 / 25 | 0.963× | 68.190 | 67.035 | 1.017× |
| training-02 / 2 (4,096 tokens, 4/1 heads, windowed) | 0.967× | 76.109 | 74.590 | 1.020× |
| training-03 / 15 (2,048 tokens, 16/8 heads, windowed) | 0.978× | 202.874 | 198.709 | 1.021× |
| decode-01 / 4 | 0.971× | 2,169.725 | 2,070.106 | 1.048× |

## Short HD128 follow-up

A separate 21-repeat check of that HD128 case (B=1, S=256, four heads) measured 9.458 µs upstream and 9.502 µs on the PR (0.995×). We ran the case on its original card with `--repeat 21` for each of four passes. The original measurement and first retest remain in the tables.

| Upstream A | PR A | PR B | Upstream B |
| ---: | ---: | ---: | ---: |
| 9.510 µs | 9.397 µs | 9.607 µs | 9.406 µs |

## Separate 38-case training matrix

The left panel uses the 17 Dec 2026 event measurements for the same pair of commits. The right panel uses the 18 Dec 2026 OperatorsForge measurements. The 38 cases are outside the 584-case summary.

![38 training cases and 101 GQA watchlist cases](forward.png)

The matrix uses causal BF16 with 16 Q heads, two KV heads and D=256. Each row shows upstream → PR forward ms and backward ms, followed by the common training peak in GiB. Forward and training peaks matched byte for byte across both builds. See [forward-38.csv](forward-38.csv) for both peak measurements and all unrounded timings.

| Layout | Tokens by sequence | Deterministic | Forward ms | Backward ms | Peak GiB |
| --- | --- | --- | ---: | ---: | ---: |
| varlen | 32,768 | True | 37.540 → 27.626 | 166.018 → 165.732 | 2.5726 |
| varlen | 32,768 | False | 37.651 → 28.287 | 120.662 → 120.749 | 2.5725 |
| varlen | 65,536 | True | 149.883 → 111.652 | 635.446 → 634.627 | 5.1409 |
| varlen | 65,536 | False | 150.057 → 110.674 | 483.237 → 482.879 | 5.1409 |
| varlen | 98,304 | True | 338.373 → 247.599 | 1410.861 → 1409.051 | 7.7093 |
| varlen | 98,304 | False | 340.128 → 247.640 | 1083.937 → 1084.006 | 7.7093 |
| varlen | 98,554 | True | 340.186 → 251.558 | 1413.992 → 1417.279 | 7.7292 |
| varlen | 98,554 | False | 339.378 → 257.563 | 1089.565 → 1089.375 | 7.7292 |
| dense | 2,048 | True | 0.224 → 0.215 | 1.224 → 1.155 | 0.1097 |
| dense | 2,048 | False | 0.230 → 0.208 | 0.793 → 0.666 | 0.1097 |
| dense | 2,049 + 2,049 | True | 0.409 → 0.378 | 2.440 → 2.435 | 0.3304 |
| dense | 2,049 + 2,049 | False | 0.415 → 0.364 | 1.851 → 1.839 | 0.3304 |
| dense | 131,072 + 131,072 | True | 1254.435 → 893.559 | 4571.260 → 4569.677 | 14.0471 |
| dense | 131,072 + 131,072 | False | 1254.801 → 903.226 | 3818.782 → 3820.991 | 14.0471 |
| dense | 131,073 + 131,073 | True | 1255.828 → 894.696 | 4578.693 → 4579.504 | 20.5565 |
| dense | 131,073 + 131,073 | False | 1255.924 → 903.986 | 3830.276 → 3830.394 | 20.5565 |
| varlen | 129 + 513 + 2,048 | True | 0.250 → 0.216 | 1.427 → 1.363 | 0.2232 |
| varlen | 129 + 513 + 2,048 | False | 0.257 → 0.224 | 0.963 → 0.932 | 0.2232 |
| varlen | 32,768 + 65,536 + 32,769 | True | 233.461 → 170.643 | 950.662 → 952.920 | 10.2833 |
| varlen | 32,768 + 65,536 + 32,769 | False | 233.751 → 170.317 | 725.477 → 725.268 | 10.2832 |
| varlen | 97,902 | True | 335.558 → 250.514 | 1396.895 → 1394.381 | 7.6831 |
| varlen | 97,902 | False | 333.117 → 254.877 | 1075.703 → 1073.971 | 7.6831 |
| varlen | 97,805 | True | 335.751 → 247.976 | 1395.482 → 1396.151 | 7.6741 |
| varlen | 97,805 | False | 334.746 → 253.934 | 1073.646 → 1072.733 | 7.6741 |
| varlen | 97,800 | True | 333.610 → 250.029 | 1390.746 → 1395.759 | 7.6738 |
| varlen | 97,800 | False | 335.165 → 250.210 | 1073.509 → 1072.990 | 7.6738 |
| varlen | 97,869 | True | 334.550 → 249.866 | 1397.308 → 1397.614 | 7.6821 |
| varlen | 97,869 | False | 332.600 → 251.500 | 1074.556 → 1075.049 | 7.6821 |
| varlen | 97,883 | True | 336.228 → 251.028 | 1398.210 → 1397.977 | 7.6825 |
| varlen | 97,883 | False | 335.785 → 255.162 | 1074.445 → 1074.543 | 7.6825 |
| varlen | 97,927 | True | 337.965 → 249.446 | 1397.031 → 1399.986 | 7.6876 |
| varlen | 97,927 | False | 336.041 → 254.967 | 1076.449 → 1075.240 | 7.6875 |
| varlen | 97,855 | True | 332.313 → 248.382 | 1392.045 → 1396.408 | 7.6767 |
| varlen | 97,855 | False | 334.899 → 252.003 | 1073.926 → 1072.935 | 7.6767 |
| varlen | 131,072 | True | 601.159 → 447.192 | 2482.548 → 2485.040 | 10.2777 |
| varlen | 131,072 | False | 597.255 → 453.115 | 1914.437 → 1919.516 | 10.2777 |
| varlen | 131,073 | True | 602.787 → 440.220 | 2478.524 → 2486.264 | 10.2783 |
| varlen | 131,073 | False | 602.219 → 439.158 | 1919.477 → 1919.182 | 10.2783 |
