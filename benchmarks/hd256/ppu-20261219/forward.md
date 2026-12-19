# FA3 HD256 forward on ZW-M890P

[Pull request #108](https://github.com/t-head/flash-attention-for-sail/pull/108) · [Issue #101](https://github.com/t-head/flash-attention-for-sail/issues/101) · 19 December 2026

**Enable the BF16 HD256 forward optimization by default on eligible SM89 PPUs.** All 38 training configurations ran faster in forward. Summed forward time fell from 14.34 s to 10.53 s (**1.362×**). Summed backward time changed by less than 0.02%. Both forward and full-step peak allocations matched upstream in every case.

The optimization requires a PPU build with SM8x, SM89, HD256 and varlen support. To opt out, set `FLASH_ATTENTION_ENABLE_D256_TRAINING_FWD=FALSE` before rebuilding FA3. Use the same setting when running dispatch tests. The switch takes effect at build time.

## Comparison

On 19 Dec 2026 we compared [PR #108 at `0c79fe3`](https://github.com/liubo0902/flash-attention/commit/0c79fe3fd0b5be8a1ef60457d68feaabf5a76e61) with a source build of [`v2.8.2@45dfd055`](https://github.com/t-head/flash-attention-for-sail/commit/45dfd055547b70a268fd36d2b88f9e271c6ea412) on two ZW-M890P cards. Each input stayed on the same card across builds. Speedup is upstream time divided by PR time. Geomeans weight cases equally. Total ratios compare sums of times.

The optimized extension was built with the HD256 forward switch unset. The test harness checked the loaded extension hash on each run. The benchmark builds used PyTorch on the PPU SDK with the local compatibility headers, rebuilt the affected scheduler, checked feature flags and source lists, and relinked the unchanged objects. The PR does not include compatibility headers. The HD256 backward optimization from #109 was disabled.

The main comparison disables QSA and decoupled support on both sides. A second 320-case HD256 run with these features enabled measured 1.342× total speedup vs explicit opt-out. All 6 initially flagged cases reached at least 0.988× on retest. Local runs exclude full FP8, HD96/192, the full KV-cache suite and other devices.

## Training with full gradients

This separate matrix covers 19 fixed-length and THD inputs in both backward modes. It uses causal BF16, 16 Q heads, 2 KV heads, D=256, scale 0.0625, one split and full dQ/dK/dV. Each forward entry averages the event medians from two opposite-order passes. Backward uses a separate timed pass. Equal peaks require exact agreement in both forward and full-step peak allocated bytes.

| Backward mode | Cases | FWD ms, upstream → PR | FWD geomean | BWD ms, upstream → PR | Equal peaks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 19 | 7,171.81 → 5,227.60 | 1.3146× | 28,505.08 → 28,475.22 | 19/19 |
| Non-deterministic | 19 | 7,165.28 → 5,298.65 | 1.3013× | 22,501.46 → 22,524.36 | 19/19 |
| **All** | 38 | 14,337.09 → 10,526.25 | 1.3080× | 51,006.54 → 50,999.57 | 38/38 |

The 38 cases are separate from the OperatorsForge total. The training peak includes the inputs and gradients. We report the larger forward peak across the two passes. The lowest forward speedup was 1.036×. The largest relative backward slowdown was at B=1, S=2,048 with deterministic backward, from 1.1381 to 1.1565 ms. At B=2, S=131,073, deterministic forward went from 1,256.71 to 893.97 ms. Both builds peaked at 6,672.05 MiB for forward and 21,049.87 MiB for the full step.

![Per-case training and GQA results](forward.png)

[Forward, backward and peak bytes for every configuration](forward-38.csv)

## Short dense Graph replays

The 25 targeted shapes took **329.61 → 287.31 µs** in total. All 16 shapes that switched grids improved. The other nine kept the same device instructions and launch configuration. At B=2 and S=63/64, the PR took 0.013/0.010 µs longer.

ASys showed the reset kernel disappearing in all 16 changed cases. For B=13, S=16, ACU recorded 156 → 52 blocks and the SASS no longer contained the atomic tile-counter update. Forward and full-step peak allocated bytes matched upstream on all 464 short dense inputs.

The short dense sets overlap. Separate-process runs flagged 7 of 464 inputs at 0.98×, all on unchanged kernels. A same-binary control also varied by 3.4% across processes. We therefore paired Graph replays on the same inputs and stream, with three shuffled rounds for the sweeps and 15 rounds per loading order for the targeted retest. The packed set uses separate forward and reverse passes.

| Graph FWD comparison | Cases | Faster | Total time ratio | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| 25 targeted inputs, both load orders | 25 | 23 | 1.1472× | 0.9991× |
| ↳ Direct PackGQA grid | 16 | 16 | 1.2109× | 1.1587× |
| ↳ Unchanged launch grid | 9 | 7 | 1.0019× | 0.9991× |
| Short dense sweep | 464 | 450 | 1.2617× | 0.9847× |
| Tile and grid boundaries | 674 | 632 | 1.1553× | 0.9847× |
| Uneven packed sequences | 221 | 204 | 1.0392× | 0.9943× |

![Graph replay times by batch size and sequence length](short.png)

### Dispatch and profiling

For fixed-length causal self-attention with 16 Q heads and 2 KV heads, the scheduler counts four query heads per group. With automatic PackGQA, it reuses the direct grid for lengths up to 32 and from 49 to 56 when the group count is at least one and less than six times the CU count. On the tested 39-CU device this spans B=10–58. The scheduler retains the upstream path for single tokens, narrow unpacked tiles in that grid range and very small batches at lengths 57–64. Existing checks for other layouts and features still apply.

For the 16 changed shapes, ASys recorded one launch instead of a reset followed by a persistent kernel. The median interval from the start of the reset to the main kernel was 2.09 µs. The per-case medians from nine replays summed to 234.61 µs upstream and 189.70 µs on the PR. The two upstream persistent variants each contained one static `vmem.atm.add.u32.rtn` tile-counter instruction. The direct variant contained none.

At B=13, S=16, ACU measured 156 → 52 blocks and 2,912 → 2,080 executed register-spill instructions. At B=10, S=7 this spill metric rose from 0 to 800, but the grid shrank from 624 to 20 blocks and the ASys span fell from 12.36 to 10.37 µs. The SASS columns contain abbreviated SHA-256 hashes of instruction bytes. The atom columns count static instructions. The spill columns use `sass__inst_executed_register_spilling_mem_local`.

### Timing controls

- The 464-case run pinned the host thread and took the median across forward, reverse and shuffled orders. Upstream divided by PR time was 1.091× for eager forward, 1.262× for Graph forward and 1.002× for Graph backward. Both peak allocations matched on all 464 inputs. The 7 flagged Graph forward cases were B=4/6/7/16/24 at S=1 and B=2 at S=63/64. The largest increase was 0.493 µs.
- For same-process comparison we rebuilt just one host registration unit under a second operator namespace, leaving all device objects unchanged. We alternated replays in ABBA and BAAB blocks. The same-build control on the 25 targets measured 1.0005× overall. The 114-case retest also reversed the registration and loading order. Each direction used 15 rounds, followed by the ratio of the two mean times across directions. All 114 were at least 0.989× vs upstream and 0.991× vs explicit opt-out with QSA enabled.
- The broader union contains 1,490 distinct inputs. One fell below 0.98× vs upstream in the three-round screen (B=192, S=1) and one vs opt-out (B=192, S=9). The longer retests gave 0.996× and 1.005× respectively. In the 674-case separate-process boundary sweep with five seeds, 3 inputs were below 0.98× vs opt-out. The summed speedup in that run was 1.1563×. Their repeated paired ratios were 1.008× at B=30, S=59, 1.026× at B=30, S=61 and 1.053× at B=33, S=60.
- The packed sweep includes long segments at the start, middle and end. Each time is the average of the forward and reverse order medians. For 255 segments of 97 followed by one of 4,097, time fell from 1,084.68 to 1,049.77 µs. All 221 cases had bitwise matching eager and Graph O and LSE. Maximum relative L2 error for O against explicit packing was below 0.0011 across both build configurations.

[25 paired cases and profile counters](short-25.csv) · [1,490 short dense cases](short-dense.csv) · [221 packed cases](packed-221.csv)

In the short dense CSV, paired timings compare the main builds. Columns marked `vs_off_qsa` compare the QSA-enabled PR against explicit opt-out. The separate-run columns and paired retest columns give time ratios. Empty cells indicate inputs outside the respective subset. Packed configuration names give the segment count, common length, long length and position.

## OperatorsForge training watchlists

The first pass covers all **584** OpenOPForge `36b62b3` cases using ASys operator time. All **101 additional GQA inputs** ran faster, with geometric mean speedups of **1.367× causal** and **1.654× bidirectional**. These inputs are part of the 180 training cases. HD128 Diffusers accounts for 96.1% of upstream time.

| Forward watchlist | Cases | Faster | Geomean | Total time ratio |
| --- | ---: | ---: | ---: | ---: |
| HD256 training | 180 | 149 | 1.2956× | 1.5181× |
| ↳ Additional GQA | 101 | 101 | 1.5139× | 1.5568× |
| 　↳ Causal | 47 | 47 | 1.3672× | 1.3837× |
| 　↳ Bidirectional | 54 | 54 | 1.6544× | 1.6406× |
| HD256 paged prefill | 26 | 11 | 0.9967× | 0.9962× |
| HD256 mixed prefill/decode | 42 | 29 | 1.0039× | 1.0031× |
| HD256 paged decode | 72 | 34 | 1.0001× | 1.0016× |
| **All HD256** | 320 | 223 | 1.1571× | 1.4098× |
| HD128 Diffusers | 264 | 137 | 1.0000× | 0.9998× |
| **All forward cases** | 584 | 360 | 1.0833× | 1.0114× |

![First-pass OperatorsForge measurements](watchlists.png)

### Repeats and outliers

We verified the 584 input identifiers and ran each of the 16 shards on the same card across builds, alternating which version ran first. Each row uses PPU active time from ASys. The main run used one call per case. The QSA-enabled comparison used five. We independently checked 2,140 timing records against ASys traces, including all follow-ups.

The watchlist table and plot keep first-pass values. We screened at 0.98×. Of 23 cases below the threshold, 2 remained there after reversing order. With 21 calls per pass against upstream and an explicit opt-out build, one paged decode case measured 0.970×. With 501 calls per pass it measured 1.031× vs upstream and 0.999× vs opt-out. All three builds used the same kernel symbols and launch grids for that case.

The last case was decode shard 01, row 9, with paged K/V, B=4, 8/1 heads, Q length 5 and maximum K length 29,677. It uses the upstream paged path. For the 501-call runs, the upstream, explicit-off and PR means were 100.232, 97.118 and 97.226 µs. The other card repeated its 12 flagged cases with 501 calls as well. All measured at least 0.994× vs both upstream and explicit off.

The retest file keeps each observation separate. The four-pass order was upstream, PR, PR, upstream. The 21-call sequence was upstream, off, PR, PR, off, upstream. The 501-call sequence was PR, upstream, off, off, upstream, PR. We average the two times per version before taking their ratio. Fields without a result indicate that this extra pass was not run. For the QSA comparison, the six flagged cases were rerun with 21 calls in off, PR, PR, off order.

[First pass and four-pass retest](watchlists.csv) · [23 flagged cases](retests.csv) · [320 cases with QSA and decoupled support](switch-320.csv)

## Accuracy and compatibility

- Both default-on configurations passed 98/98 HD256 tests. Both opt-out builds passed 97 with the expected large-stride skip. All 6 QSA tests passed in both switch states.
- All 464 short dense shapes passed full CPU FP32 comparisons and bitwise eager/Graph checks for O, LSE, dQ, dK and dV. The 19 deterministic training inputs matched all 95 full-tensor hashes from the previous explicitly enabled build.
- On 570 sampled training positions with sparse dO, maximum relative L2 errors vs CPU FP32 were at most 0.001378 for O, 1.23e−7 for LSE and 0.003752 / 0.005587 / 0.001979 for dQ / dK / dV.
- All 8,514 HD64/128 device entries compared with upstream matched by symbol and instruction bytes. All 22 controls matched peak allocation. Four HD64/128 sliding-window controls still showed backward bit differences on both upstream and the PR.

| Maximum relative L2 vs CPU FP32 | O | LSE | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 464 short dense inputs, all elements | 0.001876 | 2.93e−7 | 0.003229 | 0.003230 | 0.002321 |
| 63 targeted and neighboring inputs, all elements | 0.001869 | 2.83e−7 | 0.003535 | 0.003675 | 0.002278 |
| 38 training inputs, 15 positions per input | 0.001378 | 1.23e−7 | 0.003752 | 0.005587 | 0.001979 |

Bounds are rounded up. For S=1, dQ and dK are analytically zero. Their maximum absolute error was below 4.95e−6. The long-sequence reference uses all visible keys and values and a sparse output gradient. Full-tensor deterministic comparisons were separate from the sampled CPU checks. We checked bitwise reproducibility within a build and compared all 95 deterministic tensor hashes against the explicitly enabled parent. Bitwise agreement across different algorithms is not assumed.

With QSA and decoupled support enabled, all 8,520 HD64 and HD128 device entries compared between the two switch states matched by symbol and instruction bytes. In the 22 compatibility controls, the HD64/128 outputs and LSE matched exactly. Both builds exhibited backward variability at window (511, 127) for BF16 and FP16. The additional 20-case eager and Graph run covered self-attention, cross-attention, THD, bidirectional and windowed attention, with 64 samples per loading order. The lowest ratio was 0.984× vs upstream and 0.983× vs opt-out.

These are local PPU results. See the [PR checks](https://github.com/t-head/flash-attention-for-sail/pull/108/checks) for hosted CI.
