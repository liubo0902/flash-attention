# Deterministic HD256 sliding-window backward

[Review request](https://github.com/t-head/flash-attention-for-sail/pull/145#issuecomment-8057554240) · [Baseline diff](https://github.com/liubo0902/flash-attention/compare/45dfd055547b70a268fd36d2b88f9e271c6ea412...44a246538fd80421e2b9c5366aee301267bbf4fa) · [Optimization-only diff](https://github.com/liubo0902/flash-attention/compare/44a246538fd80421e2b9c5366aee301267bbf4fa...cf4e06a5b4c3b76c90b236207bb9dcb62a02441a)

The correctness baseline restores deterministic accumulation with the existing per-Q counters and GQA epilogue. It bypasses redundant padding on aligned local HD256 inputs. The follow-up reduces full backward time by **33.08%** against that baseline and **7.49%** against upstream across 94 cases. The new replay rule accounts for **2.12%** on the 12 review cases and **0.02%** on the full 94 versus the previous PR head. These comparisons answer different questions.

| Code | Role | All 94 BWD ms | Training 48 BWD ms | Bitwise repeats on 94 | Peak across 94 MiB |
|---|---|---:|---:|---:|---:|
| `45dfd05` | Upstream v2.8.2 | 224.980 | 194.383 | 17/94 | 7200.19 |
| `44a2465` | #145 baseline | 311.024 | 274.054 | 94/94 | 7200.19 |
| `82bfab0` | Previous #145 | 208.183 | 180.263 | 94/94 | 7200.16 |
| `cf4e06a` | Follow-up | 208.140 | 180.274 | 94/94 | 7200.16 |

There is a cost to enforcing order. The compact fix takes **38.25%** longer than upstream across the 94 cases. The largest ratio is **8.35×** for one MHA head at 65,536 tokens with window (512, 0), where the baseline has few independent heads to run during the K handoffs. Backward measured 918.22 µs upstream, 7669.44 µs with #145 and 867.46 µs with the follow-up.

The fix never increased allocated peak in this set. The follow-up increases peak over #145 on **11 of 94** cases, up to **24.00 MiB**. Forced replay can cost more. On the 36 additional threshold probes the largest automatic increase was **42.75 MiB**. Maximum peak across a suite can hide a per-case increase.

## Performance ablation

Three cards ran the 78 controlled pairs on one fixed workload set per row. Each cell averages the three per-card medians for each shape, then averages shapes. The #145 column is a direct measurement of the clean baseline on the same shapes. Off and On hold the other choices fixed where possible. The last row uses the 94-case production comparison. Speedup is `100 × (off − on) / off`. Max Δ is the largest per-case increase in allocated step peak. Wins count shapes where the measured On mean is smaller. Rows use different workloads and cannot be added.

| Change | Cases | #145 µs | Off µs | On µs | Speedup | Max Δ MiB | Added lines | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reverse Q traversal | 6 | 1,161.59 | 1,024.74 | 924.58 | +9.77% | 0.00 | 153 | 6 |
| Defer dQ wait until after MMA | 7 | 538.60 | 498.81 | 480.71 | +3.63% | 0.00 | 56 | 7 |
| Batch dQ cursor updates | 3 | 5,203.21 | 4,377.21 | 4,285.47 | +2.10% | 0.00 | 30 | 3 |
| Stripe Replay | 14 | 188.07 | 150.20 | 140.40 | +6.53% | 48.00 | 123 | 13 |
| Raw Replay | 4 | 171.49 | 145.44 | 78.65 | +45.92% | 9.75 | 99 | 4 |
| Fuse GQA dK/dV epilogue | 8 | 359.76 | 299.33 | 288.14 | +3.74% | 0.00 | 226 | 6 |
| Pair dK/dV postprocessing | 6 | 187.43 | 158.28 | 152.34 | +3.75% | 0.00 | 33 | 6 |
| Fixed-length CTA scheduling | 7 | 2,700.70 | 2,045.25 | 1,927.68 | +5.75% | 0.00 | 102 | 7 |
| Compact packed K grid | 6 | 893.52 | 721.36 | 691.16 | +4.19% | 0.00 | 49 | 4 |
| Packed CTA scheduling | 10 | 1,030.26 | 862.32 | 829.18 | +3.84% | 0.00 | 52 | 7 |
| Fuse packed pre/postprocessing | 7 | 820.10 | 668.62 | 635.26 | +4.99% | 0.00 | 120 | 7 |
| All optimizations | 94 | 3,308.77 | 3,308.77 | 2,214.25 | +33.08% | 24.00 | 1646 | 94 |

### Controls and dependencies

- **Reverse Q** compares ordered forward and reverse traversal. Reverse traversal uses its associated first-writer initialization, cursor direction and packed preparation where required. K contributions remain ordered. The dK/dV summation direction can change.
- **WaitAfterMma** changes only the point where the ordered forward path waits. **Batched cursor updates** compare publishing every row with publishing groups of four plus the tail on eligible long MHA windows. The forced forward traversal exposes that branch even when auto prefers reverse Q.
- **Stripe and Raw** compare against a forward ordered scan with the fused epilogue disabled on both sides. Stripe includes its partial stores and fold. Raw requires at most two heads per KV group, uses its matching zeroed destinations and replays the remaining contributions. Neither is forced on unsupported inputs. Raw was tested on four eligible examples. Its local win is not a model-wide estimate.
- **GQA epilogue** includes the matching preprocessing of counters and the elimination of separate KV conversion. **Paired postprocessing** keeps the ordinary epilogue and compares two conversions with a paired launch. These benefits overlap.
- **Fixed CTA order** compares the built-in head-inner order with planned K grouping while preserving the selected traversal. **Packed compaction** disables only the prefix lookup in the main K grid, keeping the chosen placement. **Packed order** holds compact versus rectangular indexing fixed and switches off batch-first, key-first and KV group remapping. **Packed pre/post fusion** compares separate clears and conversions with the packed clear and joint conversion on reverse-Q GQA.
- Added lines are a manual, non-overlapping source attribution over the actual `44a2465..cf4e06a` diff. [Line map](added-lines.csv) and [counting script](reproduce/loc.py) identify each assigned line. Of 1,646 additions, 1,043 are assigned to the eleven rows, 585 are shared infrastructure and 18 are tests. The delta also removes 180 lines. Counts include comments and whitespace. Shared edits remain outside the per-feature counts.

## Replay on short sequences

All rows use B=1, BF16, HD256, a right window of zero and three ZW-M890P cards. The two forced modes use the same unfused KV path. Auto can also select the fused epilogue. At S=2560 the old automatic path used fused Stripe at 2496 and fused ordered accumulation at 2497. The second row of that pair was already outside Replay.

| S | Hq/Hkv | Left | Ordered µs | Stripe µs | Old auto µs | New auto µs | Stripe vs ordered | Stripe Δ MiB | New vs old |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 8/1 | 384 | 116.00 | 108.05 | 107.62 | 103.23 | +6.85% | 9.00 | +4.08% |
| 640 | 8/1 | 448 | 115.96 | 108.70 | 108.26 | 108.53 | +6.26% | 9.50 | -0.24% |
| 640 | 8/1 | 512 | 116.05 | 112.55 | 112.34 | 114.24 | +3.01% | 10.00 | -1.69% |
| 640 | 8/1 | 576 | 115.94 | 112.32 | 112.07 | 114.12 | +3.12% | 10.00 | -1.83% |
| 896 | 6/1 | 640 | 137.07 | 128.49 | 125.53 | 119.43 | +6.26% | 15.00 | +4.86% |
| 896 | 6/1 | 704 | 137.20 | 130.16 | 126.88 | 124.57 | +5.13% | 16.25 | +1.82% |
| 896 | 6/1 | 768 | 137.16 | 136.72 | 133.73 | 130.31 | +0.32% | 16.25 | +2.56% |
| 896 | 6/1 | 832 | 137.13 | 136.68 | 133.51 | 129.94 | +0.32% | 16.25 | +2.67% |
| 1024 | 5/1 | 768 | 145.85 | 133.93 | 130.99 | 125.56 | +8.17% | 17.00 | +4.15% |
| 1024 | 5/1 | 832 | 145.89 | 136.76 | 133.73 | 131.06 | +6.26% | 18.00 | +2.00% |
| 2560 | 2/1 | 2496 | 295.82 | 278.07 | 254.80 | 260.34 | +6.00% | 48.00 | -2.17% |
| 2560 | 2/1 | 2497 | 295.71 | 277.95 | 279.30 | 260.15 | +6.01% | 48.00 | +6.86% |

For the 12 cases, the mean decreased from 146.57 to 143.46 µs. The per-card reductions were 2.47%, 2.06% and 1.84%. The 36 neighboring cases improved 0.42% in aggregate. Five of the 36 repeat exact review shapes, so the neighbor sweep is a sensitivity check. The measurements retain losses as well as wins.

The grid in each requested case contains 40 K CTAs for 39 SMs. The new test uses the device partition and shape, without a table of lengths. For sufficiently wide left-only GQA bands, deleting one K column or one head plane would leave less than a wave. If there are at least half as many K tiles as heads in a group, the planner prefers an ordered reverse-Q scan in this regime. It avoids materializing the partials and uses the independent edge of the Q interval. [ASys](asys.csv) confirmed reverse Q for all 12 production cases.

The trade-off is visible at 2560 / 2496. The new auto path saves 48 MiB but takes 2.17% longer than the previous automatic choice. At 2560 / 2497 it saves 6.86% in time. At 640 / 384 it saves 4.08% relative to the old PR but still takes 5.43% longer than upstream. The review's original 10.04% was measured on a different run. This rerun is the basis for all comparisons here.

## How to interpret the results

Prioritize the ordered fix and padding separately. The strongest follow-up candidates by measured benefit per change are reverse traversal, deferred waits, paired conversion and the packed pipeline. Raw Replay is compelling on its four target shapes if the workspace is acceptable. Stripe improves the forced forward comparison but can lose to a reverse scan and consume 48 MiB more. Keep that path conditional. The GQA epilogue has the largest attributed footprint for a modest average gain. The cursor batching gain is small and conditional. Both deserve separate scrutiny before merging. Packed placement and compaction were beneficial in aggregate with losses on individual layouts.

### Method and validation

- Three ZW-M890P devices, 39 SMs per device, PyTorch 2.13.0. HD256, deterministic backward, explicit local masks, causal flag false, one split, no softcap. The 94 cases consist of 48 OperatorsForge windows from 2K through 64K, 12 requested regressions and 34 additional shapes. They include 83 fixed and 11 packed inputs. The full-set comparison shards cases across cards. All implementations for a given input run on the same card. Every ablation and replay case runs on each of the three cards.
- Device events bracket complete eager autograd backward from saved output and LSE through dQ/dK/dV, including clears, preprocessing, the main kernel and postprocessing. Forward and optimizer are excluded. A BF16 matrix multiply before the start event keeps the queue supplied during Python submission. There is no graph replay in the timings. Keys rotate and reverse across groups. Each case uses the median group mean, then equal weighting across devices. The replay comparison uses 42 groups of six calls per mode per card. See [raw group times](measurements.csv) for every repetition count, tensor error, shape, layout and per-card median.
- [Peak allocation](evidence/memory.csv) is measured separately. Each mode starts after release of previous outputs and clearing free allocator blocks, with fresh inputs, dOut and offsets resident. The increment in max allocated bytes includes forward outputs, saved tensors, backward workspaces and all gradients. Allocator reserves are excluded. One card per input measures all modes. Repeated peak checks on the review and threshold cases matched. Requested bytes are also reported to expose allocator rounding.
- The independent reference computes FP32 masked attention with TF32 disabled, per segment and in chunks of 512 queries, using bottom-right alignment and autograd for gradients. Relative L2 thresholds are 0.01 for O and gradients and 2e-5 for valid-row LSE. Empty rows are checked for zero output and dQ. Across 1,758 candidate records the maxima for O, LSE, dQ, dK and dV were 0.002327, 1.20e−7, 0.002751, 0.002744 and 0.002360. Every candidate passed all 6,270 extra full-step byte comparisons, each covering the five tensors. The upstream control is excluded from that count.
- Determinism is within a build and configuration. Different reductions can change gradient bytes. On the 94 inputs O and LSE matched across builds, while all five tensors matched the baseline on 32 of 94 for the follow-up. [#145 targeted tests](evidence/finalbasepytest.log) passed 25 cases and the [follow-up](evidence/optfullpytest.log) passed 61. The artifact includes source checksums, [recorded probe selections](evidence/switches.log), [summaries](summary.csv), [ablation rows](ablation.csv) and [the complete replay table](replay.csv).
