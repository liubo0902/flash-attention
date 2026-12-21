# FlashAttention 3 on PPU · HD256 forward results

[PR #108](https://github.com/t-head/flash-attention-for-sail/pull/108) · [Code at `cb3dd40`](https://github.com/liubo0902/flash-attention/commit/cb3dd403957f5b3d85035ea03e457ecd7df89564) · [Reference at `45dfd055`](https://github.com/t-head/flash-attention-for-sail/commit/45dfd055547b70a268fd36d2b88f9e271c6ea412)

**Automatically dispatch eligible BF16 HD256 forward calls on SM89 PPUs.** Across 38 training configurations the summed forward time fell from 14,313.48 to 10,165.79 ms, a **1.4080×** speedup. Forward and full-step peak allocations matched upstream on all 38 training, 464 short dense and 221 uneven packed inputs.

**Build change.** This revision removes `FLASH_ATTENTION_ENABLE_D256_TRAINING_FWD`, its compiler option and the test bypass. Setting the old variable to `FALSE` no longer disables the path. Forward selection is automatic. The backward entry point, backward padding and backward kernels match upstream. The Python API and CI are unchanged.

Refs #101. This is the forward component of #102 and builds independently of #109.

## Builds and dispatch

- Dispatch eligible single-sequence, fixed-batch and packed inputs to HD256 forward kernels. Reuse the existing PackGQA mainloop for dense and uneven packed schedules.
- Use a direct grid for short fixed-length GQA when there is enough parallel work. This avoids resetting and updating a persistent tile counter. Keep the narrow upstream launch for single-token batches.
- Check forward input alignment, stride limits, grid bounds and shared memory. Handle empty key segments and fully masked rows. Use native HGGC streams and error codes and propagate launch failures.
- Keep dispatch in `flash_prepare_scheduler.cu` so kernel regeneration preserves it. All changes fit in existing files.

Eligible builds require the PPU AIU backend, SM8x and SM89, HD256 and variable-length support. The build derives eligibility from those features. The dispatcher still checks the device, dtype, shape and attention options at runtime.

We compared [PR #108 at `cb3dd40`](https://github.com/liubo0902/flash-attention/commit/cb3dd403957f5b3d85035ea03e457ecd7df89564) with a source build of [`v2.8.2@45dfd055`](https://github.com/t-head/flash-attention-for-sail/commit/45dfd055547b70a268fd36d2b88f9e271c6ea412) on 21 Dec 2026. Two ZW-M890P cards ran the training and shape sweeps. A separate pair ran OperatorsForge. Each input stayed on one card across builds. A speedup above 1× favors this PR. Total ratios divide summed upstream times by summed PR times. Geometric means weight each input equally.

The primary comparison disables QSA and decoupled support in both builds. A second comparison enables both features in both builds and uses the same upstream commit. All results below use a matching upstream configuration unless labeled as a comparison with the parent. We built upstream, the parent and the proposed revision from source on the same pod. Each revision used 51 objects in the primary configuration and 53 in the QSA-enabled configuration. We checked the source tree against Git, matched the build flags and verified the binary loaded by each runner. The device stack used PyTorch 2.11.0 and HGGC 13.3. HD96, HD192 and FP8 were disabled for all six builds. The pod uses the SDK compatibility frontend. An external include provided the missing HGGC aliases and the SDK-defined invalid-configuration code to QSA dispatch in all three QSA-enabled builds. This include is outside the repository.

The setup checks covered 5,120 combinations of architecture, feature and legacy environment values. Source lists and effective selection matched the previous default. We also checked the derived C++ guard in 48 preprocessor configurations, including missing PPU and AIU support. On the host, the eligibility predicate gave identical answers to the parent on 1,064,448 combinations of device, dtype, head sizes, lengths, layouts and masks.

## Training and peak memory

We ran 19 fixed-length and THD inputs in both backward modes with causal BF16, 16 Q heads, 2 KV heads, D=256, scale 0.0625, one split and full dQ/dK/dV. Each forward time averages the device-event medians from two passes in opposite orders. We timed backward in a separate pass. Equal peaks require an exact match in both forward and full-step peak allocated bytes.

| Backward mode | Cases | FWD ms, upstream → PR | FWD total ratio | FWD geomean | BWD ms, upstream → PR | Equal peaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 19 | 7,152.04 → 5,042.84 | 1.4183× | 1.3539× | 28,485.96 → 28,482.35 | 19/19 |
| Non-deterministic | 19 | 7,161.44 → 5,122.95 | 1.3979× | 1.3424× | 22,516.15 → 22,529.37 | 19/19 |
| **Total** | 38 | 14,313.48 → 10,165.79 | 1.4080× | 1.3482× | 51,002.12 → 51,011.72 | 38/38 |

Forward ran faster in 38/38 cases. The backward time ratio was **0.9998×** in total (+0.019% elapsed time). It took longer in 25 cases, with the largest percentage increase at `fixed-b1-2048-det` (1.1246 → 1.1541 ms). In a paired retest of that input on the same card, backward took 1,127.48 → 1,127.13 µs (1.0003×). With identical forward outputs and dOut as inputs to backward, it took 1,131.13 → 1,130.21 µs (1.0008×) and produced bitwise-identical gradients. The two largest absolute gaps within the deterministic and non-deterministic groups also narrowed when alternating builds, as shown below. The ratio of summed forward and backward times was 1.0676×. This estimates time spent in attention only.

| Backward control | First ratio | Alternating, own O and LSE | Alternating, shared O and LSE |
| --- | ---: | ---: | ---: |
| thd-boundary-131073-det | 0.9950× | 2,480.79 → 2,480.82 ms (1.0000×) | 2,480.36 → 2,480.77 ms (0.9998×) |
| thd-gqa-97869-atomic | 0.9980× | 1,075.39 → 1,075.67 ms (0.9997×) | 1,075.64 → 1,075.43 ms (1.0002×) |

For the deterministic 131,073-token input the gradients agreed bitwise between builds when sharing either set of O and LSE. On the non-deterministic 97,869-token control, dQ differed bitwise between calls with shared inputs, while dK and dV matched.

We also retimed the parent, [`2670322`](https://github.com/liubo0902/flash-attention/commit/26703226f187d20e854497f1f4657552a0fb68ea), with its previous default. The parent-to-PR ratios were **1.0004× forward** and **0.9997× backward**. Both peaks matched on all 38 cases. ASys launch parameters and disassembled kernel instructions matched the parent on all 114 profiled short inputs. For deterministic B=1, S=2,048, the first forward ratio against the parent was 0.9520×. A paired retest on the same card measured 152.82 → 152.89 µs (0.9995×).

![Forward speedup for 38 training configurations and 101 additional GQA cases](forward.png)

In the [training CSV](forward-38.csv), `tokens` lists lengths per batch element for fixed-length inputs and per segment for THD. We used the same seeds and full output gradients across builds. Each backward mode ran on its own card. For each input we took the median of three or more device-event samples per pass, averaged the two forward medians and reported backward separately. We reset peak counters before the measured call and recorded the maximum allocated bytes across repetitions, including resident inputs. Full-step peak covers forward and all three gradients. The paired columns give supplementary results for three short deterministic inputs. We alternated the parent and PR in a single process and used 240 samples per build in each of two loading orders. For deterministic B=1, S=2,048, the retest columns compare upstream with the PR using the same sample count and both loading orders. For the two long-sequence retests, we alternated the public backward entry points in both orders on each input’s original card. Both extensions consumed the same Q, K, V and dOut. We measured backward both with each build’s own O and LSE and with upstream O and LSE shared across builds. Each pair used eight samples per build per loading order. We averaged the two medians. The retest columns are in µs and separate from the 38-case totals.

| Matrix | Cases | Max FWD MiB (both) | Max full step MiB (both) | Both peaks equal |
| --- | ---: | ---: | ---: | ---: |
| Training | 38 | 6,672.05 | 21,049.87 | 38/38 |
| Short dense | 464 | 52.13 | 228.06 | 464/464 |
| Uneven packed | 221 | 1,365.84 | 5,088.42 | 221/221 |

## Short dense and packed attention

The 25 targeted inputs took **334.89 → 291.92 µs** in total. The direct grid improved 16/16 cases. The other nine retained upstream's grid and measured 1.0047× in total. The dense subsets overlap. The extended sweep includes the original 464 shapes and the 674 boundary shapes.

| Forward Graph replay | Cases | Faster | Total ratio | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| Targeted short inputs | 25 | 24 | 1.1472× | 1.0000× |
| ↳ Direct PackGQA grid | 16 | 16 | 1.2099× | 1.1607× |
| ↳ Unchanged grid | 9 | 8 | 1.0047× | 1.0000× |
| Short dense | 464 | 457 | 1.2526× | 0.9930× |
| Tile and grid boundaries | 674 | 657 | 1.1503× | 0.9768× |
| Extended dense sweep | 1,490 | 1,287 | 1.0795× | 0.9742× |
| Uneven packed sequences | 221 | 204 | 1.0393× | 0.9950× |

![Upstream and PR Graph replay times for 25 short dense configurations](short.png)

The dense sweep retains all three-round results. Against upstream, 5 inputs started below 0.98× and 0 remained below it on retest (lowest 0.9942×). The retests used 15 rounds per loading order. An extra boundary control, B=30 and S=60, measured 0.9903× in the sweep and 0.9721× on the boundary retest. Another 61 rounds per order gave 1.0094× vs upstream and 1.0207× vs the parent. Eager forward on the 464 original inputs measured 1.0955× in total.

- Graph measurements alternate the two extensions on the same stream and inputs. We isolated their registration namespaces. The 25 targets used 15 rounds per loading order and matched upstream bitwise on O and LSE.
- With QSA and decoupled support enabled, 5 inputs started below 0.98× and 0 remained below it on retest (lowest 0.9896×) in the extended sweep.
- The 221 packed configurations used forward and reverse passes. Their labels give segment count, common length, exceptional length and position. For 255 segments of 97 tokens followed by 4,097 tokens the measured times were 1,084.85 → 1,049.15 µs.
- In the [short dense CSV](short-dense.csv), `speedup` gives the initial three-round comparison. `paired_retest` and `boundary_retest` record additional runs. Suffix `vs_upstream_qsa` denotes a matched QSA-enabled upstream build. The recheck9 columns report the ratios for five additional controls and three more with QSA enabled, each after nine independent graph captures in each loading order. Among these checks the slowest Graph forward and backward ratios were 0.9831× and 0.9836×, respectively. Empty cells indicate inputs outside a subset. The isolated backward columns use the exact same forward outputs and gradients as inputs to both backward implementations.

[25 short cases](short-25.csv) · [221 packed cases](packed-221.csv)

## OperatorsForge training watchlists

We measured ASys operator time for 584 forward cases from OpenOPForge `36b62b3`. Of the 101 additional GQA cases included in training, 101 ran faster. Geometric mean speedups were **1.3637× causal** and **1.6466× bidirectional**. HD128 Diffusers accounted for 96.1% of summed upstream time.

| Forward watchlist | Cases | Faster | Geomean | Total ratio | Below 0.98× |
| --- | ---: | ---: | ---: | ---: | ---: |
| HD256 training | 180 | 149 | 1.2921× | 1.4919× | 5 |
| ↳ Additional GQA | 101 | 101 | 1.5083× | 1.5377× | 0 |
| 　↳ Causal | 47 | 47 | 1.3637× | 1.3723× | 0 |
| 　↳ Bidirectional | 54 | 54 | 1.6466× | 1.6168× | 0 |
| HD256 paged prefill | 26 | 10 | 0.9998× | 0.9973× | 0 |
| HD256 mixed prefill/decode | 42 | 22 | 0.9947× | 0.9955× | 4 |
| HD256 paged decode | 72 | 37 | 0.9986× | 0.9987× | 9 |
| **All HD256** | 320 | 218 | 1.1539× | 1.3888× | 18 |
| HD128 Diffusers | 264 | 126 | 1.0013× | 1.0003× | 12 |
| **All forward cases** | 584 | 344 | 1.0822× | 1.0113× | 30 |

![First-pass ASys forward speedups for 584 OperatorsForge inputs](watchlists.png)

The table and chart retain first-pass measurements. We reversed the loading order for all 30 cases below 0.98×. Of these, 4 were still below 0.98×. We then compared all 30 with 21 calls per pass in both orders. Against upstream, 1 remained below 0.98× and the minimum was 0.9783×. Against the parent, the minimum was 0.9920×. The single case below 0.98× against upstream, mixed prefill/decode `pnd-00` row 11, measured 1.0204× against upstream and 1.0179× against the parent with 501 calls per pass. The retest CSV preserves all rounds.

With QSA and decoupled support enabled, the 320 HD256 cases measured **1.3412×** in total against a fresh build of `45dfd055`. In that comparison, 9 inputs started below 0.98× and 0 remained below it on retest (lowest 0.9919×).

We matched all case identifiers and alternated the first build across 16 shards. The primary comparison measured one call per case in the initial run. The comparison with QSA enabled measured five. We independently verified 2,144 timing records against PPU kernel activity in ASys HGTX traces. We also verified the six records from the 501-call follow-up.

For the 30 flagged cases, the first retest order was upstream, PR, PR, upstream. The second order was upstream, parent, PR, PR, parent, upstream, with 21 calls per pass. Each ratio uses mean times across the two directions. The 9 flagged cases with QSA enabled used upstream, PR, PR, upstream with 21 calls per pass.

[584 watchlist cases](watchlists.csv) · [Retests](retests.csv) · [320 HD256 comparisons with QSA enabled](qsa-main-320.csv)

## Accuracy, determinism and compatibility

- Each build of the PR passed 98/98 HD256 tests with the retired variable unset and again with it set to `FALSE`. The QSA-enabled build passed all six additional QSA tests in both runs.
- All 19 deterministic training cases passed three-run bitwise checks for O, LSE, dQ, dK and dV (**95/95 tensors per build**). All five tensors also matched the parent by hash. All 221 uneven packed cases passed five-tensor repeats and matched the parent bitwise.
- All 464 short dense inputs passed full CPU FP32 comparisons and eager/Graph repeat checks. Isolated backward on identical Q, K, V, O, LSE and dOut gave bitwise-identical gradients to upstream on all 464 inputs. The upstream-to-PR time ratio was 1.0002×. The one input below 0.98×, B=3 and S=45, measured 1.0020× on retest.
- In the primary configuration all 322 HD256 backward and 8,514 HD64/128 device kernel entries matched upstream by symbol and instruction bytes. The two configurations matched the parent on all 10,226 and 10,584 disassembled device entries, respectively. All 22 HD64/128 controls matched on O, LSE and peak allocated bytes. In four HD64/128 sliding-window controls (BF16 and FP16 at each width), backward values varied between runs on both upstream and the PR.

| Maximum relative L2 error vs CPU FP32 | O | LSE | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 570 sampled training positions | 0.001377 | 1.225e-07 | 0.003752 | 0.005587 | 0.001979 |
| 464 complete short inputs | 0.001875 | 2.922e-07 | 0.003229 | 0.00323 | 0.002321 |

Bitwise repeatability applies to repeated runs and the comparison with the parent. Optimized forward arithmetic can differ from upstream, so the end-to-end comparison with upstream uses numerical tolerances. The long-sequence reference sampled query rows, used all visible keys and set dOut to zero elsewhere. For S=1, dQ and dK are zero analytically. The largest absolute error in these gradients was 4.947e-06.

## Known backward alignment limitation

An earlier isolated test on upstream and `2670322` failed in `FlashAttnBwdPreprocess` at B=2, S=64 with BF16 `dOut` offset by two bytes. This change leaves that backward path intact. This run verified the caller-side workaround, copying the misaligned gradient to fresh contiguous storage, with bitwise agreement in 27/27 tests per build. We did not repeat the failing launch.

We checked three offset layouts across nine lengths. A view can be logically contiguous at a misaligned address, so `contiguous()` alone may preserve the offset.

```python
if dout.data_ptr() % 16:
    dout = dout.clone(memory_format=torch.contiguous_format)
```

Local tests used ZW-M890P. Coverage excludes full FP8, HD96/192, other devices and the full KV-cache suite.
