# FlashAttention 3 on PPU · HD256 forward results

[PR #108](https://github.com/t-head/flash-attention-for-sail/pull/108) · [Code at `2670322`](https://github.com/liubo0902/flash-attention/commit/26703226f187d20e854497f1f4657552a0fb68ea) · [Reference at `45dfd055`](https://github.com/t-head/flash-attention-for-sail/commit/45dfd055547b70a268fd36d2b88f9e271c6ea412)

**Enable the BF16 HD256 forward optimization by default on eligible SM89 PPUs.** Forward ran faster on all 38 training configurations. Summed forward time dropped from 14.33 s to 10.52 s (**1.3617×**). Summed backward time changed by 0.0014%. Peak allocated bytes matched upstream for every measured training, short dense and uneven packed input.

**Scope.** This revision removes the backward input normalization and the direct backward test from the forward change. The backward entry point, argument handling, padding and kernels match upstream. The Python interface and CI configuration are unchanged.

Refs #101. This is the forward component of #102 and builds independently of #109.

## Comparison

We compared [PR #108 at `2670322`](https://github.com/liubo0902/flash-attention/commit/26703226f187d20e854497f1f4657552a0fb68ea) with a source build of [`v2.8.2@45dfd055`](https://github.com/t-head/flash-attention-for-sail/commit/45dfd055547b70a268fd36d2b88f9e271c6ea412) on two ZW-M890P cards on 19 Dec 2026. Each input stayed on one card across builds. A speedup above 1× favors this PR. Total ratios divide summed upstream times by summed PR times. Geometric means weight each input equally.

Both main builds have QSA and decoupled support disabled. A separate HD256 comparison enables both features and uses the explicit opt-out build as its reference. We used the default value of `FLASH_ATTENTION_ENABLE_D256_TRAINING_FWD` in the PR builds. We rebuilt the changed host unit, verified the reused object files and relinked the extensions. We checked the loaded binary hashes before measurement. The base build came from upstream source at the commit above.

## Training with full gradients

We ran 19 fixed-length and THD inputs in both backward modes with causal BF16, 16 Q heads, 2 KV heads, D=256, scale 0.0625, one split and full dQ/dK/dV. Each forward time averages the device-event medians from two passes in opposite orders. We timed backward in a separate pass. Equal peaks require an exact match in both forward and full-step peak allocated bytes.

| Backward mode | Cases | FWD ms, upstream → PR | FWD total ratio | FWD geomean | BWD ms, upstream → PR | Equal peaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 19 | 7,155.13 → 5,234.17 | 1.3670× | 1.3113× | 28,494.79 → 28,476.48 | 19/19 |
| Non-deterministic | 19 | 7,174.30 → 5,288.68 | 1.3565× | 1.3079× | 22,499.08 → 22,516.67 | 19/19 |
| **Total** | 38 | 14,329.44 → 10,522.86 | 1.3617× | 1.3096× | 50,993.88 → 50,993.15 | 38/38 |

Backward took longer on 24 of 38 inputs. The largest increase was 0.81% at deterministic B=1, S=2,048 (1.1234 → 1.1325 ms). The maximum forward and full-step allocations were 6,672.05 MiB and 21,049.87 MiB on both builds. Summing the two timed phases gives 65,323.31 → 61,516.01 ms across the 38 configurations (1.0619×). This sum estimates the attention step. It excludes the rest of the model.

![Forward speedup for 38 training configurations and 101 additional GQA cases](forward.png)

For dense inputs, the tokens column in [the matrix CSV](forward-38.csv) contains one length per batch element. For THD it lists segment lengths. With one segment, `cu_seqlens` is [0, S]. Each case uses the same seeded inputs and full output gradient on both builds. The two backward modes run on separate cards. We compare builds within a mode.

### Peak allocated memory

| Matrix | Cases | Max FWD MiB (both) | Max full step MiB (both) | Both peaks equal |
| --- | ---: | ---: | ---: | ---: |
| Training | 38 | 6,672.05 | 21,049.87 | 38/38 |
| Short dense | 464 | 52.13 | 228.06 | 464/464 |
| Uneven packed | 221 | 1,365.84 | 5,088.42 | 221/221 |

We measured the framework's maximum allocated bytes in separate runs outside Graph capture. The statistic includes inputs and live outputs. Full-step measurements also include backward workspaces and the three gradients. The table shows maxima across each set. Each paired case matched in bytes before rounding. The sets overlap.

## Short dense and uneven packed inputs

The 25 targeted inputs took **328.75 → 286.87 µs** in total. All 16 that switched to the direct grid improved. Among the nine that kept the upstream grid, B=2 with S=63 and S=64 took 0.006 and 0.020 µs longer. The dense sets overlap. The extended sweep includes the 464 short and 674 boundary cases.

| Forward Graph replay | Cases | Faster | Total ratio | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| Targeted short inputs | 25 | 23 | 1.1460× | 0.9986× |
| ↳ Direct PackGQA grid | 16 | 16 | 1.2086× | 1.1563× |
| ↳ Unchanged grid | 9 | 7 | 1.0035× | 0.9986× |
| Short dense | 464 | 449 | 1.2616× | 0.9885× |
| Tile and grid boundaries | 674 | 632 | 1.1569× | 0.9644× |
| Extended dense sweep | 1,490 | 1,318 | 1.0833× | 0.9644× |
| Uneven packed sequences | 221 | 207 | 1.0394× | 0.9952× |

![Upstream and PR Graph replay times for 25 short dense configurations](short.png)

The extended sweep kept the initial three-round measurements. Its two entries below 0.98×, B=31 S=63 and B=80 S=25, measured 1.0466× and 1.0019× with 15 rounds per loading order. All 464 short dense and 221 uneven packed inputs matched upstream in forward and full-step peak allocated bytes.

- For the dense sweep we alternated Graph replays in ABBA and BAAB order on identical inputs and one stream. One extension used a separate registration namespace. The 25 targets used 15 rounds for each loading order. The outputs and LSE of those 25 cases matched upstream bitwise. Eager forward across the 464 original shapes measured 1.1020× in total.
- In the 1,490-case comparison against the QSA-enabled opt-out build, B=80 S=25 was the only first-pass result below 0.98×. It measured 1.0033× on the longer rerun.
- The 221 packed inputs used forward and reverse passes. Their configuration labels give the segment count, common length, exceptional length and position. With 255 segments of 97 tokens and a final 4,097-token segment, time fell from 1,082.53 to 1,048.16 µs. The maximum packed slowdown was 0.48%.
- In [the short dense CSV](short-dense.csv), `speedup` is the three-round ratio. `paired_retest` and `boundary_retest` record separate, longer sweeps. The `vs_off_qsa` columns compare builds with QSA and decoupled support enabled. Empty fields indicate inputs outside the corresponding subset.

[25 short cases](short-25.csv) · [Short dense sweep](short-dense.csv) · [221 packed cases](packed-221.csv)

### Backward control

To isolate backward, we passed both implementations the same tensors, including the saved forward output and LSE. The 464 short inputs measured 0.9997× in total. All dQ/dK/dV tensors matched upstream bitwise. Two initial ratios fell below 0.98×. We tested 12 inputs with ten fresh captures per loading order, alternating which implementation captured first. B=13 S=64 moved from 0.9715× to 1.0046× and B=3 S=45 moved from 0.9795× to 1.0052×. The lowest ratio in the 12-case retest was 0.9927×. The upstream self-comparison reached a minimum of 0.9936×.

## OperatorsForge training watchlists

ASys measured operator time for all 584 forward cases in OpenOPForge `36b62b3`. All 101 additional GQA inputs in the 180-case training suite ran faster. Their geometric mean speedups were **1.3634× causal** and **1.6562× bidirectional**. HD128 Diffusers accounted for 96.1% of upstream time.

| Forward watchlist | Cases | Faster | Geomean | Total ratio | Below 0.98× |
| --- | ---: | ---: | ---: | ---: | ---: |
| HD256 training | 180 | 152 | 1.2967× | 1.5168× | 1 |
| ↳ Additional GQA | 101 | 101 | 1.5128× | 1.5568× | 0 |
| 　↳ Causal | 47 | 47 | 1.3634× | 1.3815× | 0 |
| 　↳ Bidirectional | 54 | 54 | 1.6562× | 1.6421× | 0 |
| HD256 paged prefill | 26 | 11 | 0.9982× | 0.9989× | 1 |
| HD256 mixed prefill/decode | 42 | 19 | 0.9992× | 0.9995× | 1 |
| HD256 paged decode | 72 | 34 | 0.9963× | 0.9994× | 9 |
| **All HD256** | 320 | 216 | 1.1561× | 1.4090× | 12 |
| HD128 Diffusers | 264 | 114 | 0.9983× | 0.9998× | 10 |
| **All forward cases** | 584 | 330 | 1.0819× | 1.0113× | 22 |

![First-pass ASys forward speedups for 584 OperatorsForge inputs](watchlists.png)

The table and chart retain first-pass results. Of the 22 inputs below 0.98×, three stayed below it after reversing order. We retested all 22 with 21 calls per pass in both orders. The minimum was 0.9848× against upstream and 0.9853× against the explicit opt-out build. The lowest ratio against upstream was paged decode `decode-01`, row 4.

With QSA and decoupled support enabled, the 320 HD256 cases measured **1.3397×** in total against explicit opt-out. All ten inputs initially below 0.98× reached at least 0.9941× on retest.

### Timing and reruns

We matched the 584 case identifiers and alternated which build ran first across the 16 shards. The first pass used one invocation per case for the upstream comparison and five for the QSA-enabled comparison. We independently verified 2,068 timing records against PPU active time in the ASys HGTX traces.

For the 22 flagged cases we ran upstream, PR, PR, upstream, then repeated the comparison with 21 calls per pass in the order upstream, opt-out, PR, PR, opt-out, upstream. Each ratio uses the mean time for each version across the two directions. For the 10 flagged QSA-enabled inputs the order was opt-out, PR, PR, opt-out with 21 calls per pass. The table and plot use the original observations throughout.

[584 watchlist cases](watchlists.csv) · [Retests](retests.csv) · [320 switch comparisons](switch-320.csv)

## Accuracy and determinism

- Both default builds passed 98/98 HD256 tests. Both opt-out builds passed 97 with one expected large-stride skip. All six QSA tests passed in both switch states.
- For the 19 deterministic training inputs, O, LSE, dQ, dK and dV were bitwise identical across three runs (95/95 full tensors). Both default builds also matched the parent revision's 95 tensor hashes. All 221 packed inputs passed the five-tensor repeat check.
- All 464 short dense inputs passed full CPU FP32 comparisons and eager/Graph bitwise checks. Replaying backward with the same Q, K, V, O, LSE and dOut gave bitwise-identical gradients to upstream on all 464, with a total time ratio of 0.9997×.
- At 570 sampled training positions with sparse dOut, maximum relative L2 errors against CPU FP32 were bounded by 0.001378 for O, 1.23e−7 for LSE and 0.003752 / 0.005587 / 0.001979 for dQ / dK / dV.
- All 322 HD256 backward and 8,514 HD64/128 device entries matched upstream by symbol and instruction bytes. Four HD64/128 sliding-window controls showed backward bit differences on both builds.

| CPU FP32 reference, relative L2 bounds | O | LSE | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 464 full short inputs | 0.001876 | 2.93e−7 | 0.003229 | 0.003230 | 0.002321 |
| 570 sampled positions across 38 training cases | 0.001378 | 1.23e−7 | 0.003752 | 0.005587 | 0.001979 |

Bounds are rounded up. For S=1 the analytical dQ and dK are zero. Their maximum absolute error was below 4.95e−6. The long-input reference sampled 15 query positions per configuration and used all visible keys and values in the corresponding segment. Full-tensor repeat checks were separate. For non-deterministic backward we checked numerical accuracy only.

The initial QSA-enabled reference run stopped in CPU `logsumexp`. A clean rerun with unchanged settings and a separate single-threaded CPU reference check both passed. The device tensor hashes agreed across runs.

### Compatibility

All 22 HD64/128 controls matched upstream on O, LSE and peak allocated bytes. The four cases with backward bit variability used window (511, 127) in BF16 and FP16. On 20 controls with more samples, total eager forward/backward ratios were 0.9998× / 0.9998× and Graph forward/backward ratios were 1.0007× / 0.9979×. With QSA and decoupled support enabled, all 322 HD256 backward and 8,520 HD64/128 device entries also matched across switch settings.

### Known backward alignment limitation

At B=2, S=64 with BF16 `dOut` starting two bytes off alignment, both upstream and this revision fail in `FlashAttnBwdPreprocess`. The previous revision handled this input by copying it in backward. Restoring upstream behavior removes that protection. Copying the misaligned gradient into fresh contiguous storage at the call site restored bitwise agreement in 27/27 tests per build.

We reproduced the failure in isolated processes at head strides of 257 and 264 elements. Both layouts passed at S=7, 49, 63, 65, 127 and 129. The processes stopped at S=64 before reaching S=128 or 2,048. Aligned padded Q/K/V and aligned dOut passed all 18 checks. This forward-only PR leaves gradient handling to upstream.

The caller-side workaround below was validated on both builds across nine lengths and three offset layouts. A view can be logically contiguous and still start at a misaligned address, so `contiguous()` alone may keep the original storage.

```python
if dout.data_ptr() % 16:
    dout = dout.clone(memory_format=torch.contiguous_format)
```

Local tests covered ZW-M890P. They exclude full FP8, HD96/192, other devices and the full KV-cache suite.
