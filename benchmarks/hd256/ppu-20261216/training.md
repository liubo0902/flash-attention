# HD256 forward and backward training on ZW-M890P

16 December 2026 · [Combined PR #102](https://github.com/t-head/flash-attention-for-sail/pull/102) · [All 38 paired measurements in CSV](training-38.csv) · [Forward-only report](forward.md)

The combined build improved forward and backward in all 38 comparisons. Peak allocated memory fell in 35 and stayed equal in three. The largest reduction was 9,347.79 MiB for deterministic fixed B=2 at S=131,073.

![Training time ratios for each layout and length](training.png)

## Builds and measurement

- Baseline [FA3 v2.8.2 at f0b5ad8](https://github.com/t-head/flash-attention-for-sail/commit/f0b5ad8ea82bffc25ce551a698317c30b533ad14). Combined [c5b60c6](https://github.com/liubo0902/flash-attention/commit/c5b60c6fdd0e255685202abe98e980801a285f24) contains forward `240a8eb` and backward `93d30ff`. The extension SHA-256 prefixes were `34feb3fe596f` and `809bcfe62e83`, respectively.
- Built from source with Actlize `6f21eb9`, HGGC 13.3, SM89, PyTorch 2.11, HD128 and HD256. Set both `FLASH_ATTENTION_ENABLE_D256_TRAINING_FWD=TRUE` and `FLASH_ATTENTION_ENABLE_D256_TRAINING_BWD=TRUE` for the combined build. QSA and FP8 were excluded.
- BF16 causal GQA with 16 Q heads, 2 KV heads, head dimension 256, full window, no dropout, scale 0.0625, one split. Fixed uses BSHD. THD uses identical device int32 cumulative Q and K lengths. Inputs and dOut use the same per-shape seeds across builds. Backward computes all three gradients with `torch.autograd.grad`.
- Each case runs on one card. The two determinism settings use different cards of the same model. Compare builds within each setting. Run upstream / PR / PR / upstream and reverse the case order on alternating passes. Each case has a forward warmup, with a backward warmup for lengths up to 2,049. Each pass uses the median of at least three device-event samples. The reported times are medians of the two passes for each build.
- Peak is the largest PyTorch allocated byte count across samples, including inputs, dOut, output and all gradients. Speedup divides the upstream time by the combined time. The geometric mean weights each configuration equally. The total ratio divides sums of per-case medians and weights long sequences more heavily.

| Determinism | Forward total ms, upstream / PR | Fwd GM | Fwd total ratio | Backward total ms, upstream / PR | Bwd GM | Bwd total ratio | Peak lower / equal / higher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| On | 7,130.77 / 5,208.29 | 1.332× | 1.369× | 28,468.92 / 18,945.79 | 1.463× | 1.503× | 18 / 1 / 0 |
| Off | 7,146.63 / 5,301.24 | 1.305× | 1.348× | 22,508.70 / 16,114.95 | 1.388× | 1.397× | 17 / 2 / 0 |
| All | 14,277.40 / 10,509.53 | 1.318× | 1.359× | 50,977.62 / 35,060.75 | 1.425× | 1.454× | 35 / 3 / 0 |

## Per-case results

Each timing cell gives **forward ms / backward ms / training peak GiB**. The peak difference is upstream minus PR. A positive value means less memory allocated.

### Deterministic on

| Layout and lengths | Upstream | Combined PR | Fwd | Bwd | Saved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| THD 32,768 | 37.684 / 165.830 / 2.573 | 27.153 / 106.039 / 2.568 | 1.388× | 1.564× | 4.25 |
| THD 65,536 | 150.178 / 635.069 / 5.141 | 107.945 / 407.993 / 5.137 | 1.391× | 1.557× | 4.26 |
| THD 98,304 | 336.521 / 1406.284 / 7.709 | 247.456 / 899.530 / 7.705 | 1.360× | 1.563× | 4.26 |
| THD 98,554 | 339.012 / 1416.431 / 7.729 | 251.309 / 910.041 / 7.728 | 1.349× | 1.556× | 1.11 |
| Fixed 1 × 2,048 | 0.264 / 1.132 / 0.110 | 0.229 / 0.952 / 0.110 | 1.155× | 1.189× | 0.00 |
| Fixed 2 × 2,049 | 0.446 / 2.437 / 0.330 | 0.384 / 1.895 / 0.223 | 1.161× | 1.286× | 110.50 |
| Fixed 2 × 131,072 | 1241.570 / 4567.156 / 14.047 | 894.316 / 3182.041 / 11.422 | 1.388× | 1.435× | 2,688.03 |
| Fixed 2 × 131,073 | 1243.632 / 4577.926 / 20.557 | 893.550 / 3177.741 / 11.428 | 1.392× | 1.441× | 9,347.79 |
| Packed 129 + 513 + 2,048 | 0.276 / 1.360 / 0.223 | 0.235 / 1.187 / 0.153 | 1.175× | 1.146× | 71.50 |
| Packed 32,768 + 65,536 + 32,769 | 232.536 / 952.732 / 10.283 | 162.163 / 807.052 / 7.032 | 1.434× | 1.181× | 3,329.78 |
| THD 97,902 | 335.606 / 1397.207 / 7.683 | 244.093 / 894.910 / 7.677 | 1.375× | 1.561× | 6.51 |
| THD 97,805 | 335.295 / 1395.325 / 7.674 | 249.087 / 895.052 / 7.672 | 1.346× | 1.559× | 2.57 |
| THD 97,800 | 334.617 / 1394.453 / 7.674 | 249.429 / 893.651 / 7.671 | 1.342× | 1.560× | 2.45 |
| THD 97,869 | 334.553 / 1397.060 / 7.682 | 250.194 / 895.414 / 7.676 | 1.337× | 1.560× | 6.51 |
| THD 97,883 | 335.247 / 1397.951 / 7.683 | 249.252 / 896.446 / 7.676 | 1.345× | 1.559× | 6.51 |
| THD 97,927 | 335.722 / 1398.785 / 7.688 | 248.813 / 899.936 / 7.686 | 1.349× | 1.554× | 1.26 |
| THD 97,855 | 335.285 / 1395.143 / 7.677 | 249.287 / 895.039 / 7.673 | 1.345× | 1.559× | 3.74 |
| THD 131,072 | 598.211 / 2479.053 / 10.278 | 445.611 / 1592.294 / 10.274 | 1.342× | 1.557× | 4.27 |
| THD 131,073 | 604.114 / 2487.588 / 10.278 | 437.783 / 1588.579 / 10.277 | 1.380× | 1.566× | 1.29 |

### Deterministic off

| Layout and lengths | Upstream | Combined PR | Fwd | Bwd | Saved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| THD 32,768 | 37.627 / 120.678 / 2.573 | 27.353 / 87.041 / 1.758 | 1.376× | 1.386× | 833.75 |
| THD 65,536 | 150.442 / 483.520 / 5.141 | 109.308 / 346.064 / 3.514 | 1.376× | 1.397× | 1,665.75 |
| THD 98,304 | 339.361 / 1084.397 / 7.709 | 256.177 / 771.330 / 5.270 | 1.325× | 1.406× | 2,497.75 |
| THD 98,554 | 339.421 / 1090.076 / 7.729 | 257.919 / 775.442 / 5.284 | 1.316× | 1.406× | 2,504.10 |
| Fixed 1 × 2,048 | 0.247 / 0.655 / 0.110 | 0.233 / 0.623 / 0.110 | 1.058× | 1.052× | 0.00 |
| Fixed 2 × 2,049 | 0.458 / 1.841 / 0.330 | 0.385 / 1.140 / 0.223 | 1.191× | 1.615× | 110.50 |
| Fixed 2 × 131,072 | 1245.900 / 3816.258 / 14.047 | 909.179 / 2749.062 / 14.047 | 1.370× | 1.388× | 0.00 |
| Fixed 2 × 131,073 | 1244.362 / 3830.772 / 20.556 | 908.040 / 2749.228 / 14.050 | 1.370× | 1.393× | 6,662.50 |
| Packed 129 + 513 + 2,048 | 0.266 / 0.934 / 0.223 | 0.236 / 0.665 / 0.153 | 1.125× | 1.403× | 71.50 |
| Packed 32,768 + 65,536 + 32,769 | 230.207 / 725.293 / 10.283 | 173.056 / 519.329 / 7.031 | 1.330× | 1.397× | 3,329.78 |
| THD 97,902 | 333.373 / 1074.465 / 7.683 | 249.665 / 770.032 / 5.251 | 1.335× | 1.395× | 2,490.00 |
| THD 97,805 | 336.203 / 1072.685 / 7.674 | 250.842 / 766.893 / 5.247 | 1.340× | 1.399× | 2,485.80 |
| THD 97,800 | 335.903 / 1072.959 / 7.674 | 254.299 / 766.499 / 5.246 | 1.321× | 1.400× | 2,485.69 |
| THD 97,869 | 336.824 / 1073.779 / 7.682 | 254.549 / 765.936 / 5.250 | 1.323× | 1.402× | 2,490.00 |
| THD 97,883 | 334.639 / 1075.443 / 7.682 | 252.018 / 768.490 / 5.251 | 1.328× | 1.399× | 2,490.00 |
| THD 97,927 | 336.585 / 1076.302 / 7.688 | 253.012 / 766.590 / 5.256 | 1.330× | 1.404× | 2,490.00 |
| THD 97,855 | 336.284 / 1073.350 / 7.677 | 254.297 / 766.281 / 5.248 | 1.322× | 1.401× | 2,486.98 |
| THD 131,072 | 602.749 / 1915.675 / 10.278 | 451.556 / 1371.609 / 7.026 | 1.335× | 1.397× | 3,329.75 |
| THD 131,073 | 605.776 / 1919.618 / 10.278 | 439.113 / 1372.700 / 7.027 | 1.380× | 1.398× | 3,329.78 |

## Accuracy and determinism

All 152 selected regression tests passed. The CPU FP32 comparisons below report the largest relative L2 error for each available tensor. The 70-case suite checks complete tensors. The other suites include sampled rows and forward-only cases. Finite masks matched. The accuracy criterion per tensor was relative L2 ≤ 0.02 or maximum absolute error ≤ 1e−5.

| Suite | O | LSE | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short Q, cross-attention and uneven packed, 70 | 0.0023592 | 7.52e−8 | 0.003358 | 0.003368 | 0.002354 |
| Head counts and masks, 24 | 0.002401 | 8.68e−8 | 0.004315 | 0.005985 | 0.002400 |
| Layouts, windows and inference, 17 | 0.002395 | 7.47e−8 | 0.006161 | 0.011055 | 0.002337 |

The original 38 cases matched the forward-only build bitwise for O and LSE. Sampled CPU FP32 checks gave maximum relative L2 errors of 0.001373 and 1.19e−7. In the 19 deterministic cases, two repeats matched the first run bitwise for O, LSE, dQ, dK and dV. All five uneven packed workloads passed 16 runs per seed across three seeds. A single-head 64K window (512, 0) passed 128 runs and a separate 128-run dQ check with fixed forward results. No bitwise claim is made for nondeterministic backward.

## Scope and history

This comparison measures the combined build on the 38 causal training cases. The [forward-only profiling and watchlists](forward.md) and [backward-only sliding-window tests](https://github.com/t-head/flash-attention-for-sail/pull/109) were collected separately. The standalone backward watchlist found a maximum 64 MiB peak increase for sliding windows. The memory result above applies only to the listed 38 cases.

<details>
<summary>Reproduce the operator call</summary>

```python
import torch
from flash_attn_interface import flash_attn_varlen_func

S = 98_554
rng = torch.Generator(device="cuda").manual_seed(20_261_205 + S)

def tensor(heads, requires_grad=False):
    return torch.randn(
        (S, heads, 256), dtype=torch.bfloat16, device="cuda",
        generator=rng, requires_grad=requires_grad,
    )

q, k, v = tensor(16, True), tensor(2, True), tensor(2, True)
dout = tensor(16)
cu = torch.tensor([0, S], device="cuda", dtype=torch.int32)
out = flash_attn_varlen_func(
    q, k, v, cu, cu, S, S, softmax_scale=0.0625,
    causal=True, num_splits=1, window_size=(-1, -1), deterministic=True,
)
dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
```

</details>

<details>
<summary>Historical FA2 controls at 4f0dae8, excluded from the new comparison</summary>

### Validation on the synced head

Rebuilt all 37 extension objects at `4f0dae8` and tested on ZW-M890P with PyTorch 2.11.0. The validation build enabled HD128 and D256, targeted CUDA-compatible SM89, and used the BF16/FP16 configurations. The binary SHA-256 starts with `e8c1ef51a48a`. In the initial build using the native PPU architecture flags through the compatibility SDK, the HGGC runtime rejected the dynamic shared-memory attribute request on this pod.

- **Regression tests.** 67 selected D256, HD128 and API compatibility tests passed.
- **Precision.** Nine independent CPU FP32 reference checks passed. Maximum relative L2 error was 0.23% for output, 0.35% for dQ, 0.40% for dK and 0.24% for dV. The checks include packed empty and rectangular input, fixed B=2 at 131,073 tokens and the seven sliding-window cases.
- **Bitwise determinism.** Output, LSE, dQ, dK and dV matched bitwise across eight repeats in each of the seven sliding-window cases and two repeats in all ten deterministic performance workloads. The broader pre-sync matrix passed 113/113 deterministic configurations after the sliding-window fix.

### Performance on the synced head

Each comparison used one ZW-M890P, BF16 D256, 16 query heads, two KV heads, full-window causal attention, `softmax_scale=0.0625` and zero dropout. The single-sequence THD workloads used device int32 cumulative lengths `[0, S]`. Forward and full dQ/dK/dV backward latencies are device-event medians. Peak is PyTorch allocated device memory, including live input tensors. The benchmark completed 20 FA3 timings and 10 matched FA2 controls. The FA2 controls cover both deterministic settings for the four single-sequence THD lengths and fixed B=2 at 131,073 tokens. [FA2 reference source](https://github.com/t-head/flash-attention-for-sail/commit/a4cec47cc20058dca64c858d56234129fbac12f9).

### Single-sequence THD

Each cell gives forward ms / backward ms / peak allocated GiB.

| Tokens | FA2 True | FA3 True | FA2 False | FA3 False |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 39.25 / 207.15 / 3.135 | 28.20 / 123.25 / 2.572 | 39.15 / 124.75 / 2.139 | 28.09 / 94.63 / 1.766 |
| 65,536 | 152.32 / 821.04 / 6.272 | 111.19 / 474.09 / 5.148 | 152.48 / 494.33 / 4.268 | 111.44 / 372.63 / 3.522 |
| 98,304 | 339.91 / 1837.36 / 9.401 | 249.35 / 1053.34 / 7.717 | 339.61 / 1108.92 / 6.397 | 249.01 / 834.04 / 5.278 |
| 98,554 | 341.73 / 1840.81 / 9.425 | 250.68 / 1057.98 / 7.738 | 341.53 / 1114.65 / 6.413 | 250.64 / 838.42 / 5.292 |

With `deterministic=True`, FA3 delivered 1.36–1.39× forward speed and 1.68–1.74× backward speed relative to FA2. At 98,554 tokens, peak allocated memory fell 17.9% from 9.425 to 7.738 GiB.

### Fixed-length and packed THD

| Workload | FA3 deterministic=True | FA3 deterministic=False |
| --- | ---: | ---: |
| Fixed B=1, S=2,048 | 0.194 / 0.955 / 0.118 | 0.188 / 0.658 / 0.118 |
| Fixed B=2, S=2,049 | 0.354 / 1.935 / 0.230 | 0.362 / 1.212 / 0.230 |
| Fixed B=2, S=131,072 | 882.86 / 3690.17 / 11.430 | 882.79 / 2958.36 / 14.055 |
| Fixed B=2, S=131,073 | 883.57 / 3695.04 / 11.436 | 883.96 / 2960.85 / 14.058 |
| Packed THD (129, 513, 2,048) | 0.217 / 1.160 / 0.162 | 0.217 / 0.736 / 0.162 |
| Packed THD (32,768, 65,536, 32,769) | 168.88 / 1085.79 / 7.039 | 168.85 / 562.48 / 7.039 |

For deterministic fixed B=2, the 131,072 to 131,073 boundary added 0.08% forward latency, 0.13% backward latency and 5.84 MiB peak allocated memory. At 131,073 tokens, the matched FA2 runs measured 1202.33 / 4953.90 / 21.547 with `deterministic=True` and 1202.54 / 3948.77 / 17.543 with `deterministic=False`.

</details>
