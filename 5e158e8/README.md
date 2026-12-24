# HD256 training backward on ZW-M890P

Measurements for [PR #146](https://github.com/t-head/flash-attention-for-sail/pull/146) against FA3 on [v2.8.2 at a3741b2](https://github.com/t-head/flash-attention-for-sail/commit/a3741b28ad2b2a35d93c7bead82c4e180c8fbb58). The device has 39 CUs. The builds used HGGC 13.3 and PyTorch 2.11.0.

| Build | Source | Git tree |
| --- | --- | --- |
| standalone | [#146 at 5e158e8](https://github.com/liubo0902/flash-attention/commit/5e158e8f76fb4aae104203a26917a924440b3c1b) | `761115fb7b56b4f6b7e2144b903aa647050138d6` |
| combined | #146 plus [#144 at 842f57c](https://github.com/liubo0902/flash-attention/commit/842f57c0008bbfba32359d17d98cd0a5eb773049) | `772c4dfd08e8c37ae8edfbc540102f181cd5bfaa` |

Both primary builds use `FLASH_ATTENTION_ENABLE_D256_TRAINING_BWD=TRUE` at compile time. The suffix `_off` identifies a separate build with this option disabled. The combined build retains #144 in both settings.

## Results and data

![HD256 backward speedup](hd256-bwd.png)

- [Summary](summary.csv) gives ratios of summed mainline times to summed test times. The attention step sums forward and backward. The measured workloads overlap across groups. Each comparison uses its own mainline run on the same card.
- The 1,834 full-window cases per build split into [standalone deterministic](standalone-det.csv), [standalone non-deterministic](standalone-non-det.csv), [combined deterministic](combined-det.csv) and [combined non-deterministic](combined-non-det.csv). [HD64 and HD128](controls.csv) are separate. The two builds share the same case list.
- [OperatorsForge](hd256-opf.png) covers the 264 BF16 rows with case prefixes `full/training-` and `other/training-`. Each cell uses 11 head configurations.
- [81 flagged workloads](target81.csv) form a subset of the [113 HD256 workloads plus 16 controls](rerun129.csv). These used 16 timed pairs per case. The [32-pair recheck](recheck.csv) covers the union of 13 first-pass slowdowns, 8 small slowdowns from the 81 and 16 controls. [Five-process check](short.csv) gives paired percentage changes for four sub-millisecond workloads, each with 100 pairs per process. [Single-tile check](independent.csv) uses 90 pairs.
- [Build sample](sample.csv) covers 183 workloads per build, including 16 controls. [Build recheck](flag-recheck.csv) covers the seven workloads where either disabled build was more than 3% slower. All four builds ran the same seven cases with 32 timed pairs. These checks leave the matrix unchanged.
- [Repeat checks](repeat.csv) cover 78 deterministic workloads per enabled build, each with a different seed from the primary run and three additional executions. [Validation summary](validation.csv) includes FP32 comparisons, targeted repository tests and safety checks.
- [Memory boundaries](boundary.csv) use fixed causal BF16, batch 1, deterministic backward and three alternating pairs at each point. Peaks were identical across the three runs. All deltas are measured peak differences between builds, in MiB. The requested peak is the allocator's requested-byte high-water mark above the starting value. The 256 MiB cap in the PR applies only to extra reduction workspace requests.
- [ASys, ACU and SASS](profile.csv) report four-call trace averages, counters and static instruction counts for seven workloads. The trace predates the final single-tile host dispatch change. Those workloads retained the same kernel selection and device objects. [Compiled resources](resources.csv) cover 30 scheduled instances per build.

## Reading the measurements

Each pair uses identical inputs and dOut, with both implementations in one process. The timing harness alternates execution order and averages the two order-specific medians when both are available. The full matrix uses two timed backward calls and one or two forward calls per side, plus correctness checks. The backward time includes all three gradients. A slowdown above 3% means `test_bwd_ms > 1.03 * main_bwd_ms`. Each run retains its own measurements.

For each step the harness subtracts starting allocated bytes from peak allocated bytes, with inputs and dOut already live. A positive `delta_MiB` means the test build used more memory. The matrix measures peaks in the correctness pass. The boundary test also clears cached blocks, checks equal starting allocations, alternates order and measures requested bytes.

`H` and `Hkv` count Q and KV heads. Length arrays identify individual sequences. `flags` records extra settings such as the CU margin and padded stride. Gradient errors are relative L2 fractions. `grad_equal_main` compares all three gradients to mainline bitwise. `repeat_bits` compares deterministic runs within the same build and configuration. Blank repeat fields indicate non-deterministic backward.

![Flagged workloads](hd256-81.png)

![Observed peak changes](hd256-memory.png)
