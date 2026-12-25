# Reproduce the window study

Use a clean directory on a three-card ZW-M890P system. Copy this directory's scripts and input JSON files there. Activate PyTorch 2.13.0 and the compatible PPU SDK environment, including the SM89 toolchain settings used for the Hopper extension. Each checkout needs its configured actlize headers. All four builds must use the same toolchain and dependency versions.

| Directory | Commit in liubo0902/flash-attention |
|---|---|
| upstream | 45dfd055547b70a268fd36d2b88f9e271c6ea412 |
| finalbase | 44a246538fd80421e2b9c5366aee301267bbf4fa |
| head | 82bfab04ef72b03bb628d0a6a7d932ad92a13967 |
| optfull | cf4e06a5b4c3b76c90b236207bb9dcb62a02441a |

Keep both follow-up commits in the Git history of optfull for line accounting. With devices 0, 1 and 2 free, run `bash run.sh`. This collects the four suites and reconstructs the CSVs in `docs`. The harness uses the ninja compile commands and the extension link line saved by setup.py. The replay tests and ablation controls target the specific source revisions above. The benchmark-only changes in variants.py and alt.py apply only to test copies. They never change the production checkouts.

The test harness loads extensions into separate operator namespaces so the same input and saved forward can be used across implementations. The baseline, upstream and optimized variants link their own backward objects. The controlled probes share the former PR head's unchanged objects and specialize its BF16 window kernel. Early wait and unbatched cursor variants are separate device builds. Other controls change only host dispatch. The `SWA_TEST` and `SWA_TRACE` variables exist only in the probe builds.

For an optional ASys cross-check, set PYTHONPATH as in run.sh, select one idle card and run the following commands from the working directory.

```bash
asys profile -s none -t hggc,hgtx -c hggcProfilerApi --capture-range-end stop -o trace python3 -Bu trace145.py
asys export -o results/trace.sqlite trace.asysrep
python3 -B trace_read.py
```

Timing comparisons use the device-event measurements. The trace identifies kernels and grid shapes independently. The CSV group times permit offline reanalysis without a PPU.
