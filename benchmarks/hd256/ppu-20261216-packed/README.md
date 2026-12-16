# HD256 packed training on ZW-M890P

16 December 2026 · [Backward PR #109](PR109.md) · [Combined PR #102](PR102.md)

Each CSV compares single-card calls. See the reports for per-build flags, measurement definitions, accuracy gates and limits.

- [38 training cases](matrix-38.csv)
- [15 packed workloads](focus-15.csv) and [40 two-sequence boundaries](boundary-40.csv)
- [48 sliding-window workloads](windows-48.csv)
- [Build identities and validation](summary.json)

The per-case CPU comparisons require identical finite masks and relative L2 at most 0.02 or maximum absolute error at most 1e-5. The separate public backward comparison requires full-gradient relative L2 below 0.01. Repeatability compares repeated calls on the same build and device. A difference from a reference build is assessed separately.
