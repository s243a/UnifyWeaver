# Cross-target WAM parity matrix

Small SWI comparison for JavaScript WAM, Rust Value, and Rust Cells.

Keyed lookup walks 200 `edge(kN, N)` facts by clause search. That is not
the Rust T9 fact-table path (`fact_table_inline(true)`).

```bash
bash benchmarks/cross_target_wam_parity/run.sh
bash benchmarks/cross_target_wam_parity/run.sh --root /path/to/checkout --out /tmp/parity
```

Cases:

- `lookup`: every key `k0`..`k199`, ordered answers `0`..`199`
- `fib`: `cfib(N, F)` for `N=0..10`, printing `F`
- `member`: ordered enumeration of `cmem(X, [a,b,c])`
- `retry`: ordered enumeration of `js_retry_enum/1` (`a`, `b`, `a`)

The runner marks `HARNESS_BROKEN`, missing, extra, and ordered mismatch
separately. Unsupported predicates exit the enumerator with status 3.
