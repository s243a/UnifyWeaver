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
separately. Missing and extra answers are counted with multiplicity, so
if SWI returns `a`, `b`, `a` and a target returns `a`, `b`, the second
`a` is reported as missing. Unsupported predicates exit the enumerator
with status 3.

The runner exits nonzero if a Rust build fails, a harness is broken, or
any answer list mismatches SWI. Reusing `--out` removes the previous
Rust binary before `cargo build`, so a failed rebuild cannot execute a
stale binary.
