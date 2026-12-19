<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Frozen `Value`-machine reference outputs (Rust WAM, R6a)

Until R6a, the pkg_resolver gates proved the heap-cell machine (`CellWam`)
byte-identical to the old `Value` machine (`WamState`) by running the same
binary twice, once under `UW_WAM_VALUE=1`. R6a removes that switch from the
shims (and the `Value` Stage-2 regions), so the `Value` machine's outputs are
frozen here instead. `examples/pkg_resolver/rust/check_value_reference.sh`
regenerates the inputs, checks them against `INPUTS.sha256`, runs the current
binaries and `cmp`s their output with these files.

**Made from:** main `f4f8c28` (the merge of PR #4507), the last commit with the
complete old engine: `git checkout f4f8c28` (or `git worktree add <dir>
f4f8c28`) to run it. See `docs/reports/wam_rust_r6a_value_engine_retirement.md`.

## Files

| file | what | how it was produced at f4f8c28 |
| --- | --- | --- |
| `term_differential.jsonl.gz` | term lane, 2600 seeded cases | `build.sh`; `node examples/pkg_resolver/gen_catalogs.mjs > cases.jsonl`; `UW_WAM_VALUE=1 uw_resolve < cases.jsonl` |
| `term_corpus.jsonl.gz` | term lane, the 51-scenario corpus | `swipl -q -g dump_corpus -t halt examples/pkg_resolver/dump_corpus.pl > corpus.jsonl`; `UW_WAM_VALUE=1 uw_resolve < corpus.jsonl` |
| `bench_40.out.gz`, `bench_5000.out.gz` | `--bench` stdout (timings are on stderr, not here) | `node examples/pkg_resolver/store/gen_scale_catalog.mjs <dir>`; `node examples/pkg_resolver/rust/scale_to_case.mjs <dir> N > case.json`; `UW_WAM_VALUE=1 uw_resolve --bench < case.json` |
| `store_differential.jsonl.gz` | store lane (indexed), 503 cases on the 5k scale stores | `run_differential_rust_store.sh` (builds against `store/.out/scale`); `UW_WAM_VALUE=1 uw_resolve_store < store/.out/scale/cases.jsonl` |
| `store_corpus.jsonl.gz` | store lane, the corpus | `run_corpus_rust_store.sh` (builds against `store/.out/corpus`); `UW_WAM_VALUE=1 uw_resolve_store --corpus < store/.out/corpus/cases.jsonl` |
| `INPUTS.sha256` | SHA-256 of each regenerated input, by name | `sha256sum` of the inputs above |
| `SHA256SUMS` | SHA-256 of the files here | `sha256sum *.gz INPUTS.sha256` (check with `sha256sum -c SHA256SUMS`) |

All outputs were compressed with `gzip -9n` (no name or time stamp). At
f4f8c28 every one of them was also `cmp`-identical to the cell machine's
output on the same input (the default, no `UW_WAM_VALUE`), so the reference
is both machines' answer. The store corpus output equals the term corpus
output.

## Gate counts at f4f8c28

- term differential: 2600 cases, 0 divergences, 0 crashes; term corpus 51/51.
- store differential (indexed): 503 cases, 0 divergences, 0 crashes; store
  corpus 51/51, identical to the term corpus.
- lib tests of the generated crate: 366 (`cargo test --release --lib`), 370
  (`--features paranoid`).

The harness counts before and after R6a, on both machines, are in the R6a
report.

## Lib tests

The region tests (`templates/targets/rust_wam/cell_regions_tests.rs.mustache`)
compared each native cell region with the bridged `Value` region until
f4f8c28. Their frozen form: per random test the number of checks and the
FNV-1a 64 digest of its `region(args) => outcome` lines, in order; and the
242 distinct region calls of the `Value` regions' own unit tests (state.rs,
removed with them) with the outcome the bridged `Value` region gave, as a
table in the test file. The outcomes were recorded at f4f8c28 with a
temporary capture (not committed) on the same code; the cell regions agreed
with the bridged `Value` regions on every one.
