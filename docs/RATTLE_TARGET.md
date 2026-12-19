# Rattle target

Status: Stage 0 scaffold. Pinned against anthropics/rattle commit `3237c1496bb7` (Dec 17, 2026).
Rattle is an unmaintained research preview (x86-64 Linux only).

Emitted files are `.rs`, which Rattle treats as its Rust dialect, and which stock
`rustc --edition 2024` also accepts. Stages 0 to 4 are checked without the Rattle
compiler. Contracts (`.rt`, `requires`/`ensures`) are a later optional track.

Test: `swipl -g run_tests -t halt tests/test_rattle_target.pl`

Stages: 0 scaffold, 1 accumulator list sum, 2 recursion patterns, 3 bindings,
4 clause-body lowering, 5 baseline WAM, 6 WAM optimizations.

## Stage 1: test_sum/3

Two forms, chosen with `rattle_form(plain | dialect)` (default `plain`):

- `plain` emits `.rt`: a library function with `#[partial]` and
  `ensures { result ≡ foldl (λ total x. total +ℤ x) seed items.now }`. No `main`.
  Golden file: `tests/fixtures/rattle/test_sum.rt`. Not compiled with Rattle yet.
- `dialect` emits `.rs` (Rust dialect): the same function without a contract, plus a
  `main` with fixed input (`seed(S)`, `items(L)` options). Checked with the lint, the
  allowlist, and `rustc --edition 2024 -C overflow-checks=on`, then compared with SWI.

Open questions for the real compiler:
- Does `acc += item` in plain Rattle need a `requires` bound or `checked_add` to prove
  no overflow (the library's `+` on `i64` has `panics_only_if { ¬ specs.int.Fits 64 ... }`)?
- Is `+ℤ` the right spelling inside the `foldl` lambda for an `i64` list, or does the
  list need an explicit coercion to ℤ?
- Does `ghost { from std.List use foldl };` resolve for `&[i64]`, as it does for `&[u32]`
  in `rattle/library/std/tests/accumulated`?
- Does a plain-Rattle `main` with `println!` need an explicit confinement attribute?

`tests/rattle_build/` is a Bazel skeleton for when a compiler exists; not wired into CI.
