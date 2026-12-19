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

- `plain` emits `.rt`: a library function with `#[partial]`,
  `requires { specs.PrefixSumsFit seed items.now }` and
  `ensures { result ≡ foldl (λ total x. total +ℤ x) seed items.now }`. No `main`.
  `rattle_specs(test_sum/3, Text)` emits the crate's `specs/Lib.antt`, which defines
  `PrefixSumsFit`: every running total from the seed, the seed included, fits in an
  `i64` (checking only the final sum would miss a seed of `i64::MAX` with `[1, -1]`).
  Golden files: `tests/fixtures/rattle/test_sum.rt` and `test_sum_specs.antt`.
  **Experimental:** the plain form and its specs are not checked by a Rattle build
  until a pinned compiler exists; both files say so in their header.
- The hook accepts only this exact shape: `p([], A, A)` and
  `p([H|T], Acc, S) :- Acc1 is Acc + H, p(T, Acc1, S)` (or `H + Acc`). Anything else,
  such as `H + H` or a base case that drops the accumulator, is refused.
- `dialect` emits `.rs` (Rust dialect): the same function without a contract, plus a
  `main` with fixed input (`seed(S)`, `items(L)` options). Checked with the lint, the
  allowlist, and `rustc --edition 2024 -C overflow-checks=on`, then compared with SWI.

Open questions for the real compiler:
- Does the `PrefixSumsFit` requires discharge the overflow goal of `acc += item` (the
  library's `+` on `i64` has `panics_only_if { ¬ specs.int.Fits 64 ... }`), and is
  `pub PrefixSumsFit` with recursive clauses valid AnTT, or does it need another form?
- Is `+ℤ` the right spelling inside the `foldl` lambda for an `i64` list, or does the
  list need an explicit coercion to ℤ?
- Does `ghost { from std.List use foldl };` resolve for `&[i64]`, as it does for `&[u32]`
  in `rattle/library/std/tests/accumulated`?
- Does a plain-Rattle `main` with `println!` need an explicit confinement attribute?

`tests/rattle_build/` is a Bazel skeleton for when a compiler exists; not wired into CI.
