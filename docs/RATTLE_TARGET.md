# Rattle target

Status: Stage 1 done (`test_sum/3`); stage 2 is planned in
[proposals/RATTLE_STAGE2_PLAN.md](proposals/RATTLE_STAGE2_PLAN.md). Pinned against
anthropics/rattle commit `3237c1496bb7` (Dec 17, 2026).
Rattle is an unmaintained research preview (x86-64 Linux only).

The target emits two forms: plain Rattle (`.rt`, the default, with `requires` and
`ensures` contracts) and Rattle's Rust dialect (`.rs`, no contracts, which stock
`rustc --edition 2024` also accepts). Stages 0 to 4 are checked without the Rattle
compiler.

Test: `swipl -g run_tests -t halt tests/test_rattle_target.pl`

Syntax check: the tests run every form the target generates through
[maraca-pl](https://github.com/s243a/maraca-pl), a port of Rattle's grammar spec to
SWI-Prolog, so a change that breaks the syntax fails without a Rattle build. It is a
submodule at `tests/rattle_check/maraca-pl`; fetch it with
`git submodule update --init tests/rattle_check/maraca-pl`. Locally the checks are
skipped when it is missing; in CI they fail. It checks syntax before macro expansion,
and the syntax of the AnTT in contracts and in the generated `specs/Lib.antt`; it
doesn't resolve AnTT's operators or check names, types or proofs.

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
  until a pinned compiler exists; both files say so in their header. maraca-pl checks
  the syntax of both, the AnTT in the contracts and specs included, up to AnTT's
  operator (mixfix) resolution; Rattle hasn't built or proved them.
- The hook accepts only this exact shape: `p([], A, A)` and
  `p([H|T], Acc, S) :- Acc1 is Acc + H, p(T, Acc1, S)` (or `H + Acc`). Anything else,
  such as `H + H` or a base case that drops the accumulator, is refused.
- `dialect` emits `.rs` (Rust dialect): the same function without a contract, plus a
  `main` with fixed input (`seed(S)`, `items(L)` options). Checked with the lint, the
  allowlist, and `rustc --edition 2024 -C overflow-checks=on`, then compared with SWI.

The lint's direct-print check covers generated code without nested items. It does
not look at a `fn` nested inside another `fn`'s body: it can miss a nested `fn`
that prints, or blame the outer `fn`.

Counter-example search: until a Rattle build proves the contracts, the tests search
for inputs that break them (`tests/rattle_check/contract_search.pl`). It reads the
generated `.rt` function and the AnTT in its `requires` and `ensures` and in
`specs/Lib.antt`, runs the body in SWI with i64 overflow as a panic, and evaluates
the contracts on each input (`Fits` as Rattle's signed range, `foldl` as std.List's
left fold). For each sampled input the requires holds on, the body must not panic, the
ensures must hold, and the result must equal SWI's `test_sum/3`. Inputs are every
pairing of a few boundary values plus random ones, many near `i64::MIN`/`MAX`; a
counter-example is shrunk before it is reported.

- No panic under the requires is a generator test that valid inputs don't overflow,
  not a promise that `#[partial]` makes: in Rattle, `requires` is the caller's
  obligation and `ensures` holds only on return. A proof of it would use
  `#[never_panics]` or `panics_only_if { ⊥ }`.
- It reads only the Rattle and AnTT the target emits today and refuses anything else
  (`not_in_fragment`), so a new stage has to extend it before its output can pass. A
  missing `requires` or `ensures` is refused, and so is an assignment to a variable
  that isn't `let mut`; it is not a type checker.
- Pinned cases: seed `i64::MAX` with `[-1, 1]` is admitted, with `[1, -1]` refused.
- Mutants guard it: a requires that checks only the final sum gives seed `i64::MAX`,
  items `[1, -1]`; a dropped requires, an ensures without the seed, a body that
  subtracts and a source that disagrees are each found.
- It uses maraca-pl's AnTT lexer, so it is gated like the maraca-pl checks.

Syntax (maraca-pl), sampled behaviour (this search) and proof (a Rattle build) are
separate claims. On the sampled inputs, the requires refused none that the code
handles; that is not a proof that it is no stronger than needed.

Open questions for the real compiler:
- Does the `PrefixSumsFit` requires discharge the overflow goal of `acc += item` (the
  library's `+` on `i64` has `panics_only_if { ¬ specs.int.Fits 64 ... }`), and is
  `pub PrefixSumsFit` with recursive clauses valid AnTT beyond its syntax, which
  maraca-pl accepts, or does it need another form?
- Is `+ℤ` the right spelling inside the `foldl` lambda for an `i64` list, or does the
  list need an explicit coercion to ℤ?
- Does `ghost { from std.List use foldl };` resolve for `&[i64]`, as it does for `&[u32]`
  in `rattle/library/std/tests/accumulated`?
- Answered from the pinned guide (`rattle/docs/GUIDE.md`, lines 95 to 97): a plain-Rattle
  `main` that uses `println!` must be `#[unconfined]`, so it can't be total or have an
  `ensures`. The lint's direct-print check enforces this.

`tests/rattle_build/` is a Bazel skeleton for when a compiler exists; not wired into CI.
