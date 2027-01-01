# Rattle target

Status: Stage 1 done (`test_sum/3`); stage 2 is planned in
[proposals/RATTLE_STAGE2_PLAN.md](proposals/RATTLE_STAGE2_PLAN.md), and its groundwork
(S2.0: pattern dispatch, driver `main`, `vec!` forms) is in, as is S2.1 (the `Acc + 1`,
`Acc - H` and `Acc * H` steps in both forms, and the driver's running-value check),
S2.2 (`factorial/2` as a loop in both forms: the driver's domain `0..20`, and the
`.rt` contract the counter-example search reads), S2.3 (`list_length/2` and the right
folds, walked from right to left, in both forms, with the `.rt` contract that the search
reads and the rewrite check's T2 matches), S2.4 (`test_fib/2` as a loop over two
running values, in both forms: the driver's domain `0..92`, and the `.rt` contract that
the search reads and the rewrite check's T4 matches) and S2.5 (`is_even/1`
and `is_odd/1` as loops that alternate between the two, returning `bool`, in both forms:
the `.rt` contract, a pair of spec equations, is read by the search and matched by the
rewrite check's T5 and T6).
Stage 5's W1 (the baseline WAM's core, `.rs` only, behind `rattle_backend(wam | auto)`)
W2 (cut, if-then-else, negation and multi-clause dispatch chains) and W3 (all answers)
are in; G1 widens the tail and right folds to any step of `+ - *`, and G2 widens
Fibonacci's shape to two calls combined by any one of `+ - *`. See the "Stage 5"
sections.
Pinned against
anthropics/rattle commit `3237c1496bb7` (Dec 17, 2026).
Rattle is an unmaintained research preview (x86-64 Linux only).

The target emits two forms: plain Rattle (`.rt`, the default, with `requires` and
`ensures` contracts) and Rattle's Rust dialect (`.rs`, no contracts, which stock
`rustc --edition 2024` also accepts). Stages 0 to 4 are checked without the Rattle
compiler.

Test: `swipl -g run_tests -t halt tests/test_rattle_target.pl` (stage 5: `tests/test_rattle_wam.pl`)

Syntax check: the tests run every form the target generates through
[maraca-pl](https://github.com/s243a/maraca-pl), a port of Rattle's grammar spec to
SWI-Prolog, so a change that breaks the syntax fails without a Rattle build. It is a
submodule at `tests/rattle_check/maraca-pl`; fetch it with
`git submodule update --init tests/rattle_check/maraca-pl`. Locally the checks are
skipped when it is missing; in CI they fail. It checks syntax before macro expansion,
and the syntax of the AnTT in contracts and in the generated `specs/Lib.antt`; it
doesn't resolve AnTT's operators or check names, types or proofs.

How to run maraca-pl on its own, from the shell or from Prolog, is in its
README: [Usage](https://github.com/s243a/maraca-pl#usage) for the syntax checks
and [Rewrite checks](https://github.com/s243a/maraca-pl#rewrite-checks) for
`scripts/rewrite_check.pl`. This doc covers only how UnifyWeaver's tests use it.
The submodule is the one way UnifyWeaver gets maraca-pl today, pinned to a
maraca-pl commit; to pick up a maraca-pl change, move the pin. Installing
maraca-pl as a package instead (for example as an SWI-Prolog pack) is a possible
later option, not something UnifyWeaver supports yet.

Stages: 0 scaffold, 1 accumulator list sum, 2 recursion patterns, 3 bindings,
4 clause-body lowering, 5 baseline WAM (planned in
[proposals/RATTLE_STAGE5_WAM_PLAN.md](proposals/RATTLE_STAGE5_WAM_PLAN.md)), 6 WAM optimizations.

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
  such as `Acc // H` or a base case that drops the accumulator, is refused.
- `dialect` emits `.rs` (Rust dialect): the same function without a contract, plus a
  `main` with fixed input (`seed(S)`, `items(L)` options). Checked with the lint, the
  allowlist, and `rustc --edition 2024 -C overflow-checks=on`, then compared with SWI.

The lint's direct-print check covers generated code without nested items. It does
not look at a `fn` nested inside another `fn`'s body: it can miss a nested `fn`
that prints, or blame the outer `fn`.

## Stage 2 groundwork (S2.0)

Dispatch: `compile_predicate/3` compiles `hello/0` as the smoke test and sends every
other predicate to the advanced compiler's detectors, in its order
(`rattle_pattern_order/1`: tail, linear, multi-call linear, direct multi-call, tree,
mutual), each with `target(rattle)`. The first pattern whose detector recognises the
predicate and whose Rattle hook accepts its clauses gives the code
(`rattle_compile_pattern/4` also returns the pattern). A detector recognising the
pattern is not enough: the tail recursion hook accepts only `test_sum/3`'s shape
(and, since S2.1, the steps below), and the linear recursion hook only `factorial/2`'s
(S2.2) and the right folds' (S2.3, `list_length/2` among them), and the multi-call
linear recursion hook only two calls combined by one of `+ - *` (S2.4 and stage 5's G2),
so a mutual pair on `N - 2`, a right fold
with `max` for its step (linear) and a two-call shape with another
combine (`F1 * F2 + 1`, tree) are each recognised and refused with
`domain_error(rattle_supported_predicate, _)`. Linear
recursion treated as tail, fold and general recursion are not asked (deferred in the
plan). `test_sum/3` goes through the tail recursion hook as before, and its output is
unchanged byte for byte in both forms.

Since dispatch goes by shape, a predicate with `test_sum/3`'s clauses under another
name compiles too, under its own name, and `rattle_specs/2` gives its specs (the same
`PrefixSumsFit`, which keeps its name until a second predicate shares a crate). Names
are checked first: a name that isn't a lowercase ASCII identifier, a Rust keyword, or
a name the generated `main` uses (`main`, `items`, `driver_arg`, `driver_input`) is
refused with `domain_error(rattle_predicate_name, Name)`; Rattle's reserved words get
a trailing `_` as before. A predicate with no clauses is refused before any detector
runs, and any error a detector or hook raises, a missing helper included, reaches the
caller rather than counting as "not recognised".

Driver: `rattle_driver_main(Form, Input, Call, Main)` writes a `main` that reads one
argument from `std::env::args()`, prints `Call` (a Rust expression over
`driver_input`) with `println!`, and exits with status 2 and a message on stderr,
before `Call` runs, when the argument is missing, isn't an `i64`, or is outside the
domain. `Input` is `i64(Lo, Hi)` (one integer in `Lo..=Hi`; a bound at the `i64`
limit is not checked) or `i64_list` (comma-separated, the empty string is `[]`). The
`plain` form marks `main` `#[unconfined]`; the `dialect` form leaves it out, because
rustc refuses the attribute and the Rust dialect doesn't confine printing (Rattle's
own dialect tests print from a plain `fn main`). `test_sum/3`'s dialect form uses it
with `input(args)` (golden file `tests/fixtures/rattle/test_sum_args.rs`); the default
`input(fixed)` keeps the fixed-input `main`. The list driver checks that each part
is an `i64`; S2.1 adds the running-value check below.

`vec!`: `rattle_vec(Spec, Text)` writes `vec![]`, `vec![1, 2, 3]` and `vec![0; n]`
(`list(Items)`, `repeat(Value, Count)`; `Count` is a natural number or a variable name).

Checks: maraca-pl parses the drivers and the `vec!` forms; the lint and allowlist
accept them for their form (and the plain-form lint refuses the dialect `main`, which
prints without `#[unconfined]`); rustc builds them, the `test_sum` driver matches SWI
on three inputs and exits 2 on a bad or missing argument, and an `i64(0, 20)` driver
accepts 0 and 20 and refuses 21, -1 and `abc`.

Counter-example search: until a Rattle build proves the contracts, the tests search
for inputs that break them (`prolog/contract_search.pl` in maraca-pl, loaded from the
`tests/rattle_check/maraca-pl` submodule). It reads the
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

Rewrite check (slice R1 of [RATTLE_REWRITE_PROOFS.md](proposals/RATTLE_REWRITE_PROOFS.md),
`prolog/rewrite_check.pl` in maraca-pl, which also runs it on its own with
`scripts/rewrite_check.pl`): T1 turns the loop into
`foldl (λ acc item. acc +i64? item) seed items` in Either Panic, every `+` still
checked; T3, when the requires is the resolved prefix-fits definition for that fold,
turns it into the fold over ℤ; the result must equal the `ensures` after renaming
bound variables. A match is reported as "rewrite matched under checker rules; not
Rattle-proved", a fourth claim beside syntax, sampling and proof.

- An extractor states facts about the parsed function, and `known_false` facts where
  the complete parse shows the opposite. Each side condition is read in three values,
  after PyroLogi's `maybe/2` (no PyroLogi code is used): a missing fact is unknown, and
  a fact stated both ways is a checker error. Unknown and "doesn't apply" both fall
  back to the counter-example search; neither says the contract is wrong.
- T3 matches the definition, not its name: `N t [] = Fits 64 t` and
  `N t (x ∷ r) = Fits 64 t × N (t opℤ x) r` (for `Acc + 1`,
  `N t (_ ∷ r) = Fits 64 t × N (t +ℤ pos 1) r`), with `Fits` imported from
  `Rattle.core.specs.Numbers.Int`, `ℤ` and the step's operator (`◌+ℤ◌`, `◌-ℤ◌` or
  `◌*ℤ◌`, and `pos` for `Acc + 1`) from `RattleIntegers.Integer`,
  `List`, `[]` and `◌∷◌` from `std.List` (the generated specs' import set, not a
  general name resolver), the signature `ℤ → List ℤ → Type 0`, the seed and list of
  the loop, and the step's operation with the accumulator on the left.
- T1 and T3 are sampled on the same inputs as the search: the checked fold must
  return or panic as the code does, and the ℤ fold must equal it where the requires
  holds. Folding from the right, or T3 without its requires, is caught.
- Mutants: another variable written in the loop (T1 doesn't apply), a requires that
  checks only the final sum or a subtracting body (T3 doesn't apply), a requires on
  another seed or none, `Fits` not imported (unknown), a fact the extractor misses
  (unknown), a contradictory fact (checker error), and an ensures without the seed or
  with swapped operands (not matched: R1 has no commutation rule), a `let` before
  the loop that shadows a parameter or a loop variable named like one (T1 doesn't
  apply: R1 takes exactly one `let mut` and distinct names), and a commented-out or
  foreign import (imports are read from the parses, never from raw text).

The [symbolic sum archive](../tests/fixtures/rattle/sum_iterator/README.md)
records the real compiler checks at `09cdd2a1e`. The generated `foldl` import,
`+ℤ` operation and recursive `PrefixSumsFit` definition worked as written.
With extra lemmas and a loop invariant, the original partial body passed
addition safety and the return proof for any admitted slice. A separate
total copy used the remaining slice length for termination. The target
does not emit those proofs. The archive includes lightweight integrity
and bounded replay commands.

The [multiplication archive](../tests/fixtures/rattle/product_iterator/README.md)
records checks at `32c1bc01b` for the generated partial `mul_fold/3` with
extra proofs of prefix safety and the forward fold result. Only a separate
total copy checked termination. The archive includes seven rejected
controls and lightweight integrity and bounded replay commands.

The [sum-of-squares research archive](../tests/fixtures/rattle/sum_squares_candidate/README.md)
records the original failed contract elaboration and corrected partial
library check for `sum_squares/3` at private revision `d2a844a9`.
The historical proof sidecars establish separate square and addition
bounds and the forward fold result on return under the original
contract. The archive includes focused negative controls and lightweight
integrity and bounded replay commands. The research result uses an
unofficial community toolchain with cached core and visible
`--untracked`; it grants no trusted admission or termination guarantee.
At the archival revision the sidecar emitter still refused this composite
step. The current opt-in path below emits only the exact canonical
partial package from that archive; ordinary generation is unchanged.

The pinned guide (`rattle/docs/GUIDE.md`, lines 95 to 97) says a plain-Rattle
`main` that uses `println!` must be `#[unconfined]`, so it can't be total or have an
`ensures`. The lint's direct-print check enforces this.

`tests/rattle_build/` is a Bazel skeleton for when a compiler exists; not wired into CI.

### Opt-in proof sidecars for partial left folds

Load [rattle_fold_sidecars.pl](../src/unifyweaver/targets/rattle_fold_sidecars.pl)
explicitly. `rattle_fold_package(+PI, +Code, +Specs, -Files)` takes the
ordinary plain output strings and returns six relative path and text pairs.
The target registry and `rattle_specs/2` still emit the original bytes.
No files are written by this predicate.

Only the two-clause forward fold over `&[i64]` is admitted, with the base
`p([], A, A)` followed by `p([H|T], A, S) :- B is Step, p(T, B, S)`.
The check uses the stored clauses in `user`. The initializer must be the
seed. The only admitted steps and corresponding definitions are
`A + H` with `PrefixSumsFit`, `A - H` with `PrefixDifferencesFit` and
`A * H` with `PrefixProductsFit`, and the composite `A + H * H` with
`PrefixFitsAddAccMulItemItem` **only** for the canonical name
`sum_squares/3`. The composite's two distinct obligations require both
the square and the next accumulator to fit; the exact original contract
and proof bytes are pinned, not a generic arithmetic-tree rule.
Reversed operands are refused even for commutative operations. Every
running product must fit, including the seed. With seed `i64::MAX`,
[0, 2] is safe while [2, 0] overflows on the first step. For the square
case, `i64::MIN + 3037000500²` fits but the intermediate square does not.

The supplied source and spec must match fresh generation and the reviewed SHA-256 digests
after substituting the reference predicate name for the single-operation
forms. The composite square case requires the exact `sum_squares` crate
and function name, and verifies SHA-256 of all six final package files
against the archived `sq_fixed` package. Renamed square predicates, other
arithmetic trees and aliased clause variables are refused. Historical
comments in the exact proof files are preserved. Use the same valid
identifier for the crate and function. Names needing sanitization and
`core`, `op` and `length` are excluded to avoid dependency and import
collisions. There is no option to supply a different law, template or
totality attribute. An unsupported package fails, and existing compiler
and file errors propagate.

From the repository root with SWI-Prolog, this writes a new package
under a fresh directory. Substitute `sub_fold/3`, `mul_fold/3` or
`sum_squares/3` for `test_sum/3` to emit subtraction, multiplication
or the exact reviewed square-add package respectively.

```bash
export FOLD_DIR="$(mktemp -d)"
swipl -q -g "
  use_module('src/unifyweaver/targets/rattle_fold_sidecars'),
  use_module(library(filesex)),
  PI = test_sum/3,
  target_registry:compile_to_target(rattle, PI, [rattle_form(plain)], Code),
  rattle_target:rattle_specs(PI, Specs),
  rattle_fold_package(PI, Code, Specs, Files),
  getenv('FOLD_DIR', Dir),
  forall(member(Rel-Text, Files),
         (directory_file_path(Dir, Rel, File),
          file_directory_name(File, Parent),
          make_directory_path(Parent),
          write_rattle_program(Text, File)))" -t halt tests/test_rattle_target.pl
```

The package includes `BUILD.bazel`, unchanged `src/lib.rt`, the original
spec text with a module declaration and checked adapter in `specs/Lib.antt`,
the shared `specs/Fold.antt`, and `proofs/{Invariants,Lib}.antt`.
The invariant tracks the processed prefix and the residual safety condition
on the remaining suffix. The law must prove both that the **next** result
fits and that the residual condition still holds; the square law also
supplies the intermediate square bound independently. See the
[shared proof](../src/unifyweaver/targets/rattle_fold/Fold.antt).
It requires no numeric length cap.

For a package at `my_sum/` in a prepared Bazel workspace with the pinned
Rattle dependency, use `bazel build //my_sum:test_sum` for the library
checks. Emission, a code-only build and Maraca syntax checks give no proof
verdict. The partial postcondition applies on return. No termination,
linked binary or generator-wide guarantee follows. The bounded classifier
can check the original specs but may refuse the extended module.

Run the lightweight admission, digest and boundary checks separately with
`swipl -q -g run_sidecar_tests -t halt tests/test_rattle_fold_sidecars.pl`.
They do not invoke the Rattle compiler.

## Stage 2, S2.1: more accumulator steps

The tail recursion hook accepts four steps, each only in its exact shape (base clause
`p([], A, A)`, one recursive clause `p([H|T], Acc, S) :- Acc1 is Step, p(T, Acc1, S)`):

| Step | Shape | Loop body | Forms |
|---|---|---|---|
| `add` | `Acc + H` or `H + Acc` | `acc += item` | `.rt` and `.rs` |
| `add_one` | `Acc + 1` (`count_items/3`; `H` unused) | `acc += 1` (`for _ in items`) | `.rt` and `.rs` |
| `sub` | `Acc - H` | `acc -= item` | `.rt` and `.rs` |
| `mul` | `Acc * H` | `acc *= item` | `.rt` and `.rs` |

Any other step of `+ - *` over `Acc`, `H` and integer literals (`H - Acc`, `Acc + 2`,
`Acc * 10 + H`) is taken since G1 ([below](#stage-5-g1-folds-with-any-arithmetic-step));
`Acc + 1.0`, another operator and a step with no operation are refused. SWI stores `A1 is 1 + Acc` as `A1 is Acc + 1`, so that clause is accepted as
`add_one`; the target can't tell the two apart.

Plain form (`.rt`): the same function as `test_sum/3`'s, with the step's loop and
contract:

| Step | `requires` | `ensures` right-hand side |
|---|---|---|
| `add` | `specs.PrefixSumsFit seed items.now` | `foldl (λ total x. total +ℤ x) seed items.now` |
| `add_one` | `specs.PrefixCountsFit seed items.now` | `foldl (λ total _. total +ℤ pos 1) seed items.now` |
| `sub` | `specs.PrefixDifferencesFit seed items.now` | `foldl (λ total x. total -ℤ x) seed items.now` |
| `mul` | `specs.PrefixProductsFit seed items.now` | `foldl (λ total x. total *ℤ x) seed items.now` |

`rattle_specs/2` defines each requires in `specs/Lib.antt` as the step's prefix-fits
rule: every running value from the seed, the seed included, fits in an `i64` (for
`*`, every running product). The definition is named after the step, not the
predicate, since it depends only on the step; `PrefixSumsFit` keeps its name.
From the pinned Rattle source: `pos`, `+ℤ`, `-ℤ` and `*ℤ` are in every clause's
prelude (`logic/generated/src/Prelude.antt`, line 19), so the `.rt` imports only
`foldl`, and the specs file imports the names it uses from `RattleIntegers.Integer`.
An ℤ literal is `pos 1`: a bare `1` is a natural number (the library writes
`+ℤ pos 1`). The library's `i64` `-` and `*` panic only if the ℤ result doesn't fit
(`core/src/ops/sub.rt`, line 158; `mul.rt`, line 163), as `+` does. Golden files:
`tests/fixtures/rattle/count_items.rt`, `sub_fold.rt`, `mul_fold.rt` and their
`_specs.antt`. **Experimental**, as for `test_sum/3`.

Running-value check (dot's review of #4534): the list driver for a fold,
`rattle_driver_main(Form, i64_list_totals(Step, Seed), Call, Main)`, checks before
`Call` that every running value from the seed, the seed included, fits in an `i64`,
with `checked_add`, `checked_sub` or `checked_mul`, and exits with status 2 if one
doesn't. A seed of `i64::MAX` with `[-1, 1]` is accepted; with `[1, -1]` it is refused,
though the final sum fits. The check doesn't rely on overflow checks, so it holds in
an optimized build too, where `acc += item` would wrap. `input(args)` uses it for every
step, `test_sum/3` included (its golden file `test_sum_args.rs` gained the check). The
fixed-input `main` makes the same check when it is generated, and refuses with
`domain_error(rattle_i64_running_values, Seed-Items)`; a seed outside `i64` is refused
with `domain_error(rattle_seed, Seed)`, and an item outside `i64` with
`domain_error(rattle_i64_item, Item)`, even when the fold ignores it (`Acc + 1`) or the
running values fit (a product of 0), since it is emitted as an `i64` literal.

Checks: the new forms pass the lint and allowlist and parse (maraca-pl), the specs
files too; rustc builds each step's fixed `main` and driver, and they match SWI on
three lists each; the driver accepts and refuses the boundary cases above for all
four steps, built with `-C overflow-checks=on` and with `-O -C overflow-checks=off`.
The counter-example search (which learnt `-=`, `*=`, `for _ in`, `-ℤ`, `*ℤ` with
RattleIntegers' fixities, `pos` and `_` binders) finds no counter-example to the
plain contracts, admits `i64::MIN` with `[-1, 1]` for `-` and refuses it with
`[1, -1]`, admits `2^62` with `[-2]` for `*` and refuses it with `[2, 0]`, and finds
the overflow of a requires that checks only the final value. The rewrite check
matches each step's ensures by T1 and T3, and refuses mutants: a final-only or
running-sum rule for `*`, a body or ensures with another operator or swapped
operands, a missing or foreign `◌-ℤ◌`, `◌*ℤ◌` or `pos` import, a parameter named
`pos` that hides the prelude's, and an ensures with a bare `1` (which the search
can't tell from `pos 1`, since both evaluate to 1).

## Stage 2, S2.2: linear recursion on a number

The linear recursion hook accepts `factorial/2`'s shape only, under any name:

```prolog
factorial(0, 1).
factorial(N, F) :- N > 0, N1 is N - 1, factorial(N1, F1), F is N * F1.
```

`F is F1 * N` is accepted too, as `add` accepts `H + Acc`. SWI stores `N1 is N - 1`
as `N1 is N + -1`, so that clause is the same one and is accepted; the target can't
tell the two apart. Refused: another base value or index (`p(0, 2)`, `p(1, 1)`,
`p(0, 1.0)`), a second base clause, another guard (`N >= 0`, `N > 1`, none), another
step (`N - 2`), another combine (`N + F1`, `N * N1`, `F1 * F1`), an extra goal, the
combine before the call, and a call on `N`.

The function is a loop over `1..=n`:

```rust
fn factorial(n: i64) -> i64 {
    let mut acc: i64 = 1;
    for i in 1..=n {
        acc *= i;
    }
    acc
}
```

The Prolog multiplies after the call, so its values are `0!, 1!, …, n!`; after step
`i` the loop holds `i!`, so both compute the same values in the same order. The
domain is `0 ≤ n ≤ 20` (20! is the last factorial that fits in an `i64`;
`rattle_factorial_max/1` computes it). Outside it the loop would overflow (`n > 20`)
or give 1 (`n < 0`, where the Prolog fails), so `main` never calls it there:
`input(args)` is the stage 2 driver with `i64(0, 20)`, which exits with status 2 on a
missing, malformed or out-of-domain argument (golden file `factorial_args.rs`), and
the default `input(fixed)` prints the value for `n(N)` (default 0) and refuses an `N`
outside `0..20` when it is generated, with `domain_error(rattle_factorial_n, N)`.

The plain `.rt` form (the default) is the same loop as a library function with a
contract, and no `main` (golden file `factorial.rt`):

```rust
#[partial]
pub fn factorial(n: i64) -> i64
    requires { pos 0 ≤ℤ n × n ≤ℤ pos 20 }
    ensures { result ≡ specs.FactorialSpec n }
{ … }
```

The `requires` is the domain itself (rule 7), written as Rattle's own tests write a
range (`pos 0 ≤ℤ value × value <ℤ pos 1000`); `pos` and `≤ℤ` are in the prelude.
Inside it every loop index and every running product (`i!` after step `i`) fits in
an `i64`, so no prefix-fits definition is needed (rule 6). `rattle_specs/2` gives
the crate's `specs/Lib.antt` (golden file `factorial_specs.antt`):

```
FactorialNat : ℕ → ℤ
FactorialNat zero = pos 1
FactorialNat (suc k) = pos (suc k) *ℤ FactorialNat k

FactorialSpec : ℤ → ℤ
FactorialSpec (pos k) = FactorialNat k
FactorialSpec (negsuc _) = pos 0
```

`FactorialNat` is the Prolog's two clauses on ℕ: `zero` is the base clause, and
`suc k` is the `N > 0` guard with `N - 1`, so the recursion is structural, and each
step multiplies `N` into the smaller factorial as `F is N * F1` does. `FactorialSpec`
takes it to ℤ, the type of an `i64` in a contract (`ℤ` is `pos ℕ | negsuc ℕ`,
RattleIntegers.Integer). The Prolog has no value for a negative `n`; the `requires`
keeps one out, and the `negsuc` clause gives `pos 0` only because a definition must
cover every ℤ. Both names are fixed, after the function they define, which depends
on the shape alone, as the steps' prefix-fits names do (rule 8).

The [factorial iterator archive](../tests/fixtures/rattle/factorial_iterator/README.md)
records a Rattle library proof for the exact generated `#[partial]` body at
`6ee4151ec`, with additional lemmas and proof files. It checks multiplication
safety and the result on return for `0 ≤ n ≤ 20`. A separate `#[total]` copy
also checked termination. The target does not generate those proofs, and
the regular tests below do not rerun the Rattle theorem checker.

The counter-example search learnt, for this form: `for i in E..=E` and `for _ in
E..=E` over an inclusive `i64` range (lazily, empty when the start is past the end),
`≤ℤ` (infix 50, not associative), and in specs files the patterns `zero`, `(suc k)`,
`(pos k)` and `(negsuc k)` with `zero`, `suc` and `negsuc` in bodies, each refused
unless the specs file imports it from its module (`Prim.Native.Nat` or
`RattleIntegers.Integer`); a contract may not name `zero`, `suc` or `negsuc`, which
the `.rt` prelude doesn't have; the imports that resolve them are checked for a
name imported from two modules, as `specs_imports/2` does. Fuel is inconclusive,
never a counter-example and never a pass: a run under the `requires` whose loops
take more than 1000 iterations stops the search with
`not_in_fragment(loop_out_of_fuel)` (outside the `requires` the input is counted as
refused), and a contract that applies definitions more than 10000 times stops it
with `not_in_fragment(contract_out_of_fuel)`, so a wrong mutant can't hang it. The search
does not check types: an ℕ and an ℤ are both integers to it.

On 2005 inputs it finds no counter-example (the `requires` held on 239), admits every
`n` in `0..20` and refuses 21 (the loop panics) and -1 (the loop returns 1, so the `requires` is
stronger than the code needs there: a note, not an error). It finds each mutant: a
`requires` that admits 21, one with no lower bound (`n = -1`), a dropped `requires`
(`n = 31` after shrinking), a spec that multiplies by `k` for `suc k`, a spec with the
base value 0, a body that adds, a loop from 0, and a Prolog source that differs at
`n = 3`. It passes a loop from 2, which computes the same function: the search samples
behaviour. The rewrite check (R1) covers accumulator folds only and claims nothing
here, so this contract rests on the search.

Checks: the `.rt` form and its specs match their golden files and parse (maraca-pl),
and the `.rt` form passes the lint and allowlist; the `.rs` forms pass the lint and
allowlist and parse (maraca-pl); rustc
builds the driver with `-C overflow-checks=on` and with `-O -C overflow-checks=off`,
and it matches SWI for every `n` in `0..20` and refuses `21`, `-1`, `i64::MAX`, `abc`,
`2.0` and a missing argument; the fixed `main` matches SWI for 0, 1, 5 and 20; and
each near-miss shape above is refused, in both forms and by `rattle_specs/2`, while
the accepted ones are emitted.

## Stage 2, S2.3: linear recursion on a list

The linear recursion hook accepts the list fold shapes, each exact, under any name:

```prolog
p([], B).                                  % B an integer literal
p([H|T], R) :- p(T, R1), R is Step.
```

| Step | Shape | Loop body |
|---|---|---|
| `add_one` | `R1 + 1` or `1 + R1` (`list_length/2`; `H` unused) | `acc += 1` (`for _ in items.iter().rev()`) |
| `add` | `H + R1` or `R1 + H` | `acc = item + acc` |
| `sub` | `H - R1` | `acc = item - acc` |
| `mul` | `H * R1` | `acc = item * acc` |

The Prolog combines after the call, so the result is a right fold: the last item is
combined with `B` first. The function starts from `B` and walks the list from right to
left with the item on the left of the step, so the operand order and every running
value match the Prolog:

```rust
fn sub_right(items: &[i64]) -> i64 {
    let mut acc: i64 = 1;
    for &item in items.iter().rev() {
        acc = item - acc;
    }
    acc
}
```

A left-to-right loop would be wrong even for `+`: `[i64::MAX, 1, -1]` overflows left to
right but not as a right fold (`-1`, `0`, `i64::MAX`). For `-`, items `[10, 3]` from base
1 give `10 - (3 - 1) = 8`, which catches the wrong order (a left fold gives `-12`) and
swapped operands alike. Any other step of `+ - *` over `H`, `R1` and integer literals
is taken since G1 (below). Refused: a step with another operator or with no operation, a
base that is a variable, a float or an atom, a second base clause, a base on a non-empty list, an extra goal,
the combine before the call, a call on the whole list, a combine that binds `R1`, and a
call to a same-named predicate in another module (`other:p(T, R1)`, or the whole body
qualified, `other:(p(T, R1), R is H + R1)`).
A base outside `i64` is refused with `domain_error(rattle_base, B)`, since it is emitted
as an `i64` literal.

Domain (rule 7): every running value of the right fold from the base, the base
included, fits in an `i64`. `input(args)` is the stage 2 driver with
`i64_list_right_totals(Step, B)`, which checks this before the call with `checked_add`,
`checked_sub` or `checked_mul`, walking the list from right to left with the item on
the left (golden file `tests/fixtures/rattle/list_length_args.rs`); so
`9223372036854775807,2,0` is accepted by the `*` fold from 1 (0, 0, 0) and
`0,9223372036854775807,2` refused, though its Prolog result is 0. The default
`input(fixed)` prints the value for `items(List)` and refuses a list whose running values
leave `i64` when it is generated, with `domain_error(rattle_i64_running_values, B-Items)`
(and an item outside `i64` with `domain_error(rattle_i64_item, Item)`).

`rev` and the iterator methods: the std allowlist was made without following the
symlinks from `library/{std,core,alloc}/src` into `library/third_party`, and missed
`rev` (`third_party/rust/core/src/iter/iterator.rt`, line 212). It is regenerated
following them (the command is in its header): 892 names are added, `rev`, `fold` and
`rfold` among them, and none removed. It is a name check, not evidence that a method
resolves or is supported on a given type. The lint's unknown-method test now uses
`par_iter`, since Rattle's core defines `fold`.

The plain `.rt` form (the default) is the same loop as a library function with a
contract, and no `main` (golden files `tests/fixtures/rattle/list_length.rt`,
`sum_right.rt`, `sub_right.rt`, `mul_right.rt` and their `_specs.antt`):

```rust
ghost { from std.List use foldr };

#[partial]
pub fn sub_right(items: &[i64]) -> i64
    requires { specs.RightDifferencesFit (pos 1) items.now }
    ensures { result ≡ foldr (λ item total. item -ℤ total) (pos 1) items.now }
{ … }
```

| Step | `requires` | `ensures` right-hand side |
|---|---|---|
| `add_one` | `specs.RightCountsFit (pos B) items.now` | `foldr (λ _ total. total +ℤ pos 1) (pos B) items.now` |
| `add` | `specs.RightSumsFit (pos B) items.now` | `foldr (λ item total. item +ℤ total) (pos B) items.now` |
| `sub` | `specs.RightDifferencesFit (pos B) items.now` | `foldr (λ item total. item -ℤ total) (pos B) items.now` |
| `mul` | `specs.RightProductsFit (pos B) items.now` | `foldr (λ item total. item *ℤ total) (pos B) items.now` |

`foldr` is std.List's: `foldr f b (x ∷ xs) = f x (foldr f b xs)` (antt `lib/src/List.antt`
at the pin; std.List exports it, as `library/std/specs/System/Io.antt`'s import shows), so
the item is the lambda's first argument and the step keeps the item on the left, as the
loop and the Prolog do. The base is written as the ℤ literal `pos B`; the `.rt` prelude has
no literal for a negative ℤ (`negsuc` is not in it), so the plain form refuses a negative
base with `domain_error(rattle_plain_base, B)`, and so does `rattle_specs/2`; the `.rs`
form takes it.

`rattle_specs/2` defines each requires in `specs/Lib.antt` as the step's right prefix-fits
rule: every running value of the right fold from the base, the base included, fits in an
`i64`. For `sub`:

```
pub RightDifferencesFit : ℤ → List ℤ → Type 0
RightDifferencesFit base [] = Fits 64 base
RightDifferencesFit base (x ∷ rest) = RightDifferencesFit base rest × Fits 64 (x -ℤ foldr (λ item total. item -ℤ total) base rest)
```

The values for `rest` come first, then the one that combines `x` with `rest`'s fold, which is
the loop's order (right to left). Checking only the final value would miss `[-1, i64::MAX, 1]`
from 0 (running sums 0, 1, `i64::MAX + 1`, `i64::MAX`), `[-2, i64::MIN]` from 1 for `-`, and
`[0, 2^62, 2]` from 1 for `*`. The names start with `Right`, apart from S2.1's `Prefix…Fit`,
so a crate can hold both (rule 8); like those, each is named after its step. The specs file
imports `foldr` from std.List besides S2.1's names. **Experimental**, as for `test_sum/3`.

The counter-example search learnt, for this form: `for &x in xs.iter().rev()` and
`for _ in xs.iter().rev()` (a loop of its own, `rev_for/3`, kept apart from the slice loop so
that R1 doesn't read it as a left fold; no other method chain is read), `foldr` with
std.List's argument order, a ghost import of `foldr`, and literals of `2^32` or more, which
maraca-pl's lexer gives as `bignum` without a value and the reader takes from the text
(decimal, `_` allowed; a hex one is refused). A contract that names `foldl` or `foldr` without
its ghost import, and a specs file that names one without `from std.List use …`, are refused
(`not_imported(Name)`). On 2008 inputs it finds no counter-example for `list_length/2`,
`sum_right/2`, `sub_right/2`, `mul_right/2` and a count from base `i64::MAX`; it admits
`[i64::MAX, 1, -1]` for `+` and `[10, 3]` for `-` (8) and refuses `[-1, i64::MAX, 1]`,
`[-2, i64::MIN]` and `[0, 2^62, 2]`, and `[7]` from base `i64::MAX`. It finds each mutant: a
requires that checks only the final sum or product, a dropped requires, an ensures that folds
from the left, has its operands swapped, adds, counts by two or starts from another base, a
body that walks from left to right or swaps its operands, and a source that differs on `[1]`.

Rewrite check (slice R2 of [RATTLE_REWRITE_PROOFS.md](proposals/RATTLE_REWRITE_PROOFS.md)):
T2 turns the reversed loop into `foldr (λ item acc. item -? acc) 1 items` in Either Panic
(`foldr (λ _ acc. acc +? 1) B items` for `add_one`), every operation still checked; T3, when
the requires is the resolved right prefix-fits definition for that fold, turns it into the
fold over ℤ, with the base as `pos B`; the result must equal the `ensures` after renaming bound
variables. T3 matches the definition, not its name: `N b [] = Fits 64 b` and
`N b (x ∷ r) = N b r × Fits 64 (x opℤ foldr L b r)` (for `add_one`,
`N b (_ ∷ r) = N b r × Fits 64 (foldr L b r +ℤ pos 1)`), with `L` equal to the step's ℤ lambda
after renaming, `foldr` imported from std.List with S2.1's import set, the signature
`ℤ → List ℤ → Type 0`, the loop's base and list, and no pattern binder named `Fits`, `pos`,
`foldr` or the definition. A seed, base or step literal must be an `i64` (rustc refuses
any other), in R1 too, or T1 and T2 don't apply. The theorems are sampled as R1's are: T2's checked fold must
return or panic as the code does, and T3's ℤ fold must equal it where the requires holds;
T2 folding from the left, and T3 without its requires, are caught. The mutants it doesn't
pass: another variable written in the loop (T2 doesn't apply), a fact the extractor misses
(unknown), a contradictory fact (checker error), a requires that checks only the final sum,
a rule that folds with another step, swaps the step's operands, bounds sums for `*`, counts by
two, names the item it ignores or has a binder named `foldr`, a requires on another base or
none, a body that swaps its operands or walks from left to right (then T1's loop, and the
right rule is not the left one), an ensures with swapped operands (no commutation rule), another
base, the bare base `1` (a natural number, which the search can't tell from `pos 1`), or
`foldl`, a commented-out `foldr` import, a missing `-ℤ` or `pos` import, specs that don't
import `foldr` (refused by the reader), and a parameter named `foldr`.

The lint's allowlist reads Rust method calls only: it now skips contract clauses
(`requires { … }`, `ensures { … }` and the other clause words) and `ghost { … }` blocks,
which hold AnTT, since `specs.RightSumsFit (pos 0)` would otherwise read as a method call.
Comments, string literals (raw ones included) and char literals are read as whole units
first, so a clause word or a brace inside one neither starts nor ends a skipped block, and a
method name inside one is not collected.

Checks: the `.rt` forms and their specs match their golden files and parse (maraca-pl),
and the `.rt` forms pass the lint and allowlist; the `.rs` forms pass the lint and allowlist and parse (maraca-pl); rustc builds
each step's driver with `-C overflow-checks=on` and with `-O -C overflow-checks=off`,
and it matches SWI on accepted lists and exits 2 on refused ones (a running value
outside `i64` at an inner or the outer step, a part that isn't an `i64`, a missing
argument), including a `list_length`-shaped fold from base `i64::MAX`, which accepts
only `[]`; the fixed `main` matches SWI on three lists per step; and each near-miss
shape above is refused while the accepted ones are emitted.

## Stage 2, S2.4: two calls, Fibonacci

The multi-call linear recursion hook accepts Fibonacci's shape, under any name
(`test_fib/2` and `test_tree_fib/2` among them). It took only that shape in S2.4; the
other two-call shapes it takes now are in "Stage 5, G2" below:

```prolog
test_fib(0, 0).
test_fib(1, 1).
test_fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, test_fib(N1, F1), test_fib(N2, F2), F is F1 + F2.
```

The multi-call detector comes before the tree detector in `rattle_pattern_order/1`, and
its hook is given the clauses, so it checks them; the tree hook is given only a pattern
name, so the target registers none there. The two base clauses may come in either
order, `F2 + F1` is accepted as `add` accepts `H + Acc`, and SWI stores `N - 1` and
`N - 2` as `N + -1` and `N + -2`, so those are the same clause; since G2 the two steps
and the two calls may each come in either order too. Refused: a base value that isn't an
integer (`p(1, 1.0)`), one base clause or a third, another
guard (`N > 0`, `N >= 2`, none), a step past the base cases (`N - 3`), another combine
(`F1 + F1`, `F1 + F2 + 1`), both
calls on `N1`, an extra goal, a second recursive clause, and a call in another module.

The function is a loop over two running values, not a memo (dot's review of the plan):

```rust
fn test_fib(n: i64) -> i64 {
    let mut prev: i64 = 1;
    let mut curr: i64 = 0;
    for _ in 0..n {
        let next = prev + curr;
        prev = curr;
        curr = next;
    }
    curr
}
```

After `k` steps `curr` is `Fib k` and `prev` is `Fib (k - 1)`, starting from
`(1, 0)`, so the values it computes are `Fib 1, …, Fib n`: it stops as soon as it has
`Fib n` and never computes `Fib (n + 1)`, and `n = 92` doesn't overflow. The domain
is `0 ≤ n ≤ 92` (Fib 92 is the last that fits in an `i64`; `rattle_fib_max/1` computes
it). Outside it the loop would overflow (`n > 92`) or give 0 (`n < 0`, where the Prolog
fails), so `main` never calls it there: `input(args)` is the stage 2 driver with
`i64(0, 92)`, which refuses 93 before any arithmetic (golden file
`tests/fixtures/rattle/test_fib_args.rs`), and the default `input(fixed)` prints the
value for `n(N)` (default 0) and refuses an `N` outside `0..92` when it is generated,
with `domain_error(rattle_fib_n, N)`.

The plain `.rt` form (the default) is the library function with its contract, no `main`
(golden files `tests/fixtures/rattle/test_fib.rt` and `test_fib_specs.antt`):

```
#[partial]
pub fn test_fib(n: i64) -> i64
    requires { pos 0 ≤ℤ n × n ≤ℤ pos 92 }
    ensures { result ≡ specs.FibSpec n }
{
    let mut prev: i64 = 1;
    let mut curr: i64 = 0;
    for _ in 1..=n {
        let next: i64 = prev + curr;
        prev = curr;
        curr = next;
    }
    curr
}
```

The requires is the domain (stage 2 plan, rule 7): the loop then evaluates `Fib 1, …,
Fib n`, each of which fits in an `i64` (rule 6). The range is `1..=n`, which runs as many
times as the `.rs` form's `0..n` and is the form the counter-example search and the rewrite
check read; the step's `let` has its type for the same reason. `rattle_specs/2` gives the
crate's `specs/Lib.antt`, which defines `FibNat`, the Prolog's three clauses on ℕ, and
`FibSpec`, which takes it to ℤ:

```
pub FibNat : ℕ → ℤ
FibNat zero = pos 0
FibNat (suc zero) = pos 1
FibNat (suc (suc k)) = FibNat (suc k) +ℤ FibNat k
```

The base clauses are the `zero` and `(suc zero)` patterns, and the guard `N > 1` with
`N - 1` and `N - 2` is the `(suc (suc k))` pattern, so the recursion is structural; the
step is written `F1 + F2` whichever order the source adds in. `FibSpec (negsuc _)` is
`pos 0` only because a definition must cover every ℤ; the requires keeps a negative `n`
out. The names follow the shape, as `FactorialSpec` does (the stage 2 plan named it
`TestFibSpec`), so `test_tree_fib/2` gets the same specs file. **Experimental**, as for the
other plain forms: maraca-pl checks the syntax of both files; Rattle hasn't built or
proved them.

The counter-example search reads the contract: its specs patterns may nest under `suc`
since this slice, and it reuses a definition's values, so `FibSpec 92` needs 93
definition steps rather than about 10^19. The domain has 93 inputs, and the tests check
every one against the Prolog source (`test_fib/2` itself up to 20, the iterative Fibonacci
above that). The rewrite check's T4 (slice R3 of
[RATTLE_REWRITE_PROOFS.md](proposals/RATTLE_REWRITE_PROOFS.md)) turns the loop into the
value of the recurrence `s 0 = 0, s 1 = 1, s (k + 2) = s (k + 1) + s k` under the
requires, and `FibSpec` into the same, and `theorem_samples/4` checks T4 on every `n` in
`0..92`. Its result is "rewrite matched under checker rules; not Rattle-proved".

Checks: the `.rt` form and its specs match their golden files and parse (maraca-pl), and
the `.rt` form passes the lint and allowlist; the search finds no counter-example and
holds on every `n` in `0..92`, refuses 93 (a panic) and -1 (the requires is stronger than
the code needs there), and finds each mutant (a requires that admits 93 or has no lower
bound, a spec with another base or step, a body with another seed or step, a source that
differs at one `n`); the rewrite check matches, and claims nothing for a loop from 0.
The `.rs` forms pass the lint and allowlist and parse (maraca-pl); rustc builds
the driver with `-C overflow-checks=on` (which would panic if the loop computed
`Fib 93` for `n = 92`) and with `-O -C overflow-checks=off`, and it matches SWI for
every `n` in `0..92` and refuses `93`, `-1`, `i64::MAX`, `abc`, `2.0` and a missing
argument; the fixed `main` matches SWI for 0, 1, 2, 10 and 92; and each near-miss shape
above is refused while the accepted ones are emitted. `test_fib/2` is exponential in
SWI, so the large cases are compared with an iterative Fibonacci, which the tests first
check against `test_fib/2` on `0..20`.

## Stage 2, S2.5: mutual recursion, is_even/is_odd

The mutual recursion hook accepts two predicates on one integer that call each other on
`N - 1`, under any names. Each has at most one fact with an integer and exactly one rule
`p(N) :- N > G, N1 is N - 1, q(N1)`, with `G` an integer and `q` the other predicate:

```prolog
is_even(0).
is_even(N) :- N > 0, N1 is N - 1, is_odd(N1).
is_odd(N) :- N > 0, N1 is N - 1, is_even(N1).
```

`is_odd(1)` with `N > 1` is the same pair, the clauses may come in any order, and SWI
stores `N - 1` as `N + -1`, so that is the same rule. Only success or failure is asked of
these predicates, so `p(n)` succeeds exactly when `n` is `p`'s fact, or `n > G` and
`q(n - 1)` succeeds; the clauses' order doesn't change that. Refused: a group of another
size, another arity, a second fact or rule, a fact that isn't an integer in the `i64`
range, another guard (`N >= G`, `G < N`, none, a bound that isn't an `i64` integer),
another step (`N - 2`, `N + 1`), the goals in another order, a call on `N`, an extra goal,
and a call in another module. Two names that map to one function name, such as `ghost/1`
and `ghost_/1` (Rattle's reserved words get a trailing `_`), are refused whichever is asked
for. The hook is given the group, not the predicate asked for,
so dispatch passes the entry (the function `main` calls) with the options.

Each predicate is one function returning `bool`, a loop that alternates between the two
predicates' clauses while counting `n` down (stage 2 plan, S2.5), not two functions that
call each other, whose stack would grow with `n`:

```rust
fn is_even(n: i64) -> bool {
    let mut k: i64 = n;
    let mut at_is_even: bool = true;
    loop {
        if at_is_even {
            if k == 0 {
                return true;
            }
            if k <= 0 {
                return false;
            }
        } else {
            if k <= 0 {
                return false;
            }
        }
        k = k - 1;
        at_is_even = !at_is_even;
    }
}
```

`is_odd` is the same loop starting with `at_is_even` false; the entry's function comes
first. `k - 1` can't overflow, since `k > G >= i64::MIN`. Inputs the clauses don't cover
fail as in Prolog, so `is_even(-2)` and `is_odd(0)` are `false`. Prolog success is `true`
and failure is `false`: `main` prints the same text the SWI comparison prints and exits 0
either way. Nothing overflows, so the domain is the whole `i64` range: `input(args)` is the
stage 2 driver with `i64(i64::MIN, i64::MAX)`, which still refuses a missing argument or
one that isn't an `i64` (golden file `tests/fixtures/rattle/is_even_args.rs`), and the
default `input(fixed)` prints the answer for `n(N)` (default 0), any `i64`. The loop counts
down one step at a time, so it takes time in proportion to `n - G`, as the Prolog does, and
very large inputs (near `i64::MAX`) are impractical; a constant-time lowering (parity or
reachability) would be a separate, later rewrite (dot's review of #4568). rustc warns that the function `main`
doesn't call is never used.

The plain `.rt` form takes the usual pair only: both guards `N > 0`, one predicate with
the fact `p(0)` and the other with none (on either predicate). Any other pair the `.rs`
form takes is refused there with `domain_error(rattle_plain_mutual, Entry/1)`; pass
`rattle_form(dialect)` for it. The pair gets one file, whichever predicate is asked for:
one library function per predicate, the one with the fact first, no `main`, and no
options (golden files `tests/fixtures/rattle/is_even.rt` and `is_even_specs.antt`):

```rust
#[partial]
pub fn is_even(n: i64) -> bool
    ensures { result ≡ specs.EvenSpec n }
{
    let mut at_is_even: bool = true;
    for _ in 1..=n {
        at_is_even = !at_is_even;
    }
    0 <= n && at_is_even
}
```

`is_odd` is the same loop starting with `at_is_even` false, and its ensures names
`OddSpec`. After `k` flips the state is true exactly when the clauses being applied are
the even predicate's, and at `k = n` only its fact `p(0)` can succeed; `0 <= n` gives
`false` for a negative `n`, where no clause applies. The range counts itself, so nothing
in the loop is `i64` arithmetic, nothing can panic, and there is no `requires`. The loop
runs `n` times, like the `.rs` form. The `.rt` body counts with a range rather than the
`.rs` form's explicit `k`, because the counter-example search and the rewrite check read
that loop; the `.rs` form keeps the general guards and facts.

The specs are the Prolog's clauses on ℕ, one equation each, as a `mutual` block, and
their extension to ℤ (the type of an `i64` in a contract):

```
mutual
  pub EvenNat : ℕ → Bool
  EvenNat zero = true
  EvenNat (suc k) = OddNat k

  pub OddNat : ℕ → Bool
  OddNat zero = false
  OddNat (suc k) = EvenNat k

pub EvenSpec : ℤ → Bool
EvenSpec (pos k) = EvenNat k
EvenSpec (negsuc _) = false
```

(and `OddSpec` the same with `OddNat`). The names follow the shape, as `FactorialSpec`'s
do: the predicate with the fact holds at the even `n`. `Bool`, `true` and `false` are
imported from `std.Bool`, as Rattle's own specs do; the `.rt` prelude has them
(`logic/generated/src/Prelude.antt`, line 23, at the pinned commit).

What the checks claim for the plain form:

- **Sampled:** the counter-example search (maraca-pl) reads `bool` results, `!`, `<=`,
  `&&`, `true` and `false`, a file with two functions (one at a time, by
  `function(Name)`) and `mutual` blocks. The loop runs `n` times and the search's loop
  fuel is 1000, so the tests sample `n` from `i64::MIN..999` (`i64_range`); with the
  whole range the search stops at `i64::MAX` with `loop_out_of_fuel` rather than pass.
  Within it, no counter-example for either function, and each mutant (start state, loop
  from 0, no guard, the wrong base or sign case in the specs, a source that differs) is
  found.
- **Rewrite matched under checker rules; not Rattle-proved, for every `n`:** T5 turns
  the flip loop into a case split on the sign of `n`, and T6 turns the specs' mutual
  pair into the same case split (slice R5 in
  [proposals/RATTLE_REWRITE_PROOFS.md](proposals/RATTLE_REWRITE_PROOFS.md)). This is
  where `n` above 999 is covered. R5 takes exactly one `i64` parameter and no
  `requires`. Its sampled check of the theorems draws `n` from the same
  `i64::MIN..999` and says so (`rewrite_check.pl --samples` prints the range and
  the edge values); an `n` past the loop fuel is inconclusive, never a mismatch.
- **Not checked:** a Rattle build. Rattle may also want the loop's termination shown or
  `mutual` written as `abbrev mutual` for the proof; that is for R4.

Checks: the `.rt` form and its specs match their golden files and parse (maraca-pl), and
the `.rt` form passes the lint and allowlist; the search finds no counter-example and
holds on every `n` in `0..92`, refuses 93 (a panic) and -1 (the requires is stronger than
the code needs there), and finds each mutant (a requires that admits 93 or has no lower
bound, a spec with another base or step, a body with another seed or step, a source that
differs at one `n`); the rewrite check matches, and claims nothing for a loop from 0.
The `.rs` forms pass the lint and allowlist and parse (maraca-pl); rustc builds
the driver with `-C overflow-checks=on` and with `-O -C overflow-checks=off`, and it
matches SWI on `-4..40`, 1000, 1001, 100000, 100001 and `i64::MIN`, for `is_even` and
`is_odd` and for two other pairs the hook accepts (other facts and guards, and the
clauses in another order), and refuses `2^63`, `abc`, `2.0`, the empty string and a
missing argument; the fixed `main` matches SWI; and each near-miss shape above is refused
while the accepted ones are emitted.

## Stage 5, G1: folds with any arithmetic step

The tail recursion hook (S2.1) and the right-fold hook (S2.3) take any step that is an
expression of one or more `+`, `-` and `*` over the item, the accumulator and integer
literals (slice G1 of the [stage 5 plan](proposals/RATTLE_STAGE5_WAM_PLAN.md)). The rest
of each shape stays exact. Both forms are emitted, and the loop, the contract, the
prefix-fits definition and its name, the driver's checks and the checks made at
generation are all built from the step's operation tree:

```prolog
horner([], Acc, Acc).
horner([H|T], Acc, S) :- Acc1 is Acc * 10 + H, horner(T, Acc1, S).
```

```rust
#[partial]
pub fn horner(items: &[i64], seed: i64) -> i64
    requires { specs.PrefixFitsAddMulAccLit10Item seed items.now }
    ensures { result ≡ foldl (λ total x. total *ℤ pos 10 +ℤ x) seed items.now }
{
    let mut acc: i64 = seed;
    for &item in items {
        acc = acc * 10 + item;
    }
    acc
}
```

**Intermediate values.** With more than one operation, a step can leave `i64` on the way
to a value that fits: from `922337203685477581`, `Acc * 10 + -8` is `i64::MAX - 5`, but
`Acc * 10` is past `i64::MAX` and panics. So the definition bounds every value the step
evaluates, not only the running ones (dot's note on T3), one `Fits` for each operation
under the outermost one, in the order the code evaluates them:

```
pub PrefixFitsAddMulAccLit10Item : ℤ → List ℤ → Type 0
PrefixFitsAddMulAccLit10Item total [] = Fits 64 total
PrefixFitsAddMulAccLit10Item total (x ∷ rest) =
    Fits 64 total
    × Fits 64 (total *ℤ pos 10)
    × PrefixFitsAddMulAccLit10Item (total *ℤ pos 10 +ℤ x) rest
```

The step's own value is the next `total`. An operation that occurs twice is listed twice:
`Acc + H - (Acc + H)` is 0, but from `i64::MAX` with `[1]` it panics. A right fold's definition is
`N base rest × Fits 64 I1 × … × Fits 64 E`, with `foldr L base rest` for the accumulator;
`N base rest` is there for a step that ignores `R1` too, as the Prolog still computes it.
The one-operation steps of S2.1 and S2.3 have no intermediate value, and their output is
unchanged (same golden files).

- **Operation tree.** The code keeps the clause's tree and operand order, with only the
  parentheses it needs (`Acc - (H + 3)` is not `Acc - H + 3`). `acc op= E` is used when
  the accumulator is the left operand and `E` doesn't read it; it is the same operations.
  Two spellings are read as another: SWI stores `Acc - 1` as `Acc + -1`, so a step that is
  exactly a variable plus a negative integer is emitted as a subtraction; and the named
  steps keep their operand order (`H + Acc` as `Acc + H`, S2.1).
- **Negative literals.** `-2` in the code, `(pos 0 -ℤ pos 2)` in the contract, as the
  prelude has no negative ℤ literal. A negative base of a right fold is still refused in
  the plain form.
- **Names (rule 8).** The definition is named after the step's tree in prefix order:
  `Add`, `Sub`, `Mul`, `Acc`, `Item`, `Lit2` (the literal 2), `Neg3` (-3), after
  `PrefixFits` or `RightFits`. Each word takes a fixed number of operands, so two steps
  never share a name, and two predicates with one step share its definition.
- **Refused.** Another operator or function (`//`, `max`, unary minus), a float, a variable
  that is neither the item nor the accumulator, and a step with no operation (`Acc1 is H`);
  a literal outside `i64` (`domain_error(rattle_step_literal, I)`); and a part made of
  literals only whose value leaves `i64` (`domain_error(rattle_step_constant, E)`), which
  rustc would refuse.
- **Driver and fixed main.** The list driver does the step with a checked operation for
  each of the code's, in the same order (golden file `horner_args.rs`; `rattle_driver_main/4`
  makes the literal checks above too), and exits with
  status 2 when any value leaves `i64`; the fixed `main` makes the same check when it is
  generated.

Claims, kept apart as elsewhere:

- **Syntax:** both forms and the specs parse (maraca-pl).
- **Sampled:** the search finds no counter-example for `horner/3`, `sum_squares/3`
  (`Acc + H * H`), `neg_affine/3` (`Acc * -2 - (H + 1)`), `cancel_pair/3`
  (`Acc + H - (Acc + H)`), `poly_right/2` (`H + 10 * R1`), `sub_square_right/2`
  (`H - R1 * R1`) and `head_square/2` (`H * H`). Without the intermediate's `Fits` it finds the
  overflow for `horner/3` and `neg_affine/3`. It misses it for `sum_squares/3`, where only a
  large item and a seed near `i64::MIN` together show it; the pinned input
  `[3037000500]` from `i64::MIN` does, and the rewrite check refuses the rule.
- **Rewrite matched under checker rules; not Rattle-proved:** T1 or T2 and T3 match the
  contract of these seven and of 24 more step trees, in both directions. T3 matches the
  whole definition: a missing, reordered or regrouped `Fits` doesn't apply. T1 and T2 don't
  apply to a part made of literals only that leaves `i64`, which rustc refuses.
- **The clause's tree:** the emitted code is read back and compared with the clause's
  expression, since another grouping can give the same value and overflow elsewhere.
- **Built and run:** the drivers match SWI and refuse the edge inputs, with
  `-C overflow-checks=on` and with `-O -C overflow-checks=off`.
- **Not checked in the original G1 experiment:** a Rattle build. **Experimental**.
  The separate [sum-of-squares research archive](../tests/fixtures/rattle/sum_squares_candidate/README.md)
  later records the exact partial library check with added sidecars, not
  verification of the other generated step trees or generic proof emission.

## Stage 5, G2: two calls combined by one operation

The multi-call linear recursion hook takes two calls on earlier numbers combined as
`F1 op F2`, with `op` one of `+`, `-` and `*`, and reads the base cases and the
decrements from the clauses (slice G2 of the
[stage 5 plan](proposals/RATTLE_STAGE5_WAM_PLAN.md)):

```prolog
mul_fib(0, 1).
mul_fib(1, 2).
mul_fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, mul_fib(N1, F1), mul_fib(N2, F2), F is F1 * F2.
```

```rust
#[partial]
pub fn mul_fib(n: i64) -> i64
    requires { pos 0 ≤ℤ n × n ≤ℤ pos 10 }
    ensures { result ≡ specs.TwoCallMulLag1Lag2At0Lit1Lit2Spec n }
{
    let mut prev2: i64 = 1;
    let mut prev1: i64 = 2;
    for _ in 2..=n {
        let next: i64 = prev1 * prev2;
        prev2 = prev1;
        prev1 = next;
    }
    if n == 0 { 1 } else { prev1 }
}
```

- **Shape.** With decrements `A` and `B` and `K` the larger, there are exactly `K` base
  clauses, on consecutive numbers from `L` (0 or more) to `L + K - 1`, and the guard is
  `N > L + K - 1`: every call then lands on a base case or on an earlier step. The last
  base case is at most 7, as the specs write each one as a pattern of `suc`s. Both calls
  may use the same decrement (`N1 is N - 1, N2 is N - 1`: `K` is 1). The combine keeps
  its operand order, and the steps and the calls may each come in either order, since
  each call has one answer.
- **Not Fibonacci's loop.** S2.4's loop starts from a value before `p(0)` that the sum
  turns into `p(1)`; `*` and `-` may have no such value. So this one keeps the last `K`
  values, starts from the base cases themselves, and runs from `L + K` to `n`: it
  evaluates exactly the values for `L + K, …, n`, never the one after. A smaller `n` is a
  base case, which the tail picks. Fibonacci's own values (0 and 1, decrements 1 and 2,
  `+`) keep S2.4's loop, `FibSpec` and output, byte for byte.
- **Domain.** It isn't Fibonacci's either: the generator walks the sequence and takes the
  last `n` before a value leaves `i64` (10 above, where the 11th value is 2^89; 155 for
  `perrin/2`). When the last `K` values come again first, no value ever leaves `i64`, and
  the requires has no upper bound: `F1 - F2` from 0 and 1 is 0, 1, 1, 0, -1, -1 for ever.
  One where neither happens within 1000 steps is refused. Every value the loop evaluates
  counts, also one the Prolog doesn't need: with decrements 2 and 4 an even `n` needs
  only even numbers, but a value for an odd one that leaves `i64` ends the domain too
  (`skip_odd/2`: SWI gives 0 for `n = 6`, and the requires stops at 4). It is the domain
  of the emitted loop, not the widest one the Prolog has.
- **Specs.** `…Nat` has one equation per clause on ℕ, `…Spec` takes it to ℤ as `FibSpec`
  does. Below `L`, where no clause applies, `…Nat` is `pos 0` only because a definition
  must cover every ℕ; the requires keeps those out. The name spells out the operation,
  the decrements behind its left and right operands, `L` and the base values (`Lit2`,
  `Neg3`), so two predicates share a name only when they share the definition (rule 8).
- **`.rs` form.** The same loop. The driver refuses an `n` outside the domain, and
  `input(fixed)` refuses one when it is generated (`domain_error(rattle_two_call_n, N)`;
  the default `n` is `L`). With no upper bound the driver takes any `n` from `L`. No value
  leaves `i64` then, but the loop still runs about `n` times, so a huge `n` is impractical;
  the 1000 steps above bound the check, not the run.
- **Refused**, and left to the WAM with `rattle_backend(auto)`: another number of base
  clauses, a gap between them, another guard, a decrement below 1, one step variable for
  both calls, and any other combine (`F1 // F2`, `F1 * F1`, `F1 * F2 + 1`). A base value
  outside `i64` is `domain_error(rattle_base, V)`.

Claims, kept apart as elsewhere:

- **Syntax:** both forms and the specs parse (maraca-pl).
- **Sampled:** the search finds no counter-example for `mul_fib/2`, `perrin/2`
  (`F(N-2) + F(N-3)` from 3, 0, 2), `sub_from_one/2` (`F(N-2) - F(N-1)` from -3 and 5 at 1
  and 2), `period_six/2` (`F1 - F2` from 0 and 1), `doubling/2` (`F(N-1) + F(N-1)`),
  `skip_odd/2` (`F(N-2) + F(N-4)`) and `min_base/2` (`F(N-1) - F(N-1)` from `i64::MIN`).
  Those with an upper bound hold on every `n` of their domain, and the next one
  panics; `period_six/2` and `min_base/2` are searched on `-20..500`, as a run takes `n`
  steps.
- **Rewrite matched under checker rules; not Rattle-proved:** T7 matches the contract of
  these seven and of 48 more shapes, and none of them with one more `n` in the requires.
- **Built and run:** the drivers match a table of the values, itself checked against SWI
  on small `n`, on the whole domain (`0..200` where it has no end), and refuse its
  neighbours, with `-C overflow-checks=on` and with `-O -C overflow-checks=off`.
- **Not checked:** a Rattle build. **Experimental**, as for `test_sum/3`.

## Stage 5, W1: the baseline WAM core (`.rs` form)

Plan: [proposals/RATTLE_STAGE5_WAM_PLAN.md](proposals/RATTLE_STAGE5_WAM_PLAN.md).
W1 runs predicates the hooks don't take, as WAM code from the shared compiler
(`wam_target:compile_predicate_to_wam_items/3`), with no contract: its answers are
checked against SWI, not proved.

Use: `compile_predicate(PI, [rattle_backend(wam), rattle_form(dialect),
wam_query(Inputs, Outputs)], Code)`. `rattle_backend` is `patterns` (the default,
the hooks alone, as before), `wam`, or `auto` (the hooks, then the WAM only when
every hook refused the shape). The WAM is `.rs` only: `wam` with a requested or
default `plain` form is refused with `domain_error(rattle_wam_form, plain)`, and
`auto` with `plain` refuses what no hook takes, as `patterns` does. A bad name, a
predicate with no clauses, or a detector error still reaches the caller.
`wam_query(Inputs, Outputs)`: `Inputs` is a list of `Pos-i64` or `Pos-i64_list`,
read from the command line in that order; `Outputs` is a list of argument
positions; any other position gets a fresh variable. Options `rattle_wam_fuel(N)`
(default 100,000,000 steps), `rattle_wam_heap(N)` (default 16,000,000 cells) and,
since W3, `rattle_wam_answers(first | all)` (default `first`).

Generation (`src/unifyweaver/targets/rattle_wam.pl`):

- **Call closure and source preflight.** Every user predicate reachable from
  the query, each compiled once, with labels resolved to program counters.
  Before the shared compiler lowers a predicate (it strips a module qualifier
  from a call, so its code alone can't tell `other_mod:p/1` from user's `p/1`),
  a preflight walks the goal positions of every clause body (conjunction,
  disjunction, if-then-else, soft-cut, negation, `user:`) and resolves each
  goal: a W1 builtin (still the system one: a W1 builtin redefined in user is
  refused with `domain_error(rattle_wam_builtin, redefined(Name/Arity))`), or a
  user predicate with clauses. Refused: a goal
  qualified with another module, or one that resolves to a predicate imported
  from one (`domain_error(rattle_wam_call, M:Name/Arity)`), a variable goal, a
  system builtin outside W1 (`domain_error(rattle_wam_builtin, Name/Arity)`),
  an undefined predicate (`existence_error(rattle_wam_procedure, Name/Arity)`).
  The WAM code's call targets must be among the preflight's callees, or the
  predicate is refused. A colon term used as data (`X = a:b`) is not a goal. A
  `dynamic` predicate is compiled from its clauses at generation time: a frozen
  snapshot.
- **Pinned opcode set.** The 31 instructions the W1 fixtures emit
  (`rattle_wam_opcodes/1`); the listing per predicate is
  `tests/fixtures/rattle_wam/w1_opcodes.txt`, and the tests check that the
  fixtures use exactly this set. Any other instruction is refused with
  `domain_error(rattle_wam_instruction, Op)`. Builtins: `is/2` on `+ - *`, the
  six integer comparisons and `=/2`; any other `builtin_call` was refused in
  W1 (cut included, which the shared compiler emits as `builtin_call !/0`)
  with `domain_error(rattle_wam_builtin, Name/Arity)`. W2 adds cut, `true/0`
  and `fail/0` (next section).
- **Indexing.** The listing showed that `switch_on_term` (for `test_sum/3`,
  `list_length/2` and append) and `switch_on_term_a2` (for member) are emitted
  by W1's own fixtures, so they are in W1, not W2 as the plan had it. With
  `switch_on_constant` and its fallthrough, A2 and A2 fallthrough forms, every
  index instruction is run: an unbound key falls through; a key with no entry
  fails (or falls through, for the fallthrough forms); an entry that lands on a
  `retry_me_else` pushes a choice point for the clauses after it. The `try`,
  `retry` and `trust` chains the compiler emits when one key matches several
  clauses were not in W1, so such a predicate was refused; W2 runs them.
- **Constants.** `i64` integers and atoms. A float, a string or a big integer is
  refused at generation (`domain_error(rattle_wam_constant, Text)`).

Runtime (`templates/targets/rattle_wam/machine.rs`, about 1,050 lines, appended to
every program): `enum Cell { Ref, Atom, Int, Str, Lis, Fun }` on a `Vec<Cell>`
heap; separate A and X register files and environment frames by index; every
variable on the heap; a choice-point stack, a trail of every binding, unification
without occurs check (as SWI); structures built and read in contexts that suspend
while a nested one is open, as the Rust WAM's cell machine does. `put_structure`
into an X or Y register binds the placeholder there (the shared compiler builds
nested arguments top down) only when the generator saw that the register's last
write in the clause was a `set_variable` or `unify_variable`; the runtime doesn't
decide from whatever the register holds. A choice point saves the argument
registers (the predicate's arity) and the machine's tops; temporaries are
volatile (never read across a clause boundary, cleared on backtracking), and
frames stay in place while a choice point can return to them. No `unsafe`, no
printing outside `main`. It stops at the first answer unless W3's
`rattle_wam_answers(all)` (last section) asks for them all.

Driver: one argument per input. `main` prints each output on its own line as
SWI's `print/1` writes it (`true.` when there is no output), or `false.` when the
query fails. Exit statuses: 2 bad input, 3 `i64` overflow, 4 arithmetic error
(an unbound or atom operand, an evaluable other than `+ - *`), 5 step fuel or the
heap limit used up, 6 an answer W1 can't print as SWI does (a cyclic term; a
term whose functor SWI writes as an operator or special form, such as `1+2`),
7 a broken machine invariant (a bug). Exits 6 and 7 are new beside the plan's
2 to 5. Fuel counts instructions and the steps of dereference, unification,
arithmetic and printing, so unifying two cyclic terms stops at exit 5. Heap
cells are capped by `rattle_wam_heap/1`; frames, choice points, the trail and
the work stacks are bounded through fuel (each push costs a step), so a
non-tail recursion that never ends stops at exit 5 too. An unbound variable
prints as `_` and its heap address, the same for every occurrence of one
variable across the outputs.

Known differences from SWI: overflow stops at exit 3 where SWI uses a big
integer; an unbound variable in an answer prints as `_<heap address>` (the tests
compare variable names as `_`); `X is [1]`, which SWI evaluates, is an
arithmetic error here (`[2] =\= [2]` too).

Test: `swipl -g run_tests -t halt tests/test_rattle_wam.pl`. It checks the listing
golden file and the pinned set; the dialect lint and the std allowlist on every
fixture's program (the runtime's own methods are not std methods, so they are left
out of the allowlist check); rustc with overflow checks on and with
`-O -C overflow-checks=off`; the answers against SWI on fixed inputs for 21
fixtures (the stage 2 predicates, append, `F1 * F2` Fibonacci, member's first
answer, the three constant index forms, the six comparisons, a retry after
bindings to the output, the heap and a deeper call, an inner nondeterministic
call whose first answer returns through two callers and then fails a later
guard, nested structures and lists in read and write mode, permanent variables
live across nested calls, shared and distinct unbound variables across outputs
(the check renames variables in order of first appearance, so identity is
kept), a `user:` call, a colon term as data); the
hooks against the WAM and SWI on `factorial/2` `0..20`, `test_fib/2` `0..20`,
`F1 * F2` on `0..10` (since G2),
`is_even/1` `-2..20` and sampled lists for `list_length/2` and `test_sum/3`;
each exit status in both builds; each refusal (among them `other_mod:w1_p/1`
beside a user `w1_p/1` that answers differently, plain and inside if-then-else,
disjunction and negation); the dispatch rules; and one small
Rust WAM crate run with `UW_WAM_CELLS` forced (its stats show the cell path ran),
compared with the Rattle WAM's answers on six queries (skipped where cargo is
missing, failed in CI).

## Stage 5, W2: cut, if-then-else, negation and dispatch chains

Plan: [proposals/RATTLE_STAGE5_WAM_PLAN.md](proposals/RATTLE_STAGE5_WAM_PLAN.md),
"W2". Same use, options and driver as W1.

- **The shared compiler's get_level form.** The generator now compiles with
  `ite_use_y_level(true)` (the compiler's M17 form). If-then-else, bare `->`
  and `\+ G` (as `(G -> fail ; true)`) come out as `get_level Yn`,
  `try_me_else`, the condition, `cut Yn`, the then branch, `jump`, and
  `trust_me` before the else branch; a cut inside a condition is `cut Yn` too
  (local to it, as in SWI), and a cut in a branch or a disjunction is the
  clause's cut (transparent, as in SWI). The legacy form the plan named
  (`cut_ite`, and `\+ G` as `((G, !, fail) ; true)`) is not emitted, and stays
  refused: its `!` cuts to the clause's level, so a negation after a choice
  point (`w1_pick(X), \+ X = 1`) dropped that choice point and failed. The
  option changes no W1 fixture's code (W1's listing is unchanged).
- **Instructions added** (pinned from the W2 fixtures' listing,
  `tests/fixtures/rattle_wam/w2_opcodes.txt`; `rattle_wam_opcodes/1` is W1's
  set and these, `rattle_wam_w1_opcodes/1` W1's alone): `get_level`, `cut`,
  `jump`, `switch_on_structure`, `switch_on_structure_a2` (run as a
  `switch_on_term` with no constants and no list target), and `try`, `retry`,
  `trust` (the chains the compiler emits when one key matches several
  clauses, on constants, structures and lists). Builtins added: `!/0`,
  `true/0`, `fail/0` and `false/0`.
- **Cut levels.** A cut register (B0) is set to the choice-point count at
  every call and execute, saved in each choice point and in each environment
  at `allocate`. The clause's cut (`builtin_call !/0`) drops the choice points
  above it; the generator decides from the code whether it reads the
  environment's copy (the clause allocated) or the register (no environment
  and no call yet), and refuses a cut with neither
  (`domain_error(rattle_wam_cut, PI)`). `get_level` and `cut Yn` need the
  clause's environment, or are refused the same way. After a cut, frames that
  neither a remaining choice point nor the current environment chain can
  return to are dropped. A cut level above the choice points is a broken
  invariant (exit 7), not a no-op.
- **Choices inside a clause body.** A `try_me_else` whose label follows a
  `jump` (an if-then-else, a disjunction, a negation) also saves the
  temporaries, and backtracking restores them, since the alternative may read
  one set before the choice. A clause boundary's choice still clears them.
- **Temporaries live across a call.** The shared compiler keeps variables in
  X registers across a call inside a negation or a condition
  (`\+ ( p(X), X > N )` reads X and N after `p/1` returns). A callee may
  overwrite any temporary, and backtracking into it clears them, so this is
  wrong on any machine whose callees use temporaries (exit 4 or 7 here before
  the fix). The generator checks each clause with a forward pass (jumps and
  choice alternatives merged in) and moves every temporary read after a call
  with no write since to a fresh permanent register, when the clause's
  environment covers every use; otherwise the predicate is refused
  (`domain_error(rattle_wam_register, PI-live_across_call(X))`). Registers are
  found by opcode and operand position, never by spelling, so a constant or a
  label spelled like a register is left alone. The pass is forward only: a
  jump or a choice to a label that is not later in the same clause is refused
  (`domain_error(rattle_wam_control, PI-back_edge(L))`). Permanent
  registers written in a frame older than the newest choice point are
  trailed and restored on backtracking, so a moved register written again
  after a choice point is safe.
- **Still refused:** the soft cut `*->`
  (`domain_error(rattle_wam_control, (*->)/2)`), `not/1`, `once/1`,
  `findall/3` and other metacalls and aggregates
  (`domain_error(rattle_wam_builtin, Name/Arity)`).

Test (same file): W2's listing golden file and the union pinned set; the
dialect lint, the std allowlist, rustc in both builds and the answers against
SWI for 35 more fixtures: the clause's cut after builtins only, after a
nondeterministic call, before a guard that then fails, in a callee (the
caller's choice points stay), in a deterministic loop and in a non-tail
recursion (`w2_sumto/2` on 1000), and in a clause entered through a dispatch
chain (the chain's choice point goes too); if-then-else chained, with a
nondeterministic condition, a nondeterministic then branch retried by a later
guard, no else, nested, values live across it, a cut in the condition (local)
and in the then branch (the clause's); disjunctions, with a cut in one and
after one; negation plain, over a nondeterministic goal, after a choice point,
double (binds nothing), with a cut inside and with values live across it;
two callers whose temporaries the callee overwrites unless they are moved;
and dispatch chains on constants, lists, structures (A1 and A2) and mixed
first arguments, each with a guard that forces retries through the chain.
A check that each new instruction appears in the generated code of the
fixture that needs it, and the refusals above. Synthetic checks on code shapes
the fixtures don't reach: promotion renames register operands only, a join
where one predecessor crossed a call promotes, a back edge and a promoted
register used before the environment are refused, the frameless clause cut
and the two cut refusals; and the runtime on hand-written programs (the
frameless cut, and an out-of-range cut level at exit 7). The test file loads
`library(yall)` before the target, so a lambda with an undeclared outer
variable would fail at load.

## Stage 5, W3: all answers

Plan: [proposals/RATTLE_STAGE5_WAM_PLAN.md](proposals/RATTLE_STAGE5_WAM_PLAN.md),
"W3". With `rattle_wam_answers(all)` the program prints every answer, as SWI's
`forall(Goal, print(Bindings))` does: SWI's order, duplicates included, each
output on its own line, one `true.` per answer when there is no output, and
`false.` only when there is no answer at all. The default stays `first`, W1's
behaviour, so that a query that succeeds today doesn't start to enumerate
forever or to stop on a later error; anything else is refused
(`domain_error(rattle_wam_answers, Which)`).

- **Runtime.** `Machine::redo` backtracks into the newest choice point the last
  answer left and runs on, as a `fail` right after the query would; `false`
  means no answer is left. `main` loops over it.
- **No new control flow.** The compiled program is the same for `all` and
  `first` (one line of `main` differs, which a test checks) and W3 adds no
  opcode. The one new transition, from a returned query back into a choice
  point, is the backtracking that a later failing goal already caused in W1
  and W2, so the clause-entry and frame rules hold as they were: a frame a
  choice point can return to is never popped, and permanent registers written
  under a choice point are trailed.
- **Each answer is printed before the next is sought.** A stop after some
  answers (overflow, an arithmetic error, fuel, an answer that can't be
  printed) leaves those answers printed and exits with its own status, so a
  list is complete only when the exit status is 0. SWI prints the same answers
  before it raises. An answer's outputs are all rendered before any is printed.
- **Fuel and the heap limit cover the whole run**, not one answer: a predicate
  with endless answers prints until exit 5.
- **Printing** keeps its cycle marks between answers instead of allocating a
  heap-sized table for each. The marks grow to the heap's length, a step of fuel
  per cell, so the cost is amortized: over a run, what the answers print plus one
  pass over the largest heap.
- **Branch variables.** Rattle uses the shared compiler's
  `compile_predicate_to_wam_items/3` directly, with `ite_use_y_level(true)`.
  For example, in `( X > 1 -> true ; Z = 1 ), Y = f(Z)`, the compiler emits
  `put_variable Yn, Yn` before the choice. This creates one fresh heap variable
  and writes one permanent slot. The two branches share that slot, so the
  first leaves `Z` free and the second binds it to 1. Only this matching
  pair of permanent registers can replace the usual argument destination.
  The shared compiler also handles branch maps and nested cuts, including
  `user:!`. Rattle no longer inserts self-unifications or extra cuts.

Test (same file): every W1, W2 and W3 fixture is run to its last answer in both
builds and compared with SWI's whole list (a list that ends in an error is not
accepted there), and the default is compared with SWI's first answer. W3 adds
44 fixtures: list splits, permutations, n queens (1 to 6), duplicates with and
without outputs, products, 2,000 answers through last calls, cuts that end a
sequence, choice points under callers that have returned, shared and unbound
variables (renamed per answer), graph paths, clauses with variables between keyed
ones on A1 and A2, and the branch and cut shapes above, `user:!` among them.
Beside them: stops after some answers, 3,000 answers beside a large list within a
fuel limit, the raw branch initialiser and its translation, aliasing across
redo, a heap stop on redo after one answer, `redo` at the end and printing after a refused
cyclic term on the runtime alone, and three all-answer queries against the Rust
WAM's cell machine. `tests/test_wam_target.pl` pins the unified maps on the shared
compiler alone, without the rewrite.

`tests/test_rattle_wam_random.pl` (`swipl -g run_random_tests -t halt`) is the
random comparison, bounded and seeded: 300 programs with nested control and
variables shared between branches, every answer, checked against an interpreter
over the clause terms and against SWI. The interpreter decides. Where SWI differs
from it, the program is still checked and the difference is printed with SWI's
version: SWI-Prolog 9.0.4 succeeds on `p(a)` for `p(_) :- ( D = 1 ; true ),
q(D, D).` with the one fact `q(0, 2)`, a wrong answer after the branch that
doesn't mention `D`. That program is a test of its own there, which reports what
the running SWI does; other versions may differ.
