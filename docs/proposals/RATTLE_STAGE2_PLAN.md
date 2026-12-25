# Rattle target, stage 2: recursion patterns

**Status:** plan for review (dot). Docs only; nothing here changes code.
Items are marked **exists** (on `main`) or **proposed**. **Open:** marks
questions for review, and **[dot]** dot's review notes.

**Revision 2 (Dec 19):** folds in dot's review of 0a1238f: the slice order
stays; S2.3 walks the list right to left; S2.4 keeps the two-variable loop and
stops before computing the next value; new patterns ship as dialect only until
their contract can be searched; `n` stays `i64` with an explicit domain, which
the driver checks; one `specs/Lib.antt` per crate; S2.5 spells out success and
failure and lowers to a loop. §5 records the answers.

Related: [RATTLE_TARGET.md](../RATTLE_TARGET.md) (stages, stage 1 and its
checks), the Rattle macro list (ten scoped tasks; tasks 1 to 4 landed in #4518),
and the Rust target's recursion hooks in `src/unifyweaver/targets/rust_target.pl`
(lines 13658 to 14240), which stage 2 parallels but does not copy.

Rattle is pinned at anthropics/rattle `3237c1496bb7`. A Rattle build needs
32 GiB, so stage 2, like stage 1, is checked without one.

## 1. Where stage 1 left things (exists)

- `compile_predicate/3` accepts `hello/0` and `test_sum/3` by name and throws
  `domain_error(rattle_supported_predicate, _)` for anything else.
- `test_sum/3` goes through the `tail_recursion:compile_tail_pattern/9` hook,
  which accepts one exact clause shape (add-accumulator) and fails on any other,
  so `compile_predicate/3` refuses it (#4509, after dot's review).
- Two forms: `plain` (`.rt`, a `#[partial]` library function with `requires`,
  `ensures` and a generated `specs/Lib.antt`) and `dialect` (`.rs`, no contract,
  a `main` with fixed input).
- Checks: golden files; maraca-pl syntax (Rattle and AnTT); the lint (subset,
  std allowlist, macro allowlist, direct prints, format templates); rustc
  `--edition 2024 -C overflow-checks=on` on the `.rs` form compared with SWI;
  and the counter-example search on the `.rt` contracts (#4514), which refuses
  any code or AnTT outside the fragment it reads.

## 2. Rules carried into stage 2 (proposed)

1. **Refuse unless the clauses are checked.** Each pattern hook accepts exact
   clause shapes and fails on the rest, as `rattle_add_accumulator_shape/3`
   does. The Rust target's hooks often ignore the clauses (its tree hook always
   writes Fibonacci, and its generic linear hook always writes a sum of `1..n`).
   Stage 2 doesn't copy those templates.
2. **Dispatch by pattern, not by name.** `compile_predicate/3` asks the pattern
   detectors in the advanced compiler's order (tail, linear, multi-call,
   direct multi-call, tree, mutual) with `target(rattle)`, and refuses with the same error when none
   accepts. `hello/0` stays as the smoke test.
3. **Dialect first, plain once its contract is searched.** Each new pattern
   ships as `dialect` (`.rs`, with a driver `main`). Its `plain` form (`.rt`, a
   library function with a contract) ships only when the counter-example search
   can read and test that contract (rule 5). **[dot]**
4. **Printing only in `main`.** A `main` that prints is `#[unconfined]` and has
   no `ensures` (Rattle `docs/GUIDE.md`, lines 95 to 97). Library functions
   don't print. The lint's direct-print check enforces this.
5. **Every contract is searched.** Each contracted pattern extends the
   counter-example search's fragment, compares against the Prolog source, and
   adds mutants that the search must find: a requires that checks too little, a
   dropped requires, an ensures that differs from the source, and a wrong body.
6. **Overflow is a requires, not a wider type.** As with `PrefixSumsFit`, each
   pattern's requires bounds every intermediate value to i64, defined in the
   generated `specs/Lib.antt`.
7. **Explicit domains.** Numeric arguments stay `i64`. Each slice states its
   domain (nonnegative, plus an upper bound where the result would overflow),
   puts it in the plain form's requires, and has the dialect driver refuse an
   input outside it with a message and a nonzero exit, rather than relying on
   an overflow panic. **[dot]**
8. **One specs file per crate.** `specs/Lib.antt` stays one generated file per
   crate: shared helpers (such as the `Fits` imports) are emitted once, and each
   new definition carries its predicate's name (`FactorialSpec`, `TestFibSpec`)
   so two predicates can't collide. `test_sum`'s `PrefixSumsFit` keeps its name
   until a second predicate shares its crate. **[dot]**

## 3. Slices (proposed)

Each slice is one draft PR with its golden files and checks, reviewed by dot.

**S2.0 Groundwork (exists).** Pattern dispatch in `compile_predicate/3` (rule 2), with
`test_sum/3` moving onto it unchanged (its golden files must not change). A
`vec!` helper for list literals and a driver template for `dialect` mains:
`#[unconfined] fn main()` that reads one argument from `std::env::args()` (an
i64, or a comma-separated list) and prints with `println!`. These are macro
tasks 5 and 6 and suit grok once dispatch is in. As built (see `RATTLE_TARGET.md`, stage 2
groundwork): the driver marks `main` `#[unconfined]` only in the plain form, since
rustc refuses the attribute on the `.rs` form; it exits with status 2 on a missing,
malformed or out-of-domain argument (rule 7).

**S2.1 Tail recursion, more steps.** Accumulator steps besides `Acc + H`:
`Acc + 1` (`count_items/3`), `Acc - H`, `Acc * H`, each an exact shape. The
contract stays a `foldl` with the matching operator; the requires generalises
`PrefixSumsFit` to the step (for `*`, every running product fits). The search
learns `-=` and `*=` and the extra operators. Smallest step from stage 1, so it
also tests the dispatch from S2.0. As built (see `RATTLE_TARGET.md`, S2.1): the
prefix-fits definitions are `PrefixCountsFit`, `PrefixDifferencesFit` and
`PrefixProductsFit`, named after the step, which they depend on alone; the `Acc + 1`
contract writes the ℤ literal `pos 1`; and the rewrite check (R1) covers all four
steps.

**S2.2 Linear recursion on a number.** `factorial/2`:
`f(0, 1). f(N, F) :- N > 0, N1 is N - 1, f(N1, F1), F is N * F1.` Emitted as a
loop over `1..=n`. The contract states `result ≡ FactorialSpec n`, defined in
`specs/Lib.antt` by the same two equations. The domain is `0 ≤ n ≤ 20` (20! is
the last that fits in i64); negative `n` fails in Prolog, and the driver
refuses it. The search learns `for i in 1..=n` and spec equations over integers.
As built (see `RATTLE_TARGET.md`, S2.2): the `.rs` form and its driver, then the
`.rt` form once the search could read it. The requires is the domain
`pos 0 ≤ℤ n × n ≤ℤ pos 20`; `FactorialSpec : ℤ → ℤ` is defined through
`FactorialNat : ℕ → ℤ` (the two equations on `zero` and `suc k`, so the recursion is
structural), with `pos 0` for `negsuc`, which the requires excludes. The search
learnt inclusive ranges, `≤ℤ`, and the `zero`, `suc`, `pos` and `negsuc` patterns.

**S2.3 Linear recursion on a list.** `list_length/2` and the list fold shape:
`p([], B). p([H|T], R) :- p(T, R1), R is Op(H, R1).` The Prolog combines after
the call, so the result is a right fold. The emitted code walks the list from
right to left and applies `Op(H, Acc)` (`for &item in items.iter().rev()`), so
both the operand order and every intermediate value match the Prolog, and the
contract states `result ≡ foldr Op B items.now`. A left-to-right loop would be
wrong even for `+`: `[i64::MAX, 1, -1]` overflows left to right but not as a
right fold. **[dot]** If subtraction is supported, a test with items
`[10, 3]` and base `1` must give `10 − (3 − 1) = 8`, which catches swapped
operands as well as the wrong order. **[dot]** `rev` exists in Rattle's core
(`library/third_party/rust/core/src/iter/iterator.rt`, line 212), but
`std_allowlist.txt` was made without following the `third_party` links and
misses it; regenerating the allowlist with links followed is part of this
slice. As built (see `RATTLE_TARGET.md`, S2.3): the `.rs` form and its
driver for `list_length/2` (`R1 + 1`) and the `+`, `-` and `*` right folds with the item
on the left, and the regenerated allowlist; then the `.rt` form once the search could
read it, with T2 of the rewrite check (R2). The requires is a right prefix-fits
definition per step (`RightCountsFit`, `RightSumsFit`, `RightDifferencesFit`,
`RightProductsFit`), whose rule for `x ∷ rest` bounds `rest`'s values and then
`x opℤ foldr L base rest`; the base is the ℤ literal `pos B`, so the plain form takes
a base of 0 or more (the `.rt` prelude has no negative ℤ literal). The search learnt
`items.iter().rev()`, `foldr` and literals of `2^32` or more.

**S2.4 Two calls (Fibonacci).** `test_fib/2` and `test_tree_fib/2`: base cases
0 and 1, `N > 1`, calls on `N - 1` and `N - 2`, sum. Emitted as a two-variable
loop, not a `HashMap` memo: a specialization for this exact clause shape.
**[dot]** The loop stops as soon as it has `Fib n`, without computing
`Fib (n + 1)`, so `n = 92` doesn't overflow on a value it never returns. The
domain is `0 ≤ n ≤ 92` (Fib 92 is the last that fits in i64). Tests: 0, 1 and 92
accepted, and 93 refused before any arithmetic. The contract is `result ≡ TestFibSpec n`,
defined by the Prolog equations. Other two-call shapes are refused (until stage 5's G2). As built so
far (see `RATTLE_TARGET.md`, S2.4): the `.rs` form and its driver, through the
multi-call hook (which is given the clauses, unlike the tree hook), and the `.rt` form,
whose contract the search reads and T4 of the rewrite check (R3) matches. Its specs are
named after the shape, `FibNat` and `FibSpec`, as `FactorialSpec` is, not `TestFibSpec`.

**S2.5 Mutual recursion.** `is_even/1` and `is_odd/1`: one function each,
returning `bool`, and one driver. Prolog success is `true` and failure is
`false`; the driver prints `true` or `false`, the same text the SWI comparison
prints, and exits 0 either way, so failure is an answer and not an error.
Unbounded mutual calls would use stack in proportion to `n`, so each function
lowers to a loop that alternates between the two predicates while counting
`n` down. Inputs the clauses don't cover fail as in Prolog: `is_even(-2)` and
`is_odd(0)` give `false`. **[dot]** The contract is a pair of spec equations,
and the search learns `bool` results and loops that alternate state. As built so
far (see `RATTLE_TARGET.md`, S2.5): the `.rs` form and its driver, over the whole
`i64` range, for any pair with at most one integer fact and one rule
`p(N) :- N > G, N1 is N - 1, q(N1)` each; and the `.rt` form for the usual pair
(guards `N > 0`, one fact `p(0)`), whose contract `result ≡ specs.EvenSpec n` (or
`OddSpec`) the search reads, on `n` up to 999, and the rewrite check's T5 and T6
match for every `n`.

Deferred to later stages: general recursion, the fold pattern, linear recursion
treated as tail (`linear_as_tail`), memo strategies and tree recursion over
structures other than numbers.

## 4. Checks per slice (proposed)

For each pattern and form: a golden `.rt`, `.rs` and `specs/Lib.antt`; maraca-pl
on all three; the lint with `form(plain)` or `form(dialect)`; the `.rs` form built
with rustc and compared with SWI on boundary inputs; the counter-example search
on the `.rt` contract with its mutants; and a refusal test for each near-miss
clause shape. CI already runs `tests/test_rattle_target.pl`, so nothing new is
wired in.

## 5. Questions answered in review

- A pattern whose contract the search can't read yet ships as dialect only, not
  as a plain form without `ensures`. **[dot]** (rule 3)
- Fibonacci is a two-variable loop for the exact clause shape, not two calls
  with a memo. **[dot]** (S2.4)
- `n` stays `i64` with an explicit domain, checked by the dialect driver.
  **[dot]** (rule 7)
- The slice order stays: dispatch parity first, then the small accumulator
  variants, then the patterns that need new contract machinery. **[dot]**
- One `specs/Lib.antt` per crate, with predicate-specific names. **[dot]**
  (rule 8)

## 6. Proofs

No contract has been proved: that needs a Rattle build (32 GiB). Stage 2 keeps
syntax (maraca-pl), sampled behaviour (the counter-example search) and proof
apart, as stage 1 does, and lists for each contract the question a Rattle build
would have to answer, as `RATTLE_TARGET.md` does for `test_sum/3`.
