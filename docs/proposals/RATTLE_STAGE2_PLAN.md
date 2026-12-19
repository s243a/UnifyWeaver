# Rattle target, stage 2: recursion patterns

**Status:** plan for review (dot). Docs only; nothing here changes code.
Items are marked **exists** (on `main`) or **proposed**. **Open:** marks
questions for review.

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
3. **Both forms for every pattern.** `dialect` gets a driver `main`; `plain`
   gets a library function. A pattern ships with a contract only when the
   counter-example search can read and test it (rule 5); otherwise its plain
   form has no `ensures` and its header says so.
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

## 3. Slices (proposed)

Each slice is one draft PR with its golden files and checks, reviewed by dot.

**S2.0 Groundwork.** Pattern dispatch in `compile_predicate/3` (rule 2), with
`test_sum/3` moving onto it unchanged (its golden files must not change). A
`vec!` helper for list literals and a driver template for `dialect` mains:
`#[unconfined] fn main()` that reads one argument from `std::env::args()` (an
i64, or a comma-separated list) and prints with `println!`. These are macro
tasks 5 and 6 and suit grok once dispatch is in.

**S2.1 Tail recursion, more steps.** Accumulator steps besides `Acc + H`:
`Acc + 1` (`count_items/3`), `Acc - H`, `Acc * H`, each an exact shape. The
contract stays a `foldl` with the matching operator; the requires generalises
`PrefixSumsFit` to the step (for `*`, every running product fits). The search
learns `-=` and `*=` and the extra operators. Smallest step from stage 1, so it
also tests the dispatch from S2.0.

**S2.2 Linear recursion on a number.** `factorial/2`:
`f(0, 1). f(N, F) :- N > 0, N1 is N - 1, f(N1, F1), F is N * F1.` Emitted as a
loop over `1..=n`. The contract states `result ≡ Fact n` with `Fact` defined in
`specs/Lib.antt` by the same two equations, and a requires that every partial
product fits; negative `n` fails in Prolog, so the requires also needs
`0 ≤ n`. The search learns `for i in 1..=n` and spec equations over integers.

**S2.3 Linear recursion on a list.** `list_length/2` and the list fold shape:
`p([], B). p([H|T], R) :- p(T, R1), R is Op(H, R1).` The contract uses `foldr`
(the Prolog combines after the call), which is the point of this slice: the
emitted loop runs left to right, so the ensures checks that the two agree,
which holds only for operators where order doesn't matter. Refuse the rest.

**S2.4 Two calls (Fibonacci).** `test_fib/2` and `test_tree_fib/2`: base cases
0 and 1, `N > 1`, calls on `N - 1` and `N - 2`, sum. Emitted as a two-variable
loop, not a `HashMap` memo. The contract is `result ≡ Fib n` with `Fib` from the
Prolog equations; the requires bounds `n` so every value fits (Fib 92 is the
last that fits in i64). Other two-call shapes are refused.

**S2.5 Mutual recursion.** `is_even/1` and `is_odd/1`: one function each,
calling each other, and one driver. The contract is a pair of spec equations.
The search learns calls between functions in one file.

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

## 5. Open questions for review

- **Open:** For a pattern whose contract the search can't read yet, is a plain
  form with no `ensures` useful, or should that pattern stay `dialect` only
  until its contract exists?
- **Open:** Fibonacci as a two-variable loop changes the structure of the
  computation; is that acceptable for the generator, given that the contract is
  stated against the Prolog equations, or should the emitted code keep the two
  calls with a memo passed as `&mut`?
- **Open:** `n` as `i64` with `0 ≤ n` in the requires, or as `u64`?
- **Open:** Is the order right? S2.1 first keeps the change small; S2.3 is the
  first contract that needs `foldr` and a commutativity argument.
- **Open:** Do the spec definitions in `specs/Lib.antt` (`Fact`, `Fib`, the
  `Fits` predicates) belong in one generated file per crate, as now, or one per
  predicate?

## 6. Proofs

No contract has been proved: that needs a Rattle build (32 GiB). Stage 2 keeps
syntax (maraca-pl), sampled behaviour (the counter-example search) and proof
apart, as stage 1 does, and lists for each contract the question a Rattle build
would have to answer, as `RATTLE_TARGET.md` does for `test_sum/3`.
