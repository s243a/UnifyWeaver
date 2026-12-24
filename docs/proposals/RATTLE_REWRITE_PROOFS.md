# Rewrite theorems for the Rattle target's contracts

**Status:** design note for review (dot). Docs only; nothing here changes
code. Items are marked **exists** (on `main` or in a pinned repo) or
**proposed**. **[John]** marks John's ideas, **[dot]** dot's review notes, **Open:**
questions for review.

**Revision 2 (Dec 20):** folds in dot's review of 8cc4b56: T1 keeps checked
arithmetic and its panic path, and T3 alone removes it, one checked operation
per step in R1; T3 matches the resolved `Fits` definition, seed, step and
traversal order, not a name; T0 is deferred; R1 uses a small local evaluator
that needs positive evidence; results are reported as "rewrite matched under
checker rules; not Rattle-proved". §9 records the answers.

Related: [RATTLE_TARGET.md](../RATTLE_TARGET.md),
[RATTLE_STAGE2_PLAN.md](RATTLE_STAGE2_PLAN.md) (#4523), the counter-example
search (#4514; now `prolog/contract_search.pl` in maraca-pl), and PyroLogi
(github.com/s243a/PyroLogi), whose `maybe/2` gives an open-world three-valued
reading of a goal.

## 1. Why

The Rattle target's `.rt` output carries `requires` and `ensures` contracts.
Proving them needs a Rattle build (32 GiB), which we don't have. Today there are
two kinds of evidence (exists):

- **Syntax:** maraca-pl accepts the code and the AnTT.
- **Sampled behaviour:** the counter-example search runs the code on about
  2,000 inputs (200,000 offline) and finds no input that breaks a contract.

Neither says the contract holds for every input. This note adds a third kind,
between sampling and a Rattle proof: the code is rewritten into a functional
form by named theorems, and the result is compared with the `ensures`.

## 2. The idea **[John]**

Translate the Rust-like code into functional code (lambdas, and a monad for
state and failure) with theorems, then show that the translation and the
`ensures` are equivalent. PyroLogi's part is to say whether a given theorem
applies to the code in hand.

For `test_sum` (exists, `tests/fixtures/rattle/test_sum.rt`):

```
let mut acc: i64 = seed;          ensures { result ≡ foldl (λ total x. total +ℤ x) seed items.now }
for &item in items { acc += item; }
acc
```

- T1 (loop to left fold) turns the code into a fold with a checked step,
  `foldl (λ acc item. acc +i64? item) seed items` in `Either Panic`: the order
  of iteration and the panic path are kept.
- T3 (i64 to ℤ), given the requires `PrefixSumsFit seed items`, shows the
  panic path is never taken and turns `+i64?` into `+ℤ`.
- The result matches the `ensures` up to renaming bound variables.

Monads carry the effects, as in Haskell, and each effect needs a theorem that
leaves a pure equivalent **[John]**:

- **Input and output.** A driver `main` that reads its argument and prints is
  an `IO` computation. T0 (§4) splits it into input, a pure function and output,
  so the contract is a claim about the pure function alone. T0 is deferred
  (§4): R1 checks the library function, which has no input or output. Rattle draws the
  same line: a `main` that prints is `#[unconfined]` and has no `ensures`, and
  the library function that carries the contract can't print.
- **State and failure.** The loop is a computation in `StateT i64 (Either Panic)`:
  state is the accumulator, and `Either` carries an overflow panic. T1 is the
  law that a `for` over a list in that monad is a monadic fold; T3 shows the
  `Left` branch is never taken under the requires, which leaves a pure `foldl`.

## 3. How Rattle does the same thing (exists, at `3237c1496bb7`)

Rattle's compiler turns each contract into goals that a crate's proofs must
meet. In `rattle/library/std/tests/accumulated`, `added` returns
`numbers.iter().sum()` with `ensures { result ≡ foldl (λ total x. total + x) 0
numbers.now }`, and `proofs/Lib.antt` discharges `added-returns` with a lemma
`adds_up` proved by induction over the iterator's trace (`Drains`).
`compiler/lemmas/src/Proofs/Lists/Sums.antt` proves fold laws the same way,
such as `foldl (λ total a. total + weight a) start xs ≡ start + sum_by weight xs`.

So the theorems below are the kind a Rattle proof of our output would use, and
`accumulated` is a model for the lemmas a later `proofs/Lib.antt` would need
(§8, R4). It is not evidence that these rewrites are already covered by
Rattle's lemmas. **[dot]**

## 4. Theorems (proposed)

Code is the fragment that `contract_search.pl` already reads (`let`, `let mut`,
`for &x in xs`, `+=`, `-=`, `=`, a tail expression, i64 arithmetic). Each
theorem has a shape and side conditions. A theorem applies only when the shape
matches and every side condition is known to hold.

**T0 Input and output to a pure core (deferred).** A driver
`#[unconfined] fn main() { let v = parse(args()); println!("{}", f(v)); }` is
`readArg >>= (print . f)` in `IO`, so its printed output is `show (f v)` for
the parsed input `v`, and any property of that output reduces to a property of
the pure `f`. Side conditions: `main` is the only function that reads input or
prints (the lint's direct-print check), `f` is confined (no `#[unconfined]`),
and `main` calls `f` once with the parsed value. Inputs outside the domain are
refused by the driver before `f` runs (stage 2 plan, rule 7), so `f`'s requires
holds whenever `f` is called. Deferred **[dot]**: the direct-print lint can't
show that `f` is pure, or that every parsed argument meets `f`'s whole
requires. Until a later slice can, driver behaviour stays a separate parity
test (rustc against SWI), and the rewrite check looks only at the library
function.

**T1 Loop to left fold.**
`let mut a = s; for &x in xs { a = E(a, x); } a` (or `a += E'`) becomes
`foldl (λ a x. E) s xs` with `E`'s i64 operations still checked: the fold runs
in `Either Panic` and keeps the loop's order and its panic path. T1 says
nothing about overflow. **[dot]**
Side conditions: the body assigns only `a`; it has no `return`, `break` or
`continue`; `E` reads only `a`, `x` and immutable parameters; `E` calls nothing
but arithmetic.

**T2 Reversed loop to right fold.** The same, over `xs.iter().rev()`, with
`a = E(x, a)`, becomes `foldr (λ x a. E) s xs`, `E`'s operations still checked. Same
side conditions. For S2.3; in R2 (exists), `E` was one checked operation with the item on
the left (`a = x op a`), or `a += 1` with the loop variable `_`; since G1 it is
any step T3 covers.

**T3 i64 arithmetic to ℤ.** A checked fold over i64 never panics and equals
the same fold over ℤ when every value it evaluates fits in i64. In R1 the step
is one checked `+`, `-` or `*`, so "every value" is the running value after
each step, seed included. A wider rule must cover every intermediate result in
a step, not only the accumulator: `(MAX + 1) - 1` ends in range over ℤ but has
already panicked in i64. **[dot]** The wider rule exists since G1: the step is
one or more `+`, `-` and `*` over the accumulator, the item and i64 literals, and
the definition has a `Fits` for each operation under the outermost one, in
evaluation order, beside the running values:
`N t (x ∷ r) = Fits 64 t × Fits 64 I1 × … × Fits 64 Ik × N E r`, and for a right
fold `N b (x ∷ r) = N b r × Fits 64 I1 × … × Fits 64 Ik × Fits 64 E` with
`foldr L b r` for the accumulator. A literal `-n` is `pos 0 -ℤ pos n`.
Side condition: the `requires` is the resolved `Fits` definition for this fold.
The checker reads the definition from the generated `specs/Lib.antt` and
matches its body, the seed, the step's operation and the traversal order; a
helper is not trusted because of its name. R1 adds no general checker for
implications between AnTT terms. **[dot]**

**T4 Two-variable loop to recurrence (exists, R3).** The Fibonacci loop of S2.4
equals the Prolog equations for `n` in its domain. The loop
`let mut p: i64 = P0; let mut c: i64 = C0; for _ in 1..=n { let t: i64 = p + c; p = c; c = t; } c`
(or `c + p`), with `P0` and `C0` literals, gives `s n` for the sequence
`s 0 = C0`, `s 1 = P0 + C0`, `s (k + 2) = s (k + 1) + s k`: the first step takes
`(p, c)` from `(P0, C0)` to `(s 0, s 1)`, and after that a step takes
`(s (k - 1), s k)` to `(s k, s (k + 1))`, so no `s (-1)` is needed (dot's review
of #4557). The step's one checked `+` at step `k` evaluates `s k`, so for `n`
from 0 to `H` the loop evaluates `s 1, …, s n` and never `s (n + 1)`. Side
conditions: the function takes one `i64` parameter; the outline above, the
step's `let` named like no other name; both states `let mut` with literal
starts; the range from the literal 1 to `n`, its variable `_`; the body exactly
that step; the tail `c`; the requires exactly `pos 0 ≤ℤ n × n ≤ℤ pos H`, with
`H` at most 1000, the search's loop fuel, so that the checker walks and samples
a small range only (dot's review of a24725f); and `s 1, …, s H` all fit in
`i64` (H at most 92 from `(1, 0)`). Only the additions the loop runs are
bounded: at `H = 0`, `P0 + C0` may be outside `i64`. On the specs side,
if the ensures is `result ≡ specs.P n`, `P (pos k) = PN k`,
`P (negsuc _) = pos 0`, and `PN zero = pos B0`, `PN (suc zero) = pos B1`,
`PN (suc (suc k)) = PN (suc k) +ℤ PN k` (either operand order), with the names
from `Prim.Native.Nat` and `RattleIntegers.Integer`, `P : ℤ → ℤ`, `PN : ℕ → ℤ`,
then under the requires `specs.P n` is `s n` for the sequence from `B0` and
`B1`. The two sides match when the sequences' first two values agree. Both
are written `on_nat n (λ k. linrec S0 S1 k)`, the checker's notation.

**T5 Flip loop to a case split (exists, R5).** S2.5's plain body
`let mut s: bool = B; for _ in 1..=n { s = !s; } 0 <= n && s`, with `B` a literal
and `n` an `i64` parameter, is `int_cases n (λ k. iterate k not B) false`: the
range is empty for a negative `n` and runs `n` times otherwise, and the body only
negates `s`. (`int_cases` and `iterate` are the checker's notation, as
`Either Panic` is T1's, not AnTT names.) The loop has no `i64` arithmetic (the
range counts itself), so it can't panic and no T3 step follows. Side conditions:
the function takes exactly one `i64` parameter and has no `requires` (dot's
review of 449d76a); the outline above; `s` a `let mut` with a literal start and not the parameter's
name; the range from the literal 1 to `n`, its variable `_`; the body exactly
`s = !s`; the tail exactly `0 <= n && s`; no exit (a complete parse).

**T6 Mutual pair to the same case split (exists, R5).** If the ensures is
`result ≡ specs.P n`, `P`'s resolved definition is `P (pos k) = PN k` and
`P (negsuc _) = false`, and `PN`, `QN` are a mutual pair
`PN zero = C`, `PN (suc k) = QN k`, `QN zero = C'`, `QN (suc k) = PN k` with
`{C, C'} = {true, false}`, then `PN k ≡ iterate k not C` for every `k` (by
induction on `k`, together with `QN k ≡ iterate k not C'`), so
`specs.P n ≡ int_cases n (λ k. iterate k not C) false`. Side conditions: those
equations exactly (either order), binders that hide none of the names the bodies
read, `Bool`, `true` and `false` from `std.Bool`, `zero`, `suc` and `ℕ` from
`Prim.Native.Nat`, `pos`, `negsuc` and `ℤ` from `RattleIntegers.Integer`,
`P : ℤ → Bool` and `PN, QN : ℕ → Bool`, one signature each. T5 and T6 match
when `B` is `C`.

After rewriting, both sides are AnTT-like terms. They are equivalent when they
are equal after renaming bound variables and unfolding generated definitions.
Anything else gives **unknown**, never **not equivalent**: a failed match is a
gap in the theorem library, not a bug in the code.

**T7 Window loop to recurrence (exists, R6).** G2's loop keeps the last `K` values
`w1, …, wK`, oldest first, from literals `B0, …, B(K-1)`:
`for _ in M..=n { let t: i64 = wi op wj; w1 = w2; …; wK = t; }` with `M = L + K` at most 8
(the generator's limit too) and `op` one of `+`, `-` and `*`, then
`if n == L { B0 } else if n == L + 1 { B1 } … else { wK }`. It gives `s n` for the sequence
with `s (L + i) = Bi` for `i < K` and `s m = s (m - a) op s (m - b)` from `M` on, `a` and
`b` being how far back `wi` and `wj` are: before the step for `m` the window is
`s (m - K), …, s (m - 1)`, and the step makes it `s (m - K + 1), …, s m`. The step's one
checked operation gives `s m`, so for `n` in the requires the loop evaluates
`s M, …, s n`, never `s (n + 1)`. Side conditions: one `i64` parameter; that outline and
no other statement, the names all different; the requires exactly
`pos L ≤ℤ n × n ≤ℤ pos H` or `pos L ≤ℤ n`; and every value the admitted `n` evaluate fits
in `i64`. The checker walks the sequence to decide the last one: up to `H`, or, with no
`H` or one more than 1000 steps away, until a whole window comes again, after which there
is nothing new: the window, in order, is the recurrence's whole state (one value that comes
again is not enough). That shows no operation leaves `i64`, not that a run for a huge `n`
ends soon. A sequence that does neither within 1000 steps is not shown. On the
specs side, `P (pos k) = PN k`, `P (negsuc _) = pos 0`, and `PN` has one literal equation
for each number below `M` and
`PN (suc^M k) = PN (suc^(M-a) k) opℤ PN (suc^(M-b) k)` with `a` and `b` from 1 to `K`, so
that the step never reads a number below `L`; the equations below `L` may hold any
literal, as the requires keeps those `n` out. The sides match when `op`, `a`, `b`, `L` and
the base values are the same, with the operands in the same order. Both are written
`from_nat n (λ k. winrec op a b L [B0, …] k)`, the checker's notation. T4 stays as it is:
its loop starts one step before the first base case, which only a sum with such a value
has.

## 5. Deciding whether a theorem applies (proposed)

PyroLogi's `maybe/2` reads a goal in three values (exists): `just(true)` when it
is provable, `just(false)` when the knowledge base proves it false through a
`known_false/1` fact or rule, and `nothing` otherwise. It does not use Prolog's
closed-world `\+`, and it raises `maybe_conflict` when both hold.

- An extractor turns the code into facts: `assigns(Fn, Var)`, `exits(Fn)`,
  `reads(Expr, Var)`, `loop_shape(Fn, Shape)`, and `known_false` facts where the
  code shows the opposite (another variable assigned, a `break`).
- Each side condition is a goal. A theorem **applies** when every side
  condition is `just(true)`, **doesn't apply** when one is `just(false)`, and is
  **unknown** when one is `nothing`.
- Unknown never becomes a claim. The contract falls back to the
  counter-example search, as today.

This is where three values matter: an extractor that misses a fact leaves a
side condition unknown, and the result is "not shown" rather than a wrong
"holds".

R1 uses a small local evaluator with this reading, not PyroLogi itself.
**[dot]** Each side condition needs positive evidence from a complete parse of
the function: missing evidence is unknown, and contradictory evidence (a fact
and its `known_false`) is a checker error, never a pass. A pinned PyroLogi
dependency is worth revisiting if the rules grow beyond this small set.

## 6. What a result claims (proposed)

Four levels, reported separately, as the docs already keep syntax, sampling and
proof apart:

1. syntax (maraca-pl), 2. sampled (counter-example search),
3. **rewrite matched under checker rules; not Rattle-proved** (this note:
named theorems applied, equal after rewriting), 4. proved (a Rattle build).

The report uses those words, not "proved" or "verified". **[dot]**

Rewrite-checked trusts the theorems. Until each is mirrored by an AnTT lemma
that Rattle checks, a wrong theorem could give a wrong result. To lower that
risk, each theorem's own statement is also run through the counter-example
search (left side against right side on sampled inputs), and the mutants from
#4514 must stop it from applying or make the comparison fail.

## 7. Where the code lives (proposed)

**Moved (Dec 22):** both modules now live in maraca-pl's `prolog/` (maraca-pl
#3), which runs them on its own; UnifyWeaver's tests load them from the
`tests/rattle_check/maraca-pl` submodule. The plan is
`RATTLE_CHECKER_PORT_TO_MARACA.md` (#4563). As first written:

The rewrite checker reuses `contract_search.pl`'s readers and sits beside it in
`tests/rattle_check/`, with its own small three-valued evaluator (§5). PyroLogi
stays a separate project; a pinned dependency is for later, if the rules grow.
**[dot]**

### 7.1 When to add PyroLogi as a dependency

Decision (Dec 20): keep the local evaluator for now and document when to
revisit. **[John]** Revised after dot's review of #4540. **[dot]**

**Why not now.** R1's side conditions are lookups: each is a fact or a
`known_false` fact that the extractor states from a complete parse, read in
three values (§5). That takes about 15 lines in `rewrite_check.pl`, while a
dependency would bring in all of PyroLogi. dot advised a small local evaluator
first (§9), and PyroLogi code is kept out of UnifyWeaver. PyroLogi itself is
public (github.com/s243a/PyroLogi; an older archive is private), so access is
not the obstacle: the prerequisite is a pinned public revision with the API
the checker needs and a CI job that tests it.

**When to revisit.** Revisit for three distinct reasons:

- **Derived facts (strongest).** Once a side condition follows from rules
  over facts, positive and negative (`known_false`) rules with module scoping,
  not from one fact, the local evaluator would start to reimplement
  `maybe/2`'s rule handling. Use PyroLogi's `core/prolog/maybe.pl` then.
- **Side conditions that need arithmetic reasoning (a separate decision).**
  T4 (R3) needs `0 ≤ n ≤ 92` and that the loop stops before the next value; a
  wider T3 must bound every intermediate result of a step with more than one
  operation (G1 does this by listing them in the definition, not by reasoning about
  them); and R1 has no checker for implications between AnTT terms (§4,
  T3), so a requires written differently from the generated definition is
  "not shown" today. An implication check has to show `requires ∧ ¬condition`
  is unsatisfiable, with signed overflow checked at every evaluated
  intermediate result, not only that wrapped results are equal. PyroLogi's
  SAT prototype (`sat_equivalence.pl`) can check small propositional formulas
  after a separate, validated lowering; it distributes to CNF, which can grow
  exponentially. A BDD check is not available on public main
  (`semantic_equivalence.pl`'s optional import falls back to a stub), so it is
  not counted on. Whether to add an arithmetic solver at all is its own
  decision. For T4, start with the bounded recurrence and its stop condition,
  not a general i64 encoder. (R3 does that: the checker computes
  `s 1, …, s H` from the literal seeds and the requires' literal bound, so
  T4 needs no solver; a requires written another way is "not shown".) An unsupported or timed-out check stays "not
  shown".
- **Shared semantics with the circuit IR (A7).** This calls for parity
  fixtures first, not necessarily a dependency: `maybe/2` throws on a
  conflict, while A7's two-channel path can keep `both`. Pin true, false,
  missing evidence and conflict explicitly in fixtures before the local
  evaluator is replaced.

**How, when it comes.** As maraca-pl was added: a submodule pinned to one
public commit, loaded only by the tests, skipped with a message when it isn't
checked out and failing in CI when it is missing. Add a parity test that the
local evaluator and `maybe/2` give the same verdict or conflict outcome on
R1's facts (true, false, missing, conflict), then retire the local evaluator or keep it as the
reference.

## 8. Slices (proposed)

- **R1 (exists, maraca-pl `prolog/rewrite_check.pl`):** T1 and T3 for `test_sum`'s library function, one checked operation
  per step, reported as "rewrite matched under checker rules; not
  Rattle-proved" in the tests.
  Mutants: a body that also writes another variable (T1 doesn't apply), a
  requires that checks only the final sum (T3 doesn't apply), and a missing
  fact in the extractor (unknown, falls back), and a contradictory fact
  (checker error). Extended to S2.1's steps: `-ℤ` and `*ℤ` (RattleIntegers'
  fixities), the `Acc + 1` step with its ℤ literal `pos 1` and `_` binder,
  the step's operator import (and `pos`) required, and a parameter that hides
  a prelude name the ensures reads (`pos`) stops the comparison; with the
  same kinds of mutant per step.
- **Later:** T0, once purity of the core and the driver's domain check can be
  shown.
- **R2 (exists, maraca-pl `prolog/rewrite_check.pl`):** T2 and T3 for S2.3's right
  folds (`list_length/2` and the `+`, `-` and `*` folds with the item on the left), from a
  literal base of 0 or more, written `pos B`. T3's side condition matches the resolved
  right prefix-fits definition, `N b (x ∷ r) = N b r × Fits 64 (x opℤ foldr L b r)`, with
  `L` the step's ℤ lambda and `foldr` std.List's; the comparison needs `foldr`'s ghost
  import. Mutants as in R1, plus a body that walks from left to right (T1's loop, whose
  left rule doesn't match), a rule that folds with another step or swaps its operands, an
  ensures with another base or the bare base `1`, and a parameter named `foldr`.
- **G1 (exists, maraca-pl `prolog/rewrite_check.pl`):** T1, T2 and T3 for a step of
  more than one operation ([RATTLE_TARGET.md](../RATTLE_TARGET.md), "Stage 5, G1"). T3's
  side condition is structural, like R1's: the definition must list the step's own
  intermediate values, so no bound is computed and no solver is needed. Mutants: an
  intermediate value that is missing, out of order or with its literal's sign dropped, a
  step grouped another way in the code, the rule or the ensures, a step that reads the
  seed or has no operation, a `foldr` in the rule with another step or start, a binder
  that hides `Fits`, and a missing operator import (`◌-ℤ◌` for a negative literal too).
- **R3 (exists, maraca-pl `prolog/rewrite_check.pl`):** T4 with S2.4 (Fibonacci),
  both sides. The bound is computed from the loop's seeds and the requires' upper
  bound, not from a general i64 encoder (§7.1). `theorem_samples/4` checks every `n` the
  requires allows (93 inputs), with mutants of both sides (`t4_off_by_one`,
  `t4_specs_other_base`). The search learnt nested `suc` patterns and reuses a
  definition's values. Mutants: the code (another seed, a state that isn't `mut`, a loop
  from 0 or binding its index, the assignments in another order, `prev + prev`, a tail of
  `prev`, a step `let` named like `n`, a second parameter, a requires that admits 93 or
  has no lower bound or none at all) and the specs (another base, a step that adds one
  term twice, a fourth equation, a binder that hides `pos`, a negative `n` that gives
  `pos 1`, an ensures that names `FibNat` or no definition, another or a missing
  signature, a missing or foreign `+ℤ` import).
- **R5 (exists, maraca-pl `prolog/rewrite_check.pl`):** T5 and T6 for S2.5's
  plain form (`is_even/1`, `is_odd/1`, one file, one function at a time by
  `function(Name)`). It covers every `n`, where the counter-example search samples
  `n` up to 999 only (the loop runs `n` times). Mutants: the code (another start
  state, a loop from 0 or binding its index, a body that sets the state, no guard
  or `1 <= n`, a state that isn't `mut` or is named like `n`) and the specs (an
  ensures that names the other definition or no definition, both bases true, a
  definition that calls itself, a binder that hides the other definition, `true`
  for a negative `n`, `Bool` from another module or not imported, another
  signature or none), a missing fact (unknown) and a contradictory one (checker
  error), plus a second or duplicate parameter, a requires, and two signatures
  for one definition. The theorems' statements are sampled on `n` in
  `i64::MIN..999` (reported with its edge values; an `n` past the loop fuel is
  inconclusive) with three wrong ones: the case split without its negsuc case,
  one flip too many, and the pair's other base.
- **R6 (exists, maraca-pl `prolog/rewrite_check.pl`):** T7 with G2's two-call
  recursions ([RATTLE_TARGET.md](../RATTLE_TARGET.md), "Stage 5, G2"), both sides. As in
  R3 the bound is computed, by walking the sequence, and as a window that comes again
  ends the walk, a requires with no upper bound can be matched. `theorem_samples/4` checks
  every `n` up to the bound, or up to the first repeat, with three wrong theorems (one step
  too many, the operands exchanged, another base value in the specs). The search learnt
  `==` and an `if` / `else` chain as the tail. Mutants: the code (each part of the outline:
  a state that isn't `mut` or doesn't start at an `i64` literal, the range, the step, a
  shift missing or out of order, a tail with another value, index, test or branch count,
  names, parameters, and a requires with another or no bound) and the specs (a base value,
  a missing or repeated equation, a step that reads below the first index, operands
  exchanged, a binder that hides `pos`, signatures and imports).
- **R4:** for each contract whose rewrite matched, emit the `proofs/Lib.antt` that
  names the matching lemma, as in `accumulated`, so a Rattle build has the
  proof to check.

## 9. Questions answered in review

- T3's side condition: match the resolved `Fits` definition, seed, step and
  order, with no general implication checker in R1. **[dot]**
- T1 and T3 stay separate: T1 keeps checked arithmetic and the panic path, T3
  alone removes it. **[dot]**
- A small local evaluator first; PyroLogi as a dependency later if needed
  (§7.1 says when). **[dot]**
- Reporting: "rewrite matched under checker rules; not Rattle-proved".
  **[dot]**
- The monads stay explicit, so each effect is removed by a named theorem
  **[John]**; T0, for input and output, is deferred until purity and the
  driver's domain can be shown. **[dot]**
