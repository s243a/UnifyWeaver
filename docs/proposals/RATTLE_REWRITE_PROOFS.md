# Rewrite theorems for the Rattle target's contracts

**Status:** design note for review (dot). Docs only; nothing here changes
code. Items are marked **exists** (on `main` or in a pinned repo) or
**proposed**. **[John]** marks John's ideas, **Open:** questions for review.

Related: [RATTLE_TARGET.md](../RATTLE_TARGET.md),
[RATTLE_STAGE2_PLAN.md](RATTLE_STAGE2_PLAN.md) (#4523), the counter-example
search `tests/rattle_check/contract_search.pl` (#4514), and PyroLogi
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

- T1 (loop to left fold) turns the code into `foldl (λ acc item. acc +i64 item) seed items`.
- T3 (i64 to ℤ), given the requires `PrefixSumsFit seed items`, turns `+i64`
  into `+ℤ` and rules out the overflow panic.
- The result matches the `ensures` up to renaming bound variables.

Monads carry the effects, as in Haskell, and each effect needs a theorem that
leaves a pure equivalent **[John]**:

- **Input and output.** A driver `main` that reads its argument and prints is
  an `IO` computation. T0 (§4) splits it into input, a pure function and output,
  so the contract is a claim about the pure function alone. Rattle draws the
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

So the theorems below are the ones a Rattle proof of our output would use. Each
applied theorem names the lemma a later `proofs/Lib.antt` would need, which
makes the rewrite step a plan for a real proof (§8, R4).

## 4. Theorems (proposed)

Code is the fragment that `contract_search.pl` already reads (`let`, `let mut`,
`for &x in xs`, `+=`, `-=`, `=`, a tail expression, i64 arithmetic). Each
theorem has a shape and side conditions. A theorem applies only when the shape
matches and every side condition is known to hold.

**T0 Input and output to a pure core.** A driver
`#[unconfined] fn main() { let v = parse(args()); println!("{}", f(v)); }` is
`readArg >>= (print . f)` in `IO`, so its printed output is `show (f v)` for
the parsed input `v`, and any property of that output reduces to a property of
the pure `f`. Side conditions: `main` is the only function that reads input or
prints (the lint's direct-print check), `f` is confined (no `#[unconfined]`),
and `main` calls `f` once with the parsed value. Inputs outside the domain are
refused by the driver before `f` runs (stage 2 plan, rule 7), so `f`'s requires
holds whenever `f` is called.

**T1 Loop to left fold.**
`let mut a = s; for &x in xs { a = E(a, x); } a` (or `a += E'`) becomes
`foldl (λ a x. E) s xs`.
Side conditions: the body assigns only `a`; it has no `return`, `break` or
`continue`; `E` reads only `a`, `x` and immutable parameters; `E` calls nothing
but arithmetic.

**T2 Reversed loop to right fold.** The same, over `xs.iter().rev()`, with
`a = E(x, a)`, becomes `foldr (λ x a. E) s xs`. Same side conditions. For S2.3.

**T3 i64 arithmetic to ℤ.** A fold whose step uses `+`, `-` or `*` on i64
equals the same fold over ℤ, and never panics, when every running value fits in
i64. Side condition: the `requires` implies that every running value of this
step fits. For generated code the generator emits that requires itself, so the
check is that the requires is the generated `Fits` definition for this step,
not a proof about arbitrary requires.

**T4 Two-variable loop to recurrence.** The Fibonacci loop of S2.4 equals the
two Prolog equations for `n` in its domain. Side conditions: the loop shape,
`0 ≤ n ≤ 92`, and that the loop stops before computing the next value.

After rewriting, both sides are AnTT-like terms. They are equivalent when they
are equal after renaming bound variables and unfolding generated definitions.
Anything else gives **unknown**, never **not equivalent**: a failed match is a
gap in the theorem library, not a bug in the code.

## 5. PyroLogi decides whether a theorem applies (proposed)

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

## 6. What a result claims (proposed)

Four levels, reported separately, as the docs already keep syntax, sampling and
proof apart:

1. syntax (maraca-pl), 2. sampled (counter-example search),
3. **rewrite-checked** (this note: named theorems applied, equivalent after
rewriting), 4. proved (a Rattle build).

Rewrite-checked trusts the theorems. Until each is mirrored by an AnTT lemma
that Rattle checks, a wrong theorem could give a wrong result. To lower that
risk, each theorem's own statement is also run through the counter-example
search (left side against right side on sampled inputs), and the mutants from
#4514 must stop it from applying or make the comparison fail.

## 7. Where the code lives (proposed)

The rewrite checker reuses `contract_search.pl`'s readers and sits beside it in
`tests/rattle_check/`. **Open:** PyroLogi as a second submodule (like
maraca-pl), or a small three-valued evaluator in UnifyWeaver that follows
`maybe/2`'s documented reading? A submodule keeps one implementation; the
evaluator avoids a dependency for about a page of code.

## 8. Slices (proposed)

- **R1:** T0 for the stage 2 driver, and T1 and T3 for `test_sum`, reported as rewrite-checked in the tests.
  Mutants: a body that also writes another variable (T1 doesn't apply), a
  requires that checks only the final sum (T3 doesn't apply), and a missing
  fact in the extractor (unknown, falls back).
- **R2:** T2 with stage 2's S2.3 (right folds).
- **R3:** T4 with S2.4 (Fibonacci).
- **R4:** for each rewrite-checked contract, emit the `proofs/Lib.antt` that
  names the matching lemma, as in `accumulated`, so a Rattle build has the
  proof to check.

## 9. Open questions

- **Open:** Is T3's side condition, "the requires is the generated `Fits`
  definition for this step", narrow enough to trust, or should it be stated as
  an implication between AnTT terms and checked by unfolding?
- **Open:** The monads stay explicit in the functional form (`IO` for the
  driver, `StateT` and `Either` for the loop), so that each effect is removed by
  a named theorem **[John]**. Should each theorem remove one effect, or may one
  theorem (T1 with T3) remove state and failure together?
- **Open:** PyroLogi as a submodule, or a small evaluator in UnifyWeaver (§7)?
- **Open:** Is "rewrite-checked" a useful level to report, or does it risk
  being read as proved?
