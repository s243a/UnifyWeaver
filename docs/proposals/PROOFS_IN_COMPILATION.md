# What “proof” means in GPU lowering and program verification

A short reference for someone new to proving program code: the three things "proof" means across these two projects, what a proof buys over testing, and why the GPU side gets value from it first. Detailed semantics are in the linked repository documents. The section marked *(inferred)* is an interpretation, not a measured result. Adapted from the December 22 design discussion and reviewed against the repository's documented contracts.

## Three meanings of "proof"

| Meaning | Where | Example |
| --- | --- | --- |
| **A derivation.** One successful proof path of a goal. Two paths can give the same value, and `findall/3` keeps both. | GPU `findall/3` | `liked_list(X, L) :- findall(Y, likes(X, Y, _), L)` with `max_length(3)`: each row has up to S candidate proof slots, packed in SWI's order into length + 3 columns. Nothing is being shown correct. |
| **A precondition the compiler checks before choosing code.** A narrow fact about values or clauses. | GPU planner and lowerer | A value's interval proves it stays within ±2^24, so its range check is dropped. Guards `X < 0` / `X >= 0` prove two clauses exclusive, so no choice point is needed. A recursion can run in resumed passes only if §8.2's conditions all hold: the bound `(K + 1) · max\|E\| + max\|base\| ≤ 2^24`, and also fresh outputs, only additive work after the call, exclusivity and failure passed up, because resuming changes the order in which sums are added. |
| **A contract holds for every input.** The function's `ensures` is true whenever its `requires` is. | maraca-pl, Rattle | `test_sum` sums `items` into `acc` and promises `result ≡ foldl (λ total x. total +ℤ x) seed items.now`, given `PrefixSumsFit seed items`. |

The first meaning describes how an answer was derived; by itself it does not establish compiler or program correctness. The second and third are both "show it for all cases"; they differ in how big the claim is.

## What proving code buys over testing

**It covers inputs you didn't try.** Take `test_sum` with `seed = i64::MAX` and `items = [1, -1]`. The mathematical result, `i64::MAX`, fits in i64, but the first addition panics. So a contract that only looks at the final value is not enough: `PrefixSumsFit` excludes exactly the inputs where some running sum leaves i64. maraca-pl's counter-example search runs 2,000 random inputs plus combinations of boundary values (lists of up to 6), and shows behaviour on those inputs only. The rewrite check instead applies two named theorems: T1 turns the loop into a left fold that keeps the checked `+` and its panic path, and T3 shows that under `PrefixSumsFit` the panic is never taken, so the fold equals the `+ℤ` fold in the `ensures`, for every input that meets the requires, under the checker's rules.

**It lets you compose guarantees.** Once a function's contract is proven, a verified caller can rely on it without rechecking the function's code. That is the practical value beyond finding bugs: guarantees stack, and later they can justify optimizations.

**It lets you delete work.** Once a property is established under the same conditions in which the optimized code runs, the corresponding runtime check or slower code may be unnecessary. On the GPU this is where the payoff shows up today:

- A proven range drops a kept check from the kernel.
- A proven resumable recursion runs in short passes or an in-kernel loop instead of being unrolled. On the 255-node walk, the looped body had 920 static ops against 5,740 for the unrolled single pass. That is kernel size, not total work: on 20,000 rows the 920-op in-kernel loop took 3.32 ms, the unrolled pass 2.23 ms and checked host passes 6.53 ms. So the trade is a much smaller kernel and cheaper compilation at that size, for some repeated work at run time. Unrolled, the generic `tree_distance` reached 53,255 ops at depth 32, and its JIT passed 6 GB of host RAM and was stopped.

**Its limits.** A maraca-pl match says "rewrite matched under checker rules; not Rattle-proved": a wrong theorem or extractor could give a wrong match. The current matches are not a substitute for generating and validating AnTT proof obligations with a Rattle build. It also doesn't show that callers meet the requires, or that the `ensures` says what the user meant. The GPU planner trusts its interval arithmetic the same way, which is why the simulator and SWI parity tests stay in place.

## Why the GPU case pays off first *(inferred)*

- **The question is small.** "Does this integer stay within ±2^24?" or "do these guards exclude each other?" can be answered mechanically by interval arithmetic and pattern checks. "Does this function meet its contract?" is undecidable in general. The current checker handles a deliberately narrow fragment using reusable theorem rules for recognized loop shapes.
- **An unproven precondition has a defined safe path.** When an optimization's preconditions can't be established, the compiler keeps the checks, uses an equivalent alternative, or refuses the lowering. At the in-kernel loop's back edge (§11.3), an unproven state range means a runtime check before the next trip, and a bad state is a terminal `check_failed`, never clamped and never handed to SWI. Unproven exclusivity can keep a predicate off the GPU altogether. So the compiler can be conservative and still correct.
- **The payoff is measured in ops, JIT seconds and milliseconds.** maraca-pl's payoff is fewer wrong contracts in generated code and, later, guarantees callers can build on. That shows up as bugs that didn't ship, not as a number on a benchmark.
- maraca-pl is conservative the same way: when no theorem applies the result is "not shown", and the contract keeps only the sampled evidence it already had. So it can grow one theorem at a time, as the GPU planner grew one shape at a time.

## Where they meet

- **The same arithmetic idea.** Both show that ideal integer arithmetic agrees with a limited representation on the paths that run: float32's exact integers within ±2^24 on the GPU, signed i64 in T3. Both check every evaluated intermediate, not only the final value: leaving the GPU's declared exact integer grid is a check failure even if a later step would bring the value back, and `(MAX + 1) - 1` ends in range over ℤ but has already panicked in i64. A sound analogy, not a literal instance.
- **A bounded search proves nothing past its bounds.** A GPU row that needs more answers than `max_length` is `incomplete`, never a truncated success. A counter-example search that finds nothing is "sampled", never "holds".
- **Outcomes are kept apart, not merged.** GPU rows distinguish an answer, a logical `fail`, unfinished work (`incomplete`), invalid input (`bad`) and a failed check (`check_failed`). maraca-pl distinguishes `matched`, a sampled mismatch, inconclusive results (`not shown`, `not in fragment`, `not checked`) and refusals or checker and setup errors. In both, "couldn't decide" never becomes a yes or a no. Sampling is a separate diagnostic, not a stand-in proof: `--samples` runs the theorems' own statements on samples, and only after a match.
- **SWI's order and first error.** The GPU must report the first error in SWI's evaluation order. T1 keeps the loop's order and its panic path for the same reason: the rewrite must fail where the code fails.
- **Proposed, not built:** run the counter-example search as a batch of GPU rows, one input per row, with SWI hand-off for rows that don't finish, as in #4562 and #4561. Whether that is cheaper depends on how much of the search lowers and on the overhead. It would still be sampling.

## A concrete bridge: count-as-addend recursion

[Merged #4562](https://github.com/s243a/UnifyWeaver/pull/4562) lets an aggregate count control a bounded recursive walk. [Merged #4571](https://github.com/s243a/UnifyWeaver/pull/4571) goes one step further: the count can contribute to the accumulated result after the recursive call. A table with at most three matching proofs gives a successful count in [0,3]. With recursion bound K=6 and base 0, `(K+1)*3 = 21` is a conservative bound on all partial sums, well inside the exact FP32 integer range. The checker uses the correct aggregate occurrence, ensures its binding dominates the call and validates the slot bound against load checks and emitted slots. The other resumption conditions still apply. An aggregate error retains its original status; an unavailable range proof prevents this optimization, but does not by itself make the Prolog query fail.

This illustrates the difference between deriving an answer and proving a property of every allowed execution: the answer is a particular count; the range proof permits the compiler to choose a compact resumable implementation for the entire class of inputs. T3 similarly connects checked machine arithmetic to mathematical integers under a contract. Neither proof establishes an arbitrary specification or gives license to omit an unrelated safety check.

The count-addend extension merged on December 22, 2026, at `170d09c8c7190af13f9e5beb7ff33df6cf8ebbae`. It has CPU regressions and an [exact-head GTX receipt](https://github.com/s243a/UnifyWeaver/pull/4571#issuecomment-7971357270) reporting 24/24 passes on the GTX 1660 SUPER; [exact-head CI](https://github.com/s243a/UnifyWeaver/actions/runs/51192406959) passed 16/16. The [proof-enumeration design-space note](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md) sets out subsequent options and tradeoffs.

## Links

- [PTX\_PREDICATE\_BODIES.md](https://github.com/s243a/UnifyWeaver/blob/efff2fe175a2f78098baba3aa290cf8f3d22102a/docs/proposals/PTX_PREDICATE_BODIES.md): exclusive clauses (S3), resumable recursions and their conditions ([§8.2](https://github.com/s243a/UnifyWeaver/blob/efff2fe175a2f78098baba3aa290cf8f3d22102a/docs/proposals/PTX_PREDICATE_BODIES.md#L667)), `findall/3` ([§10.4](https://github.com/s243a/UnifyWeaver/blob/efff2fe175a2f78098baba3aa290cf8f3d22102a/docs/proposals/PTX_PREDICATE_BODIES.md#L1312)), range checks at the loop's back edge ([§11.3](https://github.com/s243a/UnifyWeaver/blob/efff2fe175a2f78098baba3aa290cf8f3d22102a/docs/proposals/PTX_PREDICATE_BODIES.md#L1485)), measurements (§11.9).
- [#4562](https://github.com/s243a/UnifyWeaver/pull/4562), merged bounded `findall/3` and looped aggregates; [#4571](https://github.com/s243a/UnifyWeaver/pull/4571), merged checked count-addend range extension; [design-space note](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md).
- [RATTLE\_REWRITE\_PROOFS.md](https://github.com/s243a/UnifyWeaver/blob/efff2fe175a2f78098baba3aa290cf8f3d22102a/docs/proposals/RATTLE_REWRITE_PROOFS.md): the theorems T1 to T4, the three-valued side conditions and the four levels of evidence.
- [maraca-pl README](https://github.com/s243a/maraca-pl/blob/9a99ffbcf6bdc9f87750bd9a3ddcffe8dedfebbc/README.md#rewrite-checks): `rewrite_check` and `contract_search`; the `test_sum` example is [tests/fixtures/rewrite/test\_sum.rt](https://github.com/s243a/maraca-pl/blob/9a99ffbcf6bdc9f87750bd9a3ddcffe8dedfebbc/tests/fixtures/rewrite/test_sum.rt).
