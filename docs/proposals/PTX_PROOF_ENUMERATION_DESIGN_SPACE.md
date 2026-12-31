# Collecting Prolog answers on the GPU: current design and extension paths

**Status:** Design-space discussion, updated 2026-12-23. Companion to [PTX_PREDICATE_BODIES.md, §10](PTX_PREDICATE_BODIES.md) and [PROOFS_IN_COMPILATION.md](PROOFS_IN_COMPILATION.md). The baseline is the merged [PR #4562](https://github.com/s243a/UnifyWeaver/pull/4562), merge `e4dd5abc7d4e30137f6f150c4b00be565615e519`. [Merged PR #4571](https://github.com/s243a/UnifyWeaver/pull/4571) implements the first range-analysis extension described below. Merge `170d09c8c7190af13f9e5beb7ff33df6cf8ebbae` followed validation at head `9a31cdab2001cc3020d172b29e7f53516224aaa3`: the [exact-head GTX receipt](https://github.com/s243a/UnifyWeaver/pull/4571#issuecomment-7971357270) reports 24/24 passes and [exact-head CI](https://github.com/s243a/UnifyWeaver/actions/runs/51192406959) passed 16/16. Other extensions remain proposals unless explicitly identified.

## 1. Why this slice matters

The PTX row compiler previously centered on questions with a fixed number of scalar results: does this relation hold, what is the distance, how many proofs exist? Bounded `findall/3` lets a row instead return an ordered collection of witnesses. Aggregates inside resumable recursion let it use a relational subquery to decide what computation happens next.

These two changes are complementary. A GPU predicate can select candidates, count or summarize them, and follow a bounded graph traversal without requiring every decision to be taken by a CPU program. This is not yet a general-purpose GPU Prolog interpreter. It is a useful, specialized compiler for the parts of a logic program whose resources and behavior can be bounded.

**Recommendation:** Keep the current fixed-width, checked lowering as the default for small bounded collections. First extend range reasoning to more resumable recursions (the initial count-addend implementation is merged in #4571). Improve packing when measurements identify packing as the bottleneck; introduce variable-width representations and resumable proof iteration as separate, explicitly scoped changes.

## 2. What the implementation does

### 2.1 A fixed-width list is logically variable-length

For example, from §10.4:

```prolog
:- mode(liked_list(+, -)).
:- ptx_list_output(liked_list/2, 2, max_length(3)).
liked_list(X, L) :- findall(Y, likes(X, Y, _), L).
```

Each tensor row receives a different input X. The declared maximum is 3, so the length and three element columns constitute a fixed-shape GPU result.

| Actual ordered proofs | Length | Element columns | Result |
|---|---:|---|---|
| 7, 7, 2 | 3 | 7, 7, 2 | ok |
| none | 0 | 0, 0, 0 | ok |
| 0 | 1 | 0, 0, 0 | ok |
| 7, 7, 2, 5 | — | not a valid returned list | incomplete |

A zero can be a genuine answer: only length distinguishes a present value from padding. Duplicate values are retained; proof order matters. The export identifies each list's position and width, so lists can coexist with other outputs and be decoded into the original head values. See [the row lowerer](../../src/unifyweaver/targets/ptx_row_lower.pl) and [tests](../../tests/test_ptx_rows.py).

### 2.2 Enumeration and stable packing

The classifier bounds the number of candidate proof slots S. In continuation-passing style (the rest of the goal is passed to each candidate proof), the lowerer emits these in the same depth-first order as SWI-Prolog. Every real proof contributes an existence bit e_i = 1 and a template value v_i. Inactive candidates have e_i = 0. Table multiplicities, clause choices and bounded recursion all contribute to the candidate space.

For slot i, let p_i be the number of preceding live proofs:

```
p_i = sum(e_k for k < i)
length = sum(e_i)
out[j] = sum(mask(e_i && p_i == j, v_i) for i)  # j is zero-based
```

At most one live slot contributes to an element. The packing is stable without requiring arbitrary dynamic memory or racing GPU threads to append to a list. A missing slot cannot match another missing slot, because all downstream goals are masked by the existence bit.

There are **two independent bounds**:

- S bounds the work of candidate enumeration and depends on the shape of the program, loaded table multiplicity and declared recursion bounds.
- M bounds the returned list width. S > M does not necessarily mean an actual row exceeds M. Only more than M actual successful proofs leads to width-incomplete.

Conflicting declarations of M for the same output are refused. Identical repeated declarations are permitted.

### 2.3 Correctness requirements, including errors

This is a checked interpretation of a restricted Prolog fragment. It is not full SWI-Prolog arithmetic: numeric nodes are checked against the exact integer grid of float32, from -2^24 to +2^24. An evaluated intermediate outside that grid is a check failure even if a subsequent arithmetic operation would restore an in-range value.

The following invariants are essential for both the current design and extensions:

- Preserve depth-first clause/fact order, duplicate proofs and empty-list success.
- A non-existent proof cannot affect a result or raise an error.
- Preserve first error in the original evaluation order. A running-sum overflow is checked at each evaluated step, rather than only at the end.
- **M is not an early stopping condition.** If M=1 and two valid proofs are followed by a third whose evaluated result exceeds 2^24, the result is `check_failed`, not `incomplete`; the declared width is checked after enumeration. A late error is not hidden by an already full list.
- A row which does not finish successfully does not provide a valid complete list. A different API for a prefix of answers can be useful, but it must not masquerade as successful `findall/3`.

A list output is a declared, fresh head output of the top-level predicate. The template is an integer, a variable bound before or by the goal, or a flat term of those such as `Y-D` ([§10.9](PTX_PREDICATE_BODIES.md)). A list can be read in the clause that builds it, with `length/2`, `nth0/3` or `nth1/3`, folded with `foldl/4`, or tried item by item with `member/2` and `memberchk/2` ([§10.10](PTX_PREDICATE_BODIES.md)), and then needs no declaration unless it is also an output ([§10.8](PTX_PREDICATE_BODIES.md)). A helper can build a list and return it, or be given one ([§10.12](PTX_PREDICATE_BODIES.md)), and a recursion can hand on the one it was given ([§10.13](PTX_PREDICATE_BODIES.md)), but can't return one. A list can be written in the program ([§10.14](PTX_PREDICATE_BODIES.md)). Arbitrary compound terms, list unification, `bagof/3` grouping and `setof/3` semantics are not implemented by this slice.

### 2.4 Aggregates inside looped recursion

The [§10.5 example](PTX_PREDICATE_BODIES.md) walks to an ancestor only if the current node has at least one matching like:

```prolog
aggregate_all(count, likes(X, _), C), C >= 1
```

Here the aggregate finishes at the current recursion level and the result controls the next step. The site can still be resumed in short host passes or executed inside a GPU launch using #4551's lower-level PTX loop. The Circuit IR remains straight-line for each pass. Only the declared pass state survives a trip; pass-local values are recomputed.

The planner retains full unrolling for sites with their own recursive call inside an aggregate, another nested bounded recursion, or an aggregate-derived addend for which the planner lacks a range proof. Unrolled means not yet eligible for smaller resumable passes, not necessarily unsupported. The current in-kernel loop is not a general backtracking iterator over findall proofs. Merged #4571 extends this analysis to certain count-derived addends without changing the output representation or introducing a general proof iterator.

## 3. Where this design is attractive

1. **Fixed tensor shapes.** Every row has the same number of columns, allocations are predictable, and it fits the existing tensor and no-sync device interface. A downstream GPU computation can use lengths to mask padding.
2. **Simple, auditable semantics.** Existence wires, stable proof order and explicit status let the same algorithm be checked in the simulator and against a SWI-backed oracle.
3. **Specialization.** The compiler knows the clauses, tables, modes and bounds ahead of time. It can emit a data-sized computation instead of interpreting every instruction of a general Prolog program at every row.
4. **Few moving pieces.** No GPU heap, pointer-chasing term store, general trail or allocator on the fixed path. The host can size buffers before launch.
5. **Composition with longer computation.** A local aggregate can gate traversal without transferring intermediate decisions back to the host.

Potential uses, not results of benchmarked applications:

- Candidate folder collection: given a bookmark or category, collect matching folder IDs and use a downstream scorer or a hard gate. This returns candidate evidence; it does not train the classifier or guarantee retrieval coverage.
- Ancestor paths, neighboring nodes and reachability witnesses; count matching edges before deciding to traverse a node.
- Rule evaluation: return applicable rule or fact IDs for each context for inspection, or reduce counts without constructing a list when only a count is required. Be explicit whether the intended object is a proof multiset or a distinct set.
- Batched joins and filters, including one-to-many table relations, as a bridge from relational logic to tensor computation.
- Contract or verification tooling: bounded lists of witnesses or counterexamples for downstream checks. Completeness still depends on the declared bounds; a bounded witness search is not a general proof.

Some examples require extending the currently accepted clause fragment, adding a suitable input table or implementing the subsequent list consumer. They are directions, not claims that every such predicate lowers today.

## 4. Costs and limits: separate the bottlenecks

Let R be batch rows, S the candidate slots per row, M the list maximum and A the actual total number of answers across rows.

| Cost center | Current behavior |
|---|---|
| Finding proofs | Unrolled candidate space may grow multiplicatively with joins and recursive enumeration. |
| Stable packing | Up to S × M slot/element selections before simplification, plus prefix/count work. This is per generated row body, not necessarily the final IR operation count. |
| Output storage | R × (M+1) scalar cells for one list regardless of A, plus status and other outputs. |
| Execution | Straight-line masked work can be paid even for sparse rows; looped bodies may expose divergence and state costs. |
| Compilation | Large unrolled circuits can be costly to generate, optimize and JIT, independently of warmed runtime. |

For example, the earlier **generic tree-distance** parity kernel had 14,967 IR ops at recursion bound 16 and 53,255 at 32; the reported depth-32 driver JIT exceeded 6 GB of host RAM and was stopped. This is evidence of unrolling's costs in a related example, not a measured findall performance threshold. [Source and measurements](PTX_PREDICATE_BODIES.md).

GPU passes validate correctness for their fixtures, not general performance superiority. At #4562's final head `4d781174e5d7a134892a1a5fad2a8ad4054254ca`, the [combined-head GTX 1660 SUPER receipt](https://github.com/s243a/UnifyWeaver/pull/4562#issuecomment-7963168745) reports 23/23 row-kernel checks and 5/5 method-chain checks, including ordered list hand-off and a list between two scalar outputs. CI also passed (16/16). These are reported exact-head results, not independently repeated measurements of every future extension. Merged #4571's count-addend coverage has CPU parity and the [exact-head GTX receipt](https://github.com/s243a/UnifyWeaver/pull/4571#issuecomment-7971357270) reports all 24 checks passed on the GTX 1660 SUPER (4 min 21 s, no tracebacks). The separate [exact-head CI](https://github.com/s243a/UnifyWeaver/actions/runs/51192406959) also passed (16/16).

## 5. Generalizations and tradeoffs

The following are not mutually exclusive. Representation (how to store answers), evaluation (how to find answers) and scheduling (which work runs when) can evolve separately. Prefer a narrow opt-in extension over replacing a useful default.

### A. Range reasoning and aggregate fusion (smallest extension)

**First implementation (merged):** [#4571](https://github.com/s243a/UnifyWeaver/pull/4571) accepts a fresh count that is established on the successful path before the recursive call and used as an addend after it. Its range is [0, S], where S is that aggregate occurrence's classifier slot cap in the actual call mode. The load checks used by the cap must hold on the same facts; the lowerer refuses an emitted slot count larger than the cap. This is stronger than assuming a bound from successful samples.

```prolog
ca(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, likes(X, _), C),
              ca(P, D0), D is D0 + C ).
```

With `max_answers(3)` on `likes/2` and recursion bound K=6, the conservative total envelope is `(K+1)*3 + 0 = 21`, within the exact integer grid. K+1 is a conservative count of contributing levels (not necessarily attained on a successful row). Multiple additive occurrences are summed by absolute bound: `C+C` costs 2S, not S. A count in a failed if-then-else condition cannot bound a variable rebound on the else path. Existing shape, output freshness, exclusivity, failure propagation and intermediate-overflow rules still apply. An error in the count must remain an error in evaluation order, even when the later recursive call would be incomplete or a later guard would fail. The carried state's grid remains checked as before. If the proof fails, keep the unrolled implementation and report the reason. Signed sums require independent lower and upper bounds, not just the proof count; this remains future work.

Use an existing scalar aggregate instead of building a list if the caller needs only that result. For example a count can be maintained over eligible proofs without writing their values. A sum can be streamed, but not arbitrarily reassociated if that would change which running intermediate overflows. A query asking whether a count exceeds zero cannot always stop on its first success: a later evaluated proof might raise an error under the aggregate contract. Allow short-circuiting only for a distinct operation with different semantics or when a suitable no-error property is established.

**Benefit:** more predicates fit the existing fixed-state and fixed-output contract. **Downside:** range analysis must be sound under masking, control flow and recursion. Conservative bounds may be too loose. A new analysis pass needs its own parity and overflow regressions.

### B. Improve fixed-width packing

Once a slot's correct stable position is known, write each live value directly to that position instead of comparing it against every output column. One thread per row can use a cursor for a sequential collector; alternatively, parallel prefix scans of existence bits can supply stable positions for a packing kernel. Chunk/tile large slot sets where appropriate. Keep M and the public dense tensor layout unchanged.

**Benefit:** can reduce the S × M packing work and IR size without forcing downstream callers to use ragged tensors. **Downside:** the current pure circuit lowerer does not have a general indexed write. Dedicated packing primitives or lower-level PTX paths add memory writes, guards, scratch space and possibly another launch. Check unique in-range destinations, zeroed padding, no write on inactive lanes, and no successful output on terminal error. Atomic unordered append does not preserve Prolog answer order. Parallel work has to preserve the original first-error contract; if operations are speculatively evaluated, later violations must be ignored where the original execution stopped.

### C. Permit bounded lists as intermediate values and structured templates

Keep the physical representation fixed (length plus padded values), but let recognized downstream operations consume it inside the lowered row: e.g. `length/2`, a bounded indexed element read, membership, count, or a second typed fold. A bounded fixed-arity template such as `pair(Node, Distance)` could become two parallel element arrays under a shared length. This is a typed column representation, not arbitrary Prolog terms.

**Benefit:** makes collection and relational filtering composable without a host round trip. Useful for selecting rule IDs, distances, or multiple fields consumed by a later scorer. **Downside:** all consumers need length masks, range and type checks; membership enumeration can multiply proof slots again. Alias/unification and nested variable lists are much harder than known read-only scalar field access. Avoid claiming `bagof/3`/ `setof/3` support: free-variable grouping, ordering/deduplication, and empty-domain behavior require separate semantics. Mode and shape analysis become richer. Prefer explicit bounded typed operations before general term allocation.

### D. Variable-width/ragged outputs

Return offsets and one contiguous packed buffer (often called CSR-style, after compressed sparse row storage). For R rows, offsets of length R+1 delimit each list; the next array has A element cells. For row lengths 0, 3, 1, offsets are 0, 0, 3, 4. Values for each row are in their original order.

Two implementations worth comparing:

- **Count, scan, then fill:** enumerate once to obtain per-row counts and status, scan the counts into offsets, then enumerate again to write the values. This repeats evaluation; immutable facts and deterministic behavior are essential. The count stage must evaluate all relevant template checks and preserve error order, not merely count successful goals.
- **Buffer then compact:** enumerate once into dense or tiled scratch storage, scan counts and pack. This avoids duplicate search but pays scratch memory and may not help peak allocation if S or M is large.

**Benefit:** memory can follow actual answer count when lists are highly skewed or sparse; downstream variable-length consumers can work directly with offsets. **Downside:** a new ABI (application binary/interface contract) and consumer code; offsets need a wide index type and overflow checks for the batch sum. Device prefix scans can be asynchronous, but sizing an exactly allocated host-visible tensor can require readback or a second launch. Preallocated device arenas avoid that synchronization at the price of a capacity and explicit exhaustion status. Ragged storage does not make candidate enumeration cheap or unbounded computation safe. It may also be inconvenient for dense neural-network batch operators. There is no need to abandon dense output if small list maxima dominate real workloads.

### E. Enumerate proofs with loops or resumable continuations

Rather than emit every possible proof, maintain an explicit search cursor and iterate. A simple table enumerator can carry a fact index, output count and collector state; nested joins require more than one cursor. Recursive/nondeterministic goals may need a stack of suspended calls, variable bindings and a trail (the record needed to restore bindings on backtracking).

Options:

- Specialized bounded iterators for common shapes (table scans, nested bounded loops, deterministic walks).
- Host-scheduled continuation passes with bounded work per launch; unfinished rows may be compacted between passes.
- A per-row in-kernel interpreter or loop with a trip cap and explicit carried state. This keeps data resident but consecutive proof generation is often serial within a row, and a warp pays for its slow lanes.
- A general resumable WAM circuit or WAM execution tier following the companion [method policy #4561](https://github.com/s243a/UnifyWeaver/pull/4561).

**Benefit:** kernel size need not scale linearly with all proof slots, which can reduce JIT latency and permit much deeper or larger relations. Work may follow actual search rather than full masks. **Downside:** additional state storage, repeated launch/traffic if host scheduled, divergence and possible register spilling if in-kernel, difficult exact failure/status handling, and more complex compiler and simulator. General WAM support is much more than adding a branch instruction: it must preserve clause order, choice points, bindings, trail, errors and budgets. #4551 loops a complete pass using its existing small state; it does not establish that arbitrary proof enumeration can already suspend.

Chunking may be worthwhile even with bounded global output memory. A chunk is provisional until enumeration completes and error status is known. A consumer that acts on irrevocable partial data needs an explicitly different contract, such as first K answers or an iterator with a final completion/error notification. Resume state must ensure neither dropped nor duplicated proofs.

### F. Multiple execution tiers, scheduling and CPU fallback

Use specialized dense kernels for common small workloads; consider packed outputs or specialized iterators for large proven bounds; use a separately checked host method for rows that run out of search budget. A future WAM tier can provide a more general execution path when its resource contracts and row runner exist.

**Benefit:** the compiler need not force every possible query through one architecture. Most rows may finish quickly on device; expensive tails can use an alternative. **Downside:** host fallback introduces a synchronization, transfer, CPU work, and perhaps recomputation. Inference limits bound solver steps, not whole fallback wall time. Avoid pulling all rows back if only a few are incomplete. The checked and no-sync APIs have different promises. A fixed M cannot be repaired just by lifting recursion bounds: over-width is still incomplete unless the caller deliberately chooses a larger output contract.

**Implemented in merged #4562:** host recovery packs a successful list in actual head-column order as length + values + zero padding, including scalar/list/scalar outputs. The device and host share the checked facts, input ID domain, exact-mode rules, proof order and width cap; differing lowered list layouts are refused. Removing the recursion bound at the host tier does not remove the list width bound. The final GPU receipt includes node 4 returning `[4,3,2,1]` at cap 4 and remaining `incomplete` at cap 3, and scalar/list/scalar hand-off. The checked host path has a different synchronization contract from the device-only call. Later consider separating incomplete reasons (search budget, unresolved latch, width, capacity) to avoid futile fallback and distinguish retryable exhaustion from terminal inability to fit. Don't equate a truncated list or incomplete row with failure or absence of evidence.

Warp/block scheduling is a further independent dimension: bucket or compact rows by estimated or observed work, rather than forcing short and long searches together. This might improve occupancy but incurs sorting/compaction and changes the order of physical execution, so maintain logical row indices and ordered proof positions. Stable per-row order is essential even if independent rows finish in any order. Benchmark before adding scheduler complexity.

## 6. Choosing the right path

| Observation | First experiment | Avoid |
|---|---|---|
| Planner refuses a bounded aggregate-derived step | Prove and carry the checked range | Unchecked accumulator bounds |
| Need only count/a reduction | Scalar aggregate or proven fusion | Allocating list columns unnecessarily |
| High S × M packing cost, output shape useful | Stable dense packing primitive | Unordered append |
| Small A relative to R × M; padding dominates | Ragged count-scan-fill vs buffer-compact | Mandatory host sync for each row |
| Large S, code/JIT cost dominant | Specialized proof iterator, continuation | Assuming ragged storage fixes search |
| Irregular nested logic, few difficult rows | Checked alternate method with explicit caps | Full GPU interpreter for all rows by default |
| Long-tail divergence | Compare work bucketing, chunking, device scheduling | Claiming scheduling wins from IR counts alone |

## 7. Proposed staged work and acceptance criteria

1. **Current contract and shared head (merged #4562; one additional regression in #4571).** Retain the existing fixed collector as the reference. Require exact-head CI, simulator/SWI parity and combined-head CUDA receipt for changes. #4562's integrated checks cover device success, depth-incomplete recovery on SWI, a host cap that remains incomplete, and mixed scalar/list/scalar head order. Merged #4571 adds the separate over-cap regression: `ups/2` with depth 2, cap 4, facts 4→3→2→1 plus 7→4; row 1 returns length 1 + value 1 and zero padding; row 4 recovers length 4 + values 4,3,2,1; row 7 needs five answers and must remain incomplete on device and host. Pin method attribution and head-column order.
2. **Checked range inference for count-as-addend (merged #4571).** Compare resumed passes, in-kernel mode, fully unrolled and the oracle. The implementation pins zero and maximum count on successful paths, two distinct caps, repeated addends, a conservative envelope exactly at 2^24 and one past it, separate actual overflow and inactive overflow cases, an error in the counted goal before a failed guard or exhausted recursion, failed-condition rollback, over-cap load refusal, and planner/lowerer mismatch. Unproven sites still unroll and explain why. Check 24 is added to the GPU suite and passed in the [exact-head GTX receipt](https://github.com/s243a/UnifyWeaver/pull/4571#issuecomment-7971357270) (24/24 overall). The [exact-head CI](https://github.com/s243a/UnifyWeaver/actions/runs/51192406959) passed 16/16 before merge to `170d09c`.
3. **Collect real workload traces.** Measure R, S, M, A and their skew; vary them independently. Include empty, sparse, dense, repeated and high-multiplicity proof sets. Record classifier slot bounds vs live counts, generated IR ops, emitted instructions, cold compile time and peak host RAM, warmed GPU kernel and end-to-end timings, scratch/output bytes, launch counts, transfers and synchronization. Measure on the same inputs/revision and toolchain with warmups and repeated rotated trials.
4. **Stable fixed packing prototype, then representation comparison if needed.** (The prototype is [§10.7](PTX_PREDICATE_BODIES.md): guarded stores at each proof's stable position inside the same row launch, `list_pack(store)`; the select form stays as the baseline. Measured on one GPU: storing is the default, with two workloads at large batches where the select form is still faster.) Verify every ordered output including duplicate witnesses and real zero, length, padding and status against current/SWI results. Test M=0, M, M+1, error after exceeding M, empty list with scalar beside it and several clauses contributing a list. Benchmark against the current lowering, separating proof evaluation from packing. If output bandwidth/space dominates, compare both ragged implementations and explicit arena-cap exhaustion. Preserve CUDA device residency; measure any host allocation/readback separately.
5. **Typed list consumers and structured values.** (The first part is [§10.8](PTX_PREDICATE_BODIES.md): `length/2`, `nth0/3` and `nth1/3` on a list built in the same clause, with CPU parity and its GPU checks passing. The second is [§10.9](PTX_PREDICATE_BODIES.md): templates that are flat terms, and `foldl/4`, with CPU parity and its GPU checks passing. The third is [§10.10](PTX_PREDICATE_BODIES.md): `member/2` for every item or the first that fits, and `memberchk/2`, with CPU parity and its GPU checks passing. The first fact or clause that fits needs no list: [§10.11](PTX_PREDICATE_BODIES.md), with CPU parity. Lists between predicates are [§10.12](PTX_PREDICATE_BODIES.md), and one that a recursion hands on [§10.13](PTX_PREDICATE_BODIES.md), with CPU parity.) Start with a read-only length and indexed read, then a fixed-field template and one bounded fold. Pin out-of-range, invalid list, padding, correct head modes and nested use. Avoid a full mutable term heap unless a concrete use case warrants it.
6. **Resumable enumeration only where proof search dominates.** Start with table scans and small bounded nested loops. Compare uninterrupted enumeration to arbitrarily split chunks under the same budget; include zero progress, resume at last answer, error between chunks, repeated calls, mixed-length rows, duplicate values and stack/trail cases. Add nested recursion once state and invariants are established.
7. **Broader method tier.** Introduce more general WAM execution and scheduling after a real workload demonstrates that specialized paths plus checked host recovery are inadequate. Keep ordinary bounded predicates on the simpler route. Measure host setup, solver time and device transfers separately (a batched host request may still reload facts per row).

The goal is not to declare one representation or engine universally best. It is to make the tradeoffs explicit, preserve the logical contract and select the cheapest verified method for the workload. In particular, a dynamic output buffer, a dynamic proof search and a dynamic execution schedule solve different problems.

## References

- [#4562, fixed-width findall and looped aggregates](https://github.com/s243a/UnifyWeaver/pull/4562), [design §§10.1–10.6](PTX_PREDICATE_BODIES.md), [classifier](../../src/unifyweaver/targets/ptx_body_shape.pl), [lowerer](../../src/unifyweaver/targets/ptx_row_lower.pl), [oracle](../../src/unifyweaver/targets/ptx_row_oracle.pl) and [Python row interface](../../src/unifyweaver/targets/wam_circuit_py/ptx_rows.py).
- [#4551, in-kernel pass loop](https://github.com/s243a/UnifyWeaver/pull/4551), [§11](PTX_PREDICATE_BODIES.md).
- [#4541, IR size budget](https://github.com/s243a/UnifyWeaver/pull/4541), [#4561, checked method policy](https://github.com/s243a/UnifyWeaver/pull/4561).
- [Combined-head GPU correctness receipt for #4562](https://github.com/s243a/UnifyWeaver/pull/4562#issuecomment-7963168745), [GPU check script](../../examples/ptx_rows/gpu_check.py).
- [#4571, merged checked count-addend range extension](https://github.com/s243a/UnifyWeaver/pull/4571) (merged at `170d09c`), [proof and compilation overview](PROOFS_IN_COMPILATION.md).
