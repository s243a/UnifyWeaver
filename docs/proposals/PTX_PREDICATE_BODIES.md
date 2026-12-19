# Lowering general predicate bodies to the GPU

**Status:** design note for review (dot). Docs only; nothing here changes
code. Every item is marked **exists** (on `main`) or **proposed**.

It follows on from the PTX tree-distance work, which left one item open:
`tree_distance/3` is the only predicate with a PTX op. This note asks which
other predicate bodies can lower, to what, and what must fall back.

Related:
[PTX_PREDICATES_PROPOSAL.md](PTX_PREDICATES_PROPOSAL.md) (#4495),
[PTX_PREDICATES_METHODS_ADDENDUM.md](PTX_PREDICATES_METHODS_ADDENDUM.md)
(#4499),
[GRAPH_DISTANCE_PREDICATES.md](GRAPH_DISTANCE_PREDICATES.md) (#4505),
[WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md),
[WAM_LOWERING_TAXONOMY_AND_MATRIX.md](WAM_LOWERING_TAXONOMY_AND_MATRIX.md),
and the lowering note in `prototypes/embedding_student_sweep/README.md`
("Lowering: what to build, and the array operations in use").

Marks, as in the addendum: **[John]** for John's ideas, **[dot]** for dot's
review notes, **Open:** for open questions.

## 0. What exists today

- **One PTX predicate.** `src/unifyweaver/targets/ptx_predicate.pl` accepts
  only `tree_distance/3` (`supported/1`). Its op has three lowerings, all
  merged: the Python builder (#4498), the ancestry module's
  `anc_lower_rows(tree_dist(_), ...)` run through `emit_row_ptx` (#4498),
  and the hand-written binary-search kernel (#4504). The JAX FFI shim
  (#4503) runs the same row kernels inside `jax.jit`.
- **The row kernel contract** (`ptx_codegen.py`, `emit_row_ptx`): one thread
  per input row, read-only shared tables, outputs plus a per-row status
  (`ROW_OK`, `ROW_FAIL`, `ROW_INCOMPLETE`, `ROW_CHECK_FAILED`), on the
  caller's memory and stream. It refuses table writes (`slot_assign`).
- **Circuit IR primitives** (`wam_circuit_ir.pl`): `affine` (constant
  weights), `reglu` (`relu(G)·V`, a product of two wires), `boolean` (`eq`,
  `neq`, `lt`, `le`, `gt`, `ge`, `and`, `or`, `not`), `index_read`,
  `param`, `slot_assign`, `select`, and the `unroll` macro. Exact mode:
  integers within ±2^24 in float32.
- **The WAM circuit** compiles deterministic single-clause code with calls,
  environments and compound terms (M2b, M2c). It rejects choice points
  (M2d) and `is/2`, comparisons, cut and other built-ins (M3+). Each WAM
  instruction is one circuit step.
- **The array tiers** in `prototypes/embedding_student_sweep/prolog/`, for
  JAX and PyTorch, not PTX:
  1. elementwise rules ending in `is` (`ew/2`);
  2. whole-array steps: gather, segment sum, reductions, top-k, softmax,
     matrix product (`array_steps.pl`);
  3. named kernels (`kernel/2`), now mostly replaced by two declared loop
     forms: `sweep_up/4`, `sweep_down/4` over tree levels, and `iterate/6`,
     a loop to convergence with a bound.

So there are two kinds of GPU program in the repository, and this note keeps
them apart:

- **Row ops:** a batch of independent queries, one answer per row, one
  thread per row (`tree_distance(A, B, D)` for a million pairs). This is
  what PTX predicates are.
- **Whole-array programs:** one computation over every node or item at once
  (a leaky solve, the student's scores). These are the array tiers.

## 1. What "lowerable" means

A predicate keeps the three parts of the addendum (§1 there, **[dot]**,
**[John]**): the definition (plain clauses, the reference), the argument
declarations, and the method policy. This note is about the definition:
which clause bodies the compiler can turn into a method without a
hand-written builder.

A body is lowerable to a row op when, for each row, it is:

1. **deterministic:** at most one answer, and no choice point survives the
   body (a row with no answer is `ROW_FAIL`, which is a valid result);
2. **bounded:** every loop, recursion and enumeration has a declared bound,
   and a row that would pass it reports `incomplete`, as `max_depth` does
   today;
3. **fixed in shape:** a fixed list of scalar inputs and outputs;
4. **exact:** integer arithmetic within the declared ranges (addendum §3.1),
   until a real-valued mode exists (proposal §9).

These are the proposal's §2 conditions, applied to a body goal by goal
instead of to a whole predicate.

## 2. Body shapes

Each shape below is a kind of goal or clause, the Circuit IR it maps to, and
its status. A body lowers when every goal in it has a shape; one goal
without a shape sends the predicate to a later tier (§4).

### S1. Fact lookups

```prolog
depth(17, 3).  depth(18, 4).  ...
... depth(X, D) ...
```

- **Functional facts keyed by a dense ID** (one answer per key) become a
  resident table and an `index_read`. This is the WAM taxonomy's T9
  (fact-table inline) and the addendum's §5 item 1. **Exists** for `parent`,
  `depth` and the padded path rows of `tree_distance`, built by hand;
  **proposed** as a general rule.
- **Keys** must be dense rows `1..N`, through the interning of addendum
  §3.2. An unknown key is a `bad` row, never a default value.
- **Membership tests** (`node(X)`) become a range check plus a one-column
  table, as the `bad` column does today.
- **Two-argument keys** (`edge_weight(U, V, W)`) become a dense 2-D table
  when it fits, or a sorted key column searched by bisection, the same
  search as the #4504 kernel. **Proposed.**
- **Facts with many answers per key** (`child(P, C)`) are not a lookup. They
  lower only inside an aggregate (S5) or as a padded row with a count,
  as `parent` chains became padded ancestor rows.

### S2. Arithmetic and comparisons

```prolog
D is DA + DB - 2 * (C - 1),
D =< K
```

- `+`, `-`, multiplication by a constant: `affine`. **Exists** as a
  primitive.
- Product of two variables: `reglu(X, Y) − reglu(−X, Y)`, an `affine`
  over two `reglu`s, with an exact-mode check on each product.
  **Proposed** (the identity is exact for integers; no lowering emits it
  yet).
- Comparisons: `boolean` with `lt`, `le`, `eq` and the rest. **Exists.**
- `min`, `max`, `abs`: a `boolean` and a `select`. **Proposed.**
- Integer division and `mod`: no primitive. **Refused** in the first slice
  (see Open questions).
- Float arithmetic (`**`, `exp`, `log`): not in exact mode. These bodies go
  to the elementwise array tier in JAX or PyTorch until a real-valued row
  mode exists.

The goal `X is E` needs the compiler to know which variables are bound; the
mode analysis of T10 supplies that, or a `:- mode/1` declaration.

### S3. Guards, if-then-else, exclusive clauses

```prolog
near(A, B, K, T) :-
    tree_distance(A, B, D),
    (   D =< K -> T = 1 ; T = 0 ).
```

- `( C -> T ; E )` with a lowerable, deterministic condition: compute the
  condition as a `boolean`, compute both branches, and `select` the outputs.
  Every table read in a branch is masked with `select(Active, Index, 0)`, as
  the M2a step circuit already does, so a branch that is not taken can't
  raise an out-of-range read. **Proposed** for row ops (the masking
  **exists** in the step circuit).
- `\+ G` with a lowerable `G`: `not` of `G`'s success flag. **Proposed.**
- **Several clauses whose heads or first guards exclude each other** become
  one `->` chain (T5) and then the above. The compiler must prove the
  exclusion (distinct first-argument constants, or complementary guards
  such as `X < 0` / `X >= 0`). Clauses it can't prove exclusive need
  choice points, so they fall back (§4). **Proposed.**
- Cut is accepted only where it is the cut of an if-then-else or a
  `once/1`. Any other cut falls back.

### S4. Bounded recursion over trees and paths

```prolog
depth_of(X, 0) :- root(X).
depth_of(X, D) :- parent(X, P), depth_of(P, D0), D is D0 + 1.
```

Three ways to lower a recursion, in the order the compiler should try them:

1. **A named method that knows the pattern.** `tree_distance/3` has three.
   They win because they use facts a generic lowering doesn't see: on a
   root-first padded row an ancestor's depth fixes its column, so "shared
   ancestors" is a column-by-column compare, `O(d)`, not a set intersection,
   `O(d²)` (§5). This is T8 (native graph kernels). **Exists** for
   `tree_distance/3` only.
2. **Unroll to the declared bound.** A linear recursion (one recursive call,
   a measure that decreases each call, such as walking to the parent)
   becomes `unroll(K, Step, In, Out)` with `K` the bound and a done flag;
   a row still running at `K` reports `incomplete`. The addendum's
   `parent_walk` tier is this shape. **Proposed** (the `unroll` macro
   **exists**; nothing derives the step from clauses yet).
3. **Materialize, then look up.** When the recursion's answer depends on one
   node only (`depth_of/2`), compute it once for every node, by a host walk
   or a level sweep (`sweep_down/4`), and store it as an S1 table. That is
   what #4498 did with depths and ancestor rows. **Proposed** as a rule the
   compiler applies; **exists** by hand.

Recursion with more than one recursive call per clause (over all children,
for example) is not a row shape. It is a whole-array program: a level sweep
in the array tiers, or materialized as in 3.

### S5. Aggregates

```prolog
shared(A, B, C) :- aggregate_all(count, (anc(A, X), anc(B, X)), C).
```

- **Over an enumeration bounded per row** (the ancestors of `A`, at most
  `max_depth + 1`): unroll the enumeration into a padded row, compute the
  inner goal as a `boolean` per slot, and reduce with an `affine` sum
  (`count`, `sum`) or a `select` chain (`max`, `min`). **Proposed**; the
  count-of-agreeing-columns in `tree_dist(table)` is one hand-made
  instance.
- **Over a whole table axis** (all folders, all edges): this is a
  reduction or segment sum in array tier 2, not a row op. **Exists** in the
  prototype (`reduce/3`, `segment_sum/3`).
- **Over an enumeration bounded only by the data** (all descendants of `F`):
  materialize per node (S4, way 3), then look up. **Proposed.**
- `findall/3`, `bagof/3` with list outputs: only with a declared maximum
  length, as a padded output plus a count column. Otherwise refused (the
  proposal's §9 lists variable-length outputs as open).

### S6. Calls to other lowerable predicates

`near/4` above calls `tree_distance/3`. A call to a predicate that has its
own row lowering is inlined as a sub-circuit, its tables added to the
caller's. A call to a predicate whose only methods are named kernels (like
`bsearch`) can't be inlined into a Circuit IR row; it runs as its own launch
before the caller, which reads its output column. **Proposed.**

## 3. How the shapes map to the existing tiers

| Shape | Row op (PTX, Circuit IR) | Whole-array tiers (JAX, PyTorch) |
|---|---|---|
| S1 fact lookup | `index_read` on a resident table | tier 2 gather |
| S2 integer arithmetic | `affine`, `reglu`, `boolean` | tier 1 elementwise |
| S2 float arithmetic | not yet (real-valued mode is open) | tier 1 elementwise |
| S3 guards, exclusive clauses | `boolean` + `select`, masked reads | tier 1 (`where`, TODO item 2) |
| S4 named pattern | hand kernel or named lowering | tier 3 / declared loops |
| S4 linear recursion | `unroll` to the bound, `incomplete` past it | `iterate/6` |
| S4 materialized | S1 table built once | `sweep_up/4`, `sweep_down/4` |
| S5 per-row aggregate | unrolled booleans + `affine` sum | tier 2 reduction |
| S5 table-axis aggregate | not a row op | tier 2 `reduce`, `segment_sum` |
| S6 calls | inlined sub-circuit, or a prior launch | rule calls in the spec |

The two columns can share one front end: the same shape classification,
with a different code generator behind it. That keeps the definition in one
place, which is the point of the addendum's §1.

## 4. Fallback and the method policy

The addendum's `methods/2` lists methods in order, and rows that end
`incomplete` move to the next tier. This note adds one generic method and
one last tier:

```prolog
methods(near/4, [
    lowered(rows),                                % compile the clauses (§2)
    wam([step_budget(10000), heap_size(4096), resumable]),
    host(swi)                                     % proposed, see Open questions
]).

methods(tree_distance/3, [
    ancestor_rows(dense, [max_memory_mb(1500)]),  % named methods first
    ancestor_rows(sparse, [max_depth(64)]),
    lowered(rows),                                % generic, from the definition
    parent_walk([max_iterations(64)]),
    wam([step_budget(10000), heap_size(4096), resumable])
]).
```

- **`lowered(rows)`** means: classify the definition's clauses (§2), and if
  every goal has a shape, build a Circuit IR row circuit and run it through
  `emit_row_ptx`. Named methods for the same predicate come first when they
  exist, for the reason in S4.
- **Classification is a compile-time report**, like the purity certificate:
  for each clause, its shape, or the first goal that has none and why
  (`nondeterministic(anc/2)`, `unbounded(descendant/2)`,
  `no_primitive(mod)`). A predicate with no lowerable method and no WAM
  method is refused when declared, not at run time.
- **What falls back to the WAM tier** (once its addendum §5 needs land):
  bodies that need choice points (overlapping clauses, enumeration that is
  not inside an aggregate), unification of compound terms built at run time,
  and rows that pass a lowered method's bound. Today the WAM circuit can't
  run any of these either (no choice points, no built-ins), so they reach the
  last tier.
- **What only the host can do:** `assert`/`retract`, I/O, `call/N` with a goal
  not known at compile time, integer division and `mod` (for now), unbounded
  lists, and anything the classification refused.
- **Status codes stay as they are:** `ok`, `fail`, `incomplete` (moves on),
  `check_failed` (reported, never moved on), `bad` (unknown ID, answered by
  the first tier), `disconnected` for the graph predicates (#4505). The
  addendum's `budget_out` and capacity statuses belong to the WAM tier.

## 5. Worked example: `tree_distance/3` from its definition

Taking the addendum's §2 definition through §2 shows what a generic
lowering would build, and why the named methods stay ahead of it.

| Goal | Shape | Lowering |
|---|---|---|
| `node(A), node(B)` | S1 membership | range check + table; `bad(1)` / `bad(2)` |
| `depth(A, DA)` = `aggregate_all(count, anc(A, _), K)` | S5, but `anc/2` is a recursion | materialize (S4, way 3): a `depth` table |
| `shared(A, B, C)` = `aggregate_all(count, (anc(A, X), anc(B, X)), C)` | S5 over a per-row bounded enumeration | generic: two padded ancestor rows, compare every pair of slots, `O(d²)` booleans; named: compare by column, `O(d)` |
| `D is DA + DB - 2 * (C - 1)` | S2 | one `affine` |

The generic result is correct but larger: at `max_depth` 64, about 4,200
slot comparisons per row against 65 for the column compare, and about 6 probe pairs for
`bsearch`. So for `tree_distance/3` the generic lowering is a parity check
on the named methods, not a replacement. For a new predicate with no named
method, it is the first thing that runs on the GPU at all.

The materialize step also needs a rule: `depth/2` depends on one node, so
the compiler stores it; `shared/3` depends on a pair, so it can't. **Open:**
whether the compiler should also notice that the ancestor rows, built for
`shared/3`, already contain `depth` (the position of the last non-zero
column), and skip the second table.

## 6. Proposed first slices

1. **Classifier only.** `ptx_body_shape/3` (name to settle) in Prolog: label
   each clause with its shapes or the reason it has none. Run it on the
   addendum's `tree_distance` definition, on `near/4`, and on a few
   predicates that must be refused (overlapping clauses, unbounded
   descendants, `mod`). No code generation. Tests compare the labels.
2. **S1 + S2 + S3 rows.** Lower fact lookups, integer arithmetic and
   exclusive guards to a Circuit IR row, through `emit_row_ptx`. First
   predicate: `near/4`, with `tree_distance/3` as an S6 prior launch. Parity
   against SWI on the existing test trees, unknown IDs included, on CPU
   through the PTX simulator and then on the GTX 1660 SUPER.
3. **S4 unrolling.** Derive the `parent_walk` tier from clauses instead of
   writing it, and check it against the addendum's definition.
4. **S5 per-row aggregates**, then the generic `tree_distance/3` as the
   parity check of §5.

Each slice extends `supported/1` in `ptx_predicate.pl` by classification,
not by name.

## 7. Open questions for dot

1. **Proving determinism.** Should the classifier infer clause exclusion
   (first-argument constants, complementary guards), or require a
   `:- det(P)` or mode declaration and check it against the definition?
2. **Integer division and `mod`.** Refuse them, lower division by a constant
   power of two only, or add a primitive (with its own exact-mode check)?
3. **The host tier.** A host fallback means reading status back, which
   breaks the op's no-sync claim. Is it acceptable only in the checked
   wrapper and between epochs, or should a predicate with rows the GPU tiers
   can't finish be refused instead?
4. **When to materialize.** Use the cost model
   (GPU_TREE_DISTANCE_COST_MODEL.md) to choose between a per-node table and
   per-row work, or always materialize what depends on one node?
5. **Calls (S6).** Inline every lowerable callee, or keep one launch per
   declared predicate so each keeps its own status column?
6. **Several answers per row.** Padded output with a count column, or keep
   rejecting them?
7. **One front end or two.** Should the row-op classifier and the array-tier
   reader (`array_steps.pl`) share the shape classification, as §3 suggests,
   or stay separate until the array code moves out of the prototype (its
   TODO item 10)?
8. **Naming.** Reuse the WAM taxonomy's labels (T2, T5, T8, T9, T11) for
   the shapes, or keep S1–S6 for the GPU only?
