# Lowering general predicate bodies to the GPU

**Status:** design note for review (dot). Docs only; nothing here changes
code. Every item is marked **exists** (on `main`) or **proposed**.

**Revision 2 (Dec 19):** folds in dot's review of the first draft
(b53005f): modes are declared and determinism is inferred and checked
against them; inactive branches mask their status too; `\+` and missing keys
have pinned meanings; the host fallback becomes a separate checked wrapper
outside the no-sync op; the generic `tree_distance` lowering moves to the
parity tests; §5's depth and padding are corrected; §7 records dot's answers.
The condition of an if-then-else keeps its own status (S3), from dot's
re-check of be646db.

**Slice 3 (Dec 20):** S4 way 2 exists: bounded linear recursion is
unrolled from the clauses, and the parent walk is derived (§6 item 3).

**Looped passes (Dec 20):** §8 runs a bounded recursion as a few shorter
passes that carry state, instead of one pass unrolled to the bound
**[John]**. **Exists** (#4532).

**Slice 4 (Dec 20):** S5 per-row aggregates exist (§10): `count`, `sum`,
`max`, `min` over an enumeration bounded per row, and the generic
`tree_distance/3` lowered from the addendum's clauses as a parity check
on the named methods (§5), kept out of the production method list.

**Slice 4 follow-up (Dec 21):** `findall/3` into a head output declared
with a maximum length (§10.4), and aggregates inside a looped recursion
site (§10.5). **Exists.**

**Lists read in the row (Dec 25):** `length/2`, `nth0/3` and `nth1/3` on a
list that a `findall/3` in the same clause built, a head output or not
(§10.8). **Exists**, on the CPU simulator and a GPU (check 27).

**Lists between predicates (Dec 26):** one helper builds a list and others are
given it (§10.12). **Exists**, on the CPU simulator and a GPU (check 31). A
recursion can be given one and hand it on (§10.13). **Exists**, on the CPU
simulator and a GPU (check 32).

**Written lists (Dec 27):** a list written in the program, `[1, X, 3]`, wherever
a built one can be read (§10.14). **Exists**, on the CPU simulator and a GPU
(check 33).

**Kernel size limit (Dec 20):** §9 lets a limit on ops choose the number
of passes, and weighs a loop inside the kernel **[John]**. The limit
**exists** (§9.6), with dot's review folded in; GPU checks 15 and 16
pass on the GTX 1660 SUPER (86a6b10). The in-kernel loop is
**proposed**.

**In-kernel loop (Dec 21):** §11: the pass kernel looped inside one
row-kernel launch, with the state in registers and the Circuit IR
unchanged. Designed with dot's review; **exists**, and its GPU checks
pass on the GTX 1660 SUPER (§11.9).

**Method policy (Dec 21):** §4's method list **exists** for predicates
classified from their clauses: `ptx_predicate/2` accepts them by
classification, not by name, and `ptx_predicate_plan/5` runs the list
(§4, "What exists"). The WAM tier is planned but not yet run.

**tree_distance/3 on the method list (Dec 22):** the named builder has a
method list too: its named kernel, built on the whole tree, answers the
rows within its bound and leaves the deeper rows `incomplete`; the parent
walk derived from its clauses (`tree_walk.pl`) takes those, and SWI the
rest (§4, "tree_distance/3 on the method list"). **Exists**, with CPU
parity; GPU checks in `examples/ptx_rows/gpu_check_tree_distance_methods.py`.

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

- **One PTX predicate with a named builder.**
  `src/unifyweaver/targets/ptx_predicate.pl` had accepted only
  `tree_distance/3`, by name (`supported/1`); since the method policy
  (§4, "What exists") it accepts any predicate by classifying its clauses,
  and `tree_distance/3` is the one with a named builder. Its op has three lowerings, all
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
  (a leaky solve, the student's scores). These are the array tiers. For PTX there
  is one: a tabled closure counted for every node
  ([PTX_CLOSURE_SWEEP_DESIGN.md](PTX_CLOSURE_SWEEP_DESIGN.md)).

## 1. What "lowerable" means

A predicate keeps the three parts of the addendum (§1 there, **[dot]**,
**[John]**): the definition (plain clauses, the reference), the argument
declarations, and the method policy. This note is about the definition:
which clause bodies the compiler can turn into a method without a
hand-written builder.

A body is lowerable to a row op when, for each row, it is:

1. **deterministic:** at most one answer for the declared mode, and no
   choice point survives the body (a row with no answer is `ROW_FAIL`,
   which is a valid result). The mode is declared; the compiler infers and
   checks *at most one answer* for that mode **[dot]**. A `det` declaration
   is an assertion the compiler checks, not a substitute for proving it.
   If the compiler can't establish exclusivity, it declines the row
   lowering;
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
- **An unknown ID is not a missing key** **[dot]**. `bad` is for an input ID
  outside the loaded data. A key pair of valid IDs with no fact (no
  `edge_weight(U, V, _)` between two valid nodes) is a logical `fail` of the
  lookup, and the body goes on as Prolog would (an else branch, `\+`, or
  `ROW_FAIL`).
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
  raise an out-of-range read. The branch's *status* is masked the same way
  **[dot]**: an `incomplete`, `bad` or failed exactness check raised inside a
  branch that is not taken must not reach the row's status. **Proposed** for
  row ops (the read masking **exists** in the step circuit).
- **The condition's own status** **[dot]**. The condition `C` has a status
  too, and it decides the branch: `ok` selects Then; a logical `fail`
  selects Else; `incomplete`, `bad` or a failed exactness check selects
  neither and is the row's status. Once `C` succeeds the choice is
  committed: if Then fails, the row fails and Else does not run, as with
  Prolog's `->`.
- **A variable that only one branch binds** can't be used after the
  if-then-else: `( X > 3 -> Z = 1 ; true ), Z = 2` is refused
  (`maybe_bound`) **[dot]**. A row has no wire for "bound here, free there".
  Until #4627 it was taken as free, so that row wrongly succeeded for
  `X = 5`. A branch that ends in `fail` doesn't count, since nothing follows
  it, and in the goal of an aggregate each branch goes on with its own
  bindings, so there it is accepted.
- `\+ G` with a lowerable `G` **[dot]**: a logical `fail` of `G` becomes
  success, and success becomes `fail`. Every other status of `G`
  (`incomplete`, `bad`, a failed exactness check) passes through unchanged:
  `\+` never turns an unfinished or invalid row into an answer.
  **Proposed.**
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
   `parent_walk` tier is this shape. **Exists** (slice 3, §6 item 3):
   `ptx_row_lower.pl` unrolls the clauses themselves, levels `0..K`, and a
   recursive call at level `K + 1` that runs makes the row `incomplete`.
   §8 runs it as looped passes of `L` levels each.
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
  (`count`, `sum`) or a `select` chain (`max`, `min`). Padding slots are
  masked out on *both* sides of a comparison **[dot]**: two padded rows
  agree on their zeros, and those must not count. **Exists** (slice 4,
  §10): each slot is one proof with its own existence wire, so a padded
  slot can neither count nor match another; the count-of-agreeing-columns
  in `tree_dist(table)` is the hand-made instance.
- **Over a whole table axis** (all folders, all edges): this is a
  reduction or segment sum in array tier 2, not a row op. **Exists** in the
  prototype (`reduce/3`, `segment_sum/3`).
- **Over an enumeration bounded only by the data** (all descendants of `F`):
  materialize per node (S4, way 3), then look up. **Proposed.**
- `findall/3`, `bagof/3` with list outputs: only with a declared maximum
  length, as a padded output plus a count column. Otherwise refused (the
  proposal's §9 lists variable-length outputs as open). **Exists** for
  `findall/3` into a head output (§10.4). A list that only the clause
  itself reads, with `length/2`, `nth0/3` or `nth1/3`, needs no maximum
  (§10.8). `bagof/3`, `setof/3` and
  `aggregate_all(bag | set, ...)` stay refused.

### S6. Calls to other lowerable predicates

`near/4` above calls `tree_distance/3`. A call to a small predicate that has
its own row lowering is inlined as a sub-circuit, its tables added to the
caller's. A call to a predicate whose method is a named kernel (like
`bsearch`) can't be inlined into a Circuit IR row; it runs as its own launch
on the same stream before the caller, which reads its output column and
its status **[dot]**. A row whose callee ended `incomplete`, `bad` or
`check_failed` keeps that status in the caller. **Proposed.** A list that a
helper builds or is given is §10.12, one that a recursion hands on §10.13, and
one written in the program §10.14.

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
    host(swi)                                     % the checked wrapper only (below)
]).

methods(tree_distance/3, [                     % unchanged from #4499
    ancestor_rows(dense, [max_memory_mb(1500)]),
    ancestor_rows(sparse, [max_depth(64)]),
    parent_walk([max_iterations(64)]),
    wam([step_budget(10000), heap_size(4096), resumable])
]).
```

For `tree_distance/3` the generic `lowered(rows)` is not in the production
list **[dot]**: it runs in the parity tests only (§5).

- **`lowered(rows)`** means: classify the definition's clauses (§2), and if
  every goal has a shape, build a Circuit IR row circuit and run it through
  `emit_row_ptx`. A predicate with named methods keeps them; the generic
  lowering is then a parity check, not a production tier (S4, §5).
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
- **The host tier is not part of the op** **[dot]**. The no-sync op returns
  its device status and nothing else. A separately named checked wrapper
  (`checked(op)`, or a name to settle) may synchronize, read the status, and
  retry in SWI only the rows still eligible: `incomplete` (or the WAM
  tier's `budget_out`). It never reruns a terminal result (`fail`, `bad`,
  `check_failed`, `disconnected`), and never moves a side effect to the
  host. `host(swi)` in a method list means that wrapper.
- **Status codes stay as they are:** `ok`, `fail`, `incomplete` (moves on),
  `check_failed` (reported, never moved on), `bad` (unknown ID, answered by
  the first tier), `disconnected` for the graph predicates (#4505). The
  addendum's `budget_out` and capacity statuses belong to the WAM tier.

### What exists (Dec 21)

- **Declaration.** `ptx_predicate/2` keeps the first slice's checks for a
  predicate with a named builder (`tree_distance/3`). Any other predicate
  is accepted without a name check; its declaration may give `inputs`,
  `outputs` (checked against the arity, and in the plan against the
  declared mode), `target`, `params(frozen)`, `gradient(stop)` and
  `methods(Ms)`. Modes, tables and bounds stay the program's own
  directives, so `tables(_)` and `bound(_)` are refused, as is an option
  it doesn't know. The default list is
  `[lowered(rows), host(swi)]`; `wam(Opts)` is planned only when listed,
  as a diagnostic tier, since it can't run yet **[dot]**. Each method appears once,
  `host(swi)` comes last, and a list with no GPU method is refused when
  declared.
- **The plan.** `ptx_predicate_plan(PI, Program, Facts, Options, Plan)`
  takes the program's `:- ptx_predicate(PI, Opts)` (or one made with
  `ptx_predicate/2`, or the default) and marks each method `available` or
  `skipped` with its reason, in the declared order:
  - `lowered(rows)` and `lowered(rows, Opts)` run `ptx_row_lower/5`. Where
    `Opts` and the plan's options make the same setting, such as the loop
    schedule, `Opts` holds. Each list is checked by itself first: an option
    the lowering does not read, a value it does not take, or one setting
    given two values is an error **[dot]**.
    Skipped when the classifier refuses, when a load check fails, and for
    a predicate with a named method, where it is a parity check only
    **[dot]**.
  - `wam(Opts)` compiles the clauses with `wam_circuit_target.pl`
    (`step_budget(N)` is its `max_steps`). It is skipped either way: with
    the compiler's reason, or, when it compiles, because no row op runs
    WAM circuits yet (the addendum's §5 items 3 and 5, resume and per-row
    state). **Open:** in practice the predicates that end `incomplete` are
    bounded recursions with arithmetic or several clauses, which the WAM
    circuit rejects (choice points, `builtin_call`), so this tier waits on
    the addendum's §5 items 1 and 2 before a runner would see any row.
  - `host(swi)` and `host(swi, [inference_limit(L)])` (default 10,000,000)
    are always available. A plan with no available GPU method is refused
    before anything runs: `ptx_no_gpu_method(PI, Skipped)`.
  `swipl scripts/ptx_rows.pl plan` writes the plan as JSON.
- **The host tier** is `ptx_row_oracle.pl` with `bounds(off)`: the same
  row contract (first answer, ID checks, exact-mode checks on every node),
  with `ptx_bound/2` lifted and the inference limit in its place. A row
  past the limit stays `incomplete`. So a row it finishes has the answer
  the row kernel gives with a larger bound, which is what the tests check.
- **The host's inputs** **[dot]**: the plan and the host must read the
  same program, facts and options (only the row lowering runs the load
  checks), and the host takes the device method's ID domain (its export's
  `ids`), since `lowered(rows, [ids(N)])` may be the only source; a
  different `ids` in the options is refused. The chain's target is the
  declaration's, for every kernel it builds.
- **List outputs on the host (Dec 22).** A host answer for a list output
  (`findall/3`, §10.4) is packed in the device method's list columns:
  its length, its elements, then zeros up to the declared maximum
  (`RowPredicate.flat_outputs`, the inverse of `head_values`). The host
  keeps `ptx_list_output/3`'s maximum, so a list longer than that stays
  `incomplete`, as on the device; lowered methods that declare different
  list columns are refused. `tests/test_ptx_method_policy.py` checks
  dot's `ups/2` (a findall over a recursion bounded at depth 2): the row
  at depth 3 is incomplete on the device, stays incomplete with
  `max_length(3)` (four ancestors) and is finished by the host with
  `max_length(4)`, on the simulator and in `MethodChainOp.checked`;
  `ups_tag/4` puts that list between two scalar outputs, so node 4's
  columns read `[14, 4, 4, 3, 2, 1, 24]` (head order) **[dot]**.
  `examples/ptx_rows/gpu_check_methods.py` check 5 runs both on CUDA.
- **The chain.** `wam_circuit_py/ptx_methods.py`: `MethodChain.run_cpu`
  runs the available methods in order on the PTX simulator, the row
  kernel with the checked wrapper's passes (§8.5); only `incomplete` rows
  move on, and every result names its `method`. `MethodChainOp(x)` is the
  device method's no-sync op alone; `MethodChainOp.checked(x)` adds the
  host tier for the rows it leaves `incomplete`, reading them back.
- **Tests.** `tests/test_ptx_method_policy.pl` (declarations and plans)
  and `tests/test_ptx_method_policy.py` (the chain on the bounded
  recursions of `test_ptx_rows.py` and the parent walk, unrolled, in
  looped passes and in the in-kernel loop (§11), against SWI with a larger bound and against the
  addendum's definition; no host; the inference limit; the PyTorch op on
  CPU tensors). CPU only: the host tier runs on the CPU by design, and
  the device method is the row op the GPU checks already cover.

### tree_distance/3 on the method list (Dec 22)

Until now `ptx_predicate_plan/5` refused the named builder, and the named
kernel refused a whole tree with a node deeper than its bound, so the rows
past the bound had nowhere to go. Now `tree_distance/3` has its own list,
in the addendum's spirit (named kernels first, then the parent walk, then
the host), with only methods that run today:

```prolog
:- ptx_predicate(tree_distance/3, [
       inputs([a-node, b-node]), outputs([dist-int]),
       tables([parent/2]), bound(max_depth(64)),
       methods([named(builder),       % #4498's kernel, to its bound (default list)
                parent_walk([]),      % tree_walk.pl, lowered from its clauses
                host(swi)])           % the checked wrapper only
   ]).
```

- **One input rule, at the chain** **[dot]**: the named op's. An ID that
  is an exact integer within ±2^24, as an int or an integral float, is
  that integer; anything else (a fraction, NaN, infinity, out of range) is
  the unknown ID 0. Rows are mapped once, before any tier
  (`ptx_named_methods.chain_id`, and `sanitize_ids` on tensors), so a
  shallow and a deep row of one float tensor take the same input, and the
  walk and the host see only integers.
- **The tree** is `root/1` and `parent/2` facts, as the addendum's
  definition and the walk read them (`parent(R, 0)` with no `root/1` fact
  is read as `root(R)`, as `tree_distance_decl.pl` writes it). It is
  checked as `ptx_tree/2` checks it (`valid_tree/0`) before anything is
  planned, and every tier uses the same ID domain, the node count `N`.
- **The bound** `K` is the declaration's `bound(max_depth(K))`, else the
  options' `max_depth(K)` (a different value from both is refused), else
  the program's `ptx_bound(anc/2, max_depth(K))`.
- **`named(builder)`** builds #4498's kernel on the whole tree
  (`build_kernel_source(..., deep=True)`): a node deeper than `K` gets a
  zero path row and a `deep` table entry, and a row whose two IDs are
  known and either is deep is `incomplete` with `dist` 0. An unknown ID
  still decides the row first (`bad`), as in the walk. With no deep node
  the kernel is exactly the one built without `deep` (the tests compare
  the PTX). `named(ancestry)` is accepted too: its chain is as wide as the
  tree, so it answers every row, and its tree is prepared with rows no
  wider than the tree's depth, however large `K` is **[dot]**. `named(bsearch)` is refused on the list
  for now (no CPU simulator, and its path rows are as wide as the bound).
  Skipped when the IDs are not numbered root first (node 1 the root, every
  parent an earlier node: what the named kernels read), or when a table
  offset would pass 2^24 (builder `N·(K + 1)`, ancestry `N·(depth + 1)`).
- **`parent_walk(Opts)`** lowers `walk_distance/3` from
  `src/unifyweaver/targets/ptx_tree_walk.pl` (the canonical walk;
  `examples/ptx_rows/tree_walk.pl` is a copy, kept equal by a test) with
  both of its bounds set to `max_depth(KW)`
  (default: the tree's depth, so it answers every row it gets) and, unless
  `Opts` or the plan's options give `loop(...)`, the in-kernel loop (§11)
  with 16 levels a trip, so the kernel does not grow with `KW`. Skipped
  when an available named method before it leaves it no row: the builder
  with no node deeper than `K`, or the ancestry chain.
- **`host(swi)`** is the same walk in SWI with its bounds lifted and the
  inference limit (default 10,000,000), the checked wrapper only, as for
  the other predicates. It reads the walk's text from the plan
  (`walk.program_text`), so a saved plan needs no file **[dot]**.
- **The chain** is `wam_circuit_py/ptx_named_methods.py`, beside
  `ptx_methods.py` for now: `NamedChain.run_cpu` on the simulator and
  SWI; `NamedChainOp(x)` is the first GPU method alone (the named kernel,
  no sync once warm), and `NamedChainOp.checked(x)` runs each later method
  on the rows still `incomplete`, reading them back. Only `incomplete` rows
  move on, and every result names its `method`.
- **Tests.** `tests/test_ptx_tree_distance_methods.py` (the deep kernel
  rows; the chain against the addendum's `tree_distance_row/3` on every
  row, with the walk unrolled, in host passes and in the in-kernel loop;
  without the host and past its inference limit; the input rule with the
  named kernel and with the walk first; ancestry with a bound of 10^9 on a
  tiny tree; the PyTorch op on CPU tensors, int and float) and `tests/test_ptx_method_policy.pl` (the plan's methods,
  skips and refusals).

## 5. Worked example: `tree_distance/3` from its definition

Taking the addendum's §2 definition through §2 shows what a generic
lowering would build, and why the named methods stay ahead of it.

| Goal | Shape | Lowering |
|---|---|---|
| `node(A), node(B)` | S1 membership | range check + table; `bad(1)` / `bad(2)` |
| `depth(A, DA)` = `aggregate_all(count, anc(A, _), K)`, `DA is K - 1` (root depth 0) | S5, but `anc/2` is a recursion | materialize (S4, way 3): a `depth` table |
| `shared(A, B, C)` = `aggregate_all(count, (anc(A, X), anc(B, X)), C)` | S5 over a per-row bounded enumeration | generic: two padded ancestor rows, compare every pair of slots with padding masked on both sides, `O(d²)` booleans; named: compare by column, `O(d)` |
| `D is DA + DB - 2 * (C - 1)` | S2 | one `affine` |

The generic result is correct but larger: at `max_depth` 64, about 4,200
slot comparisons per row against 65 for the column compare, and about 6 probe pairs for
`bsearch`. So for `tree_distance/3` the generic lowering is a parity check
on the named methods, kept in the tests and out of the production method
list **[dot]**. For a new predicate with no named method, it is the first
thing that runs on the GPU at all.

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
   descendants, `mod`). Modes are declared; determinism is inferred and
   checked for the declared mode **[dot]**. No code generation. Tests
   compare the labels.
   **Exists:** `src/unifyweaver/targets/ptx_body_shape.pl`
   (`ptx_body_shape/3`), tested by `tests/test_ptx_body_shape.pl`.
2. **S1 + S2 + S3 rows.** Lower fact lookups, integer arithmetic and
   exclusive guards to a Circuit IR row, through `emit_row_ptx`. First
   predicate: `near/4`, with `tree_distance/3` as an S6 prior launch. Parity
   against SWI on the existing test trees, unknown IDs included, on CPU
   through the PTX simulator and then on the GTX 1660 SUPER. The first
   parity suite pins the cases dot named **[dot]**: `\+` of a logical fail
   (succeeds) versus `\+` of `incomplete`, `bad` or an arithmetic error
   (passes the status through); a missing key between valid IDs (`fail`, not
   `bad`); a failing check inside a branch that is not taken (masked); and
   the four if-then-else cases **[dot]**: the condition succeeds (Then),
   fails (Else), ends unfinished or in error (neither; the status
   propagates), and succeeds with a Then that fails (the row fails; Else
   does not run).
   **Exists:** `src/unifyweaver/targets/ptx_row_lower.pl` (`ptx_row_lower/5`),
   with `ptx_fact_load.pl` running the classifier's load checks on the
   loaded facts first ([dot] on #4515) and `ptx_row_oracle.pl` as the SWI
   answer; `near/4` runs `tree_distance/3` as a prior launch. Tested by
   `tests/test_ptx_row_lower.pl` and `tests/test_ptx_rows.py` (simulator);
   GPU checks in `examples/ptx_rows/gpu_check.py`. See
   [examples/ptx_rows/README.md](../../examples/ptx_rows/README.md).
3. **S4 unrolling.** Derive the `parent_walk` tier from clauses instead of
   writing it, and check it against the addendum's definition.
   **Exists:** `ptx_row_lower.pl` unrolls a linear recursion with a
   declared bound (`:- ptx_bound(PI, max_depth(K))`): the first call of
   `PI` is level 0, a recursive call made at level `d` is level `d + 1`,
   levels `0..K` are compiled, and a recursive call at level `K + 1` that
   runs makes the row `incomplete`. `incomplete` travels with `bad`, so
   `\+` and an if-then-else condition pass it through, and a recursion in
   an untaken branch is masked **[dot]** (#4528's review: pinned with this
   first producer of `incomplete`). The oracle counts the same levels and
   commits each call to its first answer. The parent walk is
   [`examples/ptx_rows/tree_walk.pl`](../../examples/ptx_rows/tree_walk.pl)
   (`depth_of/2`, then lift the deeper node or step both), on `root/1` and
   `parent/2` only. Two declarations support it: `ids([2])` on `parent/2`
   (a column of IDs, checked in `1..N`, may be a key), and
   `:- ptx_tree(root/1, parent/2)`, the definition's `valid_tree/0` as a
   load check, with dense rows `1..N`. Tested in `tests/test_ptx_rows.py`
   (`WalkTest`, `IncompleteTest`) against SWI and against
   `tree_distance_row/3`: rows within the bound agree, rows with a node
   deeper than the bound are `incomplete`, and trees that fail
   `valid_tree/0` are refused when they load. The unrolled depth-64 walk is
   about 5,700 ops; the driver's JIT compiles it at level 1 in seconds (it
   takes minutes at the default), which `RowPredicateOp` does for kernels
   over 2,000 ops. **Open:** a loop lowering, so the kernel's size does
   not grow with the bound; §8's looped passes are the first step.
4. **S5 per-row aggregates**, then the generic `tree_distance/3` as the
   parity check of §5.
   **Exists:** §10.

Each slice extends what `ptx_predicate.pl` accepts by classification,
not by name: since the method policy (§4, "What exists"), any predicate
whose clauses lower.

## 7. Open questions, with dot's answers (Dec 19)

1. *Proving determinism.* Declare the mode; infer and check *at most one
   answer* for it. A `det` declaration is checked, not trusted; if
   exclusivity can't be established, decline the row lowering (§1).
2. *Integer division and `mod`.* Defer them in the first slice. Later,
   keep SWI's distinct `div`/`mod` and `//`/`rem` semantics, including
   negative operands and division by zero, rather than inheriting a PTX
   instruction's behaviour.
3. *The host tier.* Keep it out of the no-sync op. Return device status;
   a separately named checked wrapper may synchronize and retry eligible
   unfinished rows in SWI, never terminal results or side effects (§4).
4. *When to materialize.* Only for stable tables, when reuse justifies the
   build time and the memory.
5. *Calls.* Inline small callees; keep named kernels as separate launches
   on the same stream, and propagate their status (S6).
6. *Several answers per row.* Keep one answer per row in v1.
7. *One front end or two.* Share the mode, effects and shape analysis
   across backends; keep row scheduling and array scheduling separate.
8. *Naming.* S1–S6, with cross-references to the WAM taxonomy (T5, T8, T9,
   T10, T11 above), is clear enough.

Still open:

- How modes are spelled: reuse `:- mode/1` (T10), or an option in the
  declaration.
- The name of the checked wrapper, and whether it reports which rows SWI
  finished.
- Whether the compiler should notice that the ancestor rows already hold
  `depth` (§5) and skip the second table.

## 8. Looped passes for bounded recursion

**[John]** (Dec 20): slice 3 runs a recursion as one forward pass, unrolled
to all `K + 1` levels (about 5,700 ops for the depth-64 walk, which needs
JIT level 1). Instead, loop the forward pass: a fixed number of passes,
starting with two; check for unfinished work; and where a row is
unfinished, loop again up to a maximum number of passes (say 3).

### 8.1 What a pass is

A pass is one launch of a row kernel compiled with `L` levels per
recursion instead of `K + 1`. The kernel takes a **state** per row as
extra inputs and writes the next state as extra outputs; the op launches
it `P` times on the same stream, feeding each pass's state to the next.
The declared bound `K` keeps its meaning (§6 item 3): a recursive call at
level `K + 1` that runs makes the row `incomplete`, whatever the passes.

- **Option:** `ptx_row_lower(PI, Program, Facts, [loop(passes(P))], E)`,
  and in a method list `lowered(rows, [loop(passes(2))])`. The cap on
  passes is the checked wrapper's `max_passes`, not a lowering option.
  Without it, slice 3's full unrolling is unchanged.
- **Levels per pass:** `L = ceil((K + 1) / P)` by default, so one
  recursion always finishes inside the fixed passes. For `K = 64` and
  `P = 2` that is 33, not 32: the depth-64 walk calls levels `0..64`.
  `levels_per_pass(L)` overrides it.

### 8.2 Which recursions can be resumed

A pass that stops a recursion part-way must be able to hand on just a
few numbers. That holds when the recursive clause is a loop with an
accumulator in disguise. The classifier checks, for each bounded
recursion `p`:

1. **Linear and not nested:** one recursive call per clause (slice 3's
   check), and no other bounded recursion inside `p`'s clauses.
2. **Only additive work after the call.** Every goal after the
   recursive call is `Out is Out0 + E` (or `Out = Out0`), where `Out0` is
   an output of the call and `E` uses only variables bound before the
   call. Both current recursions have this form: `D is D0 + 1` in
   `depth_of/2` and `D is D0 + SA + SB` in `walk/5`. Each head output
   must come from the call's output in the same position **[dot]**: a
   pass combines outputs position by position, so a step that swaps two
   outputs (`A = Z, B = Y`) stays unrolled. The call's outputs and each
   destination after it must be fresh there **[dot]**, so those goals
   bind and never test: in `D = 2, f(P, Y), D is Y + 1` the last goal is
   a test, which a suspended call's 0 would fail.
3. **The total is statically bounded** **[dot]**: `E` and the base
   outputs are constants, or variables bound only to constants (`SA`,
   `SB` are 0 or 1), and `(K + 1) · max|E| + max|base| ≤ 2^24`. Then no
   partial sum, in either order, can leave the exact range, so the
   ±2^24 check never fires on these sums. A weaker rule is not enough:
   with non-negative `E` alone, the loop adds the outer frames' `E`s
   before a deeper call fails or passes `K`, sums SWI never computes, so
   a pass could report `check_failed` where SWI fails. For the walk,
   `max|E| = 2` and `K = 64` give 130. A later version could carry a
   deferred overflow and report it only if the recursion succeeds.
   `E` may also use an aggregate count, whose range is its slot cap
   (§10.5).
4. **A failed call fails the caller.** The recursive call is not in the
   condition of an if-then-else, not under `\+`, and comes after every
   guard the exclusivity proof used (S3), so if it fails, no other
   clause or branch can answer. Then failure deep in the loop is the
   call's failure, as in Prolog.

Anything else (a test on `Out0` after the call, a product, nested
recursion, a call in a condition) is refused with the reason, and the
predicate keeps slice 3's full unrolling or moves to the next tier.

### 8.3 The state

Each call site of a bounded recursion in the compiled body (the walk
has three: `depth_of(A, _)`, `depth_of(B, _)`, `walk(...)`) carries:

| Field | Meaning |
|---|---|
| `phase` | 0 not started, 1 suspended, 2 done |
| `level` | levels used so far (`0, L, 2L, ...`) |
| `args` | the inputs of the suspended recursive call |
| `acc` | the sum of `E` so far, one per additive output |
| `out` | the site's outputs, once done |

For the walk that is 18 floats per row. The kernel writes the state
outputs whatever the row's status (`emit_row_ptx` already does), and the
op zeroes only the head outputs of a row that is not `ok`.

### 8.4 How a pass is compiled

The pass kernel reuses slice 3's unrolling, with one change at the edge:

- A site's call starts from `args` when `phase = 1`, from the caller's
  values when `phase = 0`, and does not run when `phase = 2` (its
  outputs are read from `out`). It runs when every goal before it has
  succeeded, so a site waiting on another site's result (the walk waits
  for both depths) starts in the pass where those finish, possibly the
  same pass.
- The site is unrolled `L` levels. A recursive call at unrolled level `L`
  **suspends** instead of making the row `incomplete`: it writes its
  arguments to `args`, sets `phase = 1`, and *succeeds with outputs 0*.
  The additive goals after it then compute this pass's share of the sum,
  so `acc` gains exactly the `E`s of this pass's levels (8.2's rule 2 is
  what makes this right).
- A call at global level `level + d > K` makes the row `incomplete`, as
  today. This is a compare per level, since `level` is a run-time value.
  A call that is both at the pass boundary and past `K` is past the
  bound: `incomplete`, not resumable **[dot]**.
- A done site's output is `acc + ` this pass's result. Goals after a
  suspended site do not run (their run wire is masked), so they can't
  raise a check on partial values.
- The row's status for the pass: `incomplete` if a site is suspended or
  passed the bound. A second output, `resumable`, is 1 when every
  unfinished site is suspended and none passed the bound. No new status
  code (§4); `resumable` tells the two kinds of `incomplete` apart.

### 8.5 The op and the checked wrapper

- **No-sync op** (`RowPredicateOp(export, passes=P)`): runs `P` passes
  on the current stream, always, with no read-back. A row that finished
  early passes through the later passes unchanged. The first terminal
  status a row reaches (`fail`, `bad`, `check_failed`, or `incomplete`
  past the bound) is kept by a device-side `where`, so a later pass can't
  overwrite it. It returns `(outputs, bad, status)` as now, plus
  `resumable` and the state for a caller that wants to go on.
- **Checked wrapper** (§4, allowed to sync): after the `P` passes, reads
  `resumable`, gathers only those rows and their state, runs one more
  pass on them, scatters the results back, and repeats up to
  `max_passes` (default 3) in total. It never reruns a terminal row, and
  only rows whose inputs are exact, with no unknown ID and every prior
  launch fine, can be resumable **[dot]**. `max_passes` below `passes` is
  an error.
  Rows still unfinished after `max_passes` stay `incomplete`; §4's
  `host(swi)` step, where the method list has it, is unchanged.

**How many passes the walk needs.** The walk's three sites run in
sequence: a site runs only when every goal before it has succeeded, so
`depth_of(B, _)` starts once `depth_of(A, _)` is done, and the walk once
both are. With `L = 33`, a pair whose nodes are both at depth 32 or less
finishes in one pass. The worst valid pair takes four **[dot]**: two
depth-64 leaves whose common ancestor is the root. Pass 1 starts A;
pass 2 finishes A and starts B; pass 3 finishes B and starts the walk;
pass 4 finishes the walk. So with `max_passes = 3` that pair ends
`incomplete` with `resumable = 1`: the wrapper leaves it unfinished, as
**[John]**'s plan says, and a caller may run a fourth pass. The
single-pass kernel finishes every valid pair, at about twice the size
per launch. A later version could start independent sites (the two
depths) in the same pass, holding the later site's status until the
earlier one is done, which would bring the worst case to three.

### 8.6 Tests

- **Simulator parity:** with passes enough (the checked wrapper, max
  passes high), every row equals SWI and slice 3's single-pass kernel.
- **Fixed passes:** with `P = 2`, each row equals SWI or is `incomplete`
  with `resumable = 1`, and exactly the rows a depth model predicts are
  resumable. Every finished row, `ok` included, keeps its result in later
  passes **[dot]**. Rows deeper than `K` end `incomplete` with
  `resumable = 0`, as in SWI, once enough passes have run; with a short
  budget such a row can stop resumable before it reaches `K`, and the
  test pins that too **[dot]**.
- **Checked wrapper:** reruns only resumable rows (counted), never a
  terminal one, and leaves rows unfinished after `max_passes` as
  `incomplete`. dot's fixture: two depth-64 leaves under the root, which
  stay resumable after 3 passes and finish on the 4th.
- **Refusals:** each rule of 8.2 broken once.
- **GPU** (`gpu_check.py`): no sync in a warmed no-sync call, and parity
  with the simulator on a mixed batch. Measured against #4531's
  single-pass kernel on its level-1 JIT path **[dot]**: cold compile,
  warmed end-to-end time, the state traffic (72 bytes per row each way
  per pass for the walk), and the fraction of rows retried, by depth.

### 8.7 dot's answers (Dec 20, on cd195c9)

1. *`resumable` or a new status code?* A separate bit, on the opt-in
   path. It implies `incomplete`, and means only that work stopped at a
   pass boundary not yet known to be past `K`; the bound wins when both
   hold.
2. *Non-negative `E`?* Not enough: a pass can overflow on sums the full
   unrolling never computes. Require a static bound on the total (8.2
   rule 3); otherwise keep full unrolling.
3. *One kernel or one per site?* One fused kernel per pass on the
   current stream, done sites bypassed. Split by site only if the
   measurements (8.6) justify it.
4. *A real in-kernel loop?* Out of this slice.
5. *Pass count:* three passes don't finish every valid pair; the
   four-pass fixture is in 8.5 and 8.6.

### 8.8 What exists

- `ptx_row_lower.pl`: the option `loop(passes(P))` or
  `loop(levels_per_pass(L))` (`passes` / `levels_per_pass` in the JSON
  options). `site_plan/7` applies 8.2; a site it refuses is unrolled to
  its bound inside the pass kernel, with the reason in the export's
  `loop.sites`. The export adds `state_inputs`, `state_outputs` and
  `resumable`.
- `ptx_rows.py`: `RowPredicate.run_cpu(rows, passes=P)` on the simulator;
  `RowPredicateOp(export)(x)` runs the fixed passes with no read-back,
  `op.checked(x, max_passes=M)` is the checked wrapper, and `op.run(x)`
  also returns `resumable` and the state.
- Tests (`tests/test_ptx_rows.py`, `LoopTest`, `TorchLoopTest`): the walk
  against SWI and a pass model (8.5) for 1 to 8 passes at `K = 6` and 2
  and 6 passes at `K = 64`; finished rows keep their result; a short
  budget stops a too-deep row before it reaches `K`; the bound on the pass
  boundary; dot's fixture (4 passes); each rule of 8.2 broken once, still
  matching SWI unrolled (dot's swapped outputs and bound destination
  among them); a rule call with one variable as two outputs is refused,
  looped or not **[dot]**; the checked
  wrapper reruns only resumable rows, never an inexact one between them.
  The depth-64 walk's pass kernel is 3,345 ops (5,740 single pass).
- GPU checks 11 to 14 in `examples/ptx_rows/gpu_check.py`, with the
  measurements of 8.6.

### 8.9 Performance

**[John]** (Dec 20) asked for the performance costs of looping to be
written down, including the wait for the slowest row, and the case where
the passes run beside a model that loops anyway.

**Measured, clean** (main at ae13d40, GTX 1660 SUPER, WSL2, driver 591.74;
no other compute process on the GPU; John's PC session, #4542 comment of
Dec 20; `PTX_ROWS_GPU PASS 14/14` in four runs). Check 14's kernels at
20,000 walk rows, timed with the GPU clocks already up (median of 5):

| Mode | Time | Against one pass |
|---|---|---|
| Single pass (unrolled to `K + 1`, 5,740 ops) | 2.2 to 2.3 ms | 1.0× |
| 2 passes, no sync (3,345 ops a pass) | 2.8 to 2.9 ms | about 1.3× |
| Checked, `max_passes = 3` | 3.65 ms | about 1.6× |
| Checked, `max_passes = 4` | 4.0 ms | about 1.8× |

Rows still resumable after 2 passes, by the deeper node's depth: 0% at 32
or less, 48.3% at 33 to 48, 74.0% at 49 to 64; none after 3. So here the
pass kernel is smaller, and the fixed two-pass call took 0.6 to 0.7 ms
longer than one unrolled pass while leaving about 27% of the rows
unfinished (the three bands hold 9,270, 9,967 and 763 rows). That
compares the cost of a call, not the time to finish every row; the
comparable finished result is the checked call to 3 passes, about 1.6
times one pass **[dot]**. The two checked rows compare caps: since no row was resumable after
3 passes, the `max_passes = 4` run need not have launched a fourth
kernel **[dot]**. One machine, one batch, one tree.

The first figures, from the run on #4532 while training shared the GPU
(2.52, 3.39, 4.56 and 4.92 ms), rank the modes the same way. On an idle GPU
the printed check 14 read about 18 ms for whichever kernel it timed
first, because the clocks were still down after the CPU-only checks
before it; a probe at raised clocks gave the table above in either
order. Checks 14 and 16 now spin the GPU up for about 2 s of untimed
work before timing (the probe saw raised clocks after 2 s) **[dot]**, and check 14 times its four modes in
rotated order.

**Where the time goes.**

- *Per pass:* one launch, plus the state each row writes and reads back
  (72 bytes each way per pass for the walk).
- *Within a pass:* today's kernels are straight-line. Every row runs the
  same unrolled instructions under masks, so no row waits for another to
  take more trips **[dot]**.
- *Across passes:* both the no-sync op and the checked wrapper run the
  first `P` passes on the whole batch; a row that finished early passes
  through unchanged. Only the checked wrapper's retries work on fewer
  rows (the resumable ones, gathered), and each retry can sync to learn
  how many are pending, even when it finds none and launches nothing.
  Less work on fewer rows does not make latency fall in proportion
  **[dot]**. The no-sync op returns after exactly `P` passes, with any
  unfinished rows marked `resumable`; the checked wrapper runs the first
  `P`, then stops once no row is resumable or it reaches `max_passes`
  **[dot]**.
- *A loop inside the kernel* (weighed in §9) is where waiting on the
  slowest row comes in: the 32 rows of a warp would run until the row
  with the most passes to go finishes, and unfinished rows could no
  longer be picked out as the checked wrapper does. In exchange it drops
  the relaunch and the state round trip.

**Beside a model that loops anyway [John].** Looped transformers run the
same layers several times (often up to three), and recirculation
(Mozer et al., arXiv:2608.17981) adds a recurrence at inference time to
a frozen model; **[John]**: it uses two iterations. dot notes the paper
discusses two stacks for generation and a sequential prefill, and keeps
recirculation distinct from depth looping, so it motivates trying this
rather than promising two passes **[dot]**.

Taking one predicate pass per model iteration, with the row state
carried alongside the model's state, is a **scheduling budget**, not
cost hidden for free **[dot]**:

- A pass can overlap only model work that does not need its result yet,
  and only when the GPU has capacity to share.
- A separate stream permits overlap but does not guarantee it (see
  CUDA's guidance on streams and concurrency); fusing the pass into the
  model's kernel can save launch overhead without making dependent work
  run at the same time.
- A consumer that needs the result at once waits for it.
- If the model stops iterating first, the row keeps `incomplete` with
  `resumable = 1`, as it does now.

None of this is tested here.

## 9. A kernel size limit that picks the pass count

**[John]** (Dec 20): looping should come in when a constraint needs it,
such as a limit on the size of the block (a maximum number of gates), and
the CPU doing the looping is worth considering. **[John]**: there should
also be an option to loop inside the GPU.

The bound alone never needs looping: one pass unrolls each recursion all
the way to `max_depth(K)` (slice 3), and §8's host loop already is the CPU
doing the looping. What needs it is the kernel's size. The depth-64 walk
is 5,740 ops in one pass, and #4532's GPU check (b486966) took 26.83 s to
compile the 3,345-op pass kernel cold at the driver's default JIT level.
So the limit is on ops, and the compiler should pick the passes, not the
caller. 9.1 to 9.3 **exist** (9.6); 9.4 and 9.5 are **proposed**. The
performance costs of passes, such as waiting for the slowest row, are in
§8.9 (#4542).

### 9.1 The option

- `ptx_row_lower(PI, Program, Facts, [loop(max_ops(N))], E)`, JSON
  option `max_ops`, and in a method list
  `lowered(rows, [loop(max_ops(N))])`. An option the lowering does not
  read, such as `max_ops(N)` without `loop(...)`, is refused.
  An op is one Circuit IR op of the final `case.ops` (a gate), after CSE,
  the count `RowPredicateOp` already uses for its JIT choice. It budgets
  the generated row kernel only, not the named prior launches, which are
  kernels of their own **[dot]**. It is a reproducible IR budget, not a
  count of PTX instructions, a JIT time or a hardware limit: 2,000 below
  is an example, not a default or a promise of speed **[dot]**.
- It combines with nothing else in `loop(...)`: `max_ops` with `passes`
  or `levels_per_pass` is a domain error, since either fixes what the
  limit is meant to choose.
- `plan_work(W)` caps the planner's emission work on each candidate
  (9.2), a count of emission steps, not a time or memory limit
  **[dot]**; without `max_ops` it is an error.
- Without them, nothing changes: slice 3's single pass, or §8's fixed
  passes when `passes` or `levels_per_pass` is given.
- When the limit forces passes, the export is the in-kernel loop of §11
  by default, and `loop(host_passes)` keeps host passes (§11.10).

### 9.2 How the passes are chosen

1. **The single pass first** (slice 3, no state) **[dot]**. If it has
   at most `N` ops, it is the export: a kernel that already fits stays
   one pass, and nothing else is compiled. (b486966 measured 2.52 ms
   single pass against 3.39 ms for 2 passes at 20,000 rows, but on a busy
   GPU and with unfinished rows in the two-pass batch, so this is an
   observation, not the cost of finishing the same work **[dot]**.)
2. **Probe.** Otherwise compile the pass kernel at one level per pass
   (`levels_per_pass(1)`), with no op limit. It shows which sites §8.2
   resumes and their bounds, and its size is exported as `probe_ops`
   (not "smallest": size is not assumed monotone, and the single pass can
   be smaller than this stateful kernel **[dot]**). With no resumed site
   there is no pass candidate.
3. **Pass kernels**, fewest passes first, generated one at a time from
   the resumed sites' bounds only, so a bound the predicate never reaches
   makes no candidates **[dot]**. Each resumed bound `K_i` gets
   `L_i = ceil((K_i + 1) / P)`. The first candidate is `P = 2`; after
   `P`, the next is the first pass count at which some `L_i > 1` drops,
   `min ceil((K_i + 1) / (L_i - 1))` **[dot]**, so no two candidates have
   the same vector of levels: with bounds 64 and 11, `P = 11` and `P = 12`
   both give the first six levels but the second two and then one, so
   both are tried, and `P = 14` (as `P = 13`) is not. For the walk (both
   bounds 64) that is 15 candidates, ending at `L = 1`. The first that
   fits is the export.
4. **Stopping early.** On the final emission path ops only accumulate
   (CSE happens as they are emitted), so a candidate stops as soon as its
   kernel passes `N` ops: it is `too_large`, proved. The planner also
   counts its emission work, ops emitted plus CSE hits, and stops a
   candidate past `plan_work(W)` (default `20 N`): that one is `stopped`,
   size unknown. Scratch bodies the compiler builds and discards (the ID
   status fixpoint of a looped site) count towards the work but never
   towards the size, since their op count need not be the final body's
   **[dot]**.
5. **Refusals.** If nothing fits and nothing stopped,
   `kernel_too_large(max_ops(N), probe_ops(S), unresumed(Sites))`,
   naming any site §8.2 did not resume (it is unrolled to its bound in
   every pass kernel, so it can make the limit unreachable). If a
   candidate or the probe stopped, `kernel_size_unknown(max_ops(N),
   plan_work(W))` instead, because no candidate was proved to fit or not.
   Either way §4's policy moves on to the next method. A chosen export
   after a stopped candidate carries `complete: false`, since a stopped
   candidate with fewer passes might have fit.

The search compiles in Prolog only, and is cheap. Measured for the walk at
`K = 64` (cloud, SWI 9.0.4): the pass kernel's size falls by about 97 ops
per level, from 3,345 ops at `L = 33` to 241 at `L = 1`, and each full
compile takes 0.1 to 0.7 s; with the early stop, a whole search takes
under 1.5 s. Size is not assumed to fall with `L`: every candidate up to
the first that fits is compiled and counted.

| `P` | `L` | ops |
|---|---|---|
| 1 (single pass) | 65 | 5,740 |
| 2 | 33 | 3,345 |
| 3 | 22 | 2,278 |
| 4 | 17 | 1,793 |
| 6 | 11 | 1,211 |
| 9 | 8 | 920 |
| 65 | 1 | 241 |

So `max_ops(2000)` gives the walk 4 passes of 17 levels, and
`max_ops(1000)`, 9 passes of 8.

### 9.3 Export, wrapper and tests

- **Export:** a top-level `budget` record: `max_ops`, `plan_work`, the
  chosen kernel's `ops` and `passes`, `probe_ops` (null when the single
  pass fits), `complete`, `max_passes_needed`, and every candidate tried,
  with its `passes`, its levels per pass for each resumed bound (null
  for the single pass), its result (`fits`, `too_large`, `stopped`) and
  its ops when known. A single-pass result
  has `passes: 1` and no `loop` or state, as without the option.
- **Worst case:** sites run in sequence (§8.5), so a row can need more
  than `P` passes. `max_passes_needed` is the sum over the resumed sites
  of `ceil((K + 1) / L)` minus one per site after the first (a site starts
  in the pass its predecessor finishes): 4 for `P = 2` (dot's fixture), 7
  for 3, 10 for 4. It is a conservative bound, not a prediction for every
  row **[dot]**.
- **Checked wrapper:** for an export whose passes came from a limit,
  `checked()` defaults `max_passes` to `max(P, max_passes_needed)`
  **[dot]**. An explicit cap down to `P` is still allowed, and rows it
  cuts short end `incomplete` and `resumable`; below `P` is an error.
  Fixed-pass exports keep their default of 3.
- **Tests:** for limits around each table row, the chosen `P` is the
  smallest that fits and the kernel fits; a kernel that fits stays single
  pass with no state; parity with SWI through the checked wrapper at the
  chosen `P`; `max_passes_needed` against the pass model of §8.5 (no
  valid row takes more); the refusals (a limit below 241, an unresumed
  site, `max_ops` with `passes`).
- **GPU:** the size limit is about compile time, so check 16 measures
  the cold first-call latency by size with `CUDA_CACHE_DISABLE=1`
  (b486966's level 1 times were probably cache hits) at both JIT levels,
  plus warmed time, for the limits 2,000 and 1,000; check 15 is parity
  and no sync.

**Measured** (86a6b10, GTX 1660 SUPER, nothing else on the GPU; John's PC
session). Cold first-call latency with the cache off, which includes the
JIT compile and the first launch, not compile time alone **[dot]**:

| Kernel | Ops | Default JIT | JIT level 1 |
|---|---|---|---|
| Single pass | 5,740 | not run | 6.85 s |
| 2 passes | 3,345 | 19.69 s | 5.32 s |
| `max_ops(2000)`: 4 passes | 1,793 | 3.51 s | 1.64 s |
| `max_ops(1000)`: 9 passes | 920 | 0.33 s | 0.44 s |

No warmed speed conclusion yet **[dot]**: the first line timed in checks
14 and 16 read about 17 ms against 3.6 to 4.4 ms for the others (an order
effect), and by the pass model the fixed 4- and 9-pass calls leave about
36% of those 20,000 rows resumable. A speed claim would need completion
outside the timer, checked outputs against the single pass on the same
batch, and a rotated timing order. The order effect was the GPU's idle
clocks (8.9); checks 14 and 16 now spin the GPU up before timing.

### 9.4 Looping inside the kernel

§11 picks a shape for this; what follows is the first weighing.

**[John]**: an option to loop within the GPU. Today every kernel is
straight-line: `ptx_codegen` emits one exit branch and no back branch,
and the Circuit IR has no loop. An in-kernel loop would add one.

- **Shape:** the resumable recursions of §8.2 are already loops with an
  accumulator: the state of §8.3 (`phase`, `level`, `args`, `acc`) is the
  loop's carried values. A site compiles one level (or `L` levels) as a
  loop body, keeps that state in registers, and branches back while its
  row is suspended and `level ≤ K`. The `L = 1` pass kernel above, 241
  ops for the walk, is about the size of such a kernel, whatever `K`.
- **Option:** `loop(in_kernel)`. The first slice uses the declared
  bound `K` as the loop's only termination bound **[dot]**: a row stops
  when its recursion finishes or calls level `K + 1`, as today.
- **Later, if measurements ask for it:** a trip cap per launch,
  `in_kernel(T)`, after which a row still going ends `incomplete` and
  `resumable` and host passes resume it. It earns its place only if
  launch latency or a watchdog limit needs it, and resuming across capped
  launches brings back the state traffic **[dot]**. With it, `L` sets the
  code size, `T` the time per launch, and the host passes are where the
  host can check or fall back.

| | Unrolled single pass | Host passes (§8) | In-kernel loop |
|---|---|---|---|
| Kernel size | grows with `K` | grows with `K / P` | one body, any `K` |
| Work per row | every level runs, masked | every level of each pass runs | a warp stops when its deepest row is done |
| Memory traffic | none extra | state each way per pass (72 B per row for the walk) | none extra |
| Launches | 1 | `P` or more | 1 |
| Exists | yes | yes (#4532) | no: needs a loop in the IR |

What it costs:

- **The IR and both backends gain control flow.** The status rules
  (`ok + fail + bad + incomplete = R`) and the masking that keeps an
  untaken branch's exact-mode checks quiet assume every op runs once.
  A loop runs its body a varying number of times per row, so each trip
  needs its own `R` and the checks must hold on every trip. The CPU
  simulator, which works row by row, gains a branch; that part is small.
- **Divergence:** rows of one warp at different depths take different
  trip counts. The warp runs until its deepest row is done, which is no
  worse than the unrolled kernel, where every row computes every level.
- **Speed is unknown.** A loop has a compare and a branch per trip, and
  the compiler cannot schedule across trips as it can across unrolled
  levels. It saves the state traffic and the extra launches of host
  passes, and the levels a shallow warp would compute for nothing. Only a
  GPU run can say which wins. In 8.9 two host passes cost 0.6 to 0.7 ms
  more than one unrolled pass, but that run does not separate the state
  traffic, the launches and the rest **[dot]**.

### 9.5 When the model already loops

**[John]**: two settings already loop. A looped transformer runs its
block a few times, usually up to three (A8 of
[WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md)); a recirculation
transformer ([arXiv:2608.17981](https://arxiv.org/abs/2608.17981), Mozer
et al.) adds recurrence to an off-the-shelf model, two iterations in
John's use; §8.9 has dot's reading of the paper (two stacks for
generation, a sequential prefill, distinct from depth looping). When the
row op is called inside such a loop, the model's loop can carry the
predicate.

- **Host passes, threaded through the model's loop.** Run one pass per
  model iteration and carry the §8.3 state with the model's own carried
  state: a no-sync `op.step(x, state)` returning outputs, status,
  `resumable` and the next state. The passes then cost no loop of their
  own, and `P` is the model's iteration count, which is §8's
  `passes(P)`. A row not finished after the last iteration stays
  `incomplete`, which A8 reads as *unknown* (K3): answers firm up from
  one iteration to the next and never change once decided. The op has no
  gradient (`gradient(stop)`), so the carried state is detached, as in
  A8's truncated backpropagation.
- **The catch is the walk's sequential sites.** A row can need up to
  `max_passes_needed` passes (9.3), not `P`. With `P = 3` and `L = 22`
  that is 7, and any split (`L < 65`) leaves the deepest pairs at 4 or
  more, so in three iterations only the single pass finishes every
  valid pair; with two iterations, the same. Most rows finish sooner
  (b486966: no row of the mixed batch was still resumable after 3 passes
  at `L = 33`), so a model that can live with *unknown* for the deepest
  pairs can still thread passes. Starting independent sites in the same
  pass (§8.5) would cut the walk's worst case to 3 at `L = 33`.
- **The in-kernel loop fits these settings more simply.** Each call
  finishes inside the kernel, or stops at `K`, so the answer is there in
  the model's first iteration and the predicate adds no iterations to
  the model's loop. Its cost is time: a call takes as long as its warp's
  deepest row (§8.9 has the costs). A later trip cap (9.4) would bound
  that per call, and a row cut off by the cap would resume in the model's
  next iteration through the threaded state, which combines both.
- **Inside a model loop, only no-sync forms fit.** The fixed passes, the
  threaded step and the in-kernel loop launch without reading back, so
  they can sit in a captured CUDA graph or a compiled model step. The
  checked wrapper reads `resumable` back and cannot.

**Overlap is conditional** (as in §8.9): a predicate pass or loop can
overlap only model work that does not need its result yet, and only when
the GPU has capacity to share; a separate stream permits overlap but
does not guarantee it, and a consumer that needs the result at once
waits for it. So a model's own loop is a scheduling budget, not cost
hidden for free **[dot]**, and none of 9.5 is tested.

So for looped and recirculation transformers, the in-kernel loop is the
better fit when the model needs the answer in its first iteration, and
threaded host passes when kernel size or a bounded time per step matters
more and the deepest rows may stay unknown for a while. Threading passes
does not make a row that needs four passes finish in three iterations
**[dot]**.

**Order** (dot agreed, on b3dc2b5): the size limit first (9.1 to 9.3,
small, built on #4532), then the in-kernel loop as its own slice with its
own design review, since it changes the IR. With both, the limit could also choose
the in-kernel loop when it fits and no pass count does, or when the GPU
measurements say it is faster. 9.5 does not change that order **[dot]**. The threaded `op.step` stays a
separate slice: it needs a contract for who owns the state, for inputs
that stay fixed or change between iterations, and for terminal rows
**[dot]**.

### 9.6 What exists

- `ptx_row_lower.pl`, "A kernel size limit that picks the pass count":
  `budget_option/2`, `budget_compile/5` (single pass, probe, then
  `plan_scan` with `next_passes/3`), the early stops (`plan_tick/1`: the
  op count from the state the compiler threads, skipped inside
  `plan_scratch/1`, and a global work count), and `max_passes_needed/2`. `scripts/ptx_rows.pl` takes `max_ops` and
  `plan_work`.
- `ptx_rows.py`: `RowPredicate.budget` and `default_max_passes`;
  `RowPredicateOp.checked()` defaults to it.
- Tests: `BudgetTest` in `tests/test_ptx_rows.py` (the fewest passes that
  fit, at each kernel size boundary, against the fixed-pass kernels'
  sizes; the candidates with one and with two bounds, and a bound the
  predicate never reaches; single pass when it fits; `max_passes_needed`
  against the pass model and dot's fixture;
  parity with SWI at the bound; each refusal), `test_budget_checked_default`
  in `TorchLoopTest`, and six plunit tests in
  `tests/test_ptx_row_lower.pl`.
- GPU checks 15 and 16 in `examples/ptx_rows/gpu_check.py`.

## 10. Aggregates (slice 4)

`aggregate_all(count | sum(E) | max(E) | min(E), G, R)` inside a row,
where the classifier has bounded `G`'s proofs per row (S5).

### 10.1 How it compiles

- **One slot per proof, in SWI's order.** `G` is compiled as an
  enumeration in continuation-passing style: each proof reaches the
  collector with its own existence wire (1 when this proof exists for the
  row) and its own bindings, in the depth-first order SWI uses. Inside
  `G` every proof counts, as the classifier counts them ([dot] on #4515):
  a rule call tries every clause (no first-answer chain), a bounded
  recursion enumerates its levels, and a table call with more than one
  fact per key value reads one slot per fact, in fact order (a present
  table and one table per other column for each slot). A conjunction
  runs its second goal once per proof of the first.
- **Padding on both sides [dot].** A slot that doesn't exist has
  existence 0, and every goal after it in its proof runs under that wire,
  so two missing slots never match and a missing ancestor never counts.
- **Errors end the aggregate,** as an exception ends SWI's
  `aggregate_all/3`. A wire "no error yet" is threaded through the
  enumeration in SWI's order; every step runs under its proof's wire and
  that one, and loses the step's errors; each proof reaches the
  collector, and each slot of a table scan starts, under it too, so a
  bare fact after an error can't count **[dot]**. So errors are
  exclusive, the first in SWI's order wins, and nothing after it runs or
  can raise a check (pinned both ways: a walk past its bound before, or after, a
  running sum past 2^24).
- **Deterministic inside `G`:** an if-then-else's condition, `\+`,
  `once/1`, arithmetic, comparisons and nested aggregates (first answer,
  as before). The branch an if-then-else takes is enumerated.
- **Results:** `count` is one sum of the existence wires; `sum(E)` is a
  chain of additions, one op each, so the exact-mode checks see SWI's
  running sums (a third 6,000,000 is `check_failed`); `max(E)` and
  `min(E)` are a select chain and fail when there is no proof, as SWI's
  do. The result unifies, as SWI's does **[dot]**: `R` is a variable or
  an integer, so `aggregate_all(count, true, 1+0)` is refused rather than
  evaluated. `max`/`min` take a variable template only, unbound when the
  aggregate starts: with no proof, SWI's `aggregate_all(min(W - 1), G, M)`
  gives `M = W - 1` unevaluated, and `aggregate_all(min(X), X < 0, R)`
  with `X = 7` gives `R = 7` **[dot]**.
- **Folded constants are checked [dot]:** a node whose inputs are all
  constants (`9000000 + 8000000`, or a running sum of unconditional
  proofs) is folded at compile time, out of the check's sight. Outside
  ±2^24 it now becomes an op that fails its check exactly when the goal
  runs, so `9000000 + 8000000 - 8000000` is `check_failed`, as in SWI,
  only on the rows that evaluate it. This also fixes slice 2's
  arithmetic, which had the same fold.
- **Refused:** a named method inside an aggregate (it is a separate
  launch, S6), `bag` and `set` (variable-length outputs, the classifier).
  An aggregate inside a looped recursion site was refused here; §10.5
  lowers it.

### 10.2 The generic `tree_distance/3`

The addendum's definition lowers from its clauses with only declarations
added: `ptx_tree(root/1, parent/2)`, `ids([2])` on `parent/2` (the
ancestors' IDs come from that column) and the bound on `anc/2`. Without
`ptx_named(tree_distance/3)`, `near/4` inlines it. It is a parity check,
not a production method **[dot]**: its size grows with the square of the
bound, as §5 predicted (`shared/3` compares every pair of ancestor
slots).

| Bound | Ops |
|---|---|
| 3 | 1,200 |
| 16 | 14,967 |
| 32 | 53,255 |
| 64 | 200,487 |

(The 7-node tree at 3; the two leaves at their depth otherwise. About
48 ops per pair of ancestor slots at 64, against 65 column compares for
`tree_dist(table)` and about 6 probe pairs for `bsearch`.)

On the GTX 1660 SUPER machine (WSL2, about 10 GB of RAM) the driver's JIT
compiled the bound-16 kernel in 19 s cold, but the bound-32 kernel needed
more than 6 GB of host RAM at JIT level 1 and was stopped, so the GPU
check stops at bound 16 **[dot]: 16 or 32 is enough**.

### 10.3 What exists

- `ptx_row_lower.pl`, section "Aggregates"; `ptx_row_oracle.pl` runs
  `aggregate_all/3` as SWI does (every proof inside it, each running sum
  checked).
- Tests (`tests/test_ptx_rows.py`, `AggregateTest`,
  `GenericTreeDistanceTest`; `tests/test_ptx_row_lower.pl`): the four
  operations with duplicate facts and empty enumerations, a bound result,
  joins padded on both sides, every proof of overlapping clauses counted,
  if-then-else, negation and a nested aggregate inside, errors in SWI's
  order, the slot tables; the generic `tree_distance/3` against SWI, the
  definition's `tree_distance_row/3` and the builder and ancestry
  kernels on the simulator (the 7-node tree, a 60-node random tree, the
  depth-16 leaves, rows past the bound `incomplete`), and `near/4` with
  and without its named method giving the same rows.
- GPU checks 17 to 19 in `examples/ptx_rows/gpu_check.py`: the
  aggregates, and the generic `tree_distance/3` (bounds 3 and 16, and a
  60-node tree of depth 11) against the three named lowerings (`bsearch`
  included, which has no simulator).

**Open:** the size of the generic pair comparison (a column compare
needs the materialized ancestor rows, §5's open question). `findall/3`
and aggregates inside a looped site: §10.4 and §10.5.

### 10.4 `findall/3` with a declared maximum length

```prolog
:- mode(liked_list(+, -)).
:- ptx_list_output(liked_list/2, 2, max_length(3)).
liked_list(X, L) :- findall(Y, likes(X, Y, _), L).
```

- **Where.** In a clause of the predicate being lowered, or of a helper that
  hands the list back to it (§10.12), with the list a head output declared by
  `:- ptx_list_output(PI, Pos, max_length(M))`. The list may occur only
  in the head, in the `findall/3` and as the list argument of a goal that
  reads it (§10.8 to §10.10) or an argument of a helper (§10.12): a row has no
  value for a list, so it can't be unified or compared. A `findall/3` list that is not in the head stays
  in the clause (§10.8). The template is a variable that
  the goal or an earlier goal binds, or an integer, or a flat term of
  those such as `Y-W` (§10.9). Anything else stays
  `variable_length_output(findall/3)`, the classifier's refusal.
- **How it compiles.** The goal is enumerated as an aggregate's is
  (§10.1): one slot per proof in SWI's order, padding masked on both
  sides, the first error ending it. Each slot's position is the number of
  proofs before it (a chain of additions of the existence wires), and the
  length is the last position. The value is stored at its position
  (§10.7). The first form (`list_pack(select)`, kept as a baseline) sums,
  for element `j`, `mask(position == j - 1, value)` over the slots: a
  missing slot's value is 0, so one term is live.
- **Too many answers.** More than `M` proofs, with no error in any of
  them, make the row `incomplete`, as a recursion past its bound does,
  and nothing is written past `M` **[dot]**: refusing at compile time
  whenever the classifier's slot count passes `M` would reject rows that
  fit, since that count is only an upper bound. `M` bounds the output's
  width, not the enumeration work **[dot]**: every proof of the goal is
  still enumerated (the classifier's bound limits that), and the count is
  compared with `M` only afterwards. So an error anywhere in the goal wins
  over the count, as it does in SWI's `findall/3`, which raises before it
  returns a list: with `M = 1`, two proofs and then an element past 2^24
  is `check_failed`, not `incomplete` (`late_err/2` in the tests). With
  `M = 0` any proof is `incomplete`.
- **One maximum per output** **[dot]**: two `ptx_list_output` directives
  for the same predicate and position with different maxima are refused
  when the program is read, so the classifier, the lowering and the
  oracle read the same one.
- **Kernel outputs.** The list is `1 + M` columns, `out_P_len` and
  `out_P_e1 .. out_P_eM` (0 past the length), in its head position among
  the other outputs. The export's `lists` names them;
  `RowPredicate.head_values` turns a row's columns back into head values,
  and `run_cpu` returns the list itself. Several clauses may each have a
  `findall/3` into the same output: the clause that succeeded gives it,
  column by column.
- **Oracle.** `ptx_row_oracle.pl` runs SWI's `findall/3` over every proof
  (inside it every rule call enumerates its clauses) and makes the row
  `incomplete` when the list is longer than `M`.

### 10.5 Aggregates inside a looped site

§10.1 refused any aggregate under a looped recursion site (§8). Now an
aggregate in a resumed site's clauses runs at its level like any other
deterministic goal, because site_plan (§8.2) keeps the cases that would
need more out of resumption:

- a recursive call of the site's own predicate inside the aggregate's
  goal (`recursive_call_under(aggregate_all/3)`): the enumeration counts
  its own levels and can't suspend at a pass boundary;
- another bounded recursion inside the aggregate (`nested_recursion`): the
  §8.2 rule 1 check now looks inside aggregate and `findall/3` goals;
- an aggregate's result as the addend after the call without a range
  (below): another aggregate operation (`addend_no_range(Op)`), or a
  `sum`, `max` or `min` whose template's range is unknown.

Each of these keeps slice 3's full unrolling inside the pass kernel, with
the reason in `loop.sites`, as before. What resumes is an aggregate whose
result is a guard or an input of the recursive call, before it: the
tests' `liked_walk/2` walks up while each node likes someone
(`aggregate_all(count, likes(X, _), C), C >= 1`), against SWI at one and
two levels per pass and at 2 passes, and resumable after a short budget;
and with the site looped inside one launch (§11, `in_kernel`).

**A count as the addend** (Dec 22, step 2 of the findall design-space
note, **[dot]** on the plan). `fa(P, D0), D is D0 + C` after
`aggregate_all(count, fans(X, _), C)` resumes when rule 3 holds with `C`
counted at its cap:

- **The range.** A successful count is in `0..N`, `N` the classifier's
  `aggregate(count, slots(N), _)` label for that very goal in the site
  predicate's recursive clause, classified in the call's mode (a table
  with `max_answers(3)` gives 3). It holds only under the load checks the
  classifier relied on, and those must be among the checks that passed on
  these facts (`count_cap_not_load_checked`). Each occurrence adds its
  own cap, so `D is D0 + C + C` counts `2N`; constants count by `|c|` as
  before. Then `(K + 1) · max|E| + max|base| ≤ 2^24` bounds every partial
  sum and the `acc` state in any order, as rule 3 needs. The state's grid
  stays ±2^24, with §11.3's back-edge checks unchanged.
- **The binding dominates the call** **[dot]**. The aggregate is the
  first goal mentioning `C` among the goals that have succeeded whenever
  the call runs: the clause's conjuncts before the call, those of the
  branch holding it, and the conditions of an if-then-else whose
  then-branch holds it. A condition whose else-branch holds the call has
  failed there, and its bindings are undone, so an else-branch never
  borrows its range (`count_not_on_path`): in
  `( aggregate_all(count, G, C), C > 5 -> ... ; C = 5000000, p(P, D0), D is D0 + C )`
  the constant is not bounded by the count. `C` must be fresh at the
  aggregate: not in the head, in `G` or in an earlier goal, by identity
  (`count_result_not_fresh`). A count under `\+` or inside another
  goal is off the path. A label that can't be matched is
  `count_range_unknown`.
- **Checked by the lowering** **[dot]**. The plan marks each counted
  occurrence with its cap in the site's clauses (now `'$agg_range'(agg(count, N, 1-1, 0-N), G)`),
  and the lowering refuses the predicate (`count_range_mismatch`) if that
  enumeration emits more than `N` slots before the reduction. Fewer is
  fine: `N` is a bound, not an answer count. The export's site lists the
  caps (`count_caps`).

**Sum, max and min as the addend** (Dec 23, findall design-space note
§5A, **[dot]** on the plan). `aggregate_all(sum(W), wts(X, W), S)` before
the call and `D is D0 + S` (or `- S`) after it resume under the same path
and freshness rules as the count, with these ranges:

- **The template.** For `sum`, an integer `c`, or a variable; for `max`
  and `min`, a variable only (an integer template is refused, as SWI's
  empty case differs). The variable occurs nowhere in the clause but in
  the aggregate (by identity), and its first mention among the top-level
  goals of the aggregate's goal is a fact table goal with it at column
  `j`, so every successful proof binds it from that table. Its range is
  the hull of 0 (padding, an empty table) and column `j` over every
  loaded fact, the snapshot the lowering builds its tables from. Anything
  else is `addend_template_range_unknown(Op)` or
  `aggregate_template_not_fresh`; an aggregate off the path is
  `aggregate_not_on_path` (`count_*` names stay for counts).
- **The result.** `sum`: `N` slots, as for the count (the classifier's
  label under checked load obligations), so `N · lo .. N · hi`; every
  running partial of the enumeration is in it too, and keeps its exact
  checks. `max`/`min`: `lo .. hi` (0 only a safe widening: with no proof
  they fail, and the clause fails before the call).
- **Signed, per occurrence** **[dot]**. Each addend term's interval,
  negated when its sign is negative, adds its positive part to `Ehi` and
  its negative part to `Elo`; the base outputs give `Blo .. Bhi`. The site
  resumes when `max(0, Bhi) + (K + 1) · Ehi ≤ 2^24` and
  `min(0, Blo) + (K + 1) · Elo ≥ -2^24`. That bounds every subset of the
  individual contributions, so no partial sum and no `acc` value leaves
  the grid in any order. The net addend is never formed first:
  `D is D0 + C - C` from 2^24 is 0 a level, but `D0 + C` fails first, so
  it unrolls (`total_not_bounded(16777237)`), as does the two-step
  `D1 is D0 + C, D is D1 - C`. It accepts everything the old
  `(K + 1) · max|E| + max|base|` bound did, plus a negative addend from a
  large base (`D is D0 - C` from 2^24). `total_not_bounded(T)` names the
  side that broke.
- **Checked by the lowering.** The plan marks each occurrence with its
  range (`'$agg_range'(agg(Op, N, TLo-THi, RLo-RHi), G)`). The lowering
  refuses the predicate when a `count` or `sum` emits more than `N` slots
  (`count_range_mismatch`), or when a slot of a `sum`, `max` or `min` has
  a value whose interval over the ops emitted (a table read: the table's
  range; `reglu`: relu of the gate times the value; `affine`: by sign;
  an op's 0/1 result: 0..1; anything else: the whole grid) leaves
  `TLo .. THi` (`agg_range_mismatch`). The export's site lists the counts'
  caps (`count_caps`, as before) and every aggregate addend's
  `addend_ranges` (`op`, `slots`, `template`, `range`).

A total past 2^24 still unrolls (`total_not_bounded(T)`), and the
unrolled kernel checks each sum as SWI evaluates it. The bound is
conservative: with `K = 6` a walk adds at most six counts, so `K + 1`
over-counts by one.

### 10.6 What exists (follow-up)

- `ptx_body_shape.pl`: `:- ptx_list_output/3`, the label
  `findall(max_length(M), slots(N), Labels)` (shape S5), and the
  refusals `findall_not_in_top_clause`, `findall_list_used(Pos)`,
  `findall_list_not_fresh`, `findall_template(T)`.
- `ptx_row_lower.pl`: `findall_list/13` and the list output columns;
  aggregates no longer refused inside a looped site.
- `ptx_row_oracle.pl`: `findall/3` with the declared maximum.
- `ptx_rows.py`: the export's `lists`, `RowPredicate.head_values`.
- Tests: `FindallTest` and `LoopAggregateTest` in
  `tests/test_ptx_rows.py`, classifier cases in
  `tests/test_ptx_body_shape.pl`; GPU checks 22 and 23 in
  `examples/ptx_rows/gpu_check.py` (23 with the host passes and the
  in-kernel loop, **[dot]** on f6bef91).
- A count as the addend (Dec 22): `count_addend/7` and `cap_label/7` in
  `ptx_row_lower.pl`'s site plan, the cap check in `aggregate_/14`;
  `CountAddendTest` in `tests/test_ptx_rows.py` (resumed against SWI and
  the unrolled kernel with host passes and in-kernel, the 2^24 boundary
  pair, an actual overflow with paths that fail or pass the bound before
  a sum, two counts with caps 1 and 3 after an unrelated one, an error
  inside the counted goal before a call that would fail or pass the
  bound, the reasons), `count_addend_cap`, `count_cap_mismatch_refused`
  and `count_cap_load_check` in `tests/test_ptx_row_lower.pl`, the
  over-cap `ups/2` row in `ListHandOffTest`; GPU check 24.

### 10.7 Stable list packing

Step 4 of the [findall design-space note](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md)
(§5B, §7). The workload traces
([benchmarks/ptx_findall_trace](../../benchmarks/ptx_findall_trace/README.md))
found that producing the list, not finding the proofs, is most of a wide
list kernel. The select form of §10.4 emits about `2·S·M` ops for `S`
slots and width `M`. The stored form emits about `2·S`, whatever `M` is.

- **The op.** As each proof reaches the collector, the lowering emits
  `list_store(list, at, value, when)`: when the proof exists, `value` goes
  to column `at` of the row's list, `at` being the number of proofs before
  it. The element columns are kernel outputs with no wire; the case's
  `decls.lists` names them. The op has an effect, so it is never shared
  with an equal one, and only a row kernel accepts it.
- **In PTX.** A guarded store into the row's own output columns. The guard
  is the proof's existence and `at < M`, tested on the `u32` index itself,
  so no store leaves the list whatever else the row computes. That
  conversion turns a negative number into 0, so a position the range
  analysis can't prove non-negative is also tested before it **[dot]**;
  the lowering's own counters are proved. The output layout is checked
  too: distinct columns, each list's side by side **[dot]**. There is no
  scratch buffer, no atomic and no second launch: a row is one thread, and
  its slots run in SWI's order.
- **Padding and rows with no answer.** Once the row's status is known, a
  short loop writes 0 from the length to column `M`, or over the whole
  list when the row is not `ok`. Every column is written once the kernel
  ends, so the output buffer may start uninitialized, and the zeroing is
  part of the same launch. The list columns of a row that is
  `incomplete`, `fail`, `check_failed` or bad are 0 in the kernel's raw
  output too.
- **Several clauses.** A clause can store a list and then fail, and a later
  clause succeed: **[dot]**'s case is `[7,8,9]`, a failing guard, then
  `[0]`, which must give `ok` and raw columns `1, 0, 0, 0, 0`. The clauses
  are a first-answer chain, so a clause runs only when every earlier one
  has failed. The clause that succeeds is therefore the last that stores,
  its stores cover the first `length` columns, and the zero fill covers the
  rest. No shape needs the select form for this. The classifier refuses
  clauses it can't prove exclusive, so the case can't be written as a
  predicate it accepts; the tests lower it with the classifier left out
  (`tests/ptx_row_lower_unchecked.pl`).
- **Errors and width.** Unchanged from §10.4. Every proof is still
  enumerated and every check still made, so an error after `M` answers is
  `check_failed` and more than `M` answers without one is `incomplete`.
- **Loops.** A pass (§8) or a trip of the in-kernel loop (§11) stores its
  list again from the start, and the pass that decides the row is the last
  one, so the same argument holds. It is an invariant of the lowering
  **[dot]**: the pass that decides builds the whole list, and never relies
  on an earlier pass's stores.
- **Guarded reads.** A slot scan keeps a present flag and one table per
  other column for each slot, and most slots of most rows are empty. The
  scan under a `findall/3` reads a slot's value cells only where the flag is
  set: `index_read` carries `when`, the flag's wire, and the kernel's load
  is predicated on it. The cells of an absent slot hold 0 in the table, so
  the wire is the same with or without the guard, and a backend without
  predicated loads may ignore `when`. Existence still comes from the flag,
  never from the value, so a present 0 is an answer. The guard is the flag
  alone, not the width or the row's status: every value that exists is
  read, and an error after `M` answers still wins **[dot]**. It holds for
  both packings. `list_reads(all)` (`"list_reads": "all"` from Python)
  reads every cell, as first built; other scans (`aggregate_all/3`) read
  as before.
- **Option.** `list_pack(store)` is the default; `list_pack(select)` keeps
  the first form (`"list_pack": "select"` from Python). A list of maximum
  length 0 has no column to store and lowers as before.

Sizes on `powerlaw:6000`, `kids/2`, `S = 175` (CPU, this change; the count
control is 888 ops and 8,516 PTX instructions):

| M | select IR ops | store IR ops | select PTX instructions | store PTX instructions |
|---:|---:|---:|---:|---:|
| 4 | 2,817 | 1,238 | 17,099 | 10,279 |
| 16 | 7,029 | 1,238 | 36,011 | 10,279 |
| 64 | 23,877 | 1,238 | 111,659 | 10,279 |
| 175 | 62,835 | 1,235 | 286,573 | 10,257 |

(Guarded reads; with `list_reads(all)` each kernel has 350 PTX
instructions fewer and the same ops.)

On the GPU (GTX 1660 SUPER; the tables are in the
[benchmark's README](../../benchmarks/ptx_findall_trace/README.md)), kernel
ms at `R = 262,144`, store and count at the automatic JIT level, select at
level 1, which is its automatic level here:

| workload (`S`) | M | store | store, all reads | select | select, all reads | count |
|---|---:|---:|---:|---:|---:|---:|
| powerlaw:6000 (175) | 4 | 12.1 | 31.8 | 9.4 | 8.7 | 12.4 |
| powerlaw:6000 (175) | 175 | 16.6 | 38.3 | 132.4 | 139.5 | 12.6 |
| matched:6000 (32) | 32 | 1.34 | 1.99 | 2.53 | 2.00 | 0.46 |
| dense:6000:32 (32) | 32 | 4.10 | 3.83 | 1.68 | 1.70 | 0.12 |

- **The default is `list_pack(store)` with `list_reads(guarded)`**
  (accepted by **[dot]** on these numbers): two thirds of the time of select
  with all reads, its faster form, on the workload matched to real folder
  fan-outs, an eighth of select's time at full width with 0.5 s of JIT against 76 s and 1.1 GB of host memory against
  3.1 GB, and a kernel whose size does not grow with `M`.
- **Where select is still faster.** A narrow list over a wide table
  (`M = 4`, `S = 175`): store takes 39% longer than select with all reads
  in the kernel at `R = 262,144` (15.0 against 11.7 ms end to end), but a
  third of its time at `R = 16,384`, so the two cross between those batch
  sizes. On this workload, try splitting the batch before select (§10.8): in
  launches of 16,384 rows the same 262,144 rows took store 2.82 ms and
  guarded select 9.96 (3.05 and 10.70 ms on the host, submit to finish).
  Select with all reads took 8.67 ms in one launch in the separate run of
  Dec 24, and was not in this one. A table with every slot in use (`dense`):
  2.4 times longer in the kernel at `R = 262,144` (21.3 against 18.6 ms end
  to end) and 1.5 times at 16,384, with store ahead at 1,024. For repeated
  large batches of that kind, benchmark `list_pack(select),
  list_reads(all)` and keep it if it is faster. There is no automatic choice between them: one GPU and
  four workloads don't support a threshold **[dot]**.
- **What this shows and what it doesn't.** With the guard the store kernel
  at `M = 4` drops to the time of the count control, so for store the
  reads of absent slots were the loss. The machine code has 175 of its 351
  loads predicated with the guard and none without. The memory traffic was
  not measured, and why dense is slower is not known. A hypothesis is that
  stores spread between the loads write each output row in pieces, where
  select writes it at the end.

Tests: `StablePackTest` in `tests/test_ptx_rows.py` (both forms against
SWI, raw columns with every unwritten cell a NaN, the cases above, random
relations, looped passes, size against `M`, guarded reads with a NaN in
every absent cell), `list_store_ops` and
`list_pack_option` in `tests/test_ptx_row_lower.pl`; GPU check 26.

### 10.8 Reading a list in the row

Step 5 of the [findall design-space note](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md)
(§5C, §7), its first part: a read-only length and an indexed read.

```prolog
:- mode(last_like(+, -, -)).
:- ptx_id_inputs(last_like/3, [1]).
last_like(X, N, D) :-
    findall(Y, likes(X, Y, _), L),
    length(L, N),
    nth1(N, L, Y),                % the last answer; fails when there is none
    depth(Y, D).                  % likes/3's column 2 holds IDs, so Y is a key
```

- **What an author writes.** Plain Prolog: `findall/3`, then `length/2`,
  `nth0/3` or `nth1/3` later in the same clause. No directive is new. A list
  that is not in the head needs none at all; one that is a head output keeps
  its `ptx_list_output/3` and can be read as well.
- **A list that stays in the clause has no declared maximum.** `M` is the
  width of an output's columns, and this list has no columns. It is not
  unbounded **[dot]**: the classifier's slot count `S` bounds it, as for
  `aggregate_all/3`, and the kernel's size limit counts its ops. But every
  answer is there to be read and nothing is cut off. A position or a length
  counts slots, so it is an exact f32 integer up to 2^24 of them; a list
  with more is refused (`list_positions_past_exact_range`) rather than
  letting a rounded count look like an index **[dot]**. It may also be where a list
  output may not: in a callee, in the goal of an aggregate or of another
  `findall/3`, and in a looped site's clauses.
- **How a read compiles.** As a fold over the answers' slots (§10.1), inside
  the circuit. `length` is the sum of the existence wires. `nth0` and `nth1`
  test, for each slot, "exists, and its position is the index", and sum the
  values under those tests, of which at most one holds: two ops a slot, and
  one for the running position, which a stored list and a second read share.
- **Why not load the stored columns back.** The stores of §10.7 are in the
  same kernel, and a thread does see its own earlier stores. But a list that
  stays in the clause has no columns, a load would have to be ordered after
  the stores in a circuit whose other ops are pure and shared, and the
  columns hold only the first `M` answers. The slots have the same values in
  registers. A load would be one op where the fold is about `2·S`, so it is
  the thing to try if several indexed reads of one wide list show up in a
  real workload.
- **`findall/3` then `length/2` is the count.** It lowers to the same table
  reads and one sum as `aggregate_all(count, G, N)`, with no value stored
  (§5A of the note). Write whichever reads better.
- **Statuses.** The reads run after the `findall/3`, under its success wire,
  so they add no way to hide an unfinished list:
  - a list output with more than `M` answers makes the row `incomplete`
    before any read: `length(L, N)` never gives `M`, `nth0(0, L, E)` never
    gives the first element, and `\+ nth0(0, L, _)` never holds;
  - nothing after such a list runs either, so an error later in the clause
    doesn't replace `incomplete`;
  - an error in the goal (`check_failed`, a recursion past its bound, an
    unknown ID) ends the row the same way, whichever item is asked for;
  - a read that doesn't run, in an untaken branch or after a failed goal,
    raises nothing.
- **Edges, as SWI-Prolog 9 has them.** An index past the end, 0 for `nth1`,
  or a negative one fails. The index is only compared, never computed with,
  so ±2^24 is an ordinary index. An element or a length that is already
  bound is tested. `length(L, N)` with `N` negative raises a domain error in
  SWI, so the row is `check_failed`, not `fail`, and an else-branch or `\+`
  can't turn it into an answer. The failed check of such a row reports the
  value -16,777,217, one past the exact range: a sentinel that means "a
  negative length", not the `N` that was given **[dot]**. After an earlier
  failure or error the goal doesn't run, and the first status stands.
- **An element keeps its column's ID status.** One read from a column
  declared `ids(Ps)` may key the next lookup or recursive call, as the
  column's own variable may. Every answer the read could return must have
  that status **[dot]**: if one clause of the goal gives an ID and another a
  weight, a constant or a computed number, the element is refused as a key.
- **Refused:** an unbound index (`list_index_unbound`: SWI enumerates the
  list); reading a list that no earlier `findall/3` on the path built
  (`list_not_built_here`), which includes a list bound in only one branch;
  any other use of the list, such as `M = L` (`findall_list_used`), or a second
  goal that binds it (`findall_list_not_fresh`). Passing it to a predicate is §10.12. A template with several
  fields and a fold over the elements are §10.9; `member/2` is §10.10.
- **The program's own predicates win.** A program with its own `length/2`,
  `nth0/3` or `nth1/3`, a fact table say, means that one.
- **In a recursion.** A list may be built and read before the recursive call
  of a resumed site (§8), and an element may be the call's next key. A length
  as the *addend* after the call unrolls (`addend_not_constant`): only an
  aggregate's result has a proved range (§10.5), so write
  `aggregate_all(count, G, N)` there.

Sizes (CPU, `findall_trace.py size --consumers`; `length` is
`findall/3` + `length/2`, `last` adds an indexed read at the length, `span`
a second one, and `list` is the list output at `M` for scale):

| workload | `S` | `M` | IR ops count / length / last / span / list | PTX instructions count / length / last / span / list |
|---|---:|---:|---|---|
| powerlaw:6000 `kids/2` | 175 | 4 | 888 / 887 / 1,419 / 1,776 / 1,238 | 8,516 / 8,853 / 11,526 / 13,672 / 10,279 |
| matched:6000 `kids/2` | 32 | 32 | 173 / 172 / 275 / 346 / 234 | 1,652 / 1,703 / 2,231 / 2,661 / 1,963 |
| powerlaw:6000 `ups/2` | 16 | 4 | 138 / 137 / 192 / 228 / 170 | 1,213 / 1,200 / 1,620 / 1,966 / 1,363 |

(The `length` kernels have one op fewer than the count and more
instructions because they guard the reads of the slots' values.) The ops
count towards `loop(max_ops(N))` like any others.

**On the GPU** (550e307, GTX 1660 SUPER, Dec 25): all 27 GPU checks pass,
and the first 16,384 rows of each workload match the reference in every
role at both JIT levels. Median kernel ms of 20 trials at 262,144 rows,
default JIT / JIT level 1:

| workload | `S` | count | `length` | `last` | `span` | list stored |
|---|---:|---:|---:|---:|---:|---:|
| matched:6000 | 32 | 0.459 / 0.459 | 0.465 / 0.452 | 0.469 / 0.468 | 0.470 / 0.465 | 1.337 / 1.485 |
| dense:6000:32 | 32 | 0.121 / 0.117 | 0.149 / 0.117 | 0.277 / 0.192 | 0.213 / 0.236 | 4.098 / 4.179 |
| powerlaw:6000 | 175 | 12.935 / 12.597 | 13.530 / 13.139 | 4.476 / 4.977 | 15.435 / 10.079 | 12.242 / 12.370 |

- `length` and the count compute the same answer, and run within 5% of each
  other, except on `dense` at the default JIT (23%, 0.03 ms).
- On 32 slots `last` and `span` take at most 0.16 ms more than the count
  for 262,144 rows. That is the observed difference in kernel time, not an
  isolated cost of a read: the kernels return different answers **[dot]**.
- **On 175 slots the count is the odd one, not `last`.** In one launch of
  262,144 rows the count and the stored list at `M = 4` read 4 to 11 times
  more from GPU memory per row than in a launch of 16,384. `last` does not.

**Large batches on a wide table** (e2b1000, same card, Dec 26, three
processes a kernel, every row checked). Median ms for the same 262,144 rows:

| launches | count | count, level 1 | `last` | list stored, `M = 4` | select (guarded), `M = 4` |
|---|---:|---:|---:|---:|---:|
| one | 12.21 | 12.09 | 4.42 | 11.98 | 9.69 |
| 16 of 16,384 | 2.74 | 2.58 | 4.61 | 2.82 | 9.96 |

- **Where the cells lie has a demonstrated effect.** With 1,500 keys that
  stand for all fan-outs, the count takes 2.17 ms when their cells lie together
  and 13.13 ms when the same cells are spread over the table. Rows, answers
  and machine code are the same in both.
- **The counters agree.** The count reads 6,968 bytes a row from GPU memory
  in the large launch, 1,561 in the small one, and 10 with the cells together
  (7,192 spread). `last` reads about 1,450 at both sizes. The 175 presence
  columns are 4.2 MB and the L2 cache is 1.5 MB. That supports cache capacity:
  rows drift apart until they want more columns than the cache holds. The
  drift itself was not measured.
- **Average active warps alone can't explain it.** At JIT level 1 the count
  keeps 7.6 of them on each SM and `last` 7.9, and only the count slows
  down. Occupancy, scheduling and address translation may still play a part
  **[dot]**, and why `last` escapes is open.
- **What to do.** For a repeated large batch over a wide table, first time one
  launch of the whole batch and one of 16,384 rows. Unless the whole batch takes
  well under its share of small launches, try splitting it into launches of
  16,384 to 32,768 rows, and time that too. Here splitting makes the count and
  the stored list about 4 times faster, on the host clock too. It does nothing for `last` or
  select. One table and one card don't support a threshold, so nothing is
  chosen automatically **[dot]**. `RowPredicateOp(export,
  rows_per_launch=16384)` splits the batch itself; the default is one launch.
  Host passes and the in-kernel loop are split in the same way, launches of a
  named method are not. On the GPU (abfb23e, Dec 27) all checks passed with it,
  and it made the count, the sum and the filtered count of 262,144 rows 4.2,
  5.8 and 5.3 times faster than one launch, as splitting by hand does.
- **Width alone doesn't call for it.** Nine Wikipedia category kernels
  (`examples/ptx_category_neighbours`, lists 9 and 27 slots wide) were run on
  262,144 rows in one launch and in 16 (e24ad81, Jan 1 2027, no wrong row). Three
  are faster split: `closest_agg/3` on Simple English (13.1 to 6.0 ms) and on
  English (1.51 to 1.35), and `near/4` on English (2.71 to 1.99). Two are
  undecided, and four take longer, up to 3.8 times in the kernel and 1.3 times
  from end to end. Sixteen times one small launch was 1.2 to 1.7 times what the
  16 launches took, so that estimate misses gains.
- **JIT level 1 is not a reliable remedy.** The sum and the filtered count
  (§10.9, §10.10) are about 6 times faster at level 1 in one launch of 262,144
  rows, and within 30% of the default level in 16 launches or with the cells
  together. Level 1 usually helps the original layout, but with others the
  same launch intermittently takes 28 ms instead of 5, under the same nominal
  conditions **[dot]**. Launches of 16,384 rows showed no large slowdown at
  either level (affa9bc, Dec 26). The mechanism is open.

Numbers and how to repeat it: [Why one large batch is
slow](../../benchmarks/ptx_findall_trace/README.md#why-one-large-batch-is-slow-on-a-wide-table).

Batches of 1,024 and 16,384, and end-to-end times:
[results](../../benchmarks/ptx_findall_trace/results/CONSUMERS_TABLES.md).

Tests: `ListReadTest` in `tests/test_ptx_rows.py` (36 predicates against
SWI, at indexes from -2^24 to past 2^24; capped lists; the order of errors;
a list per call and per level of a recursion; every list option; looped
passes; random relations; refusals), classifier cases in
`tests/test_ptx_body_shape.pl`, `list_read_ops`, `list_positions_exact` and
`list_negative_length` in `tests/test_ptx_row_lower.pl`, the host hand-off
in `tests/test_ptx_method_policy.py`; GPU check 27.

### 10.9 Lists of flat terms, and a fold

The second part of step 5 of the [findall design-space
note](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md) (§5C, §7): a template with
fixed fields, and one way to go through a list, `foldl/4`. The scope and the
pins are **[dot]**'s.

```prolog
:- mode(nearest(+, -, -)).
:- ptx_id_inputs(nearest/3, [1]).
nearest(X, Y, D) :-
    findall(Y1-D1, hop(X, Y1, D1), L),        % each neighbour with its distance
    nth0(0, L, Y0-D0),                        % the first is the seed; none: fail
    foldl(closer, L, Y0-D0, Y-D).
closer(Y-D, _-D0, Y-D) :- D < D0.
closer(_-D, Y0-D0, Y0-D0) :- D >= D0.         % the first of those that tie

total(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add, L, 0, T).
add(_-D, A0, A) :- A is A0 + D.
```

No directive is new, and there is no term on the GPU: a row has a wire for
each field, never one for the pair.

**The template.**

- *Shape.* A functor of one to eight arguments, its fields, each a variable
  that the goal or an earlier goal binds, or an integer. `Y-D`, `t(Y, 7, D)`
  and `Y-Y` are templates; `Y-(D-1)` and `[Y, D]` hold a term in a field and
  are refused (`findall_template`).
- *A slot* carries one wire and one ID status per field, and one existence
  wire for all of them. So a pair is atomic **[dot]**: its fields come from
  one proof, at one position, and duplicates and order are kept as for
  integers.
- *A list output* is its length and then one block of `M` columns per field:
  `out_P_len, out_P_f1_e1 .. out_P_f1_eM, out_P_f2_e1 ..`, so `1 + M·N`
  columns for `N` fields. One `list_store` op per answer writes all its
  fields (`values`) at one position and under one guard, and the zero fill
  covers every block in the same loop. The export's `lists` entry adds
  `functor` and `fields`; `RowPredicate.head_values` gives each pair as the
  list of its fields, `[Y, D]`. When several clauses build the output, their
  templates must have one shape. More than `M` answers make the row
  `incomplete` before anything reads or folds the list, as in §10.4. With
  `max_length(0)` there is only the length, whichever packing is asked for.
- *Reading.* `nth0(I, L, Y-D)` and `nth1/3` take a pattern of the template's
  functor and arity, and unify it field by field: a new variable takes the
  field's value and its ID status, and a bound one, an integer, or a variable
  the pattern has already used is compared. A field that differs makes the
  goal fail, as in SWI. A variable for the whole pair, or a pattern of another
  functor or arity, is refused (`list_element_shape`) rather than lowered to a
  failure **[dot]**. `length/2` doesn't look at the elements.

**The fold.** `foldl(Step, L, A0, A)` over a list built earlier in the clause,
of integers or of flat terms.

- *How it compiles.* The step's clauses are inlined once per answer slot, in
  the answers' order, each under "the fold is still running and this slot
  exists". A slot with no answer keeps the accumulator. Nothing is
  reassociated **[dot]**: a running sum is checked at every element, so 9, 8,
  -8, -9 million is `check_failed` though its total is 0.
- *What ends it.* The first step that fails or raises, as in SWI: no later
  slot runs, raises a check or brings the fold back. The `findall/3` is
  complete before the first step, so an error in its last answer wins over a
  step that would have failed on the first **[dot]**. No answers give the seed
  back.
- *The accumulator* is an integer or a flat term, so the winner keeps its
  distance. `A0` is bound and `A` is unbound, of the same shape. With `A`
  bound, SWI would test it inside the last step, before whatever goals follow
  there, so that form is refused (`fold_result`): fold into a new variable and
  compare after it.
- *ID status,* per field, is the merge over the seed and every step
  **[dot]**. A nearest neighbour seeded from the list's own first pair can key
  the next lookup or a recursive call. One seeded with 0 can't, even if every
  step replaces it, and even where a step always runs.
- *The step* is an atom or a closure whose extra arguments are bound
  (`foldl(count_over(K), L, 0, N)`). It may look up tables, aggregate, call
  other rules, or build and fold a list of its own. It must have at most one
  proof per element, not only one distinct answer: two equal proofs would run
  the rest of the list twice in SWI, so they are refused
  (`fold_step_nondeterministic`) rather than cut to the first **[dot]**. A
  step can't call the predicate its fold is in (`mutual_recursion`).
- *Flat terms in the step's head.* A row has no wire for `_-D`, so the
  step's clauses are rewritten for the shapes they are called with
  (`ptx_list_fold.pl`): `closer(Y-D, _-D0, Y-D)` becomes a clause of a
  predicate of six arguments, and classifier and lowering see only that one.
  In a body, a variable that stands for a whole pair may be unified with a
  pair (`B = Y-D`) or with another such variable; any other use is refused. So
  is a clause whose argument no element can match (`fold_step_shape`), or
  where one variable stands for a pair and for an integer. A variable used
  twice in the head is compared, as in SWI. The new predicate is named
  `'closer/3 on (-)/2 into (-)/2'`, and that name is reserved: a program that
  uses it itself is refused (`fold_step_name_taken`) **[dot]**. The oracle
  does not use the rewriting: it calls the author's clauses.
- *Where.* Wherever a list can be read: a callee, an aggregate's goal, a
  branch, under `\+`, before the recursive call of a resumed site. A bounded
  recursion inside the step is unrolled, and one there keeps the site around
  the fold unresumed (`nested_recursion`).
- *A program's own `foldl/4`* wins, as for `length/2`.

Sizes (CPU, `findall_trace.py size --folds`, on child facts with a made-up
distance column). `sum` is `aggregate_all(sum(D), ...)` and `total` the same
answer by a fold; `nearest` keeps a child and its distance; `pairs` is the
list as an output, beside the integer `list` of §10.7:

| workload | `S` | `M` | IR ops count / sum / total / nearest / list / pairs | PTX instructions count / sum / total / nearest / list / pairs |
|---|---:|---:|---|---|
| powerlaw:6000 | 175 | 4 | 888 / 1,586 / 2,457 / 5,268 / 1,238 / 1,413 | 8,516 / 13,235 / 21,083 / 39,748 / 10,279 / 13,605 |
| matched:6000 | 32 | 32 | 173 / 299 / 455 / 978 / 234 / 266 | 1,652 / 2,510 / 3,648 / 7,067 / 1,963 / 2,572 |

- The growth is linear in the slots: 14 ops a slot for `total`, reads
  included, against 9 for `sum`, and 30 for `nearest`. It is linear in the
  fields too, and an output of pairs costs one read a slot more than one of
  integers. `test_size` pins all but the constants.
- **Where the built-in aggregate fits, use it:** `aggregate_all(sum(D), G, T)`
  is the smaller kernel for a total, and it says what it means. It is not
  always the faster one (below). The fold is for what an aggregate can't
  say, such as a minimum that keeps who it was, or a rule for each step.
- The ops count towards `loop(max_ops(N))`. A fold is not split over passes,
  so when it alone is over the limit the predicate is refused
  (`kernel_too_large`).

**On the GPU** (GTX 1660 SUPER, driver 591.74, commit 7797cd019; PR #4623
comment 8088769879): `gpu_check.py` passed 28/28, and no row was wrong in any
role of the three workloads, each checked on its first 16,384 rows. `sum` and
`total` give the same answer, so they are the like-for-like pair; `nearest`
and `pairs` compute other things. Median kernel time in ms at 262,144 rows,
JIT level default / 1:

| workload | sum | total | nearest | list | pairs |
|---|---|---|---|---|---|
| powerlaw:6000, `S` = 175, `M` = 4 | 30.42 / 4.84 | - / 9.79 | - / 24.39 | 12.46 / 12.48 | 15.03 / 12.19 |
| matched:6000, `S` = `M` = 32 | 0.88 / 0.90 | 0.56 / 0.64 | 2.00 / 2.08 | 1.33 / 1.48 | 2.27 / 3.32 |
| dense:6000:32, `S` = `M` = 32 | 0.26 / 0.19 | 0.52 / 0.61 | 1.84 / 1.84 | 4.62 / 5.15 | 11.59 / 13.67 |

- At level 1 the fold takes 2.0 times the aggregate's kernel time on powerlaw,
  3.3 times on dense and 0.7 times on matched. Launch and copies hide most of
  that on the 32-slot tables: end to end, both take 2.2 to 2.9 ms on each.
- On powerlaw a kernel above 2,000 ops is compiled at level 1, so `total` and
  `nearest` have no default-level time.
- `sum` on powerlaw is 6.3 times slower at the default level than at level 1,
  and the default is what `RowPredicateOp` picks for its 1,586 ops. At 16,384
  rows the two levels are equal. In 16 launches of 16,384 rows they are equal
  too (5.3 / 5.2 ms for all 262,144): like the count's slowdown in §10.8, this
  one depends on batch and layout, and splitting avoids it. Its mechanism is
  open.
- Compiling alone takes 4.5 s for `total` and 11.7 s for `nearest` on
  powerlaw, against 0.4 s for `sum` (level 1), and under 0.7 s for every role
  on the 32-slot tables.
- The full tables are in `benchmarks/ptx_findall_trace/results/FOLDS_TABLES.md`.

Tests: `PairListTest` and `FoldTest` in `tests/test_ptx_rows.py` (49
predicates against SWI through the oracle, and a sample against plain SWI on
the author's text; every list option; raw columns; a bad value in either field
of the last pair; the order of failures and errors; looped passes; random
relations; refusals), `ListStoreTest.test_fields` for the op, the rewriting in
`tests/test_ptx_body_shape.pl`, the host hand-off in
`tests/test_ptx_method_policy.py`; GPU check 28.

### 10.10 Trying a list's items

The last part of step 5 of the [findall design-space
note](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md) (§5C, §7): `member/2` and
`memberchk/2` over a list built earlier in the clause. The scope and the pins
are **[dot]**'s.

```prolog
% Every item that fits.
near_ones(X, L2) :-
    findall(Y-D, hop(X, Y, D), L), findall(Y, ( member(Y-D, L), D < 3 ), L2).
% How often two lists agree.
shared(X, Y, N) :-
    findall(A, hop(X, A, _), LX), findall(B, likes(Y, B, _), LY),
    aggregate_all(count, ( member(C, LX), member(C, LY) ), N).
% The first item that fits, and a value looked up by its key.
first_far(X, Y) :- findall(Y1-D1, hop(X, Y1, D1), L), once(( member(Y-D, L), D > 3 )).
distance_to(X, Y, D) :- findall(Y1-D1, hop(X, Y1, D1), L), memberchk(Y-D, L).
```

No directive is new. A row returns one answer, so what `member/2` may do
depends on who asks for its proofs.

**Every item: inside an enumeration.** In the goal of `findall/3` or
`aggregate_all/3`, and in what that goal calls, `member/2` is one proof for
each item that matches, in the list's order.

- *How it compiles.* As a table scan does (§10.1): each answer slot passes its
  own wires to the rest of the goal, under "this slot exists and matches".
  The matching is one op an item however many fields are compared, and a new
  variable costs none, since it is the slot's own wire.
- *Every match counts,* equal items included, also when the call has nothing
  left to bind: `member(a, [a, a])` has two proofs, in a callee too **[dot]**.
- *The pattern* is `nth0/3`'s (§10.9): a new variable, a bound one, an integer
  or one used twice, field by field. A variable for a whole pair, or another
  functor, is refused (`list_element_shape`).
- *ID status* is each slot's own. If one answer the list may hold is no ID,
  using the item as a key is refused, as for `nth0/3`.

**The first item that fits: `once/1`, `\+` and conditions.** Where the goal of
one of these tries a list's items, it is compiled as the same enumeration, and
the first proof ends it. It does that the way an error does, by turning off the
wire "nothing has ended this yet". So:

- an error in an item before the first that fits ends the row, and one in a
  later item is never raised, as in SWI. "Found" and "failed" stay separate
  wires **[dot]**;
- the choice is committed. `( member(Y, L), Y > 3 -> Y < 5 ; ... )` tries
  neither the next item nor the else-branch when `Y < 5` fails;
- `memberchk(P, L), G` takes the first match and fails if `G` does.
  `once(( member(P, L), G ))` goes on to the first item for which `G` holds;
- `\+` binds nothing. After the others, a variable is a masked sum over the
  proofs, built only if the clause mentions it outside the goal. One that the
  goal binds on some paths only can't be used after it (`maybe_bound`, S3);
- a list built inside the search can't be read after it, and a recursive call
  for each item is refused (`unbounded(PI, fanout(member/2))`).

**A yes/no test.** `member(X, L)` as a plain goal of the clause, with nothing
left to bind but variables that occur nowhere else, asks whether `X` is there:
one count of the matches, compared with 0. `memberchk/2`, and a `once/1`, `\+`
or condition that is only such a test, cost the same. This is done only where
the clause's proofs aren't being counted **[dot]**. With something left to
bind, a plain `member/2` is refused (`nondeterministic(member/2)`): it would
be several answers for one row.

**What comes first.** The `findall/3` is complete before any item is tried. An
error in its last answer, or a list output over its width, ends the row even
if the first item would have fitted.

**Size.** An item may be tried once per proof before it, so two lists of `S`
items inside each other are `S²` slots. A predicate that uses `member/2` or
`memberchk/2` is refused (`list_items_past_limit`) when it may go over more
than `max_items(N)` slots in a row, 8,192 by default **[dot]**. The classifier bounds
that number, callees and recursion included, before anything is compiled
**[dot]**, and the lowering counts again as it goes. `max_items(N)` is the
author's word that a larger kernel is meant; `N` is at most 2^24. The ops count towards
`loop(max_ops(N))` as before. A predicate without them has no such limit.

A list written in the program, `member(X, [1, 2, 3])`, is §10.14. The first of a
table's facts needs no list: §10.11. A program's own `member/2` or `memberchk/2` wins, as for `length/2`.

Sizes (CPU, `findall_trace.py size --items`, on child facts with a made-up
distance). `scan` counts the children under 0 straight from the facts; `kept`
is the same count over the list; `first` is the first such child:

| workload | `S` | IR ops count / scan / kept / first | PTX instructions count / scan / kept / first |
|---|---:|---|---|
| powerlaw:6000 | 175 | 888 / 1,938 / 2,113 / 2,641 | 8,516 / 16,566 / 18,141 / 22,006 |
| matched:6000 | 32 | 173 / 365 / 397 / 496 | 1,652 / 3,124 / 3,412 / 4,131 |

Going through the list costs one op an item more than going through the facts
once, and reads no table again. So a list pays when it is gone through more
than once, or when finding its answers took a join.

`shared` with two lists of `S` items (`ptxas` 12.9 for sm_75, on a CPU):

| `S` | slots tried | IR ops | PTX instructions | `ptxas` -O1 / -O3 |
|---:|---:|---:|---:|---:|
| 16 | 256 | 469 | 4,216 | 0.1 / 0.1 s |
| 32 | 1,024 | 1,429 | 12,856 | 0.6 / 0.9 s |
| 64 | 4,096 | 4,885 | 43,960 | 4.7 / 13.8 s |
| 88 | 7,744 | 8,821 | 79,384 | 16 / 49 s |
| 125 | 15,625 | 17,146 | 154,309 | 63 / over 100 s |

88 is about where the default limit is; the last row needs `max_items(20000)`.
The limit guards against an explosion. It promises neither a quick compile nor
a fast kernel **[dot]**. Where the second list is a table's facts,
calling the table with both arguments bound costs `S`, not `S²`.

**On the GPU** (GTX 1660 SUPER, driver 591.74, commit bb515bc2c; PR #4627
comment 8089047067): `gpu_check.py` passed 29/29, and no row was wrong in any
role of the three workloads, each checked on its first 16,384 rows. `scan` and
`kept` give the same answer, so they are the like-for-like pair; `first`
computes something else. Median kernel time in ms at 262,144 rows, JIT level
default / 1:

| workload | scan | kept | first | list |
|---|---|---|---|---|
| powerlaw:6000, `S` = 175, `M` = 4 | 28.72 / 4.74 | - / 5.61 | - / 17.61 | 13.31 / 13.03 |
| matched:6000, `S` = `M` = 32 | 1.02 / 0.89 | 0.47 / 0.48 | 0.49 / 0.58 | 1.34 / 1.49 |
| dense:6000:32, `S` = `M` = 32 | 0.24 / 0.19 | 0.29 / 0.31 | 0.30 / 0.48 | 4.26 / 4.34 |

- At level 1, going through the list takes 1.2 times as long as going through
  the facts on powerlaw, 1.7 times on dense and 0.5 times on matched. End to
  end the 32-slot tables take 2.0 to 3.0 ms for every one of these roles.
- `first` is not cheaper than `kept`: every item's wires are computed whether
  or not an earlier one fitted. On powerlaw it takes 3.1 times as long.
- On powerlaw a kernel above 2,000 ops is compiled at level 1, so `kept` and
  `first` have no default-level time.
- `scan` on powerlaw is 6.1 times slower at the default level than at level 1,
  and the default is what `RowPredicateOp` picks for its 1,938 ops. `sum` does
  the same (§10.9). At 16,384 rows the two levels are equal, and so they are
  in 16 such launches (5.1 / 5.3 ms), as for `sum`. Level 1 is intermittently
  slow too: in 5% of the timed sequences here, prepared kernel and op pooled,
  and in 64% with another layout (§10.8).
- Compiling alone takes 1.4 s for `kept` and 3.0 s for `first` on powerlaw,
  against 0.4 s for `scan` (level 1), and about 0.2 s or less for these roles
  on the 32-slot tables.
- Two lists inside each other were checked for their answers (check 29) and
  not timed.
- The full tables are in `benchmarks/ptx_findall_trace/results/ITEMS_TABLES.md`.

Tests: `MemberTest` and `FirstItemTest` in `tests/test_ptx_rows.py` (48
predicates against SWI through the oracle, and a sample against plain SWI on
the author's text; duplicates, two lists in SWI's order, lists of different
scope, callees; searches inside searches, aliases and ID status; errors before and after the first item that fits; width 0 and
over the width; `memberchk/2` against `once/1`; looped passes; random
relations; sizes; refusals), classifier cases in
`tests/test_ptx_body_shape.pl`, `list_items_ops` and `list_items_past_limit` in
`tests/test_ptx_row_lower.pl`, the host hand-off in
`tests/test_ptx_method_policy.py`; GPU check 29.

### 10.11 The first fact or clause that fits

`once/1`, `\+` and conditions over a goal that may have several answers, with
no list built first. The scope and the pins are **[dot]**'s.

```prolog
first_far(X, Y) :- once(( hop(X, Y, D), D > 3 )).
no_far(X)       :- \+ ( hop(X, _, D), D > 3 ).
far_or(X, N)    :- ( hop(X, Y, D), D > 3 -> N = Y ; N = 0 ).
% A rule whose clauses overlap, called as a test.
near(_, 1).
near(X, Y)      :- hop(X, Y, D), D > 3.
has_near(X, K)  :- near(X, Y), Y > K.
```

**A wrong answer before this.** A rule with overlapping clauses was compiled as
"the first clause that succeeds" wherever its proofs aren't counted. With
`two(_, 1). two(_, 5).`, the goal `\+ ( two(X, Y), Y > 3 )` succeeded, and
`big(X) :- two(X, Y), Y > 3` failed as a test, where SWI goes on to the second
clause. The oracle made the same mistake, so the tests agreed with each other.
Both now go on, and the tests of this section compare with plain SWI too.

**When a goal is a search.** A goal with at most one answer is compiled as
before, and its circuit is unchanged. A goal is a search if one of its own
calls may have several answers: a table with several facts for the bound
arguments, a rule whose clauses don't exclude each other (S3's proof), or a
bounded recursion with an answer at each level. A rule called with nothing left
to bind is a search over its clauses when a goal in them is.

- *How it compiles.* It is §10.10's search: the enumeration `aggregate_all/3`
  uses, in SWI's order of clauses and facts, which the first proof ends. Joins,
  commitment, errors before and after the one found, `maybe_bound` and what
  `\+` leaves unbound are as there.
- *A key's first fact.* Where the goal is one table call, and each argument but
  the key is a new variable that occurs in the call once, no fact can be turned
  down. Then only the key's first fact is read, for `once(hop(X, Y, _))` as for
  the yes/no tests `hop(X, _, _)` and `\+ hop(X, _, _)`. A goal after it, a
  variable used twice or a bound one makes it a search or another key **[dot]**.
  The key is checked first in either case, so a bad ID still ends the row.
  One slot is read however many facts a key has, so the table needs no declared
  bound for it, as it never did for `\+ hop(X, _, _)`; a scan does **[dot]**.
- *A yes/no call takes its first proof.* In a search, as in a plain body, a rule
  called with nothing left to bind (but variables that occur nowhere else)
  isn't tried again when a goal after it fails. Another proof of it would bind
  nothing, so the answer is SWI's, and the one difference is an error that only
  the retry would reach: it is not raised **[dot]**. This is the contract's only
  exception. A call whose answer is used is retried clause by clause and fact by
  fact, and raises what SWI's order reaches. In an aggregate every proof
  counts, yes/no calls included.
- *The facts decide.* A table declared with `max_answers(5)` that holds one
  fact a key is a lookup, as in an aggregate. That is safe because the facts are
  part of the kernel: other facts are lowered anew, never put in the tables of a
  kernel that was built for these **[dot]**.

**Size.** `max_items(N)` (§10.10) bounds these searches too: every slot tried,
joins included, and every call; a table asked only whether it has a fact is one
slot. A predicate with a search has all its slots
counted, those of its aggregates as well. One with aggregates alone, or that
reads only a key's first fact, has no such limit, as before.

**Refused:** several answers with nothing that takes the first
(`nondeterministic(hop/3)`, `overlapping_clauses(near/2, 1-2)`); a recursive
call for each fact (`unbounded(PI, fanout(hop/3))`); a scan of a table with no
declared bound (`unbounded(PI)`); and the keys an aggregate can't use, such as a bound
column that is no ID (write `hop(X, Y, D), D =:= K` for `hop(X, Y, K)`).

Sizes (CPU, a made-up table with `S` facts a key):

| `S` | `( member(Y-D, L), D < 0 -> … )` over a list | the same over the facts | `aggregate_all(count, …)` | a key's first fact |
|---:|---:|---:|---:|---:|
| 32 | 496 ops | 401 | 365 | 13 |
| 175 | 2,641 ops | 2,117 | 1,938 | 13 |

So going to the facts directly saves a fifth of the ops. It has not been timed
on a GPU, and as in §10.10 a row computes every slot, so finding the first one
early saves no time.

Tests: `FirstFactTest` in `tests/test_ptx_rows.py` (15 predicates against SWI
through the oracle; the overlapping clauses, tables with no, one and many
facts, and random relations against plain SWI as well; a key's first fact; the
limit; the yes/no exception beside calls it doesn't cover; a recursive test 24
levels deep; resumed passes; refusals), classifier cases in
`tests/test_ptx_body_shape.pl`; GPU check 30.

### 10.12 Lists between predicates

One predicate builds a list and others use it. This is S6 (§2) for lists; the
scope and the pins are **[dot]**'s.

```prolog
nbrs(X, L)  :- findall(Y-D, hop(X, Y, D), L).          % builds it
tot(L, T)   :- foldl(add, L, 0, T).                    % are given it
siz(L, N)   :- length(L, N).
up_down(X, T, N) :- nbrs(X, L), tot(L, T), siz(L, N).

% Clauses that exclude each other may each build one.
near_or_liked(K, X, L) :- K > 0,  nbrs(X, L).
near_or_liked(K, X, L) :- K =< 0, findall(Y-W, likes(X, Y, W), L).
```

No directive is new, and there is still no list value in a row: the callee is
inlined, and what goes from one clause to the other is the answers' wires.

**Handing a list to a helper costs no op.** The callee's variable stands for
the same slots, whatever its name or argument position, so `up_down/3` is the
same size as with everything in one clause. A helper that only hands on a list
costs nothing either.

- *In the helper* the list may be used as in the clause that built it: read,
  folded, tried item by item, put in a step's closure, or handed on. The
  argument is one new variable in the head. `len([], 0)` and `len([_|T], N)`
  are patterns on a list, and are refused (`list_argument_pattern`).
- *One helper, several shapes.* `siz/2` may be given a list of `Y-D` in one
  call and of integers in another. A fold's step is rewritten (§10.9) for the
  shapes that the program builds, and each call takes the one that its own list
  has. A shape that a step can't take is an error only at a call with such a
  list **[dot]**.

**A list from a helper** is one of the caller's lists from then on, with the
ID status that each answer had.

- *Clauses, and the branches of an if-then-else,* may each build the list if
  they exclude each other by the classifier's proof (S3). The result is one
  clause's slots after the other's, each existing only if its clause is the one
  that succeeded. That is one more op a slot, and a list's slots are the
  **sum** of the clauses' slots, not the largest: a row computes them all. The
  classifier and the lowering charge that sum. All must have one shape, in
  every clause and in both branches.
- *Clauses that overlap* are refused where one answer is wanted. In Prolog they
  are two answers, each a list, and not one longer list, equal ones too
  **[dot]**. Inside `findall/3` or `aggregate_all/3` each list is kept by
  itself, as a proof of its own.
- *Two calls of one helper are two lists.* The reads of the table are done
  again. Build the list once and hand it down.
- *A list output of the row* may come from a helper, with `ptx_list_output/3`
  for the row's own predicate. The width is checked where the helper returns:
  more than `M` answers make the row `incomplete` before any goal after the
  call, as in §10.4. A helper's own `ptx_list_output/3` counts only when the
  helper is itself the row's predicate, since elsewhere it has no columns
  **[dot]**.
- *What comes first.* The `findall/3` ends in the helper, before any reader
  starts, so an error in its last answer wins over a reader that fails.

**Size.** Slots add up clause by clause and call by call, so `max_items(N)`
(§10.10) bounds a predicate whose helpers pass lists, before anything is
compiled **[dot]**. One that builds and uses its lists in one clause has no
such limit, as before.

**Refused:**

| what | reason |
|---|---|
| a head pattern on a list, `len([], 0)` | `list_argument_pattern(_)` |
| a clause of the helper that gives something else, or another shape | `list_output_not_a_list_in_every_clause(PI, Pos)` |
| a list from one branch only, or two shapes | `list_not_in_both_branches(V)`, or `maybe_bound(V)` with no else-list |
| a list out of `\+`, or out of a goal that is searched for its first proof | `list_not_built_here(_)` |
| a list compared, unified with another, or used as a value | `findall_list_used(_)`, `findall_list_not_fresh` |
| a list as the result of a fold | `fold_result_is_a_list(PI)` |
| a list that a recursion returns | `list_through_recursion(PI)` |

A list that a recursion is given and hands on is §10.13. One that a clause
builds, hands to helpers and reads before its recursive call, without the call
carrying it, is as here, in a looped site too.

Sizes (IR ops on a CPU; made-up tables with `S` facts a key; the list is
counted and its distances summed):

| `S` | all in one clause | one helper builds, two read | built again for each reader | two exclusive clauses build |
|---:|---:|---:|---:|---:|
| 32 | 458 | 458 | 656 | 985 |
| 175 | 2,460 | 2,460 | 3,516 | 5,275 |

Tests: `HelperListTest` in `tests/test_ptx_rows.py` (26 predicates against SWI
through the oracle, and a sample against plain SWI; one helper with two shapes;
exclusive clauses and branches that are empty, fail after building or raise;
list outputs column by column with each packing; error order; resumed passes;
random relations; sizes and the limit; refusals), classifier cases in
`tests/test_ptx_body_shape.pl`; GPU check 31. `gpu_check.py` passed 31/31 on a
GTX 1660 SUPER (driver 591.74, commit 6eca85488), for answers only: nothing here
has been timed on a GPU.

### 10.13 A list handed on by a recursion

A recursion is given a list and reads it at every level. The scope and the
pins are **[dot]**'s.

```prolog
:- ptx_bound(up_in/3, max_depth(4)).
% The nearest one of Y and those above it that is in the list.
up_in(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, P), up_in(P, L, A) ).
nearest_named(X, Y, A) :- findall(Z-D, hop(X, Z, D), L), up_in(Y, L, A).
```

**The same list at every level.** A recursive call hands on each list that its
clause has received: the same variable, at the same argument, and no other
list. So the shape and the slots are those of the first call, at every level.
Shape alone isn't enough: a second list of the same shape is another list, and
two that change places would be a state that changes from level to level
**[dot]**. Every recursive call in the body is looked at, in a branch, under
`\+` or in an aggregate as well.

**What it costs.** Nothing for handing the list on. The recursion is unrolled to
its bound, as in §8, and each level binds the callee's variable to the same
slots, as a helper does (§10.12). The circuit is, op for op, the one of `K + 1`
helpers written out by hand. Each level's readers are compiled again, but ops
that are the same at every level are shared: `length(L, N)` is computed once.

- *Where.* Wherever such a recursion may stand: one answer, yes or no, or every
  answer; under `once/1`, `\+` and conditions, in `findall/3` and
  `aggregate_all/3`, and in a fold's step, with the list in its closure. There
  may be several lists, and one recursion may be given lists of two shapes in
  two calls. A clause may build lists of its own at each level as well.
- *Never resumed.* The state between passes has no list, so such a recursion
  is unrolled to its bound in every pass, with the reason `list_argument` in
  the export. Others in the same row are resumed as before. A kernel over
  `max_ops(N)` for this reason is refused, not split.
- *Past the bound* the row is `incomplete`, whatever the list holds. An error at
  a level that isn't reached is not raised.

**Size.** `max_items(N)` (§10.10) counts what a level goes over, lists that it
builds itself included, times the `K + 1` levels, and refuses before anything is
compiled. A deep bound over a long list soon meets the default of 8192: 175
items tried at each of the 65 levels of `max_depth(64)` are 11,375.

**Refused:**

| what | reason |
|---|---|
| another list at that argument, or none, or two that change places | `list_changes_in_recursion(PI, Pos)` |
| a list that the recursion returns, one that it was given included | `list_through_recursion(PI)` |
| two recursive calls on one path, or by way of another predicate | `nonlinear_recursion(PI)`, `mutual_recursion(PI)`, as before |

Sizes (IR ops on a CPU; made-up tables with `S` facts a key; `K + 1` levels):

| `S` | `K` | the list and its length alone | `memberchk/2` a level | `length/2` a level | a fold a level |
|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 60 | 167 | 110 | 759 |
| 8 | 16 | 60 | 431 | 242 | 2,451 |
| 32 | 4 | 204 | 431 | 254 | 2,943 |
| 32 | 16 | 204 | 983 | 386 | 9,531 |

Tests: `RecursiveListTest` in `tests/test_ptx_rows.py` (17 predicates against
SWI through the oracle, and most against plain SWI; the circuit against helpers
written out; every bound from below the depth to past it, with a full, an empty
and a slotless list; the exact count that `max_items(N)` allows; both packings
and junk in empty slots; beside recursions that passes resume; random facts and
trees; refusals), classifier cases in `tests/test_ptx_body_shape.pl`; GPU check
32. `gpu_check.py` passed 32/32 on a GTX 1660 SUPER (driver 591.74) at
d8fa7adbc, Dec 27. Nothing here has been timed.

### 10.14 Lists written in the program

`[1, 2, 3]` in a rule, wherever a list that the row has built may be read. The
scope and the pins are **[dot]**'s.

```prolog
small(K)    :- memberchk(K, [1, 2, 3]).
price(I, V) :- nth1(I, [10, 25, 40], V).
% Bound variables may be items, and pairs too.
either_of(X, K, S) :- aggregate_all(sum(Y), ( member(Y-W, [X-1, K-2, 7-1]), W < 2 ), S).
% Beside a built list, and given to a helper.
pick(K, X, T) :- ( K > 0 -> L = [X-1, X-1] ; nbrs(X, L) ), tot(L, T).
```

**A written list is one more source of slots.** A built list is its answers'
slots: does it exist, its fields' wires, their ID status. A written one has a
slot an item, each of which exists. No op computes it, and the readers of §10.8
to §10.10 are unchanged. So:

- *Where.* In the goal that reads it, for all six readers; by `L = [...]`, with
  `L` new, for the goals after it; as an argument of a helper (§10.12), or of the
  first call of a recursion (§10.13); in the closure of a fold's step. All of
  these give the same circuit.
- *Items* are integers, variables bound before the goal, or flat terms of those
  (`X-3`), all of one shape. Equal items are items of their own: each is a proof
  of `member/2`, in the order written.
- *What is known before the row runs is settled there.* `length([a list], N)` is
  a number, and an item that can't match drops out.
- *A list output of the row* may be `L = [...]` too, with its
  `ptx_list_output/3`. More than `M` items make the row `incomplete` there,
  before any goal after it, as a `findall/3` with too many answers does. The items
  are stored only on a row that gets there; those of a helper's list, only where
  the helper has succeeded, not where it fails after making the list **[dot]**.

**`[]` has no slots, and goes with any list** **[dot]**. In an if-then-else or in
exclusive clauses it takes the shape of the list beside it, whichever comes
first, and no item is made up for it. A fold over it gives the seed back, an ID
if that is one, and its step is never looked at. A list output that can only be
empty has the columns of a list of integers. One that is a list of pairs in some
branch has the columns of pairs, also when no row gets past that branch.

**ID status.** A bound variable brings its own. An integer is not an ID because
it lies in `1..N` **[dot]**. Where the item is alone, as in `member(Y, [2, X]),
hop(Y, Z, _)`, an integer used as a key is checked when the row is compiled, as
one written in the call is (`constant_key_outside_ids`). Where the row has to tell
which item it is, as after `nth0(I, [2, 3], Y)` with `I` an input, `Y` is no key.

**Size.** Writing a list is free. Each goal that reads one goes over all its
items, once for each proof before it, as for a built list: `max_items(N)`
(§10.10) counts them the same, wherever the list is written. A list of two
branches has the items of both. A fold, a count, a `findall/3` or a condition over
`[]` goes over no item, but the proof that reaches it goes on to the next goal,
and what that one reads is counted **[dot]**.

**Refused:**

| what | reason |
|---|---|
| a list with an open tail, `[1, 2\|T]` | `list_tail_open` |
| an atom, a float, a list or a nested term as an item | `list_item(X)` |
| a variable that isn't bound yet: SWI would share it with what it is matched with | `list_item_unbound(V)` |
| items of two shapes, `[1, 2-3]` | `list_items_differ(Shapes)` |
| an integer outside ±2^24 | `not_exact(N)` |
| `L = [...]` with `L` bound | `findall_list_not_fresh` |
| `[A, B] = [X, 1]`, or a list in a rule's head | `compound_term(_)`, `list_argument_pattern(_)` |
| a list in a fact | `list_not_built_here(_)` where it is read |
| two lists compared | `findall_list_used(_)` |
| a written list as a recursive call's argument, the one it was given included | `list_changes_in_recursion(PI, Pos)` |

Sizes (IR ops on a CPU; `S` items, written, or built from `S` facts of a key):

| goal over the list | written, `S` = 4 | built | written, `S` = 32 | built |
|---|---:|---:|---:|---:|
| none | 7 | 31 | 7 | 171 |
| `memberchk(K, L)` as a condition | 16 | 40 | 44 | 208 |
| `nth0(K, L, N)` | 18 | 46 | 74 | 270 |
| `aggregate_all(count, member(K, L), N)` | 13 | 37 | 41 | 205 |
| `aggregate_all(count, ( member(Y, L), Y > K ), N)` | 29 | 61 | 169 | 397 |
| `foldl(st, L, K, N)` | 34 | 67 | 230 | 459 |

Trying a written list's items costs, op for op, what a helper with a clause for
each item does. For a long table of constants, facts with a key are cheaper: one
read, not an op an item.

Tests: `WrittenListTest` in `tests/test_ptx_rows.py` (26 predicates against SWI
through the oracle and against plain SWI; the same circuit from the three places
a list can be written; widths from 0 to past the list, with a failure or an error
after it; empty lists beside integers and pairs in both orders; both packings,
and junk in empty slots; the edges of the exact range; the exact count that
`max_items(N)` allows, after goals over `[]` too; lists that a helper makes before
it fails; ID status; resumed passes; random programs; refusals),
classifier cases in `tests/test_ptx_body_shape.pl`, `written_list_ops` in
`tests/test_ptx_row_lower.pl`; GPU check 33. `gpu_check.py` passed 33/33 on a GTX
1660 SUPER (driver 591.74) at 7ed17132c. That run compared answers and timed
nothing for this section.

## 11. An in-kernel loop

Designed Dec 21; dot reviewed it at e5f5719 and the edits are folded in
(11.7). **Exists**, with CPU parity and its GPU checks (now 20 and 21) passing on
the GTX 1660 SUPER at c6d2aef (11.8, 11.9). **[John]** asked
for a loop inside the GPU kernel (§9.4); dot agreed it comes after the
size limit (§9, #4541) as its own slice with its own review. §9.4 weighed
the idea and §8.9 has the costs of looping; this section picks a shape.
It comes after §10 (aggregates, #4543).
The threaded `op.step` of §9.5 stays out of scope **[dot]**.

### 11.1 Where the loop goes

Loop the **whole pass kernel** of §8.4 inside one row-kernel launch
(named prior launches stay their own kernels), with the §8.3 state kept
in registers instead of written out and read back. One trip
of the loop is one pass. Nothing about recursion is new: §8 already
resumes a recursion at a pass boundary, and its tests hold it to SWI and
to the pass model.

The **Circuit IR does not change**: `case.ops` stays straight-line, so
the other backends (JAX, PyTorch, native SWI, the parity CI) see the same
ops as for host passes. The loop lives one level down, in `ptx_codegen`'s
instruction list (`Ir`), which only the PTX emitter and its CPU simulator
read. It gains two instructions:

- `("label", name)`, and
- `("bra", p, name)`, a branch taken when predicate `p` holds.

`simulate` gets a program counter and runs the same list as
`emit_row_ptx`, back branch and copies included, so the CPU tests check
the loop the GPU runs, not a model of it. The straight-line pass runner
(host passes, §8.5) stays the reference it is tested against **[dot]**.

### 11.2 One row-kernel launch

1. **Before the loop:** the row's inputs and the constants are loaded
   once (as now). Each state input register starts at 0, where the pass
   kernel loads it from the input array. A trip counter starts at 0.
2. **Each trip** starts as a fresh pass: `%first`, `%viol`, `%bad` and
   `%latch` are reset, then the pass kernel's body runs, then its status
   code (as `emit_row_ptx` computes it today).
3. **Go round again** when
   `status = incomplete ∧ resumable ∧ go ∧ trips < T`. First, on those
   rows only, check every carried value whose range is not proved
   (11.3); then copy every state output into its state input register,
   as a parallel copy (through temporaries, so no copy reads a register
   an earlier copy wrote), on those rows only: a row that leaves keeps
   its last trip's state inputs, which an output may read **[dot]**.
4. **After the loop:** store the head outputs and the status, once (and
   `trips`, on request, 11.4). There is no `resumable` output: no row the
   loop returns can be resumed (the `T` bullet below).

- **Only the declared state registers persist** across trips **[dot]**.
  Row inputs and constants are loaded once because no op writes them;
  every other value is computed afresh each trip, as in a fresh pass. A
  row leaves the loop at its first terminal trip (`fail`,
  `check_failed`, or `incomplete` that is not resumable), so its status
  is the first terminal one, as the op's device-side `where` keeps it
  for host passes (§8.5).
- **A latched row is not resumable**, in both modes **[dot]**. Today the
  emitter folds `%latch` (an `index_read` out of range) into
  `incomplete`, while `resumable` is computed from the sites alone, and
  the host retries on `incomplete ∧ resumable`. A row with both set
  would be retried, and the retry need not latch again, since a done
  site reads its output from the state. The kernel's `resumable` output
  becomes `resumable ∧ ¬latch`, for host passes too, as part of the
  build slice. No normal lowered walk is known to reach both, so a
  synthetic pass fixture pins it.
- `go` is one more input column, the op's `eligible` mask (inputs exact,
  no unknown ID, every prior launch fine), computed on the device, so no
  sync. Every row runs trip 1; only eligible rows run more, as only they
  are retried now **[dot]**. The op's composition decides the others
  whatever the kernel returns.
- `T`, the most trips, is `max_passes_needed` for the chosen body,
  computed as in §9.3, and at most 2^24, so the f32 trip counter is
  exact **[dot]**. A valid row can finish on trip `T`; what it cannot
  do is still need another trip there **[dot]**. A row that did would end
  `incomplete` and **not** resumable: the loop returns no state and
  there is no resume call, so it must not look retryable **[dot]**.

### 11.3 Ranges at the back edge

The lowerer drops a range check when a value's interval proves it passes
(module docstring of `ptx_codegen.py`). With a loop, the interval assumed
for a state input on trip 1 must also hold for what the previous trip
wrote. The pass kernel assumes the declared grids (`phase` 0 to 2,
`level` 0 to `K + 1`, the values ±2^24), and host passes rely on the same
thing when they feed a pass's state into the next.

Those grids hold by construction in `site_resumed`: `phase` is
`2·DoneR + 2·OkDone + SuspT` with the three exclusive. The lowerer's
interval for that sum is wider (0 to 5), so it cannot prove it.

So the back edge **checks, and never clamps** **[dot]**: for every
state pair whose next value's interval is not inside the input's grid,
a kept check runs on the rows taking the back edge, before the copy. A
bad state is then a terminal `check_failed` with its own check number,
not a different valid phase. `paranoid=True` checks every pair. The
checks sit after the body's own, so they never change which of the
body's checks is first.

### 11.4 The option, export and op

- **Option:** `loop(in_kernel)`, with the body chosen as for host passes:
  by `loop(passes(P))` or `loop(levels_per_pass(L))`, default the
  `passes(2)` body **[dot]**, or by `loop(max_ops(N))`, whose search (§9.2) is
  unchanged: the fewest passes that fit is the largest `L` that fits,
  which is also the fewest trips. If the single pass fits, it is the
  export, with no loop, as now. With no resumed site there is no loop.
  §9.1's rule that `max_ops` combines with no other `loop(...)` option
  gains two exceptions, `in_kernel` and `trips`, since neither fixes
  what the limit chooses; `trips` without `in_kernel` is an error.
- **Export:** `loop.in_kernel: {max_trips: T}`. `state_inputs` and
  `state_outputs` stay listed (they name the registers), but the kernel
  reads and writes no state columns, and has no `resumable` output.
- **`trips`** is opt-in telemetry (`loop(trips)`), one more output: the
  trips a row ran, counting the first trip every row runs, so a `go = 0`
  row reports 1 **[dot]**.
- **Op:** `RowPredicateOp` makes one row-kernel launch, after any named
  prior launches, with no read-back, and `checked()` adds nothing to it.
- **Default under a limit:** with `loop(max_ops(N))` and no mode given,
  the limit's pass body runs as this loop (§11.10).

### 11.5 What it costs

Each trip runs the whole body, every site's code under masks, and a warp
runs until its slowest row leaves (§8.9). For the walk (`K = 64`, three
sites in sequence), the worst row's straight-line work is the body times
`T`:

| `L` | Body ops (§9.2) | `T` (§9.3) | Body × `T` |
|---|---|---|---|
| 65 (single pass, no loop) | 5,740 | 1 | 5,740 |
| 33 | 3,345 | 4 | 13,380 |
| 22 | 2,278 | 7 | 15,946 |
| 17 | 1,793 | 10 | 17,930 |
| 8 | 920 | 25 | 23,000 |
| 1 | 241 | 193 | 46,513 |

Ops are a proxy for instructions executed, not a time. So a warp that
holds a worst-case pair does 2.3 to 8 times the single pass's work; a
warp whose rows all finish in one trip does less (3,345 at `L = 33`).
What the loop buys is a kernel the size of the pass body (cold first-call
latency, §9.3), complete answers in one row-kernel launch with no sync (what the
checked wrapper gives, without its read-back), and no state traffic or
relaunches. It is not a speed promise; the GPU check decides.

Two later steps cut the trip work, each only if the GPU check asks for
it:

- **Start independent sites in the same trip** (§8.5's later version):
  the walk's worst case drops from 4 to 3 trips at `L = 33`, for host
  passes too.
- **Skip a site's code when no row of the warp runs it**: a
  `vote.any` and a forward branch around the site's block, so a trip
  costs the blocks in use, not the whole body. It needs the emitter to
  know where each site's code starts and ends (markers in `Ir`), still
  with no change to the Circuit IR.

A loop per site in the Circuit IR, as §9.4 first sketched, is not
proposed: it is the larger change, and the steps above get most of its
saving.

### 11.6 Tests

- **Simulator** (the looped `Ir`): every row equals the checked wrapper
  with `max_passes ≥ T`, after the latch fix (outputs, status, `bad`, and
  the first failing check's number), and SWI wherever the checked
  wrapper does; `trips` equals the passes the checked wrapper used; dot's
  fixture (two depth-64 leaves under the root) takes 4 trips at
  `L = 33`; a `go = 0` row runs one trip and reports 1; no valid row
  still needs a trip at `T`; `paranoid=True` gives the same results.
- **Synthetic fixtures** **[dot]**: a pass that latches with a suspended
  site, against the corrected host wrapper (not retried, `incomplete`);
  an invalid carried `phase`, which ends `check_failed` with the
  back-edge check's number and runs no next trip; a pass-local value that
  would differ if it persisted across trips, which must not; and a row
  that finishes exactly on trip `T` (keeps its answer) beside a
  synthetic row that still wants a trip at `T` (terminal `incomplete`,
  not resumable).
- **PTX text:** one back branch, and the parallel copy covers exactly the
  declared state pairs.
- **GPU** (`gpu_check.py`, checks 20 and 21, numbered after slice 4's 17 to 19): parity with the
  simulator on a mixed batch and no sync in a warmed call; cold
  first-call latency with the cache off, at both JIT levels, for
  `L` = 33, 17 and 8; warmed time against the single pass and the
  checked wrapper on the same batch, with completion outside the timer,
  outputs checked and the timing order rotated (§9.3's conditions
  **[dot]**); `trips` per row and the warp maximum against the warp mean,
  which measures the waiting of 11.5.

### 11.7 dot's answers (Dec 21, on e5f5719)

1. *Where the loop goes:* in `ptx_codegen`'s `Ir`. It is a PTX execution
   choice for an unchanged pass body, not new Circuit IR semantics; the
   straight-line pass runner stays the reference.
2. *Back edge:* never clamp; check unproved carried values on the rows
   taking the back edge, before the copy, so a bad state is terminal
   (11.3). Only the declared state persists (11.2).
3. *Latch:* exclude a latched row from `resumable` in both modes, pinned
   by a synthetic fixture (11.2, 11.6).
4. *Default body:* `passes(2)` is reasonable for the opt-in option.
5. *`trips`:* opt-in telemetry, counting the first trip (11.4).
6. *`T`:* a row can finish on `T`, never still need another trip there;
   the cap case is not retryable (11.2). Say one row-kernel launch when
   priors are present. Then build CPU parity first; no merge.
7. *Recheck at dc2d03a:* go ahead with CPU parity, with the two test
   details now in 11.6 (the `T` pair, and the invalid `phase`'s check
   number with no next trip).
8. *Code review at 8a9ab81:* bound `max_trips` to 1..2^24, refused at
   construction, since the f32 counter stops counting past it; copy the
   state only on the back edge, so a row that leaves keeps its state
   inputs; and before the timing sweep, run check 17 with a warmed batch
   on a non-default stream with queued work mixing a row that finishes
   on the cap, one still pending there, and a bad ID.

Out of scope here: the threaded `op.step` (§9.5) and a trip cap per
launch (§9.4's `in_kernel(T)`).

### 11.8 What exists

- `ptx_codegen.py`, "In-kernel loop": the `Ir` instructions of 11.1
  (`label`, `bra`, `mov`, `reset_checks`, `viol_none`, `get_latch`),
  emitted by `emit_row_ptx` and run by `simulate` with a program counter;
  `latch_resumable` (the latch fix, used for host passes too) and
  `loop_program` (11.2 and 11.3). `CircuitProgram` keeps the lowerer's
  ranges (`iv`) for the back-edge test.
- `ptx_row_lower.pl`: `in_kernel_option/3` and `in_kernel_export/3`
  (`loop(in_kernel)`, `loop(trips)`; JSON `in_kernel`, `trips` in
  `scripts/ptx_rows.pl`); the export's `loop.in_kernel` is
  `{max_trips, trips}`.
- `ptx_rows.py`: `RowPredicate` builds the looped program and the `go`
  input; `run_cpu` makes one simulated launch and reports `trips` as
  `passes`; `RowPredicateOp` makes one row-kernel launch, `last_trips`
  holds the trips; `RowPredicate(..., paranoid=True)` keeps every check.
- Tests (`tests/test_ptx_rows.py`): `InKernelLoopTest` (options and
  export; parity with the checked wrapper at `T`, trips included, and with
  SWI, for bodies `passes(2)`, `levels_per_pass(1)` and `max_ops`, with
  rows that finish on `T`; dot's fixture in 4 trips; the capped row
  terminal beside one that needs exactly the cap; `paranoid` the same;
  `go = 0` one trip; the walk's six back-edge checks and the copy),
  `SyntheticLoopTest` (the latched row, the invalid carried value with the
  back-edge check's number and no next trip, a pass-local value that does
  not persist, an output reading `s_in` keeps the last trip's value on
  exit, `max_trips` at 2^24 accepted and past it refused),
  `TorchInKernelTest`, and two plunit tests. Mutations that drop the
  back-edge checks, the latch fix, the bound on trips or the guard on the
  copy each fail a test. Dropping the per-trip reset fails none, as expected: a row that
  goes round has no failed check and no latch.
- GPU checks 20 (with dot's mixed batch at a cap of 3) and 21 in
  `examples/ptx_rows/gpu_check.py`, with the measurements of 11.6. They
  were checks 17 and 18 at c6d2aef, before slice 4's checks took those
  numbers.

### 11.9 Measured

GPU checks at c6d2aef on John's PC: `PTX_ROWS_GPU PASS 18/18` (GTX 1660
SUPER, WSL2, driver 591.74, torch 2.13; the GPU idle, no other compute
process; PR comment 7899389855). Check 17, now 20, passed for all three bodies,
with dot's mixed batch at a cap of 3.

Cold first call with the driver cache off (JIT compile and first
launch, not compile time alone):

| Kernel | Ops | `T` | Default JIT | JIT level 1 |
|---|---|---|---|---|
| In-kernel, `L = 33` | 3,345 | 4 | 20.58 s | 5.47 s |
| In-kernel, `max_ops(2000)` | 1,793 | 10 | 1.19 s | 2.16 s |
| In-kernel, `max_ops(1000)` | 920 | 25 | 0.54 s | 0.85 s |

The host-pass kernels of the same size in check 16 took 3.68 s and
1.70 s at 1,793 ops, and 0.34 s and 0.45 s at 920. So the cold ordering
varies with the body and the JIT level **[dot]**: the in-kernel loop was
faster cold at 1,793 ops on the default JIT and slower at 920 ops on
both.

Warmed, one batch of 20,000 walk rows on a 255-node tree, CUDA-event
medians of 7 rounds in rotated order, every mode's outputs checked equal
to the single pass outside the timed region:

| Body | Checked wrapper (host passes to `T`) | In-kernel loop |
|---|---|---|
| Single pass (5,740 ops) | 2.23 ms | |
| `L = 33` | 4.27 ms | 4.10 ms |
| `max_ops(2000)`, `L = 17` | 4.83 ms | 3.28 ms |
| `max_ops(1000)`, `L = 8` | 6.53 ms | 3.32 ms |

Trips per row, and the waiting of 11.5 (each warp's most trips over its
mean):

| Body | Mean | Most | Warp max / mean | Warp max, mean over warps |
|---|---|---|---|---|
| `L = 33` | 1.81 | 3 | 1.67 | 3.00 |
| `max_ops(2000)` | 3.54 | 6 | 1.51 | 5.32 |
| `max_ops(1000)` | 8.03 | 14 | 1.59 | 12.67 |

At the 1,000-op budget both modes finished the same batch with the same
920-op body: the in-kernel loop in one row-kernel launch took 3.32 ms,
the checked wrapper 6.53 ms. Size and completeness tie between them;
warmed time is the in-kernel loop's win **[dot]**. At `max_ops(2000)`
it was 3.28 against 4.83 ms. At `L = 33`, 4.10 against 4.27 ms is a
small observed difference, not a firm speedup **[dot]**. The unrolled
single pass was the fastest warmed, at 2.23 ms. No row needed `T` trips
(most 3 of 4, 6 of 10, 14 of 25). The warp ratio of 1.5 to 1.7 is a
proxy for the work a warp waits for, not measured stall time **[dot]**.
One machine, one batch and one tree, so this says how the modes compare
here, not in general.

### 11.10 The default under a size limit

**[John]** (Dec 22): with the measurements of 11.9, make the in-kernel
loop the default when a size limit forces passes. dot reviewed the plan
before code.

- **What changes:** `loop(max_ops(N))` with no mode given behaves as if
  `loop(in_kernel)` were given. §9.2's search is unchanged: a single pass
  that fits is still the export, with no loop, and a predicate with no
  resumed site is still refused. The body the search picks is the same,
  and the export is the explicit `loop(in_kernel)` export, dict for dict.
- **Why:** 11.9, on the GTX 1660 SUPER, at the same body: 3.28 against
  4.83 ms at `max_ops(2000)` and 3.32 against 6.53 ms at `max_ops(1000)`
  for the checked wrapper, warmed, with the same answers. One machine
  and one batch; the opt-out stays for the cases where host passes are
  the better fit.
- **Opt-out:** `loop(host_passes)`, JSON `in_kernel: false`, keeps §9's
  host passes, and its export equals the default's without
  `loop.in_kernel`. It needs `max_ops` (a fixed schedule is host passes
  already, and alone it picks no body), and with `loop(in_kernel)` or
  `loop(trips)` it is a domain error. JSON `in_kernel` absent, `true` and
  `false` are three cases; any other value is refused by the CLI.
- **Fixed schedules stay host passes** **[dot]**: `passes(P)` and
  `levels_per_pass(L)` are explicit choices, and they are the forms a
  model's loop threads (§9.5).
- **`trips`** with `max_ops` alone now asks for the loop's trips output.
- **The trip counter:** `T` must be at most 2^24 (11.2). Past it, the
  default falls back to host passes, and an explicit `loop(in_kernel)`,
  or `trips` under the default, is refused with
  `in_kernel_trips(max_trips(T), most(16777216))` **[dot]**. The plunit
  tests check the boundary on a synthetic export, without running trips.
- **Runtime pass caps** **[dot]**: the loop's trips are compiled in, so
  `RowPredicate.run_cpu(passes=)`, `RowPredicateOp.run(passes=,
  max_passes=)` and `checked(max_passes=)` are refused on an in-kernel
  export (they were ignored before), and `default_max_passes` is 1.
  `MethodChain` passes no cap to such a device method; rows the loop
  leaves `incomplete` move to `host(swi)` as before.
- **Migration:** under `max_ops`, a caller now gets a complete row-kernel
  launch, not a pass kernel whose state it can carry through a model's
  loop. A caller that wants host passes, a short cap, or the state lowers
  with `loop(host_passes)` (JSON `in_kernel: false`).
- **Long launches:** there is no trip cap per launch (§9.4's
  `in_kernel(T)` stays out of scope). A launch runs until its slowest
  warp leaves, up to `T` trips, so on a display GPU with a driver
  timeout (WDDM's default is 2 s) a large batch can take too long. Use
  smaller batches or `loop(host_passes)` there **[dot]**.
- **Tests:** `DefaultInKernelTest` and `TorchDefaultInKernelTest` in
  `tests/test_ptx_rows.py` (the default equals the explicit export and its
  PTX; the opt-out differs only in the mode; a single pass that fits is
  the same under every mode; fixed passes stay host passes; JSON absent,
  `true` and `false`; trips and the refusals; pass caps refused and the
  short cap kept through the opt-out; parity with host passes and SWI at
  `max_ops(400)` and `max_ops(2000)`), the option and trip-bound tests in
  `tests/test_ptx_row_lower.pl`, and the chain under a limit in
  `tests/test_ptx_method_policy.py` (by default one launch, with the host
  finishing the rows past the bound, and with the opt-out). The §9 tests
  of host passes (`BudgetTest`, `test_budget_checked_default`) and GPU
  checks 15 and 16 now give `in_kernel: false`.

## 12. Predicates called together

**[John]** (Dec 24): do more than one thing at once in the GPU, within its
space. The design is
[PTX_SHARED_BUDGET_DESIGN.md](PTX_SHARED_BUDGET_DESIGN.md) (#4611): separate
kernels take turns on the card, so what a group can save first is repeated
work. This is its step 2, one launch of a prior that several predicates
need. A limit on the group's size comes later, if a group needs one.
**Exists**, with parity on the simulator and on the GPU (§12.4).

### 12.1 The declaration

```prolog
:- ptx_group(ancestry,
       [near(a, b, k, _), weighted_distance(a, b, w, _)],
       []).
```

- **An input is a column name.** The same atom in two members is the same
  column, row by row, so this group is called on `a`, `b`, `k` and `w`.
- **An output is a variable of its own.** Giving one to another member, or
  the same one twice, is refused: the group does not unify.
- **The predicates don't change.** Each member keeps its clauses, its
  `ptx_predicate/2` declaration and its method list.
- **Refused:** any group option, so that a size limit written here can't be
  ignored; a column that two members declare with different types
  (`inputs([a-node, ...])`); `tree_distance/3` as a member, since it is the
  launch the members share; a member with no inputs, which has no rows; and a
  group with a member whose own plan is refused.

### 12.2 What is shared

Both members above start with `tree_distance(A, B, D)`, a named kernel of
its own (S6). Alone, each launches it. The group launches it once when all
of these are the same **[dot]**:

- the compiled kernel (its PTX text and initial values);
- its tables' contents, frozen when the group is built;
- for each argument, the column and the ID domain it is checked against.
  The op replaces an ID outside the domain before the launch, so another
  domain is another launch.

The match is made once, from a copy of the plan. No tensor is hashed or
compared, so a call still reads nothing back. What the match rests on is
kept in tuples and read-only mappings, and every call checks that none of it
was replaced since, on the simulator too; a changed group is refused. That
guards the match, not every internal change: the lowered programs that the
simulator runs, and the uploaded tables, must not be written in place. The
prior's op is built for the member's own target and PTX version and must be
the planned kernel. `[near(a, b, k, _),
weighted_distance(b, a, w, _)]` makes two launches: the distance is the
same, but the position of a bad ID is not.

Launches that differ only in their columns still use one compiled kernel and
one copy of its tables.

The match covers the priors of one lowered method per member. A method list
holds at most one, with the host last, so this only refuses a plan edited by
hand. Lists with several lowered methods would need a match for each
**[dot]**.

### 12.3 What is not shared

- **Each member composes its own row:** its input checks, its first failure
  in its own order, its own positions for a bad ID, its own kernel, outputs
  and status. Only the prior's raw outputs and status are reused, and a
  member never writes to them.
- **Each member has its own host tier.** Rows that one leaves `incomplete`
  go to SWI for that member only.
- **Nothing is kept between calls.**
- **Streams are the caller's.** Everything in a call runs on the current
  stream. Tables are kept from call to call and may be used on another
  stream than the one they were made on, so each use records the stream
  (`record_stream`): freed early, their memory waits for that work. This
  holds for the single-predicate ops as well.
- **A recursion written as clauses**, such as the parent walk, is part of
  each member's own kernel, so two members that call it still do it twice.

### 12.4 What exists

- `ptx_group.pl`: `ptx_group/3` and `ptx_group_plan/5`;
  `swipl scripts/ptx_rows.pl group` writes the plan as JSON.
- `wam_circuit_py/ptx_group.py`: `MethodGroup` matches the launches
  (`launches` lists them, with the members that read each) and runs on the
  simulator. `MethodGroupOp(columns)` is each member's no-sync op, all on
  the caller's stream, `checked` adds the host tiers, and `preload(device)`
  compiles every kernel and uploads every table ahead of the first call.
- Tests: `tests/test_ptx_group.pl` and `tests/test_ptx_group.py`. Every
  member's results in the group equal the ones it gives alone, on the
  simulator and on CPU tensors, with the launches counted: equal and
  different columns, a prior that fails on some rows after or before a
  member's own inputs do, two priors in either order, another table or ID
  domain, each thing the match rests on changed after it, host fallback for
  one member, and inputs changed between calls.
- `examples/ptx_rows/gpu_check_group.py`: the GPU parity, no-sync and stream
  checks, one that drops the group while two streams still have its work
  queued, and a warmed timing against the members one by one. **Measured**
  on the GTX 1660 SUPER under WSL2 (6b976d1, Dec 25): 5 of 5 pass. With
  `record_stream` left out (`--control`), the tables' memory was handed out
  again while both streams still waited, so the check can see an early free.
  The overwriting ran only after both, so no wrong result was seen from one.

The same run timed the group against its members one by one, on a tree of 7
nodes, with 2 prior launches in place of 4 (median of 7, range):

| Rows | Group | Members one by one |
|---|---|---|
| 20,000 | 3.78 ms (3.68 to 3.97) | 3.98 ms (3.87 to 4.20) |
| 262,144 | 4.78 ms (4.75 to 4.99) | 5.92 ms (5.85 to 6.07) |

One group, one small tree: the saving is the launches left out, so it grows
with the prior's share of the work.
