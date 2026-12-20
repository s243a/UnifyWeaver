# Addendum: definitions, representations and method policies for PTX predicates

Status: proposal, docs only. Nothing here is implemented. It extends
[PTX_PREDICATES_PROPOSAL.md](PTX_PREDICATES_PROPOSAL.md) (#4495) using what
the first slice (#4498, exact tree distance) showed.

Where the ideas come from:
- **[John]** marks John's ideas.
- **[dot]** marks dot's review notes.
- **Open:** marks open questions.
- Anything unmarked is a description of code that exists today, with the
  file named.

## 0. What exists today

Writing this down first, because two descriptions of #4498 were wrong.

- **#4498's op doesn't walk parents on the GPU.** The host walks the
  parents once and builds a padded, root-first ancestor row for each
  node. The kernel reads the two rows of a pair and counts the columns
  where they hold the same non-zero node. That count is
  `depth(LCA) + 1`. The circuit uses only existing Circuit IR ops
  (`affine`, `reglu`, `boolean`, `index_read`). It comes from a builder
  written for this one predicate (`ptx_tree_distance.build_case`), not
  from the WAM.
- **Main already has a set of ancestry lowerings.**
  `src/unifyweaver/targets/wam_circuit_ancestry.pl` lowers ancestry
  questions to Circuit IR by several strategies (`anc_lower/4`):
  - `walk(I)` and `walk_runtime`, `chain`, `csr` and `lift`: each answers
    `ancestor_at(Node, I)`, the ancestor `I` hops up, by an unrolled
    parent walk, padded or packed chain tables, or binary lifting. None
    is a two-node distance walk, and none reports running out of budget:
    the hop count is bounded by construction;
  - `interval` and `walk_is_ancestor`: `is_ancestor(A, Node)`;
  - `count_dot` and `tree_dist`: two-node questions. `tree_dist(table)`
    is the same count-of-agreeing-ancestors construction as #4498, but
    it treats NONE (0) as a virtual super-root rather than reporting a
    bad ID. Its inputs are declared on the grid `0..N`.

  Its declarative spec is ordinary Prolog: `anc_spec_shared/4`,
  `anc_spec_depth/3` and `anc_spec_dist/4`. #4498's builder repeats
  `tree_dist(table)` in Python, with ID checks added. They should
  converge, and §6 says how to check that first.
- **The WAM can already compile to Circuit IR.**
  - Route: `wam_circuit_target:compile_predicate_to_circuit/3` lowers a
    predicate's WAM code to a step circuit. One evaluation is one WAM
    instruction.
  - State: the machine state lives in tables (heap, registers,
    environments, code, PDL) and wires (`p`, `cp`, `e`, `heap_top`,
    `done`, `fail`, `incomplete`), carried from step to step.
  - Budget: `max_steps(N)` bounds the steps. Every runner stops at the
    budget and latches `incomplete`: `cir_run_steps_ops/5`,
    `evaluator.evaluate_steps`, `TorchCircuit.run_steps` and
    `PtxCircuit.run_steps`. None of them can resume.
  - Choice points: predicates with more than one clause raise
    `wam_circuit_unsupported/2`, and so does any
    `try_me_else`/`retry_me_else`/`trust_me`/`switch_on_*`. There is no
    trail.
- **#4493's PTX backend has two kinds of kernel.**
  - The **state kernel** carries per-state tables and allows table writes
    (`slot_assign`), which a WAM step needs. It owns its device buffers,
    and `step_batch` copies the state through the host on every step.
  - The **row kernel** added by #4498 (`emit_row_ptx`) works on PyTorch's
    memory and stream, but its tables are shared and read-only, so it
    refuses `slot_assign`. A WAM step can't run on it.

## 1. Keep three things apart [dot]

1. **The definition:** ordinary Prolog clauses that say what the
   predicate means. It is the reference, run by SWI-Prolog, that every
   method is checked against. It is also what the WAM tier compiles.
   **[John]**
2. **The argument declarations:** how each argument is represented on the
   device (§3).
3. **The method policy:** which implementations the compiler may choose,
   in which order, under which limits (§4). **[John]**

Today's `ptx_predicate/2` declaration mixes the second and third: `inputs`
and `tables` describe representation, while `bound(max_depth(64))` limits
one method. The definition is absent, because the builder hard-codes it.

## 2. The definition

For tree distance over a loaded tree given as `root/1` and `parent/2`
facts, in the form of `wam_circuit_ancestry.pl`'s spec. The definition
enforces the same input contract as the op **[dot]**. Otherwise
`anc(X, X)` alone would make `tree_distance(999, 999, 0)` succeed for a
folder 999 that doesn't exist, and the SWI reference would accept an
answer the GPU rejects.

```prolog
% The loaded tree: exactly one root, and every other node has exactly
% one parent fact, whose parent is itself a node.
node(X) :- root(X).
node(X) :- parent(X, _).

% Checked once, when the tree is loaded. Reaching the root is not
% enough: with two parent facts for one node, anc/2 below would count
% shared ancestors twice [dot].
valid_tree :-
    findall(R, root(R), [Root]),                    % exactly one root
    \+ parent(Root, _),                             % the root has no parent
    forall(( node(X), X \== Root ),
           findall(P, parent(X, P), [_])),          % one parent fact per non-root
    forall(parent(X, P), ( node(P), X \== P )),
    forall(node(X), reaches_root(X)).               % no cycles, one tree

anc(X, X) :- node(X).                               % reflexive ancestor
anc(X, A) :- parent(X, P), anc(P, A).

depth(X, D)     :- aggregate_all(count, anc(X, _), K), D is K - 1.
shared(A, B, C) :- aggregate_all(count, (anc(A, X), anc(B, X)), C).

tree_distance(A, B, D) :-
    node(A), node(B),
    depth(A, DA), depth(B, DB), shared(A, B, C),
    D is DA + DB - 2 * (C - 1).

% The op's contract per row: an unknown ID is a bad row, never a distance.
% The bad codes match #4498's op (1: A unknown, 2: only B unknown).
tree_distance_row(A, B, R) :-
    (   \+ node(A) -> R = bad(1)
    ;   \+ node(B) -> R = bad(2)
    ;   tree_distance(A, B, D) -> R = dist(D)
    ).
```

(`reaches_root/1` walks parents from `X`, at most `N` steps, and succeeds
at the root.)

A graph where a node has more than one parent is not a tree, so
`valid_tree` refuses it and `tree_distance` gives it no answer. Such graphs
need a graph method instead, such as a Laplacian (effective-resistance)
solve, or a version of the common-ancestor method that allows several
parents. They compute different distances there; see
[TREE_DISTANCE_POTENTIALS.md](TREE_DISTANCE_POTENTIALS.md). Both are out of
scope for this addendum. A runnable copy of this definition is in
`examples/ptx_tree_distance/tree_distance_definition.pl`, and
`tests/test_ptx_tree_definition.pl` checks it: it accepts a valid tree,
answers rows as above, and refuses two roots, a cycle, a parent that isn't
a node, a parent fact for the root, and a node with two parent facts
(`root(1)`, `parent(2, 1)`, `parent(3, 1)`, `parent(3, 2)`).

Every method in §4 must be tested against `tree_distance_row/3`, the way
#4498's tests compare every version with the SWI oracle. Those tests must
include rows with unknown IDs, which must come back as the same `bad`
code through the op's wrapper. They must also include trees that fail
`valid_tree` (as in the definition's own test), which must be refused when
they are loaded, not answered. #4469's oracle already
raises `existence_error(tree_node, X)` for an unknown ID, and #4498's
`prepare_tree` refuses a malformed tree, so this writes down a contract
both already follow.

**Open:** the WAM circuit can't compile these clauses today. `anc/2` and
`parent/2` have more than one clause. The circuit's instruction subset
(`supported_item/1` in `wam_circuit_target.pl`) also has no
`builtin_call`, so `is/2`, comparisons and `aggregate_all/3` are all
outside it. §5 lists what that tier needs.

## 3. Argument declarations

### 3.1 Node IDs: type and range, with separate offset checks [John, dot]

```prolog
arg(a, node_id(range(1, 1000000), storage(int32))).
arg(b, node_id(range(1, 1000000), storage(int32))).
```

Today the range isn't declared. `N` comes from the `parent/2` facts, and
IDs travel as float32, which holds integers exactly only up to 2^24. Two
values must each fit, and they are checked separately:

- **The ID itself.** It must fit its storage type, so `N ≤ 2^24` in the
  float32 path, or `N ≤ 2^31 − 1` for int32.
- **Derived offsets.** The `paths` table is read at
  `(id − 1)·(max_depth + 1) + k`, so `N·(max_depth + 1)` must fit too.
  In the float32 path this limit binds first: 2^24 / 65 gives 258,111
  nodes at `max_depth` 64. A million nodes at depth 64 is about 65
  million entries, which fits int32 offsets.

With the range declared, the compiler can pick the offset width (float32
when it's exact, int32 or int64 otherwise) and refuse an oversized tree
before launch. #4498 now does the second half for the float32 path:
`ptx_tree_distance.max_nodes(max_depth)` refuses a larger tree when the op
is built. Before that change, such a tree built and then failed every row
at run time. Integer offsets in the kernel are later work.

### 3.2 External IDs become dense rows: interning at the GPU boundary [John, dot]

Real node IDs are sparse numbers (Pearltrees IDs like 90423930) or strings.
The kernel should only see dense rows `1..N`, 4 bytes per node reference.
The reverse map and the titles stay on the host, so results can be turned
back into readable folder names.

This is the same move as interning atoms in the hybrid WAM targets
**[John]**: swap names for dense integers at the boundary, keep the table
on the host, and translate back on the way out. Here the atoms are node
IDs and the boundary is the GPU. The declaration would name the external
type and the mapping:

```prolog
arg(a, node_id(external(pearltrees_id, int64),
               intern(wam_circuit),            % identity
               rows(order(topological), local_to(tree_handle)),
               range(1, 1000000), storage(int32))).
```

**Reuse the circuit target's interner for identity, not for row numbers**
**[John, refined by dot]**. The interner holds each node's canonical
identity, so the WAM tier and the GPU kernels agree on *which* node is
meant. `wam_circuit_target:intern_constant/4` assigns IDs from 1 in
first-seen order and keeps them as `Const-Id` pairs in the circuit's
`constants` list (`intern_functor/4` does the same for functors). The WAM
circuit stores a constant cell as tag CON with that ID.

What is shared is the canonical identity, meaning the constant itself
(the external ID) **[dot]**. The intern *number* belongs to one circuit
build, since it depends on what that build saw first, so it can't be
stored and reused across builds either.

The intern number need not equal the GPU row number **[dot]**:

- **The orders differ.** Intern IDs follow insertion order. The kernels
  need dense rows `1..N` with each parent before its child: #4498's
  `prepare_tree` and the ancestry module's `anc_forest_from_parents/2`
  both require it. Where the two orders differ, a small translation table
  maps between them at the tier boundary only. It is keyed on the
  canonical identity, so it never stores one build's intern numbers.
- **Rows are local to one loaded tree.** A row number means something only
  for the tree it was built from. Tie rows to a tree handle that carries a
  version, such as a hash of the parent table. The op then refuses rows
  from another handle, so a rebuild can't silently send an old row number
  to the wrong folder. Only the external IDs persist across rebuilds.

The gaps:

- **Translation and handles.** Neither exists yet. #4498's op takes rows
  `1..N` with no handle check.
- **Handles must cover the mapping, not just the shape** **[dot]**. A hash
  of the parent table alone can't tell two loads apart when they have the
  same tree shape but map external IDs to rows differently. Either bind
  the handle to both the parent table and the external-ID → row map, or
  give each load a fresh opaque handle.
- **Export.** `wam_circuit_json.pl` writes decls, state and ops, but no
  constant table, so Python sees bare IDs. The interning table must be
  exported with the tables (as a host-side `external_id → row` map plus
  its inverse).
- **Other targets.** No interning module is shared across WAM targets.
  Haskell (`intern_atom/2`, reserved IDs 0..15), LLVM, Go, Rust (at run
  time), C (pointer-canonical, not integer) and others each intern their
  own way. Matching IDs across all of them is out of scope here. This
  addendum only asks that the circuit tier and the PTX kernels agree on
  identity.

### 3.3 Embeddings stay upstream [dot]

Embeddings and their dimension reduction belong to the model that
*proposes* node IDs, such as the student models and projections being
tested elsewhere. Turning an embedding into a node ID is approximate, and
it happens outside the op. The op's contract is: given two valid IDs, the
answer is exact, whichever method runs. An ID outside the explicitly
declared range is refused on the host before launch. An ID inside the range
that names no node comes back as `bad`, as today.

## 4. Method policy [John], ordered per dot

```prolog
methods(tree_distance/3, [
    ancestor_rows(dense,  [max_memory_mb(1500)]),
    ancestor_rows(sparse, [max_depth(64)]),
    parent_walk([max_iterations(64)]),            % future GPU tier
    wam([step_budget(10000), heap_size(4096), resumable])
]).
```

How the compiler uses it:

- **Choose dense or sparse up front** from memory and batch shape. Both
  are known before launch, so no rows are handed between these two.
  - **Dense:** the `N × N` ancestor matrix, where `M[S]·M[S]ᵀ` gives every
    pair of a node set at once.
  - **Sparse:** padded ancestor rows, `O(max_depth)` per pair, which is
    #4498's kernel.

  #4498's CPU comparison shows why both are worth having. The dense
  per-pair form slows as `N` grows, from 1.5M to 0.026M pairs/s between
  255 and 16,383 nodes. All-pairs by matrix product reaches 12–55M
  pairs/s. The padded rows hold steady at about 3.5–4M pairs/s on CPU.
  As dot notes, the GTX 1660 SUPER results are evidence for #4498's op on
  the cases they ran. They say nothing about the tiered chain proposed
  here, which doesn't exist yet.
- **The parent walk is the low-memory middle tier** **[dot]**. It needs
  only `parent` and `depth`, `N` entries each, instead of
  `N·(max_depth + 1)`. It costs `O(depth)` dependent reads per pair.
  - **Reusable now:** the ancestry module's `walk(I)` and `walk_runtime`
    supply the read machinery: guarded `parent` reads, and NONE as an
    absorbing row so every read stays in range.
  - **Missing:** they answer `ancestor_at(Node, I)` for one node, so the
    two-node distance logic is new. Lift the deeper node to the other's
    depth, then step both until they meet, counting the steps. So is the
    status handling: a row whose walk passes `max_iterations` must report
    `incomplete`. Today the hop count is bounded by construction, so
    nothing reports it.
  - **Derived from clauses (slice 3 of PTX_PREDICATE_BODIES.md):**
    `examples/ptx_rows/tree_walk.pl` writes this tier as Prolog, and the
    row lowering unrolls it to its bound, with `incomplete` past it. It
    is checked against §2's `tree_distance_row/3` and refuses trees that
    fail `valid_tree/0` when they load. Not yet in a method list or the
    tier chain.
- **Only valid, unfinished rows move on.**
  - Invalid IDs are answered as `bad` by the first tier and never
    forwarded **[dot]**.
  - A row with status `incomplete` goes to the next tier.
  - A row with `check_failed` is an exactness failure. That means a
    preflight missed something, so it is reported, not forwarded.
- **Rows are gathered on the device.** Each tier's per-row status tensor
  (already on the device in #4498) selects the rows for the next tier. The
  answers are scattered back into the caller's output tensors.
- **Every method must be checked against the definition** (§2), with a
  test per method, not at run time.

## 5. The WAM tier: resumable fallback

The route exists: clauses → WAM → Circuit IR step → #4493's PTX state
kernel. The WAM tier is that route, called from the PyTorch op for the rows
the other tiers left unfinished **[John, dot]**. What it needs:

1. **Facts and multiple clauses.** `parent/2` facts and the two-clause
   `anc/2` are rejected today. The cheaper fix is to lower fact
   predicates to resident tables read with `index_read`, as the ancestry
   module does, rather than to clause code. Choice points for the rules
   (`try_me_else` and friends, plus a trail) are the general fix, and the
   larger one.
2. **Arithmetic and counting.** The circuit target accepts get/put/set/
   unify instructions, `call`/`execute`, `allocate`/`deallocate` and
   `proceed`, but no `builtin_call`. Exact integer `is/2` and comparisons
   map naturally onto `affine` and `boolean` ops, so they are the first
   builtins to add. For `aggregate_all(count, ...)`, either add it, or
   write the WAM-tier definition with an explicit accumulator: walk to the
   root counting steps, then walk both nodes to equal depth and step
   together until they meet. That definition must itself be checked
   against §2's clauses.
3. **Resume.** At the step budget, runners set `incomplete` and the halt
   check latches it. Resuming needs a distinct status (call it
   `budget_out`) that the outer loop clears before relaunching, with the
   state left live. Only rows still in `budget_out` are relaunched.
4. **Capacity is not budget** **[dot]**. Relaunching extends the step
   budget, but it can't fix a heap, register file or PDL that is too
   small (`heap_size` defaults to 32 cells). A row that runs out of
   capacity needs its own status, so it is reported rather than
   relaunched forever. **Open:** whether the op should then rebuild with
   a larger declared capacity.
5. **Per-row state in the caller's memory.** The state kernel owns its
   buffers and copies through the host each step. The WAM tier needs the
   row kernel's borrowed-memory interface with *per-row* writable tables.
   That is `rows × (heap + registers + environments + PDL)` floats on the
   device, and many launches: one WAM instruction per launch, and a
   depth-64 walk is hundreds of instructions. It is the general but slow
   tier, for the few rows that reach it.
6. **Identity and translation** (§3.2): rows handed to the WAM tier are
   translated to intern IDs, under the same tree handle, so they mean the
   same nodes.

**Open:** run several WAM steps per launch, with an in-kernel loop up to a
per-launch budget, to cut launch overhead. That is a codegen change to the
state kernel. The proposal's §2 item 3 kept the first slice to one
straight-line step.

## 6. Why #4498 used a builder, and what to do about it

- **The slice's job was the PyTorch interface:** borrowed memory, the
  caller's stream, per-row status and the gradient stop. That is the part
  #4495 said was new work. The proposal's §2 calls the direct route
  preferred and the WAM route the fallback.
- **The WAM route couldn't have run it.** `parent/2` has many clauses, and
  a WAM step writes tables, which the row kernel refuses.
- **I didn't reuse `anc_lower(tree_dist(table), ...)`, and should have.**
  Suggested follow-up, in this order **[dot]**:
  1. Adapt that lowering to #4498's row interface: inputs `a` and `b`,
     outputs `dist` and `bad`. Add the ID checks it lacks: it treats 0 as
     a virtual super-root and declares its inputs on `0..N`, while the op
     must report an unknown ID as `bad`.
  2. Export it to JSON, run it through `emit_row_ptx`, and check parity
     with #4498's builder and with `tree_distance_row/3` (§2) on the
     existing trees, unknown IDs included.
  3. Only then drop the Python builder. The spec clauses, the oracle and
     the circuit would then live in one place.

  Progress: steps 1 and 2 are done on CPU in #4498.
  `anc_lower_rows/4`, `scripts/anc_tree_dist_row_case.pl` and
  `TreeDistanceOp(lowering="ancestry")` give the builder's and SWI's
  answers on every pair of the test trees. The GPU parity check is
  `gpu_check.py` check 8, and step 3 waits for it.

## 7. Open questions

- How the definition, argument declarations and method policy are
  spelled. Separate directives, as in the sketches above, or options in
  one `ptx_predicate/2`?
- The ancestry module's other strategies (`csr`, `lift`, `interval`): are
  they further tiers in the policy, or alternatives within one?
- How the op reports which tier answered each row: a per-row tier
  tensor, or counts only.
- Whether `check_failed` should ever retry on a wider offset type, or
  always stop.
- Where the identity ↔ row table and the tree handles live, when several
  trees share one interner.
