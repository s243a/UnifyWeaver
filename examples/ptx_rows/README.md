# Row kernels compiled from clauses (slices 2 and 3)

Slice 2 of [PTX_PREDICATE_BODIES.md](../../docs/proposals/PTX_PREDICATE_BODIES.md)
(section 6, item 2). Until now only `tree_distance/3` had a PTX op, built by
a dedicated builder. Here a predicate's own clauses become a Circuit IR row
circuit and a PTX row kernel, when the body-shape classifier (#4515) accepts
them and every goal is a fact lookup, integer arithmetic, a comparison, an
if-then-else, a negation or a call. The data is synthetic.

The first predicate is [`near.pl`](near.pl):

```prolog
near(A, B, K, T) :-
    tree_distance(A, B, D),
    (   D =< K -> T = 1 ; T = 0 ).
```

`tree_distance/3` has a named method, so it runs first as its own launch
(#4498's kernel); `near/4`'s own kernel is the comparison and the
if-then-else.

Slice 3 (section 6, item 3) adds recursion with a declared bound. The
example is [`tree_walk.pl`](tree_walk.pl), the addendum's parent-walk tier
of `tree_distance/3` written as clauses instead of a hand-made kernel:

```prolog
walk_distance(A, B, D) :-
    node(A), node(B),
    depth_of(A, DA), depth_of(B, DB),
    walk(A, DA, B, DB, D).

depth_of(X, D) :- ( root(X) -> D = 0 ; parent(X, P), depth_of(P, D0), D is D0 + 1 ).

walk(A, DA, B, DB, D) :-          % step the deeper node, or both, until they meet
    (   A == B -> D = 0
    ;   ( DA >= DB -> parent(A, A1), DA1 is DA - 1, SA = 1 ; A1 = A, DA1 = DA, SA = 0 ),
        ( DB >= DA -> parent(B, B1), DB1 is DB - 1, SB = 1 ; B1 = B, DB1 = DB, SB = 0 ),
        walk(A1, DA1, B1, DB1, D0),
        D is D0 + SA + SB
    ).
```

Both recursions are bounded by `:- ptx_bound(PI, max_depth(64))` and
unrolled to it. It needs only the `root/1` and `parent/2` facts (`N`
entries), not ancestor rows. The tests check every row against SWI and
against the addendum's definition, `tree_distance_row/3`: rows whose nodes
are no deeper than the bound give the same distance or `bad` code, and the
others are `incomplete`.

## The pieces

| Step | File |
|---|---|
| Classify (S1 to S6, or refuse) | `src/unifyweaver/targets/ptx_body_shape.pl` (#4515) |
| Load the facts and run the classifier's load checks | `src/unifyweaver/targets/ptx_fact_load.pl` |
| Compile the clauses to a Circuit IR row case | `src/unifyweaver/targets/ptx_row_lower.pl` |
| The SWI answer each row must match | `src/unifyweaver/targets/ptx_row_oracle.pl` |
| Command line for both (JSON in, JSON out) | `scripts/ptx_rows.pl` |
| Row kernel, prior launches, PyTorch op | `src/unifyweaver/targets/wam_circuit_py/ptx_rows.py` |
| Tests | `tests/test_ptx_row_lower.pl`, `tests/test_ptx_rows.py` |
| GPU checks | [`gpu_check.py`](gpu_check.py) |

## Load checks run first

The classifier accepts some bodies only because of facts it cannot see,
and lists them as obligations: "`parent/2` has at most one fact per node",
"no node is both a root and has a parent" (what `valid_tree/0` checks).
`ptx_load_facts/4` runs every listed check on the loaded facts, and those
of each named callee, before anything is compiled. A failed check refuses
the load with the check and a witness, so no kernel is built on facts that
break one. The tables in the kernel are built from those same checked
facts, so loading new facts means lowering again, which runs the checks
again.

Slice 3 adds a check that is not the classifier's: `:- ptx_tree(root/1,
parent/2)` states that the facts form one tree, the addendum's
`valid_tree/0`: exactly one root, the root has no parent, one parent per
node, every parent a node other than the child, every node reaches the root
(no cycle), and the nodes are the dense rows `1..N` (so `N`, the node
count, is the ID domain). A tree that fails it is refused when it loads,
with a witness (`roots([1,2])`, `cycle([3,4])`, `not_a_node(parent(3,4))`,
...). The tests check that each refused tree also fails `valid_tree/0` in
SWI.

## What a row computes

Every goal runs under a 0/1 wire, "this goal runs", and ends in exactly
one of: success, a logical `fail`, or `bad` (an unknown ID reached a key).
Arithmetic reads every variable through `reglu(runs, x)`, so a goal that
does not run (an untaken branch, or a goal after one that failed) computes
on zeros and can't raise an exact-mode check. Lookups read at a safe key
(the key when it runs and is valid, else 1), so no read leaves its table.

- **S1 lookups:** a functional table keyed by one or two declared ID
  inputs (`:- ptx_id_inputs(near/4, [1, 2])`) is a dense table over the
  IDs `1..N`: a `present` column and one column per other argument. `N`
  comes from `ids(N)`, `:- ptx_id_domain(N)` or the named tree, never from
  the facts, and must be at most 2^24. Valid IDs with no fact are a `fail`
  of the lookup.
- **S2 arithmetic:** one op per expression node, so the ±2^24 checks see
  the values SWI computes. A product of two variables is
  `reglu(X, Y) − reglu(−X, Y)`.
- **S3:** if-then-else with the condition's own status; `\+`; several
  clauses as a first-answer chain, which the classifier has proved is the
  only answer.
- **S6:** rule callees are inlined. A named callee runs as a prior launch,
  for now only as a leading goal of a single-clause predicate.
- **S4 (slice 3):** a linear recursion with a declared bound
  `:- ptx_bound(PI, max_depth(K))` is unrolled: the first call of `PI` is
  level 0, a recursive call made at level `d` is level `d + 1`, and levels
  `0..K` are compiled. A recursive call at level `K + 1` that runs makes the
  row `incomplete`. `incomplete` is a status like `bad`: `\+` and the
  condition of an if-then-else pass it through unchanged (`\+` never turns
  an unfinished row into an answer, [dot] on #4528), and a recursion in a
  branch that is not taken never raises it. The SWI oracle counts the same
  levels and commits each call to its first answer, as the kernel's clause
  chain does.
- **ID columns (slice 3):** `:- ptx_table(parent/2, [key([1]), ids([2])])`
  declares that column 2 holds IDs. Its values are checked in `1..N` when
  the table is built, and a value read from it may be the key of a later
  lookup (the parent of the parent), with no run-time check.

Unrolling makes long straight-line kernels: the depth-64 walk is about
5,800 Circuit IR ops (an op already emitted with the same inputs is
reused). The CUDA driver's JIT takes minutes on such a kernel at its default
optimization level and seconds at level 1, so `RowPredicateOp` loads a
kernel of more than 2,000 ops at level 1 (`jit_opt_level`). A loop
lowering, with the kernel's size independent of the bound, is later work.

The host composes a row's result on the device, with no sync once the op is
warm (the first call per device loads kernels and uploads tables): a prior
launch's non-OK status or `bad` decides the row (its `bad` code mapped to
the caller's head position), else the own kernel's result stands. Inputs
are checked first, on the integers as given (no narrowing; unsigned
tensors wider than 8 bits are refused): a declared ID input that is not an
integer in `1..N` makes the row `bad` with its head position; any other
input that is not an integer within ±2^24 makes it `check_failed`. A bad
row is `ROW_OK` with `bad > 0` and outputs 0, as in #4498.

Not yet (refused with the reason): aggregates (S5), recursion without a
declared bound or with more than one recursive call per clause (the
classifier's refusals), keys that are neither declared ID inputs nor ID
columns, keys of more than two arguments, 2-D tables with `N·N > 2^24`.

## Running it

```bash
swipl -q -g run_tests -t halt tests/test_ptx_row_lower.pl
python3 -m unittest tests/test_ptx_rows.py -v       # CPU, PTX simulator
python3 examples/ptx_rows/gpu_check.py              # CUDA machine
```
