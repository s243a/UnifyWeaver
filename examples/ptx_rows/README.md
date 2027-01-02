# Row kernels compiled from clauses (slices 2 to 4, looped passes)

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
| GPU checks | [`gpu_check.py`](gpu_check.py); the in-kernel default under `max_ops` (note §11.10): [`gpu_check_in_kernel_default.py`](gpu_check_in_kernel_default.py); batches split by `rows_per_launch` (note §10.8): [`gpu_check_rows_per_launch.py`](gpu_check_rows_per_launch.py) |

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
5,700 Circuit IR ops (an op already emitted with the same inputs is
reused). The CUDA driver's JIT takes minutes on such a kernel at its default
optimization level and seconds at level 1, so `RowPredicateOp` loads a
kernel of more than 2,000 ops at level 1 (`jit_opt_level`). A real loop
inside the kernel, with its size independent of the bound, is later work.

One very large batch over a wide table can take several times longer than the
same rows in smaller launches (note §10.8). `RowPredicateOp(export,
rows_per_launch=16384)` splits the batch itself, with the same results. On one
wide table and one card that made 262,144 rows 4 to 6 times faster. Of nine
kernels on real Wikipedia links, three gained (1.1 to 2.2 times) and four lost
time. So it is off by default: check first, as in
[When to split a batch](../../benchmarks/ptx_findall_trace/README.md#when-to-split-a-batch).

## Looped passes (note §8)

With the option `passes: P` (`loop(passes(P))` in Prolog), each bounded
recursion that is called outside another recursion (a *site*; the walk has
three: both `depth_of` calls and `walk`) is compiled with
`L = ceil((K + 1) / P)` levels instead of `K + 1`: 33 for the depth-64
walk with `P = 2`, so its pass kernel is about 3,300 ops instead of 5,700.
The kernel reads and writes a per-row state for each site: its phase (not
started, suspended, done), the levels used, the inputs of the suspended
call, the running sum of each output, and the outputs once done (18
floats for the walk).

- A recursive call at the pass's last level **suspends**: it hands on its
  inputs and succeeds with outputs 0, so the additive work after it
  (`D is D0 + 1`) adds up this pass's share of the sum.
- The bound keeps its meaning: a call at global level `K + 1` makes the
  row `incomplete`, also when it falls on the pass boundary.
- A suspended row is `incomplete` with the extra output `resumable` = 1.
- A site runs once every goal before it has succeeded, so the walk starts
  in the pass where both depths are known. Two depth-64 leaves under the
  root take four passes ([dot]'s fixture).

Only recursions shaped like a loop with an accumulator are resumed: after
the call only `Out is Out0 + E` or `Out = Out0`, each output from the
call's output in the same position, each destination still unbound
there (so the goal binds and never tests), `E` and the base outputs
bound only to integer constants with `(K + 1)·max|E| + max|base| ≤ 2^24`
([dot]: so no partial sum can leave the exact range), no other bounded
recursion inside, the call not in a condition or under `\+`, and the
recursive clause last. Others are unrolled to their bound inside the pass
kernel, and the export's `loop.sites` gives the reason.

`RowPredicateOp(export)(x)` runs the fixed passes on the current stream
with no read-back; a row keeps the result of the first pass that decides
it. `op.checked(x, max_passes=3)` (note §4's checked wrapper) then reads
`resumable` back and reruns only those rows, one pass at a time, up to
`max_passes` in all; rows still unfinished stay `incomplete`.
`op.run(x)` also returns `resumable` and the state.

The host composes a row's result on the device, with no sync once the op is
warm (the first call per device loads kernels and uploads tables): a prior
launch's non-OK status or `bad` decides the row (its `bad` code mapped to
the caller's head position), else the own kernel's result stands. Inputs
are checked first, on the integers as given (no narrowing; unsigned
tensors wider than 8 bits are refused): a declared ID input that is not an
integer in `1..N` makes the row `bad` with its head position; any other
input that is not an integer within ±2^24 makes it `check_failed`. A bad
row is `ROW_OK` with `bad > 0` and outputs 0, as in #4498.

## Aggregates (slice 4, note §10)

`aggregate_all(count | sum(E) | max(E) | min(E), G, R)` compiles when the
classifier has bounded `G`'s proofs per row. Each proof of `G`, in SWI's
order, gets its own slot with an existence wire: a rule call tries every
clause, a bounded recursion enumerates its levels, and a table with
several facts per key is read one slot per fact. A missing slot runs
nothing after it, so padded slots never count or match ([dot]). The first
error in SWI's order (a walk past its bound, a running sum past 2^24)
ends the aggregate, as an exception ends SWI's. `max` and `min` of
nothing fail, as SWI's do.

`findall(T, G, L)` compiles when `L` is a head output declared with
`:- ptx_list_output(PI, Pos, max_length(M))` and used nowhere else (note
§10.4). The list is `1 + M` kernel columns, its length and its elements
padded with 0, and more than `M` answers make the row `incomplete`. Each
answer is stored at its position as it is found, so the kernel's size does
not grow with `M` (note §10.7). For repeated large batches with a narrow
list over a wide table, or with nearly every slot in use, the older form
(`"list_pack": "select", "list_reads": "all"`) can be faster: benchmark it.
`RowPredicate.head_values` reads a row's columns back as a list.

A list can also be used in the row (notes §10.8 to §10.10), and then needs no
declaration. Its elements may be flat terms, such as a neighbour with its
distance: `length/2`, `nth0/3` and `nth1/3` read it, and `foldl/4` goes
through it. `member/2` tries its items: each of them inside `findall/3` or
`aggregate_all/3`, or up to the first that fits under `once/1`, `\+` or a
condition. `memberchk/2` takes the first match. The first fact or clause that
fits needs no list (note §10.11): `once(( hop(X, Y, D), D > 3 ))`. One helper
can build a list and others can be given it (note §10.12), at no cost in ops.
A recursion can be given one and read it at every level (note §10.13). A list
can also be written in the rule: `memberchk(K, [1, 2, 3])`, or `L = [X, 1]` with
`X` bound (note §10.14).

```prolog
nearest(X, Y, D) :-
    findall(Y1-D1, hop(X, Y1, D1), L), nth0(0, L, Y0-D0), foldl(closer, L, Y0-D0, Y-D).
closer(Y-D, _-D0, Y-D) :- D < D0.
closer(_-D, Y0-D0, Y0-D0) :- D >= D0.

first_far(X, Y) :-
    findall(Y1-D1, hop(X, Y1, D1), L), once(( member(Y-D, L), D > 3 )).
```

As a head output, a list of pairs is its length and a block of `M` columns for
each field; `head_values` gives each pair as `[Y, D]`. An
aggregate may also sit inside a looped recursion site (note §10.5), as a
guard or an input of the recursive call.

With that, the addendum's own `tree_distance/3` lowers from its clauses,
given `ptx_tree(root/1, parent/2)`, `ids([2])` on `parent/2` and a bound
on `anc/2`. It is a parity check on the named methods, not a production
method: about 200,000 ops at bound 64, quadratic in the bound, where the
named kernels compare by column. The tests check it against SWI, the
definition and the builder and ancestry kernels; `gpu_check.py` adds
`bsearch`.

Not yet (refused with the reason): recursion without a
declared bound or with more than one recursive call per clause (the
classifier's refusals), keys that are neither declared ID inputs nor ID
columns, keys of more than two arguments, 2-D tables with `N·N > 2^24`,
a rule call with the same variable as two of its outputs
(`aliased(X, A) :- ts(X, A, A)`, [dot]).

## Running it

```bash
swipl -q -g run_tests -t halt tests/test_ptx_row_lower.pl
python3 -m unittest tests/test_ptx_rows.py -v       # CPU, PTX simulator
python3 examples/ptx_rows/gpu_check.py              # CUDA machine
```
