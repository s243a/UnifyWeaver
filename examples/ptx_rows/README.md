# Row kernels compiled from clauses (slice 2)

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

The host composes a row's result on the device, with no sync once the op is
warm (the first call per device loads kernels and uploads tables): a prior
launch's non-OK status or `bad` decides the row (its `bad` code mapped to
the caller's head position), else the own kernel's result stands. Inputs
are checked first, on the integers as given (no narrowing; unsigned
tensors wider than 8 bits are refused): a declared ID input that is not an
integer in `1..N` makes the row `bad` with its head position; any other
input that is not an integer within ±2^24 makes it `check_failed`. A bad
row is `ROW_OK` with `bad > 0` and outputs 0, as in #4498.

Not in this slice (refused with the reason): recursion (S4), aggregates
(S5), keys that are not declared ID inputs, keys of more than two arguments, 2-D
tables with `N·N > 2^24`.

## Running it

```bash
swipl -q -g run_tests -t halt tests/test_ptx_row_lower.pl
python3 -m unittest tests/test_ptx_rows.py -v       # CPU, PTX simulator
python3 examples/ptx_rows/gpu_check.py              # CUDA machine
```
