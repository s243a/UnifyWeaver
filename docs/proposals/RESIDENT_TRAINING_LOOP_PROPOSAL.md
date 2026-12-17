# Student–Teacher Training Loop Resident on the Device

**Draft** · 2026-12-13 · Design only. Nothing here is implemented.

**Builds on:** the [model spec](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md)
(#4451), the [placement note](PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md)
(#4467) and the open GPU stack #4452 → #4457 → #4466 → #4468 → #4469 →
#4470. That stack lands first. This proposal changes none of it, and the
work it describes starts on top of #4470.

## Summary

The whole training step runs on the device: sample queries, score their
candidates with the student, compute exact integer tree distances to the
true folder, form the teacher's `softmax(−d/τ)`, take the loss and its
gradient, and update the parameters. Tree, data, PRNG key, parameters
and optimizer state stay resident. The host receives a loss history once
per chunk of steps.

The first question was whether the Prolog already declares enough to
specify this. **It declares what one step computes, but nothing about the
loop.** There is no optimizer, batch, seed, step count, readback interval
or run command anywhere in the Prolog today. The sections below list
what exists, propose the smallest additions, and say where each belongs.

## What the Prolog declares today

Read from `main` and, read-only, from the stack at #4470
(`filing_spec.pl`, `declarative_model_spec.pl`, `demo_main.pl`,
`resident_jax.py`).

| The loop needs | Declared today | Where |
| --- | --- | --- |
| Parameters, constraints, start values | **Yes.** `param/2`, `init/2` | spec (#4451) |
| Student score | **Yes.** `student_logit/4`, `frozen_expert/1` | #4452 |
| Candidate set per query | **Yes.** `candidates/2`, fixed `K`, ordered, unique | spec §2 |
| Teacher as `−d` over the same candidates | **Yes.** `teacher_logit/3` with `T is -D` | #4452 |
| Temperature `τ` and the KL | **Yes.** `objective(kl(…, temperature(Tau), …) + l2(…))` | spec §4 |
| Training vs. all queries | **Yes.** `train_query/1`, `query/1` | #4452 data |
| Fitted values, named run | **Yes.** `fitted/3`, `dm_load_params(M, run(R), Ps)` | #4452 |
| Integer distance encoding | **Yes.** `number_class/2` etc. (not needed by the integer arm) | #4456 |
| Optimizer and learning rate | **No.** `torch.optim.SGD` and `LR = 1.0` are constants in `run_demo.py` | |
| Batch size and sampling rule | **No.** `reduction(mean_over_queries)` means every training query, every step | |
| PRNG and seed | **No.** `--seed` only seeds the synthetic data | |
| Number of steps | **No.** The demo takes exactly one | |
| Steps per readback | **No.** | |
| Commands (train `N` steps, infer) | **No.** Only the CLI verbs `generate` and `evaluate` | |
| Device | **No**, and none is proposed (see below) | |

Three smaller gaps:

- **Forest vs. tree.** The filing demo uses a two-root forest.
  `resident_jax.prepare` accepts one rooted tree only. **Decision for
  this run: prepend an explicit super-root row on the host**, so the
  kernel does not change. The mapping and the integer-only preparation
  are spelled out under [Preparing the tree](#preparing-the-tree).
  - Within a tree, distances are unchanged: every depth rises by one and
    so does the LCA's.
  - Across trees, the pair becomes finite: `depth(A) + depth(B) + 2`,
    with depths counted in the original forest. In the forest as a graph
    those pairs are unreachable. The SWI reference already assigns them
    this same value, because `anc_spec_dist/4` puts roots at depth 0
    under a virtual NONE. So the super-root reproduces the reference; it
    does not introduce a new convention.
  - The cost is that "in another tree" is no longer distinct from "far
    in the same tree". See [Future work](#future-work).
  - Check against `anc_spec_dist/4` on forests, both cases, not assumed.
- **Loss on a subset.** `dm_loss/3` always averages over all training
  queries. The oracle needs the same loss over a given list of queries.
  `dm_query_kl/5` already gives the per-query term, so this is a small
  addition once #4452 has landed.
- **No held-out queries.** `demo_data.pl` asserts `train_query/1` for
  every query it generates, so there is nothing to evaluate on that the
  sampler has not seen. See [Held-out split](#held-out-split).

## Proposed additions

Sort every new setting by one question: **does changing it change the
fitted values?**

| Setting | Changes the result? | Belongs in |
| --- | --- | --- |
| Optimizer, learning rate, batch size, sampling rule | Yes, it changes what one step means | The spec, covered by `dm_spec_hash/2` |
| Seed, number of steps, starting values | Yes, it picks which run | The run request |
| Device, dtype | It can: floats may differ in the last bits | Runner options, **written to the run record** |
| Steps per readback | **No**, and a test asserts it | Runner option |

### In the spec: what one step means

```prolog
% Proposed. Plain SGD first: it matches #4452's step and has no state.
optimizer(sgd, [learning_rate(0.1)]).

% Each step draws 8 whole queries from train_query/1, with replacement.
% A drawn query brings its full candidate list.
batch(sample(train_query, size(8), with_replacement)).
```

`reduction(mean_over_queries)` then means the mean over the queries of
one step. `param(_, nonneg)` still means a clamp after each update, as
`project_/1` does in #4452. Adam is a later optimizer term; its moment
buffers would join the resident state.

The first slice fixes the sampling rule: whole queries, with
replacement. A per-epoch permutation is a later `batch/1` term.

### In the run request: which run

A request is a term handed to the driver, like today's `generate` and
`evaluate`. It is not a model clause, and `dm_read_spec/2` rightly
rejects directives.

```prolog
% Proposed requests.
train(from(init), steps(1000), seed(7), as(run(demo_s7))).
infer(params(run(demo_s7)), Queries).      % student logits only
```

- `train` runs `steps` updates and writes `fitted/3` under the named run.
- An optional `eval_at([100, 500, 1000])` argument lists the step counts
  at which held-out KL is computed ([Held-out split](#held-out-split)).
- **No resume in the first slice.** Only `from(init)` is accepted.
  `fitted/3` holds parameters only, so `from(run(R))` would restart the
  key and `N + N` steps would not be the run that `2N` steps is.
- `infer` is one forward pass: `[B, K]` student logits for the given
  queries. Its compiled signature has no true-folder table and no tree,
  in the way `phase_batch` omits the scalar depth table. That is the
  "who knows what" rule enforced by the function's arguments.
- In the first slice `infer` covers queries whose frozen expert rows are
  already resident, including held-out ones outside `train_query/1`. A
  brand-new query needs the expert itself lowered, which is the separate
  binding work in the [status page](../DECLARATIVE_MODEL_STATUS.md).

### Runner options: reporting and placement

```text
--device gpu|cpu      as resident_jax.py already takes it
--report-every 100    steps per chunk, i.e. per readback
```

The number of device steps before the host hears anything is
`--report-every`. It is deliberately not a Prolog fact. **Reporting must
not alter the update sequence:** the samples, the order of updates and
the resulting parameters are the same whether the host reads back every
1, 10 or 100 steps, and a test asserts that on one device.

Device and dtype are different. They do not change which rows are
sampled or any integer distance, but they can change float results in
the last bits. They stay runner options, with **no new placement
syntax**, and the device is chosen where #4469 chooses it. They are
recorded, not ignored.

### The run record

Reproducing a run needs more than the spec. Each `train` writes, next to
its `fitted/3` facts:

| Field | Why |
| --- | --- |
| Spec hash (`dm_spec_hash/2`) | what one step means |
| Fixture: generator, its seed and options, or a data hash | which tree and features |
| Query order: the row index of every training query | a sampled row number means nothing without it |
| PRNG implementation and JAX version | the same seed gives other samples under another generator |
| Seed, step count, start (`init`) | which run |
| Device and dtype | float results may differ |

This is a concrete answer to spec open question 8 (run identity).
`--report-every` is left out on purpose, because it may not matter.

## Preparing the tree

**The integer arm gets its own preparation path.** Today's
`resident_jax.prepare` takes a codec, builds the phase codes, and
rejects a tree when `2 × depth` exceeds the codec's grid. None of that
concerns a loop that only needs integer distances. The integer-only
preparation:

- builds root-first paths and depths, and nothing else;
- takes no codec and applies no codec range. Its only range check is
  that IDs, depths and `2 × depth` fit int32;
- leaves `prepare` and the phase arm as they are.

**Super-root mapping**, for a forest with original IDs `1..N`:

| Original | Resident | Notes |
| --- | --- | --- |
| none | `0` | stays the invalid ID and the path padding |
| synthetic root | `1` | depth 0. **Never a home or a candidate** |
| node `v` | `v + 1` | depth rises by one |
| parent `0` (a root) | parent `1` | |
| parent `p` | parent `p + 1` | |

The shift happens once, on the host, when the candidate and true-folder
tables are built. Validation before upload rejects any candidate or true
folder that is `0` or `1` after the shift. Results reported to the host
are shifted back. Parents still precede children, so the kernel's LCA
rule is unchanged.

Check both cases against SWI on the original IDs, on every ordered pair
of the small fixture: same-tree distances, and cross-tree distances,
which must equal `anc_spec_dist/4` exactly.

## Held-out split

The data provider exports a second, disjoint set of queries, sketched
here as `heldout_query/1`. Every `train_query/1` and `heldout_query/1`
is a `query/1`. A query in both is an error, not a preference.

- Held-out rows are uploaded as separate resident tables. **The sampler
  indexes the training tables only**, so it cannot draw a held-out row.
- Held-out KL is the declared KL, without the L2 term, averaged over
  every held-out query at the current parameters.
- It is evaluated at fixed step counts given in the request, each a
  multiple of `--report-every`. It uses no PRNG key and changes no
  state, so it cannot alter the update sequence.
- Where splits are declared in general is still spec open question 5.


## The device step

Resident after one upload (`Q` training queries, `K` candidates, `N`
original nodes, batch `B`). Held-out rows have their own copies of the
candidate, true-folder and expert tables:

| Array | Shape | Notes |
| --- | --- | --- |
| Tree paths, depths | `[N+1, H+2]`, `[N+1]` int32 | integer-only preparation, super-root included |
| Candidates | `[Q, K]` int32 | validated once on the host |
| True folder | `[Q]` int32 | teacher side only |
| Frozen experts | `[Q, K]` float, one per expert | exported by SWI, as in #4452 |
| Parameters, optimizer state | one scalar per `param/2` | |
| PRNG key, step counter, error flag | scalars | |

One step, all on the device:

1. Split the key. Draw `B` query rows.
2. Gather candidates `[B, K]`, true folders `[B]`, expert rows `[B, K]`.
3. Student logits from the generated `student_logit/4` expression.
4. `d = integer_batch(candidate, true folder)`, **int32 `[B, K]`**. The
   distance stays an integer until it is divided by `τ`.
5. Teacher `log_softmax(−d/τ)`, student `log_softmax(s/τ)`, KL summed
   over candidates, mean over the batch, plus the L2 term.
6. Gradient, SGD update, clamp the `nonneg` parameters.
7. OR any bad-ID flag into the sticky error flag. Inputs were validated
   before upload, so a set flag is a bug. The host fails the run on it at
   the next readback.

A chunk is `jax.lax.scan` over `--report-every` steps inside one `jit`.
It returns the new state and the per-step losses `[chunk]`, fetched with
one `device_get`. Parameters come back at the end of the run. The chunk
length is static, so a step count that is not a multiple needs either a
second compile for the remainder or a rejection. Reject in the first
slice.

The small correctness trace keeps **per-step** losses. Whether long
timing runs keep them or a mean per chunk is open.

## Checks

**Exact:** sampled row IDs, teacher distances and the error flag, across
devices and against SWI. **Within a stated tolerance:** losses,
gradients and parameters between CPU and GPU, and against SWI. The
tolerance is measured on the fixture first and then written down per
dtype. A run that needs it loosened fails.

1. **CPU baseline, step for step.** The same JAX loop with `--device cpu`
   and `--report-every 1`. Same seed and PRNG, so the sampled rows are
   identical, and that is asserted. Compare loss and parameters at every
   step with the GPU run, within the tolerance.
2. **Reporting does not change training.** Same device, dtype and seed,
   `--report-every` 1 vs. `k`: identical sampled rows, losses and
   parameters. Repeat with held-out evaluation on and off.
3. **SWI oracle on a small fixture**, float64. A trace mode returns each
   step's sampled rows, parameters and loss. SWI replays those rows; it
   does not reimplement the JAX generator. For each step SWI computes
   the subset loss with those parameters, and a central difference for
   the gradient. Check loss, gradient, and that the next parameters equal
   `clamp(p − lr · g)`.
4. **Distances**, every ordered pair of the fixture against
   `anc_spec_dist/4`, same tree and across trees, on original IDs.
5. **Clamp at the boundary.** A two-weight fixture built so that the
   constrained optimum has one weight exactly at zero while its raw
   gradient there is still positive, and the other weight strictly
   positive. Train to convergence and compare with the optimum SWI
   finds. An update that clamps at the wrong moment, or reflects instead
   of clamping, leaves the first weight off zero. A wrong L2 factor
   moves the second weight, since its optimum balances the data
   gradient against `2λw`. This test passes or fails on one device, so
   it does not depend on CPU and GPU agreeing.
6. **Held-out split.** The two query sets are disjoint. Over a traced
   run no sampled row is a held-out row. Held-out KL matches SWI's on
   the small fixture.
7. **Spec sensitivity**, as in #4452: change only `temperature/1` or
   `learning_rate/1` in the spec, regenerate, and the run changes and
   still matches SWI.
8. **Inference boundary.** `infer` logits match `dm_scores/5` with the
   run's fitted values, and the compiled `infer` takes no teacher input.
9. **Round trip.** `fitted/3` reloads in SWI under the run name. `init/2`
   is unchanged.

## What to report

Per device, warm and synchronized, compile time shown separately:

- **queries/s** = steps × `B` / wall time;
- **candidate pairs/s** = steps × `B` × `K` / wall time;
- wall time includes the per-chunk readback, at two or three values of
  `--report-every`, so the cost of talking to the host is visible;
- table bytes and upload time, as #4469 already prints;
- **held-out KL at the same step counts on both devices**, beside the
  throughput. A faster loop only counts if it reaches the same held-out
  KL at the same step. Time spent evaluating is reported separately and
  kept out of the two rates.

No speedup is claimed in advance. The 15-folder, 24-query fixture is for
correctness. Timing needs a larger synthetic forest.

## Order of work

1. Land #4452 → #4470.
2. Integer-only preparation with the super-root mapping, checked
   against `anc_spec_dist/4` on forests.
3. Subset loss in the SWI reference, and a disjoint held-out split in
   the demo data.
4. `optimizer/2` and `batch/1` read by the spec module; JAX step
   generated from the spec, as #4452 generates PyTorch.
5. The scan loop, the two requests, the run record and the checks
   above.
6. Throughput on a larger fixture.

## Future work

**An angle that keeps "unreachable" representable.** Store a distance
`d` as `θ = arctan(d)`. Finite distances land in `[0, π/2)` and an
unreachable pair is exactly `π/2`, so it has a value and stays distinct
from any finite "far". This would let the forest keep cross-tree pairs
unreachable instead of assigning them `depth(A) + depth(B) + 2`.

Caveats:

- **The loss should keep `d`.** `softmax(−d/τ)` gives an infinite `d`
  zero weight. `softmax(−θ/τ)` gives the unreachable candidate a weight
  proportional to `exp(−π/(2τ))`, which is small but nonzero at any
  finite `τ`. So `θ` may suit storage and comparison while the loss
  recovers `d = tan(θ)`, or masks the `π/2` candidates.
- **Resolution falls with distance.** Neighbouring integers differ by
  about `1/(1 + d²)` radians, so 10 and 11 hops are under 0.01 apart.
  Decoding back to an exact integer needs a bound on `d` for the dtype.
- `θ` is a float. The step in this proposal keeps `d` as an integer.

## Settled for the first slice

- SWI replays the sampled rows the device reports. No Threefry port.
- Whole queries, sampled with replacement.
- No resume.
- Per-step losses in the correctness trace.

## Open questions

- **Float tolerance.** The values per dtype, and whether the oracle
  fixture runs float64 while timing runs float32.
- **Loss history for long runs.** Per-step floats or a mean per chunk?
- **Later sampling rules.** Is a per-epoch permutation wanted before
  real data?
- **Resume, later.** Saving the key and optimizer state with a run
  would make `N + N` equal `2N`. Is that worth a state file?
