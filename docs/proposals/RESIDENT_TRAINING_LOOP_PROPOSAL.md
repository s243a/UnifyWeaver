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

Two smaller gaps:

- **Forest vs. tree.** The filing demo uses a two-root forest.
  `resident_jax.prepare` accepts one rooted tree only. **Decision for
  this run: prepend an explicit super-root row on the host**, so the
  kernel does not change.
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

## Proposed additions

Sort every new setting by one question: **does changing it change the
fitted values?**

| Setting | Changes the result? | Belongs in |
| --- | --- | --- |
| Optimizer, learning rate, batch size, sampling rule | Yes, it changes what one step means | The spec, covered by `dm_spec_hash/2` |
| Seed, number of steps, starting values | Yes, it picks which run | The run request |
| Steps per readback, device, dtype of the timing run | **No** | Runner options |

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
  Spec hash, seed and step count together identify the run (spec open
  question 8).
- `infer` is one forward pass: `[B, K]` student logits for the given
  queries. Its compiled signature has no true-folder table and no tree,
  in the way `phase_batch` omits the scalar depth table. That is the
  "who knows what" rule enforced by the function's arguments.
- In the first slice `infer` covers queries whose frozen expert rows are
  already resident, including held-out ones outside `train_query/1`. A
  brand-new query needs the expert itself lowered, which is the separate
  binding work in the [status page](../DECLARATIVE_MODEL_STATUS.md).

### Runner options: must not change the result

```text
--device gpu|cpu      as resident_jax.py already takes it
--report-every 100    steps per chunk, i.e. per readback
```

The number of device steps before the host hears anything is
`--report-every`. It is deliberately not a Prolog fact: 1000 steps read
back every 1, 10 or 100 steps must give identical parameters, and a test
asserts that. For the same reason there is **no new placement syntax**.
The device is chosen where #4469 chooses it.

## The device step

Resident after one upload (`Q` training queries, `K` candidates, `N`
nodes, batch `B`):

| Array | Shape | Notes |
| --- | --- | --- |
| Tree paths, depths | `[N+1, H+2]`, `[N+1]` int32 | #4469 tables plus the super-root |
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

## Checks

Integers (sampled rows, distances, error flag) must match exactly. Floats
match within a stated tolerance, measured before it is fixed.

1. **CPU baseline, step for step.** The same JAX loop with `--device cpu`
   and `--report-every 1`. Same seed, so the same samples. Compare loss
   and parameters at every step with the GPU run.
2. **Chunk invariance.** Same device, same seed, `--report-every` 1 vs.
   `k`: identical parameters and losses.
3. **SWI oracle on a small fixture**, float64. A trace mode also returns
   each step's sampled rows and parameters. For each step SWI computes
   the subset loss with those parameters, and a central difference for
   the gradient. Check loss, gradient, and that the next parameters equal
   `clamp(p − lr · g)`. Check every teacher distance against
   `anc_spec_dist/4`, across trees too.
4. **Spec sensitivity**, as in #4452: change only `temperature/1` or
   `learning_rate/1` in the spec, regenerate, and the run changes and
   still matches SWI.
5. **Inference boundary.** `infer` logits match `dm_scores/5` with the
   run's fitted values, and the compiled `infer` takes no teacher input.
6. **Round trip.** `fitted/3` reloads in SWI under the run name. `init/2`
   is unchanged.

## What to report

Per device, warm and synchronized, compile time shown separately:

- **queries/s** = steps × `B` / wall time;
- **candidate pairs/s** = steps × `B` × `K` / wall time;
- wall time includes the per-chunk readback, at two or three values of
  `--report-every`, so the cost of talking to the host is visible;
- table bytes and upload time, as #4469 already prints.

No speedup is claimed in advance. The 15-folder, 24-query fixture is for
correctness. Timing needs a larger synthetic forest.

## Order of work

1. Land #4452 → #4470.
2. Super-root in `prepare`, checked against `anc_spec_dist/4` on forests.
3. Subset loss in the SWI reference.
4. `optimizer/2` and `batch/1` read by the spec module; JAX step
   generated from the spec, as #4452 generates PyTorch.
5. The scan loop, the two requests and the checks above.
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

## Open questions

- **PRNG oracle.** The proposal has SWI replay the samples the device
  reports. Porting Threefry to Prolog would let SWI predict them, at the
  cost of pinning one JAX PRNG. Is replay enough?
- **Resume.** `fitted/3` holds parameters only. `train(from(run(R)), …)`
  restarts the key and optimizer state, so `N + N` steps is not the same
  run as `2N`. Save the key and state, or forbid resume at first?
- **Sampling rule.** With replacement is the simplest to state and
  check. Is a per-epoch permutation wanted before real data?
- **Float tolerance** between CPU and GPU, and whether the oracle
  fixture should run float64 while timing runs float32.
- **Loss history.** Per-step losses are `[chunk]` floats. Would a mean
  per chunk do for long runs?
