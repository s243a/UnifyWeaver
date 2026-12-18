# Declarative trained model: first demo

This is the first demo from
`docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md` (§8). A small
trained model is declared in Prolog. Its PyTorch model and loss are
**generated from that declaration**, and every number is checked against
SWI-Prolog evaluating the same declaration.

It uses synthetic data only, and it is not run in CI.

## Files

| File | What it is |
|---|---|
| `filing_spec.pl` | The declared spec. It holds:<ul><li>two `nonneg` strengths with `init/2` starting values;</li><li>two frozen experts: the cosine to the folder's title and the cosine to its contents centroid;</li><li>the student rule, a weighted AND in log space;</li><li>the tree-distance teacher;</li><li>the objective: KL at `temperature(1.0)`, mean over queries, plus `l2(0.01, …)`.</li></ul> |
| `demo_data.pl` | Seeded synthetic data. The folder forest comes from #4446's generator, and `tree_dist/3` is #4449's counting spec. |
| `demo_main.pl` | The SWI side. `generate` writes `model.py`, which is generated from the spec, and `data.json`. `data.json` holds the frozen expert tensors, the teacher tensor and the SWI reference values. `evaluate` loads `init` or a fitted run and reports the logits and loss. |
| `run_demo.py` | The PyTorch side. It loads the generated module, runs the checks below and prints a report. |
| `../../src/unifyweaver/targets/declarative_model_spec.pl` | The reference. It reads the spec, applies the candidate contract and the parameter loading rules, and computes the loss from the declared `objective/1`. |
| `../../src/unifyweaver/targets/declarative_model_torch.pl` | The generator. It turns the spec's clauses into PyTorch code. |
| `../../src/unifyweaver/targets/declarative_model_builtins.pl` | The helpers a spec may call: `cosine/3`, `clip_log/2` and `logsumexp/2`. |

## Run

```bash
python3 examples/declarative_model_demo/run_demo.py --seed 7
```

```bash
swipl -q -g run_tests -t halt tests/test_declarative_model.pl
```

```bash
python3 -m unittest tests/test_declarative_model_torch_demo.py
```

These need `swipl` and `torch`; the CPU build of torch is enough.

## Checks

At seed 7 there are 24 queries, each with 15 candidate folders, so 360 pairs.

| Check | Result |
|---|---|
| The generated module and the exported data carry the same spec hash | pass |
| Student logits vs. SWI, all 360 pairs (the reference rejects any score that isn't a finite number) | max abs error 0 |
| Teacher tensor vs. tree distance recomputed in Python from the parent array | exact |
| Loss vs. SWI at the starting values | 0.6969361286732926 on both sides |
| Autograd vs. SWI central difference (h = 1e-6) | errors 9.9e-11 and 6.5e-12 |
| One SGD step (lr 1.0) followed by the nonneg projection | SWI loss 0.69694 → 0.69331 |
| `fitted/3` facts reloaded with `load_params(run(demo_s7), Ps)` | values exact; logits and loss match to 1.1e-16 |
| `load_params(init, Ps)` after the run is loaded | reproduces the starting loss exactly |
| Run with one fitted fact deleted | load fails: `w_content` does not exist |
| Only the declared temperature changed to 0.5, then regenerated | loss 0.6969 → 1.4860; matches SWI |
| Only the student rule changed (`… + W2 * exp(Lb)`), then regenerated | 360 of 360 logits change; they match SWI to 5.6e-17 |
| Student rule with variable-free scalar math (`exp(1.0)`, `log(2.0)`) | folded to constants, no `torch.exp(1.0)` in the code; matches SWI exactly |

Seeds 1 and 42 also pass all 15 checks.

**Mutation check.** I made the generator hard-code the temperature, and
separately hard-code the student formula. In each case exactly one check
failed: the temperature check, then the student-rule check. Everything
else still passed. That is what tells a generator that reads the spec
apart from one that copies the base equation.

`tests/test_declarative_model.pl` has 61 Prolog tests (14 of them, in
`dm_resident_loop`, cover the resident loop below):
- **The candidate contract:**
  - no candidate list, and two candidate lists;
  - an empty list, and a duplicate ID;
  - a missing score, and two scores, for both the student and the teacher;
  - a score that is infinite, NaN or not a number;
  - a one-candidate query, whose loss and finite-difference gradient are both 0.
- **Parameter loading:**
  - a deleted fitted fact, and two values for one parameter;
  - NaN, infinity, and a non-number;
  - a negative value for a `nonneg` parameter, while a `signed` one may be negative;
  - an unknown run, and an unknown mode;
  - `init` ignoring fitted facts;
  - a fitted-values file that contains a rule.
- **The generator's rejections:**
  - a goal that isn't a frozen expert, and an undeclared parameter;
  - an unsupported operation, and a free variable;
  - two student clauses;
  - an unsupported objective;
  - a missing init, and a negative init;
  - a parameter name that isn't a valid identifier;
  - variable-free scalar math that can't be folded to a finite constant (`log(0.0)`, `1.0 / 0.0`) or uses an unsupported operation.

## What the generator accepts

This is the first slice only:
- **Student rule:** exactly one `student_logit(Ps, Q, C, S)` clause. Its body may contain only:
  - calls to declared `frozen_expert/1` predicates;
  - `memberchk(Name-W, Ps)` for declared parameters;
  - a final `S is Expr`, where `Expr` uses `+ - * /`, unary minus, `exp`, `log`, numbers, and variables bound earlier in the body. Parts with no variables are folded to constants with SWI arithmetic, so they're evaluated exactly as the reference evaluates them.
- **Objective:** only `kl(teacher_logit, student_logit, temperature(T), reduction(mean_over_queries)) + l2(Lambda, Names)`.
- **Candidates:** each query has the same number of them (a fixed K).

Anything else raises an error instead of being approximated.

`frozen_expert/1` is the one declaration this demo adds to the proposal. It
tells the generator which goals are frozen inputs.

The frozen experts and the teacher are evaluated in SWI-Prolog and passed
to PyTorch as tensors, as the proposal's §5 describes. Only the student
formula and the loss are generated.

## Resident training loop (JAX)

The first slice of `docs/proposals/RESIDENT_TRAINING_LOOP_PROPOSAL.md`
(#4474). The whole training step runs on one JAX device:
1. sample the queries;
2. gather their candidates and frozen expert rows;
3. compute exact integer tree distances to the true folder;
4. form the teacher `softmax(-d/τ)`;
5. take the declared loss and its gradient;
6. apply SGD and the `nonneg` clamp.

The tree, the tables, the PRNG key, the parameters and the error flag
stay resident. The host reads back the per-step losses once per chunk.

The teacher is the existing exact tree distance. No Laplacian features
are used, so this is the baseline.

| File | What it is |
|---|---|
| `filing_spec.pl` | Now also declares `optimizer(sgd, [learning_rate(0.1)])` and `batch(sample(train_query, size(8), with_replacement))`. The one-step PyTorch demo ignores both. |
| `../../src/unifyweaver/targets/declarative_model_jax.pl` | Generates `model_jax.py` from the spec: the student formula, the KL + L2 loss, the SGD update with the clamp, and the constants. It shares one lowering with the PyTorch generator (`dm_spec_lowered/3`), so the two can't drift. |
| `demo_main.pl` | Five new commands: `loop_export`, `loop_distances`, `loop_replay`, `loop_evaluate` and `loop_spot_check`. |
| `demo_data.pl` | A new `heldout(H)` option relabels the last H queries as `heldout_query/1`. The default, 0, leaves the existing demo's data unchanged. |
| `resident_train.py` | The loop:<ul><li>integer-only tree preparation with a super-root;</li><li>the `lax.scan` chunk;</li><li>held-out KL;</li><li>`infer`;</li><li>the run record and `fitted/3`.</li></ul> |
| `test_resident_train.py` | The checks below: good runs are right. |
| `test_resident_train_guards.py` | What the loop must refuse: wrong tables, non-finite values, bad saved weights. |
| `bench_resident_train.py` | Throughput on a larger synthetic forest. |

### Run

```bash
D=$(mktemp -d)
swipl examples/declarative_model_demo/demo_main.pl loop_export base 7 8 $D
python3 examples/declarative_model_demo/resident_train.py train --data $D \
    --device gpu --steps 1000 --seed 7 --report-every 100 \
    --eval-at 0,500,1000 --run demo_s7 --out $D/run
python3 examples/declarative_model_demo/test_resident_train.py --device gpu
JAX_PLATFORMS=cpu python3 examples/declarative_model_demo/test_resident_train.py --device cpu
python3 examples/declarative_model_demo/test_resident_train_guards.py --device gpu
```

The loop needs JAX with x64. It was tested with JAX 0.6.2 and CUDA 12
on a GTX 1660 SUPER, with `XLA_PYTHON_CLIENT_PREALLOCATE=false`, which
the scripts set. The CPU arm of the comparison always runs in its own
process with `JAX_PLATFORMS=cpu`.

### Choices made for this slice

- **Forest.** An explicit super-root row is prepended on the host:
  - resident ID 1 is the super-root;
  - original node `v` becomes `v + 1`;
  - #4469's kernel (`resident_jax._lookup`) is reused unchanged.

  Cross-tree pairs get `depth(A) + depth(B) + 2`, the value
  `anc_spec_dist/4` already gives them. The preparation takes no codec.
- **Steps per readback** is the runner option `--report-every`, not a
  Prolog fact. A step count that is not a multiple of it is rejected.
- **Run requests** are CLI subcommands (`train`, `infer`). The proposal's
  `train(...)` and `infer(...)` request terms are not parsed yet.
- Each `train` writes a run record (`run_record.json`) beside
  `fitted.pl`. It holds:
  - the spec hash, the fixture and the query order;
  - a SHA-256 of the table values used, and one of `fitted.pl`;
  - the PRNG implementation and the JAX version;
  - the seed, the step count and the start;
  - the device and the dtype.

  It does not hold `--report-every`.

### Checks

These were run on the small fixture: 15 folders in two trees, 16
training and 8 held-out queries, B = 8, K = 15, 200 steps, float64. All
20 pass on the GPU, and all 20 pass in CPU test mode.

| Check | Result |
|---|---|
| Distances vs `anc_spec_dist/4`, every ordered pair of the demo forest (173 same-tree, 52 cross-tree), and of a 60-folder, 4-root, depth-6 forest (2,734 / 866) | 0 mismatches |
| Device `-d` vs SWI `teacher_logit/3`, all 240 training pairs | exact |
| **GPU vs CPU process, step for step** (report-every 1) | sampled rows and distance sums identical; parameters identical at every step; losses within 6.7e-16 relative |
| report-every 1 / 25 / 200, held-out eval on and off | identical rows, losses and parameters (bit for bit) |
| The untraced chunk (the one timing runs use) vs the traced one | identical losses and parameters |
| SWI replays all 200 sampled batches at the device's parameters | loss within 3.3e-16; gradient vs central difference within 2.4e-10; next parameters = `clamp(p - lr g)` within 2.4e-11 |
| Held-out: disjoint, never sampled; KL vs SWI at steps 0, 25, 100, 200 | within 2.2e-16 |
| Clamp active: `learning_rate(100.0)` (variant `lr_large`) puts both weights exactly at 0.0 on 24 of 50 steps; SWI replays them | next parameters within 2.3e-8 (`lr × 1e-7` allowed); loss within 8.9e-16 |
| Spec sensitivity: `temperature(0.5)` and `learning_rate(0.05)` regenerated | the run changes; SWI replay still matches |
| `infer` logits vs SWI `dm_scores/5` at the fitted values, train and held-out | max abs error 0; signature is `(params, expert_rows)` |
| `fitted/3` reloads in SWI under the run name; `init/2` unchanged | exact |
| A guarded chunk (`transfer_guard("disallow")`) given a host table | refused |

The float64 tolerance between CPU and GPU is pinned at 1e-12 relative,
after it was measured at 6.7e-16.

**Not done:** the proposal's full check 5 is not built. It needs a
two-weight fixture whose constrained optimum has one weight exactly at
zero, trained to convergence. The clamp itself is exercised, by the
`lr_large` replay above, but only through overshooting steps. No
optimum on the boundary is tested.

### What the loop refuses

`test_resident_train_guards.py` has 22 tests, and all pass on the GPU and
the CPU. Each of 14 guards or bindings was removed in turn in a scratch
copy, and at least one test failed every time.

- **Input tables.**
  - `loop_data.json` alone decides where the tables come from. An `.npz`
    is read only if the JSON names it and its SHA-256 matches.
  - Shapes, integer IDs, unique candidates, expert names and finite values
    (in the run's dtype) are checked before upload. Nothing is reshaped or
    rounded to fit.
  - Swapped experts, shifted true folders, reversed expert rows and
    reordered candidates are well-formed, so no shape check sees them. The
    SWI replay does, and a test shows it for each.
- **Non-finite values.**
  - Every step tests its loss, its gradient and its raw update `p - lr·g`
    on the device. The update is tested before the clamp, which would turn
    `-inf` into a normal-looking `0.0`. A finite gradient times a finite
    learning rate can overflow that way.
  - The run stops at the next readback. It names the first bad step, which
    is the same for every `--report-every`, and writes no files.
  - A non-finite held-out KL or logit is also an error.
- **Saved weights.**
  - Reading follows SWI's loader: one finite value per declared parameter,
    `nonneg` respected. Eleven bad files are refused by both. Unlike SWI,
    it also refuses an undeclared parameter.
  - `infer` also requires the run record beside `fitted.pl`, with the same
    spec, the same run name and an unchanged file.
  - The same value checks run before anything is written.

### Throughput

`bench_resident_train.py` ran with these settings:
- **Forest:** 2,000 folders, 8 roots, depth 8, from `anc_gen_forest/5`.
- **Queries:** 4,096 training and 512 held-out. All folders are candidates, so K = 2,000.
- **Steps:** B = 256 (the `batch_256` variant), 1,000 steps, seed 7.
- **Hardware:** GTX 1660 SUPER vs. JAX CPU on an i7-10700KF (8 logical CPUs visible in WSL2).

The expert rows for this fixture come from NumPy, by the same generative
model as `demo_data.pl`. SWI's export did not finish 512 queries × 500
folders in 10 minutes, so it can't build them.

Runs went one at a time, each in its own process, with the device order
alternating. Compile time and held-out evaluation are excluded from the
rates; the per-chunk readback is included.

| Device | dtype | report-every | queries/s | candidate pairs/s | train ms | compile ms |
|---|---|---:|---:|---:|---:|---:|
| GPU | float32 | 10 | 450,140 | 9.00e8 | 569 | 2,918 |
| GPU | float32 | 100 | 890,311 | 1.78e9 | 288 | 2,220 |
| GPU | float32 | 1000 | 943,999 | 1.89e9 | 271 | 1,980 |
| CPU | float32 | 10 | 39,634 | 7.93e7 | 6,459 | 669 |
| CPU | float32 | 100 | 37,999 | 7.60e7 | 6,737 | 658 |
| CPU | float32 | 1000 | 39,868 | 7.97e7 | 6,421 | 624 |
| GPU | float64 | 10 | 265,108 | 5.30e8 | 966 | 2,614 |
| GPU | float64 | 100 | 224,012 | 4.48e8 | 1,143 | 2,456 |
| GPU | float64 | 1000 | 294,419 | 5.89e8 | 870 | 2,264 |
| CPU | float64 | 10 | 20,096 | 4.02e7 | 12,739 | 633 |
| CPU | float64 | 100 | 23,147 | 4.63e7 | 11,060 | 698 |
| CPU | float64 | 1000 | 24,562 | 4.91e7 | 10,423 | 602 |

**Held-out KL at the same step counts:**
- **float64:** 2.897092574994 → 2.308897169244 (step 500) → 2.297192161315 (step 1000), the same to 12 digits on both devices, at every report-every.
- **Fitted values:** identical on both devices.
- **float32:** the held-out KL differs between devices by 4.8e-7 at step 0 and 2.4e-7 at step 500, and agrees to the digits shown at step 1000. float32 has no step-for-step check and no pinned tolerance yet.

**GPU memory:**
- **XLA peak** (`memory_stats`): 134 MB in float32 and 209 MB in float64.
- **Tables:** 111 MB and 184 MB.
- **nvidia-smi:** used memory rose 202–233 MiB (float32) and 347–462 MiB (float64) over the reading before the process. This includes the CUDA context, and other programs' changes: it moved by up to 161 MiB during CPU runs.
- **Card:** about 1.2–1.4 GB was already in use by other processes.

**Noise.** The machine was in normal use, so treat single rows as rough.
float64 at report-every 100, for example, gave 224,012 queries/s on the GPU
in the table and 282,324–298,975 in three repeats (CPU: 22,249–25,087).

**Cost of the non-finite checks.** The version without them and this one
ran alternately, four times each (float64, report-every 100). Mean
queries/s went from 297k to 287k on the GPU (3%) and from 24.8k to 24.4k
on the CPU (2%), which is within the spread of the runs.

**SWI at this size.** The generator samples 500 query–folder pairs from the
stored tables and has SWI recompute them: the experts agree within 1.8e-15
and all 500 distances match. SWI does not replay training at this size, so
the loss and the updates rest on the small-fixture checks and on CPU/GPU
agreement.

The step is a small amount of arithmetic over 512k candidate pairs, so
these figures measure the gathers and the LCA comparison more than the
student. Reading back every 10 steps was slower on the GPU than every
1,000. No claim is made beyond this fixture.

### Opt-in distance cache

Each training query has fixed candidates and a fixed true folder, so its
teacher distances never change. By default every step still recomputes them.
`--distance-cache` (or `train(..., distance_cache=...)`) computes them once
instead, as an int16 `[queries, K]` table, and each step gathers the sampled
rows:

- **`cpu`:** NumPy on the host, then one upload. Meant for fixed candidate
  shortlists, where the table is small.
- **`gpu`:** built on the device inside the training chunk's own compile, on
  the first chunk only, so it adds no separate program to compile. Meant for
  fixed all-folder runs.

Neither mode is chosen automatically. Both refuse a tree whose distances
could exceed int16 (twice the largest depth). A table is bound to the tree
and to the ordered candidate and true-folder IDs (`cache_binding`); a
prebuilt `cpu` table for another tree or order is refused. Held-out
evaluation still recomputes its distances.

`test_resident_distance_cache.py --device gpu|cpu` checks both modes in
float32 and float64 on three synthetic fixtures (the demo, 300 folders with
every folder a candidate, and a 32-candidate shortlist of it):

- **Distance labels:** the cache equals the recomputed distance on every
  pair, and every step samples the same rows with the same teacher sum.
- **Parameter updates:** within 1e-12 (float64) or 1e-5 (float32) of
  recomputation at every step. The cached step is a different XLA program,
  so losses can differ in the last place.

It also checks the guards above. Timing, measured with a standalone probe
of the same two designs before this patch (GTX 1660 SUPER, 1,000 steps,
B = 256, 4,096 training queries): the cache cut the warm step time by about 35% (K = 128) and 55%
(K = 2,000) in float32, and less in float64. From a fresh process, the
`cpu` mode finished sooner than recomputing at K = 128, and the folded
`gpu` build finished sooner at K = 2,000.
