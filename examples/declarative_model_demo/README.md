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

`tests/test_declarative_model.pl` has 47 Prolog tests:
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
