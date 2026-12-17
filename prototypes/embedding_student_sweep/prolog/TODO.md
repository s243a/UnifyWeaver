# Prolog re-ranker: what is still open

What is missing from the Prolog side of the prototype after the array
steps, the sweeps and the declared loop. Each entry says what is
missing, why it was left, and how it would be done. Results and the
plans they followed are in `../README.md`.

## Lowering

1. **A rule passed into a step rule (higher-order goals).**
   *Missing:* `cg_step` calls `leaky_matvec` by name, so the
   spec-written conjugate gradients works for that operator only.
   `solve_cg/5` is generic, but its loop is a backend template.
   *Why left:* nothing else needs it yet, and it touches the reader,
   the generator and the shape checker at once.
   *How:* a goal `apply(Rule, Args, Out)` whose `Rule` is a variable
   bound from a rule argument; the generator emits a Python call on
   the passed function; the shape checker infers through the rule it
   was called with. Then `cg_step(S, Operator, OpArgs, Diag, S1)`.

2. **Convergence item by item.**
   *Missing:* `iterate/6` stops when every item has converged. An item
   that converges early keeps iterating on a residual near zero, and
   `RZ / PAP` can become 0/0 if a residual reaches exactly zero.
   *Why left:* it did not occur in any check, and JAX's built-in solver
   has the same behaviour.
   *How:* a `where(Cond, A, B)` array goal, and freeze the converged
   items' rows in the step rule.

3. **The earlier rules still call the hand-written kernels.**
   *Missing:* `laplace_default`, `hop_score` and the others use
   `kernel(solve_leaky(...))` and `kernel(hop(...))`; the lowered
   versions sit beside them.
   *Why left:* so that the earlier checks keep testing what they
   tested.
   *How:* one line per rule, then delete the two kernels and their
   table entries. Decide after the GPU timing of the lowered forms.

4. **`reranker_spec.pl` and its generator.**
   *Missing:* a decision to remove them. `model_spec.pl` covers what
   they do.
   *How:* delete `reranker_spec.pl`, `reranker_reference.pl`,
   `reranker_gen.pl`, `reranker_eval.pl` and port `check_parity.py`'s
   cases to `check_arrays.py`. `reranker_runtime.py` keeps the kernels
   until item 3 is done.

5. **Sizes in the shape checker.**
   *Missing:* it checks axis names, not sizes, and a rule with no
   signature that nothing calls is not checked.
   *How:* axis sizes are known once data is loaded; check them in
   `Context` when arrays are installed (parameters already are).

6. **Top-k ties in PyTorch.** SWI and JAX give the lower index;
   PyTorch promises no order. *How:* a stable sort in the PyTorch
   table, at some cost. Not needed unless a tie decides something.

## Training

7. **Epochs, batches, held-out selection, checkpoints.** `fit` runs
   steps on one batch. The rest of `sweep.py` is not declared.
   *How:* #4487 declares batches and the resident loop; join this spec
   to it instead of writing a second loop here.

8. **Initial values of tensor parameters.** The keys start from
   k-means centroids computed in Python. *How:* a data-preparation
   step named in the spec, or keep it as data; no array goal needed.

9. **32-bit training.** The update loop was compared in 64-bit only.

## Scale and placement

10. **Into the compiler.** All of this lives in the prototype folder.
    *How:* move `array_steps.pl`, `array_gen.pl` and the runtime under
    `src/unifyweaver/targets/`, share the expression lowering with
    `declarative_model_torch.pl`, and wait for #4487 so there is one
    JAX generator.

11. **A million folders.** Dense score vectors do not fit. *How:* the
    bounded local solve of `docs/design/LOCAL_GROUNDED_DIFFUSION.md`;
    plan in the README under "Memory at a million folders".

12. **GPU runs of the array-step module.** `check_arrays.py`,
    `check_sweeps.py` and `measure_cg_memory.py` each take
    `--torch-device cuda`. GPU results for the first slices arrived in
    commit `059e3c8` and have not been folded into the README.
