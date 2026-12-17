# PTX backend: GPU parity and per-step timing

The PTX backend (`src/unifyweaver/targets/wam_circuit_py/ptx_codegen.py`,
`ptx_backend.py`) is opt-in; JAX stays the default Circuit IR backend. It
turns one circuit step into one PTX kernel, where each GPU thread runs the
whole step for one state.

Nothing here has been run on a GPU yet. The cloud session that wrote it has
none, so this is the procedure for a CUDA machine (written for a GTX 1660
SUPER, `sm_75`).

## Start here: CUDA smoke test

Run this first. It is small, needs no SWI-Prolog or fixtures, and is the
first time the CUDA loader actually runs:

```bash
pip install numpy cuda-python
python3 benchmarks/wam_circuit_ptx/cuda_smoke.py
```

On nine synthetic circuits that use every op kind, it checks the following:
- the generated kernel loads through the CUDA driver;
- one step on the GPU equals the PTX-semantics CPU simulator and the NumPy
  reference, with the same exception type and message for the three circuits
  that must fail;
- a batch of 513 threads with *different* states gives, on every thread, the
  simulator's raw result on that state: wires, tables, first failing check,
  its value, and the incomplete latch;
- a 3-step loop matches the simulator at every step.

On success it prints `CUDA_SMOKE PASS 31/31` and exits 0. A failed check
exits 1, and no visible CUDA device exits 2. `--target sm_86` and similar
pick another GPU. `--dry-run-sim` substitutes the simulator for the GPU, to
check the script itself; it says nothing about the loader.

## Setup for the full runs

From the repo root:

```bash
pip install numpy cuda-python "jax[cuda12]" nvidia-cuda-nvcc-cu12
export WAM_CIRCUIT_FIXTURE_CACHE_DIR=$(mktemp -d)
swipl -q -g main -t halt tests/wam_circuit_numpy_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/m1.jsonl"
swipl -q -g main -t halt tests/wam_circuit_numpy_step_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/m2a.jsonl"
swipl -q -g main -t halt tests/wam_circuit_m2bc_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/m2bc.jsonl"
```

## Parity on the GPU

Every M1 final state and every M2a and M2b/M2c step, on the GPU, against
the Prolog `expected` data and NumPy, plus the exact-mode regressions and a
257-thread batched launch:

```bash
WAM_CIRCUIT_PTX_ENGINE=cuda python3 tests/test_wam_circuit_ptx_parity.py
```

It prints `PTX_PARITY_COUNTS engine=cuda ...` at the end.

## Per-step timing against JAX

```bash
python3 benchmarks/wam_circuit_ptx/compare_ptx_jax.py --limit 10 --batch 4096 --json ptx_vs_jax.json
```

For the largest distinct circuits in each fixture set it checks parity, then
reports the following, with device times taken from CUDA events and JAX's
`block_until_ready`:
- one PTX step launch for one state;
- one launch for 4096 states, plus the cost per state;
- the driver's JIT time for the PTX;
- one warm JAX whole-circuit step (`jax_circuit_jit`, one `lax.scan`
  program), plus its compile time.

JAX's scan JIT only handles affine ops with up to two terms, so it reports
other circuits as unsupported. Use `--target` for other GPUs, e.g.
`--target sm_86` on Ampere.

## What to expect

- The PTX kernel is straight-line code with one thread per state, so a
  single state doesn't use the GPU well. Batching is where it should pay off.
- The kernel's size grows with the number of ops: up to about 36k PTX lines
  for an M2a step and about 113k for the largest M2b/M2c step.
  `ptxas -O3` assembles them in about 2 s and 11 s on CPU, and the driver's
  JIT at load time is similar.
