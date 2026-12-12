# WAM Circuit Multi-Tick Capacity (1/2/4/8)

Proposal sketch: `docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md`
section *Multi-tick capacity test sketch (existing backends)*.

## Setup

- Machine: `cursor / Linux-6.18.67+-x86_64-with-glibc2.39 / Python 3.12.3`
- JAX default_backend: `cpu`
- JAX devices: `cpu:0`
- Oracle: serial exact `ref_wam_step/3` reference ticks (not instructions).
- Modes: `serial_unroll` (N concatenated full step lowerings in one call);
  `guarded_bundle_k2` (Prolog A15 only; multipass k=2 window within budget).
- Bundling: **unsupported** on NumPy / JAX / Handwired JS.
- 24 transformer MLP blocks are a **reference budget only** — this report
  does **not** convert IR dependency depth into layer-equivalence.
- Tick columns:
  - `Ticks/inv` = reference ticks completed in **one** compiled invocation
  - `Invocs` / `Compiled ticks` = number of compiled invocations and their
    total reference ticks (e.g. three k=2 passes ⇒ 2 / 3 / 6)
  - `Cont` = continuation ticks still needed after the measured window
  - `Fallback` = host exact-step ticks (never counted as compiled ticks)
- Timing columns:
  - `lower_ms` = shared Prolog IR lowering time
  - `backend_compile_ms` = backend-local setup / first-call time:
    - `jax_jit`: — (whole-circuit compile counted only in `jit_compile_ms`)
    - `jax_jit_primitives` / `jax_eager`: first-call / first-touch wall time
    - `handwired_js`: — (no separate compile; see `warm_ms`)
  - `jit_compile_ms` = whole-circuit `.lower(...).compile()` only (`jax_jit`)
  - `warm_ms` = mean of 3 timed runs:
    - JAX/NumPy/Prolog: post-compile warm runs (`block_until_ready` for JAX)
    - `handwired_js`: fresh-process evals (Node startup excluded; timed inside process)
- `Peak cells (static)` = sum of declared table sizes (static footprint).
- JAX labels:
  - `jax_jit` = whole-circuit `jax.jit` of pure array state→state eval
    (op list encoded + `lax.scan` interpreter; compile via `.lower().compile()`)
  - `jax_jit_primitives` = Python op-loop with per-primitive `jax.jit`
  - `jax_eager` = Python op-loop, no JIT
- Timing noise: single-host wall times; treat as order-of-magnitude.

## Results

| Workload | Budget | Mode | Backend | Depth | Ops | Peak cells (static) | lower_ms | backend_compile_ms | jit_compile_ms | warm_ms | Ticks/inv | Invocs | Compiled ticks | Cont | Fallback | Bundling |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| compound_pdl | 1 | serial_unroll | handwired_js | 765 | 10441 | 82 | 0.97 | — | — | 15.08 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_eager | 765 | 10441 | 82 | 0.97 | 1690.69 | — | 1622.64 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_jit | 765 | 10441 | 82 | 0.97 | — | 442.73 | 17.13 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_jit_primitives | 765 | 10441 | 82 | 0.97 | 809.44 | — | 735.94 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | numpy | 765 | 10441 | 82 | 0.97 | 0.05 | — | 24.02 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | prolog | 765 | 10441 | 82 | 1.37 | 68.31 | — | 840.92 | 1 | 1 | 1 | 2 | 0 | n/a_serial |
| compound_pdl | 2 | serial_unroll | handwired_js | 1523 | 20882 | 82 | 2.16 | — | — | 22.08 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_eager | 1523 | 20882 | 82 | 2.16 | 3227.60 | — | 3299.08 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_jit | 1523 | 20882 | 82 | 2.16 | — | 430.92 | 60.87 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_jit_primitives | 1523 | 20882 | 82 | 2.16 | 1472.19 | — | 1526.47 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | numpy | 1523 | 20882 | 82 | 2.16 | 0.05 | — | 48.09 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | prolog | 1523 | 20882 | 82 | 2.86 | 146.76 | — | 1935.89 | 2 | 1 | 2 | 1 | 0 | n/a_serial |
| compound_pdl | 4 | serial_unroll | handwired_js | 3039 | 41764 | 82 | 3.85 | — | — | 34.18 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_eager | 3039 | 41764 | 82 | 3.85 | 6561.25 | — | 6642.25 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_jit | 3039 | 41764 | 82 | 3.85 | — | 431.33 | 235.19 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_jit_primitives | 3039 | 41764 | 82 | 3.85 | 2927.51 | — | 3032.70 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | numpy | 3039 | 41764 | 82 | 3.85 | 0.06 | — | 96.93 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | prolog | 3039 | 41764 | 82 | 5.60 | 314.53 | — | 5568.10 | 3 | 1 | 3 | 0 | 0 | n/a_serial |
| compound_pdl | 8 | serial_unroll | handwired_js | 6071 | 83528 | 82 | 11.27 | — | — | 62.10 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_eager | 6071 | 83528 | 82 | 11.27 | 13110.49 | — | 13203.26 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_jit | 6071 | 83528 | 82 | 11.27 | — | 418.05 | 943.58 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_jit_primitives | 6071 | 83528 | 82 | 11.27 | 5977.64 | — | 6256.61 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | numpy | 6071 | 83528 | 82 | 11.27 | 0.05 | — | 195.53 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | prolog | 6071 | 83528 | 82 | 12.78 | 691.11 | — | 45274.81 | 3 | 1 | 3 | 0 | 0 | n/a_serial |
| nested_calls | 1 | serial_unroll | handwired_js | 270 | 3880 | 99 | 0.41 | — | — | 5.30 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_eager | 270 | 3880 | 99 | 0.41 | 727.84 | — | 636.53 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_jit | 270 | 3880 | 99 | 0.41 | — | 406.11 | 1.79 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_jit_primitives | 270 | 3880 | 99 | 0.41 | 387.74 | — | 335.51 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | numpy | 270 | 3880 | 99 | 0.41 | 0.05 | — | 9.11 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | prolog | 270 | 3880 | 99 | 1.00 | 24.46 | — | 335.02 | 1 | 1 | 1 | 8 | 0 | n/a_serial |
| nested_calls | 2 | serial_unroll | handwired_js | 540 | 7760 | 99 | 0.79 | — | — | 9.85 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_eager | 540 | 7760 | 99 | 0.79 | 1216.69 | — | 1177.10 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_jit | 540 | 7760 | 99 | 0.79 | — | 420.78 | 8.02 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_jit_primitives | 540 | 7760 | 99 | 0.79 | 558.41 | — | 551.43 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | numpy | 540 | 7760 | 99 | 0.79 | 0.04 | — | 17.95 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | prolog | 540 | 7760 | 99 | 1.28 | 50.89 | — | 601.70 | 2 | 1 | 2 | 7 | 0 | n/a_serial |
| nested_calls | 4 | serial_unroll | handwired_js | 1080 | 15520 | 99 | 1.47 | — | — | 15.83 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_eager | 1080 | 15520 | 99 | 1.47 | 2356.47 | — | 2392.18 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_jit | 1080 | 15520 | 99 | 1.47 | — | 413.52 | 34.84 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_jit_primitives | 1080 | 15520 | 99 | 1.47 | 1117.69 | — | 1104.33 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | numpy | 1080 | 15520 | 99 | 1.47 | 0.04 | — | 35.92 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | prolog | 1080 | 15520 | 99 | 2.02 | 108.28 | — | 1330.80 | 4 | 1 | 4 | 5 | 0 | n/a_serial |
| nested_calls | 8 | serial_unroll | handwired_js | 2160 | 31040 | 99 | 3.11 | — | — | 32.38 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_eager | 2160 | 31040 | 99 | 3.11 | 4796.17 | — | 4912.21 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_jit | 2160 | 31040 | 99 | 3.11 | — | 411.61 | 130.50 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_jit_primitives | 2160 | 31040 | 99 | 3.11 | 2258.05 | — | 2242.87 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | numpy | 2160 | 31040 | 99 | 3.11 | 0.04 | — | 72.51 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | prolog | 2160 | 31040 | 99 | 4.45 | 223.86 | — | 3411.81 | 8 | 1 | 8 | 1 | 0 | n/a_serial |
| straight_writes | 1 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.21 | 3.23 | — | 2.70 | 0 | 0 | 0 | 6 | 1 | k2_multipass_only |
| straight_writes | 1 | serial_unroll | handwired_js | 382 | 6504 | 153 | 1.29 | — | — | 9.26 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_eager | 382 | 6504 | 153 | 1.29 | 1266.45 | — | 1024.70 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_jit | 382 | 6504 | 153 | 1.29 | — | 450.64 | 3.77 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_jit_primitives | 382 | 6504 | 153 | 1.29 | 631.74 | — | 439.11 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | numpy | 382 | 6504 | 153 | 1.29 | 0.10 | — | 15.02 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | prolog | 382 | 6504 | 153 | 1.14 | 50.14 | — | 217.66 | 1 | 1 | 1 | 6 | 0 | n/a_serial |
| straight_writes | 2 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.01 | 2.28 | — | 122.42 | 2 | 1 | 2 | 5 | 0 | k2_multipass_only |
| straight_writes | 2 | serial_unroll | handwired_js | 764 | 13008 | 153 | 0.90 | — | — | 14.64 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_eager | 764 | 13008 | 153 | 0.90 | 2052.90 | — | 2057.97 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_jit | 764 | 13008 | 153 | 0.90 | — | 448.14 | 25.37 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_jit_primitives | 764 | 13008 | 153 | 0.90 | 878.28 | — | 894.36 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | numpy | 764 | 13008 | 153 | 0.90 | 0.05 | — | 30.09 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | prolog | 764 | 13008 | 153 | 0.91 | 94.99 | — | 540.45 | 2 | 1 | 2 | 5 | 0 | n/a_serial |
| straight_writes | 4 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.02 | 2.28 | — | 242.29 | 2 | 2 | 4 | 3 | 0 | k2_multipass_only |
| straight_writes | 4 | serial_unroll | handwired_js | 1528 | 26016 | 153 | 1.80 | — | — | 25.03 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_eager | 1528 | 26016 | 153 | 1.80 | 4156.09 | — | 4171.70 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_jit | 1528 | 26016 | 153 | 1.80 | — | 450.24 | 94.03 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_jit_primitives | 1528 | 26016 | 153 | 1.80 | 1978.97 | — | 1821.56 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | numpy | 1528 | 26016 | 153 | 1.80 | 0.05 | — | 60.39 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | prolog | 1528 | 26016 | 153 | 1.87 | 200.59 | — | 3208.69 | 4 | 1 | 4 | 3 | 0 | n/a_serial |
| straight_writes | 8 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.02 | 2.24 | — | 361.83 | 2 | 3 | 6 | 0 | 1 | k2_multipass_only |
| straight_writes | 8 | serial_unroll | handwired_js | 3056 | 52032 | 153 | 4.49 | — | — | 45.52 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_eager | 3056 | 52032 | 153 | 4.49 | 8346.39 | — | 8401.19 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_jit | 3056 | 52032 | 153 | 4.49 | — | 408.71 | 358.82 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_jit_primitives | 3056 | 52032 | 153 | 4.49 | 3618.18 | — | 3746.19 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | numpy | 3056 | 52032 | 153 | 4.49 | 0.05 | — | 121.42 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | prolog | 3056 | 52032 | 153 | 4.74 | 421.06 | — | 12979.97 | 7 | 1 | 7 | 0 | 0 | n/a_serial |

## Caveats

- `lower_ms` is shared Prolog lowering; backends reuse the exported op list.
- `guarded_bundle_k2` at budgets 4/8 is multipass over a compiled k=2 window,
  not a single compiled 4/8-tick parallel bundle. Report ticks/inv = 2 with
  Invocs = N, not N×2 as one forward pass.
- Full `cir_lower_step` mux dominates op count/depth; specialization is a
  separate A15 Slice 1 result (`benchmarks/wam_circuit_bundle_k2_slice1.md`).
- Peak cells (static) is declared table footprint, not measured live occupancy.

## Re-run

```bash
python3 scripts/benchmark_wam_circuit_capacity.py
swipl -q -g run_tests -t halt tests/test_wam_circuit_capacity.pl
python3 -m unittest tests.test_wam_circuit_capacity_backends -v
```
