# WAM Circuit Multi-Tick Capacity (1/2/4/8)

Proposal sketch: `docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md`
section *Multi-tick capacity test sketch (existing backends)*.

## Setup

- Machine: `cursor / Linux-6.18.67+-x86_64-with-glibc2.39 / Python 3.12.3`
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
  - `backend_compile_ms` = backend-local compile/load/setup
  - `jit_compile_ms` = JAX first-call trace+compile (`block_until_ready`);
    only set for `jax_jit` rows
  - `warm_ms` = mean of 3 post-compile runs
- `Peak cells (static)` = sum of declared table sizes (static footprint).
- `jax_jit` uses `JaxBackend(jit_primitives=True)`; `jax_eager` is separate.
- Timing noise: single-host wall times; treat as order-of-magnitude.

## Results

| Workload | Budget | Mode | Backend | Depth | Ops | Peak cells (static) | lower_ms | backend_compile_ms | jit_compile_ms | warm_ms | Ticks/inv | Invocs | Compiled ticks | Cont | Fallback | Bundling |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| compound_pdl | 1 | serial_unroll | handwired_js | 765 | 10441 | 82 | 0.97 | 11.75 | — | 11.59 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_eager | 765 | 10441 | 82 | 0.97 | 1695.84 | — | 1627.12 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_jit | 765 | 10441 | 82 | 0.97 | 816.68 | 816.68 | 742.97 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | numpy | 765 | 10441 | 82 | 0.97 | 0.05 | — | 23.54 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | prolog | 765 | 10441 | 82 | 1.37 | 68.31 | — | 840.92 | 1 | 1 | 1 | 2 | 0 | n/a_serial |
| compound_pdl | 2 | serial_unroll | handwired_js | 1523 | 20882 | 82 | 2.21 | 19.63 | — | 18.40 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_eager | 1523 | 20882 | 82 | 2.21 | 3280.21 | — | 3312.97 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_jit | 1523 | 20882 | 82 | 2.21 | 1473.53 | 1473.53 | 1541.12 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | numpy | 1523 | 20882 | 82 | 2.21 | 0.04 | — | 47.27 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | prolog | 1523 | 20882 | 82 | 2.86 | 146.76 | — | 1935.89 | 2 | 1 | 2 | 1 | 0 | n/a_serial |
| compound_pdl | 4 | serial_unroll | handwired_js | 3039 | 41764 | 82 | 4.03 | 31.82 | — | 34.90 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_eager | 3039 | 41764 | 82 | 4.03 | 6509.06 | — | 6530.91 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_jit | 3039 | 41764 | 82 | 4.03 | 2957.88 | 2957.88 | 3044.44 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | numpy | 3039 | 41764 | 82 | 4.03 | 0.05 | — | 95.20 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | prolog | 3039 | 41764 | 82 | 5.60 | 314.53 | — | 5568.10 | 3 | 1 | 3 | 0 | 0 | n/a_serial |
| compound_pdl | 8 | serial_unroll | handwired_js | 6071 | 83528 | 82 | 9.56 | 57.87 | — | 57.89 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_eager | 6071 | 83528 | 82 | 9.56 | 13056.32 | — | 13526.40 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_jit | 6071 | 83528 | 82 | 9.56 | 6572.61 | 6572.61 | 7568.16 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | numpy | 6071 | 83528 | 82 | 9.56 | 0.05 | — | 192.49 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | prolog | 6071 | 83528 | 82 | 12.78 | 691.11 | — | 45274.81 | 3 | 1 | 3 | 0 | 0 | n/a_serial |
| nested_calls | 1 | serial_unroll | handwired_js | 270 | 3880 | 99 | 0.41 | 5.37 | — | 5.37 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_eager | 270 | 3880 | 99 | 0.41 | 704.66 | — | 601.95 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_jit | 270 | 3880 | 99 | 0.41 | 378.55 | 378.55 | 328.60 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | numpy | 270 | 3880 | 99 | 0.41 | 0.05 | — | 8.98 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | prolog | 270 | 3880 | 99 | 1.00 | 24.46 | — | 335.02 | 1 | 1 | 1 | 8 | 0 | n/a_serial |
| nested_calls | 2 | serial_unroll | handwired_js | 540 | 7760 | 99 | 0.78 | 9.37 | — | 18.98 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_eager | 540 | 7760 | 99 | 0.78 | 1196.06 | — | 1186.23 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_jit | 540 | 7760 | 99 | 0.78 | 557.03 | 557.03 | 554.27 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | numpy | 540 | 7760 | 99 | 0.78 | 0.04 | — | 17.70 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | prolog | 540 | 7760 | 99 | 1.28 | 50.89 | — | 601.70 | 2 | 1 | 2 | 7 | 0 | n/a_serial |
| nested_calls | 4 | serial_unroll | handwired_js | 1080 | 15520 | 99 | 1.47 | 14.68 | — | 15.17 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_eager | 1080 | 15520 | 99 | 1.47 | 2380.94 | — | 2374.00 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_jit | 1080 | 15520 | 99 | 1.47 | 1111.05 | 1111.05 | 1099.90 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | numpy | 1080 | 15520 | 99 | 1.47 | 0.04 | — | 35.86 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | prolog | 1080 | 15520 | 99 | 2.02 | 108.28 | — | 1330.80 | 4 | 1 | 4 | 5 | 0 | n/a_serial |
| nested_calls | 8 | serial_unroll | handwired_js | 2160 | 31040 | 99 | 3.11 | 26.01 | — | 25.73 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_eager | 2160 | 31040 | 99 | 3.11 | 4777.72 | — | 4763.94 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_jit | 2160 | 31040 | 99 | 3.11 | 2217.12 | 2217.12 | 2280.27 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | numpy | 2160 | 31040 | 99 | 3.11 | 0.05 | — | 71.57 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | prolog | 2160 | 31040 | 99 | 4.45 | 223.86 | — | 3411.81 | 8 | 1 | 8 | 1 | 0 | n/a_serial |
| straight_writes | 1 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.21 | 3.23 | — | 2.70 | 0 | 0 | 0 | 6 | 1 | k2_multipass_only |
| straight_writes | 1 | serial_unroll | handwired_js | 382 | 6504 | 153 | 1.30 | 26.71 | — | 14.97 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_eager | 382 | 6504 | 153 | 1.30 | 1249.18 | — | 1015.17 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_jit | 382 | 6504 | 153 | 1.30 | 639.37 | 639.37 | 446.29 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | numpy | 382 | 6504 | 153 | 1.30 | 0.08 | — | 14.81 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | prolog | 382 | 6504 | 153 | 1.14 | 50.14 | — | 217.66 | 1 | 1 | 1 | 6 | 0 | n/a_serial |
| straight_writes | 2 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.01 | 2.28 | — | 122.42 | 2 | 1 | 2 | 5 | 0 | k2_multipass_only |
| straight_writes | 2 | serial_unroll | handwired_js | 764 | 13008 | 153 | 0.88 | 21.69 | — | 27.68 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_eager | 764 | 13008 | 153 | 0.88 | 2046.46 | — | 2042.68 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_jit | 764 | 13008 | 153 | 0.88 | 894.49 | 894.49 | 894.94 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | numpy | 764 | 13008 | 153 | 0.88 | 0.05 | — | 29.55 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | prolog | 764 | 13008 | 153 | 0.91 | 94.99 | — | 540.45 | 2 | 1 | 2 | 5 | 0 | n/a_serial |
| straight_writes | 4 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.02 | 2.28 | — | 242.29 | 2 | 2 | 4 | 3 | 0 | k2_multipass_only |
| straight_writes | 4 | serial_unroll | handwired_js | 1528 | 26016 | 153 | 1.82 | 23.05 | — | 41.11 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_eager | 1528 | 26016 | 153 | 1.82 | 4157.46 | — | 4142.53 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_jit | 1528 | 26016 | 153 | 1.82 | 1980.02 | 1980.02 | 1824.58 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | numpy | 1528 | 26016 | 153 | 1.82 | 0.05 | — | 59.28 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | prolog | 1528 | 26016 | 153 | 1.87 | 200.59 | — | 3208.69 | 4 | 1 | 4 | 3 | 0 | n/a_serial |
| straight_writes | 8 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.02 | 2.24 | — | 361.83 | 2 | 3 | 6 | 0 | 1 | k2_multipass_only |
| straight_writes | 8 | serial_unroll | handwired_js | 3056 | 52032 | 153 | 4.54 | 125.53 | — | 49.82 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_eager | 3056 | 52032 | 153 | 4.54 | 8294.79 | — | 8341.31 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_jit | 3056 | 52032 | 153 | 4.54 | 3698.37 | 3698.37 | 3906.95 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | numpy | 3056 | 52032 | 153 | 4.54 | 0.05 | — | 119.55 | 7 | 1 | 7 | 0 | 0 | unsupported |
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
