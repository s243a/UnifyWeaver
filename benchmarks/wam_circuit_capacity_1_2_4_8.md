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
- Warm method: 1 dry run then mean of 3 timed evals (Prolog / NumPy / JAX);
  Handwired JS uses 1 dry run + mean of 3 Node evals.
- Timing noise: single-host wall times; treat as order-of-magnitude.

## Results

| Workload | Budget | Mode | Backend | Depth | Ops | Peak cells | Compile ms | Warm ms | Ticks in call | Cont | Fallback | Bundling |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| compound_pdl | 1 | serial_unroll | handwired_js | 765 | 10441 | 82 | 69.21 | 11.69 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax | 765 | 10441 | 82 | 69.21 | 1598.71 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | numpy | 765 | 10441 | 82 | 69.21 | 23.47 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | prolog | 765 | 10441 | 82 | 70.14 | 833.35 | 1 | 2 | 0 | n/a_serial |
| compound_pdl | 2 | serial_unroll | handwired_js | 1523 | 20882 | 82 | 148.76 | 18.99 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax | 1523 | 20882 | 82 | 148.76 | 3174.69 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | numpy | 1523 | 20882 | 82 | 148.76 | 47.25 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | prolog | 1523 | 20882 | 82 | 149.44 | 1921.02 | 2 | 1 | 0 | n/a_serial |
| compound_pdl | 4 | serial_unroll | handwired_js | 3039 | 41764 | 82 | 316.99 | 33.63 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax | 3039 | 41764 | 82 | 316.99 | 6338.65 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | numpy | 3039 | 41764 | 82 | 316.99 | 95.87 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | prolog | 3039 | 41764 | 82 | 318.55 | 5506.59 | 3 | 0 | 0 | n/a_serial |
| compound_pdl | 8 | serial_unroll | handwired_js | 6071 | 83528 | 82 | 689.88 | 66.82 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax | 6071 | 83528 | 82 | 689.88 | 12650.04 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | numpy | 6071 | 83528 | 82 | 689.88 | 193.08 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | prolog | 6071 | 83528 | 82 | 701.65 | 47820.16 | 3 | 0 | 0 | n/a_serial |
| nested_calls | 1 | serial_unroll | handwired_js | 270 | 3880 | 93 | 23.60 | 5.46 | 1 | 9 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax | 270 | 3880 | 93 | 23.60 | 588.38 | 1 | 9 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | numpy | 270 | 3880 | 93 | 23.60 | 8.87 | 1 | 9 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | prolog | 270 | 3880 | 93 | 26.74 | 285.13 | 1 | 9 | 0 | n/a_serial |
| nested_calls | 2 | serial_unroll | handwired_js | 540 | 7760 | 93 | 51.65 | 9.19 | 2 | 8 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax | 540 | 7760 | 93 | 51.65 | 1160.60 | 2 | 8 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | numpy | 540 | 7760 | 93 | 51.65 | 17.79 | 2 | 8 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | prolog | 540 | 7760 | 93 | 52.99 | 596.25 | 2 | 8 | 0 | n/a_serial |
| nested_calls | 4 | serial_unroll | handwired_js | 1080 | 15520 | 93 | 106.43 | 16.08 | 4 | 6 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax | 1080 | 15520 | 93 | 106.43 | 2344.06 | 4 | 6 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | numpy | 1080 | 15520 | 93 | 106.43 | 35.67 | 4 | 6 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | prolog | 1080 | 15520 | 93 | 113.59 | 1327.68 | 4 | 6 | 0 | n/a_serial |
| nested_calls | 8 | serial_unroll | handwired_js | 2160 | 31040 | 93 | 222.27 | 26.27 | 8 | 2 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax | 2160 | 31040 | 93 | 222.27 | 4599.40 | 8 | 2 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | numpy | 2160 | 31040 | 93 | 222.27 | 71.16 | 8 | 2 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | prolog | 2160 | 31040 | 93 | 230.12 | 3354.12 | 8 | 2 | 0 | n/a_serial |
| straight_writes | 1 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 2.43 | 2.58 | 0 | 6 | 1 | k2_multipass_only |
| straight_writes | 1 | serial_unroll | handwired_js | 382 | 6504 | 153 | 51.19 | 9.35 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax | 382 | 6504 | 153 | 51.19 | 981.42 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | numpy | 382 | 6504 | 153 | 51.19 | 14.74 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | prolog | 382 | 6504 | 153 | 51.05 | 218.75 | 1 | 6 | 0 | n/a_serial |
| straight_writes | 2 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 2.26 | 141.97 | 2 | 5 | 0 | k2_multipass_only |
| straight_writes | 2 | serial_unroll | handwired_js | 764 | 13008 | 153 | 92.33 | 14.66 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax | 764 | 13008 | 153 | 92.33 | 1977.65 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | numpy | 764 | 13008 | 153 | 92.33 | 29.41 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | prolog | 764 | 13008 | 153 | 95.99 | 528.79 | 2 | 5 | 0 | n/a_serial |
| straight_writes | 4 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 2.27 | 279.38 | 4 | 3 | 0 | k2_multipass_only |
| straight_writes | 4 | serial_unroll | handwired_js | 1528 | 26016 | 153 | 195.48 | 24.75 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax | 1528 | 26016 | 153 | 195.48 | 4044.80 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | numpy | 1528 | 26016 | 153 | 195.48 | 59.28 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | prolog | 1528 | 26016 | 153 | 201.76 | 3178.71 | 4 | 3 | 0 | n/a_serial |
| straight_writes | 8 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 2.24 | 414.10 | 6 | 0 | 1 | k2_multipass_only |
| straight_writes | 8 | serial_unroll | handwired_js | 3056 | 52032 | 153 | 425.29 | 42.86 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax | 3056 | 52032 | 153 | 425.29 | 8116.55 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | numpy | 3056 | 52032 | 153 | 425.29 | 119.35 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | prolog | 3056 | 52032 | 153 | 424.04 | 12894.10 | 7 | 0 | 0 | n/a_serial |

## Caveats

- `compile_ms` for NumPy/JAX/Handwired is the Prolog lower+compile time of the
  exported op list (backends consume prepared primitives).
- `guarded_bundle_k2` at budgets 4/8 is multipass over a compiled k=2 window,
  not a single compiled 4/8-tick parallel bundle.
- Full `cir_lower_step` mux dominates op count/depth; specialization is a
  separate A15 Slice 1 result (`benchmarks/wam_circuit_bundle_k2_slice1.md`).
- Peak state cells = sum of declared table sizes (static footprint).

## Re-run

```bash
python3 scripts/benchmark_wam_circuit_capacity.py
swipl -q -g run_tests -t halt tests/test_wam_circuit_capacity.pl
python3 -m unittest tests.test_wam_circuit_capacity_backends -v
```
