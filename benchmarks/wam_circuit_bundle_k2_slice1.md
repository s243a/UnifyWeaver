# A15 Slice 1 — Guarded k=2 `put_constant` Bundle Benchmark

Question: can a guarded two-slot `put_constant` bundle preserve exact
reference-machine state and run faster?

## Setup

- Machine: SWI-Prolog 9.x Prolog IR evaluator (`cir_eval_compiled/4`)
- Programs: 16 instructions + `proceed` (heap 24, 4 A-regs)
- Modes:
  - `single` — repeated full `cir_lower_step` circuit
  - `serial2` — two full step lowerings concatenated in one pass
  - `parallel` — specialized guarded k=2 `put_constant` circuit when
    guards pass; else exact 1-step fallback
- Wall time: mean of 10 full program runs after warmup

## Results

| Program | Mode | Wall ms | Op count | SSA depth | Avg steps/pass | Passes |
|---|---|---:|---:|---:|---:|---:|
| straight_put_constant | single | 5010.72 | 8744 | 382 | 1.00 | 17 |
| straight_put_constant | serial2 | 6495.52 | 17488 | 764 | 1.89 | 9 |
| straight_put_constant | parallel | 423.77 | 915 | 9 | 1.89 | 9 |
| mixed_put_get | single | 5397.11 | 8744 | 382 | 1.00 | 17 |
| mixed_put_get | serial2 | 6469.24 | 17488 | 764 | 1.89 | 9 |
| mixed_put_get | parallel | 4766.24 | 915 | 9 | 1.00 | 17 |

Re-run:

```bash
swipl -q -g "consult('tests/test_wam_circuit_bundle.pl'), run_bundle_benchmark, halt." -t halt
```

## Verdict

- **Exactness:** yes — parity suite matches `ref_wam_step/3` on every wire/table
  (happy path, capacity, budget, absorbing halt, PDL, negatives).
- **Speed:** yes on straight-line `put_constant` pairs (~12× wall-time vs single
  step in this Prolog evaluator), driven by a much smaller specialized circuit
  (915 ops / depth 9 vs 8744 ops / depth 382).
- **Serial unrolling does not help** here: concatenating two full steps doubles
  op count and SSA depth and is slower than single-step.
- **Mixed programs** mostly miss the `put_constant` guard, so parallel mode
  falls back to 1-step (avg steps/pass = 1.0) and wall time ≈ single-step.

Op count / SSA depth for `parallel` describe the specialized bundle circuit
itself; on mixed workloads that circuit is rarely entered.
