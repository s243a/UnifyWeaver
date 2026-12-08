# A15 Slice 1 — Guarded k=2 `put_constant` Bundle Benchmark

Question: can a guarded two-slot `put_constant` bundle preserve exact
reference-machine state and run faster?

## Setup

- Machine: SWI-Prolog 9.x Prolog IR evaluator (`cir_eval_compiled/4`)
- Programs: 16 instructions + `proceed` (heap 24, 4 A-regs)
- Modes:
  - `single` — repeated full `cir_lower_step` circuit
  - `spec_single` — specialized single-step `put_constant` circuit (fallback to full step when not applicable)
  - `parallel` — guarded k=2 `put_constant` circuit when guards pass; else exact 1-step fallback
  - `serial2` — two full step lowerings concatenated in one pass
- Wall time: mean of 10 full program runs after warmup
- Eff ops/depth: average over circuits actually executed (includes fallbacks)

## Results

| Program | Mode | Wall ms | Static ops | Static depth | Eff ops/pass | Eff depth/pass | Avg steps/pass | Passes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| straight_put_constant | single | 3291.31 | 8744 | 382 | 8744.00 | 382.00 | 1.00 | 17 |
| straight_put_constant | spec_single | 280.35 | 459 | 9 | 946.35 | 30.94 | 1.00 | 17 |
| straight_put_constant | parallel | 294.86 | 915 | 9 | 1784.89 | 50.44 | 1.89 | 9 |
| straight_put_constant | serial2 | 6429.45 | 17488 | 764 | 16516.44 | 721.56 | 1.89 | 9 |
| mixed_put_get | single | 4641.66 | 8744 | 382 | 8744.00 | 382.00 | 1.00 | 17 |
| mixed_put_get | spec_single | 2513.23 | 459 | 9 | 4845.18 | 206.47 | 1.00 | 17 |
| mixed_put_get | parallel | 4654.96 | 915 | 9 | 8744.00 | 382.00 | 1.00 | 17 |
| mixed_put_get | serial2 | 6510.53 | 17488 | 764 | 16516.44 | 721.56 | 1.89 | 9 |

Re-run:

```bash
swipl -q -g "consult('tests/test_wam_circuit_bundle.pl'), run_bundle_benchmark, halt." -t halt
```

## Verdict

- **Exactness:** yes — parity suite matches `ref_wam_step/3` on every wire/table,
  including tightened guards (`P>=0`, `HT>=0`, `Ai < ACount`).
- **Specialization vs bundling:** almost all of the wall-time win vs the full step
  mux is **specialization** (8744 → 459 static ops). On straight-line
  `put_constant`, parallel k=2 (~295 ms) is about equal to specialized
  single-step (~280 ms) in this sequential Prolog evaluator — total put ops
  evaluated are nearly identical (`8×915` vs `16×459`).
- **Mixed programs:** parallel rarely commits (eff ops/pass = full single);
  specialized single still helps on the put half (eff ~4845 vs 8744).
- **Serial unrolling** remains slower (doubles static ops/depth).
