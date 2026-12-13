# Tree distance on CPU and GPU: a cost model fitted to the crossover benchmark

Status: proposal / measurement note. Draft, not part of the GPU merge stack.

Related: #4468 (SWI `distance_batch/4`), #4469 (resident JAX tables), #4470 (NumPy host boundary).
Benchmark, data summaries, harness and the fitting script: `benchmarks/jax_gpu_crossover/`.

## Why this note exists

Before the benchmark we predicted when the GPU path in #4469 would beat SWI-Prolog and JAX on the CPU.
The predictions used assumed constants. The crossover benchmark (2026-12-12, GTX 1660 SUPER, i7-10700KF,
WSL, JAX 0.6.2, SWI 9.2.9, #4469 head 2a58f67) measured every stage on ten tree shapes. This note
states the model, fits its constants to those measurements, and shows how closely the fitted model
reproduces the measured crossovers. This is an **in-sample fit for this machine**: the constants are
fitted on the same workloads they are scored against, so it describes these measurements and is not a
validated rule for automatic placement. It also records why the earlier predictions were off.

## The model

All times are for one batch of `B` pairs, integer distances, one call per batch.

**SWI (#4468).** `distance_batch/4` walks root-first paths pair by pair, so its cost is linear in `B`
and grows with the depth of the lowest common ancestor `ℓ`:

    T_swi(B) = B · c,    c = a + β·(ℓ + 1) + μ·[SWI's tree tables don't fit in last-level cache]

**JAX (#4469), either device.** The resident table gathers two padded rows of width `W = max depth + 1`
per pair. The cost per pair does not depend on `ℓ`:

    T_dev(B) = F_dev + B · (g_dev + h)

- `F_dev`: fixed cost per call (dispatch, send, synchronize, copy back).
- `g_dev`: device cost per pair.
  - GPU: `g = g0 + g_W · W`. In practice nearly flat: transfer and launch dominate, not the gather.
  - JAX on CPU: `g = g_warm · W` while the JAX table fits in L3, otherwise `g = c0 + g_cold · W`.
- `h`: host pack and decode per pair. With #4470's NumPy boundary this is a few nanoseconds; with the
  PR's Python loop it is about a microsecond and swamps everything else.

**Crossovers.**

    GPU vs SWI:      B* = F_gpu / (c − g_gpu − h)
    GPU vs JAX-CPU:  B* = (F_gpu − F_cpu) / (g_cpu − g_gpu),   only if g_cpu > g_gpu, otherwise no crossover

The second formula is the important one for placement decisions. The GPU saves `g_cpu − g_gpu` per
pair and must pay back an extra fixed cost of about 1–2 ms per call. When the per-pair saving is small,
the crossover moves by large factors for small changes in either number.

## Fitted constants

Fitted by `benchmarks/jax_gpu_crossover/code/fit_cost_model.py` from `summary.md` and
`summary_large_rerun.md`. Per-config `F` and `g` are least-squares fits on
`B ≥ 16,384` (device stages: send + compute + copy). Global constants are fitted across configs, and
every model value below uses only the global constants. All of it is in-sample.

| constant | value | meaning |
|---|---:|---|
| `a` | 1.22 µs | SWI cost per pair at the root |
| `β` | 0.079 µs per level | SWI cost per level of LCA depth |
| `μ` | 0.31 µs | SWI penalty when its tables exceed 16 MB |
| `g0` (GPU) | 13.2 ns | GPU cost per pair, intercept |
| `g_W` (GPU) | 0.009 ns per column | GPU cost per row column (negligible) |
| `g_warm` (CPU) | 0.32 ns per column | JAX-CPU, table fits in L3 |
| `c0`, `g_cold` (CPU) | 6.97 ns + 1.10 ns per column | JAX-CPU, table larger than L3 |
| `F_gpu` small batches | 0.93 ms | GPU end to end at B = 256 |
| `F_gpu` large batches | 2.0 ms | GPU device fixed cost fitted on B ≥ 16k |
| `F_cpu` large batches | 0.60 ms | JAX-CPU device fixed cost fitted on B ≥ 16k |
| `F_gpu − F_cpu` | 1.49 ms (IQR 1.11–1.92) | extra fixed cost the GPU has to pay back |
| `h` (NumPy host) | 7.9 ns | pack + decode per pair, integer arm |
| `h` (Python host) | 1,114 ns | the PR's own loop, for comparison |

The GPU fixed cost steps from about 0.9 ms to about 2 ms somewhere between 8k and 16k pairs, in the
send and copy stages. The cause is not known yet (pinned-buffer size, a second transfer chunk, or the
desktop sharing the GPU are candidates). The model uses the small-batch value for the SWI crossover,
which happens at a few hundred pairs, and the large-batch value for the JAX-CPU crossover.

## How the measurements fit

![Measured times and the fitted model](../../benchmarks/jax_gpu_crossover/fig/fit_time_vs_batch.png)

![Model and measured crossovers (in-sample)](../../benchmarks/jax_gpu_crossover/fig/fit_crossover_pred_vs_meas.png)

In the table, "none ≤1M" means no sustained GPU win through the largest tested batch (1,048,576 pairs);
for the model column it means `g_cpu ≤ g_gpu`. Measured brackets run from the last batch size where the GPU loses to the first size from which it
stays ahead. The fitting script uses this simple rule, so a knife-edge case can land one grid step
away from the hand-judged bracket in the benchmark README (d7_k7: 262k–524k here, 524k–1M there).

| config | W | JAX table | SWI µs/pair meas / model | JAX-CPU ns/pair meas / model | GPU ns/pair meas / model | vs SWI meas / model | vs JAX-CPU meas / model (IQR) |
|---|---:|---:|---|---|---|---|---|
| 1M binary, random | 20 | 122 MB | 1.79 / 1.69 | 32.5 / 28.9 | 15.8 / 13.4 | 384–512 / 556 | 131k–262k / 96k (72k–123k) |
| 1M binary, same subtree | 20 | 122 MB | 3.21 / 2.93 | 28.4 / 28.9 | 15.8 / 13.4 | 256–384 / 319 | 65k–131k / 96k (72k–123k) |
| 255-node binary | 8 | 17 KB | 1.56 / 1.37 | 2.4 / 2.5 | 12.9 / 13.3 | 512–768 / 691 | none ≤1M / none |
| 1M, k = 4 | 11 | 84 MB | 1.68 / 1.64 | 24.2 / 19.0 | 24.9 / 13.3 | 384–512 / 573 | 524k–1M / 259k (193k–333k) |
| 1M, k = 16 | 6 | 63 MB | 1.64 / 1.61 | 15.3 / 13.6 | 11.1 / 13.2 | 384–512 / 582 | 524k–1M / 4.7M (3.5M–6.1M) |
| 1M, k = 1024 | 3 | 50 MB | 1.52 / 1.61 | 8.4 / 10.3 | 11.8 / 13.2 | 512–768 / 584 | none ≤1M / none |
| depth 7, 21,845 nodes | 8 | 1.5 MB | 1.21 / 1.32 | 2.7 / 2.5 | 6.3 / 13.3 | 768–1,024 / 713 | none ≤1M / none |
| depth 7, 335,923 nodes | 8 | 23 MB | 1.53 / 1.63 | 7.9 / 15.8 | 11.1 / 13.3 | 384–512 / 578 | none ≤1M / 598k (447k–770k) |
| depth 7, 960,800 nodes | 8 | 65 MB | 1.62 / 1.62 | 15.7 / 15.8 | 9.9 / 13.3 | 768–1,024 / 580 | 262k–524k / 598k (447k–770k) |
| broom, depth 499 | 500 | 407 MB | 39.4 / 41.0 | 556 / 556 | 17.5 / 17.7 | ≤256 / 23 | 4,096–6,144 / 2,772 (2,071–3,567) |

**Against SWI** the in-sample fit is good: every model value lands within about 1.5× of the measured bracket,
including the same-subtree case (deep LCA, higher `c`) and the broom.

**Against JAX on the CPU** the model gets the structure right and the numbers to within about 2×
where the margin is real:
- It gives no crossover exactly where the GPU had no sustained win through the largest tested batch (small trees,
  and k = 1024 where rows are only 3 wide).
- It gets the broom (4k vs 2.8k) and the 1M binary tree (65k–262k vs 72k–123k).
- It misses where the per-pair saving is close to zero. For k = 16 the saving is about 1 ns per pair
  and the model value runs off to millions. For the 335,923-node depth-7 tree the model gives a crossover near 598k pairs, but the GPU
  did not sustain a win through 1M. The JAX table there is 23 MB,
  just past L3, and the CPU behaves as if it still fits (7.9 ns measured vs 15.8 modeled).

## What this means for placement

- **GPU vs SWI is decided by host code, not by the device.** With the NumPy boundary (#4470) any JAX
  placement beats SWI from a few hundred pairs; JAX on the CPU gets there as early as the GPU does.
  With the PR's Python readout the break-even moves to thousands of pairs.
- **GPU vs JAX-CPU is decided by row width and cache.** The GPU's per-pair cost is roughly flat at
  13–18 ns. The CPU's grows with `W` once the table leaves L3. So the GPU wins on deep trees (broom:
  26× on compute at 131k pairs) and on large, moderately deep trees at very large batches (2× at 1M
  pairs on the 1M binary tree). It does not win on shallow or small trees at any batch size tested.
- **A placement rule needs a margin.** Because the crossover is the ratio of two small numbers, a
  rule like "use the GPU when `B · (g_cpu − g_gpu)` exceeds `F_gpu − F_cpu` by 2× or more" is safer
  than the bare formula, and the constants need checking on other workloads and machines before
  they drive automatic placement.

## Why the earlier predictions were off

| prediction | assumed | measured |
|---|---|---|
| ~40× over SWI at 16,384 pairs on the 1M tree | `F_gpu` 0.9 ms, `g_gpu` ~4 ns | device stages 2.26 ms at 16k (fixed cost steps up), `g_gpu` ~16 ns: 12× in the clean rerun |
| SWI cold cost 2.8 µs per pair on 1M nodes | estimate | 1.79 µs |
| ~330–540 pairs vs SWI on million-node trees | – | 384–512: this one held |
| ~1,200 pairs on the small tree | – | 512–768 with NumPy host code |

## Caveats

- One machine, WSL, and the GPU also drives the desktop.
- Six SWI samples were dropped as wall-clock glitches (≤ 0 or < 0.7× the cell median).
- In the main sweep, runs 4–5 of the headline, subtree and small configs had GPU compute 4–40× slower
  for whole processes, cause unknown. Those configs use the clean rerun (3 runs, 9 reps) for B ≥ 16,384.
- Mean LCA depth is computed by sampling the same k-ary trees; for the same-subtree config it is
  set from the construction (depth 16 subtree root), about 16.75.
- The checked-residue arm is not modeled here. With NumPy host code its decode costs about
  0.35–0.44 µs per pair and dominates both devices at large batches.
- SWI above 65,536 pairs (16,384 on the broom) is extrapolated linearly in the benchmark tables.

## Reproducing

    python3 benchmarks/jax_gpu_crossover/code/fit_cost_model.py benchmarks/jax_gpu_crossover <out_dir>

writes `model.json`, `fit_table.md` and the two figures. It reads only the two committed summaries;
the raw per-rep files and `cells.csv` stay out of the repository.
