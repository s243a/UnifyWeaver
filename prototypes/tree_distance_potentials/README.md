# Tree distance potentials: checks and a JAX GPU port

Scripts behind [TREE_DISTANCE_POTENTIALS.md](../../docs/proposals/TREE_DISTANCE_POTENTIALS.md):

| Script | What it does |
|---|---|
| `check_resistance.py` | NumPy, CPU. Resistance vs common-ancestor distance on trees and DAGs. |
| `check_projection.py` | NumPy, CPU. Random-projection resistance with a batched PCG. |
| `check_leaky.py` | NumPy, CPU. Leaky single-source solves as a ranking signal. |
| `jax_laplacian.py` | **JAX, CPU or GPU.** The sparse solves below, with accuracy checks. |
| `jax_laplacian_report.py` | Merges `jax_laplacian.py` results into Markdown tables. |
| `potential_lookup.py` | **JAX, CPU or GPU.** Precompute potentials once, then time pair and block lookups against the exact table. |
| `potential_lookup_report.py` | Merges `potential_lookup.py` results into Markdown tables. |
| `block_throughput.py` | Back-to-back block throughput for the same lookups. |

## JAX port: three different things

`jax_laplacian.py` runs **one** solver for two problems, and times a third
method only as a cost reference. They do not compute the same quantity:

| Name | Solves | Computes |
|---|---|---|
| **grounded** | `L_g X = E`: unit-edge Laplacian with the root's row and column removed | Column `s` is `G[·, s]`, so `R(s, x) = G[s, s] + G[x, x] − 2·G[s, x]` is the **effective resistance of the undirected graph**. On a unit-edge tree that equals the hop count. On a DAG it is a **different distance**, not a less precise common-ancestor distance. |
| **leaky** | `(L + g·I) V = E` | A **similarity** to each source whose reach depends on `g`. Neither a resistance nor a hop count. |
| **lca lookup** (reference only) | #4469-style padded root paths: gather, compare, take the deepest match | The exact common-ancestor distance `d_ud` on trees. A **different problem**, kept apart as a cost reference. |

**Solver.** The matrix is a `jax.experimental.sparse.BCOO`. Each solve is
`jax.scipy.sparse.linalg.cg` with a Jacobi preconditioner, `vmap`ped over a
block of k right-hand sides (unit currents at k sampled sources), so every
iteration multiplies the sparse matrix by an `n × k` block. CPU and GPU run the
same jitted program in the same precision with the same stopping rule:
relative residual `1e-5`, at most 20,000 iterations (4N for chains). The
matrix and right-hand sides are passed as arguments, never baked into the
compiled program.

**Timings.** Upload (matrix, preconditioner and right-hand sides, synchronised),
compile (`jit(...).lower().compile()`) and the warm solve (median of 3,
synchronised; 1 run when N ≥ 1,000,000) are reported separately. A later
problem with identical shapes reuses the compiled program, so its compile time
is a cache hit. The device is warmed up before any timing.

**Accuracy**, in float64 on the host, never timed:

- *residual*: the true `max ‖E − A X‖ / ‖E‖` over columns, with the exact
  matrix. JAX's `cg` stops on its own running residual, which can drift from
  the true one in float32, so this can sit above the tolerance.
- *col. error*: `max ‖X − X_ref‖ / ‖X_ref‖` against a float64 sparse LU, or a
  float64 PCG to `1e-12` for 1–3-parent DAGs above 10,000 nodes, where LU
  fills in.
- *trees*: `R(s, x)` against BFS hop counts for every node, using the exact
  diagonal `G[x, x] = depth(x)`.
- *small DAGs* (N ≤ 2,000): `R(s, x)` against #4471's dense pseudoinverse
  (`check_resistance.resistance`), with the diagonal from the same dense
  inverse.

## Reproduce

```sh
# GPU: start JAX without preallocating most of the card
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 jax_laplacian.py --device gpu --out results/gpu_float32.jsonl
JAX_PLATFORMS=cpu python3 jax_laplacian.py --device cpu --out results/cpu_float32.jsonl --max-nk 1.6e6
python3 jax_laplacian_report.py results/cpu_float32.jsonl results/gpu_float32.jsonl
```

`--dtype float64` reruns in double precision. The committed results are in
[`results/`](results/): raw JSON lines per device and precision, and the full
merged tables [`TABLE_float32.md`](results/TABLE_float32.md) and
[`TABLE_float64.md`](results/TABLE_float64.md).

**Machine.** NVIDIA GeForce GTX 1660 SUPER (6 GB, about 4 GB free during the
runs), Intel Core i7-10700KF (8 threads), WSL2, JAX 0.6.2 with
`jax[cuda12-local]` on CUDA 12.6.

## Results

### Correctness

| Check | float32 (all runs) | float64 |
|---|---|---|
| Grounded resistance vs hop counts, random trees up to 1,000,000 nodes | max abs error 6.2e-3 (≤ 6.4e-4 on GPU) | 3.7e-4 (100,000 nodes) |
| Grounded resistance vs hop counts, chains of 1,000 and 10,000 | **fails**: up to 7.4 | 1.8e-7 |
| Grounded resistance vs #4471 pseudoinverse, DAGs of 1,000 nodes | max abs error 4.7e-5 | — |
| Grounded columns vs float64 reference, all DAGs | max rel. error 4.7e-4, residual ≤ 5.6e-5 | — |
| Leaky columns vs float64 reference, every graph and `g` | max rel. error 1.8e-4, residual ≤ 1.8e-5 | 2.5e-5, residual ≤ 1.0e-5 |
| Exact lookup vs BFS hop counts, random trees | exact, 20 of 20 runs | exact, 4 of 4 |

Outside the chains, CPU and GPU residuals agree within a factor of 1.3 in every
configuration run on both. On chains they differ by up to 13× in float32 and
3.5× in float64, because those solves sit at their precision limits.

### CPU vs GPU, float32

Warm solve time, milliseconds. Residuals are the true relative residuals; the
check column is the GPU's. "—" on the CPU side means that configuration was
skipped there (N × k > 1.6 million): one such solve, 128 sources on the
100,000-node tree, was stopped after 26 minutes without finishing its timed
runs, against 13.8 s per solve on the GPU. Selected rows; every row is in
[`TABLE_float32.md`](results/TABLE_float32.md).

**† Elapsed time only.** In these rows at least one device stopped with a
true residual above the requested 1e-5: by up to 5.6× on the DAGs (5.6e-5
and 4.5e-5 for the 16.4× row, 1.3e-5 on both for the 11.0× row) and by
hundreds of times on the 100,000-node tree (3.4e-3 and 2.8e-3). The two
times are therefore not for the same answer, and the speedup is not a
time-to-solution comparison. "~5% two parents": about 5% of nodes get a
second parent (5.0–5.3% measured on these graphs).

| Graph | N | k | Problem | CPU ms | GPU ms | GPU speedup | CPU residual | GPU residual | GPU check |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| random tree | 1,000 | 16 | grounded | 19.9 | 17.1 | 1.2×† | 5.9e-05 | 5.2e-05 | hops ±5.5e-05 |
| random tree | 10,000 | 128 | grounded | 7,675.8 | 541.3 | 14.2×† | 4.6e-04 | 4.4e-04 | hops ±1.7e-04 |
| random tree | 10,000 | 128 | leaky g=1 | 162.8 | 10.8 | 15.0× | 9.9e-06 | 9.9e-06 |  |
| random tree | 100,000 | 16 | grounded | 41,170.6 | 2,032.2 | 20.3×† | 3.4e-03 | 2.8e-03 | hops ±4.5e-04 |
| random tree | 100,000 | 16 | leaky g=0.01 | 1,517.1 | 126.2 | 12.0×† | 1.4e-05 | 1.2e-05 |  |
| random tree | 100,000 | 16 | leaky g=1 | 189.8 | 15.4 | 12.3× | 9.7e-06 | 9.7e-06 |  |
| random tree | 1,000,000 | 16 | grounded | — | 70,669.4 | — | — | 1.1e-02 | hops ±6.4e-04 |
| random tree | 1,000,000 | 16 | leaky g=1 | — | 152.3 | — | — | 8.2e-06 | |
| DAG, ~5% two parents | 1,000 | 128 | grounded | 142.8 | 35.1 | 4.1×† | 2.0e-05 | 1.9e-05 | pinv ±4.7e-05 |
| DAG, ~5% two parents | 100,000 | 16 | grounded | 4,000.3 | 243.3 | 16.4×† | 5.6e-05 | 4.5e-05 |  |
| DAG, ~5% two parents | 100,000 | 128 | grounded | — | 1,693.0 | — | — | 4.7e-05 | |
| DAG, ~5% two parents | 100,000 | 16 | leaky g=1 | 198.4 | 15.7 | 12.7× | 8.7e-06 | 8.7e-06 |  |
| DAG, 1–3 parents | 1,000 | 16 | grounded | 4.31 | 6.00 | 0.7×† | 1.0e-05 | 1.0e-05 | pinv ±3.8e-06 |
| DAG, 1–3 parents | 100,000 | 16 | grounded | 699.6 | 63.7 | 11.0×† | 1.3e-05 | 1.3e-05 |  |
| DAG, 1–3 parents | 100,000 | 128 | grounded | — | 372.6 | — | — | 1.3e-05 | |
| DAG, 1–3 parents | 100,000 | 16 | leaky g=1 | 246.4 | 33.9 | 7.3× | 9.4e-06 | 9.4e-06 |  |
| chain | 1,000 | 1 | grounded | 5.56 | 171.7 | 0.03×† | 6.7e-04 | 6.3e-04 | hops ±2.4e-03 |
| chain | 10,000 | 16 | grounded | 48,414.8 | 3,193.1 | 15.2×† | 3.9e+00 | 9.6e-01 | **hops ±4.9e+00** |
| chain | 10,000 | 16 | leaky g=1 | 18.1 | 2.48 | 7.3× | 5.2e-06 | 5.2e-06 |  |

Upload took 0.6–359 ms on the GPU, growing with N × k. A cold compile took
70–557 ms on the GPU and 38–251 ms on the CPU.

### Precision: float32 vs float64 grounded solves

| Graph | N | k | CPU ms f32 → f64 | GPU ms f32 → f64 | GPU residual f32 → f64 | Hop error f32 → f64 |
|---|---:|---:|---|---|---|---|
| random tree | 100,000 | 16 | 41,171 → 54,504 | 2,032 → 4,429 | 2.8e-03 → 1.0e-05 | 4.5e-04 → 3.7e-04 |
| chain | 1,000 | 16 | 218 → 172 | 142 → 122 | 1.0e-02 → 4.4e-11 | 6.6e-02 → 1.2e-10 |
| chain | 10,000 | 16 | 48,415 → 16,187 | 3,193 → 2,620 | 9.6e-01 → 2.1e-08 | 4.9 → 1.1e-08 |

Every float64 row is in [`TABLE_float64.md`](results/TABLE_float64.md).

### Exact lookup: cost reference, different problem

The #4469-style exact lookup, same k sources against all N nodes on the same
random trees. It computes `d_ud`, which on a tree equals what the grounded
solve approximates. The table is padded root paths, N × (depth + 1) int32.

| N | k | CPU ms | GPU ms | Grounded GPU ms (same k) | Leaky g=1 GPU ms (same k) |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 128 | 13.4 | 1.87 | 541.3 | 10.8 |
| 100,000 | 16 | 25.7 | 3.26 | 2,032.2 | 15.4 |
| 1,000,000 | 16 | — | 30.9 | 70,669.4 | 152.3 |

## What the numbers show

- **The GPU pays off from about 10,000 nodes with 16+ sources.** Where both
  devices met the requested residual (13 configurations there: 12 leaky
  solves and one DAG grounded solve), it is 4–15× faster than the same JAX
  program on CPU. Every other speedup is elapsed time only, including the
  DAG grounded 16.4× and 11.0× (residuals up to 5.6e-5) and the grounded
  random-tree 20.3× (residuals hundreds of times over).
  Below that, and for a single source, per-iteration launch overhead
  dominates: a 1,000-node chain with one source is 31× slower on the GPU.
- **Leaky solves are the cheap, well-behaved case.** `g = 1` meets the
  tolerance on every graph (true residual ≤ 1.0e-5), 1,000,000 nodes
  included, in 1.4–152 ms on the GPU.
  As #4471 predicts, a strong leak converges in few iterations, and it stays
  inside float32.
- **Grounded solves are the hard case, and float32 is the limit.** On random
  trees the true residual grows with N (5e-5 at 1,000 and 1e-2 at 1,000,000
  nodes, 16 sources),
  because float32 CG stops on a running residual that has drifted from the
  true one. A cap test confirms it stops by itself: 2,000 and 20,000
  iterations give the same time at 100,000 nodes, and 1,000,000 nodes stopped
  near 6,000. Chains, the worst-conditioned case, fail outright in float32
  (hop error up to 7.4 at 10,000) and converge in float64 (1e-8). On this
  memory-bound card float64 took 0.5–2.2× the float32 time on the GPU (less on
  chains, where float64 converges and float32 does not), so grounded solves on
  deep graphs should run in float64.
- **DAGs are easier than trees for the grounded solve.** Extra parents improve
  conditioning: 100,000-node DAGs stay within about 5× of the tolerance in
  float32 (true residual ≤ 5.6e-5), in 8–1,693 ms on the GPU.
- **On trees the exact lookup wins by orders of magnitude.** 16 sources against
  1,000,000 nodes take 31 ms exactly, against 70.7 s for the grounded solve
  and 152 ms for the leaky one. A solver only earns its cost where the lookup
  does not apply: DAGs (grounded resistance, a different distance) or wherever
  a leaky similarity is the wanted signal.
- **CPU JAX is not a tuned CPU baseline.** The CPU averaged about 2 of 8
  threads, and JAX's BCOO product is not optimised for CPU. Read the speedups
  as "same JAX program, CPU vs GPU", not as GPU vs the best CPU solver.

## Precompute once, then look up

`potential_lookup.py` splits the work the way the potential picture suggests.
The **precompute** gives every node a k-vector of potentials `Z`: k grounded
solves with Spielman–Srivastava random right-hand sides, using the same
`jax_laplacian.run_solve` as above. After that, any pair's effective resistance
is approximately `‖Z[a] − Z[b]‖²`, so a **lookup** is a gather and a dot
product. A whole Q × C block is one matrix product,
`‖Z_q‖² + ‖Z_c‖² − 2·Z_Q·Z_Cᵀ`.

The exact common-ancestor method also precomputes once and then answers any
pair. Its resident table (#4469-style padded root paths and depths, N × depth
entries) is built on the host and uploaded. It is timed beside the potentials
on trees as a **reference for a different, exact method**. There is no DAG
version of it here.

Graphs are the 100,000-node graphs of the sweep above, same seeds. Pair
batches are 1, 16, 64, 256 and 4,096, #4468/#4469's batch sizes plus one
larger. Blocks are 1,000 × 1,000 and 4,096 × 4,096. Lookups are warm, with
ids already on the device. Accuracy is measured on a 256 × 256 sub-block of
the 1,000 × 1,000 block: against BFS hop counts on trees, where they equal the
resistance, and against float64 exact resistance on DAGs.

```sh
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 potential_lookup.py --device gpu --out results/lookup_gpu_float32.jsonl --save-z ZDIR
JAX_PLATFORMS=cpu python3 potential_lookup.py --device cpu --out results/lookup_cpu_float32.jsonl --z-dir ZDIR --load-z tree:64,tree:256
python3 potential_lookup_report.py results/lookup_cpu_float32.jsonl results/lookup_gpu_float32.jsonl
python3 block_throughput.py --device gpu --z-dir ZDIR
```

The CPU run loads the tree's `Z` from the GPU run rather than solving it
again. At k = 128 the CPU solve did not finish in 26 minutes in the sweep
above. Every row is in [`TABLE_lookup.md`](results/TABLE_lookup.md) and
[`TABLE_block_throughput.md`](results/TABLE_block_throughput.md).

### Precompute (N = 100,000, float32)

| Graph | Method | k | GPU solve | CPU solve | Residual | Stored | Error median / p95 / max |
|---|---|---:|---:|---:|---:|---:|---|
| random tree | lca table (exact) | — | host build 92 ms + upload 1.1 ms | host build 79 ms + upload 0.7 ms | — | 13.6 MB | exact |
| random tree | potentials | 64 | 6.9 s | not run | 1.3e-05 | 25.6 MB | 0.120 / 0.343 / 0.940 |
| random tree | potentials | 256 | 31.3 s | not run | 1.4e-05 | 102 MB | 0.056 / 0.164 / 0.383 |
| DAG, ~5% two parents | potentials | 64 | 1.0 s | 20.8 s | 1.0e-05 | 25.6 MB | 0.112 / 0.329 / 0.813 |
| DAG, ~5% two parents | potentials | 256 | 3.3 s | 110.8 s | 1.0e-05 | 102 MB | 0.057 / 0.162 / 0.366 |
| DAG, 1–3 parents | potentials | 64 | 0.42 s | 5.5 s | 1.0e-05 | 25.6 MB | 0.108 / 0.315 / 0.970 |
| DAG, 1–3 parents | potentials | 256 | 1.1 s | 25.4 s | 1.0e-05 | 102 MB | 0.054 / 0.159 / 0.402 |

Solve times exclude host preparation (0.06–2.4 s), upload (0.04–1.3 s) and
compile (0.19–0.65 s), which are in the full table. Error is relative to exact
values. The tree sweep reused the GPU's `Z` on the CPU, so its errors are one
measurement. The DAG sweeps solved `Z` separately on each device, from the
same random projection, and their errors agree to the digits shown. It
follows the `√(2/k)` law from #4471: about 12% median at k = 64 and 5.5% at
k = 256.

### Lookups, one synchronised call each

Milliseconds per call, then pairs per second.

| Graph | Method | Shape | CPU | GPU |
|---|---|---|---|---|
| random tree | potentials k=64 | pairs 256 | 0.100 ms, 2.6e6/s | 0.163 ms, 1.6e6/s |
| random tree | lca table (exact) | pairs 256 | 0.098 ms, 2.6e6/s | 0.168 ms, 1.5e6/s |
| random tree | potentials k=64 | pairs 4,096 | 0.278 ms, 1.5e7/s | 0.123 ms, 3.3e7/s |
| random tree | potentials k=256 | pairs 4,096 | 0.743 ms, 5.5e6/s | 0.200 ms, 2.0e7/s |
| random tree | lca table (exact) | pairs 4,096 | 0.202 ms, 2.0e7/s | 0.117 ms, 3.5e7/s |
| random tree | potentials k=64 | block 4,096² | 13.4 ms, 1.3e9/s | 1.45 ms, 1.2e10/s |
| random tree | potentials k=256 | block 4,096² | 25.1 ms, 6.7e8/s | 3.68 ms, 4.6e9/s |
| random tree | lca table (exact) | block 4,096² | 250 ms, 6.7e7/s | 14.2 ms, 1.2e9/s |
| DAG, 1–3 parents | potentials k=64 | block 4,096² | 13.0 ms, 1.3e9/s | 1.43 ms, 1.2e10/s |

Up to 256 pairs, every lookup costs a fixed dispatch overhead, about 0.01–0.1
ms on CPU and 0.16 ms on GPU, so the CPU is faster there. Both methods cost
the same at those sizes.

A synchronised call also pays to wake the GPU from its idle power state. That
puts a floor of about 1.4 ms under every GPU block call in the main table:
1,000 × 1,000 blocks all read 1.4 ms. `block_throughput.py` therefore issues
10 calls back to back and synchronises once, as a batch pipeline would.

### Blocks, back to back

| Graph | Method | k | GPU 1,000² | GPU 4,096² | CPU 1,000² | CPU 4,096² |
|---|---|---:|---:|---:|---:|---:|
| random tree | potentials | 64 | 0.128 ms (7.8e9/s) | 2.17 ms (7.7e9/s) | 0.99 ms (1.0e9/s) | 13.3 ms (1.3e9/s) |
| random tree | potentials | 256 | 0.238 ms (4.2e9/s) | 2.67 ms (6.3e9/s) | 1.38 ms (7.2e8/s) | 24.2 ms (6.9e8/s) |
| random tree | lca table (exact) | — | 1.10 ms (9.1e8/s) | 13.1 ms (1.3e9/s) | 10.8 ms (9.3e7/s) | 267 ms (6.3e7/s) |
| DAG, ~5% two parents | potentials | 64 | 0.124 ms (8.1e9/s) | 1.21 ms (1.4e10/s) | 0.77 ms (1.3e9/s) | 10.4 ms (1.6e9/s) |
| DAG, 1–3 parents | potentials | 256 | 0.236 ms (4.2e9/s) | 3.13 ms (5.4e9/s) | 1.30 ms (7.7e8/s) | 21.6 ms (7.8e8/s) |

### What the split shows

- **Repeated many-to-many blocks favour the potentials.** On the GPU a
  4,096² block takes 2.2–2.7 ms from `Z` against 13.1 ms through the exact
  table, 5–6× faster. That ratio is for repeated 4,096 × 4,096 blocks only:
  it does not apply to random pairs (next point) or to training, which was
  not measured here.
  At 1,000² it is 0.13–0.24 ms against 1.1 ms. On the CPU the gap is about
  8–20×. A block is one dense matrix product, while the exact method compares
  depth-aligned paths pair by pair.
- **Small batches do not.** Up to 256 pairs both methods sit at the dispatch
  floor, and the CPU beats the GPU. At 4,096 random pairs the exact table is
  as fast as k = 64 potentials and faster than k = 256.
- **The precompute is where the cost moved.** The exact table builds in under
  0.1 s and takes 13.6 MB. Potentials take 6.9–31 s on the GPU for a 100,000-node
  tree, and 0.4–3.3 s for the DAGs, which are better conditioned. They take
  25.6–102 MB. Counting the whole setup (host preparation, upload, compile,
  solve and Z upload: 7.57 s at k = 64 and 34.9 s at k = 256, against 0.09 s
  for the table), on a 100,000-node tree the potentials break even after
  about **683** back-to-back 4,096² blocks at k = 64 (1.15 × 10¹⁰ pairs) and
  **3,331** at k = 256 (5.59 × 10¹⁰ pairs). They are still approximate there.
- **The potentials stay approximate.** Error medians are 11–12% at k = 64 and
  5.4–5.7% at k = 256, with worst pairs off by 37–97%. On trees the exact table
  is both cheaper to build and exact, so the potentials only pay for very
  large all-pairs workloads that tolerate the error. On DAGs they compute
  effective resistance, a different distance, for which no exact lookup
  exists here.
