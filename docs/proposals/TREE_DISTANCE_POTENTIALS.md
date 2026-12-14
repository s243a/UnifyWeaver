# Tree Distance, Potentials and Effective Resistance

**Status:** proposal and checked note. Nothing here changes a compiler or
runtime. The numbers come from
[`check_resistance.py`](../../prototypes/tree_distance_potentials/check_resistance.py)
[`check_projection.py`](../../prototypes/tree_distance_potentials/check_projection.py)
and [`check_leaky.py`](../../prototypes/tree_distance_potentials/check_leaky.py)
(NumPy and SciPy, CPU, a few seconds each).

## The question

The batched distance work (#4466, #4468, #4469) computes, for many node
pairs, `depth(a) + depth(b) − 2·depth(LCA(a, b))`. The number of pairs grows
as N² while the tables grow only as N × depth, so the workload is easy to
scale without much memory. Laplacian (potential-based) methods are a
different way to get a distance. This note says which distance each method
computes, where they agree, and when each is worth its compute.

**Short answer.**

- On a **tree**, unit-edge effective resistance *is* the hop distance, and the
  potential picture gives nothing the LCA method doesn't already have: the
  Green kernel grounded at the root is `depth(LCA)`.
- On a **loop-free DAG** (nodes with several parents), the two methods compute
  **different distances**. The common-ancestor method is exact for the
  up-then-down distance. Effective resistance is lower, because parallel paths
  conduct in parallel and paths may zig-zag. It is a different metric, not
  an approximation with a bounded error.

## Two distances

| Name | Definition | Computed by |
|---|---|---|
| `d_ud(a, b)` up-then-down distance | `min` over common ancestors `c` of `up(a → c) + up(b → c)`, with `up()` the fewest upward hops | The common-ancestor (LCA) method. On a tree the minimizing `c` is the LCA and `up(x → c) = depth(x) − depth(c)`. |
| `R(a, b)` effective resistance | Resistance between `a` and `b` when every edge is a 1 Ω resistor, ignoring direction | A Laplacian solve or pseudoinverse: `R = P_aa + P_bb − 2·P_ab` with `P = L⁺` |

The common-ancestor method computes `d_ud` exactly on any loop-free DAG,
because `d_ud` is defined through common ancestors. The current
implementations, #4468's `prepare_tree/2` and #4469's `prepare`, take
**one parent per node**, so today they cover trees. A DAG version needs
ancestor sets with their up-hop distances and a minimum over the shared
ones.

## Trees: the potentials are the depths

Ground the tree at its root (potential 0) and give every edge unit
resistance. Remove the root's row and column from the Laplacian `L`, invert,
and pad with zeros to get the grounded Green kernel `G`. Then, for every
pair:

    G[a, b] = depth(LCA(a, b))           G[a, a] = depth(a)
    R(a, b) = G[a, a] + G[b, b] − 2·G[a, b]
            = depth(a) + depth(b) − 2·depth(LCA(a, b))

`G[a, b]` is the resistance of the root path that `a` and `b` share, which is
the depth of their LCA. Grounding at the root or using the pseudoinverse
gives the same `R`.

**Link to count-to-dot.** The section "Count-to-dot" in
[`benchmarks/wam_circuit_ancestry_kernel.md`](../../benchmarks/wam_circuit_ancestry_kernel.md)
writes `shared(A, B) = M[A]·M[B]` with `M` the reflexive ancestor-indicator
matrix, and `dist = ‖M[A] − M[B]‖²`. The two pictures are one identity:

    M Mᵀ = G + 1        (1 = the all-ones matrix)

So `M` is a factor of the root-grounded Green kernel (shifted by one), and
its rows are the "potential coordinates" in which tree distance is a squared
Euclidean distance. This is the tree case of the factor-coordinate form
`R = ‖X[:, a] − X[:, b]‖²` in
[LEAKY_GRAPH_DIFFUSION.md](../design/LEAKY_GRAPH_DIFFUSION.md). Each row has
only `depth + 1` nonzeros: they are exactly the chain table.

**Per-node versus per-pair terms.** `depth(a)` and `depth(b)` are per-node
potentials: N numbers, computed once, reused by every pair. The only
pairwise term is `G[a, b] = depth(LCA)`. No per-node scalar can replace it,
because a tree metric is not a function of two numbers. It needs a vector
per node (the chain row) or a structure that answers LCA queries (lifting
tables, Euler tour + RMQ). That is why every exact method in
[EXPECTED_TREE_DISTANCE_PROPOSAL.md §2](EXPECTED_TREE_DISTANCE_PROPOSAL.md)
stores O(N·D) or O(N log N) table entries and spends O(D), O(log D) or O(1)
reads per pair.

## DAGs and general graphs: resistance is lower

For any graph, `R(a, b) ≤ d_sp(a, b) ≤ d_ud(a, b)`, with `d_sp` the shortest
undirected path. The first inequality is Rayleigh monotonicity: adding
parallel paths can only lower resistance. The second holds because the
up-then-down route is one undirected path. Resistance therefore falls below
`d_ud` for two separate reasons:

1. **Parallel paths.** Current splits over every route. In the diamond
   `0 → {1, 2} → 3` (node 3 has parents 1 and 2), `d_ud(3, 0) = 2` but
   `R(3, 0) = 1`: two 2 Ω paths in parallel.
2. **Zig-zag shortcuts.** An undirected path may go up, down, and up again
   through nodes that are not common ancestors. `d_ud` does not allow that.

Random loop-free DAGs, every ordered pair `a ≠ b`. "Draw prob." is the
generator's chance that a node draws 1 to *max* parents (uniformly) instead
of exactly one, so the expected share of nodes with two or more parents is
draw prob. × (max − 1) / max: 5% for the sparse rows. The measured share is
in its own column.

| N | Draw prob. | Max parents | Nodes with 2+ parents | Edges/node | Pairs | `R < d_ud` | `d_sp < d_ud` | `R < d_sp` | Mean `R/d_ud` | Min `R/d_ud` | Spearman(`R`, `d_ud`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | — (tree) | 1 | 0.0% | 0.99 | 14,280 | 0.0% | 0.0% | 0.0% | 1.000 | 1.000 | 1.000 |
| 120 | 10% | 2 | 7.5% | 1.07 | 14,280 | 93.5% | 4.6% | 93.5% | 0.796 | 0.200 | 0.876 |
| 300 | 10% | 2 | 4.3% | 1.04 | 89,700 | 96.9% | 22.7% | 96.9% | 0.700 | 0.104 | 0.756 |
| 120 | 30% | 2 | 14.2% | 1.13 | 14,280 | 98.0% | 28.8% | 98.0% | 0.562 | 0.130 | 0.663 |
| 40 | 100% | 2 | 52.5% | 1.50 | 1,560 | 97.9% | 7.6% | 97.9% | 0.517 | 0.140 | 0.795 |
| 120 | 100% | 2 | 53.3% | 1.52 | 14,280 | 99.7% | 23.4% | 99.7% | 0.365 | 0.089 | 0.579 |
| 40 | 100% | 3 | 62.5% | 1.93 | 1,560 | 98.8% | 6.4% | 98.8% | 0.394 | 0.128 | 0.684 |
| 120 | 100% | 3 | 65.8% | 1.95 | 14,280 | 99.7% | 15.4% | 99.7% | 0.311 | 0.082 | 0.603 |

What the table shows:

- **A few extra parents change almost every pair.** With only about 5% of
  nodes given a second parent (4.3% and 7.5% measured), resistance drops
  below `d_ud` on 93–97% of pairs.
  One extra parent closes an undirected cycle, and every pair whose current
  crosses that cycle is affected.
- **Parallel paths dominate.** `R < d_sp` on the same pairs as `R < d_ud`,
  while zig-zag shortcuts (`d_sp < d_ud`) affect only 5–29% of pairs.
- **The order changes too.** Rank correlation with `d_ud` falls from 0.88 to
  about 0.6 as the DAG gets denser, and single pairs reach under a tenth of
  their `d_ud`. Resistance cannot stand in for `d_ud` where the exact
  up-then-down distance matters (filing cost, #4468 parity).

Resistance is still a sensible metric in its own right. It measures how well
connected two nodes are, counting every route. That is the quantity the cost
functions in [COST_FUNCTION_PHILOSOPHY.md](../design/COST_FUNCTION_PHILOSOPHY.md)
approximate, and the one the grounded construction in
[LEAKY_GRAPH_DIFFUSION.md](../design/LEAKY_GRAPH_DIFFUSION.md) builds on.

## Cost: pairs grow as N², tables do not

A batch of all pairs has N(N−1) ordered pairs. Scoring K candidates
against one known home needs only K distances; K(K−1)/2 arises only when
every pair of candidates is wanted, as in an expected distance over the
candidate set. Every method below keeps its tables at most O(N·D) or
O(N log N) on a tree, so compute can grow quadratically while memory grows
nearly linearly. That makes tree distance a convenient way to load a GPU
with a known-exact workload.

| Method | Distance | Tables | Per pair | Notes |
|---|---|---|---|---|
| Chain rows / count-to-dot (#4446, #4469) | `d_ud` on trees | N × (D+1) padded, or CSR N + Σ depth | 2(D+1) independent reads, constant depth | What #4469 runs on the GPU |
| Lifting, chain + binary search, Euler + RMQ | `d_ud` on trees | O(N log D) to O(N log N) | O(log D) to O(1) reads | See [EXPECTED_TREE_DISTANCE_PROPOSAL.md §2](EXPECTED_TREE_DISTANCE_PROPOSAL.md) |
| Common-ancestor sets with up-hops | `d_ud` on loop-free DAGs | Σ over nodes of ancestor-set size | intersect two sets, take a min | Ancestor sets can grow fast on dense DAGs |
| Dense pseudoinverse | `R`, any connected graph | N² | 3 reads | O(N³) to build: small graphs only |
| Low-dimensional resistance embedding | `R` to within (1 ± ε) | N × O(log N / ε²) | one dot product | Spielman–Srivastava random projection: O(log N / ε²) Laplacian solves, then every pair is a short vector difference. Checked on CPU below; no GPU code yet. |
| Leaky single-source solve | a similarity row, not a distance | the sparse matrix | one solve per source gives that source's whole row | See the leaky section below. |
| Local grounded solves | `R` on a region of a huge graph | one domain at a time | one positive-definite solve per source | See [LOCAL_GROUNDED_DIFFUSION.md](../design/LOCAL_GROUNDED_DIFFUSION.md) |

**When each is worth its compute.**

- **Trees:** use the LCA method. Resistance computes the same number and
  costs at least as much.
- **Loop-free DAGs where `d_ud` is the quantity wanted:** the common-ancestor
  method is the exact one. Its cost follows ancestor-set size, which can grow
  quickly on dense DAGs.
- **Dense DAGs or general graphs where a connectivity-aware metric is
  acceptable:** resistance is an option. After a fixed number of Laplacian
  solves, a low-dimensional embedding makes every pair one dot product.
  This note does not show that it is cheaper than the exact common-ancestor
  method on DAGs: the two were not benchmarked against each other. Treat it
  as a different metric with its own validation, not as an estimate of
  `d_ud`.

## Proposal: Laplacian distances on a GPU

**Status: proposal.** Only the small CPU check at the end of this section
has been run. Nothing here has been measured on a GPU.

**Not a SPICE-style direct solve.** SPICE solves each circuit with a direct
sparse LU factorization. Factorization has irregular fill-in and sequential
elimination, which suit a CPU and map poorly to a GPU. On a GPU, prefer an
iterative solver that only multiplies by the sparse matrix.

**Solver.** Ground one node per connected component (the root) and use
conjugate gradient on the grounded Laplacian, which is symmetric positive
definite. In JAX that is a sparse matrix product from
`jax.experimental.sparse` inside `jax.scipy.sparse.linalg.cg`. Start with a
Jacobi (diagonal) preconditioner. If long chains make it converge slowly,
move to algebraic multigrid.

**Batching.** Solve many right-hand sides together, so every iteration is
one sparse matrix times a dense `n × k` block instead of k separate sparse
products. That keeps the GPU busy and shares the matrix reads.

**Many pairs: random projection.** One solve per pair is too costly for an
all-pairs batch. Spielman–Srivastava instead pays a fixed per-node cost:

1. Let `B` be the signed edge–node incidence matrix (`m × n`) and `Q` a
   random `k × m` matrix of `±1/√k`.
2. Solve for `Z = Q B L⁺`: k systems, one batched solve. Each row of `Q B`
   sums to zero, so the grounded Laplacian gives the same differences as
   `L⁺`.
3. For every pair, `R(a, b) ≈ ‖Z[:, a] − Z[:, b]‖²`.

This mirrors the LCA tables. The solves are a per-node cost paid once and
give every node a k-vector. Every pair is then one short vector difference,
a batched dot product, like a chain-row comparison. The estimate is
approximate on top of a metric that is already not `d_ud` on DAGs. Its
relative error behaves like a chi-square with k degrees of freedom: about
`√(2/k)` in spread, with median absolute error near `0.67·√(2/k)`.

**Exact route, one solve per source.** A grounded solve with right-hand side
`e_s` gives the whole column `G[·, s]`, including `G[s, s]`. Resistance
`R(s, x) = G[s, s] + G[x, x] − 2·G[s, x]` also needs every node's own
diagonal term `G[x, x]`. Grounded at the root, `G[x, x] = R(root, x)`:

- On a tree that is `depth(x)`, already known, so one solve per source gives
  its full exact row.
- On a DAG the diagonal must be computed once (N solves, or selected
  inversion from a sparse factorization) or estimated. The projection above
  estimates it directly as `‖Z[:, x] − Z[:, root]‖²`.

This fits a training batch: one solve per query node covers all of its
candidates, and the diagonal is shared by every query.
`check_resistance.py` asserts the identity on every DAG it builds.

**CPU check.** `check_projection.py` runs exactly this pipeline in NumPy:
the incidence matrix, `±1/√k` projection, grounding at node 0, and a batched
Jacobi-preconditioned conjugate gradient over all k right-hand sides (tolerance
1e-10). It compares every ordered pair against the exact pseudoinverse.
N = 300, one random draw per row:

| Graph | k | PCG iterations | Median rel. error | 95th pct | Max | `√(2/k)` |
|---|---:|---:|---:|---:|---:|---:|
| random tree | 25 | 179 | 0.184 | 0.520 | 1.246 | 0.283 |
| random tree | 200 | 181 | 0.062 | 0.175 | 0.400 | 0.100 |
| path (deep chain) | 25 | 299 | 0.138 | 0.396 | 0.880 | 0.283 |
| path (deep chain) | 200 | 299 | 0.051 | 0.154 | 0.304 | 0.100 |
| DAG, ~5% two parents | 25 | 138 | 0.163 | 0.479 | 1.190 | 0.283 |
| DAG, ~5% two parents | 200 | 138 | 0.063 | 0.181 | 0.415 | 0.100 |
| DAG, all 1–3 parents | 25 | 48 | 0.173 | 0.512 | 1.423 | 0.283 |
| DAG, all 1–3 parents | 200 | 48 | 0.060 | 0.173 | 0.431 | 0.100 |

The script also prints k = 50 and 100. What it shows:

- **Accuracy is as predicted, and loose.** At k = 200 the median error is
  about 6%, close to `0.67·√(2/k) = 0.067`. But one pair in twenty is off by
  15–18%, and single pairs by 30–43%. That is fine for ranking by
  connectivity, not for exact distances.
- **Batching costs nothing in iterations.** The count does not change with k,
  because the whole block converges together.
- **Depth sets the iteration count.** A 300-node path needs 299 iterations
  (n − 1), and Jacobi does not help on a chain. Dense DAGs converge in 48.
  Deep, chain-like hierarchies are where algebraic multigrid would matter.
- **The path's k = 50 and 100 rows are not monotone.** On a chain every pair
  shares the same edges, so their errors move together and one random draw
  dominates. Averaging several draws or raising k fixes that.

**Next experiments.** Port the batched solve to JAX (`jax.experimental.sparse`
plus `jax.scipy.sparse.linalg.cg`), time the solve and the all-pairs dot
products separately on the GPU against #4469's LCA path at the same N, and
try algebraic multigrid on a deep enwiki-like subtree.

**First GPU measurements.** The JAX port of the grounded and leaky solves,
timed on CPU and GPU with residuals and float64 references, is in
[`prototypes/tree_distance_potentials/README.md`](../../prototypes/tree_distance_potentials/README.md).
In short: where both devices met the requested residual, the GPU is 4–15×
faster than the same JAX program on CPU from about 10,000 nodes with 16+
sources (every other ratio, including the larger grounded ones, is elapsed
time only, as a device missed the residual); leaky solves stay fast and accurate in float32;
grounded solves on deep trees and chains need float64; and on trees the exact
lookup is orders of magnitude cheaper than any solve.

## Single input with a leak to ground

**Status: proposal with a CPU check.** Connect every node to ground through a
leak conductance `g`, inject unit current at one source `s`, and solve once:

    (L + g·I)·v = e_s

The voltage row `v` is a similarity of every node to `s`. This is the
equilibrium Green kernel of [LEAKY_GRAPH_DIFFUSION.md](../design/LEAKY_GRAPH_DIFFUSION.md)
with uniform leakage. One solve per query replaces k projection solves, and
the matrix is already positive definite, so no node of the graph has to be
grounded.

**Leak resistors are one extra node.** `L + g·I` is exactly the Laplacian of
the graph plus one ground node wired to every node through conductance `g`,
with that ground node's row and column removed. Grounding the root is the
other extreme: a single wire, from the root only, with infinite conductance.
`check_leaky.py` asserts both.

**What it computes.** Neither effective resistance nor hop distance, even on a
tree. Voltage falls by a fixed factor `λ` per hop, with `λ + 1/λ = 2 + g` on a
chain, so `ln(1/λ) = acosh(1 + g/2) ≈ √g` for small `g`. Bushy nodes leak
more current, so equal hop distances give different voltages depending on the
branching along the way.

`check_leaky.py`: N = 300, 30 sampled sources per graph, one batched solve
for all of them. Spearman is the mean per-source rank correlation of `−v`
with the exact common-ancestor distance `d_ud` over all other nodes. `hit@k`
draws 128 candidates per source, like the training setup, and counts the
share of the k highest-voltage candidates whose `d_ud` is at most the true
k-th smallest; ties count as hits. CG is batched Jacobi PCG at relative
tolerance 1e-6, roughly what float32 on a GPU allows.

| Graph | Method | CG iterations | Spearman, exact solve | Spearman, CG 1e-6 | hit@1 | hit@5 | hit@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| random tree | random order | — | — | — | 0.01 | 0.05 | 0.11 |
| random tree | resistance (exact) | — | 1.000 | — | 1.00 | 1.00 | 1.00 |
| random tree | grounded, no leak | 91 | — | — | — | — | — |
| random tree | leaky, g = 0.001 | 148 | 0.803 | 0.803 | 0.83 | 0.87 | 0.88 |
| random tree | leaky, g = 0.1 | 42 | 0.905 | 0.905 | 0.83 | 0.87 | 0.92 |
| random tree | leaky, g = 1 | 16 | 0.976 | 0.976 | 1.00 | 0.98 | 0.99 |
| path (deep chain) | grounded, no leak | 299 | — | — | — | — | — |
| path (deep chain) | leaky, g = 0.001 | 300 | 0.998 | 0.998 | 1.00 | 0.97 | 0.97 |
| path (deep chain) | leaky, g = 0.01 | 144 | 1.000 | 0.980 | 1.00 | 0.99 | 1.00 |
| path (deep chain) | leaky, g = 0.1 | 45 | 1.000 | 0.782 | 1.00 | 1.00 | 1.00 |
| path (deep chain) | leaky, g = 1 | 15 | 1.000 | 0.497 | 1.00 | 1.00 | 1.00 |
| DAG, ~5% two parents | resistance (exact) | — | 0.721 | — | 0.97 | 0.82 | 0.80 |
| DAG, ~5% two parents | grounded, no leak | 107 | — | — | — | — | — |
| DAG, ~5% two parents | leaky, g = 0.001 | 120 | 0.614 | 0.614 | 0.87 | 0.76 | 0.76 |
| DAG, ~5% two parents | leaky, g = 1 | 16 | 0.839 | 0.839 | 1.00 | 0.94 | 0.90 |
| DAG, all 1–3 parents | resistance (exact) | — | 0.459 | — | 0.53 | 0.47 | 0.51 |
| DAG, all 1–3 parents | grounded, no leak | 33 | — | — | — | — | — |
| DAG, all 1–3 parents | leaky, g = 0.001 | 38 | 0.659 | 0.659 | 0.93 | 0.82 | 0.75 |
| DAG, all 1–3 parents | leaky, g = 1 | 17 | 0.730 | 0.730 | 0.97 | 0.92 | 0.84 |

The script prints every `g` in {0.001, 0.01, 0.1, 1} for every graph, plus
random-order rows (hit@1 0.01–0.02, hit@10 0.08–0.14).

What it shows:

- **A strong leak ranks best.** Large `g` (a small leak resistor) ranks
  closest to `d_ud` on every graph. Small `g` (a large leak resistor) reaches
  further but spreads the voltage over many routes, so it ranks worse and
  converges slower.
- **On DAGs it beats full resistance as a ranker.** With `g = 1`, Spearman is
  0.84 and 0.73 against resistance's 0.72 and 0.46, and hit@1 is 0.97–1.00.
  The leak suppresses long parallel routes, so the shortest routes dominate.
  It is still not `d_ud`: the exact common-ancestor method stays the
  reference.
- **Convergence follows the leak.** `g = 1` needs 15–17 iterations on every
  graph, the 300-node chain included (299 without a leak). A tiny leak,
  `g = 0.001`, is slower than grounding at the root: 148 against 91 on the
  random tree. Two limits explain this.
  - *Conditioning.* `L` has eigenvalue 0 on the constant vector, so the
    smallest eigenvalue of `L + g·I` is exactly `g`, and CG's iteration bound
    grows with the square root of the condition number. Grounding has its own
    smallest eigenvalue instead: 4.9e-3 on the random tree, 3.9e-3 and 2.4e-2
    on the two DAGs, and `2 − 2cos(π/(2N − 1)) ≈ π²/(4N²) = 2.75e-5` on the
    chain grounded at one end. A leak below that value is worse conditioned
    than grounding. On the random tree, the Jacobi-preconditioned `√κ` is 63
    at `g = 0.001` against 28 grounded, matching 148 against 91.
  - *Locality.* Each CG iteration spreads the solution by one hop, so CG needs
    about as many iterations as the voltage has reach. On the chain the
    grounded `√κ` is 381 against 63 at `g = 0.001`, yet both take about 300
    iterations: at `g = 0.001` the reach (about 437 hops) is longer than the
    chain. With `g = 1`, `√κ` is 2–3 and the reach about 14 hops. The speed
    comes from the limited reach.
- **The trade-off is reach.** With a strong leak the far voltages become
  tiny, and a solver at relative tolerance `tol` cannot order nodes past
  about `ln(1/tol) / acosh(1 + g/2)` hops. On the chain at 1e-6 that is about
  14 hops for `g = 1`, 44 for `g = 0.1` and 138 for `g = 0.01`. That is why
  the chain's CG Spearman drops to 0.50 at `g = 1` while the exact solve stays
  at 1.000. The other graphs are shallow, so their CG and exact columns agree.
  For a teacher that only ranks nearby candidates, the strong leak is enough.
  For far pairs, choose `g` so the needed depth stays inside that reach.
- **Precision at small `g`: the mean offset.** Summing the equations gives
  `g·Σv = 1`, so the mean voltage is exactly `1/(gN)`. That offset grows as
  `1/g`, while the differences between nodes stay about 4 in size for a source
  in the random tree. In float32 the offset could swamp those differences.
  The fix is to deflate: solve with right-hand side `e_s − 1/N`, which gives
  the zero-mean part directly (add `1/(gN)` back if absolute voltages are
  needed), or use float64. Measured at N = 300 (below), float32 loses at most
  0.001 Spearman down to `g = 1e-6`, so the swamping did not appear at this
  size. It is expected only when the offset approaches 10⁷ times the
  differences. Deflation still pays: the constant vector is exactly the slow
  eigenvector (eigenvalue `g`), and removing it cut float32 iterations from
  403 to 133 on the tree and from 258 to 81 on the DAG at `g = 1e-6`.

| Graph | g | Mean voltage = 1/(gN) | float64 Spearman | float32 Spearman | float32 iterations | Deflated float32 Spearman | Deflated iterations |
|---|---:|---:|---:|---:|---:|---:|---:|
| random tree | 0.001 | 3.333 | 0.739 | 0.739 | 152 | 0.739 | 152 |
| random tree | 1e-6 | 3333 | 0.718 | 0.717 | 403 | 0.718 | 133 |
| DAG, ~5% two parents | 0.001 | 3.333 | 0.741 | 0.741 | 103 | 0.741 | 103 |
| DAG, ~5% two parents | 1e-6 | 3333 | 0.739 | 0.739 | 258 | 0.739 | 81 |

These rows use their own graphs and sources (seed 4473), so their Spearman
values differ from the table above. The script prints `g` = 1e-3 to 1e-6.

## What is not covered

- A DAG implementation of the common-ancestor method in the #4468/#4469
  stack. Both take one parent per node today.
- Any GPU resistance code. The section above is a proposal backed only by a
  CPU check, and the diffusion designs explicitly leave GPU work out of
  scope.
- Weighted edges, leakage and grounding choices. Those are specified in
  [LEAKY_GRAPH_DIFFUSION.md](../design/LEAKY_GRAPH_DIFFUSION.md) and
  [LOCAL_GROUNDED_DIFFUSION.md](../design/LOCAL_GROUNDED_DIFFUSION.md).

## Checks

```sh
python3 prototypes/tree_distance_potentials/check_resistance.py
python3 prototypes/tree_distance_potentials/check_projection.py
python3 prototypes/tree_distance_potentials/check_leaky.py
```

Tree checks, maximum absolute difference over all ordered pairs (float64):

| Tree | N | `R` vs LCA formula | `G` vs `depth(LCA)` | `M Mᵀ` vs `G + 1` | Grounded vs pseudoinverse `R` |
|---|---:|---:|---:|---:|---:|
| random | 50 | 1.1e-13 | 1.2e-14 | 1.2e-14 | 1.2e-13 |
| random | 200 | 4.2e-13 | 4.7e-14 | 4.6e-14 | 4.1e-13 |
| path | 60 | 6.2e-12 | 3.3e-13 | 3.3e-13 | 6.4e-12 |
| star | 60 | 4.0e-15 | 0 | 0 | 4.0e-15 |
| binary | 127 | 4.5e-13 | 2.8e-14 | 2.8e-14 | 4.5e-13 |

The script asserts these stay under 1e-8 and that `R ≤ d_sp ≤ d_ud` holds on
every DAG pair. The DAG table above is its second output.
`check_projection.py` and `check_leaky.py` print their full tables, and the
scripts assert the exact-route and ground-node identities as they run. Seeds are fixed, and
both scripts print the same output on every run.
