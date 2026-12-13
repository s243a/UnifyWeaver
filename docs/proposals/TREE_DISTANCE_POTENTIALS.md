# Tree Distance, Potentials and Effective Resistance

**Status:** proposal and checked note. Nothing here changes a compiler or
runtime. The numbers come from
[`check_resistance.py`](../../prototypes/tree_distance_potentials/check_resistance.py)
(NumPy, CPU, under a second).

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
  conduct in parallel and paths may zig-zag. It is a cheaper, different
  metric, not an approximation with a bounded error.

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

Random loop-free DAGs, every ordered pair `a ≠ b`. "Multi-parent share" is
the chance that a node draws more than one parent.

| N | Multi-parent share | Max parents | Edges/node | Pairs | `R < d_ud` | `d_sp < d_ud` | `R < d_sp` | Mean `R/d_ud` | Min `R/d_ud` | Spearman(`R`, `d_ud`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | — (tree) | 1 | 0.99 | 14,280 | 0.0% | 0.0% | 0.0% | 1.000 | 1.000 | 1.000 |
| 120 | 10% | 2 | 1.07 | 14,280 | 93.5% | 4.6% | 93.5% | 0.796 | 0.200 | 0.876 |
| 300 | 10% | 2 | 1.04 | 89,700 | 96.9% | 22.7% | 96.9% | 0.700 | 0.104 | 0.756 |
| 120 | 30% | 2 | 1.13 | 14,280 | 98.0% | 28.8% | 98.0% | 0.562 | 0.130 | 0.663 |
| 40 | 100% | 2 | 1.50 | 1,560 | 97.9% | 7.6% | 97.9% | 0.517 | 0.140 | 0.795 |
| 120 | 100% | 2 | 1.52 | 14,280 | 99.7% | 23.4% | 99.7% | 0.365 | 0.089 | 0.579 |
| 40 | 100% | 3 | 1.93 | 1,560 | 98.8% | 6.4% | 98.8% | 0.394 | 0.128 | 0.684 |
| 120 | 100% | 3 | 1.95 | 14,280 | 99.7% | 15.4% | 99.7% | 0.311 | 0.082 | 0.603 |

What the table shows:

- **A few extra parents change almost every pair.** With only 10% of nodes
  given a second parent, resistance drops below `d_ud` on 93–97% of pairs.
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

A batch of all pairs has N(N−1) ordered pairs (K(K−1)/2 per query for K
candidates). Every method below keeps its tables at most O(N·D) or
O(N log N) on a tree, so compute can grow quadratically while memory grows
nearly linearly. That makes tree distance a convenient way to load a GPU
with a known-exact workload.

| Method | Distance | Tables | Per pair | Notes |
|---|---|---|---|---|
| Chain rows / count-to-dot (#4446, #4469) | `d_ud` on trees | N × (D+1) padded, or CSR N + Σ depth | 2(D+1) independent reads, constant depth | What #4469 runs on the GPU |
| Lifting, chain + binary search, Euler + RMQ | `d_ud` on trees | O(N log D) to O(N log N) | O(log D) to O(1) reads | See [EXPECTED_TREE_DISTANCE_PROPOSAL.md §2](EXPECTED_TREE_DISTANCE_PROPOSAL.md) |
| Common-ancestor sets with up-hops | `d_ud` on loop-free DAGs | Σ over nodes of ancestor-set size | intersect two sets, take a min | Ancestor sets can grow fast on dense DAGs |
| Dense pseudoinverse | `R`, any connected graph | N² | 3 reads | O(N³) to build: small graphs only |
| Low-dimensional resistance embedding | `R` to within (1 ± ε) | N × O(log N / ε²) | one dot product | Spielman–Srivastava random projection: O(log N / ε²) Laplacian solves, then every pair is a short vector difference. Not implemented here. |
| Local grounded solves | `R` on a region of a huge graph | one domain at a time | one positive-definite solve per source | See [LOCAL_GROUNDED_DIFFUSION.md](../design/LOCAL_GROUNDED_DIFFUSION.md) |

**When each is worth its compute.**

- **Trees:** use the LCA method. Resistance computes the same number and
  costs at least as much.
- **Loop-free DAGs where `d_ud` is the quantity wanted:** the common-ancestor
  method is the exact one. Its cost follows ancestor-set size, which can grow
  quickly on dense DAGs.
- **Dense DAGs or general graphs where a connectivity-aware metric is
  acceptable:** resistance is worth it. After a fixed number of Laplacian
  solves, a low-dimensional embedding makes every pair one dot product,
  whatever the ancestor sets look like. Treat it as a different metric with
  its own validation, not as an estimate of `d_ud`.

## What is not covered

- A DAG implementation of the common-ancestor method in the #4468/#4469
  stack. Both take one parent per node today.
- Any GPU or batched resistance code. The diffusion designs explicitly leave
  GPU work out of scope, and the embedding row above is a proposal.
- Weighted edges, leakage and grounding choices. Those are specified in
  [LEAKY_GRAPH_DIFFUSION.md](../design/LEAKY_GRAPH_DIFFUSION.md) and
  [LOCAL_GROUNDED_DIFFUSION.md](../design/LOCAL_GROUNDED_DIFFUSION.md).

## Checks

```sh
python3 prototypes/tree_distance_potentials/check_resistance.py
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
every DAG pair. The DAG table above is its second output. Seeds are fixed.
