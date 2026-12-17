# Soft ancestry with a Procrustes-started resolver (synthetic trees)

This is the expected-distance experiment from
`docs/proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md` §6, run in the order its
review set:
1. keep keys and values separate;
2. test the identity before any training;
3. only then train.

It uses synthetic trees only: #4446's forest generator, with distances from
#4449's count-to-dot kernel. There's no private data, and none of this runs
in CI.

## Setup: keys and values are separate

- **Values:** each node `v` has an exact 0/1 ancestor-indicator row `M[v]`.
  - The row covers `v` itself, its ancestors, and NONE (the virtual
    super-root, column 0).
  - #4449 gives `|M[a] − M[b]|² = dist(a, b)`.
  - The values are never rotated, learned or encoded.
- **Keys:** each node has a 128-d key, generated along the tree:
  `key(v) = normalize(key(parent) + 0.02·noise)`.
- **Queries:** a query is its true node's key, turned by a hidden random
  rotation `R`, plus `0.08·noise`, then normalized.
- **Resolver:** an orthogonal map `W` and attention over the node keys:
  `p = softmax((q W) Kᵀ / τ)`.
- **Soft ancestry:** `μ = p M`. This is a probability-weighted mean of exact
  rows; it is not a key.
- **Width:** the queries and keys keep their full synthetic width of 128-d
  throughout; nothing is projected down. The Procrustes fit is one SVD of a
  128 × 128 cross-covariance.
- **Size:** 400-node forests with 3 roots and maximum depth 6. Each seed has
  1,000 validation and 2,000 held-out test queries. There are 3 seeds, and
  three training sizes: 400, 3,000 and 20,000 queries.

## 1. The identity, checked before training

For any distribution `p` over nodes, with `μ = Σ p_v M[v]`:

    E_p[dist(v, c)] = |M[c] − μ|² + Σ_v p_v |M[v] − μ|²

The last term is the same for every candidate `c`. So the
least-expected-distance pick and the nearest-to-`μ` pick are the same
candidate, under the same candidate set and the same tie rule (least score,
then lowest ID).

**Exact check.** `tests/test_soft_ancestry.pl` with `src/unifyweaver/targets/soft_ancestry.pl`:
- **Arithmetic:** rational probabilities and integer distances, so every
  comparison is an equality, with no tolerance.
- **Forests:** five of them:
  - a hand-built two-tree forest;
  - a depth-0 forest;
  - #4446's generator in its uniform, broom and nearmax shapes.
- **Distributions:** 32 per forest, 8 seeds of each kind:
  - soft (every node);
  - sparse (3 nodes);
  - uniform;
  - a two-node tie.
- **Results:**
  - the offset `E − |M[c] − μ|²` equals the spread for every candidate;
  - the two picks and their full sets of minimizers agree, in all
    160 distributions and 2,976 candidate checks.
- **Forced one-hot:**
  - `μ = M[v]` exactly;
  - for every node pair, these four agree with 0 mismatches over 2,235
    pairs. The test requires all N² pairs of each forest (49 + 36 + 900 +
    625 + 625): a pair whose circuit call fails counts as a mismatch
    instead of dropping out, and a test that makes one call fail is
    caught. The values compared are:
    - `|M[c] − μ|²`;
    - the expected distance;
    - #4449's counting spec;
    - the lowered `tree_dist(table)` and `tree_dist(rowsum)` circuits.
- **A tie is not a row:** with ½ on each of two nodes, `μ` has ½ wherever
  their rows differ, and the spread is `dist(a, b)/4`.
- **Mutation check:** breaking the expected distance makes the identity and
  one-hot tests fail.

**Float check.** On every resolver distribution in the experiment
(282,000 held-out query × arm cases), the offset varies across candidates
by at most 4.4e-14. `argmin E` equals nearest-to-`μ` in all 282,000
cases.

The forest dump takes all-pairs distances from #4449's host count-to-dot
tables. Its output is byte-identical to the counting spec on all 160,000
pairs, and 2,000 pairs are rechecked on every dump. In Python,
`|M[a] − M[b]|²` equals that distance on every pair.

## 2. Temperature sweep

`τ = gap / k`, where `gap` is the query's top-two score gap. The figures
are for the Procrustes map, first seed. With a unique top key,
`|μ − M[top]|∞ ≤ (N − 1)·e^(−k)`.

`|μ − target|∞` at `k` = 1, 3, 10, 30, 100 (400 training queries, seed 1; the 3,000 and
20,000 runs give the same pattern):

| case | target | k = 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|
| unique top, correct, median gap | its row | 0.41 | 0.059 | 4.6e-5 | 9.4e-14 | 3.7e-44 |
| unique top, correct, smallest gap | its row | 0.27 | 0.047 | 4.5e-5 | 9.4e-14 | 0 |
| unique top, wrong (most confident mistake) | the wrong node's row | 0.98 | 0.60 | 2.7e-4 | 2.1e-13 | 3.8e-44 |
| exact tie between two nodes | average of the two rows | 0.34 | 0.050 | 2.5e-5 | 4.7e-14 | 1.9e-44 |
| the same tie | row `a` alone | 0.72 | 0.53 | 0.5 | 0.5 | 0.5 |

- **A unique top key** converges to its exact row, whether the gap is the
  median or the smallest among correct queries.
- **A tie** converges to the average of the two rows, not to either row:
  the distance to row `a` stays at 0.5.
- **A wrong top key** converges to the wrong node's exact row. Its ancestry
  is exact, but it is the ancestry of a node 2–4 hops from the true one. A
  low temperature removes uncertainty; it does not remove mistakes.

## 3. Training

### Arms

All arms are evaluated on the same held-out queries.
- **unrotated:** `W = I`. This is the simple baseline. Against a random
  hidden rotation it is near chance.
- **procrustes:** the closed form `W = U Vᵀ`, where `U S Vᵀ = Qᵀ K_g` on the
  training queries.
- **trained:** starts from Procrustes and is fine-tuned as
  `W = W_proc · exp(A − Aᵀ)`, which stays exactly orthogonal (`|WᵀW − I|`
  at most 4.4e-14).
  - It uses Adam at 1e-4 for 200 full-batch steps.
  - The step kept is the one with the best validation value of the arm's
    own loss.
- **oracle_rotation:** `W = Rᵀ`, the hidden rotation itself. It is a
  reference only: it shows what a better map could buy at all.

### Regularized and smoothed Procrustes

These arms come from the review's question: can the 400-query fit be
helped with regularization?
- **What chooses each one's setting:** validation NLL, with τ refitted
  on validation for each candidate.
- **What they share:** they are closed-form or selected arms, with no
  fine-tuning except the angle penalty.

| arm | what it does | grid |
|---|---|---|
| `procrustes_ridge` | orthogonal factor of `Qᵀ K_g + λ·mean(s)·I`: ridge toward the identity map | λ ∈ {0, 0.01 … 10} |
| `procrustes_partial_identity` | rotate only the `r` best-supported SVD directions, identity elsewhere | r ∈ {4 … 128} |
| `procrustes_truncated` | keep only the `r` best-supported directions (rank `r`, not orthogonal) | r ∈ {4 … 128} |
| `procrustes_angle_shrink` | log-space ridge in closed form: `expm(s · log W_proc)` | s ∈ {1 … 0.5} |
| `trained_ce_angle_penalty_0.01` | `W = expm(G)` from `G = log W_proc`, trained on CE + 0.01 · mean squared rotation angle | weight 0.01, as in `scripts/test_rotation_distillation.py` |
| `procrustes_smooth_matrix` | per-cluster Procrustes, smoothed across clusters on the raw matrix entries | see below |
| `procrustes_smooth_log_identity` | the same, smoothing the generators `log W_j` | see below |
| `procrustes_smooth_log_base` | the same, smoothing `log(W_j W_procᵀ)` at the global fit, then `expm(·) W_proc` | see below |

**The angle arms:**
- The mean squared angle of a skew generator `G` is `|G|²_F / d`. Its
  rotation angles are `±θ_k` over `d/2` planes.
- These arms need a real log, so `det W_proc = +1`. A seed whose fit is
  improper has no row for them.
- The original penalizes per-example Givens angles predicted by a network.
  Here it is the angles of the one global map.

**Cross-cluster smoothing:** this follows
`src/unifyweaver/targets/python_runtime/minimal_transform.py`.
- **Clusters:** cosine k-means of the node keys, with C ∈ {4, 8, 16}. The
  keys are generated along the tree, so the clusters are close to
  subtrees.
- **Per-cluster fits:** each cluster gets its own Procrustes fit from the
  training queries whose true node it holds.
  - Its determinant is matched to the global fit, so `W_j W_procᵀ` has a
    real log.
  - Its query centroid routes test queries. Routing is hard, to the
    nearest centroid, so in the log-space arms every query is turned by
    one exactly orthogonal map. The module routes softly and blends the
    outputs.
- **Smoothing operators:** the module's, written as one `C × C` matrix
  `A`:
  - a row-normalized cosine kernel over the centroids;
  - or an FFT low-pass along a greedy nearest-neighbour chain of the
    centroids, keeping 0.3 of the frequencies;
  - then `fidelity · I + (1 − fidelity) · smoothing`, with fidelity 1,
    0.5 or 0.
- **The three spaces:**
  - **matrix:** `A` averages the raw entries, as the module does. The
    result is not orthogonal.
  - **log at identity:** `A` averages the skew generators `log W_j`, then
    `expm`.
  - **log at the global fit:** `A` averages `log(W_j W_procᵀ)`, then
    `expm(·) W_proc`.
- **Why the base point:** a random 128-d rotation has angles near π. There
  the principal log jumps, so generators taken at the identity average
  poorly. Taken at the global fit, the per-cluster differences are small
  rotations.
- **Why not import the module:**
  - it needs scipy;
  - it centers each cluster;
  - it smooths raw entries.

  The operators are reimplemented instead.
- **A quirk of the module:** with fewer than 7 clusters its FFT mask keeps
  every frequency, because `mask[-cut + 1:]` with `cut = 1` is the whole
  array. So its FFT "smoothing" does nothing there. Here `cut = 1` keeps
  only the mean.
- **The log:** the principal real log of a rotation, computed by
  eigendecomposition because torch has no `logm`. Its round-trip error is
  reported.

### Temperatures

- **Fixed:** chosen once, by validation NLL, for the Procrustes map:
  - 0.0100 for 400 training queries;
  - 0.0056 for 3,000 and for 20,000.

  It is then held fixed, so the fixed-τ arms differ from Procrustes only in
  the map.
- **Learned:** a separate arm for each loss, which also trains `log τ`
  (Adam at 0.03).

### Declared losses

Each is a mean over training queries, with no regularizer.

| loss | objective |
|---|---|
| `ce` | `−log p(g)` |
| `kl` | `KL(softmax(−dist(·, g)/1) ‖ p)`, a distance-softened teacher |
| `eh` | `Σ_v p(v)·dist(v, g)`, expected hops |

These are different objectives:
- `kl` rewards spreading mass over the true node's tree neighbours;
- `eh` is linear in `p`, and is minimized by putting all the mass on `g`.

### Results

The tables give the mean ± standard deviation over 3 seeds.
- **Columns:**
  - `hits` is exact-node accuracy;
  - `hop` is the realized tree distance from the pick to the true node;
  - `E[hops]` is `Σ p(v)·dist(v, g)`;
  - `best step` is the fine-tuning step kept, per seed.
- **Two picks** are reported for each arm:
  - the argmax node;
  - `argmin E`, which is the same as nearest-to-`μ`.

#### 400 training queries

| arm | hits@1 | hop | hits (argmin E) | hop (argmin E) | E[hops] | τ | kept step / setting |
|---|---|---|---|---|---|---|---|
| `unrotated` | 0.003 ± 0.001 | 7.91 ± 1.77 | 0.002 ± 0.001 | 3.86 ± 0.58 | 6.62 ± 0.95 | 0.7721 ± 0.3948 | — |
| `oracle_rotation` | 0.698 ± 0.052 | 0.66 ± 0.12 | 0.610 ± 0.082 | 0.58 ± 0.08 | 0.96 ± 0.14 | 0.0052 ± 0.0008 | — |
| **procrustes** | 0.214 ± 0.061 | 2.04 ± 0.04 | 0.080 ± 0.038 | 1.54 ± 0.14 | 2.63 ± 0.17 | 0.0100 ± 0.0000 | — |
| `procrustes_ridge` | 0.213 ± 0.062 | 2.04 ± 0.04 | 0.079 ± 0.039 | 1.54 ± 0.14 | 2.63 ± 0.17 | 0.0100 ± 0.0000 | 0.0, 0.01, 0.0 |
| `procrustes_partial_identity` | 0.214 ± 0.061 | 2.04 ± 0.04 | 0.080 ± 0.038 | 1.54 ± 0.14 | 2.63 ± 0.17 | 0.0100 ± 0.0000 | 128, 128, 128 |
| `procrustes_truncated` | 0.219 ± 0.066 | 1.97 ± 0.05 | 0.096 ± 0.067 | 1.50 ± 0.11 | 2.49 ± 0.06 | 0.0092 ± 0.0014 | 96, 96, 96 |
| `procrustes_smooth_matrix` | 0.116 ± 0.039 | 2.54 ± 0.11 | 0.035 ± 0.015 | 1.88 ± 0.25 | 3.25 ± 0.28 | 0.0148 ± 0.0026 | 8/none/1.0, 4/none/1.0, 4/none/1.0 |
| `procrustes_smooth_log_identity` | 0.093 ± 0.001 | 2.48 ± 0.03 | 0.027 ± 0.002 | 1.74 ± 0.04 | 3.10 ± 0.09 | 0.0156 ± 0.0031 | 8/none/1.0, 4/none/1.0 |
| `procrustes_smooth_log_base` | 0.153 ± 0.064 | 2.52 ± 0.07 | 0.051 ± 0.032 | 1.84 ± 0.15 | 3.07 ± 0.12 | 0.0111 ± 0.0019 | 16/kernel/0.0, 8/kernel/0.0, 16/kernel/0.0 |
| `trained_ce_fixed_tau` | 0.214 ± 0.061 | 2.04 ± 0.04 | 0.080 ± 0.038 | 1.54 ± 0.14 | 2.63 ± 0.17 | 0.0100 ± 0.0000 | 0, 0, 0 |
| `trained_ce_learned_tau` | 0.212 ± 0.058 | 2.05 ± 0.04 | 0.086 ± 0.049 | 1.53 ± 0.13 | 2.58 ± 0.10 | 0.0096 ± 0.0006 | 0, 0, 4 |
| `trained_kl_fixed_tau` | 0.212 ± 0.060 | 2.04 ± 0.06 | 0.081 ± 0.038 | 1.55 ± 0.14 | 2.63 ± 0.17 | 0.0100 ± 0.0000 | 2, 2, 3 |
| `trained_kl_learned_tau` | 0.178 ± 0.039 | 2.24 ± 0.14 | 0.016 ± 0.004 | 2.17 ± 0.44 | 3.95 ± 0.60 | 0.0269 ± 0.0029 | 200, 42, 200 |
| `trained_eh_fixed_tau` | 0.214 ± 0.061 | 2.04 ± 0.04 | 0.080 ± 0.038 | 1.54 ± 0.14 | 2.63 ± 0.17 | 0.0100 ± 0.0000 | 0, 0, 0 |
| `trained_eh_learned_tau` | 0.194 ± 0.054 | 2.12 ± 0.05 | 0.175 ± 0.055 | 1.87 ± 0.09 | 2.17 ± 0.05 | 0.0031 ± 0.0002 | 200, 175, 200 |

#### 3,000 training queries

| arm | hits@1 | hop | hits (argmin E) | hop (argmin E) | E[hops] | τ | kept step / setting |
|---|---|---|---|---|---|---|---|
| `unrotated` | 0.004 ± 0.003 | 7.93 ± 1.78 | 0.002 ± 0.001 | 3.84 ± 0.54 | 6.61 ± 0.92 | 0.8541 ± 0.2527 | — |
| `oracle_rotation` | 0.701 ± 0.050 | 0.66 ± 0.09 | 0.628 ± 0.098 | 0.58 ± 0.07 | 0.90 ± 0.20 | 0.0047 ± 0.0008 | — |
| **procrustes** | 0.575 ± 0.082 | 0.97 ± 0.15 | 0.464 ± 0.112 | 0.80 ± 0.08 | 1.28 ± 0.15 | 0.0056 ± 0.0000 | — |
| `procrustes_ridge` | 0.575 ± 0.082 | 0.97 ± 0.15 | 0.464 ± 0.112 | 0.80 ± 0.08 | 1.28 ± 0.15 | 0.0056 ± 0.0000 | 0.0, 0.0, 0.0 |
| `procrustes_partial_identity` | 0.575 ± 0.082 | 0.97 ± 0.15 | 0.464 ± 0.112 | 0.80 ± 0.08 | 1.28 ± 0.15 | 0.0056 ± 0.0000 | 128, 128, 128 |
| `procrustes_truncated` | 0.575 ± 0.082 | 0.97 ± 0.15 | 0.464 ± 0.112 | 0.80 ± 0.08 | 1.28 ± 0.15 | 0.0056 ± 0.0000 | 128, 128, 128 |
| `procrustes_smooth_matrix` | 0.362 ± 0.087 | 1.51 ± 0.13 | 0.194 ± 0.115 | 1.33 ± 0.11 | 2.09 ± 0.23 | 0.0062 ± 0.0011 | 8/kernel/0.5, 4/kernel/0.5, 4/kernel/0.5 |
| `procrustes_smooth_log_identity` | 0.317 | 1.67 | 0.151 | 1.26 | 2.06 | 0.0075 | 4/none/1.0 |
| `procrustes_smooth_log_base` | 0.470 ± 0.083 | 1.28 ± 0.11 | 0.316 ± 0.149 | 1.06 ± 0.04 | 1.73 ± 0.20 | 0.0069 ± 0.0011 | 16/kernel/0.0, 16/kernel/0.0, 16/kernel/0.0 |
| `trained_ce_fixed_tau` | 0.575 ± 0.081 | 0.97 ± 0.15 | 0.464 ± 0.111 | 0.80 ± 0.08 | 1.28 ± 0.15 | 0.0056 ± 0.0000 | 0, 0, 1 |
| `trained_ce_learned_tau` | 0.576 ± 0.082 | 0.96 ± 0.15 | 0.471 ± 0.115 | 0.80 ± 0.08 | 1.26 ± 0.17 | 0.0055 ± 0.0002 | 1, 0, 2 |
| `trained_kl_fixed_tau` | 0.436 ± 0.077 | 1.63 ± 0.11 | 0.331 ± 0.090 | 1.38 ± 0.04 | 1.96 ± 0.09 | 0.0056 ± 0.0000 | 200, 200, 200 |
| `trained_kl_learned_tau` | 0.529 ± 0.056 | 1.11 ± 0.07 | 0.036 ± 0.007 | 1.74 ± 0.24 | 3.40 ± 0.30 | 0.0240 ± 0.0022 | 200, 200, 200 |
| `trained_eh_fixed_tau` | 0.576 ± 0.083 | 0.96 ± 0.16 | 0.463 ± 0.110 | 0.80 ± 0.08 | 1.28 ± 0.15 | 0.0056 ± 0.0000 | 1, 0, 1 |
| `trained_eh_learned_tau` | 0.560 ± 0.075 | 1.01 ± 0.13 | 0.555 ± 0.078 | 0.99 ± 0.11 | 1.04 ± 0.13 | 0.0014 ± 0.0003 | 125, 61, 93 |

#### 20,000 training queries

| arm | hits@1 | hop | hits (argmin E) | hop (argmin E) | E[hops] | τ | kept step / setting |
|---|---|---|---|---|---|---|---|
| `unrotated` | 0.002 ± 0.002 | 7.94 ± 1.68 | 0.002 ± 0.001 | 3.91 ± 0.57 | 6.64 ± 0.93 | 0.7721 ± 0.3948 | — |
| `oracle_rotation` | 0.689 ± 0.048 | 0.67 ± 0.11 | 0.608 ± 0.066 | 0.59 ± 0.07 | 0.95 ± 0.11 | 0.0052 ± 0.0008 | — |
| **procrustes** | 0.675 ± 0.050 | 0.70 ± 0.11 | 0.573 ± 0.090 | 0.62 ± 0.08 | 1.04 ± 0.13 | 0.0056 ± 0.0000 | — |
| `procrustes_ridge` | 0.675 ± 0.050 | 0.70 ± 0.11 | 0.573 ± 0.090 | 0.62 ± 0.08 | 1.04 ± 0.13 | 0.0056 ± 0.0000 | 0.0, 0.0, 0.0 |
| `procrustes_partial_identity` | 0.675 ± 0.050 | 0.70 ± 0.11 | 0.573 ± 0.090 | 0.62 ± 0.08 | 1.04 ± 0.13 | 0.0056 ± 0.0000 | 128, 128, 128 |
| `procrustes_truncated` | 0.675 ± 0.050 | 0.70 ± 0.11 | 0.573 ± 0.090 | 0.62 ± 0.08 | 1.04 ± 0.13 | 0.0056 ± 0.0000 | 128, 128, 128 |
| `procrustes_smooth_matrix` | 0.568 ± 0.078 | 1.03 ± 0.17 | 0.428 ± 0.110 | 0.93 ± 0.12 | 1.43 ± 0.20 | 0.0052 ± 0.0008 | 8/kernel/0.5, 4/kernel/0.5, 4/kernel/0.5 |
| `procrustes_smooth_log_identity` | 0.611 ± 0.066 | 0.98 ± 0.16 | 0.516 ± 0.117 | 0.84 ± 0.12 | 1.30 ± 0.18 | 0.0056 ± 0.0000 | 4/none/1.0, 4/none/1.0 |
| `procrustes_smooth_log_base` | 0.591 ± 0.063 | 0.98 ± 0.12 | 0.491 ± 0.094 | 0.83 ± 0.08 | 1.30 ± 0.14 | 0.0056 ± 0.0000 | 16/kernel/0.0, 4/kernel/0.5, 4/kernel/0.5 |
| `trained_ce_fixed_tau` | 0.675 ± 0.050 | 0.70 ± 0.11 | 0.573 ± 0.090 | 0.62 ± 0.08 | 1.04 ± 0.13 | 0.0056 ± 0.0000 | 0, 0, 0 |
| `trained_ce_learned_tau` | 0.672 ± 0.049 | 0.72 ± 0.11 | 0.592 ± 0.079 | 0.62 ± 0.09 | 0.98 ± 0.13 | 0.0051 ± 0.0001 | 3, 4, 3 |
| `trained_kl_fixed_tau` | 0.558 ± 0.049 | 1.22 ± 0.12 | 0.446 ± 0.072 | 1.07 ± 0.06 | 1.58 ± 0.14 | 0.0056 ± 0.0000 | 200, 200, 200 |
| `trained_kl_learned_tau` | 0.617 ± 0.031 | 0.88 ± 0.06 | 0.048 ± 0.017 | 1.65 ± 0.19 | 3.28 ± 0.23 | 0.0237 ± 0.0021 | 200, 200, 200 |
| `trained_eh_fixed_tau` | 0.675 ± 0.050 | 0.70 ± 0.11 | 0.573 ± 0.090 | 0.63 ± 0.08 | 1.04 ± 0.13 | 0.0056 ± 0.0000 | 1, 0, 0 |
| `trained_eh_learned_tau` | 0.665 ± 0.054 | 0.74 ± 0.12 | 0.660 ± 0.054 | 0.71 ± 0.12 | 0.76 ± 0.12 | 0.0016 ± 0.0001 | 68, 63, 58 |

#### Log-space ridge, on the seeds where det W_proc = +1 (hits@1)

| training queries | seed | Procrustes | angle shrink (s) | angle penalty 0.01 (kept step) | mean θ² |
|---|---|---|---|---|---|
| 400 | 1 | 0.197 | 0.197 (1.0) | 0.197 (0) | 3.27 |
| 400 | 2 | 0.163 | 0.161 (0.99) | 0.163 (0) | 3.26 |
| 3,000 | 2 | 0.508 | 0.508 (1.0) | 0.508 (0) | 3.24 |
| 20,000 | 2 | 0.648 | 0.643 (0.99) | 0.648 (0) | 3.23 |
| 20,000 | 3 | 0.733 | 0.733 (1.0) | 0.733 (0) | 3.34 |

#### Determinants and orthogonality

| training queries | seed | det R (hidden) | det W_proc | max \|WᵀW − I\| matrix-smoothed | log-smoothed |
|---|---|---|---|---|---|
| 400 | 1 | -1 | +1 | 1.6e-15 | 1.2e-14 |
| 400 | 2 | +1 | +1 | 1.3e-15 | 4.9e-15 |
| 400 | 3 | +1 | -1 | 1.3e-15 | 7.8e-15 |
| 3,000 | 1 | -1 | -1 | 0.66 | 1.1e-14 |
| 3,000 | 2 | +1 | +1 | 0.58 | 2.6e-14 |
| 3,000 | 3 | +1 | -1 | 0.57 | 5.7e-15 |
| 20,000 | 1 | -1 | -1 | 0.61 | 5.8e-15 |
| 20,000 | 2 | +1 | +1 | 0.53 | 8.9e-15 |
| 20,000 | 3 | +1 | +1 | 0.47 | 7.8e-15 |

### What this shows

**1. The map is limited by data, and only plain Procrustes uses it well.**
- **Hits@1 against the oracle:**

  | training queries | Procrustes | oracle |
  |---|---|---|
  | 400 | 0.214 | 0.698 |
  | 3,000 | 0.575 | 0.701 |
  | 20,000 | 0.675 | 0.689 |

- **NLL, training against validation:**

  | training queries | training | validation |
  |---|---|---|
  | 400 | 0.29 | 3.23 |
  | 3,000 | 0.75 | 1.57 |
  | 20,000 | 1.04 | 1.21 |

  The gap shrinks as the data grows. So at 400 queries the rotation is
  **weakly constrained** by the training queries: many rotations fit them
  about equally well, and the one chosen generalizes poorly.
- **What this doesn't show:**
  - It doesn't show that the fit is mathematically under-determined. 400
    queries in 128-d can span every direction; some are only pinned
    down weakly.
  - It doesn't show how the requirement scales with the width. Only 128-d
    was run.
  - What constrains a rotation is which directions the queries cover, not
    how many there are. In 4-D, repeats of the same two directions say
    nothing about the rotation in the remaining plane.
- **Why so many queries are needed:**
  - The keys are generated along the tree, so they sit close to the three
    root directions.
  - The top 4 singular values of `Qᵀ K_g` carry 87–91% of its total.
  - Most of the 128 directions are pinned down only by the small key
    noise, and a 128-d rotation has 8,128 angles to fit.
- **Determinant:**
  - Procrustes chose the wrong determinant in 2 of 3 seeds at 400 queries,
    1 of 3 at 3,000, and none at 20,000.
  - The sign rests on the weakest singular direction, which is the
    least supported.
  - The fine-tuned arms can't change the sign, since
    `det(W₀ · expm(A − Aᵀ)) = det W₀`.
- **Determinant control** (`procrustes_sign_selected`, run with
  `--skip-finetune`; the data are identical):
  - Procrustes is fitted once under each sign (flipping the weakest
    singular direction), and validation NLL picks one.
  - The signs are barely distinguishable, and the choice barely matters.

  | training queries | seed | teacher | unconstrained fit | val NLL +1 / −1 | test hits@1 +1 / −1 | validation picks |
  |---|---|---|---|---|---|---|
  | 400 | 1 | −1 | +1 | 3.317 / 3.321 | 0.197 / 0.194 | +1 |
  | 400 | 2 | +1 | +1 | 3.631 / 3.632 | 0.163 / 0.164 | +1 (teacher) |
  | 400 | 3 | +1 | −1 | 2.731 / 2.738 | 0.275 / 0.281 | +1 (teacher) |
  | 3,000 | 1 | −1 | −1 | 1.651 / 1.655 | 0.557 / 0.552 | +1 |
  | 3,000 | 2 | +1 | +1 | 1.935 / 1.942 | 0.508 / 0.505 | +1 (teacher) |
  | 3,000 | 3 | +1 | −1 | 1.118 / 1.121 | 0.667 / 0.666 | +1 (teacher) |
  | 20,000 | 1 | −1 | −1 | 1.410 / 1.404 | 0.643 / 0.643 | −1 (teacher) |
  | 20,000 | 2 | +1 | +1 | 1.333 / 1.347 | 0.648 / 0.642 | +1 (teacher) |
  | 20,000 | 3 | +1 | +1 | 0.884 / 0.893 | 0.733 / 0.731 | +1 (teacher) |

  - **How far apart the signs are:** within a seed they differ by at most
    0.014 in validation NLL and 0.006 in test hits@1.
  - **How often validation picks the teacher's sign:** in 6 of 9 fits,
    and only 2 of 3 at both 400 and 3,000 queries.
  - **What the selected sign does to mean hits@1:**

    | training queries | plain Procrustes | sign selected |
    |---|---|---|
    | 400 | 0.214 | 0.212 |
    | 3,000 | 0.575 | 0.578 |
    | 20,000 | 0.675 | 0.675 |

  - **Reading:** a wrong sign flips one weakly supported direction out of
    128. It is a symptom of the weak constraint, not the cause of the
    gap to the oracle (0.698).

**2. None of the regularizers gives a gain beyond seed noise.**
- **Ridge toward the identity and partial-identity:** validation selects
  them back to plain Procrustes (λ = 0 or 0.01, and r = 128). A pull
  toward the identity map is the wrong prior when the true map is a
  random rotation.
- **Truncation:**
  - At 400 queries it keeps r = 96 in every seed. That gives hits 0.219
    against 0.214 and hop 1.97 against 2.04, within the seed spread.
  - At 3,000 and 20,000 it selects r = 128, which is plain Procrustes.
- **Log-space ridge:**
  - The angle shrink selects s = 1 or 0.99.
  - The angle penalty keeps step 0 in every seed it applies to, so it
    doesn't move the map.
  - On the same seeds (table above) both match Procrustes or fall
    slightly below it.
  - The fitted map's mean squared angle is about 3.3 rad². It is a large
    rotation, and shrinking it pulls toward the identity again.
- **None of these is a data-driven prior.** Ridge and the angle penalty
  pull toward the identity, and truncation zeroes the weak directions.
  Here the identity is wrong, and the weak directions carry real signal
  that only more queries resolve.

**3. Cross-cluster smoothing does worse than the global fit at every
size.**
- **Hits@1:**

  | training queries | global fit (control) | log at global fit | matrix space | log at identity |
  |---|---|---|---|---|
  | 400 | 0.214 | 0.153 | 0.116 | 0.093 (2 seeds) |
  | 3,000 | 0.575 | 0.470 | 0.362 | 0.317 (1 seed) |
  | 20,000 | 0.675 | 0.591 | 0.568 | 0.611 (2 seeds) |

- **Why:**
  - The synthetic teacher uses one true rotation everywhere.
  - Splitting the queries into 4–16 clusters gives each fit 4–16 times
    fewer queries for the same 8,128 angles.
  - Smoothing pulls the noisy cluster estimates together, but doesn't
    get back the pooled fit.
  - Here cluster smoothing is a way of coping with noisy local
    estimates. It isn't expected to beat a well-estimated global
    rotation, and it doesn't. It could pay only where the true map
    differs between clusters, which wasn't tested.
- **Matrix-space smoothing:** it leaves the rotations,
  `max |WᵀW − I|` = 0.47–0.66 wherever it actually smoothed. It is worse
  than smoothing the generators at the global fit at every size.
- **Log at the identity:** it is the weakest of the three at 400 and
  3,000. That fits the branch-cut problem: a random rotation has angles
  near π, where generators taken at the identity average poorly.
- **The log-space arms stay exactly orthogonal**
  (`max |WᵀW − I|` ≤ 3e-14).

**4. Fine-tuning from Procrustes doesn't improve held-out argmax
accuracy.**
- **`ce` and `eh` at a fixed τ:** they keep step 0–1. The Procrustes
  start is already the best of their paths on validation.
- **`kl` at a fixed τ:** it trains away from argmax accuracy. At 3,000
  queries, hits fall 0.575 → 0.436 and hop rises 0.97 → 1.63. Its
  teacher rewards mass on the true node's tree neighbours, and it gets
  that.
- **`kl` with a learned τ:** τ rises to about 0.024. Argmax hits recover
  partly, but `argmin E` collapses (0.036 at 3,000). The broad
  distribution's `μ` points at shallow ancestors.
- **`eh` with a learned τ:** τ falls to about 0.0015, and it improves
  what its loss measures. At 3,000 and 20,000 queries:

  | measure | 3,000 | 20,000 |
  |---|---|---|
  | E[hops] | 1.28 → 1.04 | 1.04 → 0.76 |
  | `argmin E` hits | 0.464 → 0.555 | 0.573 → 0.660 |
  | argmax hits | 0.575 → 0.560 | 0.675 → 0.665 |

  Argmax hits do not improve.
- **A softer distribution doesn't generalize better here.** The learned
  temperatures move in opposite directions, each toward what its own loss
  rewards.

**5. `argmin E` and argmax answer different questions.** With the same
Procrustes distribution, `argmin E` has fewer exact hits but a lower
realized hop distance:

| training queries | `argmin E` hits | argmax hits | `argmin E` hop | argmax hop |
|---|---|---|---|---|
| 3,000 | 0.464 | 0.575 | 0.80 | 0.97 |
| 20,000 | 0.573 | 0.675 | 0.63 | 0.71 |

It hedges toward a common ancestor when the mass is split, which is what
the identity says it does.

## 4. Routing in rotation space, and a boundary distortion test

This is a separate comparison (`--routing`). It takes the per-cluster maps
the log-at-global-fit arm selected, and changes only how a test query
is routed among them.

### Routers

| router | what a query gets |
|---|---|
| global fit (control) | `q W_proc`: one rotation for every query |
| hard | the nearest centroid's rotation (as in the tables above) |
| soft, generator space | `q · expm(Σᵢ wᵢ(q) Sᵢ) · W_proc`, with `w = softmax(cos(q, centroids) / T)`: one genuine rotation per query |
| soft, output blend | `Σᵢ wᵢ(q) · q Wᵢ`: `minimal_transform.py`'s routing, which is not a rotation |

The router temperature `T` is chosen on validation NLL from
{0.003, 0.01, 0.03, 0.1, 0.3}.

**Distortion test:**
- 200 test queries per seed.
- Each query is walked along the great circle toward its second-nearest
  centroid until its starting nearest centroid stops winning against
  every other centroid, found by bisection.
- Each point is checked over all centroids: a boundary point counts only
  if the winning centroid differs on its two sides (two centroids can tie
  while a third wins on both sides), and a control point only if the
  winner is the same on both. In the rerun every boundary point passed;
  the check removed at most one control point per run.
- At that point, two points are taken `δ = 1e-4` apart, straddling the
  boundary.
- Reported:
  - the stretch `|f(q⁺) − f(q⁻)| / |q⁺ − q⁻|`;
  - the absolute jump `|f(q⁺) − f(q⁻)|`;
  - a control: the same step taken at the query itself.
- A single rotation gives a stretch of exactly 1.

### Results

Means over 3 seeds; the maxima are over all 600 queries. This table is from
a rerun (torch 2.13) with the corrected boundary check described above.
The routed arms' hits differ from the main tables by up to 0.008, and
validation picked different router temperatures in some fits; the global
fit reproduces exactly.

| training queries | router | hits@1 | hop | E[hops] | min \|out\| | stretch, median | stretch, max | control, max | jump, max |
|---|---|---|---|---|---|---|---|---|---|
| 400 | global fit (control) | 0.214 | 2.04 | 2.63 | 1.000 | 1 | 1 | 1 | 1e-4 |
| 400 | hard | 0.150 | 2.47 | 3.06 | 1.000 | 162 | 14,600 | 1 | 1.46 |
| 400 | soft, generator | 0.159 | 2.40 | 2.94 | 1.000 | 1.05 | 1.67 | 2.34 | 0.00017 |
| 400 | soft, output blend | 0.156 | 2.40 | 2.95 | 0.780 | 1.06 | 34.3 | 1.39 | 0.0034 |
| 3,000 | global fit (control) | 0.575 | 0.96 | 1.28 | 1.000 | 1 | 1 | 1 | 1e-4 |
| 3,000 | hard | 0.470 | 1.30 | 1.75 | 1.000 | 111 | 13,200 | 1 | 1.32 |
| 3,000 | soft, generator | 0.485 | 1.27 | 1.66 | 1.000 | 1.01 | 138 | 2.57 | 0.014 |
| 3,000 | soft, output blend | 0.484 | 1.27 | 1.67 | 0.826 | 1.02 | 147 | 1.31 | 0.015 |
| 20,000 | global fit (control) | 0.675 | 0.70 | 1.04 | 1.000 | 1 | 1 | 1 | 1e-4 |
| 20,000 | hard | 0.593 | 0.97 | 1.29 | 1.000 | 3,370 | 11,500 | 1 | 1.15 |
| 20,000 | soft, generator | 0.600 | 0.95 | 1.27 | 1.000 | 6.08 | 31.8 | 20 | 0.0032 |
| 20,000 | soft, output blend | 0.597 | 0.95 | 1.28 | 0.851 | 2.75 | 12.2 | 6.87 | 0.0012 |

**What this shows:**
- **Each query's map against the router as a whole:**
  - Generator-space routing gives every query an exact rotation:
    `|out| = 1`, and the lengths and angles of that query's own
    neighbourhood are kept.
  - The router as a whole is not an isometry. Two nearby queries that
    get different rotations can end up farther apart.
- **Hard routing** is discontinuous at every boundary. The output jumps by
  up to 1.46 for a step of 1e-4, which for unit vectors is close to a
  right angle. Its control maximum is now 1: before the winner check, a
  control step at 3,000 queries had itself crossed a boundary (75.2
  originally, 68.5 on the rerun's fits).
- **Soft routing** makes the map continuous, but not distance-preserving.
  - With the low router temperatures that validation often picks
    (0.003–0.01), nearby queries are stretched apart near a boundary: by
    up to 138× (generator) and 147× (output blend) at 3,000 queries in
    this rerun, where validation picked T = 0.003 in one or two of the
    three seeds. The original run reported up to about 45×.
  - Recomputing the old measurement on the rerun's own fits gives the
    same boundary numbers, so the higher maximum comes from the rerun's
    temperature choices, not from the winner check.
  - The stretch grows roughly as `1/T` times how much the neighbouring
    clusters' rotations differ.
- **The output blend** stays continuous too, but shrinks vectors (min
  `|out|` 0.77–0.85). It is no longer a rotation: averaging rotated
  outputs cancels wherever the rotations disagree.
- **Accuracy:** the routers barely differ, within about 0.015 hits of each
  other. All of them stay below the global fit, for the reason in
  finding 3: the synthetic teacher has one true rotation.

**Cost:**
- Generator-space routing needs one `expm` per query, about 0.5 ms at
  128-d.
- Selecting its router temperature on 1,000 validation queries took
  6.5–12 s per seed, against about 1.2 s for the output blend.

## Costs

The Procrustes fit and the fine-tuning are reported separately:

CPU, float64, 4 cores, means over seeds.

| step | 400 | 3,000 | 20,000 training queries |
|---|---|---|---|
| Procrustes fit (one 128 × 128 SVD of `Qᵀ K_g`) | 2.6 ms | 3.3 ms | 9.6 ms |
| ridge / partial / truncated fit + validation selection (7–8 candidates, τ refit each) | 0.35–0.44 s | 0.34–0.42 s | 0.41–0.52 s |
| cross-cluster smoothing, fit + selection (15 candidates) | 0.75–0.86 s | 0.94–1.05 s | 0.96–1.20 s |
| angle shrink, fit + selection | 1.3 s | 1.2 s | 1.3 s |
| fine-tuning, 200 full-batch steps, per arm | 2.0 s | 10.0 s | 51.7 s |

- **`logm` of a 128-d rotation:** about 8.5 ms, by eigendecomposition.
- **`expm`:** about 0.5 ms.
- **Round-trip error:** ≤ 3e-14.
- **Comparison:** one `logm` costs about three Procrustes fits.
- **Forest dump:** the all-pairs distances for a 400-node forest take
  about 8 s through #4449's host tables, against about 3 minutes through
  the counting spec.

## What this does not show

- **Map:** the noise is isotropic and Gaussian, and the true map is a
  rotation. Procrustes is the natural estimator under exactly those
  conditions. A task with structured noise, or a non-orthogonal true map,
  could leave room for training.
- **Keys:** they are generated along the tree, so ancestors and descendants
  have similar keys by construction. There is no shuffled-tree control and
  no public hierarchy yet.
- **Scale:**
  - there is one forest size (400 nodes) and one key width (128-d);
  - the 64-d and other reduced bases come later, as the review asked;
  - Track G's rank-64 result is not assumed to carry over to this
    resolver.
- **`kl` teacher temperature:** it is fixed at 1 hop. Its mismatch with the
  student's τ, about 0.005, is part of why `kl` behaves differently here. A
  matched teacher temperature is a separate arm that hasn't been run.
- **Smoothing:** one true rotation is used everywhere, so cross-cluster
  smoothing is tested only as a remedy for noisy local estimates. A
  teacher whose rotation varies across the tree is the test where it
  could win; it hasn't been run.
- **Not covered:** calibration curves, abstention and shortlists, all in
  §6 step 6.

## Reproduce

These need `swipl`, and the third needs `torch` (CPU is enough).

```bash
swipl -q -g run_tests -t halt tests/test_soft_ancestry.pl
```

```bash
swipl -q -g "consult('tests/test_soft_ancestry.pl'), sa_report, halt."
```

```bash
python3 benchmarks/soft_ancestry_resolver.py --json results.json
```

The full run takes about 25 minutes on CPU, almost all of it in the
20,000-query fine-tuning arms. The routing comparison is a separate run:

```bash
python3 benchmarks/soft_ancestry_resolver.py --skip-finetune --routing --json routing.json
```

The determinant control is in every run. `--skip-finetune` gives it, with
the other closed-form arms, in a few minutes.
