# Minimal Transformation Projection

**Status:** Proposed
**Date:** 2025-12-24
**Related:** [LDA_PHILOSOPHY.md](LDA_PHILOSOPHY.md)
**Updated:** 2026-12-12: [Sizing, smoothing and reduced bases](#sizing-smoothing-and-reduced-bases-2026-12-update)

## Motivation

Current approaches solve regularized least squares:
```
min ||Q @ W - A||² + λ||W||²
```

This requires tuning λ and doesn't directly encode what we want: the **minimal transformation** that maps centroids to answers.

A minimal transformation:
- Uses only the degrees of freedom necessary (rotations, scaling, translation)
- Automatically creates null space for deviations
- Has no hyperparameter to tune

## The Procrustes Formulation

Given:
- C = matrix of centroid embeddings (k × d)
- A = matrix of answer embeddings (k × d)

Find the transformation W that:
1. Maps centroids to answers: C @ W ≈ A
2. Is minimal: uses only rotation + scaling

### Orthogonal Procrustes (Rotation Only)

```
min ||C @ R - A||²
subject to: R^T @ R = I  (R is orthogonal)
```

**Closed-form solution:**
```python
def orthogonal_procrustes(C, A):
    """Find optimal rotation from C to A."""
    M = C.T @ A           # Cross-covariance
    U, S, Vt = svd(M)     # SVD
    R = U @ Vt            # Optimal rotation
    return R
```

### Procrustes with Uniform Scaling

```
min ||s * C @ R - A||²
subject to: R^T @ R = I
```

**Closed-form solution:**
```python
def scaled_procrustes(C, A):
    """Find optimal rotation + uniform scaling."""
    M = C.T @ A
    U, S, Vt = svd(M)
    R = U @ Vt

    # Optimal scale
    s = np.trace(S) / np.trace(C.T @ C)

    return s * R
```

### Procrustes with Per-Dimension Scaling

```
min ||C @ R @ S - A||²
subject to: R^T @ R = I, S diagonal
```

This allows different scaling along different directions (stretching/compression).

## Why This Works

### Automatic Null Space

The rotation R is orthogonal, meaning:
- It preserves lengths and angles
- Directions orthogonal to the centroid-answer plane are unchanged
- Deviations in these directions → 0 (mapped to orthogonal directions in output)

### Minimal Degrees of Freedom

| Approach | Parameters |
|----------|------------|
| Full W matrix | d² |
| Procrustes (rotation) | d(d-1)/2 |
| Procrustes + uniform scale | d(d-1)/2 + 1 |
| Procrustes + diagonal scale | d(d-1)/2 + d |
| Regularized least squares | d² (but λ constrains) |

For d=384, k=20:
- Full W: 147,456 parameters
- Procrustes: ~73,500 rotation + 384 scaling = still large but structured

But the key insight: **most of these rotation parameters are identity** because we only need to rotate in the k-dimensional subspace spanned by centroids.

### Effective Dimensionality

If centroids span a k-dimensional subspace (k << d):
- Only rotations within this subspace matter
- Orthogonal directions: R = I (no rotation needed)
- Effective parameters: O(k²) not O(d²)

## Algorithm: Subspace Procrustes

```python
def subspace_procrustes(C, A, k=None):
    """
    Procrustes in the subspace spanned by centroids.

    Args:
        C: Centroid matrix (n_clusters × d)
        A: Answer matrix (n_clusters × d)
        k: Subspace dimension (default: n_clusters)

    Returns:
        W: Minimal transformation matrix (d × d)
    """
    n, d = C.shape
    k = k or n

    # Step 1: Find principal subspace of centroids
    U_c, S_c, Vt_c = svd(C, full_matrices=False)
    V_k = Vt_c[:k].T  # Top k right singular vectors (d × k)

    # Step 2: Project to subspace
    C_k = C @ V_k     # (n × k)
    A_k = A @ V_k     # (n × k)

    # Step 3: Procrustes in subspace
    M = C_k.T @ A_k   # (k × k)
    U, S, Vt = svd(M)
    R_k = U @ Vt      # Rotation in k-space

    # Step 4: Optimal scaling
    s = np.trace(S) / np.trace(C_k.T @ C_k)

    # Step 5: Lift back to full space
    # W acts as: project to subspace, rotate, scale, project back
    W = V_k @ (s * R_k) @ V_k.T

    # Step 6: Add identity on orthogonal complement
    # (optional: could also zero out orthogonal directions)
    W = W + (np.eye(d) - V_k @ V_k.T)

    return W
```

### Complexity

- SVD of C: O(n × d × min(n,d))
- SVD of M: O(k³)
- Matrix products: O(d × k²)

For k << d, this is efficient.

## Handling Multiple Clusters Smoothly

The above gives one global W. For per-cluster projections with smoothness:

### Option 1: Shared Rotation, Per-Cluster Scaling

```python
def smooth_procrustes(clusters):
    """
    Shared rotation, smooth per-cluster scaling.
    """
    # Stack all centroids and answers
    C_all = np.vstack([c for c, a in clusters])
    A_all = np.vstack([a for c, a in clusters])

    # Global rotation
    R = orthogonal_procrustes(C_all, A_all)

    # Per-cluster scaling (can be smoothed)
    scales = []
    for C_i, A_i in clusters:
        C_rot = C_i @ R
        s_i = optimal_scale(C_rot, A_i)
        scales.append(s_i)

    # Smooth the scales across similar clusters
    scales_smooth = kernel_smooth(scales, cluster_similarities)

    return R, scales_smooth
```

### Option 2: Interpolated Rotations

Rotations live on a manifold (SO(d)). Interpolation requires geodesics:
```
R(t) = R_1 @ expm(t * logm(R_1.T @ R_2))
```

This is more complex but principled for blending rotations between similar clusters.

## Connection to Current Approaches

| Current | Minimal Transformation |
|---------|----------------------|
| λ regularization | Not needed (structure is built-in) |
| FFT smoothing | Could smooth scaling factors |
| Kernel smoothing | Could smooth rotations on manifold |
| Null space | Automatic from orthogonality |

## What This Doesn't Handle

1. **Non-linear relationships**: Procrustes is linear/affine
2. **Multiple answers per cluster**: Need to aggregate first
3. **Very high k**: If k approaches d, savings diminish

## Future Exploration

### Clifford Algebra / Geometric Algebra

Rotations can be expressed elegantly using bivectors (wedge products):
- In 3D: rotation axis via cross product a × b
- In dD: rotation plane via wedge product a ∧ b

```
Rotation in plane (u, v):
R = exp(θ/2 * (u ∧ v))      # Rotor in geometric algebra
x' = R x R†                  # Apply rotation
```

This provides:
- Natural parameterization of rotations in any dimension
- Composition via geometric product
- Potential for more efficient computation

Worth exploring whether geometric algebra provides better algorithms for:
- Interpolating rotations (geodesics on SO(d))
- Composing per-cluster transformations
- Expressing the "minimal transformation" constraint directly

### Lie Groups and Exponential Maps

SO(d) is a Lie group with Lie algebra so(d) (skew-symmetric matrices).
- Rotations near identity: R ≈ I + A where A is skew-symmetric
- Exponential map: R = expm(A)
- Logarithm: A = logm(R)

This might enable:
- Smooth interpolation of rotations
- Gradient-based optimization on the rotation manifold
- Better understanding of the "minimal" structure

## Proposed Experiments

### Experiment 1: Procrustes vs Regularized LS

```python
def compare_approaches(clusters, test_queries):
    # Regularized least squares (current)
    W_reg = train_regularized(clusters, lambda_=0.01)
    mrr_reg = evaluate(W_reg, test_queries)

    # Procrustes
    W_proc = subspace_procrustes(centroids, answers)
    mrr_proc = evaluate(W_proc, test_queries)

    print(f"Regularized LS: MRR={mrr_reg:.4f}")
    print(f"Procrustes:     MRR={mrr_proc:.4f}")
```

### Experiment 2: Deviation Suppression

```python
def measure_deviation_response(W, clusters):
    """How much do within-cluster deviations get amplified?"""
    for C_i, A_i in clusters:
        centroid = C_i.mean(axis=0)
        deviations = C_i - centroid

        # Response to deviations
        dev_response = deviations @ W
        dev_norm = np.linalg.norm(dev_response) / np.linalg.norm(deviations)

        print(f"Deviation amplification: {dev_norm:.4f}")
```

### Experiment 3: Effective Rank

```python
def analyze_structure(W):
    """Is W actually low-rank as predicted?"""
    U, S, Vt = svd(W)

    # How many significant singular values?
    cumsum = np.cumsum(S) / np.sum(S)
    effective_rank = np.searchsorted(cumsum, 0.99) + 1

    print(f"Effective rank: {effective_rank} / {len(S)}")
```

## Empirical Results

**Benchmark on all-MiniLM (384-dim, 20 clusters):**

| Method | MRR | R@1 | Train Time |
|--------|-----|-----|------------|
| **MinTrans_none (Procrustes)** | **0.8688** | 79% | 32ms |
| MinTrans_fft_f7 | 0.8621 | 78% | 154ms |
| FFT_c0.5 | 0.4418 | 22% | 153ms |
| AdaptiveCond_K8 | 0.4079 | 18% | 5,195ms |
| All other methods | 0.26-0.44 | 10-22% | 1-8 sec |

**Key finding:** Pure minimal transformation (no smoothing) achieves nearly **double the MRR** of the next best method.

**Why smoothing doesn't help:**
1. Good embeddings produce well-separated clusters (like ModernBERT case)
2. The exact centroid→answer mapping is already correct
3. Smoothing corrupts the exact minimal transform

**Where smoothing should happen:**
- Not on W matrices (keep them as exact Procrustes transforms)
- On the **routing layer** (softmax temperature, density weighting)
- The routing already interpolates between clusters for "in-between" queries

## Summary

The minimal transformation framing suggests:
1. **Procrustes** as the direct solution (rotation + scaling)
2. **Automatic null space** from orthogonality structure
3. **No λ hyperparameter** - the constraint is structural
4. **O(k²) effective parameters** instead of O(d²)
5. **Dramatically better performance** (2x MRR improvement)

This is more principled than regularized least squares with an arbitrary λ. The structure we want (map centroids, ignore deviations) is built into the formulation, not imposed via a penalty.

## Handling Overdetermined Systems

When clusters have many Q-A pairs (n >> d), the system is **overdetermined** rather than underdetermined.

### The Problem

For large clusters:
```
Q ∈ ℝⁿˣᵈ  (n queries, d dimensions)
A ∈ ℝⁿˣᵈ  (n answers)
```

If n > d, naive least squares finds the unique W minimizing ||Q @ W - A||².
But this can overfit to per-query variations.

### Our Solution: Centroid Reduction

Instead of fitting n Q-A pairs, we reduce to **centroids**:

```python
def centroid_procrustes(Q, A):
    """
    Reduce overdetermined system via centroid.
    
    One W per cluster, computed from centroid → centroid.
    """
    Q_centroid = Q.mean(axis=0, keepdims=True)  # (1, d)
    A_centroid = A.mean(axis=0, keepdims=True)  # (1, d)
    
    # Procrustes on centroids (1×d → 1×d)
    W, scale, info = compute_minimal_transform(Q_centroid, A_centroid)
    return W
```

### Why This Works

1. **Denoising**: Centroid averages out per-query noise
2. **Minimal transform**: Single Q→A pair gives unique rotation
3. **Cluster-level semantics**: We care about cluster direction, not individual variations
4. **O(d²) per cluster**: Constant complexity regardless of cluster size

### Mathematical Justification

For n queries in a cluster, the centroid is the **maximum likelihood estimate** of the underlying query direction under Gaussian noise:

```
Q_centroid = (1/n) Σᵢ qᵢ ≈ μ_Q (true query direction)
```

The Procrustes transform W finds the minimal rotation from μ_Q to μ_A.
Individual queries qᵢ that deviate from μ_Q will be projected correctly if they're **close enough** to the centroid (soft routing handles edge cases).

### Alternative: SVD Truncation

For very large clusters where centroid is too aggressive:

```python
def svd_reduced_procrustes(Q, A, k=None):
    """
    Reduce via top-k principal components of query space.
    """
    k = k or min(Q.shape[0], Q.shape[1]) // 2
    
    U, S, Vt = svd(Q, full_matrices=False)
    Q_reduced = U[:, :k] @ np.diag(S[:k])  # Top-k components
    
    # Procrustes on reduced space
    W = scaled_procrustes(Q_reduced, A[:, :k])
    return W
```

This preserves within-cluster variation while regularizing.

## Sizing, smoothing and reduced bases (2026-12 update)

This section records what later experiments showed about the ideas above:
- how much data a rotation needs;
- how to size it;
- how to blend rotations without leaving the rotation group;
- how to choose a narrower basis.

It draws on two sources:
- **Synthetic:** the soft-ancestry resolver in
  [`benchmarks/soft_ancestry_resolver.md`](../../benchmarks/soft_ancestry_resolver.md)
  (UnifyWeaver #4458). It uses 128-d synthetic keys, one hidden random
  rotation, and 3 seeds.
- **Real data:** Track G's low-rank cosine pilot (auto-search-grammar #51,
  addendum 2 at `ce65bb3`), using aggregate counts and metrics only.

The cost reasoning and open ideas also live in the Notion page
[Scaling costs: Procrustes resolver, lookup and exact ancestry](https://app.notion.com/p/43344cf400918142937adf03a9ea84af).

### How much data a rotation needs

- **The size of the problem:**
  - A d-dimensional rotation has d(d − 1)/2 angles: 8,128 at d = 128 and
    294,528 at d = 768.
  - One query–target pair pins down at most about d numbers.
  - Counting alone suggests the queries needed grow roughly linearly
    with d. That is a lower bound, not a requirement.
- **Sample count is not coverage.**
  - What constrains a rotation is which directions the queries span, not
    how many queries there are.
  - In 4-D, 20,000 repeats of the same two independent directions tell you
    nothing about the rotation in the remaining plane.
  - So a fit can be weakly constrained in some directions with any number
    of queries. Adding queries helps only if they cover new directions,
    or pin down weak ones more precisely through less noise.
- **In the synthetic resolver**, hits@1 on held-out queries:

  | training queries | Procrustes | true rotation | train / validation NLL |
  |---|---|---|---|
  | 400 | 0.214 | 0.698 | 0.29 / 3.23 |
  | 3,000 | 0.575 | 0.701 | 0.75 / 1.57 |
  | 20,000 | 0.675 | 0.689 | 1.04 / 1.21 |

  At 400 queries the rotation is **weakly constrained** by the training
  queries: many rotations fit them about equally well. The gap closes as
  more queries arrive.
- **What #4458 does not show:**
  - It does not show that the 400-query fit was mathematically
    under-determined. 400 queries in 128-d can span every direction, so
    the issue is how weakly some are pinned down, not that they are
    missing.
  - It does not show how the requirement scales with d. It ran only at
    128-d, so it doesn't show, for example, that 64-d needs half as many
    queries.
- **The weak directions matter.**
  - The keys there sit close to a few directions: the top 4 singular
    values of the cross-covariance carry 87–91% of it.
  - Most directions are pinned down only by small variations.
  - Procrustes even picked the wrong determinant (a reflection) in 2 of 3
    seeds at 400 queries, 1 of 3 at 3,000, and none at 20,000.
  - A control fitted each sign and compared them on validation. The two
    signs differ by at most 0.006 hits@1, and validation picks the
    teacher's sign in only 6 of 9 fits.
  - So the sign is a symptom of the weak constraint, not the cause of the
    gap.
  - A fine-tuner of the form `W₀ · expm(A − Aᵀ)` can never change the
    sign it starts from.
- **How this fits "Effective Dimensionality" above:**
  - Directions the data doesn't support are not identified.
  - But there they carried real signal, so dropping them (rank 96 of 128)
    didn't help. Only more queries did.

### Sizing d to the data and to the question

- **From the data:**
  - Rotate only the directions whose singular values clear the noise floor
    for the sample size at hand, and leave the rest unrotated or drop
    them.
  - Ridge toward the identity, and shrinking the rotation angles in log
    space, are soft versions of the same idea.
- **From the question:**
  - A coarse question, such as which top-level branch, needs few
    dimensions.
  - Separating siblings needs more, but usually has fewer examples.
  - Fit small there, and back off to the parent's rotation (hierarchical
    shrinkage).
- **A caution from the synthetic sweep:**
  - Every prior that pulls toward the identity was selected back to plain
    Procrustes on validation: ridge, partial-identity rotation, log-space
    angle shrinkage, and the mean-squared-angle penalty of
    `scripts/test_rotation_distillation.py`.
  - When the true map is a large rotation (mean squared angle about
    3.3 rad² there), the identity is the wrong prior.
  - Shrinking toward a related fit, such as the parent's rotation, is the
    data-driven version. It is untested.
- **Status:** these are design rules, not measured gains. The one measured
  regularizer gain was within seed noise (truncation at 400 queries:
  0.219 against 0.214 hits@1).

### Stay in rotation space

[Option 2](#option-2-interpolated-rotations) above interpolates two
rotations along a geodesic. The general rule: blend, smooth or route
rotations by averaging their **generators** (matrix logs), then
exponentiating. Never average matrices or rotated outputs.

- **Take the logs at a base point.**
  - Use `S_j = log(W_j W_baseᵀ)`, where `W_base` is a global or parent
    fit. Then `W = expm(Σ_j a_j S_j) · W_base`, with weights summing to
    1. Option 2's formula is the two-rotation case.
  - Logs taken at the identity hit the branch cut: a large rotation has
    angles near π, where the principal log jumps.
  - In the synthetic run, smoothing at the identity was the weakest
    variant at 400 and 3,000 queries.
- **Check that the logs are blendable first.**
  - Every `W_j W_baseᵀ` must have determinant +1. A reflection
    (determinant −1) has no real matrix log, and maps of different signs
    can't be blended inside the rotation group, so fit them with
    compatible signs (as #4458's sign control does) or keep them apart.
  - Before blending, check that exponentiating each log reconstructs its
    map: `|expm(S_j) − W_j W_baseᵀ|` should be at rounding level. This
    matters most near a half-turn, where an angle close to π makes the
    principal log ill-conditioned and the round trip can silently fail.
- **Averaging matrix entries leaves the rotation group.**
  `minimal_transform.py`'s FFT and kernel smoothing average raw entries.
  The results had `max |WᵀW − I|` up to 0.66, against 3e-14 for the
  log-space version.
- **Averaging rotated outputs shrinks them.** Blending `q W_i` across
  clusters shortened unit vectors to as little as 0.77. An equal blend of
  +90° and −90° sends a vector in that plane to zero.
- **What stays undistorted:**
  - A **fixed** rotation preserves every distance and angle, including
    the distances between nearby queries.
  - Routing by averaging generators gives every query a genuine rotation,
    so each output keeps its length.
  - Distances between nearby queries are preserved only where the
    rotation is held fixed. A router that changes the rotation with the
    query does not preserve them: two nearby queries that get different
    rotations can end up farther apart.
  - A boundary test measured this: step a query ±1e-4 across a routing
    boundary.
    - Hard routing jumped by up to 1.46 between unit vectors.
    - Soft generator routing, at the low router temperatures validation
      picked, stretched the step by up to 138× at 3,000 queries (147×
      for the output blend). That is #4458's recomputed figure, with each
      boundary verified to change the winning centroid; the first run
      reported about 45× because validation picked a higher temperature
      in more fits, and the stretch grows as 1/T.
  - This qualifies "Where smoothing should happen" above. The routing
    layer is still the right place, but interpolating between clusters
    is not distance-preserving across their boundary.
- **Smoothing doesn't beat a well-estimated global rotation.** With one
  true rotation everywhere, smoothing per-cluster fits copes with noisy
  local estimates. The global fit stays the control:

  | training queries | global fit | log-space smoothing | matrix-space smoothing |
  |---|---|---|---|
  | 400 | 0.214 | 0.153 | 0.116 |
  | 3,000 | 0.575 | 0.470 | 0.362 |
  | 20,000 | 0.675 | 0.591 | 0.568 |

- **What the result does and doesn't show:**
  - The global fit won on a teacher with one global map.
  - That doesn't rule out routing, or smoothing, when the right map
    really differs by branch. That case hasn't been tested.
- **Costs at 128-d:**
  - `logm` by eigendecomposition: about 8.5 ms;
  - `scipy.linalg.logm`: 73 ms at 128 and 16 ms at 64 (Track G);
  - `expm`: about 0.5 ms.

  Logs are taken once per fit. Generator routing needs one `expm` per
  query.

### Reduced bases: Matryoshka, PCA or a fitted basis

There are four ways to get a narrower vector before fitting a rotation:

| basis | nested? | what it preserves | cost |
|---|---|---|---|
| **Matryoshka truncation** (e.g. Nomic): keep the first k coordinates | yes: one embedding serves every width | a prefix trained for retrieval in general | free; nothing stored. The truncated dot product is a partial sum of the full one, and renormalizing after the cut changes the cosines |
| **PCA on our data** | yes: components are ordered | our data's dot products on average, not the task's scores | about 0.02–0.06 s per fold (Track G), with no labels needed; works on models that aren't Matryoshka |
| **Dot-product fit**: preserve the task's scores (S1's cosines) | no: each width is a separate fit | the most faithful at a given width | 101–157 s per fold at rank 64, 248–276 s at rank 128 (three starts, Track G) |
| **Hybrid**: truncate, then fit a small rotation or correction inside the prefix | mostly | between the first and third | cheap at 128-d |

- **Nested embeddings don't give nested rotations.**
  - One ordered basis lets a model choose 32, 64 or 128 coordinates at
    run time.
  - But the top-left 64 × 64 block of a 128-d rotation is generally not a
    64-d rotation. The map can send part of the first 64 coordinates into
    the discarded ones.
  - So fit a small rotation offline for each supported width, and choose
    among them at run time.
- **A middle option (not yet tried):**
  - Fit one ordered basis offline, with a loss that rewards preserving
    the task's dot products at every supported prefix (32, 64, 128).
  - That gives task-specific coordinates and cheap run-time width
    selection.
- **Preserving dot products is a fitting objective, not a result.** A
  basis that keeps the desired dots well on the fitting data is not, by
  that alone, evidence of better held-out ranking or of faster
  inference. Both have to be measured, as Track G's end-to-end run below
  shows for speed.
- **When the cost is paid:**
  - All of these fits happen at compile time, so even the dot-product
    fit's cost is acceptable.
  - Nesting matters at run time: a model can grow or shrink its width per
    question as its data changes, without refitting or storing a
    projection per width. That is what makes sizing d per question
    practical.
- **What Track G measured** (MiniLM, 916 held-out bookmarks, 5 folds,
  aggregates only):
  - **Top-folder agreement with full S1:** 58–63% at rank 64 and 74–81%
    at rank 128.
  - **Home folder first:** 28.6–30.8% at rank 128, against 32.1% for full
    S1. With refitted weights, reference PCA is within noise
    (−1.3 points, 95% CI [−3.0, +0.2]).
  - **A rank-128 shortlist of 10, reranked by full S1:**
    - it nearly reproduces S1. Full S1's top folder survives for 908–913
      of 916 bookmarks;
    - with refitted reference PCA it keeps 913 of 916 winners, and puts a
      home first for 294 bookmarks;
    - full S1's count is also 294, but that is the same total, not the
      same set of picks.
  - **More unlabelled data** (addendum 3, `b7cf301`): fitting bookmark
    PCA on all ~10,800 unlabelled fitting-view bookmarks, not just the
    ~730 labelled ones:
    - It improved first picks. At rank 128, agreement rose to
      83.6–83.8%, +8.0 to +9.5 points over cohort bookmark PCA.
    - It didn't improve on the best top-10 shortlist. At rank 128 its
      shortlist keeps 910–911 of 916 winners, against 913 for refitted
      reference PCA.
- **Fidelity and speed are separate questions.**
  - The shortlist counts above measure **fidelity**: how much of full S1's
    decision survives.
  - The timings below measure **speed**, and stop at the reduced scorer.
    They don't include the exact rerank of the shortlist by full S1.
  - **Per-query cost of the reduced scorer:**
    - 2.4–2.7 ms for full S1;
    - 1.6–1.8 ms at rank 64;
    - 1.9–2.2 ms at rank 128.

    Building S1's features costs about as much as the dot products, so
    reducing saves little per query, before the rerank is added.
  - **End to end** (auto-search-grammar #51: the rank-128 shortlist of 10
    plus the exact rerank by full S1, measured separately as a median per
    query): the shortlist kept 913 of 916 S1 winners but took **1.64 ms
    against 1.49 ms** for full S1. Here the reduced path was slower, not
    faster.
- **Proposed measurement:**
  - On Nomic, compare plain truncation, truncation plus a fitted prefix
    rotation, PCA and the dot-product fit.
  - Use the same widths (64 and 128) and Track G's agreement and
    home-first metrics.

### Synthetic queries that read like real ones

Synthetic queries could be made more realistic by wording them close to
real titles. Only paraphrase public or made-up titles. A paraphrase of a
private bookmark is derived from private data, and needs the same handling
as the original.

## References

- Procrustes analysis: Schönemann, P.H. (1966). "A generalized solution of the orthogonal Procrustes problem"
- Geometric algebra: Hestenes, D. (1984). "Clifford Algebra to Geometric Calculus"
- Rotation interpolation: Shoemake, K. (1985). "Animating rotation with quaternion curves" (SLERP)

