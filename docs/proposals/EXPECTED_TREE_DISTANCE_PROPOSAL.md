# Proposal: Expected Tree Distance for Learned Node Resolution

**Status:** proposal only. Nothing here is implemented or run.

**Builds on:**
- #4446, the exact ancestry kernels: parent walk, padded and CSR chain
  tables, binary lifting and DFS interval labels, each checked against a
  Prolog oracle;
- its learned-resolver follow-up sketch, in
  `benchmarks/wam_circuit_ancestry_kernel.md` on that PR;
- "Worked Example: Ancestry as an Exact Graph Kernel" in
  `docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md`.

**Question:** a learned resolver scores candidate folders for a query. If
it picks a wrong one, how far away in the folder tree is the right one? Can
we estimate that distance without knowing the right folder, and use the
estimate to pick better, to abstain and to train?

A second question is whether this example covers the whole chain **logical
specification → compiled model → training**. The assessment below goes link
by link and does not assume the chain holds.

## 1. The estimate

### Setup

A resolver scores K candidate folders `j` for a query (for example, cosine
after a Procrustes rotation, or S1's logits). Turn the scores into
probabilities with a temperature `T`:

    p_j = exp(s_j / T) / Σ_k exp(s_k / T)

Distances come from the principal-parent folder tree. For two nodes `a`
and `b`:

    dist(a, b) = depth(a) + depth(b) − 2 · depth(LCA(a, b))

This is the number of edges on the tree path between them. Siblings are 2
apart, and a node and its parent are 1 apart.

### Expected distance of a pick

For any pick `c`:

    E(c) = Σ_j p_j · dist(c, j)

`E(c)` needs only the scores and the tree. **The true folder never
appears.** It estimates the number of hops by which the pick misses the
true folder, under the resolver's own beliefs. If those beliefs are
calibrated (§1.4), it is an unbiased estimate of the hop error.

### Pick by least expected distance, not by highest score

The argmax maximizes the chance of being exactly right. The pick
`argmin_c E(c)` minimizes the expected number of hops wrong. This is the
standard minimum-risk (Bayes) decision with the tree distance as the cost.
The two can differ.

**Example.** Root R has children A and B. A has children a1 and a2; B has
child b1. Suppose p(a1) = 0.3, p(a2) = 0.3 and p(b1) = 0.4.

| Pick | P(exactly right) | E(pick) in hops |
|---|---:|---:|
| b1 (argmax) | 0.40 | 0.3·4 + 0.3·4 = 2.4 |
| a1 or a2 | 0.30 | 0.3·2 + 0.4·4 = 2.2 |
| A (parent, if internal picks are allowed) | 0 | 0.3·1 + 0.3·1 + 0.4·3 = 1.8 |

Two siblings sharing the mass beat a single outlier in another branch.
Picking a1 gives up 10 points of exact accuracy to save 0.2 expected hops.

If filing into an internal folder is allowed, the parent A does better
still. That is a principled "back off to the parent" rule. Whether it is
allowed is a product decision. The benchmark should report both, with
candidates restricted to leaves and with internal nodes allowed.

### Calibration, abstention and escalation

Calibration needs held-out queries where the true folder `g` is known. It
is the only place the truth is used.

- **Check:** compare the predicted `E(ĉ)` with the realized
  `dist(ĉ, g)`. Report:
  - the mean of each;
  - their rank correlation;
  - a binned reliability table: predicted vs. realized hops per bin of
    `E`.
- **Fix:**
  - fit `T` on a validation split;
  - if a single temperature is not enough, fit a small monotone regressor
    from (`E(ĉ)`, top-two margin) to realized hops.
- **Abstain:** if `E(ĉ) > τ`, return NONE. Choose `τ` on validation for a
  target hop risk on answered queries.
- **Escalate:** in the gated shortlist from the #4446 follow-up sketch, a
  large `E` from the narrow 32- or 64-dimension gate triggers rescoring at
  full width. `E` is a better trigger than the top-two margin. A small
  margin between two siblings is a cheap mistake (2 hops). The same margin
  between two branches can be expensive.
- **Shortlist truncation:** the softmax covers only the K candidates
  scored. If the true folder is outside the shortlist, `E` underestimates
  the error. Report shortlist recall next to calibration. If it matters,
  add a "rest of the tree" term with its own fitted mass and mean distance.

### Training signal

When `g` is known (training data), the expected distance to the truth is
a loss:

    L(s) = Σ_j p_j · dist(j, g)

    ∂L/∂s_k = p_k · (dist(k, g) − L) / T

The gradient was checked numerically against finite differences. Mass
moves away from candidates farther than average from the truth, and
towards nearer ones. The tree side is a constant table: it stays exact, and
no gradient flows through it.

This is a hierarchy-aware loss, in the family of "making better mistakes"
work on class hierarchies (Bertinetto et al., CVPR 2020). That work reports
a tradeoff: fewer severe mistakes, sometimes at a small cost in top-1
accuracy. So this proposal treats it as something to measure, not a
guaranteed gain.

Use it alone or mixed with cross-entropy: `λ·CE + (1 − λ)·L`. The loss
alone does little to sharpen the distribution once nearby candidates hold
the mass.

## 2. Computing dist with exact tables

Every option reuses #4446's conventions: known IDs, NONE = 0, the ±2^24
exact range, and parity against a Prolog oracle. With K candidates there
are K(K−1)/2 pairs per query. They are independent, so they add width, not
depth.

| Option | Table | Reads per pair | Notes |
|---|---|---|---|
| All-pairs distance table | N² entries | 1 | N = 2000 is 4M entries, inside 2^24; N = 5000 is not. Simplest, but grows quickly with N. |
| Depth + LCA by lifting + interval test | depth, L jump tables, tin/tout | O(L), dependent | Lift `a` while `¬is_ancestor(x, b)`, largest jump first. Every piece exists in #4446 except the depth table and the loop. |
| Depth + chain table (padded or CSR) | depth, chain | O(log D) by binary search on the common prefix of the two chains | The two chains share a suffix above the LCA. |
| Euler tour + sparse-table RMQ | 2N Euler tour, first occurrence, ~2N log₂(2N) RMQ | constant (about 4) | The standard constant-depth LCA. It is not in #4446 yet. |

For the first experiment, use the all-pairs table, computed offline from
the Prolog specification. It is a single read, and parity is trivial to
check. Euler + RMQ is the depth-constant option for larger trees.

## 3. Other UnifyWeaver distances

Any cost `C(c, j)` works in `E(c) = Σ_j p_j C(c, j)`. The decision rule does
not need a metric, but calibration and the "2 hops for siblings" intuition
do.

- **Tree hops (above):** defined only for a principal-parent tree, where
  the LCA is unique. Multi-parent folders need a policy: the principal
  parent only, or the minimum over parents.
- **Effective distance** (`examples/benchmark/effective_distance.pl`):
  `d_eff = (Σ_paths hops^(−N))^(−1/N)` with N = 5. It is defined from an
  article up to a root category, over every upward path in a cyclic,
  multi-parent graph, through `category_ancestor/4` (visited set,
  `max_depth(10)`).
  - Using it between two candidates needs a new definition, for example
    over paths that go up from both to a shared ancestor.
  - It also needs that general kernel, or offline enumeration. The tree
    tables cannot compute it.
  - It is a soft minimum (`d_eff ≤` the shortest path), so it rewards
    multiple routes, and it may not satisfy the triangle inequality.

  The practical route is to compute it offline for the candidate folder
  set and store it as a table. `category_ancestor/4` stays unchanged.
- **Other distances in the repo:**
  - `SMALL_WORLD_ROUTING.md` covers routing over the Q-A topology.
  - `custom_distance_blending.md` mixes embedding distances with other
    metrics to *build* trees in the density explorer. Its "tree distance"
    is the metric used to construct a tree, not hops within an existing
    folder tree.

  Any of these can be dropped in as `C` if it can be evaluated between two
  candidate folders. That is the one requirement.

## 4. Does this give a full specification → compiled model → training chain?

There are two different readings of the chain. This proposal gives the
second, not the first.

- **(A) Compiled weights are the starting point of training.** A model
  compiled from a logical specification is fine-tuned by gradient descent.
- **(B) A compiled exact component defines the loss and decision rule for a
  separate learned component.** The specification is compiled into exact
  tables or kernels that stay fixed. The learned resolver is trained
  against them.

Link by link:

| Link | Status today | Evidence |
|---|---|---|
| **Specification:** ancestry rules in Prolog | Exists (in #4446, not merged) | `anc_walk/4` and `anc_walk_is_ancestor/3` are the oracles. |
| **Specification:** distance and LCA in Prolog | Missing, but trivial | `tree_dist/3` would be a few clauses over the same parent facts. Nothing like it exists in the repo today. |
| **Spec → compiled:** automatic | **Missing for this example** | `wam_circuit_target.pl` compiles WAM to Circuit IR. It rejects multi-clause predicates (choice points) and has no arithmetic built-ins, so it cannot compile the recursive walk or `tree_dist/3`. Even if it could, the result would be a per-tick WAM interpreter, not a table lookup. |
| **Spec → compiled:** by hand, verified against the spec | Exists for ancestry; plausible for distance | #4446 lowers each strategy by hand and checks it against the Prolog oracle on every node and hop. An all-pairs or Euler-RMQ distance table can be built from the spec and checked the same way. |
| **Compiled scoring:** embeddings and softmax in Circuit IR | **Missing** | Exact-mode Circuit IR accepts only integers in ±2^24. Real-valued dot products and softmax are not representable. The smoothed JAX ops (`wam_circuit_py/smoothed.py`) cover soft gates and soft index reads, not real-valued matrix products. Scoring would run on the host or in JAX, next to the circuit. |
| **Training:** Procrustes initial state | Exists | `scripts/cluster_qa_federated.py` fits one Procrustes map per cluster (SVD). |
| **Training:** structured initialization, then fine-tuning | Precedent exists, in another domain | `prototypes/wam_circuit_numbers/mlp_cleanup.py` hand-builds MLP weights whose sharp limit is the exact snap ("WAM-as-initialization"), then fine-tunes them with SGD. The weights are hand-built from the exact behaviour, not compiled from a Prolog spec. |
| **Training:** expected-tree-distance loss | Missing; plausible | Section 1.5. The gradient is closed form; the tree side is a constant table. |

**Verdict:**

- **Reading (B)** is within reach. It needs:
  - a Prolog `tree_dist/3` as the specification;
  - an exact distance table built from it, with parity checked;
  - a resolver trained with that table in its loss and decision rule.

  The one honest qualification: the "compile" step is hand lowering plus
  parity, or table materialization. No compiler takes the Prolog rules in
  and produces the circuit.
- **Reading (A)**, where compiled weights are fine-tuned, does not hold
  here. The part that is trained (the resolver) is not the part compiled
  from the specification (the tree kernel). The closest precedent,
  `mlp_cleanup.py`, is hand-built rather than compiled.

  A version of (A) would need the specification to produce initial
  resolver weights. One example: a scorer whose initial logits encode
  `−dist(j, prior folder)` from Prolog rules, then fine-tuned. That is a
  separate idea, and nothing here tests it.

So this is a good practical example of (B), and an honest one only if the
write-up says the compile step is by hand.

## 5. Smallest experiment that exercises the whole (B) chain

Synthetic or public data only; no private bookmarks. It uses #4446's
forest generator and kernels unchanged.

1. **Specification:** `tree_dist/3` in Prolog over a seeded synthetic
   forest, plus its LCA helper. It is the oracle.
2. **Compile:** materialize the all-pairs distance table from the oracle.
   Lower `dist(a, b)` as one `index_read` at `a·(N+1) + b`, using existing
   ops. Check parity on every pair, including NONE and roots. Optionally,
   also lower LCA by lifting plus intervals, and compare depth and size,
   like the #4446 arms.
3. **Data:**
   - Give each node a key embedding that inherits from its parent's, so
     the geometry follows the tree:

         key(v) = normalize(key(parent) + σ_depth · noise)

   - Each query is a fixed hidden rotation of its node's key, plus noise.
   - Split by query into train, validation and held-out sets. The key
     table holds every node.
4. **Train, three arms, same data:**
   - (i) Procrustes only (closed form);
   - (ii) Procrustes init + fine-tune with cross-entropy;
   - (iii) Procrustes init + fine-tune with `λ·CE + (1 − λ)·L`, using the
     compiled distance table.

   Keep the map orthogonal during fine-tuning (for example, polar or Cayley
   retraction), so the result stays a rotation. Fit `T` on validation.
5. **Decide:** argmax vs. `argmin E`, with leaf-only and internal picks
   reported separately. Add abstention at threshold `τ`.
6. **Report on held-out queries:**
   - top-1 accuracy;
   - mean and 90th-percentile hop error;
   - calibration of `E(ĉ)` against realized hops;
   - risk–coverage curves for abstention;
   - shortlist recall when K < N;
   - costs: table build, distance reads per pair, and fit and fine-tune
     time, kept separate.

The question it answers: does a compiled exact distance improve where
mistakes land (hop error, calibration) at an acceptable top-1 cost,
compared with the same training without it?

**Pre-declare the controls:**
- arm (ii) vs. arm (iii) isolates the loss;
- argmax vs. `argmin E` on the same scores isolates the decision rule;
- a shuffled-tree control (the same distance values on permuted node IDs)
  checks that gains come from the real tree.

## Out of scope

- Implementing or running any of the above.
- Changes to `category_ancestor/4`.
- Changes to s243a/auto-search-grammar#51.
- Private bookmark data.
- New CI jobs.
- Multi-parent distance policies beyond naming them (§3).
