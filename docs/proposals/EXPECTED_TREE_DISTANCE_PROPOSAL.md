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

## Who knows what

Three roles appear below. Keeping them apart matters, because only one of
them ever sees the true folder.

| Role | What it is | What it sees | What it gives |
|---|---|---|---|
| **Teacher** | The exact kernels: #4446's tables (lifting, intervals, chain tables) and the §5 counting spec they are checked against | Any two known folders, including a pick `c` and the true folder `g` of a training or held-out query | Exact `dist(c, g)`, and exact `dist(a, b)` for any folder pair |
| **Main student** | The resolver plus its expected-distance estimate (§1) | The query's embedding only. It never sees the true folder. | Scores `p_j` over candidates, and `E(c) = Σ_j p_j · dist(c, j)`: its own estimate of how far its pick is from a truth it cannot see |
| **Key encoder** (optional, §5) | A helper network that generates folder keys from titles | Folder pairs where both folders are known, never query–truth pairs | Keys whose distances approximate `dist(a, b)`, so candidate-to-candidate distances are cheap without stored tables |

- **Exact distance to the truth exists only on the teacher's side, and
  only when the truth is known:** as the target of the expected-distance
  loss during training, and as the realized hop error for calibration and
  evaluation on held-out queries (§1, §6).
- **At query time the main student has only its estimate `E(c)`.** The
  `dist(c, j)` inside `E` is between *candidates*, not to the truth. It
  comes from the teacher's exact tables, or from the key encoder if tables
  are not stored.
- The key encoder's teacher is the same exact `dist`, applied to folder
  pairs. It learns geometry, not which folder a query belongs to.

**What each student learns.** The roles say what is available at
inference; the learning problem is declared separately:

- **Main student:**
  - *input:* a query embedding;
  - *output:* scores over candidate folders;
  - *label:* the true folder `g`, from the training data;
  - *cost of each possible mistake:* the exact kernel's `dist(j, g)` for
    every candidate `j`.

  The true folder is used only in the loss. It is never an input to the
  student.
- **Key encoder:**
  - *input:* a folder's title embedding (optionally plus its parent's key);
  - *output:* a key;
  - *target:* the exact `dist(a, b)` on sampled pairs of known folders.

## 1. The estimate

### Setup

The main student, a resolver, scores K candidate folders `j` for a query
(for example, cosine after a Procrustes rotation, or S1's logits). Turn the scores into
probabilities with a temperature `T`:

    p_j = exp(s_j / T) / Σ_k exp(s_k / T)

Distances come from the principal-parent folder tree, through the
teacher's exact tables (or the key encoder, §5). For two nodes `a`
and `b`:

    dist(a, b) = depth(a) + depth(b) − 2 · depth(LCA(a, b))

This is the number of edges on the tree path between them. Siblings are 2
apart, and a node and its parent are 1 apart.

### Expected distance of a pick

For any pick `c`:

    E(c) = Σ_j p_j · dist(c, j)

`E(c)` needs only the scores and the tree. **The true folder never
appears.** It estimates the number of hops by which the pick misses the
true folder, under the model's distribution. The distances are exact, but
the weights `p_j` are learned, so `E(c)` is an estimate, not an exact
quantity. It matches the realized hop error only if the model is
calibrated, and that has to be tested for the pick actually made, `ĉ`
(below), not assumed.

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

Calibration needs held-out queries where the true folder `g` is known.
The teacher supplies the realized `dist(ĉ, g)`. Training (below) and
calibration are the only places the truth is used. Fit `T` and `τ` on a
validation split, and check calibration on a separate held-out split that
nothing was fitted on.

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
  full width. The hypothesis is that `E` is a better trigger than the
  top-two margin: a small margin between two siblings is a cheap mistake
  (2 hops), while the same margin between two branches can be expensive.
  Test it rather than assume it: at the same escalation rate, compare the
  hop error and accuracy after escalation when triggered by `E` vs. by the
  margin.
- **Shortlist truncation:** the softmax covers only the K candidates
  scored, so `E` is computed over a renormalized subset. The direction of
  the bias depends on what was omitted. It often underestimates, when the
  shortlist drops distant branches that hold real mass. It can also
  overestimate, when it drops near folders (for example, siblings of the
  pick) and keeps far ones. Report shortlist recall next to calibration,
  and the realized hop error separately for queries whose true folder is
  inside and outside the shortlist. If it matters, add a "rest of the
  tree" term with its own fitted mass and mean distance.

### Training signal

When `g` is known (training data), the teacher supplies the exact
`dist(j, g)`, and the expected distance to the truth is a loss for the
main student:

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

**Training for cheaper mistakes is not calibration.** The expected-distance
loss rewards putting mass on folders near the truth. It does not, by itself,
make the scores reliable probabilities: minimizing expected cost is not a
proper scoring rule, so it can pull mass towards a low-cost compromise
rather than towards the true frequencies. Cross-entropy is proper. So:

- keep the cross-entropy-only arm as the baseline;
- treat calibration as a separate check, for every arm: compare predicted
  hops `E(ĉ)` with realized hops `dist(ĉ, g)` on held-out queries that were
  untouched by training and by fitting `T`, `λ` and `τ`.

## 2. Computing dist with exact tables

Every option reuses #4446's conventions: known IDs, NONE = 0, the ±2^24
exact range, and parity against a Prolog oracle. With K candidates there
are K(K−1)/2 pairs per query. They are independent, so they add width, not
depth.

| Option | Table | Reads per pair | Notes |
|---|---|---|---|
| All-pairs distance table | N² entries | 1 | N = 2000 is 4M entries, inside 2^24; N = 5000 is not. Simplest, but grows quickly with N. |
| Depth + LCA by lifting + interval test | depth, L jump tables, tin/tout | O(L), dependent | Lift `a` while `¬is_ancestor(x, b)`, largest jump first. Every piece exists in #4446 except the depth table and the loop. |
| Depth + chain table (padded or CSR) | depth, chain | O(log D) by binary search, after aligning the two chains by absolute depth | #4446 stores chains nearest-first (entry `i` is the `i`-th ancestor), so two chains share a suffix, not a prefix. Align them by absolute depth (the depth-`k` ancestor of `x` is entry `depth(x) − k`), then binary-search for the deepest `k` where they agree. |
| Euler tour + sparse-table RMQ | 2N Euler tour, first occurrence, ~2N log₂(2N) RMQ | constant (about 4) | The standard constant-depth LCA. It is not in #4446 yet. |

For the first experiment, use the all-pairs table, computed offline from
the Prolog specification. It is a single read, and parity is trivial to
check. Euler + RMQ is the depth-constant option for larger trees.

## 3. The distance is pluggable

Nothing above depends on the choice of distance. The estimate, the pick
rule, calibration, abstention and the loss all take a cost table `C(c, j)`
between candidates:

    E(c) = Σ_j p_j · C(c, j)        L(s) = Σ_j p_j · C(j, g)

The proposal treats `C` as an interface, not a decision. **Tree hops come
first**, because they have an exact Prolog specification and exact
constant-depth tables (§2). Other UnifyWeaver graph distances, such as
effective distance, are later candidates that can be compared on the same
experiment by swapping the table.

The interface asks only two things of a candidate metric:
- it can be evaluated between any two candidate folders, so it can be
  stored as a table offline if no kernel computes it;
- it has a Prolog specification to check that table against.

Being a true metric is not required for the decision rule or the loss.
Choosing between metrics is left to the experiment.

## 4. Does this give a full specification → compiled model → training chain?

There are two different readings of the chain. The expected-distance part
of this proposal gives the second. Section 5 sketches a route to the first.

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
| **Training:** expected-tree-distance loss | Missing; plausible | "Training signal" in §1. The gradient is closed form; the tree side is a constant table. |
| **Compiled initial state:** ancestor-sum keys (§5) | Missing; plausible as a structured init | The key matrix is built from the tree spec through the chain tables, then fine-tuned. The base vectors still need a source outside the logic. |
| **Spec → keys by a general rule:** counting spec (§5) | Spec written and checked on a small forest; the compile rule is missing but mechanical | `dist/3` stated as counts over a reflexive `anc/2`. Count-over-conjunction → matrix product turns it into row sums and one dot product over the 0/1 ancestor matrix, whose rows are the unit-weight keys. No compiler applies the rule today; it would be a hand lowering checked against the spec. |
| **Compressed keys from titles:** distilled key encoder (§5) | Missing; plausible | A small network maps title embeddings (optionally plus the parent's key) to 32–64-d keys, trained against exact tree distance. Fit is limited by Euclidean distortion; a hyperbolic key encoder is the fallback arm. |

**Verdict:**

- **Reading (B)** is within reach. It needs:
  - a Prolog `tree_dist/3` as the specification;
  - an exact distance table built from it, with parity checked;
  - a resolver trained with that table in its loss and decision rule.

  The one honest qualification: the "compile" step is hand lowering plus
  parity, or table materialization. No compiler takes the Prolog rules in
  and produces the circuit.
- **Reading (A)**, where compiled weights are fine-tuned, does not hold
  for the expected-distance part on its own. The part that is trained (the
  resolver) is not the part compiled from the specification (the tree
  kernel). The closest precedent, `mlp_cleanup.py`, is hand-built rather
  than compiled.

  Section 5 gives a route to (A): the resolver's initial keys are compiled
  from the tree specification and then fine-tuned.
  - **Unit-weight keys:** the counting specification is generated into the
    0/1 ancestor matrix by one general rule (count over a conjunction →
    matrix product), with no hand derivation.
  - **Useful keys:** with γ and embedding base vectors, these are a
    structured initialization rather than weights compiled entirely from
    logic, because the base vectors come from outside the specification.

So this is a good practical example of (B), and an honest one only if the
write-up says the compile step is by hand. With §5 it is also an example of
(A). The specification is readable Prolog, and the step to the unit-weight
keys is a general, mechanical rule, though no compiler applies it today.
The insight lies in choosing to write the counting form at all.

## 5. A route to reading (A): compiled initial keys

The idea: make the resolver's starting keys a function of the tree, read
through the same exact chain tables, and let training fine-tune them.

### Construction

Each folder `c` has a base vector `b(c)`. A node's key is a decaying sum
over its ancestor chain, the node itself included:

    key(v) = Σ_{i=0..depth(v)} γ^i · b(ancestor_at(v, i)),    0 < γ < 1

(Optionally normalize it.) Written as matrices, `K = A · B`. Row `v` of the
sparse matrix `A` has the value `γ^i` at column `ancestor_at(v, i)`.

The sparsity pattern of `A` is exactly #4446's CSR chain table: the
`csr_chain` entries of row `v` are its column indices, and the offset
within the row is `i`. So the exact kernel supplies the structure of a
linear layer, and `γ` supplies its initial values. Building `K` is one
sparse–dense product, which suits a GPU.

### Declarative specification the keys are generated from

"Minimum path length" says what is wanted, but it does not compile into
this model. One level lower, the same distance can be written as counts. In
plain Prolog, with `anc/2` reflexive (a node is its own ancestor):

```prolog
anc(A, A) :- node(A).
anc(A, X) :- parent(A, P), anc(P, X).

depth(A, D) :-                       % number of ancestors, minus one
    aggregate_all(count, anc(A, _), N),
    D is N - 1.
shared(A, B, C) :-                   % number of common ancestors
    aggregate_all(count, (anc(A, X), anc(B, X)), C).
dist(A, B, D) :-
    depth(A, DA), depth(B, DB), shared(A, B, C),
    D is DA + DB - 2 * (C - 1).
```

**Checks**, run on a two-tree forest with 10 nodes and NONE:
- `dist/3` matches the LCA formula on every ordered pair, NONE included.
- The LCA formula matches breadth-first shortest paths on every pair in the
  same tree.
- **NONE** has no ancestors, so its depth is −1 (the virtual super-root of
  the unit-weight case under "What it gives" below).
- **Different trees:** `C = 0`, so `dist = depth(A) + depth(B) + 2`, the
  path through that super-root.

**The mechanical step.** A count over a conjunction of two relations is a
product of their 0/1 matrices: joins become matrix products and counts
become sums. This is the idea behind TensorLog (Cohen, 2016) and tensorized
Datalog. Let `M` be the 0/1 ancestor matrix, `M[v, x] = 1` iff `anc(v, x)`.
Then:

    depth = M·1 − 1          shared(A, B) = (M Mᵀ)[A, B]
    dist(A, B) = depth(A) + depth(B) − 2·(M Mᵀ[A, B] − 1) = |M[A] − M[B]|²

So the whole specification reduces to row sums and one dot product over a
single 0/1 matrix.

- The rows of `M` are exactly the unit-weight keys (γ = 1, one-hot
  bases) under "What it gives" below: one general rule
  generates them from the specification, with no hand derivation.
- `M`'s sparsity pattern is the chain table (dense or CSR).
- `anc/2` itself is the reflexive–transitive closure of `parent/2`. For a
  forest that is `(I − P)⁻¹ = Σ_k P^k`, because `P` is nilpotent. That is
  also mechanical, and #4446 already builds it offline as the chain table.
- Every value is an integer, so the result fits exact-mode Circuit IR.

**What is not mechanical, today and in principle:**
- **No compiler applies the rule today.** `wam_circuit_target.pl` has no
  aggregates or arithmetic built-ins. The rule would be a hand lowering
  checked against this specification, as in #4446.
- **Choosing the counting form is the insight.** In a forest, the shortest
  path goes through the LCA, and the LCA's depth is the shared-ancestor
  count minus one. That is a theorem supplied by the user or a library. It
  is not derived from the minimum form, which does not compile this way.
- **DAGs break it.** With several common ancestors, the count no longer
  equals the shortest distance.

  Example: `d` has parents `b` and `c`, both children of `a`, and `e` is
  another child of `b`. The shortest path `d–b–e` is 2 hops, but the counts
  give 3 + 2 − 2·(2 − 1) = 3.

  A DAG needs a min-plus (tropical) product, which is not a dot product.
  For reachability-based counts, it also needs Boolean rather than counting
  closure, since `Σ P^k` counts paths.

### Specification and check

- **Specification (weighted keys):** for the unit-weight keys, the counting
  specification above is the specification. For γ < 1 and embedding bases,
  use a Prolog rule defining the key from the chain, for example
  `compiled_key(V, Gamma, Key)`. It collects `ancestor_at(V, I)`
  for `I = 0..depth(V)` and sums `Gamma^I · base(A)`. It is real-valued, so
  it is a float oracle, not exact-mode Circuit IR.
- **Check:**
  - the sparsity pattern of `A` must equal the chain table exactly, as
    integers;
  - every row of `K` must match `compiled_key/3` to a float tolerance (for
    example 1e-6 relative).

### What it gives

If the base vectors are orthonormal, the compiled keys reproduce tree
distance exactly:

    key(a) · key(b) = γ^dist(a,b) · (1 − γ^(2(depth(LCA)+1))) / (1 − γ²)

This was checked numerically on a small tree. Similarity therefore decays
geometrically with tree distance, with a factor that depends only on the
LCA's depth.

- **Siblings start close**, and the initial geometry already matches the
  distance used in the loss and pick rule (§1).
- With real, non-orthogonal base vectors, this holds only approximately,
  with cross terms between the base vectors.

**The exact unit-weight case (γ = 1, one-hot base vectors).** Let
`b(x) = e_x`, so `key(a)` is the 0/1 indicator of `a`'s ancestor chain,
`a` included. Then:

    key(a) · key(b)    = number of shared ancestors = depth(LCA) + 1
    |key(a) − key(b)|² = depth(a) + depth(b) − 2 · depth(LCA) = dist(a, b)

The second line follows from the first, since `|key(v)|² = depth(v) + 1`.
It is also the γ → 1 limit of the formula above. `key(a) − key(b)` is
nonzero exactly on the symmetric difference of the two chains, which is the
path between `a` and `b` with the LCA removed. So the squared key distance
*is* the hop count.

Edge cases, all checked numerically, on every pair of a two-tree forest
with NONE included:
- **Roots:** depth 0, so `|key(root)|² = 1`.
- **NONE:** its key is the zero vector. Treat it as a virtual super-root
  at depth −1: `|key(a)|² = depth(a) + 1` is then the hop count from `a`
  up to that super-root.
- **Different trees of the forest:** no shared ancestor, so the dot
  product is 0 and `|key(a) − key(b)|² = depth(a) + depth(b) + 2`. That is
  the path through the virtual super-root: the same formula with
  `depth(LCA) = −1`. If cross-tree pairs should count as infinitely far
  instead, test `key(a) · key(b) = 0` explicitly.

Limits:
- **Depth, not identity.** The dot product gives the LCA's depth, not
  which folder it is. Finding the ancestor itself still needs the lookup
  tables (lifting plus intervals, or Euler tour + RMQ).
- **Dimension.** One-hot keys need V dimensions, one per folder. With
  random unit base vectors in d dimensions, the identity holds only
  approximately, in the Johnson–Lindenstrauss sense. The error grows as d
  shrinks, and it scales with the length of the path rather than the depth,
  because only the path's vectors enter the difference.

  A quick check, not the experiment: a 2,000-node random forest, 3,000
  random pairs, mean distance 13.8 hops. Squared key distance against true
  hops:

  | d | correlation | median relative error | 90th-percentile relative error |
  |---:|---:|---:|---:|
  | 384 | 0.975 | 4.4% | 11% |
  | 64 | 0.84 | 12% | 28% |
  | 32 | 0.79 | 16% | 38% |

- **Weights.** γ < 1 favours deeper ancestors, so the key geometry then
  encodes the weighted form above (γ^dist with an LCA-depth factor), not
  plain hop count.

### What it doesn't give

- **The base vectors still need a source.** There are three choices:
  - *random orthonormal vectors:* fully compiled from the specification
    plus a seed, but carrying no meaning, so queries have nothing to align
    to except through training;
  - *folder title embeddings:* the structure is compiled and the meaning
    comes from the embedding model, much like S1's path feature;
  - *the folder-vector basis* from the dot-product-preserving fit.

  Only the first is weights compiled entirely from logic. The useful
  versions are a structured initialization: the logic supplies the shape,
  and the embeddings supply the content.
- **What gets fine-tuned decides whether the structure survives.**
  - Fine-tuning `K` directly lets it drift away from the tree.
  - Fine-tuning the factors (`γ`, or per-depth weights `w_i`, and/or
    `B`) keeps `A`'s sparsity, and so keeps the tree structure. That is the
    closer match to reading (A): compiled weights, fine-tuned.

  Report both.
- **It is not exact-mode Circuit IR.** The chain lookup is exact. The
  weighted sum and the scoring are real-valued, so they run in JAX or on
  the host, next to the circuit.

### Generating keys from titles: a distilled key encoder

The keys above are a table with one row per folder. An alternative is to
store a small network that *generates* a folder's key from its title, so
per-folder keys never need storing and a new folder gets a key from its
title alone. This is distillation: the key encoder is a second student,
with the teacher's exact distances as its target (see "Who knows what").
It is separate from the main student, the resolver.

- **Teacher:** the exact kernels, whose unit-weight geometry is above. The
  target for a pair
  is `dist(a, b)`, read from the exact kernels (§2: lifting plus intervals,
  or a distance table for small forests). The full V-dimensional key table
  is never materialized; only sampled pairs are.
- **Key encoder:** a small network `enc` from a folder's title embedding (for
  example 384-d) to a 32- or 64-d key. It is trained so squared key
  distances reproduce exact tree distance on sampled folder pairs:

      loss = mean over pairs of ( |enc(a) − enc(b)|² − dist(a, b) )² / (dist(a, b) + 1)

  The `+ 1` keeps same-folder pairs from dominating. Any relative error
  works; this is only an example. One hidden layer, 384 → 256 → 64, has
  about 115,000 weights.
- **Cost:** training on sampled pairs should take seconds to minutes on one
  GPU even for about 100,000 folders. Lookup costs one forward pass per
  folder, done once when the folder is added. Report fit time, per-folder
  encode time and stored bytes (weights only vs. a key table) separately.

**Titles don't fix a position.** Two folders called "Misc" in different
branches get the same title embedding, so a title-only encoder must give
them the same key, whatever their tree distance. The fix is to feed in the
parent's key too:

    key(v) = enc(title(v), key(parent(v)))

The keys are then computed top-down, one step per folder (batched by depth
level, so the sequential steps equal the forest's depth). A residual form,
`key(v) = key(parent(v)) + h(title(v), key(parent(v)))`, mirrors the
compiled construction itself (`key(v) = key(parent) + b(v)`), with a learned
base vector in place of `b(v)`. The cost is that encoding errors accumulate
down the chain, so report fidelity by depth.

**Fit, not speed, is the limit.** The exact unit-weight keys need one
dimension per folder. In a fixed low Euclidean dimension, the number of
points that fit at roughly uniform spacing grows polynomially with radius,
while a tree's node count grows exponentially with depth. So a large, bushy
tree cannot be embedded in 32 or 64 Euclidean dimensions without
distortion, whatever the training. The random-basis table above (64-d:
correlation 0.84, median relative error 12%) is the untrained baseline the
key encoder has to beat.

**Hyperbolic arm.** Hyperbolic space has the exponential volume growth that
trees need. Poincaré embeddings (Nickel & Kiela, *Poincaré Embeddings for
Learning Hierarchical Representations*, NeurIPS 2017) embed hierarchies in
few dimensions better than Euclidean embeddings. Sala, De Sa, Gu & Ré
(*Representation Tradeoffs for Hyperbolic Embeddings*, ICML 2018) give a
combinatorial construction that embeds a tree with arbitrarily low
distortion, even in two dimensions, at the price of numerical precision
that grows with the tree. Their bounds make that precision–dimension
tradeoff explicit, and it matters for FP32. If the 64-d Euclidean key
encoder stalls short of the tree distance, a hyperbolic key encoder is the
natural next arm. Note the target changes: hyperbolic distance itself, not its square,
approximates `dist`.

This does not replace the exact tables. Ancestry and node identity still
come from #4446's kernels. The encoder supplies only a compact,
title-derived distance geometry, used as keys or as their initialization.

## 6. Smallest experiment

Synthetic or public data only; no private bookmarks. It uses #4446's
forest generator and kernels unchanged.

### Order of work

This is a plan only; none of it is implemented.

1. **First: the exact count-to-dot example.** The next compiler milestone
   is narrow: lower the §5 count over two ancestor relations (`anc(A, X),
   anc(B, X)`) into an indicator dot product, *without* a dense all-pairs
   table or a dense `V × V` ancestor matrix. One way is to read the
   depth-`k` ancestor of `a` and of `b` from the chain table, for
   `k = 0 … D`. #4446 stores chains nearest-first, so the chains must be
   aligned by absolute depth: the depth-`k` ancestor of `x` is entry
   `depth(x) − k` (NONE when `k` exceeds a node's depth, which needs a
   guard), and count the equal, non-NONE pairs. In a tree, two chains
   agree from the root down to the LCA and never again, so the count is
   `C = depth(LCA) + 1`: the dot product `M[a] · M[b]` without storing
   `M`. That is `D + 1` independent read pairs and a sum. Check it against
   the Prolog spec on every pair, including NONE, roots and different
   trees. This alone shows the logic compiles; no training is needed.
2. **Second: the readable rule with fixed scores (§8).** No training. Keep
   the experts' scores fixed (for example S1's probabilities and the
   embedding similarities), and compare three decision rules at the same
   coverage:
   - S1 argmax;
   - least expected tree cost, `argmin E`;
   - the readable rule (allowed branch, rank by fit, tree cost breaks
     near-ties, abstain below `θ`).

   Report exact hits and realized hop error separately, on held-out
   queries, with `δ`, `θ` and the abstention threshold fitted on
   validation. Also report **gate recall**, measured *before* ranking: how
   often the recorded home folder survives the gate. That is what the
   hierarchy ruled out before the scorer had a chance, and the hard gate
   can never recover it. Report it separately for stated and inferred
   gates. Where it matters, compare the hard gate with the boost plus
   out-of-branch shortlist slots, the soft gate and widen-on-failure (§8).
   If secondary-parent links are available, add reachability through any
   parent as a separate arm, with its own gate recall and memory cost. Match coverage by tuning each rule's abstention threshold,
   so no rule wins just by answering fewer queries. This shows what the
   logic buys before training tunes anything.
3. **Third: the expected-distance experiment** below, with the main
   student trained against the teacher.
4. **Fourth, optional: the title-to-key student** (the key encoder, §5).
   It is a useful second experiment, but it is not needed to show that the
   logic compiles.

### The expected-distance experiment

1. **Specification:** `tree_dist/3` in Prolog over a seeded synthetic
   forest, plus its LCA helper. It is the oracle.
2. **Compile:** use the count-to-dot lowering from step 1 of the order
   of work. For small forests, an all-pairs table is a simpler alternative:
   materialize it from the oracle and lower `dist(a, b)` as one
   `index_read` at `a·(N+1) + b`, using existing ops. Check parity on every pair, including NONE and roots. Optionally,
   also lower LCA by lifting plus intervals, and compare depth and size,
   like the #4446 arms. This table is the pluggable `C` (§3). A later run
   can swap in another graph distance without changing the other steps.
3. **Data:**
   - Give each node a key embedding that inherits from its parent's, so
     the geometry follows the tree:

         key(v) = normalize(key(parent) + σ_depth · noise)

   - Each query is a fixed hidden rotation of its node's key, plus noise.
   - Split by query into train, validation and held-out sets. The key
     table holds every node.
4. **Train the main student, three arms, same data.** Each arm maps a
   query embedding to folder scores. The label is the true folder, and in
   arm (iii) the teacher's `dist(j, g)` gives the cost of each mistake. The
   true folder is never an input.
   - (i) Procrustes only (closed form);
   - (ii) Procrustes init + fine-tune with cross-entropy;
   - (iii) Procrustes init + fine-tune with `λ·CE + (1 − λ)·L`, with the
     teacher's exact `dist(j, g)` as the target.

   Keep the map orthogonal during fine-tuning (for example, polar or Cayley
   retraction), so the result stays a rotation. Fit `T` on validation.

   **Optional arm for reading (A):** repeat arm (iii) with compiled
   ancestor-sum keys (§5) against free keys (each node's own base vector,
   i.e. `γ = 0`). Everything else is the same: the same base vectors and the
   same training, Procrustes plus cross-entropy plus expected distance.
   Fit `γ` on the training split. Report:
   - top-1 accuracy;
   - expected distance and realized hop error;
   - convergence speed: steps to reach a fixed validation loss, and the
     validation curve.

   Run both fine-tuning variants: `K` directly, and the factors only.

   Also report how well squared key distances track exact tree distance at
   each dimension tested (for example 384, 64 and 32), before and after
   training. Use correlation and median and 90th-percentile relative error
   over held-out pairs. This shows whether training keeps or erodes the
   compiled geometry.

   Caveat: the synthetic keys in step 3 are themselves generated along the
   tree, so ancestor sums have a built-in advantage. To keep the arm fair,
   generate the data with a different, hidden decay than the compiled
   keys use, and report results across the mismatch. Then also run it on a
   public hierarchy whose embeddings were not generated from the tree.

   **Optional arm: key encoder from titles (§5).** Use a public hierarchy
   whose folders have titles, since synthetic keys have no titles. Hold out
   a set of folders entirely, not just pairs. Compare four ways of getting
   32- and 64-d keys:
   - random compressed keys (the random-basis baseline in §5);
   - an encoder from the title alone;
   - an encoder from the title plus the parent's key;
   - a hyperbolic key encoder, with the same inputs as the better of the two.

   Report distance fidelity (correlation, and median and 90th-percentile
   relative error) separately on held-out pairs of training folders and on
   pairs involving held-out folders. Also report fidelity by depth, the
   count of same-title folder pairs and their error, and the downstream hop
   error when the generated keys replace the key table in arm (iii). The
   key encoder is trained on folder pairs only; held-out queries and their
   true folders are used only for the main student's evaluation. Report
   fit, encode and storage costs separately.

5. **Decide:** argmax vs. `argmin E`, with leaf-only and internal picks
   reported separately. Add abstention at threshold `τ`.
6. **Report on held-out queries:**
   - top-1 accuracy;
   - mean and 90th-percentile hop error;
   - calibration of `E(ĉ)` against realized hops, for every arm including
     the cross-entropy baseline, on queries untouched by any fitting;
   - risk–coverage curves for abstention;
   - shortlist recall when K < N, and hop error split by whether the true
     folder was in the shortlist;
   - escalation triggered by `E` vs. by the top-two margin, at the same
     escalation rate;
   - costs: table build, distance reads per pair, and fit and fine-tune
     time, kept separate.

The question it answers: does a compiled exact distance improve where
mistakes land (hop error, calibration) at an acceptable top-1 cost,
compared with the same training without it?

**Pre-declare the controls:**
- arm (ii) vs. arm (iii) isolates the loss;
- argmax vs. `argmin E` on the same scores isolates the decision rule;
- a shuffled-tree control (the same distance values on permuted node IDs)
  checks that gains come from the real tree. For the optional arm, the
  same shuffle applies to the ancestor sums.

## 7. Memory: teacher and students on one GPU

The frozen teacher, the main student and, optionally, the key encoder fit
together on one GPU with
room to spare. Figures for about 100,000 folders, 4-byte entries:

- **Teacher (frozen, no gradients or optimizer state):**
  - binary lifting at L = 5: about 2 MB;
  - interval labels: about 0.8 MB.
  - An all-pairs distance table only suits small forests: 2,000 nodes is
    about 8 MB at int16. For large forests, compute distances on the fly
    for each query's m candidates: `B·m²` gathers per batch, or LCA by
    lifting plus intervals.
- **Main student:**
  - a 384 × 384 rotation: about 0.6 MB;
  - keys: about 26 MB at 64 dimensions, or 154 MB at 384.
  - Adam roughly quadruples whatever is trained: parameters, gradients,
    and two moment buffers. Frozen keys add nothing. Fine-tuning all keys
    at 384 dimensions (§5) comes to about 0.6 GB. Fine-tuning only the
    factors (`γ`, `w_i`) adds almost nothing.
- **Key encoder (§5), if used instead of a key table:** about 115,000
  weights, under 0.5 MB, and about 2 MB with Adam state. The teacher side
  is the same lifting and interval tables, read for sampled pairs. With the
  encoder, the stored key table (26 MB at 64 dimensions) is no longer
  needed.

So the total is tens of MB when the keys are frozen or reduced, and well
under 1 GB when full-width keys are trained. The teacher's per-step cost is
a handful of table reads inside the loss.

If the exact kernels get GPU lowerings, the teacher can run on the device
next to the students. Training then avoids a host round trip for every
batch.

## 8. Combining experts with fuzzy logic (idea, not a specification)

This section gives examples, not a design. It shows how logic comes back
into the inference model. Circuit IR started from logic, and the resolver
above is a set of numeric scorers. One way back is to treat each scorer as
an *expert* that answers a fuzzy predicate, and to combine the experts with
a small logic program.

**Experts as fuzzy predicates.** Each one scores a candidate folder `C`
for a query `Q` in `[0, 1]`:

- `near_tree(Q, C)` from the expected tree distance `E(C)` (§1), for
  example `exp(−E(C) / κ)`. The distances between candidate folders are
  exact, from the teacher's tables. But they are weighted by learned
  probabilities, so the score itself is an estimate, not exact.
- `near_embed(Q, C)` from embedding similarity, for example a fitted
  logistic of the cosine.
- `likely(Q, C)` from the softmax or a per-folder logistic model, such as
  S1.

**The combining rule is logic again:**

    good(Q, C)     :- near_tree(Q, C), likely(Q, C).
    plausible(Q, C) :- near_embed(Q, C).
    plausible(Q, C) :- likely(Q, C).

- **AND as a product (t-norm):** `good = near_tree · likely`. Taking logs
  turns it into a sum of log-scores, so a conjunction compiles to a
  weighted sum. That is what a gate or logistic layer already computes.
- **OR as max or noisy-or:** two clauses for `plausible` combine as
  `max(s₁, s₂)` or `1 − (1 − s₁)(1 − s₂)`. Both are cheap reductions on a
  GPU.
- **Weights as clause confidences:** give each expert a learned exponent,
  `Π_i s_i^(w_i)`, which is `Σ_i w_i · log s_i` in log space. Training then
  tunes the rule's strengths without changing its shape.
- **Exact and learned parts mix freely.** `near_tree` is built on exact
  compiled tree distances (though, as noted above, its score is an
  estimate), `likely` is learned, and the rule stays declarative and
  readable. The branch check below is the only fully exact part.

**A readable rule to start with.** The first rule should be readable
without knowing any of the models, and testable before any weights are
learned:

1. Only consider folders under an allowed branch.
2. Rank those by filing evidence.
3. If the top two are close, prefer the one with the lower expected tree
   cost.
4. If neither has enough evidence, abstain.

As a sketch in Prolog (the thresholds `δ` and `θ` are fitted on
validation):

    pick(Q, C) :-
        allowed_branch(Q, B),
        best_two_under(Q, B, C1, C2),          % ranked by fit(Q, ·)
        (   fit(Q, C1) < θ                     -> C = none
        ;   fit(Q, C1) - fit(Q, C2) < δ,
            exp_cost(Q, C2) < exp_cost(Q, C1)  -> C = C2
        ;   C = C1
        ).

Each part has its own job:
- **The branch check is exact.** It comes from the teacher's tables (see
  below), not from a score.
- **Embedding similarity and S1 are evidence about fit.** They answer
  "does this folder match the query?".
- **Expected tree cost answers a different question:** "if we're wrong,
  how bad is this pick?" It breaks near-ties and does not rank on its own.

**The branch check uses the same exact machinery as the distance.**
"`C` is under `B`" is the descendant test, with three exact forms:
- **Unit-weight ancestor keys (§5):** `key(C) · key(B) = depth(B) + 1`.
  The dot product is `depth(LCA(C, B)) + 1`, and `LCA(C, B)` can be no
  deeper than `B`, so equality holds exactly when `B` is an ancestor of
  `C`. This is the same dot product as the distance, compared with a
  number.
- **Chain table:** read `C`'s ancestor `depth(C) − depth(B)` hops up and
  compare it with `B`. That is one read, guarded by
  `depth(C) ≥ depth(B)`.
- **DFS interval labels:** `tin[B] ≤ tin[C] < tout[B]`. That is two
  comparisons.

All three are reflexive: `B` counts as under itself. Whether "under an
allowed branch" should include the branch folder itself is a product
choice. For the strict form, add `C ≠ B` (for intervals,
`tin[B] < tin[C]`). With the virtual super-root convention, NONE has
`depth = −1` and a zero key, so the key test puts every folder under it;
treat a NONE branch as "no restriction" or reject it explicitly.

**Which form to use.** For the filing rule's gate, use the interval test.
It is an exact Boolean gate, so the fuzzy scores never have to enforce the
hierarchy. The key test is useful when the keys are already at hand for the
distance. For "immediate child of `B`" rather than "anywhere under `B`", use
`parent(C) = B`.

**The gate is only as good as the tree it reads.** "Under physics" gives
the rule physics context. But with only principal parents, a folder that
belongs in physics whose principal parent is elsewhere is excluded
outright, and no amount of fit evidence can bring it back. The rule is
right on perfect data and can still fail on real data.

The distinction is between a fact and a judgment. "Under Physics in this
tree" is an exact fact. "Relevant to physics" is a judgment. A
principal-parent tree can answer the first perfectly and still miss a good
folder for the second.

**Who asks for the gate decides how hard it is:**
- **Stated:** the user explicitly says "only search Physics". Use the hard
  gate. The exclusion is what was asked for.
- **Inferred:** the model guesses Physics from the bookmark. Use the branch
  as a boost, not a gate, and keep a few of the best out-of-branch
  candidates in the shortlist, so a wrong guess can still be overruled.

Options for the inferred case and for weak trees, to be compared rather
than assumed:
- **Soft gate:** treat "under the branch" as a strong penalty instead of an
  exclusion, so very strong fit evidence can still win. This trades the
  gate's exactness for recall, and the penalty needs fitting.
- **Widen on failure:** if nothing under the branch clears the abstention
  threshold, retry over the whole tree before abstaining. The gate stays
  exact, and the fallback is explicit. But it fires only when the in-branch
  results look weak. It cannot catch the worst case, where the gated
  branch is wrong but holds a very convincing match, so widening never
  fires. Out-of-branch shortlist slots do catch that case.
- **Gate over the full parent graph:** "under physics" through *any*
  parent, not just the principal one. Interval labels only work on trees,
  so this needs a reachability set (a bitset per folder) or several
  intervals per folder, at more memory. The test is still exact, but over
  a DAG.

**Related work in the repo:**
- `docs/proposals/FUZZY_LOGIC_DSL.md` and `src/unifyweaver/fuzzy/` already
  define `f_and` (product) and `f_or` (noisy-or) over weighted terms.
- The mixture-of-experts reading in
  `docs/proposals/MULTI_HEAD_PROJECTION_THEORY.md` is the routing form of
  the same idea: there, a gate picks among experts. Here, a rule combines
  them. A product of experts written as a logic program, in other words.

**Caveats:**
- **Scale and calibration come first.** A fuzzy score in `[0, 1]` is not
  automatically a probability, and the product only means something if each
  expert's score is on a comparable footing. Raw cosines,
  softmax probabilities over a shortlist, and `exp(−E)` are not. Fit each
  mapping (`κ`, the logistic) on a validation split before combining, and
  check the combined score's calibration separately, as in §1.
- **Weights as factors vs. exponents.** `FUZZY_LOGIC_DSL.md`'s `f_and`
  multiplies each score by its weight (`w · t`). Inside a product, that is
  a constant factor, so it doesn't change which candidate ranks first. An
  exponent (`t^w`) does. A learned clause confidence should be the
  exponent form.
- **Experts are not independent.** S1 already uses embedding similarities
  as features, so multiplying `near_embed` by `likely` counts some evidence
  twice. Expected tree cost computed from S1's probabilities is not an
  independent vote at all. It is a different decision rule over the same
  evidence, which is why the readable rule above uses it only to break
  near-ties. Learned weights can partly correct double counting; noisy-or
  assumes independence outright.
- **Products are sums of logs, not of raw scores.** A conjunction with
  weights is `Σ_i w_i · log s_i`. Adding the raw scores is a different
  (and weaker) combination.
- **Zeros and gradients:** a zero score makes a product vanish (`log 0`),
  so clip at a small `ε`. `max` passes gradient only to the winner; noisy-or
  or a soft maximum is smoother for training.
- **Not exact mode.** The rule's shape is what Circuit IR's affine and gate
  ops express. But the scores are real-valued, so the rule runs in the
  smoothed JAX path or on the host, next to the circuit (§4), not in
  exact-mode Circuit IR.

## Out of scope

- Implementing or running any of the above.
- Changes to `category_ancestor/4`.
- Changes to s243a/auto-search-grammar#51.
- Private bookmark data.
- New CI jobs.
- Choosing between distance metrics; the distance is pluggable (§3).
