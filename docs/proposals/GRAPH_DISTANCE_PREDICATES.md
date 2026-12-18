# Graph Distance Predicates: a Catalogue

**Status:** design note for review (dot). Nothing here changes code. Every
item is marked **exists** (on `main` unless a PR is named) or **proposed**.

**Revision 2 (Dec 18):** folds in dot's first comments. `laplace_distance/3`
is renamed `resistance_distance/3`; the leaky readouts are split into
`leaky_potential/3` and `absorption_probability/3`; the DAG wording is
corrected (finite whenever the two nodes are connected with directions
ignored); root choice and the two ways to compute resistance are spelled out;
future edge-weighting ideas are recorded in §6.

**Revision 3 (Dec 18):** folds in dot's review of revision 2. The predicate
now checks that both nodes are in the same connected component and returns a
distinct `disconnected` result otherwise; §5 records dot's answers to the
open questions; the Green-kernel and unscored-shunt wording is clarified.

Related:
[PTX_PREDICATES_METHODS_ADDENDUM.md](PTX_PREDICATES_METHODS_ADDENDUM.md)
(#4499, merged),
[TREE_DISTANCE_POTENTIALS.md](TREE_DISTANCE_POTENTIALS.md),
[EXPECTED_TREE_DISTANCE_PROPOSAL.md](EXPECTED_TREE_DISTANCE_PROPOSAL.md),
[PTX_PREDICATES_PROPOSAL.md](PTX_PREDICATES_PROPOSAL.md).

## Why

The exact LCA work declares `tree_distance/3` and checks every lowering
against it. The tree-circuit prototype (`prototypes/embedding_student_sweep/prolog/`,
the subject of chapter 5 of the tree-circuits GPU book) has no distance
predicate: hop distances come in as data, and its solves compute potentials,
not distances between two nodes. Multi-parent folders and general graphs need
a declared distance too, and it can't be `tree_distance/3`. This note lists
the predicates, says which exist, and proposes the missing ones.

## 1. Data predicates

| Predicate | Meaning | Status |
|---|---|---|
| `folder/1` | a node; the axis order is the order the data lists them | **exists** (prototype `model_spec.pl`) |
| `parent/2` | `parent(C, P)`: the one main parent of `C`; together they form one tree | **exists** (prototype; `prepare_tree` takes the same thing as a parent array in #4498) |
| `edge/2` | every undirected edge, the tree's own edges included | **exists** (prototype; used only by the conjugate-gradient solve) |
| `edge/3` | `edge(U, V, Cond)`: a weighted edge | **proposed** (the prototype passes conductances as an array, not as facts) |
| `extra_parent/2` | a second or later parent, kept apart from `parent/2` so the tree stays a tree | **proposed** (today extra parents only appear as `edge/2` facts, and in the prototype's Prolog checks they are random pairs) |
| external-ID loader | maps sparse IDs (such as Pearltrees int64 IDs) to dense, topologically numbered rows `1..N` and keeps the reverse map on the host | **proposed** (addendum §3.2) |

Loading checks today: the prototype refuses a second `parent/2` fact only
indirectly (wrong edge count, or a second root). The addendum's
`valid_tree` refuses it by name (#4499). `prepare_tree` refuses a forest,
a cycle, or a parent not numbered before its child (#4498).

## 2. Distance and potential predicates

| Predicate | Computes | Status |
|---|---|---|
| `tree_distance(A, B, D)` | hop distance through the LCA, single-parent tree only | **exists**. Reference: `anc_spec_*` in `wam_circuit_ancestry.pl` and the addendum's definition (#4499). Lowerings: `anc_lower(tree_dist(Cnt))` Circuit IR and JAX `integer_batch` (`resident_jax.py`) on `main`; PTX rows op (#4498) and bsearch (#4504), both merged |
| leaky solve | `(L(Cond) + diag(Leak)) V = Q`: spreads each item's weight over the nodes | **exists** as prototype rules: tree sweeps (single-parent trees) and `solve_leaky_cg` over `edge/2` (any graph). Not a pairwise distance |
| `resistance_distance(A, B, R)` | effective resistance between `A` and `B`; a true metric | **proposed** as a predicate. The computation exists as a JAX prototype (`prototypes/tree_distance_potentials/jax_laplacian.py`, grounded solve) |
| `leaky_potential(S, X, V)` | voltage `V` at `X` for unit current injected at `S`, leak `g > 0` | **proposed** as a predicate. CPU check in `check_leaky.py` |
| `absorption_probability(S, F, P)` | current leaked at folder `F`, `P = g·V[F]`: the share of the unit current from `S` absorbed at `F`. This is the re-ranker's readout | **proposed** as a predicate. Kept apart from `resistance_distance/3`: it is a similarity, not a distance |

The size prior (`n^0.25` in the sweep results) is a separate ranking step
applied after `absorption_probability/3`, not part of it.

If some shunts are unscored (current leaks at nodes that are not candidate
folders), their share is kept as loss: the scored `P` values then sum to less
than 1. Renormalising the folder scores instead gives probabilities
*conditional on landing* in a scored folder, which is a different quantity
and should be named as such where it is used.

### `resistance_distance/3` (proposed)

```prolog
% Effective resistance, every edge a resistor (unit, or edge/3's Cond).
%   R = (e_A - e_B)' L+ (e_A - e_B)
% A and B must be in the same connected component (directions ignored);
% otherwise the answer is the distinct result `disconnected`.
% Ground any one node G of that component (v_G = 0), leak 0,
% solve L_g V = e_A - e_B, then R = V[A] - V[B].
resistance_distance(A, B, R) :-
    node(A), node(B),
    component(A, CA), component(B, CB),  % component IDs, computed at load
    (   A == B  -> R = 0
    ;   CA \== CB -> R = disconnected
    ;   grounded_solve(CA, dipole(A, B), V),
        R is V[A] - V[B]                 % pseudocode indexing
    ).
```

- **Check the component before solving or projecting.** Each component is
  grounded separately, so a pair split across two components has no common
  reference: a solve would return a meaningless finite number. Two
  disconnected unit edges, each grounded at one end, give `R = 2` for a pair
  across them, where the true resistance is infinite. Every method, the
  projection included, compares component IDs first. The result for such a
  pair is `disconnected`: not `bad` (which means an unknown ID, #4498's
  codes) and not a large finite distance.

- **A true metric.** Effective resistance is non-negative, zero only for
  `A = B`, symmetric, and obeys the triangle inequality, for any positive
  conductances.

- **Agrees with `tree_distance` on a unit-edge tree.** Grounded at the
  hierarchy root, the Green kernel is `G[a, b] = depth(LCA)`, so
  `G[a,a] + G[b,b] − 2·G[a,b]` is the LCA formula
  (TREE_DISTANCE_POTENTIALS.md). Grounding elsewhere changes the kernel's
  values but not the resulting `R`. A tree is therefore a parity test for
  every lowering.
- **Differs on DAGs.** With a few extra parents resistance falls below the
  up-then-down distance for almost every pair. It is a different metric, not
  an approximation of `tree_distance`.
- **Finite whenever the nodes are connected, directions ignored.** Edges are
  resistors, so parent direction plays no part: two siblings are joined
  through their parent, and any two nodes joined by some chain of edges have
  finite resistance. No shared descendant or shared root is needed. `R` is
  infinite only between parts of the graph that no edge joins, and the
  predicate reports those pairs as `disconnected`.
- **Grounding sets the reference, not the distance.** Grounding one arbitrary
  node of a connected component makes the system solvable; which node is
  grounded does not change any `R`. The root is a convenient choice on a tree.
- **Several roots (DAGs and forests).** The default is to ground any one node
  of each connected component and leave the roots as they are. Shorting all
  roots together, or joining them to a virtual super-root by edges, adds
  conductance the data does not have, so those are different models, not
  other ways to compute the same `R`. They can be offered as options with
  their own names.
- **Two ways to compute it.**
  - *Voltage source:* hold `V_A = 1`, `V_B = 0`, solve Laplace's equation for
    the other nodes, measure the current `I` leaving `A`; `R = 1/I`. `B` is the
    reference, so no other ground is needed. One solve per pair.
  - *Current source:* inject `+1` at `A` and `−1` at `B`, ground one node,
    solve `L_g V = e_A − e_B`; `R = V[A] − V[B]`. `L_g` does not depend on the
    pair, so one factorisation (or one preconditioner) serves many pairs. This
    is the form that suits batching and random projection.
- **Lowerings (all proposed):**
  - *Tree:* the prototype's sweeps, with a grounded variant. With leak 0 a
    dipole gives `b_root = a_root = 0`, so the sweep must set `v_root = 0`
    instead of dividing.
  - *Graph:* conjugate gradients over `edge/2`, leak 0, one node per
    component grounded so the system is positive definite (current-source
    form). One right-hand-side column per pair.
  - *Many pairs:* random projection (Spielman–Srivastava): k batched solves
    once, then each pair is a short vector difference. `√(2/k)` describes
    the typical relative spread of the estimate, not a guaranteed error
    bound. The estimate is the *squared* distance between the projected
    vectors. Checked on CPU with unit-weight edges, not in the grounded JAX
    prototype; not a lowering. Approximate, so opt-in only.
- **Leak:** must be 0. With `g > 0` the solve gives `leaky_potential/3`, and
  `g·V` gives `absorption_probability/3`; neither is a resistance, which is
  why each has its own name.

## 3. `methods/2` facts per predicate (proposed)

Following the addendum's `methods/2` (#4499), one ordered list per predicate:

```prolog
methods(tree_distance/3,    [ancestor_rows(dense, _), ancestor_rows(sparse, _),
                             parent_walk(_), wam(_)]).          % per #4499
methods(resistance_distance/3,    [tree_sweep(grounded),        % single-parent tree only
                                   cg(grounded, [tol(1e-6)]),
                                   projection([k(256)])]).      % approximate: opt in
methods(leaky_potential/3,        [tree_sweep(leaky), cg(leaky, [])]).
methods(absorption_probability/3, [tree_sweep(leaky), cg(leaky, [])]).
```

An approximate method (projection) runs only when the caller opts in
explicitly; it is never chosen by default and never presented as exact. The
exact methods must agree with the reference. Every method applies the
component check first.

## 4. What to reuse from the LCA case

- **A reference predicate.** Each predicate gets a plain Prolog definition
  that every lowering is tested against, as `tree_distance/3` is.
- **A check at load.** `valid_tree` for the tree predicates; a `valid_graph`
  (proposed) for `resistance_distance`: known endpoints, positive conductances,
  a component ID per node, each component grounded once.
- **Bad-row codes.** An unknown ID comes back as `bad(1)` or `bad(2)`, never
  as a distance (#4498's codes). A pair in two components comes back as
  `disconnected`, a separate code.
- **Parity against the reference**, including rows with unknown IDs, pairs
  across components, and graphs that fail the load check and must be
  refused.

**Why the LCA algorithm does not extend to DAGs.** It counts shared ancestors
(`shared = M[A]·M[B]`), which equals `depth(LCA) + 1` only when each node has
one chain to the root. With several parents there are several common
ancestors; the exact up-then-down distance needs ancestor sets with up-hop
counts and a minimum over the shared ones, a min-plus product rather than a
dot product (EXPECTED_TREE_DISTANCE_PROPOSAL.md). That is a third predicate
(`dag_distance/3`, not proposed here), not `resistance_distance`.

## 5. Open questions, with dot's answers (Dec 18)

1. *Is `extra_parent/2` worth having, or should a DAG be just `edge/2` plus a
   chosen `parent/2`?* Keep directed parent links as metadata where they are
   useful, but resistance uses undirected conductances only.
2. *What should a pair in two unjoined parts return?* A distinct
   `disconnected` result (see §2). Ground one arbitrary node per component.
3. *Should `resistance_distance/3` accept the projection method?* Yes, as an
   explicitly approximate, opt-in method; `√(2/k)` describes spread, not a
   guaranteed error.
4. *Does the exact up-then-down DAG distance (`dag_distance/3`) belong here
   now?* No: defer the directed DAG distance API until a use case asks for it.
5. *Where should the external-ID loader live?* Share the ID mapping across
   both families; keep tree-specific row ordering in each backend.

## 6. Future ideas (not proposed yet)

- **Weight extra-parent edges.** Give `extra_parent/2` edges their own
  conductance (through `edge/3`), so a second parent can count for less than
  the main one.
- **Penalise duplicate parents only when they are semantically close.** Two
  parents that mean nearly the same thing (for example, high embedding
  similarity between the two parent folders) add a near-duplicate route and
  could have their edges down-weighted; parents that mean different things
  keep full weight.
- Any positive edge weights keep `resistance_distance/3` a metric, so both
  ideas change the distances without losing the metric properties.
