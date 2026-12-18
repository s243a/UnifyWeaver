# Graph Distance Predicates: a Catalogue

**Status:** design note for review (dot). Nothing here changes code. Every
item is marked **exists** (on `main` unless a PR is named) or **proposed**.

Related:
[PTX methods addendum (#4499)](https://github.com/s243a/UnifyWeaver/pull/4499)
(`docs/proposals/PTX_PREDICATES_METHODS_ADDENDUM.md` on that branch),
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
| `tree_distance(A, B, D)` | hop distance through the LCA, single-parent tree only | **exists**. Reference: `anc_spec_*` in `wam_circuit_ancestry.pl` and the addendum's definition (#4499). Lowerings: `anc_lower(tree_dist(Cnt))` Circuit IR and JAX `integer_batch` (`resident_jax.py`) on `main`; PTX rows op (#4498) and bsearch (#4504) open |
| leaky potential | `(L(Cond) + diag(Leak)) V = Q`: spreads each item's weight over the nodes | **exists** as prototype rules: tree sweeps (single-parent trees) and `solve_leaky_cg` over `edge/2` (any graph). Not a pairwise distance |
| `laplace_distance(A, B, R)` | effective resistance between `A` and `B` | **proposed** as a predicate. The computation exists as a JAX prototype (`prototypes/tree_distance_potentials/jax_laplacian.py`, grounded solve) |
| leaky score, e.g. `leaky_score(S, X, V)` | voltage at `X` for unit current at `S` with leak `g > 0`: a similarity, neither resistance nor hops | **proposed** as a predicate, named apart from `laplace_distance`. CPU check in `check_leaky.py` |

### `laplace_distance/3` (proposed)

```prolog
% Effective resistance, every edge a resistor (unit, or edge/3's Cond).
%   R = (e_A - e_B)' L+ (e_A - e_B)
% Ground the root (v_root = 0), leak 0, solve L_g V = e_A - e_B,
% then R = V[A] - V[B].
laplace_distance(A, B, R) :-
    node(A), node(B),
    (   A == B -> R = 0
    ;   grounded_solve(dipole(A, B), V),
        R is V[A] - V[B]                 % pseudocode indexing
    ).
```

- **Agrees with `tree_distance` on a unit-edge tree.** There the grounded
  Green kernel is `G[a, b] = depth(LCA)`, so `G[a,a] + G[b,b] − 2·G[a,b]` is
  the LCA formula (TREE_DISTANCE_POTENTIALS.md). A tree is therefore a parity
  test for every lowering.
- **Differs on DAGs.** With a few extra parents resistance falls below the
  up-then-down distance for almost every pair. It is a different metric, not
  an approximation of `tree_distance`.
- **Lowerings (all proposed):**
  - *Tree:* the prototype's sweeps, with a grounded variant. With leak 0 a
    dipole gives `b_root = a_root = 0`, so the sweep must set `v_root = 0`
    instead of dividing.
  - *Graph:* conjugate gradients over `edge/2`, leak 0, root grounded so the
    system is positive definite. One right-hand-side column per pair.
  - *Many pairs:* random projection (Spielman–Srivastava): k batched solves
    once, then each pair is a short vector difference, error about `√(2/k)`.
    Checked in the JAX prototype; not a lowering.
- **Leak:** must be 0. With `g > 0` the answer is the leaky score, which is
  why that gets its own name.

## 3. `methods/2` facts per predicate (proposed)

Following the addendum's `methods/2` (#4499), one ordered list per predicate:

```prolog
methods(tree_distance/3,    [ancestor_rows(dense, _), ancestor_rows(sparse, _),
                             parent_walk(_), wam(_)]).          % per #4499
methods(laplace_distance/3, [tree_sweep(grounded),              % single-parent tree only
                             cg(grounded, [tol(1e-6)]),
                             projection([k(256)])]).            % approximate: opt in
methods(leaky_score/3,      [tree_sweep(leaky), cg(leaky, [])]).
```

An approximate method (projection) should only run when the caller allows
an error bound; the exact ones must agree with the reference.

## 4. What to reuse from the LCA case

- **A reference predicate.** Each predicate gets a plain Prolog definition
  that every lowering is tested against, as `tree_distance/3` is.
- **A check at load.** `valid_tree` for the tree predicates; a `valid_graph`
  (proposed) for `laplace_distance`: known endpoints, positive conductances,
  each component grounded once.
- **Bad-row codes.** An unknown ID comes back as `bad(1)` or `bad(2)`, never
  as a distance (#4498's codes).
- **Parity against the reference**, including rows with unknown IDs, and
  graphs that fail the load check and must be refused.

**Why the LCA algorithm does not extend to DAGs.** It counts shared ancestors
(`shared = M[A]·M[B]`), which equals `depth(LCA) + 1` only when each node has
one chain to the root. With several parents there are several common
ancestors; the exact up-then-down distance needs ancestor sets with up-hop
counts and a minimum over the shared ones, a min-plus product rather than a
dot product (EXPECTED_TREE_DISTANCE_PROPOSAL.md). That is a third predicate
(`dag_distance/3`, not proposed here), not `laplace_distance`.

## 5. Open questions for dot

1. Is `extra_parent/2` worth having, or should a DAG be just `edge/2` plus a
   chosen `parent/2`?
2. Ground at the root, or per connected component? A forest has no single root.
3. Should `laplace_distance/3` accept the projection method at all, given it
   is approximate, or should that be a separate `laplace_distance_approx/4`
   with the error bound as an argument?
4. Does the exact up-then-down DAG distance (`dag_distance/3`) belong in this
   catalogue now, or after a use case asks for it?
5. Where should the external-ID loader live: shared by both families, or per
   target as #4499 sketches?
