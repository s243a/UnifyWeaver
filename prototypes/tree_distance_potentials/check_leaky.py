# SPDX-License-Identifier: MIT OR Apache-2.0
"""Single-input leaky solves as a ranking signal, on CPU.

Add a leak conductance g from every node to ground and solve
(L + g I) v = e_s once per source s. The voltage row v is a similarity to s.
It is neither effective resistance nor hop distance. This script measures
how well it ranks nodes against the exact common-ancestor distance d_ud, and
how many conjugate-gradient iterations it needs compared with the grounded
Laplacian (no leak, root at potential 0).

Ranking, per source s (30 sampled sources per graph):
  spearman   rank correlation of -v with d_ud over all other nodes, from an
             exact dense solve and from batched Jacobi PCG at tolerance 1e-6
             (about what float32 on a GPU allows);
  hit@k      over 128 sampled candidates: the share of the k candidates with
             the highest v whose d_ud is at most the true k-th smallest d_ud
             (ties count as hits).
Baselines on the same sources and candidates: random order (expected hit@k)
and ranking by exact effective resistance R.

A second table runs the same solves in float32 at small g, as given and
deflated (right-hand side e_s - 1/N, which drops the exact 1/(gN) mean),
against the float64 ranking. The script also asserts that L + gI is the
Laplacian of the graph plus one ground node wired to every node, with that
node grounded.

    python3 prototypes/tree_distance_potentials/check_leaky.py
"""
import numpy as np
import scipy.sparse as sp

from check_projection import batched_pcg
from check_resistance import (common_ancestor_distance, grounded_green, laplacian,
                              random_dag, random_tree, resistance, spearman)

SOURCES, CANDIDATES, KS, TOL = 30, 128, (1, 5, 10), 1e-6


def rank_scores(score, D, sources, cand_sets):
    """score[s, x]: higher means closer. Mean Spearman and hit@k over sources."""
    rhos, hits = [], {k: [] for k in KS}
    for s, cands in zip(sources, cand_sets):
        others = np.arange(D.shape[0]) != s
        rhos.append(spearman(-score[s, others], D[s, others]))
        d, sc = D[s, cands], score[s, cands]
        order = np.argsort(-sc, kind="stable")
        dsorted = np.sort(d)
        for k in KS:
            hits[k].append(np.mean(d[order[:k]] <= dsorted[k - 1]))
    return float(np.mean(rhos)), {k: float(np.mean(v)) for k, v in hits.items()}


def random_hits(D, sources, cand_sets):
    out = {}
    for k in KS:
        vals = []
        for s, cands in zip(sources, cand_sets):
            d = D[s, cands]
            vals.append(np.mean(d <= np.sort(d)[k - 1]))
        out[k] = float(np.mean(vals))
    return out


def ground_node_identity(L, g):
    """L + gI == Laplacian of graph + one ground node wired to every node
    through conductance g, after grounding that node (dropping its row)."""
    n = len(L)
    aug = np.zeros((n + 1, n + 1))
    aug[:n, :n] = L
    aug[:n, n] = aug[n, :n] = -g
    aug[np.arange(n), np.arange(n)] += g
    aug[n, n] = g * n
    assert np.allclose(aug[:n, :n], L + g * np.eye(n))
    # One wire only, from the root, with huge conductance: grounding the root.
    wire = L.copy()
    wire[0, 0] += 1e9
    G = grounded_green(L)
    assert np.abs(np.linalg.inv(wire) - G).max() < 1e-6


def precision_table(rng):
    n = 300
    print("\n| Graph | g | mean voltage | 1/(gN) | float64 Spearman | float32 Spearman "
          "| float32 iterations | float32 deflated Spearman | deflated iterations |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, parents in [("random tree", random_tree(n, rng, "random")),
                          ("DAG, 10% two parents", random_dag(n, rng, 2, 0.1))]:
        L = laplacian(n, parents)
        D = common_ancestor_distance(n, parents)
        sources = rng.choice(n, size=SOURCES, replace=False)
        E = np.zeros((n, SOURCES))
        E[sources, np.arange(SOURCES)] = 1.0
        others = [np.arange(n) != s for s in sources]

        def rho(V):
            return np.mean([spearman(-V[o, j].astype(np.float64), D[s, o])
                            for j, (s, o) in enumerate(zip(sources, others))])

        for g in (1e-3, 1e-4, 1e-5, 1e-6):
            A = L + g * np.eye(n)
            V64 = np.linalg.solve(A, E)
            A32 = sp.csr_matrix(A.astype(np.float32))
            V32, it32 = batched_pcg(A32, E.astype(np.float32), tol=TOL)
            W32, itd = batched_pcg(A32, (E - 1.0 / n).astype(np.float32), tol=TOL)
            print(f"| {name} | {g:g} | {V64.mean():.4g} | {1 / (g * n):.4g} | {rho(V64):.3f} | "
                  f"{rho(V32):.3f} | {it32} | {rho(W32):.3f} | {itd} |")


def main():
    rng = np.random.default_rng(4472)
    n = 300
    graphs = [
        ("random tree", random_tree(n, rng, "random")),
        ("path (deep chain)", random_tree(n, rng, "path")),
        ("DAG, 10% two parents", random_dag(n, rng, 2, 0.1)),
        ("DAG, all 1-3 parents", random_dag(n, rng, 3, 1.0)),
    ]
    header = ("| Graph | Method | CG iterations (tol 1e-6) | Spearman, exact solve "
              "| Spearman, CG | hit@1 | hit@5 | hit@10 |")
    print(header)
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, parents in graphs:
        L = laplacian(n, parents)
        for g in (1e-3, 1.0):
            ground_node_identity(L, g)
        D = common_ancestor_distance(n, parents)
        sources = rng.choice(n, size=SOURCES, replace=False)
        cand_sets = [rng.choice(np.flatnonzero(np.arange(n) != s), size=CANDIDATES,
                                replace=False) for s in sources]
        E = np.zeros((n, SOURCES))
        E[sources, np.arange(SOURCES)] = 1.0

        rnd = random_hits(D, sources, cand_sets)
        print(f"| {name} | random order | — | — | — | {rnd[1]:.2f} | {rnd[5]:.2f} | {rnd[10]:.2f} |")

        R = np.round(resistance(L), 9)  # drop float noise that would break ties
        rho, hit = rank_scores(-R, D, sources, cand_sets)
        print(f"| {name} | resistance R (exact) | — | {rho:.3f} | — | "
              f"{hit[1]:.2f} | {hit[5]:.2f} | {hit[10]:.2f} |")

        # Grounded Laplacian, unit current in at each source, root at 0 V.
        Lg = sp.csr_matrix(L[1:, 1:])
        keep = sources != 0
        _, it0 = batched_pcg(Lg, E[1:, keep], tol=TOL)
        print(f"| {name} | grounded Laplacian (no leak) | {it0} | — | — | — | — | — |")

        for g in (1e-3, 1e-2, 1e-1, 1.0):
            A = L + g * np.eye(n)
            V_exact = np.linalg.solve(A, E)
            V_cg, it = batched_pcg(sp.csr_matrix(A), E, tol=TOL)
            S_exact = np.zeros((n, n))
            S_cg = np.zeros((n, n))
            S_exact[sources] = V_exact.T
            S_cg[sources] = V_cg.T
            rho_e, hit = rank_scores(S_exact, D, sources, cand_sets)
            rho_c, _ = rank_scores(S_cg, D, sources, cand_sets)
            print(f"| {name} | leaky, g = {g:g} | {it} | {rho_e:.3f} | {rho_c:.3f} | "
                  f"{hit[1]:.2f} | {hit[5]:.2f} | {hit[10]:.2f} |")
    precision_table(np.random.default_rng(4473))


if __name__ == "__main__":
    main()
