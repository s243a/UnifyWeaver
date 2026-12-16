"""The fixed kernel a generated re-ranker module calls: an exact tree solve.

(L(c) + diag(g)) V = q on a tree, one pass up and one pass down, level
by level, so it runs on an accelerator and differentiates. Nothing here
depends on the spec; reranker_gen.pl generates the parts that do.

    tree = Tree(parent)                       # parent[0] = -1, parents before children not required
    scores = rerank(module, tree, item_count, q, settings=None)
"""
import numpy as np


class Tree:
    """Index tables for a rooted tree given as a parent array (root: -1)."""

    def __init__(self, parent):
        parent = np.asarray(parent)
        n = len(parent)
        root = np.flatnonzero(parent < 0)
        assert len(root) == 1, "one root"
        depth = np.zeros(n, int)
        order = []
        children = [[] for _ in range(n)]
        for c, p in enumerate(parent):
            if p >= 0:
                children[p].append(c)
        frontier = [int(root[0])]
        while frontier:
            order.extend(frontier)
            nxt = []
            for f in frontier:
                for c in children[f]:
                    depth[c] = depth[f] + 1
                    nxt.append(c)
            frontier = nxt
        assert len(order) == n, "connected tree"
        self.n, self.parent, self.root = n, parent, int(root[0])
        self.child = np.flatnonzero(parent >= 0)
        self.degree = (np.bincount(parent[self.child], minlength=n) + (parent >= 0)).astype(float)
        self.mean_sq = float(np.mean(self.degree ** 2))
        self.levels = [np.flatnonzero(depth == d) for d in range(depth.max(), 0, -1)]   # deepest first


def network(module, tree, item_count, settings=None, xp=None):
    """Normalized conductances (per child, edge to its parent) and leaks (per folder)."""
    xp = xp or _xp(module)
    s = dict(module.SETTINGS, **(settings or {}))
    n = xp.asarray(tree.degree)
    k = xp.asarray(np.asarray(item_count, float))
    w = module.edge_weight(s, n[tree.child], n[tree.parent[tree.child]], tree.mean_sq)
    cond = w * (module.normalize_edge_mean(s) / w.mean())
    g = getattr(module, f"leak_weight_{module.LEAK}")(s, n, k)
    leak = g * (module.normalize_leak_mean(s) / g.mean())
    return s, cond, leak


def solve_jax(tree, cond, leak, q):
    """V with (L + diag(leak)) V = q. q: [B, F]. Differentiable in cond, leak and q."""
    import jax.numpy as jnp
    c = jnp.zeros(tree.n, q.dtype).at[tree.child].set(cond)              # edge to the parent
    incident = c.at[tree.parent[tree.child]].add(cond)
    a = jnp.broadcast_to(leak + incident, q.shape)
    b = q
    for lv in tree.levels:                                               # deepest first
        par = tree.parent[lv]
        a = a.at[:, par].add(-(c[lv] ** 2) / a[:, lv])
        b = b.at[:, par].add(c[lv] * b[:, lv] / a[:, lv])
    v = jnp.zeros_like(q).at[:, tree.root].set(b[:, tree.root] / a[:, tree.root])
    for lv in tree.levels[::-1]:                                         # shallowest first
        v = v.at[:, lv].set((b[:, lv] + c[lv] * v[:, tree.parent[lv]]) / a[:, lv])
    return v


def rerank(module, tree, item_count, q, settings=None):
    """Scores [B, F] for the generated JAX module."""
    import jax.numpy as jnp
    assert module.BACKEND == "jax", "only the JAX kernel is written; see the README"
    s, cond, leak = network(module, tree, item_count, settings, jnp)
    v = solve_jax(tree, cond, leak, jnp.asarray(q))
    score = getattr(module, f"readout_{module.READOUT}")(s, v, leak)
    if module.PRIOR:
        score = score * module.prior(s, jnp.asarray(tree.degree))
    return score


def _xp(module):
    if module.BACKEND == "jax":
        import jax.numpy as jnp
        return jnp
    import torch
    return torch
