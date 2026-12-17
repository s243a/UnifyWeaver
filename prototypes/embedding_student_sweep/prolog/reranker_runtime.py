"""The fixed kernels a generated re-ranker module calls.

Nothing here depends on the spec; reranker_gen.pl generates the parts
that do (the edge, leak, readout and prior expressions, the parameter
table, the choice of pieces).

Kernels, each for JAX and for PyTorch unless noted:
  solve_tree   (L(c) + diag(g)) V = q on a tree: one pass up, one down,
               level by level. Exact. Differentiable.
  hop          sum over x of w(x) r^hops(x, f) on a tree: two passes.
  solve_cg     the same system on any graph, by conjugate gradients on
               the edge list. JAX only. Differentiable by the implicit
               rule (the gradient is another solve, not an unrolled loop).

    graph = Graph(parent)                       # a tree
    graph = Graph(parent, extra_edges)          # not a tree: solve_cg
    z = logits(module, graph, item_count, q)    # rank by z
    value = loss(module, graph, item_count, q, target, params)
    params = fit(module, graph, item_count, q, target, steps=50)   # JAX
"""
import numpy as np

EPS = 1e-30


class Graph:
    """Index tables for a rooted tree (parent[root] = -1) plus optional extra edges."""

    def __init__(self, parent, extra_edges=None):
        parent = np.asarray(parent)
        n = len(parent)
        root = np.flatnonzero(parent < 0)
        assert len(root) == 1, "one root"
        children = [[] for _ in range(n)]
        for c, p in enumerate(parent):
            if p >= 0:
                children[p].append(c)
        depth = np.zeros(n, int)
        frontier, seen = [int(root[0])], 0
        while frontier:
            seen += len(frontier)
            nxt = []
            for f in frontier:
                for c in children[f]:
                    depth[c] = depth[f] + 1
                    nxt.append(c)
            frontier = nxt
        assert seen == n, "connected tree"
        self.n, self.parent, self.root = n, parent, int(root[0])
        self.child = np.flatnonzero(parent >= 0)
        extra = np.asarray(extra_edges if extra_edges is not None else np.zeros((0, 2), int)).reshape(-1, 2)
        self.is_tree = len(extra) == 0
        # every edge once: tree edges (child, parent) first, then the extra ones
        self.edge_u = np.concatenate([self.child, extra[:, 0]]).astype(int)
        self.edge_v = np.concatenate([parent[self.child], extra[:, 1]]).astype(int)
        self.degree = (np.bincount(self.edge_u, minlength=n)
                       + np.bincount(self.edge_v, minlength=n)).astype(float)
        self.mean_sq = float(np.mean(self.degree ** 2))
        self.levels = [np.flatnonzero(depth == d) for d in range(depth.max(), 0, -1)]   # deepest first


Tree = Graph     # the first slice's name


# ---------------------------------------------------------------------------
# Kernels: JAX
# ---------------------------------------------------------------------------

def solve_tree_jax(graph, cond, leak, q):
    import jax.numpy as jnp
    c = jnp.zeros(graph.n, q.dtype).at[graph.child].set(cond)            # edge to the parent
    incident = c.at[graph.parent[graph.child]].add(cond)
    a = jnp.broadcast_to(leak + incident, q.shape)
    b = q
    for lv in graph.levels:                                              # deepest first
        par = graph.parent[lv]
        a = a.at[:, par].add(-(c[lv] ** 2) / a[:, lv])
        b = b.at[:, par].add(c[lv] * b[:, lv] / a[:, lv])
    v = jnp.zeros_like(q).at[:, graph.root].set(b[:, graph.root] / a[:, graph.root])
    for lv in graph.levels[::-1]:                                        # shallowest first
        v = v.at[:, lv].set((b[:, lv] + c[lv] * v[:, graph.parent[lv]]) / a[:, lv])
    return v


def hop_jax(graph, w, r):
    import jax.numpy as jnp
    down = w
    for lv in graph.levels:
        down = down.at[:, graph.parent[lv]].add(r * down[:, lv])
    total = down
    for lv in graph.levels[::-1]:
        total = total.at[:, lv].set(down[:, lv] + r * (total[:, graph.parent[lv]] - r * down[:, lv]))
    return total


def solve_cg_jax(graph, cond, leak, q, tol=1e-12, maxiter=5000):
    """Any graph. Jacobi-preconditioned conjugate gradients on the edge list."""
    import jax
    import jax.numpy as jnp
    u, v = jnp.asarray(graph.edge_u), jnp.asarray(graph.edge_v)
    diag = leak + jnp.zeros(graph.n, q.dtype).at[u].add(cond).at[v].add(cond)

    def matvec(x):                                                       # [B, F]
        d = cond * (x[:, u] - x[:, v])
        return leak * x + jnp.zeros_like(x).at[:, u].add(d).at[:, v].add(-d)

    def solve(mv, b):
        return jax.scipy.sparse.linalg.cg(mv, b, tol=tol, atol=0.0, maxiter=maxiter,
                                          M=lambda x: x / diag)[0]
    # custom_linear_solve: the gradient is one more solve with the same (symmetric) operator
    return jax.lax.custom_linear_solve(matvec, q, solve, symmetric=True)


# ---------------------------------------------------------------------------
# Kernels: PyTorch
# ---------------------------------------------------------------------------

def _t(x, like):
    import torch
    return torch.as_tensor(x, device=like.device)


def solve_tree_torch(graph, cond, leak, q):
    import torch
    child, par_c = _t(graph.child, q), _t(graph.parent[graph.child], q)
    c = torch.zeros(graph.n, dtype=q.dtype, device=q.device).index_copy(0, child, cond)
    incident = c.index_add(0, par_c, cond)
    a = (leak + incident).expand(q.shape)
    b = q
    for lv in graph.levels:
        lvt, par = _t(lv, q), _t(graph.parent[lv], q)
        al = a[:, lvt]
        a = a.index_add(1, par, -(c[lvt] ** 2) / al)
        b = b.index_add(1, par, c[lvt] * b[:, lvt] / al)
    root = _t([graph.root], q)
    v = torch.zeros_like(q).index_copy(1, root, b[:, root] / a[:, root])
    for lv in graph.levels[::-1]:
        lvt, par = _t(lv, q), _t(graph.parent[lv], q)
        v = v.index_copy(1, lvt, (b[:, lvt] + c[lvt] * v[:, par]) / a[:, lvt])
    return v


def hop_torch(graph, w, r):
    down = w
    for lv in graph.levels:
        lvt, par = _t(lv, w), _t(graph.parent[lv], w)
        down = down.index_add(1, par, r * down[:, lvt])
    total = down
    for lv in graph.levels[::-1]:
        lvt, par = _t(lv, w), _t(graph.parent[lv], w)
        total = total.index_copy(1, lvt, down[:, lvt] + r * (total[:, par] - r * down[:, lvt]))
    return total


# ---------------------------------------------------------------------------
# The pieces put together
# ---------------------------------------------------------------------------

def _xp(module):
    if module.BACKEND == "jax":
        import jax.numpy as jnp
        return jnp
    import torch
    return torch


def init_params(module, dtype=None):
    xp = _xp(module)
    return {n: xp.asarray(v, dtype=dtype) if module.BACKEND == "jax" else xp.tensor(v, dtype=dtype)
            for n, v, _ in module.PARAMS}


def _values(module, params):
    s = dict(module.SETTINGS)
    s.update(init_params(module) if params is None else params)
    return s


def network(module, graph, item_count, params=None, like=None):
    """Normalized conductances (per edge, tree edges first) and leaks (per folder)."""
    xp = _xp(module)
    s = _values(module, params)
    conv = (lambda x: xp.asarray(np.asarray(x, float))) if module.BACKEND == "jax" else \
        (lambda x: xp.as_tensor(np.asarray(x, float), dtype=like.dtype, device=like.device))
    n, k = conv(graph.degree), conv(item_count)
    w = module.edge_weight(s, n[graph.edge_u], n[graph.edge_v], graph.mean_sq)
    cond = w * (module.normalize_edge_mean(s) / w.mean())
    g = getattr(module, f"leak_weight_{module.LEAK}")(s, n, k)
    leak = g * (module.normalize_leak_mean(s) / g.mean())
    return s, cond, leak, n


def _laplace(module, graph, s, cond, leak, n, q, solver):
    if module.BACKEND == "jax":
        v = solve_tree_jax(graph, cond, leak, q) if solver == "tree" else solve_cg_jax(graph, cond, leak, q)
    else:
        assert solver == "tree", "the conjugate-gradient kernel is written for JAX only"
        v = solve_tree_torch(graph, cond, leak, q)
    score = getattr(module, f"readout_{module.READOUT}")(s, v, leak)
    return score * module.prior(s, n) if module.PRIOR else score


def _hop(module, graph, q):
    assert graph.is_tree, "the hop kernel is defined on a tree"
    xp = _xp(module)
    r = float(np.exp(-1.0 / module.HOP_TEMPERATURE))
    kernel = hop_jax if module.BACKEND == "jax" else hop_torch
    z = kernel(graph, xp.ones_like(q[:1]), r)
    return kernel(graph, q / z, r)


def logits(module, graph, item_count, q, params=None, solver=None):
    """[B, F] logits; rank folders by them. q: [B, F] scores that sum to 1."""
    xp = _xp(module)
    q = xp.asarray(q) if module.BACKEND == "jax" else q
    solver = solver or ("tree" if graph.is_tree else "cg")
    s, cond, leak, n = network(module, graph, item_count, params, like=q)
    log = lambda x: xp.log(xp.maximum(x, EPS)) if module.BACKEND == "jax" else xp.log(xp.clamp(x, min=EPS))
    if module.COMBINE == "laplace":
        return log(_laplace(module, graph, s, cond, leak, n, q, solver))
    if module.COMBINE == "hop":
        return log(_hop(module, graph, q))
    z = 0.0
    for feature, weight in module.COMBINE:
        x = {"student": lambda: q, "hop": lambda: _hop(module, graph, q),
             "laplace": lambda: _laplace(module, graph, s, cond, leak, n, q, solver),
             "prior": lambda: module.prior(s, n) + 0.0 * q}[feature]()
        mu, sd = module.STANDARDIZE[feature]
        z = z + s[weight] * (log(x) - mu) / sd
    return z


rerank = logits     # the first slice's name


def loss(module, graph, item_count, q, target, params=None, solver=None):
    """The declared objective, mean over items. target: [B] true folder index."""
    z = logits(module, graph, item_count, q, params, solver)
    kind = module.OBJECTIVE[0]
    if module.BACKEND == "jax":
        import jax
        import jax.numpy as jnp
        target = jnp.asarray(target)
        own = jnp.take_along_axis(z, target[:, None], 1)[:, 0]
        if kind == "margin":
            _, top, margin = module.OBJECTIVE
            others = jnp.where(jnp.arange(z.shape[1])[None, :] == target[:, None], -jnp.inf, z)
            nth = jax.lax.top_k(others, top)[0][:, -1]
            return jnp.maximum(0.0, margin + nth - own).mean()
        return (jax.nn.logsumexp(z, axis=1) - own).mean()
    import torch
    target = torch.as_tensor(target, device=z.device)
    own = z.gather(1, target[:, None])[:, 0]
    if kind == "margin":
        _, top, margin = module.OBJECTIVE
        others = z.scatter(1, target[:, None], float("-inf"))
        nth = others.topk(top, dim=1).values[:, -1]
        return torch.clamp(margin + nth - own, min=0.0).mean()
    return (torch.logsumexp(z, dim=1) - own).mean()


def clamp(module, params):
    """The constraints of param/2, applied after a step."""
    xp = _xp(module)
    out = {}
    for name, _, constraint in module.PARAMS:
        v = params[name]
        lo = {"nonneg": 0.0, "positive": 1e-6}.get(constraint)
        if lo is not None:
            v = xp.maximum(v, lo) if module.BACKEND == "jax" else xp.clamp(v, min=lo)
        out[name] = v
    return out


def fit(module, graph, item_count, q, target, steps=50, params=None, solver=None):
    """Plain SGD on the declared objective (JAX). Returns the parameters and the loss per step."""
    import jax
    assert module.BACKEND == "jax" and module.LEARNING_RATE is not None
    params = init_params(module) if params is None else params
    step = jax.value_and_grad(lambda p: loss(module, graph, item_count, q, target, p, solver))
    trace = []
    for _ in range(steps):
        value, grads = step(params)
        trace.append(float(value))
        params = clamp(module, {k: params[k] - module.LEARNING_RATE * grads[k] for k in params})
    trace.append(float(loss(module, graph, item_count, q, target, params, solver)))
    return params, trace
