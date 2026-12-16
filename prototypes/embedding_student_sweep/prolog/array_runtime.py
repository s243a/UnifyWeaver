"""The table of array operations for each backend, and the context a
generated model module is called with.

array_gen.pl lowers every array goal of a spec to one call on a
Context. This file gives each call its JAX and its PyTorch meaning.
Axis sizes, index relations and the tree come from the JSON written by
array_steps:as_export/2, so the order of every axis is defined once, in
the spec.

    ctx = Context("jax", "indices.json", params={...}, data={...})
    z = model_gen.student_logits(ctx, q, title)
"""
import json

import numpy as np

import reranker_runtime as rt


class Context:
    def __init__(self, backend, indices, params=None, data=None, settings=None, dtype="float64",
                 device=None, module=None):
        assert backend in ("jax", "torch")
        self.backend, self.dtype = backend, dtype
        meta = json.load(open(indices)) if isinstance(indices, str) else indices
        self.axes = meta["axes"]
        if backend == "jax":
            import jax
            import jax.numpy as jnp
            self.jax, self.xp = jax, jnp
            self._arr = lambda x, dt=dtype: jnp.asarray(x, dtype=dt)
            self._idx = lambda x: jnp.asarray(np.asarray(x, np.int64))
        else:
            import torch
            self.torch = torch
            self.device = device or "cpu"
            self._arr = lambda x, dt=dtype: (x.to(getattr(torch, dt)) if isinstance(x, torch.Tensor)
                                            else torch.as_tensor(np.asarray(x), dtype=getattr(torch, dt),
                                                                 device=self.device))
            self._idx = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=self.device)
        self.index = {n: dict(v, positions=self._idx(v["positions"])) for n, v in meta["index"].items()}
        self.s = dict(meta.get("settings", {}))
        if module is not None:
            self.s.update(module.SETTINGS)
        self.s.update(settings or {})
        self.p = {k: self._arr(v) for k, v in (params or {}).items()}
        self.d = {k: self._arr(v) for k, v in (data or {}).items()}
        self.graph = None
        if meta.get("trees"):
            t = meta["trees"][0]
            child = np.asarray(meta["index"][t["child"]]["positions"])
            par = np.asarray(meta["index"][t["parent"]]["positions"])
            parent = np.full(self.axes[meta["index"][t["child"]]["to"]], -1)
            parent[child] = par
            self.graph = rt.Graph(parent)
            # the kernel wants conductances in ascending child order; the spec gives edge order
            self._edge_to_child_order = self._idx(np.argsort(child, kind="stable"))

    # ---- values ----
    def array(self, x):
        return self._arr(x)

    def ints(self, x):
        return self._idx(x)

    def ones(self, axis):
        return self._arr(np.ones(self.axes[axis]))

    # ---- elementwise ----
    def col(self, v):
        return v[..., None]

    def exp(self, x):
        return self.xp.exp(x) if self.backend == "jax" else self.torch.exp(self._t(x))

    def log(self, x):
        return self.xp.log(x) if self.backend == "jax" else self.torch.log(self._t(x))

    def sqrt(self, x):
        return self.xp.sqrt(x) if self.backend == "jax" else self.torch.sqrt(self._t(x))

    def _t(self, x):
        return x if isinstance(x, self.torch.Tensor) else self.torch.tensor(float(x), dtype=getattr(
            self.torch, self.dtype), device=self.device)

    def maximum(self, a, b):
        if self.backend == "jax":
            return self.xp.maximum(a, b)
        return self.torch.maximum(self._t(a), self._t(b))

    def minimum(self, a, b):
        if self.backend == "jax":
            return self.xp.minimum(a, b)
        return self.torch.minimum(self._t(a), self._t(b))

    # ---- whole-array steps ----
    def matmul_t(self, a, b):
        return a @ (b.T if self.backend == "jax" else b.transpose(-1, -2))

    def reduce(self, op, a):
        if self.backend == "jax":
            return {"sum": lambda: a.sum(-1), "mean": lambda: a.mean(-1), "max": lambda: a.max(-1),
                    "min": lambda: a.min(-1), "norm": lambda: self.xp.linalg.norm(a, axis=-1),
                    "logsumexp": lambda: self.jax.nn.logsumexp(a, axis=-1)}[op]()
        t = self.torch
        return {"sum": lambda: a.sum(-1), "mean": lambda: a.mean(-1), "max": lambda: a.amax(-1),
                "min": lambda: a.amin(-1), "norm": lambda: t.linalg.norm(a, dim=-1),
                "logsumexp": lambda: t.logsumexp(a, dim=-1)}[op]()

    def softmax(self, a):
        return self.jax.nn.softmax(a, axis=-1) if self.backend == "jax" else self.torch.softmax(a, -1)

    def log_softmax(self, a):
        return self.jax.nn.log_softmax(a, axis=-1) if self.backend == "jax" else self.torch.log_softmax(a, -1)

    def top_k(self, a, k):
        """Values and indices of the k largest. Ties: lower index in JAX; unspecified in PyTorch."""
        k = int(k)
        if self.backend == "jax":
            return self.jax.lax.top_k(a, k)
        r = self.torch.topk(a, k, dim=-1)
        return r.values, r.indices

    def gather_rows(self, table, idx):
        return table[idx]

    def mix(self, w, t):
        return (self.xp if self.backend == "jax" else self.torch).einsum("...k,...kd->...d", w, t)

    def take(self, a, i):
        i = self._idx(i) if not hasattr(i, "shape") or isinstance(i, np.ndarray) else i
        if self.backend == "jax":
            return self.xp.take_along_axis(a, i[:, None], 1)[:, 0]
        return a.gather(1, i[:, None])[:, 0]

    def mask_out(self, a, i, value):
        i = self._idx(i) if not hasattr(i, "shape") or isinstance(i, np.ndarray) else i
        if self.backend == "jax":
            return self.xp.where(self.xp.arange(a.shape[-1])[None, :] == i[:, None], value, a)
        return a.scatter(1, i[:, None], float(value))

    def gather(self, a, name):
        return a[..., self.index[name]["positions"]]

    def segment_sum(self, a, name):
        ix = self.index[name]
        n = self.axes[ix["to"]]
        if self.backend == "jax":
            return self.xp.zeros(a.shape[:-1] + (n,), a.dtype).at[..., ix["positions"]].add(a)
        return self.torch.zeros(a.shape[:-1] + (n,), dtype=a.dtype, device=a.device).index_add(
            -1, ix["positions"], a)

    # ---- named kernels ----
    def solve_leaky(self, cond, leak, q):
        cond = cond[self._edge_to_child_order]
        one = q.ndim == 1
        q2 = q[None, :] if one else q
        v = (rt.solve_tree_jax if self.backend == "jax" else rt.solve_tree_torch)(self.graph, cond, leak, q2)
        return v[0] if one else v

    def hop(self, w, r):
        one = w.ndim == 1
        w2 = w[None, :] if one else w
        h = (rt.hop_jax if self.backend == "jax" else rt.hop_torch)(self.graph, w2, r)
        return h[0] if one else h
