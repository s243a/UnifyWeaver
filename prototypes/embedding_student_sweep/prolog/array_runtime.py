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
import copy
import json
import os

import numpy as np

import reranker_runtime as rt


class Context:
    def __init__(self, backend, indices, params=None, data=None, settings=None, dtype="float64",
                 device=None, module=None, circuits=None):
        assert backend in ("jax", "torch")
        self.backend, self.dtype = backend, dtype
        # the circuits file array_routes.pl wrote, for predicates lowered through Circuit IR
        self._circuits = json.load(open(circuits)) if isinstance(circuits, str) else circuits
        meta = json.load(open(indices)) if isinstance(indices, str) else indices
        self.axes = meta["axes"]
        self.members = meta.get("members", {})
        self._meta = meta
        if backend == "jax":
            import jax
            import jax.numpy as jnp
            self.jax, self.xp = jax, jnp
            self._idx = lambda x: jnp.asarray(np.asarray(x, np.int64))
        else:
            import torch
            self.torch = torch
            self.device = device or "cpu"
            self._idx = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=self.device)
        self._arr = self._array_maker(dtype)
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
            # the level schedule of the sweeps, as exported: edge positions per level, deepest first
            self.levels = [(self._idx(lv), self._idx(child[lv]), self._idx(par[lv]))
                           for lv in (np.asarray(x, int) for x in t.get("levels", []))]

    def _array_maker(self, dtype):
        if self.backend == "jax":
            return lambda x, dt=dtype: self.xp.asarray(x, dtype=dt)
        torch = self.torch
        return lambda x, dt=dtype: (x.to(getattr(torch, dt)) if isinstance(x, torch.Tensor)
                                    else torch.as_tensor(np.asarray(x), dtype=getattr(torch, dt), device=self.device))

    # ---- a rule the spec declares at a precision (precision/2) ----
    _RANK = {"float16": 0, "bfloat16": 0, "float32": 1, "float64": 2}

    def widened(self, dtype):
        """This context for a rule declared precision(Rule, dtype): the same tables, settings and
        parameters, with arrays made in `dtype`. A context that is already as wide is returned
        as it is, so a 32- or 64-bit run is untouched."""
        if self._RANK[self.dtype] >= self._RANK[dtype]:
            return self
        wide = copy.copy(self)                       # shares everything; nothing is copied or cached
        wide.dtype = dtype
        wide._arr = wide._array_maker(dtype)
        return wide

    def narrowed(self, wide, x):
        """The result of such a rule, in this context's precision."""
        return x if wide is self else self._arr(x)

    # ---- the caller's order ----
    def positions(self, axis, ids):
        """Axis positions of the given member IDs (for targets, or to reorder)."""
        where = {m: i for i, m in enumerate(self.members[axis])}
        return np.array([where[x.item() if hasattr(x, "item") else x] for x in ids])

    def reorder(self, axis, array, ids, along=-1):
        """An array whose `along` axis follows `ids`, put into the axis's declared order."""
        pos = self.positions(axis, ids)
        inv = np.empty(len(pos), int)
        inv[pos] = np.arange(len(pos))
        return np.take(np.asarray(array), inv, axis=along)

    # ---- parameters ----
    def set_params(self, module, values):
        """Check values against the declared shapes and install them."""
        for name, shape, _ in module.PARAMS:
            v = np.asarray(values[name]) if not hasattr(values[name], "shape") else values[name]
            got = tuple(v.shape)
            want = tuple(self.axes.get(ax) for ax in shape)
            if len(got) != len(want) or any(w is not None and w != g for w, g in zip(want, got)):
                raise ValueError(f"param {name}: declared {shape} = {want}, got {got}")
        raw = (np.ndarray, np.generic, float, int, list, tuple)
        self.p = {k: (self._arr(v) if isinstance(v, raw) else v) for k, v in values.items()}
        return self.p

    def project(self, module, params):
        """The declared constraints, applied after an update step."""
        out = dict(params)
        for name, _, constraint in module.PARAMS:
            v = params[name]
            if constraint == "nonneg":
                out[name] = self.maximum(v, 0.0)
            elif constraint == "unit_rows":
                out[name] = v / self.col(self.reduce("norm", v))
        return out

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

    def positive(self, x):
        """1.0 where x > 0, else 0.0 (also for NaN). A mask: it carries no gradient."""
        if self.backend == "jax":
            return self.jax.lax.stop_gradient((x > 0).astype(x.dtype))
        x = self._t(x)
        return (x > 0).to(x.dtype)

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
        return a @ (self.xp.swapaxes(b, -1, -2) if self.backend == "jax" else b.transpose(-1, -2))

    def strict_upper(self, a):
        n = a.shape[-1]
        if self.backend == "jax":
            return a * self.xp.triu(self.xp.ones((n, n), a.dtype), k=1)
        return a * self.torch.triu(self.torch.ones((n, n), dtype=a.dtype, device=a.device), diagonal=1)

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
        # the spec's stand-in for minus infinity (-1e300) does not fit below 64-bit:
        # keep it finite in the array's own precision
        finfo = self.xp.finfo(a.dtype) if self.backend == "jax" else self.torch.finfo(a.dtype)
        value = min(max(float(value), float(finfo.min)), float(finfo.max))
        if self.backend == "jax":
            return self.xp.where(self.xp.arange(a.shape[-1])[None, :] == i[:, None],
                                 self.xp.asarray(value, a.dtype), a)
        return a.scatter(1, i[:, None], value)

    def gather(self, a, name):
        return a[..., self.index[name]["positions"]]

    def segment_sum(self, a, name):
        ix = self.index[name]
        n = self.axes[ix["to"]]
        if self.backend == "jax":
            return self.xp.zeros(a.shape[:-1] + (n,), a.dtype).at[..., ix["positions"]].add(a)
        return self.torch.zeros(a.shape[:-1] + (n,), dtype=a.dtype, device=a.device).index_add(
            -1, ix["positions"], a)

    # ---- sweeps over the tree's levels ----
    def _level_args(self, data, edges, children):
        out = []
        for kind, x in data:
            out.append(x[..., edges] if kind == "edge" else x[..., children] if kind == "node" else x)
        return out

    def sweep_up(self, state, data, rule):
        """Deepest level first: state[parent] += rule(state[child], data...)."""
        for edges, children, parents in self.levels:
            contrib = rule(self, state[..., children], *self._level_args(data, edges, children))
            if self.backend == "jax":
                state = state.at[..., parents].add(contrib)
            else:
                contrib = contrib.expand(state.shape[:-1] + (len(parents),)) if hasattr(contrib, "expand") \
                    else contrib
                state = state.index_add(-1, parents, contrib)
        return state

    def sweep_down(self, state, data, rule):
        """Shallowest level first: state[child] = rule(state[parent], data...)."""
        for edges, children, parents in self.levels[::-1]:
            new = rule(self, state[..., parents], *self._level_args(data, edges, children))
            if self.backend == "jax":
                state = state.at[..., children].set(new)
            else:
                state = state.index_copy(-1, children, new.expand(state.shape[:-1] + (len(children),)))
        return state

    # ---- conjugate gradients over a lowered operator ----
    def solve_cg(self, rule, args, diag, b, tol=1e-12, maxiter=5000):
        """x with rule(K, x, *args) = b; the operator is symmetric positive definite and
        diag is its diagonal. JAX: the library's solver, gradient by the implicit rule.
        PyTorch: the loop below, gradient by backpropagation through it."""
        op = lambda x: rule(self, x, *args)
        if self.backend == "jax":
            solve = lambda mv, rhs: self.jax.scipy.sparse.linalg.cg(
                mv, rhs, tol=tol, atol=0.0, maxiter=maxiter, M=lambda x: x / diag)[0]
            return self.jax.lax.custom_linear_solve(op, b, solve, symmetric=True)
        return implicit_solve_torch(op, lambda rhs: cg_torch(op, diag, rhs, tol, maxiter), b)

    # ---- a predicate lowered through Circuit IR ----
    def circuit(self, name):
        """The answer of a predicate that array_routes.py lowered through Circuit IR: the
        circuit is stepped by the Circuit IR evaluator of this backend and the answer is
        read back from the final state, one term per argument."""
        if self._circuits is None:
            raise ValueError("this context was made without circuits=...")
        entry = self._circuits[name]
        cir = _circuit_package()
        if self.backend == "jax":
            backend = cir.JaxBackend(jit_primitives=True)
        else:
            try:                                     # not on main yet; assumed module and class name
                from wam_circuit_py.torch_backend import TorchBackend
            except ImportError:
                raise NotImplementedError(
                    f"{name}: lowered through Circuit IR, which has no PyTorch backend yet") from None
            backend = TorchBackend()
        _, final = cir.evaluate_steps(entry["case"], backend=backend)
        return read_circuit_answer(entry, final.snapshot(backend))


    def iterate(self, step, state, args, stop, stop_args, max_steps):
        """state := step(K, state, *args) while stop(K, state, *stop_args) > 0, at most max_steps times.
        Both backends test "> 0", so a NaN from the stop rule ends the loop in both."""
        if self.backend == "jax":
            cond = lambda c: (c[0] < max_steps) & (stop(self, c[1], *stop_args) > 0)
            body = lambda c: (c[0] + 1, step(self, c[1], *args))
            return self.jax.lax.while_loop(cond, body, (0, state))[1]
        for _ in range(max_steps):
            if not float(self.torch.as_tensor(stop(self, state, *stop_args)).detach()) > 0:
                break
            state = step(self, state, *args)
        return state

    def linear_solve(self, operator, op_args, solver, b):
        """What solver(K, *op_args, b) computes, declared to solve operator(K, x, *op_args) = b
        for a symmetric operator. The gradient is one more solve, never the loop's."""
        op = lambda x: operator(self, x, *op_args)
        if self.backend == "jax":
            stop = self.jax.lax.stop_gradient
            frozen = [stop(x) for x in op_args]
            return self.jax.lax.custom_linear_solve(
                op, b, lambda mv, rhs: solver(self, *frozen, rhs), symmetric=True)
        frozen = [x.detach() if hasattr(x, "detach") else x for x in op_args]
        return implicit_solve_torch(op, lambda rhs: solver(self, *frozen, rhs), b)

    # ---- named kernels ----
    def solve_leaky(self, cond, leak, q):
        cond = cond[self._edge_to_child_order]
        one = q.ndim == 1
        q2 = q[None, :] if one else q
        v = (rt.solve_tree_jax if self.backend == "jax" else rt.solve_tree_torch)(self.graph, cond, leak, q2)
        return v[0] if one else v

    def solve_leaky_graph(self, cond, leak, q, u_name, v_name):
        """Any graph: preconditioned conjugate gradients on the declared edge axis."""
        u, v = self.index[u_name]["positions"], self.index[v_name]["positions"]
        one = q.ndim == 1
        q2 = q[None, :] if one else q
        if self.backend == "jax":
            shim = type("G", (), dict(edge_u=u, edge_v=v, n=q2.shape[-1]))
            x = rt.solve_cg_jax(shim, cond, leak, q2)
        else:
            x = solve_cg_torch(u, v, cond, leak, q2)
        return x[0] if one else x

    def hop(self, w, r):
        one = w.ndim == 1
        w2 = w[None, :] if one else w
        h = (rt.hop_jax if self.backend == "jax" else rt.hop_torch)(self.graph, w2, r)
        return h[0] if one else h


def solve_cg_torch(u, v, cond, leak, q, tol=1e-12, maxiter=5000):
    """Jacobi-preconditioned conjugate gradients in PyTorch. Differentiable by
    plain backpropagation through the iterations (no implicit rule here)."""
    import torch
    n = q.shape[-1]
    diag = leak + torch.zeros(n, dtype=q.dtype, device=q.device).index_add(0, u, cond).index_add(0, v, cond)

    def matvec(x):
        d = cond * (x[:, u] - x[:, v])
        return leak * x + torch.zeros_like(x).index_add(1, u, d).index_add(1, v, -d)
    x = torch.zeros_like(q)
    r = q - matvec(x)
    z = r / diag
    p = z
    rz = (r * z).sum(-1, keepdim=True)
    b_norm = q.norm(dim=-1, keepdim=True)
    one = torch.ones_like(rz)
    for _ in range(maxiter):
        live = r.norm(dim=-1, keepdim=True) > tol * b_norm       # finished rows, zero rows included, are left alone
        if not bool(live.any()):
            break
        ap = matvec(p)
        pap = (p * ap).sum(-1, keepdim=True)
        live = live & (pap > 0) & (rz > 0)
        alpha = torch.where(live, rz, 0 * one) / torch.where(live, pap, one)     # guarded before dividing
        x = x + alpha * p
        r = r - alpha * ap
        z = r / diag
        rz_new = (r * z).sum(-1, keepdim=True)
        beta = torch.where(live, rz_new, 0 * one) / torch.where(live, rz, one)
        p = torch.where(live, z + beta * p, p)
        rz = torch.where(live, rz_new, rz)
    return x


def fit(ctx, module, inputs, steps, params=None):
    """Minimize the declared train/1 rule with the backend's own optimizer:
    optax for JAX, torch.optim for PyTorch. Per-parameter learning rates and
    the constraints of param/3 come from the spec. Returns (params, losses)."""
    loss_rule = getattr(module, module.TRAIN)
    params = dict(ctx.p if params is None else params)
    lrs = module.LEARNING_RATE
    losses = []
    if ctx.backend == "jax":
        import jax
        import optax
        make = {"adam": optax.adam, "sgd": optax.sgd}[module.OPTIMIZER]
        opt = optax.multi_transform({n: make(lrs[n]) for n in params}, {n: n for n in params})
        state = opt.init(params)

        def value(p):
            ctx.p = p
            return loss_rule(ctx, *inputs)
        grad = jax.value_and_grad(value)
        for _ in range(steps):
            v, g = grad(params)
            losses.append(float(v))
            updates, state = opt.update(g, state, params)
            params = ctx.project(module, optax.apply_updates(params, updates))
        ctx.p = params
        return params, losses
    import torch
    params = {k: v.clone().detach().requires_grad_(True) for k, v in params.items()}
    make = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[module.OPTIMIZER]
    opt = make([dict(params=[params[n]], lr=lrs[n]) for n in params])
    for _ in range(steps):
        opt.zero_grad()
        ctx.p = params
        v = loss_rule(ctx, *inputs)
        v.backward()
        losses.append(float(v.detach()))
        opt.step()
        with torch.no_grad():
            for n, new in ctx.project(module, params).items():
                params[n].copy_(new)
    ctx.p = params
    return params, losses


def _circuit_package():
    import sys
    targets = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "..", "..", "..", "src", "unifyweaver", "targets"))
    if targets not in sys.path:
        sys.path.insert(0, targets)
    import wam_circuit_py
    return wam_circuit_py


class Unbound:
    """An argument the answer leaves unbound; the same cell is the same object."""

    def __init__(self, n):
        self.n = n


def read_circuit_answer(entry, snapshot):
    """What wam_circuit_target's read_back does, on a final state: follow each argument's
    heap cell. A constant is its text, a list a Python list (an open tail as ("|", items,
    tail)), a compound (name, arg, ...), an unbound cell an Unbound."""
    REF, CON, STR, LIS, FUN = 0, 1, 2, 3, 4
    if snapshot["status"] != "ok":
        raise ValueError(f"circuit ended with status {snapshot['status']}")
    tag = [int(x) for x in snapshot["tables"]["heap_tag"]]
    val = [int(x) for x in snapshot["tables"]["heap_val"]]
    consts = {int(i): t for t, i in entry["constants"]}
    functors = {int(i): (n, int(a)) for n, a, i in entry["functors"]}
    unbound = {}

    def term(addr, seen):
        for _ in range(len(tag) + 1):                # dereference
            if tag[addr] == REF and val[addr] != addr:
                addr = val[addr]
            else:
                break
        else:
            raise ValueError("reference chain does not end")
        if addr in seen:
            raise ValueError("cyclic term")
        t, v = tag[addr], val[addr]
        if t == REF:
            return unbound.setdefault(addr, Unbound(len(unbound)))
        if t == CON:
            return consts[v]
        if t == STR:
            if tag[v] != FUN:
                raise ValueError("structure does not point at a functor cell")
            fname, arity = functors[val[v]]
            return (fname, *[term(v + i, seen | {addr}) for i in range(1, arity + 1)])
        if t == LIS:
            items, cell = [], addr
            while True:                              # walk the tail while it is a list cell
                head = val[cell]
                items.append(term(head, seen | {addr}))
                tail = term(head + 1, seen | {addr})
                if isinstance(tail, list):
                    return items + tail
                return items if tail == "[]" else ("|", items, tail)
        raise ValueError(f"unexpected heap tag {t}")
    return tuple(term(int(c), frozenset()) for c in entry["cells"])


def answer_text(answer):
    """An answer as Prolog writes it unquoted, variables named A, B, ... (array_routes.pl answer_text/2)."""
    def var(n):
        return chr(ord("A") + n % 26) + (str(n // 26) if n >= 26 else "")

    def text(t):
        if isinstance(t, Unbound):
            return var(t.n)
        if isinstance(t, list):
            return "[" + ",".join(text(x) for x in t) + "]"
        if isinstance(t, tuple) and t[0] == "|":
            return "[" + ",".join(text(x) for x in t[1]) + "|" + text(t[2]) + "]"
        if isinstance(t, tuple):
            return t[0] + "(" + ",".join(text(x) for x in t[1:]) + ")"
        return str(t)
    return "[" + ",".join(text(t) for t in answer) + "]"


def cg_torch(op, diag, b, tol=1e-12, maxiter=5000):
    """Jacobi-preconditioned conjugate gradients for any symmetric positive-definite
    operator `op` acting on the last axis."""
    import torch
    dot = lambda x, y: (x * y).sum(-1, keepdim=True)
    x, r = b * 0.0, b
    z = r / diag
    p, rz = z, dot(r, z)
    stop = tol * tol * dot(b, b)
    one = torch.ones_like(rz)
    for _ in range(maxiter):
        live = dot(r, r) > stop                      # a finished row (a zero right-hand side is one) is left alone
        if not bool(live.any()):
            break
        ap = op(p)
        pap = dot(p, ap)
        live = live & (pap > 0) & (rz > 0)
        alpha = torch.where(live, rz, 0 * one) / torch.where(live, pap, one)     # guarded before dividing
        x, r = x + alpha * p, r - alpha * ap
        z = r / diag
        rz_new = dot(r, z)
        beta = torch.where(live, rz_new, 0 * one) / torch.where(live, rz, one)
        p = torch.where(live, z + beta * p, p)
        rz = torch.where(live, rz_new, rz)
    return x


def implicit_solve_torch(op, solve, b):
    """x = solve(b) with the gradient of a linear solve: A^-1 (db - dA x), one more
    solve, instead of backpropagation through whatever loop `solve` runs.
    `op` is the symmetric operator A; `solve` maps a right-hand side to a solution."""
    import torch

    class Adjoint(torch.autograd.Function):
        @staticmethod
        def forward(ctx, residual):
            return residual * 0.0                    # the residual is ~0: nothing to add going forward

        @staticmethod
        def backward(ctx, grad):
            with torch.no_grad():
                return solve(grad)                   # going backward: A^-1 grad (A is symmetric)

    with torch.no_grad():
        x = solve(b)
    return x + Adjoint.apply(b - op(x))
