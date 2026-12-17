#!/usr/bin/env python3
"""The array-step spec (model_spec.pl) checked three ways.

For every rule: the SWI-Prolog reference (array_steps.pl), the lowered
module run with the JAX table and with the PyTorch table, against the
hand-written student (model.py) and the NumPy/SciPy reference of the
test scripts.

Folders and edges are listed to Prolog in a shuffled order on purpose:
the Python side must get every ordering from the JSON the spec exports.

    python check_arrays.py                              # random problem, no data files
    python check_arrays.py --data fixture.npz --ckpt some_checkpoint.npz
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
TOL = 1e-9


def load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def fmt(x):
    x = np.asarray(x, float)
    if x.ndim == 0:
        return repr(float(x))
    return "[" + ", ".join(fmt(r) for r in x) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--ckpt")
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--items", type=int, default=5)
    ap.add_argument("--real-items", type=int, default=64)
    ap.add_argument("--swi-folders", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-device", default="cpu", help="cuda to run the PyTorch side on the GPU")
    ap.add_argument("--out")
    a = ap.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import torch
    torch.set_default_dtype(torch.float64)
    import model as hand                                   # the hand-written student
    import array_runtime as ar
    cp = load(os.path.join(HERE, "check_parity.py"), "rr_check_parity")
    Ctx = lambda b, *x, **k: ar.Context(b, *x, device=a.torch_device if b == "torch" else None, **k)

    tmp = tempfile.mkdtemp()
    gen_path = os.path.join(tmp, "model_gen.py")
    open(gen_path, "w").write(subprocess.run(
        ["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_gen.pl"), "--",
         os.path.join(HERE, "model_spec.pl")], check=True, capture_output=True, text=True).stdout)
    gen = load(gen_path, "model_gen")
    s = gen.SETTINGS
    rng = np.random.default_rng(a.seed)
    rows, worst = [], {}

    def record(group, case, ref, answers, tol=TOL):
        r = dict(group=group, case=case, tolerance=tol)
        for who, got in answers.items():
            if got is None:
                continue
            d = float(np.abs(np.asarray(got, float) - np.asarray(ref, float)).max())
            r[who] = d
            worst[(group, who)] = max(worst.get((group, who), 0.0), d)
        r["passed"] = all(v <= tol for k, v in r.items() if k in answers)
        rows.append(r)

    def swi(data_pl, json_path, rules):
        out = subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_eval.pl"),
                              "--", os.path.join(HERE, "model_spec.pl"), data_pl, json_path] + rules,
                             check=True, capture_output=True, text=True).stdout
        res, cur = {}, None
        for line in out.splitlines():
            if line.startswith("## "):
                cur = line[3:]
                res[cur] = []
            else:
                res[cur].append([float(x) for x in line.split()])
        return {k: np.squeeze(np.array(v)) for k, v in res.items()}

    def write_data(path, folder_order, edge_order, parent, values, heads, dim, all_edges=None):
        """folder_order: ids in the order folder/1 lists them. values: name -> ('param'|'data'|'arg', array)."""
        with open(path, "w") as f:
            for i in folder_order:
                f.write(f"folder({i}).\n")
            for c in edge_order:
                f.write(f"parent({c}, {parent[c]}).\n")
            for i in range(heads):
                f.write(f"head({i}).\n")
            for i in range(dim):
                f.write(f"dim({i}).\n")
            for x, y in (all_edges if all_edges is not None else [(c, parent[c]) for c in edge_order]):
                f.write(f"edge({x}, {y}).\n")
            for name, (kind, v) in values.items():
                pred = {"param": "param_value", "data": "data_value", "arg": "arg_value"}[kind]
                text = "[" + ", ".join(str(int(x)) for x in v) + "]" if kind == "arg" and \
                    np.issubdtype(np.asarray(v).dtype, np.integer) else fmt(v)
                f.write(f"{pred}({name}, {text}).\n")

    # ======================= a random problem, all three sides =======================
    n, dim, heads, items = a.nodes, 16, 20, a.items
    parent = np.full(n, -1)
    for i in range(1, n):
        parent[i] = rng.integers(0, i) if rng.random() < 0.6 else rng.integers(0, min(i, 8))
    counts = rng.poisson(2.0, n).astype(float)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    title = unit(rng.standard_normal((n, dim)))
    q = unit(rng.standard_normal((items, dim)))
    params = dict(key=rng.standard_normal((heads, dim)), val=0.3 * rng.standard_normal((heads, dim)),
                  mix=np.float64(0.7), w_embed=np.float64(9.0))
    params["val"] = unit(params["val"])                    # the constraint of param(val, ..., unit_rows)
    target = rng.integers(0, n, items)
    depth = np.zeros(n, int)
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1

    def hop_distances(par, dep, targets):
        """[items, folders] tree distance from each item's true folder to every folder."""
        order = np.argsort(dep, kind="stable")
        out = np.empty((len(targets), len(par)))
        for r, t in enumerate(targets):
            lca = np.full(len(par), -1)
            x = t
            while x >= 0:
                lca[x] = dep[x]
                x = par[x]
            for f in order:
                if lca[f] < 0:
                    lca[f] = lca[par[f]]
            out[r] = dep + dep[t] - 2 * lca
        return out
    hops = hop_distances(parent, depth, target)
    n_extra = max(4, n // 40)
    extra = np.array([sorted(rng.choice(n, 2, replace=False)) for _ in range(n_extra)])
    extra = np.array([e for e in extra if parent[e[1]] != e[0] and parent[e[0]] != e[1]])
    all_edges = [(c, parent[c]) for c in range(1, n)] + [tuple(e) for e in extra]
    all_edges = [all_edges[i] for i in rng.permutation(len(all_edges))]
    folder_order = rng.permutation(n)                      # how the data lists folders
    edge_order = rng.permutation(np.arange(1, n))          # and edges
    pos = np.empty(n, int)
    pos[folder_order] = np.arange(n)                       # id -> axis position
    p_scores = rng.random((items, n)) ** 12
    p_scores = p_scores / p_scores.sum(1, keepdims=True)

    data_pl, json_path = os.path.join(tmp, "data.pl"), os.path.join(tmp, "indices.json")
    values = dict(key=("param", params["key"]), val=("param", params["val"]), mix=("param", params["mix"]),
                  w_embed=("param", params["w_embed"]), item_count=("data", counts[folder_order]),
                  q=("arg", q), title=("arg", title[folder_order]), p=("arg", p_scores[:, folder_order]),
                  target=("arg", pos[target]))

    hp = {k: jnp.asarray(v) for k, v in params.items()}
    ref = {}
    z_ref = np.asarray(hand.logits(hp, jnp.asarray(q), jnp.asarray(title), int(s["k"]),
                                   s["attend_temperature"]))
    ref["student_logits(q,title)"] = z_ref[:, folder_order]
    R = cp.Reference(parent, counts)
    vals = dict(alpha=s["alpha"], leak_scale=s["leak_scale"], gamma=s["gamma"],
                prior_exponent=s["prior_exponent"])
    log = lambda x: np.log(np.maximum(x, s["tiny"]))
    d = R.degree
    ref["degree"] = d[folder_order]
    cond = ((d[np.arange(1, n)] ** 2 + d[parent[1:]] ** 2) / np.mean(d ** 2)) ** (-s["alpha"] / 2)
    cond = cond / cond.mean()
    ref["conductance"] = cond[edge_order - 1]
    for kind, g in (("uniform", np.ones(n)), ("degree", d ** s["gamma"]), ("item_count", 1.0 + counts)):
        ref[f"leak({kind})"] = (s["leak_scale"] * g / g.mean())[folder_order]
    lap = lambda leak, readout, prior: R.laplace(p_scores, leak, readout, prior, vals)[:, folder_order]
    ref["rerank_default(p)"] = log(lap("uniform", "current", True))
    ref["laplace_degree_leak(p)"] = lap("degree", "current", False)
    ref["laplace_item_leak_voltage(p)"] = lap("item_count", "voltage", True)
    hop = R.hop(p_scores, s["hop_temperature"])[:, folder_order]
    ref["hop_score(p)"] = hop
    ref["rerank_combined(p)"] = (s["w_student"] * log(p_scores[:, folder_order]) + s["w_hop"] * log(hop)
                                 + s["w_laplace"] * log(lap("uniform", "current", False)))
    sm = np.exp(z_ref - z_ref.max(1, keepdims=True))
    sm = sm / sm.sum(1, keepdims=True)
    filed = log(R.laplace(sm, "uniform", "current", True, vals))
    ref["filed(q,title)"] = filed[:, folder_order]
    margin = lambda z: float(np.asarray(hand.top_n_margin(jnp.asarray(z), jnp.asarray(target),
                                                          int(s["margin_top"]), s["margin"])).mean())
    ref["filed_loss(q,title,target)"] = margin(filed)
    ref["margin_loss(z,target)"] = margin(z_ref)
    ref["cross_entropy_loss(z,target)"] = cp.Reference.cross_entropy(z_ref, target)
    values["z"] = ("arg", z_ref[:, folder_order])
    values["hops"] = ("arg", hops[:, folder_order])
    # the remaining loss terms and the full training loss, against model.py
    jq, jt, jh, jg = jnp.asarray(q), jnp.asarray(title), jnp.asarray(hops), jnp.asarray(target)
    ref["kl_loss(z,hops)"] = float(np.asarray(hand.query_kl(jnp.asarray(z_ref), jh, s["tau"])).mean())
    ref["key_penalty(q)"] = float(np.asarray(hand.key_overlap(hp, jq, int(s["k"]), s["key_threshold"])).mean())
    obj = dict(kl_weight=s["kl_weight"], margin_n=int(s["margin_top"]), margin=s["margin"],
               margin_weight=s["margin_weight"])
    ref["training_loss(q,title,hops,target)"] = float(hand.loss(
        hp, jq, jh, jt, int(s["k"]), s["tau"], s["key_weight"], s["key_threshold"],
        s["attend_temperature"], jg, **obj)[0])
    # standardization constants, by the formula of softmax_features.py
    ref["mean_all(z)"] = float(z_ref.mean((0, 1)))
    ref["sd_all(z)"] = float(z_ref.std((0, 1)))
    feats = dict(student=log(p_scores), hop=log(R.hop(p_scores, s["hop_temperature"])),
                 laplace=log(R.laplace(p_scores, "uniform", "current", False, vals)))
    consts = {}
    for name, x in feats.items():
        consts[f"mu_{name}"], consts[f"sd_{name}"] = float(x.mean((0, 1))), float(x.std((0, 1)))
        values[f"mu_{name}"] = ("data", np.float64(consts[f"mu_{name}"]))
        values[f"sd_{name}"] = ("data", np.float64(consts[f"sd_{name}"]))
    ref["rerank_standardized(p)"] = sum(
        s[f"w_{name}"] * (x - consts[f"mu_{name}"]) / consts[f"sd_{name}"] for name, x in feats.items()
    )[:, folder_order]
    # a graph that is not a tree
    RG = cp.Reference(parent, counts, extra)
    ref["rerank_graph(p)"] = log(RG.laplace(p_scores, "uniform", "current", True, vals))[:, folder_order]
    ref["rerank_graph_cg(p)"] = ref["rerank_graph(p)"]          # the same solve over the lowered operator
    ref["rerank_graph_iterated(p)"] = ref["rerank_graph(p)"]    # and with the loop written in the spec
    import scipy.sparse as sp_
    dg = RG.degree
    cg_ = ((dg[RG.u] ** 2 + dg[RG.v] ** 2) / np.mean(dg ** 2)) ** (-s["alpha"] / 2)
    cg_ = cg_ / cg_.mean()
    system = sp_.coo_matrix((np.concatenate([-cg_, -cg_, cg_, cg_]),
                             (np.concatenate([RG.u, RG.v, RG.u, RG.v]),
                              np.concatenate([RG.v, RG.u, RG.u, RG.v]))), shape=(n, n)).tocsr() \
        + s["leak_scale"] * sp_.identity(n)
    ref["graph_operator(p)"] = (system @ p_scores.T).T[:, folder_order]
    write_data(data_pl, folder_order, edge_order, parent, values, heads, dim, all_edges)

    count_by_id = {n: counts}
    rules = list(ref)
    got_swi = swi(data_pl, json_path, rules)
    meta = json.load(open(json_path))
    # the ordering came through the declaration, not from this script
    order_ok = (meta["index"]["child"]["positions"] == [int(pos[c]) for c in edge_order]
                and meta["index"]["parent"]["positions"] == [int(pos[parent[c]]) for c in edge_order])

    def run_backend(backend, ctx_args, inputs, rule, indices=None):
        ctx = Ctx(backend, indices or json_path, module=gen, **ctx_args)
        ctx.set_params(gen, ctx_args["params"])
        if "item_count" not in ctx.d:
            ctx.d["item_count"] = ctx.array(ctx.reorder("folder", count_by_id[len(ctx.members["folder"])],
                                                        np.arange(len(ctx.members["folder"]))))
        name, _, rest = rule.partition("(")
        args = [x for x in rest.rstrip(")").split(",") if x] if rest else []
        fn_name = name + "".join("_" + x for x in args if x not in inputs)
        call = [inputs[x](ctx) for x in args if x in inputs]
        out = getattr(gen, fn_name)(ctx, *call)
        return np.asarray(out.detach().cpu().numpy() if backend == "torch" else out, float)

    # the caller's arrays are in ID order; the context puts them into the declared order
    ids = np.arange(n)
    ctx_args = dict(params=params, data=dict(consts))
    order = lambda c, x: c.array(c.reorder("folder", x, ids))
    inputs = dict(q=lambda c: c.array(q), title=lambda c: c.array(c.reorder("folder", title, ids, along=0)),
                  p=lambda c: order(c, p_scores), z=lambda c: order(c, z_ref), hops=lambda c: order(c, hops),
                  target=lambda c: c.ints(c.positions("folder", target)))
    groups = {"student_logits": "student", "margin_loss": "objectives", "cross_entropy_loss": "objectives",
              "degree": "network (gather, segment sum, means)", "conductance": "network (gather, segment sum, means)",
              "leak": "network (gather, segment sum, means)", "rerank_default": "re-rankers",
              "laplace_degree_leak": "re-rankers", "laplace_item_leak_voltage": "re-rankers",
              "hop_score": "re-rankers", "rerank_combined": "re-rankers", "filed": "student + re-ranker",
              "filed_loss": "student + re-ranker", "kl_loss": "loss terms and the training loss",
              "key_penalty": "loss terms and the training loss",
              "training_loss": "loss terms and the training loss", "mean_all": "standardization",
              "sd_all": "standardization", "rerank_standardized": "standardization",
              "rerank_graph": "graph with extra edges", "rerank_graph_cg": "graph with extra edges",
              "rerank_graph_iterated": "graph with extra edges",
              "graph_operator": "the lowered operator against the sparse matrix"}
    for rule in rules:
        record(groups[rule.split("(")[0]], rule, ref[rule],
               dict(swi=got_swi[rule], jax=run_backend("jax", ctx_args, inputs, rule),
                    torch=run_backend("torch", ctx_args, inputs, rule)),
               tol=1e-8 if rule.startswith("rerank_graph") else TOL)
    print(f"random problem: {n} folders, {items} items, {len(rules)} rules; "
          f"ordering read from the declaration: {order_ok}", flush=True)

    # gradients through the lowered student + re-ranker, JAX against PyTorch
    def loss_jax(p):
        ctx = Ctx("jax", json_path, module=gen, data=ctx_args["data"])
        ctx.p = p
        return gen.filed_loss(ctx, inputs["q"](ctx), inputs["title"](ctx), inputs["target"](ctx))
    gj = jax.grad(loss_jax)({k: jnp.asarray(v) for k, v in params.items()})
    ctx_t = Ctx("torch", json_path, module=gen, data=ctx_args["data"])
    ctx_t.p = {k: torch.tensor(np.asarray(v), requires_grad=True, device=a.torch_device) for k, v in params.items()}
    gen.filed_loss(ctx_t, inputs["q"](ctx_t), inputs["title"](ctx_t), inputs["target"](ctx_t)).backward()
    grad_diff = max(float(np.abs(np.asarray(gj[k]) - ctx_t.p[k].grad.cpu().numpy()).max()) for k in params)
    grad_scale = max(float(np.abs(np.asarray(gj[k])).max()) for k in params)
    h = 1e-6
    fd = (float(loss_jax(dict({k: jnp.asarray(v) for k, v in params.items()}, mix=jnp.asarray(0.7 + h))))
          - float(loss_jax(dict({k: jnp.asarray(v) for k, v in params.items()}, mix=jnp.asarray(0.7 - h))))) / (2 * h)
    gradient = dict(jax_vs_torch_max_abs=grad_diff, largest_gradient_entry=grad_scale,
                    d_mix_jax=float(gj["mix"]), d_mix_finite_difference=fd)

    # ---- gradients through the solve over the lowered operator ----
    wsum = rng.standard_normal((items, n))

    def graph_grad(backend, rule, through_loop=False):
        ctx = Ctx(backend, json_path, module=gen, data=ctx_args["data"])
        if through_loop:                              # the earlier behaviour: backpropagate through the iterations
            ctx.solve_cg = lambda r_, args_, diag_, b_: ar.cg_torch(lambda x: r_(ctx, x, *args_), diag_, b_)
        ctx.set_params(gen, params)
        wv, pv = inputs["p"](ctx) * 0 + ctx.array(ctx.reorder("folder", wsum, ids)), inputs["p"](ctx)
        if backend == "jax":
            def f(alpha):
                ctx.s["alpha"] = alpha
                return (getattr(gen, rule)(ctx, pv) * wv).sum()
            return float(jax.grad(f)(jnp.asarray(s["alpha"])))
        alpha = torch.tensor(s["alpha"], requires_grad=True, device=a.torch_device)
        ctx.s["alpha"] = alpha
        (getattr(gen, rule)(ctx, pv) * wv).sum().backward()
        return float(alpha.grad)
    cg_grad = dict(jax_lowered_operator=graph_grad("jax", "rerank_graph_cg"),
                   jax_existing_kernel=graph_grad("jax", "rerank_graph"),
                   torch_lowered_operator=graph_grad("torch", "rerank_graph_cg"),
                   torch_through_the_loop=graph_grad("torch", "rerank_graph_cg", through_loop=True),
                   jax_loop_in_the_spec=graph_grad("jax", "rerank_graph_iterated"),
                   torch_loop_in_the_spec=graph_grad("torch", "rerank_graph_iterated"),
                   torch_existing_kernel=graph_grad("torch", "rerank_graph"))
    cg_grad_ok = max(cg_grad.values()) - min(cg_grad.values()) <= 1e-7 * max(1e-3, abs(cg_grad["jax_existing_kernel"]))

    # ---- the update loop: the backend's optimizer against sweep.py's hand-written Adam ----
    import sweep as hand_sweep
    lrs = dict(gen.LEARNING_RATE)
    hand_step = hand_sweep.make_step(jt, int(s["k"]), s["tau"], s["key_weight"], s["key_threshold"], lrs,
                                     s["attend_temperature"], obj)
    hp_t, state = dict(hp), hand_sweep.adam_init(hp)
    steps = 5
    for t in range(1, steps + 1):
        hp_t, state, _, _ = hand_step(hp_t, state, t, jq, jh, jg)
    training = {}
    for backend in ("jax", "torch"):
        ctx = Ctx(backend, json_path, module=gen, data=ctx_args["data"])
        ctx.set_params(gen, params)
        fitted, losses = ar.fit(ctx, gen, [inputs[x](ctx) for x in ("q", "title", "hops", "target")], steps)
        num = lambda v: np.asarray(v.detach().cpu().numpy() if backend == "torch" else v, float)
        training[backend] = dict(
            max_abs_parameter_difference=max(float(np.abs(num(fitted[k]) - np.asarray(hp_t[k])).max())
                                             for k in params),
            loss_first=losses[0], loss_last=losses[-1])
    train_ok = all(v["max_abs_parameter_difference"] <= TOL for v in training.values())

    # ---- static shapes: a spec with a missing col() must be refused by the generator ----
    broken = os.path.join(tmp, "broken_spec.pl")
    open(broken, "w").write(open(os.path.join(HERE, "model_spec.pl")).read().replace(
        "ew(U, A / col(N))", "ew(U, A / N)"))
    r = subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_gen.pl"), "--",
                        broken], capture_output=True, text=True)
    shape_check = dict(broken_spec_refused=r.returncode != 0 and "shape_error" in r.stderr,
                       message=r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else "",
                       inferred=gen.SHAPES)

    # ======================= the trained student on the real data =======================
    real = None
    if a.data and a.ckpt:
        zf, ck = np.load(a.data), np.load(a.ckpt)
        from sweep import split_indices
        te = split_indices(len(zf["q_vec"]), 1)[2][:a.real_items]
        rparent = zf["parent"].astype(int)
        rn = len(rparent)
        rp = {k: np.asarray(ck[k], np.float64) for k in ("key", "val", "mix", "w_embed")}
        rq, rtitle = zf["q_vec"][te].astype(np.float64), zf["title_vec"].astype(np.float64)
        rtarget = zf["true_folder"][te]
        tr = split_indices(len(zf["q_vec"]), 1)[0]
        rcounts = np.bincount(zf["true_folder"][tr], minlength=rn).astype(float)
        hand_k, hand_t = int(ck["meta_k"]), float(ck["meta_attend_t"])
        z64 = np.asarray(hand.logits({k: jnp.asarray(v) for k, v in rp.items()}, jnp.asarray(rq),
                                     jnp.asarray(rtitle), hand_k, hand_t))
        z32 = np.asarray(hand.logits({k: jnp.asarray(ck[k]) for k in rp}, jnp.asarray(zf["q_vec"][te]),
                                     jnp.asarray(zf["title_vec"]), hand_k, hand_t), np.float64)
        rdata, rjson = os.path.join(tmp, "real.pl"), os.path.join(tmp, "real.json")
        sub = a.swi_folders
        write_data(rdata, np.arange(rn), np.arange(1, rn), rparent, dict(
            key=("param", rp["key"]), val=("param", rp["val"]), mix=("param", rp["mix"]),
            w_embed=("param", rp["w_embed"]), item_count=("data", rcounts),
            q=("arg", rq[:2]), title=("arg", rtitle[:sub])), rp["key"].shape[0], rp["key"].shape[1])
        count_by_id[rn] = rcounts
        swi_real = swi(rdata, rjson, ["student_logits(q,title)"])["student_logits(q,title)"]
        rargs = dict(params=rp, data=dict(item_count=rcounts),
                     settings=dict(k=hand_k, attend_temperature=hand_t))
        rhops = hop_distances(rparent, zf["depth"].astype(int), rtarget)
        rin = dict(q=lambda c: c.array(rq), title=lambda c: c.array(rtitle), target=lambda c: c.ints(rtarget),
                   hops=lambda c: c.array(rhops))
        zj = run_backend("jax", rargs, rin, "student_logits(q,title)", rjson)
        zt = run_backend("torch", rargs, rin, "student_logits(q,title)", rjson)
        record("trained student, real data", "student_logits, 64-bit", z64,
               dict(swi=None, jax=zj, torch=zt))
        record("trained student, real data", f"student_logits, SWI on 2 items x {sub} folders",
               z64[:2, :sub], dict(swi=swi_real))
        c32 = lambda b: Ctx(b, rjson, module=gen, dtype="float32", **rargs)
        z32j = np.asarray(gen.student_logits(c32("jax"), c32("jax").array(rq), c32("jax").array(rtitle)), float)
        ct = c32("torch")
        z32t = gen.student_logits(ct, ct.array(rq), ct.array(rtitle)).double().cpu().numpy()
        record("trained student, real data", "student_logits, 32-bit against the 32-bit hand-written",
               z32, dict(jax=z32j, torch=z32t), tol=1e-3)
        RR = cp.Reference(rparent, rcounts)
        sm = np.exp(z64 - z64.max(1, keepdims=True))
        sm = sm / sm.sum(1, keepdims=True)
        rfiled = np.log(np.maximum(RR.laplace(sm, "uniform", "current", True, vals), s["tiny"]))
        fj = run_backend("jax", rargs, rin, "filed(q,title)", rjson)
        ft = run_backend("torch", rargs, rin, "filed(q,title)", rjson)
        record("trained student, real data", "filed: student then re-ranker", rfiled, dict(jax=fj, torch=ft))
        rloss = float(hand.loss({k: jnp.asarray(v) for k, v in rp.items()}, jnp.asarray(rq), jnp.asarray(rhops),
                                jnp.asarray(rtitle), hand_k, s["tau"], s["key_weight"], s["key_threshold"],
                                hand_t, jnp.asarray(rtarget), **obj)[0])
        record("trained student, real data", "training_loss against model.loss", rloss,
               dict(jax=run_backend("jax", rargs, rin, "training_loss(q,title,hops,target)", rjson),
                    torch=run_backend("torch", rargs, rin, "training_loss(q,title,hops,target)", rjson)))
        top = lambda z: np.argsort(-z, 1, kind="stable")[:, :10]
        real = dict(items=len(te), folders=rn, checkpoint=os.path.basename(a.ckpt), k=hand_k,
                    top10_same_jax=bool((top(zj) == top(z64)).all()),
                    top10_same_torch=bool((top(zt) == top(z64)).all()),
                    top10_same_32bit_jax=float((top(z32j) == top(z64)).all(1).mean()),
                    top10_same_32bit_torch=float((top(z32t) == top(z64)).all(1).mean()),
                    hit10_hand=float((np.argsort(-z64, 1)[:, :10] == rtarget[:, None]).any(1).mean()),
                    hit10_filed=float((np.argsort(-fj, 1)[:, :10] == rtarget[:, None]).any(1).mean()))

    ok = all(r["passed"] for r in rows) and order_ok and train_ok and shape_check["broken_spec_refused"] \
        and cg_grad_ok \
        and grad_diff <= 1e-9 * max(1.0, grad_scale) \
        and abs(gradient["d_mix_jax"] - fd) <= 1e-5 * max(1e-3, abs(fd))
    print("\n| Group | Cases | Worst SWI | Worst JAX | Worst PyTorch | Tolerance |")
    print("| --- | --- | --- | --- | --- | --- |")
    for g in dict.fromkeys(r["group"] for r in rows):
        rs = [r for r in rows if r["group"] == g]
        cell = lambda w: f"{worst[(g, w)]:.1e}" if (g, w) in worst else "not run"
        print(f"| {g} | {len(rs)} | {cell('swi')} | {cell('jax')} | {cell('torch')} | "
              f"{max(r['tolerance'] for r in rs):.0e} |")
    for r in rows:
        if not r["passed"]:
            print("FAILED:", r)
    print(f"\ngradient of the joined loss: JAX against PyTorch, largest difference {grad_diff:.1e} "
          f"(largest entry {grad_scale:.2e}); d/d(mix) {gradient['d_mix_jax']:+.8e}, "
          f"finite difference {fd:+.8e}")
    for b, v in training.items():
        print(f"update loop, {steps} Adam steps with projection, {b}: largest parameter difference from "
              f"sweep.py's hand-written step {v['max_abs_parameter_difference']:.1e}; "
              f"loss {v['loss_first']:.6f} -> {v['loss_last']:.6f}")
    print("gradient with respect to the edge exponent, through the graph solve: "
          + ", ".join(f"{k_} {v_:+.10e}" for k_, v_ in cg_grad.items()))
    print(f"shape check: broken spec refused: {shape_check['broken_spec_refused']}; {shape_check['message']}")
    if real:
        print("real data:", json.dumps(real))
    print("PASS" if ok else "FAIL")
    if a.out:
        json.dump(dict(passed=ok, ordering_from_declaration=order_ok, gradient=gradient, real=real,
                       training=training, shape_check=shape_check, graph_solve_gradient=cg_grad,
                       worst={f"{g}: {w}": v for (g, w), v in worst.items()}, results=rows,
                       spec_hash=gen.SPEC_HASH), open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
