#!/usr/bin/env python3
"""Frozen e5 vs. query-only e5 adaptation, both with the hop teacher.

dot's plan (Dec 19): keep the 64-head, k = 12 student, its KL objective
and the candidate set fixed, and change one thing: the top N blocks of
the *query* tower of e5-base-v2 train together with the student. The
folder tower is a separate, frozen copy of the same snapshot: folder
vectors come from the fixture (`passage:` prefix) and never change.
N = 0 is the frozen control, run in this same trainer.

Speed and memory: the frozen lower layers run once. Their output for
every query (the hidden states entering the first trainable block, plus
the attention mask) is cached in host memory, so each step runs only the
trainable blocks, then masked mean pooling and L2 normalization, as in
build_data_encoders.py. Pooled query vectors for held-out and test items
are recomputed after every epoch.

The student is a line-by-line PyTorch port of model.py (logits, KL,
key-overlap penalty, projection) with sweep.py's initialization (keys and
values from spherical k-means on the frozen training query vectors) and
its Adam settings. Encoder parameters get AdamW at --lr-encoder.

Selection: the epoch with the best held-out hit@10 (and hit@50), as in
the encoder follow-up; held-out KL is reported too. Per-test-item ranks
are saved in the same layout as sweep.py --save-ranks, so
compare_ranks.py pairs this with ranks_encoder_fresh_e5.npz or with this
trainer's own frozen control.

  python3 unfreeze_e5.py --data e5.npz --wordnet-noun data.noun \
      --trainable-blocks 1 --seeds 1 2 3 --epochs 100 --device cuda \
      --out results_unfreeze_e5_b1.json --save-ranks ranks_unfreeze_e5_b1.npz

Teachers (dot's plan for the absorption test, Dec 20). The default is
the sweeps' hop teacher softmax(-hops / tau) at the student's tau.
--teacher absorption uses lam (L + lam I)^-1 e_s on the folder tree, as
in target_check.py (uniform leak --abs-lam, edge exponent --abs-alpha),
optionally times a size prior (--prior degree or items, ^--prior-gamma;
items counts training items only), renormalized. --match-absorption-mass
keeps the hop teacher but fits its temperature on training rows so its
mean mass on the true folder equals the absorption teacher's; the
student's temperature (--tau) never changes. KL is always against the
teacher used for training, so KL values are comparable only within one
teacher; compare teachers by recall.

--smoke runs a few real optimizer steps at the largest batch and prints
peak GPU memory, for sizing before a real run.
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from build_data import definition, load_nouns, subtree
from build_data_encoders import folder_texts

ATTEND_TEMPERATURE = 0.1
CLIP_EPS = 1.0e-6
MODEL_ID = "intfloat/e5-base-v2"


# Copied from sweep.py, which imports JAX; this script runs without it.
# check_unfreeze_parity.py checks that the copies agree with sweep.py.
RECALL_AT = (1, 5, 10, 25, 50, 100, 120)     # true folder within the top N


def split_disjoint_test(n, split_seed, exclude_seeds):
    """A fresh split whose test items appear in no earlier split's test or
    held-out set (seed 0's and those of exclude_seeds). Test items are drawn
    first from that unseen pool, held-out items next from the rest of the
    pool, and every other item trains. Sizes match split_indices."""
    perm = np.random.default_rng(0).permutation(n)
    n_tr, n_ho = int(0.8 * n), int(0.1 * n)
    n_te = n - n_tr - n_ho
    seen = set(perm[n_tr:].tolist())                       # seed 0's held-out and test
    for s in exclude_seeds:
        _, ho, te = split_indices(n, s)
        seen |= set(ho.tolist()) | set(te.tolist())
    pool = np.array([i for i in perm[:n_tr] if i not in seen])
    if len(pool) < n_te + n_ho:
        raise SystemExit("not enough unseen items for a disjoint test set")
    pool = np.random.default_rng(split_seed).permutation(pool)
    te, ho = pool[:n_te], pool[n_te:n_te + n_ho]
    used = set(te.tolist()) | set(ho.tolist())
    tr = np.array([i for i in perm if i not in used])
    return tr, ho, te


def hop_table(parent, depth):
    """Exact tree hops between every pair of folders, int8 [F, F]."""
    n, h = len(parent), int(depth.max()) + 1
    anc = np.full((n, h), -1, dtype=np.int32)       # anc[f, d] = ancestor at depth d
    for f in range(n):                              # folders are in BFS order
        if parent[f] >= 0:
            anc[f] = anc[parent[f]]
        anc[f, depth[f]] = f
    hops = np.zeros((n, n), dtype=np.int8)
    for s in range(0, n, 256):
        a = anc[s:s + 256, None, :]
        shared = ((a == anc[None, :, :]) & (a >= 0)).sum(-1)     # includes the root
        lca_depth = shared - 1
        hops[s:s + 256] = depth[s:s + 256, None] + depth[None, :] - 2 * lca_depth
    return hops


def split_indices(n, split_seed=0):
    """(train, held-out, test) item indices, 80/10/10.

    split_seed 0 is the split every earlier run used. Any other seed is a
    fresh split: its held-out and test items are drawn only from the
    original training items, which no evaluation or choice has looked at.
    The original held-out and test items go into its training set.
    """
    perm = np.random.default_rng(0).permutation(n)
    n_tr, n_ho = int(0.8 * n), int(0.1 * n)
    n_te = n - n_tr - n_ho
    if split_seed == 0:
        return perm[:n_tr], perm[n_tr:n_tr + n_ho], perm[n_tr + n_ho:]
    pool = np.random.default_rng(split_seed).permutation(perm[:n_tr])
    return (np.concatenate([pool[n_te + n_ho:], perm[n_tr:]]),
            pool[n_te:n_te + n_ho], pool[:n_te])


def spherical_kmeans(x, m, seed, iters=25):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), m, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(x @ c.T, axis=1)
        sums = np.zeros_like(c)
        np.add.at(sums, assign, x)
        empty = np.linalg.norm(sums, axis=1) == 0
        sums[empty] = x[rng.choice(len(x), int(empty.sum()), replace=False)]
        c = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    return c.astype(np.float32)


# ---------------------------------------------------------------- student
def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def student_logits(p, q, title, k):
    """model.logits: frozen-baseline when k == 0."""
    if k:
        cos = q @ unit(p["key"]).T
        top_cos, idx = torch.topk(cos, k, dim=-1)        # ties: torch order, as close as JAX's
        w = torch.softmax(top_cos / ATTEND_TEMPERATURE, dim=-1)
        attended = torch.einsum("bk,bkd->bd", w, p["val"][idx])
        q = q + p["mix"] * attended
    cos = unit(q) @ title.T
    return p["w_embed"] * torch.log(torch.clamp((1.0 + cos) / 2.0, min=CLIP_EPS))


def query_kl(s, hops, tau):
    lt = torch.log_softmax(-hops / tau, dim=-1)
    ls = torch.log_softmax(s / tau, dim=-1)
    return (lt.exp() * (lt - ls)).sum(-1)


def kl_to_teacher(s, log_t, tau):
    """KL(teacher || student) with the teacher given as log-probabilities;
    the student's temperature tau stays as in query_kl."""
    ls = torch.log_softmax(s / tau, dim=-1)
    return (log_t.exp() * (log_t - ls)).sum(-1)


def tree_laplacian(parent, conductance):
    """Weighted Laplacian of the folder tree (child f >= 1 to parent[f])."""
    import scipy.sparse as sp
    n, child = len(parent), np.arange(1, len(parent))
    adj = sp.coo_matrix((conductance, (child, parent[1:])), shape=(n, n))
    adj = (adj + adj.T).tocsc()
    return sp.diags(np.asarray(adj.sum(0)).ravel()) - adj


def absorption_table(parent, lam, alpha):
    """P(f | source s) = lam (L + lam I)^-1 e_s on the folder tree, edge
    conductance form^(-alpha/2) as in target_check.py; rows are sources."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    n = len(parent)
    degree = (np.bincount(parent[1:], minlength=n) + (parent >= 0)).astype(float)
    child = np.arange(1, n)
    form = (degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2)
    c = form ** (-alpha / 2)
    lu = spla.splu((tree_laplacian(parent, c / c.mean()) + sp.diags(np.full(n, lam))).tocsc())
    return (lam * lu.solve(np.eye(n))).T, degree        # symmetric matrix: row s = column s


def hop_mass_on_true(hops_rows, tau):
    """Mean softmax(-hops / tau) mass on the source itself (hops 0) over rows."""
    return float(np.mean(1.0 / np.exp(-hops_rows / tau).sum(1)))


def build_teacher(a, z, tr):
    """Teacher log-probabilities, one row per true folder [F, F] float32, and
    a record of how it was made. Default: the hop teacher at the student's tau."""
    parent, depth, g = z["parent"], z["depth"], np.asarray(z["true_folder"])
    hops = np.asarray(hop_table(parent, depth)).astype(np.float64)
    info = dict(teacher=a.teacher, prior=a.prior)
    absorb = None
    if a.teacher == "absorption" or a.match_absorption_mass:
        absorb, degree = absorption_table(parent, a.abs_lam, a.abs_alpha)
        info.update(abs_lam=a.abs_lam, abs_alpha=a.abs_alpha,
                    row_sum_min=float(absorb.sum(1).min()), row_sum_max=float(absorb.sum(1).max()))
    if a.teacher == "absorption":
        t = absorb
        if a.prior != "none":
            w = degree if a.prior == "degree" else 1.0 + np.bincount(g[tr], minlength=len(parent))
            t = t * (w ** a.prior_gamma)[None, :]                # items: training items only
            t = t / t.sum(1, keepdims=True)
            info["prior_gamma"] = a.prior_gamma
        log_t = np.log(np.maximum(t, 1e-300))
    else:
        if a.prior != "none":
            raise SystemExit("--prior applies to the absorption teacher only")
        tau_t = a.teacher_tau if a.teacher_tau is not None else a.tau
        if a.match_absorption_mass:
            # fit the hop teacher's temperature on training rows so its mean mass on
            # the true folder equals the absorption teacher's (student tau unchanged)
            target = float(np.mean(absorb[g[tr], g[tr]]))
            rows = hops[g[tr]]
            lo, hi = 1e-3, 1e3
            for _ in range(100):                                  # mass falls as tau grows
                mid = np.sqrt(lo * hi)
                lo, hi = (mid, hi) if hop_mass_on_true(rows, mid) > target else (lo, mid)
            tau_t = float(np.sqrt(lo * hi))
            info.update(matched_absorption_mass=target)
        x = -hops / tau_t
        log_t = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
        info["teacher_tau"] = tau_t
    p_true = np.exp(log_t[g[tr], g[tr]])
    info["train_mass_on_true_mean"] = float(p_true.mean())
    return log_t.astype(np.float32), info


def key_overlap(p, q, k, threshold):
    idx = torch.topk(q @ unit(p["key"]).T, k, dim=-1)[1]
    u = unit(p["key"][idx])
    gram = torch.einsum("bid,bjd->bij", u, u)
    over = torch.clamp(gram - threshold, min=0.0) ** 2
    return torch.triu(over, diagonal=1).sum((-2, -1))


def true_rank(s, g):
    own = s.gather(1, g[:, None])
    index = torch.arange(s.shape[-1], device=s.device)[None, :]
    ahead = (s > own) | ((s == own) & (index < g[:, None]))
    return 1 + ahead.sum(-1)


@torch.no_grad()
def project(p):
    p["w_embed"].clamp_(min=0.0)
    if "val" in p:
        p["val"].copy_(unit(p["val"]))


# ---------------------------------------------------------------- encoder
def task_from_wordnet(wordnet_noun, root, folder_text_mode="title", def_fraction=1.0, def_seed=0):
    """Rebuild the task exactly as build_data_encoders.py does: ordered IDs,
    tree arrays, the unprefixed texts and their digest."""
    syn = load_nouns(wordnet_noun)
    nodes, kids = subtree(syn, root)
    folders = [n for n in nodes if n in kids]            # breadth-first order
    leaves = [n for n in nodes if n not in kids]
    row = {f: i for i, f in enumerate(folders)}
    parent = np.full(len(folders), -1, dtype=np.int32)
    depth = np.zeros(len(folders), dtype=np.int32)
    for f in folders[1:]:
        parent[row[f]] = row[syn[f][2][0]]
        depth[row[f]] = depth[parent[row[f]]] + 1
    true_folder = np.array([row[syn[q][2][0]] for q in leaves], dtype=np.int32)
    folder_text, _ = folder_texts(syn, folders, folder_text_mode, def_fraction, def_seed)
    query_text = [", ".join(syn[q][0]) + ": " + definition(syn[q][1]) for q in leaves]
    digest = hashlib.sha256(json.dumps([folder_text, query_text]).encode()).hexdigest()
    return dict(folder_id=folders, query_id=leaves, parent=parent, depth=depth,
                true_folder=true_folder, query_text=query_text, text_sha256=digest)


def check_fixture(z, task, root):
    """Every ordered ID, tree array and the text digest must match the fixture,
    so cached rows line up with the fixture's vectors and labels."""
    bad = []
    if str(z["root"]) != root:
        bad.append("root")
    for k in ("folder_id", "query_id"):
        if [str(x) for x in z[k]] != task[k]:
            bad.append(k)
    for k in ("parent", "depth", "true_folder"):
        if not np.array_equal(np.asarray(z[k]), task[k]):
            bad.append(k)
    if str(z["text_sha256"]) != task["text_sha256"]:
        bad.append("text_sha256")
    if len(z["q_vec"]) != len(task["query_id"]) or len(z["title_vec"]) != len(task["folder_id"]):
        bad.append("vector rows")
    if bad:
        raise SystemExit("fixture does not match the WordNet task: " + ", ".join(bad))


class QueryTower(torch.nn.Module):
    """e5's top blocks over cached inputs, then masked mean + L2."""

    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, hidden, mask):
        ext = (1.0 - mask[:, None, None, :].to(hidden.dtype)) * torch.finfo(hidden.dtype).min
        for layer in self.layers:
            out = layer(hidden, attention_mask=ext)
            hidden = out[0] if isinstance(out, tuple) else out
        m = mask[:, :, None].to(hidden.dtype)
        pooled = (hidden * m).sum(1) / m.sum(1)
        return F.normalize(pooled.float(), dim=-1)


def build_cache(texts, n_train_blocks, device, revision, batch=64, max_tokens=256):
    """Hidden states entering the first trainable block, per query (CPU, fp16).

    About 21k queries x ~30 tokens x 768 x 2 bytes: roughly 1 GB of host RAM.
    """
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    enc = AutoModel.from_pretrained(MODEL_ID, revision=revision).to(device).eval()
    n_layers = len(enc.encoder.layer)
    cut = n_layers - n_train_blocks
    cache = [None] * len(texts)
    with torch.inference_mode():
        for s in range(0, len(texts), batch):
            b = tok(texts[s:s + batch], padding=True, truncation=True,
                    max_length=max_tokens, return_tensors="pt").to(device)
            out = enc(**b, output_hidden_states=True)
            h = out.hidden_states[cut]                      # input to layer `cut`
            for i in range(h.shape[0]):
                n = int(b["attention_mask"][i].sum())
                cache[s + i] = h[i, :n].half().cpu()        # fp16 in host RAM; re-padded per batch
    tower = QueryTower([enc.encoder.layer[i] for i in range(cut, n_layers)])
    for p in tower.parameters():
        p.requires_grad_(True)
    del enc
    return cache, tower


def pad_batch(cache, idx, device):
    rows = [cache[i] for i in idx]
    n = max(r.shape[0] for r in rows)
    d = rows[0].shape[1]
    h = torch.zeros(len(rows), n, d)
    m = torch.zeros(len(rows), n, dtype=torch.long)
    for j, r in enumerate(rows):
        h[j, :r.shape[0]] = r.float()
        m[j, :r.shape[0]] = 1
    return h.to(device), m.to(device)


# ---------------------------------------------------------------- training
def run_one(a, seed, z, cache, make_tower, split, device, teacher_log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, ho, te = split
    title = torch.as_tensor(z["title_vec"], device=device)
    g_all = torch.as_tensor(z["true_folder"], device=device, dtype=torch.long)
    teacher = torch.as_tensor(teacher_log, device=device)
    tower = make_tower()
    if tower is not None:
        tower.to(device).train()

    def encode(idx, grad):
        if tower is None:
            return torch.as_tensor(z["q_vec"][idx], device=device)
        out = []
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            for s in range(0, len(idx), a.eval_batch if not grad else len(idx)):
                h, m = pad_batch(cache, idx[s:s + (a.eval_batch if not grad else len(idx))], device)
                out.append(tower(h, m))
        return torch.cat(out)

    # init exactly as sweep.py: keys and values from the frozen training vectors
    cent = spherical_kmeans(z["q_vec"][tr], a.heads, seed)
    p = {"w_embed": torch.tensor(1.0, device=device), "mix": torch.tensor(0.0, device=device),
         # separate copies: as_tensor on the CPU would make key and val share cent's memory
         "key": torch.tensor(cent, device=device), "val": torch.tensor(cent, device=device)}
    for v in p.values():
        v.requires_grad_(True)
    groups = [{"params": [p["w_embed"], p["mix"]], "lr": a.lr_scalar},
              {"params": [p["key"], p["val"]], "lr": a.lr_table}]
    opt = torch.optim.Adam(groups, betas=(0.9, 0.999), eps=1e-8)
    opt_enc = (torch.optim.AdamW(tower.parameters(), lr=a.lr_encoder, weight_decay=a.weight_decay)
               if tower is not None else None)

    def evaluate(idx):
        if tower is not None:
            tower.eval()
        with torch.no_grad():
            q = encode(idx, grad=False)
            g = g_all[idx]
            kl, ranks = [], []
            for s in range(0, len(idx), 512):
                sc = student_logits(p, q[s:s + 512], title, a.k)
                kl.append(kl_to_teacher(sc, teacher[g[s:s + 512]], a.tau))
                ranks.append(true_rank(sc, g[s:s + 512]))
            kl, ranks = torch.cat(kl), torch.cat(ranks).cpu().numpy().astype(np.int32)
        if tower is not None:
            tower.train()
        return float(kl.mean()), ranks

    def recall(ranks):
        return {str(n): float((ranks <= n).mean()) for n in RECALL_AT}

    kl0, r0 = evaluate(ho)
    best = {"kl": (kl0, 0, None), **{f"hit{n}": (recall(r0)[str(n)], 0, None) for n in a.select_hits}}
    snapshots = {}

    def snap():
        state = {k: v.detach().clone() for k, v in p.items()}
        enc = ({k: v.detach().clone() for k, v in tower.state_dict().items()}
               if tower is not None else None)
        return state, enc

    snapshots = {name: snap() for name in best}
    curve, t0, steps = [], time.time(), 0
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(tr)
        for s in range(0, len(order) - a.batch + 1, a.batch):
            b = order[s:s + a.batch]
            steps += 1
            opt.zero_grad()
            if opt_enc:
                opt_enc.zero_grad()
            loss_sum = 0.0
            for m0 in range(0, len(b), a.micro_batch):         # gradient accumulation
                mb = b[m0:m0 + a.micro_batch]
                q = encode(mb, grad=tower is not None)
                sc = student_logits(p, q, title, a.k)
                g = g_all[mb]
                kl = kl_to_teacher(sc, teacher[g], a.tau).mean()
                pen = key_overlap(p, q, a.k, a.threshold).mean() if a.lam else 0.0
                loss = (kl + a.lam * pen) * len(mb) / len(b)
                loss.backward()
                loss_sum += loss.item()
            opt.step()
            if opt_enc:
                opt_enc.step()
            project(p)
            if a.smoke and steps >= a.smoke:
                return dict(seed=seed, smoke_steps=steps, loss=loss_sum,
                            peak_gib=(torch.cuda.max_memory_allocated() / 2 ** 30
                                      if device.startswith("cuda") else None)), {}
        kl_h, r_h = evaluate(ho)
        rec = recall(r_h)
        curve.append(dict(epoch=epoch, held_kl=round(kl_h, 4),
                          held_hit10=round(rec["10"], 4), held_hit50=round(rec["50"], 4)))
        if kl_h < best["kl"][0]:
            best["kl"] = (kl_h, epoch, None)
            snapshots["kl"] = snap()
        for n in a.select_hits:
            if rec[str(n)] > best[f"hit{n}"][0]:
                best[f"hit{n}"] = (rec[str(n)], epoch, None)
                snapshots[f"hit{n}"] = snap()
        print(json.dumps(dict(seed=seed, **curve[-1], secs=round(time.time() - t0))), flush=True)

    result, ranks = dict(seed=seed, trainable_blocks=a.trainable_blocks, steps=steps,
                         train_secs=round(time.time() - t0, 1), held_curve=curve), {}
    for name, (val, epoch, _) in best.items():
        state, enc = snapshots[name]
        with torch.no_grad():
            for k_, v in state.items():
                p[k_].copy_(v)
            if tower is not None and enc is not None:
                tower.load_state_dict(enc)
        kl_t, r_t = evaluate(te)
        ranks[name] = r_t
        result[name] = dict(epoch=epoch, held=val, test_kl=kl_t, test_recall=recall(r_t),
                            mix=p["mix"].item(), w_embed=p["w_embed"].item())
    if device.startswith("cuda"):
        result["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return result, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="e5 fixture from build_data_encoders.py")
    ap.add_argument("--wordnet-noun", required=True, help="to rebuild the query texts")
    ap.add_argument("--root", default="00003553")
    ap.add_argument("--revision", default="f52bf8ec8c7124536f0efb74aca902b2995e5bcd")
    ap.add_argument("--trainable-blocks", type=int, default=1, help="0 = frozen control")
    ap.add_argument("--split-seed", type=int, default=2)
    ap.add_argument("--disjoint-test-from", type=int, nargs="*",
                    help="draw test (and held-out) items unseen by split 0 and these split "
                         "seeds' held-out and test sets")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--tau", type=float, default=1.0, help="student temperature (and the hop teacher's by default)")
    ap.add_argument("--teacher", choices=("hop", "absorption"), default="hop")
    ap.add_argument("--teacher-tau", type=float, help="hop teacher temperature (default: --tau)")
    ap.add_argument("--match-absorption-mass", action="store_true",
                    help="hop teacher: fit its temperature on training rows to the absorption "
                         "teacher's mean mass on the true folder")
    ap.add_argument("--abs-lam", type=float, default=3.0, help="absorption: uniform leak")
    ap.add_argument("--abs-alpha", type=float, default=2.0, help="absorption: edge exponent")
    ap.add_argument("--prior", choices=("none", "degree", "items"), default="none",
                    help="absorption: multiply by degree^g or (1 + training items)^g, renormalize")
    ap.add_argument("--prior-gamma", type=float, default=0.25)
    ap.add_argument("--lam", type=float, default=1.0, help="key-overlap penalty weight")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--lr-scalar", type=float, default=0.05)
    ap.add_argument("--lr-table", type=float, default=3e-4)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--select-hits", type=int, nargs="*", default=[10, 50])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", type=int, default=0, help="stop after this many steps; report memory")
    ap.add_argument("--folder-text", choices=("title", "title_def"), default="title",
                    help="the folder text the fixture was built with (build_data_encoders.py "
                         "--folder-text); checked through the text digest")
    ap.add_argument("--def-fraction", type=float, default=1.0,
                    help="the --def-fraction the fixture was built with (title_def only)")
    ap.add_argument("--def-seed", type=int, default=0,
                    help="the --def-seed the fixture was built with")
    ap.add_argument("--check-only", action="store_true",
                    help="check the fixture (and the cached path over every query), then stop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-ranks")
    a = ap.parse_args()

    z = dict(np.load(a.data))
    task = task_from_wordnet(a.wordnet_noun, a.root, a.folder_text, a.def_fraction, a.def_seed)
    if "folder_text_mode" in z and str(z["folder_text_mode"]) != a.folder_text:
        raise SystemExit(f"fixture folder text is {z['folder_text_mode']}, not {a.folder_text}")
    for key, want in (("def_fraction", a.def_fraction), ("def_seed", a.def_seed)):
        if key in z and float(z[key]) != float(want):
            raise SystemExit(f"fixture {key} is {z[key]}, not {want}")
    check_fixture(z, task, a.root)
    texts = ["query: " + t for t in task["query_text"]]
    check = dict(fixture="ids, tree arrays and text digest match", queries=len(texts),
                 text_sha256=task["text_sha256"])
    print("fixture check:", json.dumps(check), flush=True)
    split = (split_disjoint_test(len(z["q_vec"]), a.split_seed, a.disjoint_test_from)
             if a.disjoint_test_from is not None else split_indices(len(z["q_vec"]), a.split_seed))
    cache, tower0 = (None, None)
    if a.trainable_blocks:
        t0 = time.time()
        cache, tower0 = build_cache(texts, a.trainable_blocks, a.device, a.revision)
        init_state = {k: v.detach().clone() for k, v in tower0.state_dict().items()}
        # the cached path must reproduce the fixture's frozen vector for every query
        tower0.to(a.device).eval()
        cos = []
        with torch.no_grad():
            for s in range(0, len(texts), a.eval_batch):
                chk = np.arange(s, min(s + a.eval_batch, len(texts)))
                h, m = pad_batch(cache, chk, a.device)
                cos.append((tower0(h, m).cpu().numpy() * z["q_vec"][chk]).sum(1))
        cos = np.concatenate(cos)
        check.update(cache_rows_checked=int(len(cos)), cache_cosine_min=float(cos.min()))
        print(f"cache built in {time.time() - t0:.0f}s; cached path vs fixture cosine over "
              f"all {len(cos)} queries: min {cos.min():.6f}", flush=True)
        if not (np.isfinite(cos).all() and cos.min() >= 0.999):    # NaN fails too
            raise SystemExit("cached query path does not reproduce the fixture's vectors")

        def make_tower():
            tower0.load_state_dict(init_state)
            return tower0
    else:
        def make_tower():
            return None

    if a.check_only:
        json.dump(dict(args=vars(a), model=MODEL_ID, check=check), open(a.out, "w"), indent=1)
        return
    teacher_log, teacher_info = build_teacher(a, z, split[0])
    print("teacher:", json.dumps(teacher_info), flush=True)
    rows, ranks = [], {}
    for seed in a.seeds:
        if a.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        row, r = run_one(a, seed, z, cache, make_tower, split, a.device, teacher_log)
        print(json.dumps({k: v for k, v in row.items() if k != "held_curve"}), flush=True)
        rows.append(row)
        if a.smoke:
            break
        for sel, v in r.items():
            ranks[f"h{a.heads}_k{a.k}_lam{a.lam}_s{seed}_{sel}"] = v
    json.dump(dict(args=vars(a), model=MODEL_ID, text_sha256=task["text_sha256"], check=check, teacher=teacher_info,
                   peak_gib_note="torch.cuda.max_memory_allocated per seed, reset after the "
                                 "query cache is built (cache in host RAM); not total VRAM",
                   rows=rows),
              open(a.out, "w"), indent=1)
    if a.save_ranks and ranks:
        np.savez_compressed(a.save_ranks, test_items=split[2], **ranks)


if __name__ == "__main__":
    main()
