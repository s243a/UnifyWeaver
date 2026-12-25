#!/usr/bin/env python3
"""e5's top query block and a filing softmax, trained together (counts only).

#4560 kept e5 frozen and tuned one number, the title/cloud weight. This
script asks how much a learned scorer adds (A1), and how much more one
trained top block of e5's *query* tower adds on top of it (A2), on the same
held-out bookmarks. Plan and dot's review: README, "Joint training".

Split. #4560's outer split exactly (``split_groups``: URL groups,
``sha256(seed:key) < test_frac`` held out). Inside the training side, URL
groups with ``sha256(val:seed:key) < val_frac`` form the validation set;
the rest is the *fit* side. Everything the scorer sees (folder clouds,
placement counts, neighbour features, tuned weights) comes from fit groups
only. Validation picks the epoch; held-out rows are scored once, after the
best validation state is restored.

Towers. Folder titles and the bookmark titles that make the clouds are
``passage:`` vectors from the frozen snapshot (sentence-transformers, as in
#4560), computed once. Only the query tower's top block trains: the hidden
states entering it are cached once per query in host RAM, so a step runs one
block, then masked mean pooling and L2 normalisation.

Scorer. A softmax over every folder with logit

    b_t*t + b_c*c + b_h*h + b_nc*nb_c + b_nt*nb_t + b_n*log(1 + n)

  t     cos(query, folder title)
  c     cos(query, folder cloud) where the folder has a cloud, else t
        (#4560's fallback, so the initial score is exactly its mix / T)
  h     1 where the folder has a cloud, else 0
  nb_c  the largest c among the folder's 1-hop neighbours that have a cloud;
        the folder's own c when none has one
  nb_t  the largest t among the folder's 1-hop neighbours; the folder's own t
        when it has none
  n     fit placements in the folder

For a fit query, its whole URL group is taken out of every cloud, count and
neighbour feature first (a cloud emptied that way counts as missing).
Initialised at b_t = (1 - w)/T, b_c = w/T, the rest 0, with w tuned on fit
groups. Loss: cross-entropy on the recorded folder (exact placement).

Arms per split seed:
  A0      #4560's tuned mix, all outer-training groups (historical parity)
  A0m     the same mix rule on fit-only clouds, w tuned on fit hit@50 and,
          separately, hit@10 (the matched baseline)
  A1      learned scorer on frozen e5 (the cached path with no training)
  A2      learned scorer and the top query block, trained jointly

Ranks use #4560's rule: 1 + folders scoring strictly higher + ties with a
lower folder index. Paired differences resample whole URL groups.

PRIVACY: aggregate counts only. No title, URL, id or per-bookmark row is
written or printed, and no trained weight is saved (the best state is kept
in memory only). The export stays off GitHub.

  HF_HUB_OFFLINE=1 python3 joint_softmax.py EXPORT.rdf --device cuda \
      --revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd \
      --parity-json results_export_heldout.json --seed 0 \
      --out results_export_joint.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_heldout import (WEIGHTS, run_split, score_queries,  # noqa: E402
                               split_groups)
from topk_coverage import KS, load_encoder, parse_export  # noqa: E402

MODEL_ID = "intfloat/e5-base-v2"
FEATURES = ("t", "c", "h", "nb_c", "nb_t", "log1p_n")


# ---- splits ---------------------------------------------------------------

def group_key(titled, i):
    u = titled[i][2]
    return f"url:{u}" if u else f"row:{i}"


def split_fit_val(titled, held, seed, val_frac):
    """Fit and validation masks over training placements, by URL group."""
    val = np.zeros(len(titled), dtype=bool)
    for i in np.flatnonzero(~held):
        h = hashlib.sha256(f"val:{seed}:{group_key(titled, i)}".encode()).digest()
        val[i] = int.from_bytes(h[:8], "big") / 2.0**64 < val_frac
    return ~held & ~val, val


def group_ids(titled, idx):
    """Dense URL-group id per row of idx (for paired resampling)."""
    seen: dict[str, int] = {}
    return np.array([seen.setdefault(group_key(titled, i), len(seen)) for i in idx])


# ---- hierarchy ------------------------------------------------------------

def neighbour_edges(f_ids, parent):
    """Directed edges (src, dst) for every 1-hop neighbour pair, both ways."""
    index = {f: i for i, f in enumerate(f_ids)}
    src, dst = [], []
    for child, par in parent.items():
        if child in index and par in index and child != par:
            a, b = index[child], index[par]
            src += [a, b]
            dst += [b, a]
    return np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)


# ---- cloud store with per-query URL-group removal ---------------------------

class Clouds:
    """Fit-only folder clouds, counts, and per-query removals.

    ``removals(i)`` lists (folder, summed passage vector, count) for every fit
    placement sharing row i's URL group. Non-fit queries remove nothing.
    """

    def __init__(self, D, true_idx, fit, titled, nf):
        self.nf = nf
        Df = D.astype(np.float64)
        self.S = np.zeros((nf, D.shape[1]))
        np.add.at(self.S, true_idx[fit], Df[fit])
        self.n = np.bincount(true_idx[fit], minlength=nf).astype(np.int64)
        self._D, self._true, self._fit, self._titled = Df, true_idx, fit, titled
        self._groups: dict[str, list[int]] = {}
        for i in np.flatnonzero(fit):
            self._groups.setdefault(group_key(titled, i), []).append(int(i))

    def removals(self, i):
        if not self._fit[i]:
            return []
        drop: dict[int, list] = {}
        for q in self._groups[group_key(self._titled, i)]:
            f = int(self._true[q])
            v, c = drop.get(f, (0.0, 0))
            drop[f] = (v + self._D[q], c + 1)
        return [(f, v, c) for f, (v, c) in drop.items()]

    def mask_fn(self):
        """The ``mask_by_url`` callback for calibrate_heldout.score_queries."""
        return self.removals


# ---- the scorer (torch) -----------------------------------------------------

def _torch():
    import torch
    return torch


def unit_t(x):
    torch = _torch()
    nrm = x.norm(dim=-1, keepdim=True)
    return torch.where(nrm > 0, x / torch.where(nrm > 0, nrm, torch.ones_like(nrm)),
                       torch.zeros_like(x))


class Scorer:
    """Holds the frozen folder side on a device and builds feature tensors."""

    def __init__(self, P, clouds, edges, device):
        torch = _torch()
        self.torch = torch
        self.dtype = torch.float64      # as score_queries: title cos in fp32, the rest fp64
        self.device = device
        self.P = torch.as_tensor(P, dtype=torch.float32, device=device)
        self.S = torch.as_tensor(clouds.S, dtype=self.dtype, device=device)
        self.C = unit_t(self.S)
        self.n = torch.as_tensor(clouds.n, dtype=self.dtype, device=device)
        self.src = torch.as_tensor(edges[0], device=device)
        self.dst = torch.as_tensor(edges[1], device=device)
        self.clouds = clouds
        self.nf = P.shape[0]

    def _nb_max(self, vals, ok, own):
        """Max of vals over 1-hop neighbours where ok; own value when none."""
        torch = self.torch
        b = vals.shape[0]
        neg = torch.full_like(vals[:, self.src], float("-inf"))
        cand = torch.where(ok[:, self.src], vals[:, self.src], neg)
        out = torch.full((b, self.nf), float("-inf"), dtype=vals.dtype, device=vals.device)
        out = out.scatter_reduce(1, self.dst.expand(b, -1), cand, reduce="amax",
                                 include_self=True)
        return torch.where(torch.isfinite(out), out, own)

    def features(self, q, rows):
        """Feature stack [B, F, 6] for query vectors q of placement rows."""
        torch = self.torch
        t = (q.float() @ self.P.T).to(self.dtype)
        q = q.to(self.dtype)
        c = q @ self.C.T
        n = self.n.expand(q.shape[0], -1).clone()
        rr, ff, vv, cc = [], [], [], []
        for j, i in enumerate(rows):
            for f, v, k in self.clouds.removals(int(i)):
                rr.append(j)
                ff.append(f)
                vv.append(v)
                cc.append(k)
        if rr:
            rr_t = torch.as_tensor(rr, device=q.device)
            ff_t = torch.as_tensor(ff, device=q.device)
            v_t = torch.as_tensor(np.stack(vv), dtype=self.dtype, device=q.device)
            left = self.S[ff_t] - v_t
            cnew = (q[rr_t] * unit_t(left)).sum(-1)
            c = c.index_put((rr_t, ff_t), cnew)
            n = n.index_put((rr_t, ff_t), n[rr_t, ff_t] - torch.as_tensor(
                cc, dtype=self.dtype, device=q.device))
        has = n > 0
        c_eff = torch.where(has, c, t)
        nb_c = self._nb_max(c_eff, has, c_eff)
        nb_t = self._nb_max(t, torch.ones_like(has), t)
        return torch.stack([t, c_eff, has.to(self.dtype), nb_c, nb_t,
                            torch.log1p(n.clamp(min=0))], dim=-1)

    def logits(self, q, rows, beta):
        return self.features(q, rows) @ beta


def init_beta(w, inv_temp, device=None):
    torch = _torch()
    b = torch.zeros(len(FEATURES), dtype=torch.float64, device=device)
    b[0] = (1.0 - w) * inv_temp
    b[1] = w * inv_temp
    return b


def true_rank_t(sc, t):
    """#4560's rank rule on a torch score matrix."""
    torch = _torch()
    if not torch.isfinite(sc).all():
        raise SystemExit("non-finite folder score")      # NaN at the target would read as rank 1
    st = sc.gather(1, t[:, None])
    cols = torch.arange(sc.shape[1], device=sc.device)[None, :]
    return 1 + (sc > st).sum(1) + ((sc == st) & (cols < t[:, None])).sum(1)


# ---- e5 query tower over cached hidden states -------------------------------

def make_query_tower(layers):
    """e5's top blocks over cached inputs, then masked mean + L2.

    Same as embedding_student_sweep/unfreeze_e5.py's QueryTower (copied so
    this folder does not import the WordNet code).
    """
    torch = _torch()
    import torch.nn.functional as F

    class _Tower(torch.nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = torch.nn.ModuleList(layers)

        def forward(self, hidden, mask):
            ext = ((1.0 - mask[:, None, None, :].to(hidden.dtype))
                   * torch.finfo(hidden.dtype).min)
            for layer in self.layers:
                out = layer(hidden, attention_mask=ext)
                hidden = out[0] if isinstance(out, tuple) else out
            m = mask[:, :, None].to(hidden.dtype)
            pooled = (hidden * m).sum(1) / m.sum(1)
            return F.normalize(pooled.float(), dim=-1)

    return _Tower(layers)


class TokenCache:
    """Packed hidden states entering the first trainable block, one span per query."""

    def __init__(self, data, offsets):
        self.data, self.offsets = data, offsets

    @property
    def nbytes(self):
        return int(self.data.element_size() * self.data.nelement())

    def batch(self, idx, device):
        torch = _torch()
        spans = [(int(self.offsets[i]), int(self.offsets[i + 1])) for i in idx]
        n = max(b - a for a, b in spans)
        h = torch.zeros(len(idx), n, self.data.shape[1])
        m = torch.zeros(len(idx), n, dtype=torch.long)
        for j, (a, b) in enumerate(spans):
            h[j, :b - a] = self.data[a:b].float()
            m[j, :b - a] = 1
        return h.to(device), m.to(device)

    def lengths(self):
        return np.diff(np.asarray(self.offsets))


def build_cache(texts, snapshot_path, n_blocks, device, dtype_name, batch=64,
                max_tokens=512):
    """Cache the input to the first trainable block; return (cache, tower, full).

    ``full`` is the full-model pooled vector per query (fp32 numpy), for the
    cached-path check.
    """
    torch = _torch()
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snapshot_path)
    enc = AutoModel.from_pretrained(snapshot_path).to(device).eval()
    n_layers = len(enc.encoder.layer)
    cut = n_layers - n_blocks
    store_dtype = {"fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    chunks, offsets, full = [], [0], []
    with torch.inference_mode():
        for s in range(0, len(texts), batch):
            b = tok(texts[s:s + batch], padding=True, truncation=True,
                    max_length=max_tokens, return_tensors="pt").to(device)
            out = enc(**b, output_hidden_states=True)
            h = out.hidden_states[cut]
            m = b["attention_mask"]
            last = out.last_hidden_state
            mf = m[:, :, None].to(last.dtype)
            full.append(F.normalize(((last * mf).sum(1) / mf.sum(1)).float(), dim=-1).cpu())
            for i in range(h.shape[0]):
                k = int(m[i].sum())
                chunks.append(h[i, :k].to(store_dtype).cpu())
                offsets.append(offsets[-1] + k)
    cache = TokenCache(torch.cat(chunks), np.array(offsets, dtype=np.int64))
    tower = make_query_tower([copy.deepcopy(enc.encoder.layer[i]) for i in range(cut, n_layers)])
    del enc
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return cache, tower, torch.cat(full).numpy()


# ---- metrics ----------------------------------------------------------------

def hits_at(ranks):
    return {str(k): int((ranks <= k).sum()) for k in KS}


def macro_hit(ranks, gids, k):
    """Mean over URL groups of the group's placement hit@k rate."""
    if not len(ranks):
        return None
    sums = np.bincount(gids, weights=(ranks <= k).astype(float))
    cnt = np.bincount(gids)
    return round(float(np.mean(sums[cnt > 0] / cnt[cnt > 0])), 4)


def paired_diff(a_hit, b_hit, gids, n_boot=2000, seed=0):
    """Mean of (a - b) over placements, 95% interval by resampling URL groups."""
    d = a_hit.astype(float) - b_hit.astype(float)
    g = np.bincount(gids, weights=d)
    cnt = np.bincount(gids).astype(float)
    rng = np.random.default_rng(seed)
    G = len(g)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, G, G)
        boots[i] = g[pick].sum() / cnt[pick].sum()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": round(float(d.mean()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "url_groups": int(G), "placements": int(len(d))}


def report_ranks(ranks, gids, anyhome=None):
    out = {"hit_at": hits_at(ranks), "n": int(len(ranks)),
           "median_rank": float(np.median(ranks)) if len(ranks) else None,
           "url_macro_hit_at_10": macro_hit(ranks, gids, 10)}
    if anyhome is not None:
        out["any_home_hit_at"] = hits_at(anyhome)
    return out


def reset_peak(device):
    if str(device).startswith("cuda"):
        _torch().cuda.reset_peak_memory_stats()


def peak_mem(device):
    torch = _torch()
    out = {"process_max_rss_mib_since_start":
           round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    if str(device).startswith("cuda"):
        out["gpu_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        out["gpu_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    return out


# ---- one split --------------------------------------------------------------

def tune_mix(Q, P, D, true_idx, clouds, fit_idx, ks):
    """Fit-side hits per weight (own URL group out); first maximum per k."""
    r, _, _ = score_queries(Q, P, D, true_idx, clouds._fit, fit_idx, clouds.mask_fn())
    hits = {k: [int((r[:, w] <= k).sum()) for w in range(len(WEIGHTS))] for k in ks}
    return {k: int(np.argmax(h)) for k, h in hits.items()}, hits


class Run:
    """One split seed: data, the frozen folder side, and the three arms."""

    def __init__(self, a, titled, true_idx, P, D, Q, edges, seed, cache=None, tower0=None):
        self.a, self.titled, self.true_idx = a, titled, true_idx
        self.P, self.D, self.Q, self.edges, self.seed = P, D, Q, edges, seed
        self.cache, self.tower0 = cache, tower0
        self.held = split_groups(titled, seed, a.test_frac)
        self.fit, self.val = split_fit_val(titled, self.held, seed, a.val_frac)
        self.fit_idx = np.flatnonzero(self.fit)
        self.val_idx = np.flatnonzero(self.val)
        self.ho_idx = np.flatnonzero(self.held)
        self.clouds = Clouds(D, true_idx, self.fit, titled, P.shape[0])
        self.ho_gid = group_ids(titled, self.ho_idx)
        # every recorded destination of a held-out URL (any-home grade)
        dest: dict[str, set] = {}
        for i in self.ho_idx:
            dest.setdefault(group_key(titled, i), set()).add(int(true_idx[i]))
        self.ho_dest = [sorted(dest[group_key(titled, i)]) for i in self.ho_idx]

    # -- A0 and A0m (numpy, as #4560)
    def baselines(self):
        a, out = self.a, {}
        if a.historical:
            r = run_split(self.Q, self.P, self.D, self.true_idx, self.titled, self.held,
                          50, 10, (10, 50))
            out["A0_historical"] = {"tuned_weight": r["tuned_weight"],
                                    "heldout_hit_at": r["reps"]["tuned"]["heldout_hit_at"]}
        best, fit_hits = tune_mix(self.Q, self.P, self.D, self.true_idx, self.clouds,
                                  self.fit_idx, (10, 50))
        ho_r, _, _ = score_queries(self.Q, self.P, self.D, self.true_idx, self.fit,
                                   self.ho_idx, lambda _i: [])
        va_r, _, _ = score_queries(self.Q, self.P, self.D, self.true_idx, self.fit,
                                   self.val_idx, lambda _i: [])
        self.a0m = {}
        for k, w_i in best.items():
            self.a0m[k] = (WEIGHTS[w_i], ho_r[:, w_i], va_r[:, w_i])
            out[f"A0m_tuned_hit{k}"] = {
                "weight": WEIGHTS[w_i],
                "fit_hits_by_weight": {str(w): h for w, h in zip(WEIGHTS, fit_hits[k])},
                "val": report_ranks(va_r[:, w_i], group_ids(self.titled, self.val_idx)),
                "heldout": report_ranks(ho_r[:, w_i], self.ho_gid,
                                        self._anyhome_numpy(ho_r, w_i)),
            }
        return out

    def _anyhome_numpy(self, ho_r, w_i):
        """Any-home rank from the A0m scores: recompute the mix per row."""
        # ranks of other destinations need the full score row; recompute cheaply
        w = WEIGHTS[w_i]
        S = self.clouds.S
        nrm = np.linalg.norm(S, axis=1, keepdims=True)
        C = np.where(nrm > 0, S / np.where(nrm > 0, nrm, 1.0), 0.0)
        out = []
        for s0 in range(0, len(self.ho_idx), 512):     # as score_queries: float32 title cos
            idx = self.ho_idx[s0:s0 + 512]
            st = (self.Q[idx] @ self.P.T).astype(np.float64)
            sc = self.Q[idx].astype(np.float64) @ C.T
            mix = np.where(self.clouds.n[None, :] > 0, (1.0 - w) * st + w * sc, st)
            out.append(self._best_dest_rank(mix, s0))
        return np.concatenate(out)

    def _best_dest_rank(self, mix, offset=0):
        cols = np.arange(mix.shape[1])
        best = np.full(mix.shape[0], np.iinfo(np.int64).max)
        for j in range(mix.shape[0]):
            row = mix[j]
            for d in self.ho_dest[offset + j]:
                s = row[d]
                r = 1 + int((row > s).sum()) + int(((row == s) & (cols < d)).sum())
                best[j] = min(best[j], r)
        return best

    # -- A1 / A2 (torch)
    def learned(self, train_block, device):
        torch = _torch()
        a = self.a
        torch.manual_seed(a.train_seed)
        rng = np.random.default_rng(a.train_seed)
        reset_peak(device)
        sc = Scorer(self.P, self.clouds, self.edges, device)
        w0 = self.a0m[10][0]            # both arms start at the hit@10-tuned fit-only mix
        beta = init_beta(w0, a.inv_temp, device).requires_grad_(True)
        tower = copy.deepcopy(self.tower0).to(device)
        for p in tower.parameters():
            p.requires_grad_(train_block)
        probe = next(iter(tower.parameters()))       # one block weight, to show it moves (A2) or not
        probe0, beta0 = probe.detach().clone(), beta.detach().clone()
        tower.eval()
        opt_b = torch.optim.Adam([beta], lr=a.lr_beta)
        opt_e = (torch.optim.AdamW(tower.parameters(), lr=a.lr_encoder,
                                   weight_decay=a.weight_decay) if train_block else None)
        true_t = torch.as_tensor(self.true_idx, device=device)

        def release():
            if a.empty_cache and str(device).startswith("cuda"):
                torch.cuda.empty_cache()

        def encode(idx, grad):
            outs = []
            ctx = torch.enable_grad() if grad else torch.no_grad()
            step = a.micro_batch if grad else a.eval_batch
            with ctx:
                for s in range(0, len(idx), step):
                    h, m = self.cache.batch(idx[s:s + step], device)
                    outs.append(tower(h, m))
                    release()
            return torch.cat(outs) if outs else torch.zeros(0, 768, device=device)

        def ranks(idx, dest=None):
            tower.eval()
            out, best = [], []
            with torch.no_grad():
                for s in range(0, len(idx), a.eval_batch):
                    rows = idx[s:s + a.eval_batch]
                    q = encode(rows, False)
                    lg = sc.logits(q, rows, beta.detach())
                    out.append(true_rank_t(lg, true_t[rows]).cpu().numpy())
                    if dest is not None:
                        best.append(_dest_ranks_t(lg, dest[s:s + a.eval_batch]))
                    release()
            r = np.concatenate(out) if out else np.zeros(0, dtype=np.int64)
            return (r, np.concatenate(best)) if dest is not None else r

        val_gid = group_ids(self.titled, self.val_idx)
        init_val = ranks(self.val_idx)
        a0m_val = self.a0m[10][2]
        if getattr(self, "init_val_A1", None) is not None and not np.array_equal(
                init_val, self.init_val_A1):
            raise SystemExit("A1 and A2 disagree at initialisation")
        self.init_val_A1 = init_val
        history = [{"epoch": 0, "val_hit_at_10": int((init_val <= 10).sum())}]
        best = (int((init_val <= 10).sum()), 0, beta.detach().clone(),
                copy.deepcopy(tower.state_dict()) if train_block else None)
        t0 = time.time()
        steps = 0
        for ep in range(1, a.epochs + 1):
            perm = rng.permutation(self.fit_idx)
            for s in range(0, len(perm), a.batch):
                rows = perm[s:s + a.batch]
                if train_block:
                    tower.train()
                opt_b.zero_grad(set_to_none=True)
                if opt_e:
                    opt_e.zero_grad(set_to_none=True)
                total = 0.0
                for m0 in range(0, len(rows), a.micro_batch):
                    mrows = rows[m0:m0 + a.micro_batch]
                    if train_block:
                        h, m = self.cache.batch(mrows, device)
                        q = tower(h, m)
                    else:
                        with torch.no_grad():
                            h, m = self.cache.batch(mrows, device)
                            q = tower(h, m)
                    lg = sc.logits(q, mrows, beta)
                    loss = torch.nn.functional.cross_entropy(
                        lg, true_t[mrows], reduction="sum") / len(rows)
                    if not torch.isfinite(loss):
                        raise SystemExit(f"non-finite loss at step {steps}")
                    loss.backward()
                    total += float(loss.detach())
                    del lg, loss, q
                    release()
                grads = [beta.grad] + ([q.grad for q in tower.parameters()
                                        if q.grad is not None] if train_block else [])
                if not all(torch.isfinite(g).all() for g in grads if g is not None):
                    raise SystemExit(f"non-finite gradient at step {steps}")
                if train_block and steps == 0:
                    # a data-loss gradient on the block, before AdamW (whose decay moves
                    # weights even on a zero gradient)
                    if probe.grad is None or not float(probe.grad.abs().sum()) > 0:
                        raise SystemExit("the query block got no gradient")
                if not train_block and any(q.grad is not None for q in tower.parameters()):
                    raise SystemExit("the frozen block got a gradient")
                opt_b.step()
                if opt_e:
                    opt_e.step()
                release()
                steps += 1
                if a.smoke and steps >= a.smoke:
                    return {"smoke_steps": steps, "seconds": round(time.time() - t0, 1),
                            "beta_change_norm": float((beta.detach() - beta0).norm()),
                            "block_param_change_norm": float((probe.detach() - probe0).norm()),
                            **peak_mem(device)}
            vr = ranks(self.val_idx)
            vh = int((vr <= 10).sum())
            history.append({"epoch": ep, "val_hit_at_10": vh, "last_batch_loss": round(total, 4)})
            print(f"[joint] seed {self.seed} {'A2' if train_block else 'A1'} ep {ep} "
                  f"val@10 {vh}/{len(vr)}", file=sys.stderr)
            if vh > best[0]:
                best = (vh, ep, beta.detach().clone(),
                        copy.deepcopy(tower.state_dict()) if train_block else None)
            if ep - best[1] >= a.patience:
                break
        seconds = round(time.time() - t0, 1)
        def block_changed():
            ref = self.tower0.state_dict()
            return bool(any(not torch.equal(v, ref[k].to(v.device))
                            for k, v in tower.state_dict().items()))

        changed_in_training = block_changed()        # last epoch, before the best state is restored
        if not train_block and changed_in_training:
            raise SystemExit("A1's frozen block changed")
        beta.data.copy_(best[2])
        if train_block:
            tower.load_state_dict(best[3])
        ho_r, ho_any = ranks(self.ho_idx, self.ho_dest)
        va_r = ranks(self.val_idx)
        res = {
            "epochs_run": history[-1]["epoch"], "best_epoch": best[1], "seconds": seconds,
            "history": history,
            "beta": {f: round(float(v), 5) for f, v in zip(FEATURES, best[2].cpu())},
            "init_weight": w0,
            "init_val_rank_mismatches_vs_A0m10": int((init_val != a0m_val).sum()),
            "init_val_hit10_flips_vs_A0m10": int(((init_val <= 10) != (a0m_val <= 10)).sum()),
            "block_param_change_norm": round(float((probe.detach() - probe0).norm()), 6),
            "block_changed_in_training": changed_in_training,
            "block_changed_in_selected_state": block_changed(),
            "val": report_ranks(va_r, val_gid),
            "heldout": report_ranks(ho_r, self.ho_gid, ho_any),
            **peak_mem(device),
        }
        return res, ho_r

    def paired(self, arms):
        """Paired held-out differences (hit@10 and hit@50) between arms."""
        out = {}
        pairs = [("A2", "A1"), ("A1", "A0m_tuned_hit50"), ("A1", "A0m_tuned_hit10"),
                 ("A2", "A0m_tuned_hit50"), ("A2", "A0m_tuned_hit10")]
        for x, y in pairs:
            if x in arms and y in arms:
                for k in (10, 50):
                    out[f"{x}-{y}@{k}"] = paired_diff(arms[x] <= k, arms[y] <= k,
                                                      self.ho_gid, seed=self.seed)
        return out


def _dest_ranks_t(lg, dests):
    """Best rank over each row's destination folders, #4560's tie rule (torch)."""
    torch = _torch()
    if not torch.isfinite(lg).all():
        raise SystemExit("non-finite folder score")
    out = np.empty(len(dests), dtype=np.int64)
    cols = torch.arange(lg.shape[1], device=lg.device)
    for j, ds in enumerate(dests):
        row = lg[j]
        best = None
        for d in ds:
            s = row[d]
            r = 1 + int((row > s).sum()) + int(((row == s) & (cols < d)).sum())
            best = r if best is None else min(best, r)
        out[j] = best
    return out


# ---- main -----------------------------------------------------------------

def snapshot_path(model_name, revision):
    import os

    from huggingface_hub import snapshot_download
    path = snapshot_download(model_name, revision=revision, local_files_only=True)
    sha = os.path.basename(os.path.normpath(path))
    if revision and len(revision) == 40 and revision != sha:
        raise SystemExit(f"snapshot {sha} does not match pinned revision {revision}")
    return path, sha


def parity_check(report_a0, parity_json, model, seed):
    """Compare A0_historical with #4560's committed counts; stop on any difference."""
    with open(parity_json) as fh:
        ref = json.load(fh)
    res = next((r for r in ref["results"] if r["model"] == model), None)
    split = res and next((s for s in res["splits"] if s["seed"] == seed), None)
    if split is None:
        raise SystemExit(f"parity reference has no {model} seed {seed}")
    want = split["reps"]["tuned"]["heldout_hit_at"]
    got = report_a0["heldout_hit_at"]
    out = {"matches": want == got and split["tuned_weight"] == report_a0["tuned_weight"],
           "expected": want, "got": got,
           "expected_weight": split["tuned_weight"], "got_weight": report_a0["tuned_weight"]}
    if not out["matches"]:
        raise SystemExit("A0 does not reproduce #4560: " + json.dumps(out))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export", help="Pearltrees RDF export (stays local)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default="f52bf8ec8c7124536f0efb74aca902b2995e5bcd")
    ap.add_argument("--seed", type=int, action="append", help="outer split seed (default 0)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--arms", default="A0,A1,A2", help="comma list of A0, A1, A2")
    ap.add_argument("--no-historical", dest="historical", action="store_false",
                    help="skip #4560's all-training-groups A0 (parity reference)")
    ap.add_argument("--parity-json", help="#4560's results_export_heldout.json")
    ap.add_argument("--trainable-blocks", type=int, default=1)
    ap.add_argument("--cache-dtype", choices=("fp16", "fp32"), default="fp32")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256, help="effective batch")
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-beta", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--inv-temp", type=float, default=50.0, help="initial 1/T")
    ap.add_argument("--train-seed", type=int, default=1)
    ap.add_argument("--empty-cache", action="store_true",
                    help="torch.cuda.empty_cache() after each encoder pass and step")
    ap.add_argument("--smoke", type=int, default=0,
                    help="A2 only: stop after this many steps and report memory")
    ap.add_argument("--check-only", action="store_true",
                    help="build the cache, run the cached-path checks, then stop")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=256, help="frozen encoder batch")
    ap.add_argument("--cache-batch", type=int, default=64, help="queries per cache-build pass")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    arms = set(a.arms.split(","))
    seeds = a.seed or [0]

    folders, bookmarks, parent, _audit = parse_export(a.export)
    f_ids = sorted(folders)
    f_index = {f: i for i, f in enumerate(f_ids)}
    titled = [(t, f, u) for t, f, u in bookmarks if t.strip()]
    true_idx = np.array([f_index[f] for _, f, _ in titled], dtype=np.int64)
    edges = neighbour_edges(f_ids, parent)
    deg = np.bincount(edges[1], minlength=len(f_ids)) if len(edges[1]) else np.zeros(len(f_ids))

    encode, sha = load_encoder(a.model, a.revision)
    P = encode(["passage: " + folders[f] for f in f_ids], a.batch_size)
    Q = encode(["query: " + t for t, _, _ in titled], a.batch_size)
    D = encode(["passage: " + t for t, _, _ in titled], a.batch_size)

    report = {"unit": "PagePearl placement (one bookmark in one folder)",
              "model": a.model, "revision": sha, "folders": len(f_ids),
              "placements": len(titled), "hierarchy_edges": int(len(edges[0]) // 2),
              "folders_without_neighbours": int((deg == 0).sum()),
              "features": list(FEATURES), "settings": {
                  k: getattr(a, k) for k in ("test_frac", "val_frac", "trainable_blocks",
                                             "cache_dtype", "epochs", "patience", "batch",
                                             "micro_batch", "lr_encoder", "lr_beta",
                                             "weight_decay", "inv_temp", "train_seed",
                                             "empty_cache")},
              "splits": []}

    cache = tower0 = None
    if arms & {"A1", "A2"} or a.check_only or a.smoke:
        torch = _torch()
        reset_peak(a.device)
        path, _ = snapshot_path(a.model, a.revision)
        t0 = time.time()
        cache, tower0, full = build_cache(["query: " + t for t, _, _ in titled], path,
                                          a.trainable_blocks, a.device, a.cache_dtype,
                                          batch=a.cache_batch)
        lens = cache.lengths()
        tower0.to(a.device).eval()
        cached = []
        with torch.no_grad():
            for s in range(0, len(titled), a.eval_batch):
                h, m = cache.batch(np.arange(s, min(s + a.eval_batch, len(titled))), a.device)
                cached.append(tower0(h, m).cpu().numpy())
        cached = np.concatenate(cached)
        tower0.cpu()
        cos_cf, cos_cs, cos_fs = ((cached * full).sum(1), (cached * Q).sum(1),
                                  (full * Q).sum(1))
        for name, v in (("cached vs full forward", cos_cf), ("cached vs sentence-transformers", cos_cs)):
            if not np.isfinite(v).all() or v.min() < 0.999:      # raw values, before rounding
                raise SystemExit(f"cache check failed: {name}")
        report["cache"] = {
            "seconds": round(time.time() - t0, 1), "dtype": a.cache_dtype,
            "bytes": cache.nbytes, "tokens_total": int(lens.sum()),
            "tokens_per_query": {"median": float(np.median(lens)), "p99": float(np.quantile(lens, 0.99)),
                                 "max": int(lens.max())},
            "cos_cached_vs_full_min": round(float(cos_cf.min()), 7),
            "cos_cached_vs_st_min": round(float(cos_cs.min()), 7),
            "cos_full_vs_st_min": round(float(cos_fs.min()), 7),
            **peak_mem(a.device),
        }
        print(json.dumps(report["cache"]), file=sys.stderr)
        if a.check_only:
            _write(report, a.out)
            return
    for seed in seeds:
        run = Run(a, titled, true_idx, P, D, Q, edges, seed, cache, tower0)
        if a.smoke:
            run.a0m = {10: (0.7, None, None), 50: (0.7, None, None)}
            report["smoke"] = {"A1": run.learned(False, a.device),
                               "A2": run.learned(True, a.device)}
            _write(report, a.out)
            return
        split = {"seed": seed, "fit_placements": int(run.fit.sum()),
                 "val_placements": int(run.val.sum()), "heldout_placements": int(run.held.sum()),
                 "fit_url_groups": len(set(group_key(titled, i) for i in run.fit_idx)),
                 "val_url_groups": len(set(group_key(titled, i) for i in run.val_idx)),
                 "heldout_url_groups": int(run.ho_gid.max() + 1) if len(run.ho_gid) else 0,
                 "heldout_folders_without_fit_cloud": int(
                     (run.clouds.n[true_idx[run.ho_idx]] == 0).sum())}
        split.update(run.baselines())
        if a.parity_json and "A0_historical" not in split:
            raise SystemExit("--parity-json needs the historical A0 (drop --no-historical)")
        if a.parity_json:
            split["A0_parity"] = parity_check(split["A0_historical"], a.parity_json,
                                              a.model, seed)
        ranks = {k: run.a0m[int(k[-2:])][1] for k in ("A0m_tuned_hit50", "A0m_tuned_hit10")}
        if "A1" in arms:
            split["A1"], ranks["A1"] = run.learned(False, a.device)
        if "A2" in arms:
            split["A2"], ranks["A2"] = run.learned(True, a.device)
        split["paired"] = run.paired(ranks)
        report["splits"].append(split)
        report["decision_rule"] = decision(report)
        _write(report, a.out)


def decision(report):
    """The pre-declared rule: on split seed 0, A2 - A1 held-out hit@10 > 0 (95% CI)."""
    s0 = next((s for s in report["splits"] if s["seed"] == 0), None)
    d = s0 and s0.get("paired", {}).get("A2-A1@10")
    return {"rule": "split seed 0: A2 - A1 held-out hit@10, 95% interval over URL groups, "
                    "above 0 means the trained block helps",
            "seed0": d, "block_helps": (d["ci95"][0] > 0) if d else None}


def _write(report, out):
    text = json.dumps(report, indent=2)
    if out:
        with open(out, "w") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
