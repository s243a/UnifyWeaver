"""Observed word sense embedding: BERT with the word masked vs present.

For each made-up sentence in corpus.py with target word w:

    a = BERT's embedding of the sentence with w replaced by [MASK]
    b = BERT's embedding of the sentence with w present
    o = (a/|a| + b/|b|) / |a/|a| + b/|b||

o is the point halfway along the rotation from a/|a| to b/|b| on the
unit sphere. Two readouts of "embedding": pooled (mean of the chosen
layer's states over the sentence's non-special tokens) and token (the
state at the target's slot). See PLAN.md for the tests and the
predeclared match criteria.

Usage (John's PC; one run does the trained model and three random-init
nulls of the same architecture, paired on the same bootstrap draws):
    python3 examples/observed_word_sense/observed_sense.py \
        --model bert-base-uncased --device cuda \
        --out observed_sense.json --fig-dir observed_sense_fig
CPU smoke run with tiny random-weight BERTs (no download):
    python3 examples/observed_word_sense/observed_sense.py --tiny --out /tmp/obs.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus as C  # noqa: E402

READOUTS = ("pooled", "token")
PREDECLARED_ARMS = ("o", "a", "b")  # o = midpoint, a = masked only, b = present only
EXPLORATORY_ARMS = ("d", "o_c")      # d = tangent b̂ − â, o_c = midpoint after centring
ARMS = PREDECLARED_ARMS + EXPLORATORY_ARMS
EPS = 1e-6


class Refused(ValueError):
    """A vector the definition does not cover (zero norm, antipodal, ...)."""


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def unit(v, what="vector"):
    v = np.asarray(v, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise Refused(f"{what} is not finite")
    n = float(np.linalg.norm(v))
    if n < EPS:
        raise Refused(f"{what} has zero norm")
    return v / n


def midpoint(a, b):
    """Geodesic midpoint of a/|a| and b/|b| on the unit sphere."""
    s = unit(a, "a") + unit(b, "b")
    n = float(np.linalg.norm(s))
    if n < EPS:
        raise Refused("a and b are antipodal: the midpoint is undefined")
    return s / n


def tangent(a, b):
    """Unit direction from â to b̂ (what the word adds); orthogonal to the midpoint."""
    d = unit(b, "b") - unit(a, "a")
    n = float(np.linalg.norm(d))
    if n < EPS:
        raise Refused("a and b point the same way: no tangent")
    return d / n


def centroid(rows):
    return unit(np.mean(np.asarray(rows), axis=0), "centroid")


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class Encoder:
    """Reads masked and present vectors for one target word per sentence."""

    def __init__(self, model, tokenizer, device="cpu", layer=-1, batch_size=32):
        import torch
        self.torch = torch
        self.model = model.to(device).eval()
        self.tok = tokenizer
        self.device = device
        self.layer = layer
        self.batch_size = batch_size
        self.mask_id = tokenizer.mask_token_id
        if self.mask_id is None:
            raise Refused("tokenizer has no [MASK] token")

    def word_id(self, word):
        pieces = self.tok.tokenize(word)
        if len(pieces) != 1:
            raise Refused(f"{word!r} is {len(pieces)} WordPieces, not one: {pieces}")
        wid = self.tok.convert_tokens_to_ids(pieces[0])
        if wid == self.tok.unk_token_id:
            raise Refused(f"{word!r} is not in the vocabulary")
        return wid

    def encode(self, texts, words):
        """-> dict readout -> (A, B) arrays of shape (n, H), float64."""
        torch = self.torch
        out = {r: ([], []) for r in READOUTS}
        for i in range(0, len(texts), self.batch_size):
            bt, bw = texts[i:i + self.batch_size], words[i:i + self.batch_size]
            enc = self.tok(bt, padding=True, return_tensors="pt",
                           return_special_tokens_mask=True)
            ids = enc["input_ids"]
            att = enc["attention_mask"]
            content = (att.bool() & ~enc["special_tokens_mask"].bool())
            pos = []
            for j, w in enumerate(bw):
                hits = (ids[j] == self.word_id(w)).nonzero().flatten().tolist()
                if len(hits) != 1:
                    raise Refused(f"{w!r} occurs {len(hits)} times in {bt[j]!r}")
                if not bool(content[j, hits[0]]):
                    raise Refused(f"{w!r} is at a special position in {bt[j]!r}")
                pos.append(hits[0])
            masked = ids.clone()
            rows = torch.arange(len(bt))
            masked[rows, torch.tensor(pos)] = self.mask_id
            extra = {k: enc[k] for k in ("token_type_ids",) if k in enc}
            with torch.no_grad():
                ha = self._hidden(masked, att, extra)
                hb = self._hidden(ids, att, extra)
            m = content.to(ha.dtype).unsqueeze(-1).to(self.device)
            denom = m.sum(1)
            pa, pb = (ha * m).sum(1) / denom, (hb * m).sum(1) / denom
            p = torch.tensor(pos, device=self.device)
            r = rows.to(self.device)
            for name, (x, y) in (("pooled", (pa, pb)), ("token", (ha[r, p], hb[r, p]))):
                out[name][0].append(x.double().cpu().numpy())
                out[name][1].append(y.double().cpu().numpy())
        return {r: (np.concatenate(a), np.concatenate(b)) for r, (a, b) in out.items()}

    def _hidden(self, ids, att, extra):
        o = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device),
                       output_hidden_states=True,
                       **{k: v.to(self.device) for k, v in extra.items()})
        return o.hidden_states[self.layer].float()


def tiny_bert(seed=0, hidden=32, layers=2, heads=2):
    """A random-weight BERT whose vocabulary covers the corpus (tests, CPU smoke runs)."""
    import re
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    words = set()
    for it in C.build_corpus():
        words.update(re.findall(r"[a-z0-9]+|[^\sa-z0-9]", it.text.lower()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words)
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    if len(tok) != len(vocab):  # transformers 4.x wants a vocab file
        import tempfile
        path = os.path.join(tempfile.mkdtemp(prefix="tinybert_"), "vocab.txt")
        with open(path, "w") as f:
            f.write("\n".join(vocab) + "\n")
        tok = BertTokenizerFast(vocab_file=path, do_lower_case=True)
    if len(tok) != len(vocab):
        raise RuntimeError("tiny tokenizer did not load its vocabulary")
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=hidden, num_hidden_layers=layers,
                     num_attention_heads=heads, intermediate_size=2 * hidden,
                     max_position_embeddings=64)
    return BertModel(cfg), tok


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

def make_arms(A, B, centre_rows=None):
    """Per-sentence unit vectors for each arm. Refused rows -> None and a count.

    o_c centres by the mean unit vector over centre_rows (indices; all rows
    when None), so held-out or diagnostic sentences need not move the centre."""
    n = len(A)
    arms = {k: [None] * n for k in ARMS}
    refused = {k: 0 for k in ARMS}
    ua = [None] * n
    ub = [None] * n
    for i in range(n):
        for k, f in (("o", lambda: midpoint(A[i], B[i])),
                     ("a", lambda: unit(A[i])),
                     ("b", lambda: unit(B[i])),
                     ("d", lambda: tangent(A[i], B[i]))):
            try:
                arms[k][i] = f()
            except Refused:
                refused[k] += 1
        try:
            ua[i], ub[i] = unit(A[i]), unit(B[i])
        except Refused:
            pass
    rows = range(n) if centre_rows is None else centre_rows
    ok = [i for i in rows if ua[i] is not None]
    mu = np.mean([ua[i] for i in ok] + [ub[i] for i in ok], axis=0) if ok else None
    for i in range(n):
        try:
            if ua[i] is None or mu is None:
                raise Refused("zero norm")
            arms["o_c"][i] = midpoint(ua[i] - mu, ub[i] - mu)
        except Refused:
            refused["o_c"] += 1
    return arms, refused


def ab_cosines(A, B):
    c = []
    for a, b in zip(A, B):
        try:
            c.append(float(unit(a) @ unit(b)))
        except Refused:
            pass
    c = np.array(c)
    q = np.quantile(c, [0.0, 0.05, 0.5, 0.95, 1.0]) if len(c) else [math.nan] * 5
    return {"n": int(len(c)), "mean": float(c.mean()) if len(c) else math.nan,
            "min": float(q[0]), "q05": float(q[1]), "median": float(q[2]),
            "q95": float(q[3]), "max": float(q[4])}


# ---------------------------------------------------------------------------
# Clustering and scores
# ---------------------------------------------------------------------------

def spherical_kmeans(X, k, rng, restarts=20, iters=100):
    """Cosine k-means on unit rows. -> labels of the restart with the best total cosine."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if k < 1 or k > n:
        raise ValueError("bad k")
    best, best_score = None, -math.inf
    for _ in range(restarts):
        cent = [X[rng.integers(n)]]
        while len(cent) < k:  # k-means++ on 1 - cos
            dist = np.clip(1.0 - np.max(X @ np.array(cent).T, axis=1), 0.0, None)
            p = dist / dist.sum() if dist.sum() > 0 else np.full(n, 1.0 / n)
            cent.append(X[rng.choice(n, p=p)])
        cent = np.array(cent)
        lab = None
        for _ in range(iters):
            new = np.argmax(X @ cent.T, axis=1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for j in range(k):
                if np.any(lab == j):
                    m = X[lab == j].mean(0)
                    nm = np.linalg.norm(m)
                    cent[j] = m / nm if nm > EPS else cent[j]
        score = float(np.sum(np.max(X @ cent.T, axis=1)))
        if score > best_score:
            best, best_score = lab.copy(), score
    return best


def _comb2(x):
    x = np.asarray(x, dtype=np.float64)
    return x * (x - 1) / 2.0


def ari(truth, pred):
    """Adjusted Rand index (Hubert and Arabie)."""
    t = {v: i for i, v in enumerate(sorted(set(truth)))}
    p = {v: i for i, v in enumerate(sorted(set(pred)))}
    M = np.zeros((len(t), len(p)))
    for a, b in zip(truth, pred):
        M[t[a], p[b]] += 1
    n = len(truth)
    s_ij = _comb2(M).sum()
    s_a, s_b = _comb2(M.sum(1)).sum(), _comb2(M.sum(0)).sum()
    expected = s_a * s_b / _comb2(n) if n > 1 else 0.0
    mx = 0.5 * (s_a + s_b)
    if mx == expected:
        return 1.0 if s_ij == expected else 0.0
    return float((s_ij - expected) / (mx - expected))


def purity(truth, pred):
    tot = 0
    for c in set(pred):
        members = [t for t, q in zip(truth, pred) if q == c]
        tot += max(members.count(v) for v in set(members))
    return tot / len(truth)




def masked_text(it):
    """The sentence as BERT sees it with the target masked (for disjointness checks)."""
    return " ".join("[MASK]" if w == it.word else w for w in it.text.split(" "))


def make_splits(items, seeds, base=1000):
    """One template split per seed, shared by every readout, arm and model.

    Per (word, sense): a random half of the templates for fitting, the rest
    held out. Asserts that no sentence, plain or masked, is on both sides."""
    groups = {}
    for it in items:
        groups.setdefault((it.word, it.sense), set()).add(it.template)
    splits = {}
    for seed in seeds:
        rng = np.random.default_rng(base + seed)
        fit = set()
        for key in sorted(groups):
            ts = sorted(groups[key])
            rng.shuffle(ts)
            fit.update(ts[:len(ts) // 2])
        for f in (lambda it: it.text, masked_text):
            a = {f(it) for it in items if it.template in fit}
            b = {f(it) for it in items if it.template not in fit}
            if a & b:
                raise ValueError(f"seed {seed}: sentences on both sides of the split: {sorted(a & b)[:3]}")
        splits[seed] = sorted(fit)
    return splits


def split_templates(items, rng):
    """A single split from rng (kept for tests)."""
    groups = {}
    for it in items:
        groups.setdefault((it.word, it.sense), set()).add(it.template)
    fit = set()
    for key in sorted(groups):
        ts = sorted(groups[key])
        rng.shuffle(ts)
        fit.update(ts[:len(ts) // 2])
    return fit


def _rows(items, vecs, pick):
    return [vecs[i] for i, it in enumerate(items) if pick(it) and vecs[i] is not None]


def _centroid_of(items, vecs, word, sense=None, tpl_weights=None):
    rows = []
    for i, it in enumerate(items):
        if it.word != word or (sense and it.sense != sense) or vecs[i] is None:
            continue
        w = 1 if tpl_weights is None else tpl_weights.get(it.template, 0)
        rows.extend([vecs[i]] * w)
    return centroid(rows)


def contrasts(items, vecs, tpl_weights=None, anchors=None):
    """Q3: centroids per sense and anchor; crossed contrasts and per-sense margins.

    tpl_weights: template id -> count (a bootstrap draw); None = each once.
    anchors: {"awesome": unit, "cold": unit} to use in place of the anchors'
    own-template centroids (the matched substitution diagnostic)."""
    cos = lambda x, y: float(x @ y)
    if anchors is None:
        aw = _centroid_of(items, vecs, "awesome", None, tpl_weights)
        co = _centroid_of(items, vecs, "cold", None, tpl_weights)
    else:
        aw, co = anchors["awesome"], anchors["cold"]
    c = {s: _centroid_of(items, vecs, w, s, tpl_weights)
         for w, s in (("sick", "ill"), ("sick", "great"),
                      ("cool", "chilly"), ("cool", "excellent"))}
    own = {"great": aw, "excellent": aw, "chilly": co}
    other = {"great": co, "excellent": co, "chilly": aw}
    margin = {s: cos(c[s], own[s]) - cos(c[s], other[s]) for s in own}
    crossed = {
        "cool": 0.5 * ((cos(c["chilly"], co) - cos(c["chilly"], aw))
                       + (cos(c["excellent"], aw) - cos(c["excellent"], co))),
        "sick": cos(c["great"], aw) - cos(c["ill"], aw),
    }
    # Analogue of the a priori rotation arm: does the sense move from the
    # word's centre toward its concept's anchor?
    offset = {}
    for w, s in C.ANCHORED:
        mid = unit(sum(c[x] for x, _ in C.INVENTORY[w]), "word centre")
        u, v = c[s] - mid, own[s] - mid
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        offset[s] = float(u @ v / (nu * nv)) if nu > EPS and nv > EPS else math.nan
    return {"crossed": crossed, "margin": margin, "offset_cos": offset}


def make_draws(items, rng, draws=1000):
    """Template bootstrap draws (template id -> count), resampled within each
    (word, sense) of the Q3 words. The same list is used for every arm and model."""
    groups = {}
    for it in items:
        if it.word in ("sick", "cool", "awesome", "cold"):
            groups.setdefault((it.word, it.sense), set()).add(it.template)
    groups = [sorted(v) for _, v in sorted(groups.items())]
    out = []
    for _ in range(draws):
        w = {}
        for ts in groups:
            for t in rng.choice(ts, size=len(ts), replace=True):
                w[str(t)] = w.get(str(t), 0) + 1
        out.append(w)
    return out


def _ci(xs):
    xs = np.asarray(xs, dtype=np.float64)
    return [float(np.quantile(xs, 0.025)), float(np.quantile(xs, 0.975))]


def _quantiles(x):
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return {"n": 0}
    q = np.quantile(x, [0.0, 0.05, 0.5, 0.95, 1.0])
    return {"n": int(len(x)), "mean": float(x.mean()), "min": float(q[0]), "q05": float(q[1]),
            "median": float(q[2]), "q95": float(q[3]), "max": float(q[4])}


def ab_geometry(A, B):
    """cos(â, b̂) and the angle from the midpoint o to b̂ (half the â–b̂ angle), in degrees."""
    cs, ang = [], []
    for a, b in zip(A, B):
        try:
            c = float(np.clip(unit(a) @ unit(b), -1.0, 1.0))
        except Refused:
            continue
        cs.append(c)
        ang.append(math.degrees(math.acos(c)) / 2.0)
    return {"cos_ab": _quantiles(cs), "angle_o_b_deg": _quantiles(ang)}


# ---------------------------------------------------------------------------
# Evaluation of one model's vectors
# ---------------------------------------------------------------------------

WITHIN_REGISTER_MIN = 8  # sentences per sense for a within-register cluster test


def evaluate(all_items, enc_out, splits, draws, restarts=20):
    """all_items: the corpus, then the matched-frame anchors.
    splits: {seed: fit template ids} (make_splits); draws: make_draws output.
    Returns (results, o_crossed_samples) where the samples are per readout,
    per word, one value per draw, for paired comparisons across models."""
    n_main = sum(1 for it in all_items if not it.template.startswith("frame/"))
    if any(it.template.startswith("frame/") for it in all_items[:n_main]):
        raise ValueError("matched-frame items must come after the corpus")
    items, matched = all_items[:n_main], all_items[n_main:]
    seeds = sorted(splits)
    res = {"readouts": {}}
    samples = {}
    for r in READOUTS:
        A, B = enc_out[r]
        all_arms, refused = make_arms(A, B, centre_rows=range(n_main))
        arms = {k: v[:n_main] for k, v in all_arms.items()}
        pre_refused = {k: sum(v is None for v in arms[k]) for k in PREDECLARED_ARMS}
        rr = {"geometry": ab_geometry(A[:n_main], B[:n_main]),
              "refused_all_rows": refused, "refused_predeclared_main": pre_refused,
              "arms": {}}
        for arm in ARMS:
            try:
                rr["arms"][arm] = _eval_arm(arm, arms, all_arms, items, matched, A, B, n_main,
                                            splits, seeds, restarts)
            except (Refused, ValueError) as e:  # e.g. every row of an exploratory arm refused
                rr["arms"][arm] = {"error": str(e)}
        live, boots = [], {}
        for a in ARMS:
            if "error" in rr["arms"][a]:
                continue
            try:  # a draw can leave a sense with no valid row in an arm
                boots[a] = [contrasts(items, arms[a], w) for w in draws]
                live.append(a)
            except Refused as e:
                rr["arms"][a]["q3_ci_error"] = f"bootstrap: {e}"
        for arm in live:
            b = boots[arm]
            rr["arms"][arm]["q3_ci"] = {
                "crossed": {w: _ci([x["crossed"][w] for x in b]) for w in ("cool", "sick")},
                "margin": {s: _ci([x["margin"][s] for x in b]) for _, s in C.ANCHORED},
            }
        if "o" not in live:
            rr["q3_increment"] = None
            samples[r] = None
            res["readouts"][r] = rr
            continue
        o3 = rr["arms"]["o"]["q3"]["crossed"]
        rr["q3_increment"] = {
            f"o_minus_{x}": {
                w: {"value": o3[w] - rr["arms"][x]["q3"]["crossed"][w],
                    "ci": _ci([bo["crossed"][w] - bx["crossed"][w]
                               for bo, bx in zip(boots["o"], boots[x])])}
                for w in ("cool", "sick")}
            for x in ("a", "b") if x in live}
        samples[r] = {w: [x["crossed"][w] for x in boots["o"]] for w in ("cool", "sick")}
        res["readouts"][r] = rr
    return res, samples


def _eval_arm(arm, arms, all_arms, items, matched, A, B, n_main, splits, seeds, restarts):
    """Q1, Q2 and Q3 point estimates for one arm of one readout."""
    v = arms[arm]
    q1 = {w: {"ari_sense": [], "purity_sense": []} for w in C.AMBIGUOUS}
    q1["sick"]["ari_register"] = []
    within = {}
    q2 = {w: [] for w in C.AMBIGUOUS}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for w in C.AMBIGUOUS:
            idx = [i for i, it in enumerate(items) if it.word == w and v[i] is not None]
            if len(idx) < len(C.INVENTORY[w]):
                raise Refused(f"{arm}: too few valid rows for {w}")
            lab = spherical_kmeans(np.array([v[i] for i in idx]),
                                   len(C.INVENTORY[w]), rng, restarts=restarts)
            gold = [items[i].sense for i in idx]
            q1[w]["ari_sense"].append(ari(gold, lab))
            q1[w]["purity_sense"].append(purity(gold, lab))
            if w == "sick":
                q1[w]["ari_register"].append(ari([items[i].register for i in idx], lab))
        for w in ("sick", "cool"):
            for reg in ("casual", "formal"):
                idx = [i for i, it in enumerate(items)
                       if it.word == w and it.register == reg and v[i] is not None]
                per = {s: sum(items[i].sense == s for i in idx) for s, _ in C.INVENTORY[w]}
                key = f"{w}/{reg}"
                cell = within.setdefault(key, {"n_per_sense": per, "ari_sense": []})
                if min(per.values()) >= WITHIN_REGISTER_MIN:
                    lab = spherical_kmeans(np.array([v[i] for i in idx]),
                                           len(per), rng, restarts=restarts)
                    cell["ari_sense"].append(ari([items[i].sense for i in idx], lab))
        fit = set(splits[seed])
        if arm == "o_c":  # centre on this split's fitting templates only
            fit_rows = [i for i, it in enumerate(items) if it.template in fit]
            v = make_arms(A[:n_main], B[:n_main], centre_rows=fit_rows)[0]["o_c"]
        for w in C.AMBIGUOUS:
            cents = {s: centroid(_rows(items, v, lambda it, s=s: it.word == w
                                       and it.sense == s and it.template in fit))
                     for s, _ in C.INVENTORY[w]}
            test = [(it, v[i]) for i, it in enumerate(items)
                    if it.word == w and it.template not in fit and v[i] is not None]
            names = list(cents)
            M = np.array([cents[s] for s in names])
            q2[w].append(float(np.mean([names[int(np.argmax(M @ x))] == it.sense
                                        for it, x in test])))
        v = arms[arm]
    summ = {w: {k: float(np.mean(x)) for k, x in d.items()} for w, d in q1.items()}
    out = {
        "q1": summ,
        "q1_per_seed": q1,
        "q1_macro_ari": float(np.mean([summ[w]["ari_sense"] for w in C.AMBIGUOUS])),
        "q1_macro_ari_sick_cool": float(np.mean([summ[w]["ari_sense"]
                                                 for w in ("sick", "cool")])),
        "q1_within_register": {
            k: {"n_per_sense": c["n_per_sense"],
                "ari_sense": float(np.mean(c["ari_sense"])) if c["ari_sense"] else None}
            for k, c in within.items()},
        "q2_heldout_acc": {w: float(np.mean(x)) for w, x in q2.items()},
        "q2_per_seed": q2,
        "q2_macro_acc": float(np.mean([np.mean(q2[w]) for w in C.AMBIGUOUS])),
        "q2_macro_acc_sick_cool": float(np.mean([np.mean(q2[w]) for w in ("sick", "cool")])),
        "q3": contrasts(items, v),
    }
    if matched:
        mv = all_arms[arm][n_main:]
        anc = {w: _centroid_of(matched, mv, w) for w in C.ANCHORS}
        out["q3_matched"] = contrasts(items, v, anchors=anc)
    return out


def heldout_majority(items, splits):
    """Q2's majority baseline: share of the commonest sense among held-out sentences."""
    out = {}
    for w in C.AMBIGUOUS:
        acc = []
        for seed, fit in sorted(splits.items()):
            fit = set(fit)
            ss = [it.sense for it in items if it.word == w and it.template not in fit]
            acc.append(max(ss.count(s) for s in set(ss)) / len(ss))
        out[w] = float(np.mean(acc))
    return out


def gates(trained, samples, null_samples, null_results):
    """The predeclared gates on pooled o. A refused predeclared row fails every gate."""
    rr = trained["readouts"]["pooled"]
    o = rr["arms"]["o"]
    refused = sum(rr["refused_predeclared_main"].values())
    if any(rr["arms"][x].get("error") or rr["arms"][x].get("q3_ci_error")
           for x in PREDECLARED_ARMS) or samples.get("pooled") is None:
        return {"refused_predeclared_rows": refused,
                "error": o.get("error") or o.get("q3_ci_error") or "a predeclared arm failed",
                "M1_pass": False, "M2_pass": False, "M3_alignment_pass": False,
                "M3_trained_weight_increment_pass": False if null_samples else None}
    ok = refused == 0
    g = {
        "refused_predeclared_rows": refused,
        "M1_pooled_o_macro_ari": o["q1_macro_ari"],
        "M1_pooled_o_macro_ari_sick_cool": o["q1_macro_ari_sick_cool"],
        "M1_pass": ok and o["q1_macro_ari"] >= 0.5,
        "M1_register_driven": o["q1"]["sick"]["ari_register"] > o["q1"]["sick"]["ari_sense"],
        "M2_pooled_o_macro_acc": o["q2_macro_acc"],
        "M2_pooled_o_macro_acc_sick_cool": o["q2_macro_acc_sick_cool"],
        "M2_pass": ok and o["q2_macro_acc"] >= 0.8,
        "M3_alignment_pooled_o_crossed": o["q3"]["crossed"],
        "M3_alignment_pooled_o_crossed_ci": o["q3_ci"]["crossed"],
        "M3_alignment_pass": ok and all(o["q3"]["crossed"][w] > 0 and o["q3_ci"]["crossed"][w][0] > 0
                                        for w in ("cool", "sick")),
        "M3_increment_diagnostic": rr["q3_increment"],
    }
    if null_samples and any(ns is None or ns.get("pooled") is None for ns in null_samples):
        g["M3_trained_weight_increment_pass"] = False
        g["M3_trained_weight_increment_error"] = "a null's pooled o failed"
    elif null_samples:
        tw = {}
        for w in ("cool", "sick"):
            nulls = [n["readouts"]["pooled"]["arms"]["o"]["q3"]["crossed"][w] for n in null_results]
            point = o["q3"]["crossed"][w] - float(np.mean(nulls))
            per_draw = (np.asarray(samples["pooled"][w])
                        - np.mean([ns["pooled"][w] for ns in null_samples], axis=0))
            tw[w] = {"trained": o["q3"]["crossed"][w], "null_each": nulls,
                     "null_mean": float(np.mean(nulls)), "value": point, "ci": _ci(per_draw)}
        nref = sum(sum(n["readouts"]["pooled"]["refused_predeclared_main"].values())
                   for n in null_results)
        g["M3_trained_weight_increment"] = tw
        g["M3_trained_weight_increment_refused_null_rows"] = nref
        g["M3_trained_weight_increment_pass"] = ok and nref == 0 and all(
            tw[w]["value"] > 0 and tw[w]["ci"][0] > 0 for w in ("cool", "sick"))
    else:
        g["M3_trained_weight_increment_pass"] = None  # not run
    return g


def plot(items, enc_out, fig_dir, tag=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    os.makedirs(fig_dir, exist_ok=True)
    n = sum(1 for it in items if not it.template.startswith("frame/"))
    paths = []
    for r in READOUTS:
        A, B = enc_out[r]
        v = make_arms(A[:n], B[:n])[0]["o"]
        fig, axes = plt.subplots(1, len(C.AMBIGUOUS), figsize=(4 * len(C.AMBIGUOUS), 4))
        for ax, w in zip(axes, C.AMBIGUOUS):
            idx = [i for i, it in enumerate(items[:n]) if it.word == w and v[i] is not None]
            X = np.array([v[i] for i in idx])
            Xc = X - X.mean(0)
            _, _, vt = np.linalg.svd(Xc, full_matrices=False)
            P = Xc @ vt[:2].T
            for s, _ in C.INVENTORY[w]:
                m = np.array([items[i].sense == s for i in idx])
                ax.scatter(P[m, 0], P[m, 1], s=12, label=s)
            ax.set_title(f"{w} ({r} o, PCA)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(fig_dir, f"observed_o_pca_{r}{tag}.png")
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def corpus_sha256(items):
    import hashlib
    h = hashlib.sha256()
    for it in items:
        h.update(f"{it.word}\t{it.sense}\t{it.register}\t{it.template}\t{it.text}\n".encode())
    return h.hexdigest()


def vocab_sha256(tok):
    import hashlib
    h = hashlib.sha256()
    for t, i in sorted(tok.get_vocab().items(), key=lambda x: x[1]):
        h.update(f"{i}\t{t}\n".encode())
    return h.hexdigest()


def _load(args, null_seed=None):
    """-> (name, model, tokenizer, revision info)."""
    if args.tiny:
        seed = 0 if null_seed is None else 100 + null_seed
        model, tok = tiny_bert(seed=seed)
        return (f"tiny-random-bert seed {seed}", model, tok,
                {"source": "tiny_bert", "init_seed": seed, "vocab": len(tok),
                 "vocab_sha256": vocab_sha256(tok)})
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    kw = {"revision": args.revision} if args.revision else {}
    tok = AutoTokenizer.from_pretrained(args.model, **kw)
    cfg = AutoConfig.from_pretrained(args.model, **kw)
    rev = {"source": args.model, "requested_revision": args.revision,
           "config_commit": getattr(cfg, "_commit_hash", None),
           "tokenizer_class": type(tok).__name__, "vocab": len(tok),
           "vocab_sha256": vocab_sha256(tok)}
    if null_seed is None:
        model = AutoModel.from_pretrained(args.model, **kw)
        rev["model_commit"] = getattr(model.config, "_commit_hash", None)
        return args.model, model, tok, rev
    import torch
    torch.manual_seed(null_seed)
    model = AutoModel.from_config(cfg)
    rev["init_seed"] = null_seed
    return f"{args.model} random init seed {null_seed}", model, tok, rev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--tiny", action="store_true", help="random tiny BERT, no download")
    ap.add_argument("--null-seeds", type=int, nargs="*", default=[0, 1, 2],
                    help="random-init nulls of the same architecture (none: --null-seeds)")
    ap.add_argument("--revision", default=None,
                    help="pin one Hugging Face revision for tokenizer, config and weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=12345)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig-dir", default=None)
    args = ap.parse_args(argv)

    import torch
    import transformers
    t0 = time.time()
    items = C.build_corpus() + C.build_matched()
    main_items = [it for it in items if not it.template.startswith("frame/")]
    splits = make_splits(main_items, args.seeds)
    draws = make_draws(main_items, np.random.default_rng(args.boot_seed), args.bootstrap)
    texts, words = [it.text for it in items], [it.word for it in items]

    models, samples_by = {}, {}
    trained_out = None
    for null_seed in [None] + list(args.null_seeds):
        t1 = time.time()
        name, model, tok, rev = _load(args, null_seed)
        enc = Encoder(model, tok, device=args.device, layer=args.layer,
                      batch_size=args.batch_size)
        out = enc.encode(texts, words)
        del enc, model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        res, smp = evaluate(items, out, splits, draws, restarts=args.restarts)
        res.update({"name": name, "revision": rev, "hidden": int(out["pooled"][0].shape[1]),
                    "runtime_s": round(time.time() - t1, 2)})
        key = "trained" if null_seed is None else f"random_init_{null_seed}"
        if models and not args.tiny:  # every model reads the same tokenizer and config
            ref = models["trained"]["revision"]
            for k in ("config_commit", "vocab_sha256", "vocab"):
                if rev.get(k) != ref.get(k):
                    raise RuntimeError(f"{key}: {k} {rev.get(k)} differs from the trained model's {ref.get(k)}")
        models[key], samples_by[key] = res, smp
        if null_seed is None:
            trained_out = out
    nulls = [k for k in models if k != "trained"]
    result = {
        "receipt": {
            "corpus_sha256": corpus_sha256(items), "n_sentences": len(main_items),
            "n_matched": len(items) - len(main_items),
            "per_sense": {f"{w}/{s}": sum(1 for it in main_items if (it.word, it.sense) == (w, s))
                          for w in C.INVENTORY for s, _ in C.INVENTORY[w]},
            "templates_per_sense": {f"{w}/{s}": len({it.template for it in main_items
                                                     if (it.word, it.sense) == (w, s)})
                                    for w in C.INVENTORY for s, _ in C.INVENTORY[w]},
            "split_seeds": args.seeds, "splits": splits,
            "bootstrap": {"seed": args.boot_seed, "draws": args.bootstrap},
            "layer": args.layer, "device": args.device, "restarts": args.restarts,
            "null_seeds": list(args.null_seeds),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "tiny": bool(args.tiny),
        },
        "q2_majority_baseline": heldout_majority(main_items, splits),
        "models": models,
        "o_crossed_bootstrap_samples": samples_by,
        "predeclared": gates(models["trained"], samples_by["trained"],
                             [samples_by[k] for k in nulls], [models[k] for k in nulls]),
        "runtime_s": round(time.time() - t0, 2),
    }
    if args.fig_dir:
        result["figures"] = plot(items, trained_out, args.fig_dir)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    print(summary_line(models["trained"]["name"], result["predeclared"]) + f"  -> {args.out}")


def summary_line(name, p):
    if "error" in p:
        return (f"{name}: gates failed ({p['error']}; refused predeclared rows "
                f"{p['refused_predeclared_rows']})")
    m3 = {w: round(x, 4) for w, x in p["M3_alignment_pooled_o_crossed"].items()}
    return (f"{name}: M1 ARI {p['M1_pooled_o_macro_ari']:.3f} pass={p['M1_pass']}  "
            f"M2 acc {p['M2_pooled_o_macro_acc']:.3f} pass={p['M2_pass']}  "
            f"M3 crossed {m3} pass={p['M3_alignment_pass']}  "
            f"trained-vs-null pass={p['M3_trained_weight_increment_pass']}")


if __name__ == "__main__":
    main()
