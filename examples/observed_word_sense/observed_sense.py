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

Usage (John's PC):
    python3 examples/observed_word_sense/observed_sense.py \
        --model bert-base-uncased --device cuda --out observed_sense.json \
        --fig-dir observed_sense_fig
CPU smoke run with a tiny random-weight BERT (no download):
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

def make_arms(A, B, mean_rows=None):
    """Per-sentence unit vectors for each arm. Refused rows -> None and a count.

    o_c centres by the mean unit vector over the first mean_rows rows (all
    rows when None), so diagnostic sentences don't move the centre."""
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
    ok = [i for i in range(n if mean_rows is None else mean_rows) if ua[i] is not None]
    mu = np.mean([ua[i] for i in ok] + [ub[i] for i in ok], axis=0) if ok else None
    for i in range(n):
        try:
            if ua[i] is None:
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


def split_templates(items, rng):
    """Per (word, sense): a random half of the templates for fitting, the rest held out."""
    fit = set()
    groups = {}
    for it in items:
        groups.setdefault((it.word, it.sense), set()).add(it.template)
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


def bootstrap_contrasts(items, vecs_by_arm, rng, draws=1000):
    """Resample templates within each (word, sense) with replacement; the same draw for every arm."""
    groups = {}
    for it in items:
        if it.word in ("sick", "cool", "awesome", "cold"):
            groups.setdefault((it.word, it.sense), set()).add(it.template)
    groups = {k: sorted(v) for k, v in sorted(groups.items())}
    samples = {a: [] for a in vecs_by_arm}
    for _ in range(draws):
        w = {}
        for ts in groups.values():
            for t in rng.choice(ts, size=len(ts), replace=True):
                w[t] = w.get(t, 0) + 1
        for a, v in vecs_by_arm.items():
            samples[a].append(contrasts(items, v, w))
    return samples


def _ci(xs):
    xs = np.array(xs)
    return [float(np.quantile(xs, 0.025)), float(np.quantile(xs, 0.975))]


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def evaluate(all_items, enc_out, seeds=(0, 1, 2, 3, 4), restarts=20, draws=1000,
             boot_seed=12345):
    """all_items: the corpus, then (optionally) the matched-frame anchors."""
    n_main = sum(1 for it in all_items if not it.template.startswith("frame/"))
    if any(it.template.startswith("frame/") for it in all_items[:n_main]):
        raise ValueError("matched-frame items must come after the corpus")
    items, matched = all_items[:n_main], all_items[n_main:]
    res = {"n_sentences": len(items), "n_matched": len(matched),
           "per_sense": {f"{w}/{s}": sum(1 for it in items if (it.word, it.sense) == (w, s))
                         for w in C.INVENTORY for s, _ in C.INVENTORY[w]},
           "readouts": {}}
    for r in READOUTS:
        A, B = enc_out[r]
        all_arms, refused = make_arms(A, B, mean_rows=n_main)
        arms = {k: v[:n_main] for k, v in all_arms.items()}
        rr = {"cos_ab": ab_cosines(A[:n_main], B[:n_main]), "refused": refused, "arms": {}}
        for arm in ARMS:
            v = arms[arm]
            q1 = {w: {"ari_sense": [], "purity_sense": []} for w in C.AMBIGUOUS}
            q1["sick"]["ari_register"] = []
            q2 = {w: [] for w in C.AMBIGUOUS}
            for seed in seeds:
                rng = np.random.default_rng(seed)
                for w in C.AMBIGUOUS:
                    idx = [i for i, it in enumerate(items) if it.word == w and v[i] is not None]
                    X = np.array([v[i] for i in idx])
                    lab = spherical_kmeans(X, len(C.INVENTORY[w]), rng, restarts=restarts)
                    gold = [items[i].sense for i in idx]
                    q1[w]["ari_sense"].append(ari(gold, lab))
                    q1[w]["purity_sense"].append(purity(gold, lab))
                    if w == "sick":
                        q1[w]["ari_register"].append(ari([items[i].register for i in idx], lab))
                fit = split_templates(items, rng)
                for w in C.AMBIGUOUS:
                    cents = {s: centroid(_rows(items, v, lambda it, s=s: it.word == w
                                               and it.sense == s and it.template in fit))
                             for s, _ in C.INVENTORY[w]}
                    test = [(it, v[i]) for i, it in enumerate(items)
                            if it.word == w and it.template not in fit and v[i] is not None]
                    names = list(cents)
                    M = np.array([cents[s] for s in names])
                    hit = [names[int(np.argmax(M @ x))] == it.sense for it, x in test]
                    q2[w].append(float(np.mean(hit)))
            summ = {w: {k: float(np.mean(x)) for k, x in d.items()} for w, d in q1.items()}
            rr["arms"][arm] = {
                "q1": summ,
                "q1_per_seed": q1,
                "q1_macro_ari": float(np.mean([summ[w]["ari_sense"] for w in C.AMBIGUOUS])),
                "q2_heldout_acc": {w: float(np.mean(x)) for w, x in q2.items()},
                "q2_per_seed": q2,
                "q2_macro_acc": float(np.mean([np.mean(q2[w]) for w in C.AMBIGUOUS])),
                "q3": contrasts(items, v),
            }
            if matched:
                mv = all_arms[arm][n_main:]
                anc = {w: _centroid_of(matched, mv, w) for w in C.ANCHORS}
                rr["arms"][arm]["q3_matched"] = contrasts(items, v, anchors=anc)
        boots = bootstrap_contrasts(items, {k: arms[k] for k in ARMS},
                                    np.random.default_rng(boot_seed), draws=draws)
        for arm in ARMS:
            b = boots[arm]
            rr["arms"][arm]["q3_ci"] = {
                "crossed": {w: _ci([x["crossed"][w] for x in b]) for w in ("cool", "sick")},
                "margin": {s: _ci([x["margin"][s] for x in b]) for _, s in C.ANCHORED},
            }
        o3 = rr["arms"]["o"]["q3"]["crossed"]
        rr["q3_increment"] = {
            f"o_minus_{x}": {
                w: {"value": o3[w] - rr["arms"][x]["q3"]["crossed"][w],
                    "ci": _ci([bo["crossed"][w] - bx["crossed"][w]
                               for bo, bx in zip(boots["o"], boots[x])])}
                for w in ("cool", "sick")}
            for x in ("a", "b")}
        res["readouts"][r] = rr
    o = res["readouts"]["pooled"]["arms"]["o"]
    res["predeclared"] = {
        "M1_pooled_o_macro_ari": o["q1_macro_ari"],
        "M1_pass": o["q1_macro_ari"] >= 0.5,
        "M1_register_driven": o["q1"]["sick"]["ari_register"] > o["q1"]["sick"]["ari_sense"],
        "M2_pooled_o_macro_acc": o["q2_macro_acc"],
        "M2_pass": o["q2_macro_acc"] >= 0.8,
        "M3_alignment_pooled_o_crossed": o["q3"]["crossed"],
        "M3_alignment_pooled_o_crossed_ci": o["q3_ci"]["crossed"],
        "M3_increment_diagnostic": res["readouts"]["pooled"]["q3_increment"],
        "M3_alignment_pass": all(o["q3"]["crossed"][w] > 0 and o["q3_ci"]["crossed"][w][0] > 0
                       for w in ("cool", "sick")),
    }
    return res


def plot(items, enc_out, fig_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    os.makedirs(fig_dir, exist_ok=True)
    paths = []
    for r in READOUTS:
        arms, _ = make_arms(*enc_out[r])
        v = arms["o"]
        n = sum(1 for it in items if not it.template.startswith("frame/"))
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
        p = os.path.join(fig_dir, f"observed_o_pca_{r}.png")
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--tiny", action="store_true", help="random tiny BERT, no download")
    ap.add_argument("--random-init", action="store_true",
                    help="the model's architecture and tokenizer with random weights (null control)")
    ap.add_argument("--init-seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig-dir", default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.tiny:
        model, tok = tiny_bert()
        name = "tiny-random-bert"
    else:
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        if args.random_init:
            import torch
            torch.manual_seed(args.init_seed)
            model = AutoModel.from_config(AutoConfig.from_pretrained(args.model))
            name = f"{args.model} (random init, seed {args.init_seed})"
        else:
            model = AutoModel.from_pretrained(args.model)
            name = args.model
    items = C.build_corpus() + C.build_matched()
    enc = Encoder(model, tok, device=args.device, layer=args.layer, batch_size=args.batch_size)
    out = enc.encode([it.text for it in items], [it.word for it in items])
    t_enc = time.time() - t0
    res = evaluate(items, out, seeds=args.seeds, restarts=args.restarts, draws=args.bootstrap)
    res["config"] = {"model": name, "random_init": bool(args.random_init or args.tiny),
                     "layer": args.layer, "device": args.device,
                     "seeds": args.seeds, "restarts": args.restarts,
                     "bootstrap": args.bootstrap, "hidden": int(out["pooled"][0].shape[1])}
    res["runtime_s"] = {"encode": round(t_enc, 2), "total": round(time.time() - t0, 2)}
    if args.fig_dir:
        res["figures"] = plot(items, out, args.fig_dir)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    p = res["predeclared"]
    m3 = {w: round(x, 4) for w, x in p["M3_alignment_pooled_o_crossed"].items()}
    print(f"{name}: M1 ARI {p['M1_pooled_o_macro_ari']:.3f} pass={p['M1_pass']}  "
          f"M2 acc {p['M2_pooled_o_macro_acc']:.3f} pass={p['M2_pass']}  "
          f"M3 crossed {m3} pass={p['M3_alignment_pass']}  -> {args.out}")


if __name__ == "__main__":
    main()
