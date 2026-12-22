# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Context mixing for the word "normal" (A7, #4521, on #4539's contexts).

"normal" means perpendicular in geometry, Gaussian in statistics and
ordinary in everyday use. Each field is a context with exact rule tables
(``normal_senses.pl``). A classifier reads the words around "normal" and
scores the fields; the gate passes the picked field's id, which is the
sense id of "normal", to the rule tables.

* **Training** blends each field's exact two-channel answer by the
  classifier's softmax weights (``relaxed_logic.context_mix``) and takes a
  loss on the blend. The rule tables are fixed and exact, so the gradient
  reaches only the classifier. There are no field labels in the loss: the
  classifier learns the field from which claims hold in each sentence.
* **Inference** turns the logits into integer scores and runs the exact
  pick-and-route circuit (``cir_run_context_infer/4``): the top field when
  its margin clears θ, otherwise every field is reported.

The encoder is frozen. By default it is a hashed bag of words and
character trigrams (a fixed random projection, nothing learned, no
download), standing in for a small embedding model; pass any frozen
encoder to ``run`` (``encode=``) to use a real one.

Every (sentence, claim) pair is scored: a sentence asks each of the six
claims about "normal", and the expected answer is the exact answer in the
sentence's own field (``unknown`` where the field has no rule). So an
everyday sentence expects "the normal is at right angles to the surface"
to be unknown, which pooling every field would get wrong.

Usage (from repo root; needs swipl, numpy and jax):
  python3 examples/wam_circuit_word_senses/normal_senses_demo.py
  python3 examples/wam_circuit_word_senses/normal_senses_demo.py --json out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PL = HERE / "normal_senses.pl"
sys.path.insert(0, str(REPO / "src" / "unifyweaver" / "targets"))

SCORE_MAX = 2 ** 23          # cx_score grid in wam_circuit_contexts
WORD = "normal"

# ---------------------------------------------------------------------------
# Exact tables (from the Prolog circuit)
# ---------------------------------------------------------------------------


def load_tables(swipl: str = "swipl") -> dict:
    """Per-field exact answers for every claim, from ``dump_tables``."""
    out = subprocess.run(
        [swipl, "-q", "-g", "dump_tables", "-t", "halt", str(PL)],
        cwd=REPO, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def exact_infer(cases: List[dict], swipl: str = "swipl") -> List[dict]:
    """Run ``cir_run_context_infer/4`` (pick and route) on each case."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cases, f)
        path = f.name
    try:
        out = subprocess.run(
            [swipl, "-q", "-g", "infer_file", "-t", "halt", str(PL), "--", path],
            cwd=REPO, check=True, capture_output=True, text=True).stdout
    finally:
        os.unlink(path)
    return [json.loads(line) for line in out.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Made-up sentences
# ---------------------------------------------------------------------------

SLOTS = {
    "surf": ["plane", "surface", "mesh", "triangle", "sphere", "face"],
    "samp": ["sample", "data", "errors", "measurements", "scores"],
    "fam": ["family", "kids", "friends", "neighbours", "parents"],
}

# (field, template); {N} is the word "normal".
TRAIN = [
    ("geometry", "compute the {N} vector to the {surf}"),
    ("geometry", "the {N} at each vertex of the {surf} has unit length"),
    ("geometry", "the {N} is orthogonal to the tangent of the curve"),
    ("geometry", "take the cross product to get the {N} of the {surf}"),
    ("geometry", "flip the {N} so it points out of the {surf}"),
    ("geometry", "does the {N} lie inside the {surf}"),
    ("statistics", "the residuals follow a {N} distribution"),
    ("statistics", "assume the {samp} are {N} with mean zero and unit variance"),
    ("statistics", "fit a {N} curve to the histogram of the {samp}"),
    ("statistics", "the z score assumes a {N} distribution of the {samp}"),
    ("statistics", "the {N} distribution is centred on the average of the {samp}"),
    ("statistics", "a {N} density has a long right tail"),
    ("everyday", "it was just a {N} day at work"),
    ("everyday", "she had a {N} week with the {fam}"),
    ("everyday", "is it {N} to feel tired after lunch"),
    ("everyday", "my {fam} say it is {N} to be nervous"),
    ("everyday", "he is a pretty {N} guy who likes football"),
    ("everyday", "things are back to {N} at home with the {fam}"),
]

TEST = [
    ("geometry", "the outward {N} of the {surf} sets the lighting angle"),
    ("geometry", "rotate the {N} with the {surf} and renormalise the vector"),
    ("geometry", "can the {N} be tangent to the {surf}"),
    ("statistics", "check whether the {samp} are {N} with a quantile plot"),
    ("statistics", "the {N} curve is symmetric about its mean"),
    ("statistics", "a {N} model of the {samp} has unit variance"),
    ("everyday", "after the holiday life felt {N} again with the {fam}"),
    ("everyday", "do not worry, it is {N} for the {fam} to argue"),
    ("everyday", "a {N} day at home with the kids"),
]

# Sentences that sit between fields, for the weights only (no label).
PROBES = [
    "a {N} person is about average height",
    "the {N} range of scores for most kids in the family",
    "most days at work feel {N} and close to average",
    "the {N} vector of the face in the photo",
    "the {N} vector to the plane",
    "the residuals follow a {N} distribution",
    "it was just a {N} day",
]


def expand(templates, rng: random.Random, per: int) -> List[Tuple[str, str]]:
    out = []
    for field, t in templates:
        seen = set()
        for _ in range(per * 4):
            if len(seen) >= per:
                break
            s = t
            for k, vs in SLOTS.items():
                s = s.replace("{" + k + "}", rng.choice(vs))
            s = s.replace("{N}", WORD)
            if s not in seen:
                seen.add(s)
                out.append((field, s))
    return out


# ---------------------------------------------------------------------------
# Frozen hashed encoder
# ---------------------------------------------------------------------------


def _hash(feat: str, dim: int) -> Tuple[int, float]:
    h = hashlib.blake2b(feat.encode(), digest_size=8).digest()
    v = int.from_bytes(h, "little")
    return v % dim, (1.0 if (v >> 40) & 1 else -1.0)


def hashed_encoder(dim: int = 1024) -> Callable[[Sequence[str]], np.ndarray]:
    """Bag of words and character trigrams around the target word, hashed
    to ``dim`` signed buckets and L2-normalised. Fixed, nothing learned."""

    def encode(sentences: Sequence[str]) -> np.ndarray:
        X = np.zeros((len(sentences), dim), dtype=np.float32)
        for r, s in enumerate(sentences):
            toks = [t.strip(",.?") for t in s.lower().split()]
            for t in toks:
                if not t or t == WORD:
                    continue
                feats = ["w:" + t] + ["c:" + ("<" + t + ">")[i:i + 3]
                                      for i in range(len(t))]
                for f in feats:
                    j, sg = _hash(f, dim)
                    X[r, j] += sg
            n = np.linalg.norm(X[r])
            if n > 0:
                X[r] /= n
        return X

    return encode


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def answer_arrays(tables: dict) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """F[q, c], A[q, c]: the exact for / against bits of claim q in field c."""
    fields = tables["fields"]
    queries = sorted(tables["queries"])
    F = np.array([[a["for"] for a in tables["queries"][q]["answers"]] for q in queries],
                 dtype=np.float32)
    A = np.array([[a["against"] for a in tables["queries"][q]["answers"]] for q in queries],
                 dtype=np.float32)
    return fields, queries, F, A


def train(X: np.ndarray, y_field: np.ndarray, F: np.ndarray, A: np.ndarray,
          steps: int = 400, lr: float = 0.05, l2: float = 1e-3,
          seed: int = 0) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Linear classifier on frozen X, trained only through the blended
    readout. Every sentence asks every claim; its target is the exact
    answer in its own field (y_field is used for the targets, never as a
    label in the loss)."""
    import jax
    import jax.numpy as jnp
    from wam_circuit_py.relaxed_logic import context_mix

    n, d = X.shape
    Q, C = F.shape
    tf = jnp.asarray(F[:, y_field].T)        # (n, Q): target for-bit
    ta = jnp.asarray(A[:, y_field].T)        # (n, Q): target against-bit
    Fq = jnp.asarray(F)[None, :, :]          # (1, Q, C)
    Aq = jnp.asarray(A)[None, :, :]
    Xj = jnp.asarray(X)
    eps = 1e-6

    def loss_fn(params):
        W, b = params
        logits = Xj @ W + b                  # (n, C)
        mix = context_mix(logits[:, None, :], Fq, Aq)
        pf = jnp.clip(mix["for"], eps, 1 - eps)
        pa = jnp.clip(mix["against"], eps, 1 - eps)
        bce = -(tf * jnp.log(pf) + (1 - tf) * jnp.log(1 - pf)
                + ta * jnp.log(pa) + (1 - ta) * jnp.log(1 - pa))
        return jnp.mean(bce) + l2 * jnp.sum(W * W)

    key = jax.random.PRNGKey(seed)
    params = (0.01 * jax.random.normal(key, (d, C)), jnp.zeros(C))
    # Adam, written out (no optax dependency).
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2 = 0.9, 0.999
    grad = jax.jit(jax.value_and_grad(loss_fn))
    hist = []
    for t in range(1, steps + 1):
        val, g = grad(params)
        m = jax.tree_util.tree_map(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
        v = jax.tree_util.tree_map(lambda v_, g_: b2 * v_ + (1 - b2) * g_ * g_, v, g)
        params = jax.tree_util.tree_map(
            lambda p, m_, v_: p - lr * (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + 1e-8),
            params, m, v)
        if t == 1 or t % 50 == 0:
            hist.append(float(val))
    W, b = params
    return np.asarray(W), np.asarray(b), hist


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def int_scores(logits: np.ndarray, scale: int) -> np.ndarray:
    """Logits onto the exact score grid: round(scale * logit), clipped."""
    return np.clip(np.rint(logits * scale), -SCORE_MAX, SCORE_MAX).astype(int)


def pick_ref(scores: Sequence[int], theta: int) -> Optional[int]:
    """context_pick_ref/3: the unique top score with margin >= theta."""
    s = list(scores)
    if len(s) == 1:
        return 0
    top = max(s)
    if s.count(top) != 1:
        return None
    i = s.index(top)
    second = max(x for j, x in enumerate(s) if j != i)
    return i if top - second >= theta else None


def truth_of(f: float, a: float) -> str:
    return {(1, 0): "true", (0, 1): "false", (0, 0): "unknown", (1, 1): "both"}[(int(f), int(a))]


def evaluate(logits: np.ndarray, y: np.ndarray, F: np.ndarray, A: np.ndarray,
             scale: int, theta: int) -> Dict[str, float]:
    """Field accuracy, and claim answers for three ways of using the fields:
    the exact pick (id through the gate; abstain = report), the oracle
    field, and pooling every field (all gates on, no context)."""
    n = len(y)
    Q = F.shape[0]
    top = logits.argmax(axis=1)
    S = int_scores(logits, scale)
    picks = [pick_ref(S[i], theta) for i in range(n)]
    covered = [p is not None for p in picks]
    pick_ok = pool_ok = 0
    picked_pairs = 0
    for i in range(n):
        for q in range(Q):
            want = truth_of(F[q, y[i]], A[q, y[i]])
            pooled = truth_of(F[q].max(), A[q].max())
            pool_ok += pooled == want
            if picks[i] is not None:
                picked_pairs += 1
                pick_ok += truth_of(F[q, picks[i]], A[q, picks[i]]) == want
    return {
        "sentences": n,
        "top_field_accuracy": float(np.mean(top == y)),
        "picked_fraction": float(np.mean(covered)),
        "picked_field_accuracy": float(np.mean([picks[i] == y[i] for i in range(n)
                                                if picks[i] is not None]) if any(covered) else 0.0),
        "picked_claim_accuracy": pick_ok / picked_pairs if picked_pairs else 0.0,
        "pooled_claim_accuracy": pool_ok / (n * Q),
        "oracle_claim_accuracy": 1.0,
    }


def run(encode: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        per_template: int = 6, steps: int = 400, scale: int = 8, theta: int = 8,
        seed: int = 0, swipl: str = "swipl", check_exact: bool = True) -> dict:
    """Train, evaluate, and (check_exact) confirm that the Python pick and
    lookup agree with the exact Prolog circuit on every test case."""
    tables = load_tables(swipl)
    fields, queries, F, A = answer_arrays(tables)
    rng = random.Random(seed)
    tr = expand(TRAIN, rng, per_template)
    te = expand(TEST, rng, per_template)
    enc = encode or hashed_encoder()
    fi = {f: i for i, f in enumerate(fields)}
    Xtr = enc([s for _, s in tr]); ytr = np.array([fi[f] for f, _ in tr])
    Xte = enc([s for _, s in te]); yte = np.array([fi[f] for f, _ in te])
    W, b, hist = train(Xtr, ytr, F, A, steps=steps, seed=seed)
    Ltr = Xtr @ W + b
    Lte = Xte @ W + b
    res = {
        "fields": fields,
        "claims": {q: tables["queries"][q]["text"] for q in queries},
        "scale": scale, "theta": theta,
        "loss": hist,
        "train": evaluate(Ltr, ytr, F, A, scale, theta),
        "test": evaluate(Lte, yte, F, A, scale, theta),
    }
    probes = [p.replace("{N}", WORD) for p in PROBES]
    Lp = enc(probes) @ W + b
    Pp = softmax(Lp)
    Sp = int_scores(Lp, scale)
    res["probes"] = [
        {"sentence": s, "weights": dict(zip(fields, [round(float(x), 3) for x in Pp[i]])),
         "scores": Sp[i].tolist(),
         "picked": (fields[pick_ref(Sp[i], theta)] if pick_ref(Sp[i], theta) is not None
                    else None)}
        for i, s in enumerate(probes)]
    if check_exact:
        Ste = int_scores(Lte, scale)
        cases, refs = [], []
        for i in range(len(te)):
            for qi, q in enumerate(queries):
                cases.append({"query": q, "scores": Ste[i].tolist(), "theta": theta})
                p = pick_ref(Ste[i], theta)
                if p is None:
                    refs.append((None, [truth_of(F[qi, c], A[qi, c]) for c in range(len(fields))]))
                else:
                    refs.append((fields[p], [truth_of(F[qi, p], A[qi, p])]))
        out = exact_infer(cases, swipl)
        agree = sum(1 for o, (pk, tr_) in zip(out, refs)
                    if o["picked"] == pk and [a["truth"] for a in o["answers"]] == tr_)
        res["exact_circuit_agreement"] = {"cases": len(cases), "agree": agree}
    return res


def report(res: dict) -> str:
    f = res["fields"]
    lines = [f"fields: {', '.join(f)}; scores = round({res['scale']} * logit), margin θ = {res['theta']}",
             f"loss: {res['loss'][0]:.3f} -> {res['loss'][-1]:.3f}"]
    for split in ("train", "test"):
        r = res[split]
        lines.append(
            f"{split}: {r['sentences']} sentences, top field {r['top_field_accuracy']:.1%}, "
            f"picked {r['picked_fraction']:.1%} (field right {r['picked_field_accuracy']:.1%}), "
            f"claims right when picked {r['picked_claim_accuracy']:.1%}, "
            f"pooling every field {r['pooled_claim_accuracy']:.1%}")
    if "exact_circuit_agreement" in res:
        e = res["exact_circuit_agreement"]
        lines.append(f"exact circuit agrees with the Python pick on {e['agree']}/{e['cases']} test cases")
    lines.append("probes (weights " + " / ".join(f) + "):")
    for p in res["probes"]:
        w = " / ".join(f"{p['weights'][k]:.2f}" for k in f)
        lines.append(f"  {w}  {'picked ' + p['picked'] if p['picked'] else 'report all'}:  {p['sentence']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--theta", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write the full result as JSON")
    a = ap.parse_args(argv)
    res = run(steps=a.steps, scale=a.scale, theta=a.theta, seed=a.seed)
    print(report(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
