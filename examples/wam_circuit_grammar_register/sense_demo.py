# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Sense embeddings as a second layer over raw-word embeddings (A7).

A follow-up to the grammar fill demo (``fill_demo.py``). There the gate
already gives every candidate word a sense id (register and parse state
pick its role, role and register pick its sense: "sick" is ill in formal
text and great in casual text). Here the sense id picks the candidate's
*embedding*:

* **Layer 1** is a raw-word table ``E`` (one vector per word).
* **Layer 2** turns a word's vector into its vector in a sense. Arms:

  - ``W``      ``E[w]`` (no second layer)
  - ``S``      ``E[w] + Δ[sense]``, a stored delta per word sense
  - ``C``      ``E[w] + Δ[concept(sense)]``, a delta per concept, shared
               by the senses of different words that mean the same thing
               ("sick" and "cool" in casual praise)
  - ``Cshuf``  as C with a shuffled sense-to-concept map of the same group
               sizes: does *correct* sharing matter, or any sharing?
  - ``Flr``    ``E[w] + U_c V_cᵀ E[w]``, a rank-2 function of the base
               vector per concept
  - ``Frot``   ``E[w]`` turned by a learned signed angle θ_c in the plane
               of ``E[w]`` and the base vector of the concept's anchor word
               (praise: "awesome", cold_temp: "cold"); only θ_c is learned,
               the two vectors give the plane and the sign the way round.
               Norm kept, O(D) per word; a concept with no anchor, or a
               word that is its own anchor, is left as it is
  - ``I``      an independent vector per non-plain sense (no ``E[w]``)

  The sense ``plain`` (a word's only sense) is the identity in every arm.
  ``--frozen`` keeps ``E`` fixed at its random start (a stand-in for a
  frozen embedding model, not pretrained semantics).

The scorer is ``q(ctx) · e(w, sense) + b_w`` plus the grammar evidence and
register of the fill demo, unchanged. This scores candidate *output*
words; it does not contextualize the input tokens.

The question is transfer to a rare sense. "sick" is mostly ill and rarely
praise; "cool" mostly praise and rarely chilly; "cold" is chilly and
"awesome" praise, often. The rare senses appear as targets k times in
training (k = 0: never as a positive target, though still a candidate in
every softmax). The predeclared metric is fit-to-context on held-out
rare-sense sentences: the share of same-class distractors with no sense
for that context (old, new, big, quick) that the target outscores, ties
½, macro-averaged over the two rare senses.

Usage (from repo root; needs swipl, numpy and jax):
  python3 examples/wam_circuit_grammar_register/sense_demo.py            # seed 0, k 0 and 2
  python3 examples/wam_circuit_grammar_register/sense_demo.py --sweep    # seeds 0-4, k 0, 2, 6
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fill_demo as fd  # noqa: E402

ARMS = ("W", "S", "C", "Cshuf", "Flr", "Frot", "I")
FROZEN_ARMS = ("W", "C", "Flr", "Frot")
DISTRACTORS = ("old", "new", "big", "quick")
# Added after the first run (not predeclared): the unrelated adjectives
# above are rarer training targets than sick and cool, so a word's bias
# alone can beat them. The approximately frequency-matched distractor is
# the frequent word of the *other* concept (20 training targets, against
# 20 + k for the rare word): can the model tell that the rare sense fits
# this context better?
CROSS_DISTRACTOR = {("praise", "sick"): ("cold",), ("temp", "cool"): ("awesome",)}
# Same-concept competitors (secondary; a shared delta can't separate them).
SAME_CONCEPT = {("praise", "sick"): ("cool", "awesome"), ("temp", "cool"): ("cold",)}
RANK = 2
EPS = 1e-6

# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

SLOTS = dict(fd.SLOTS)
SLOTS.update({
    "thing": ["game", "plan", "meeting", "lunch", "team"],
    "place": ["room", "office", "hall", "kitchen"],
    "health": ["and stayed in bed", "with a fever", "all week"],
    "chill": ["at night", "in winter", "this morning"],
})

# Training contexts: (register, text, answer). Frequent senses N times
# each, rare senses k times (the rare word with its rare sense).
TRAIN_CTX = {
    "praise": ("casual", "{ccue} {det} {thing} was _ {ccue}"),
    "temp": ("formal", "{fcue} {det} {place} was _ {chill}"),
    "ill": ("formal", "{fcue} {pron} was _ {health}"),
}
# Held-out contexts: other wording, same uses.
TEST_CTX = {
    "praise": ("casual", "{ccue} honestly {pron} thought {det} {thing} was _"),
    "temp": ("formal", "{fcue} the air in {det} {place} was _ {chill}"),
    "ill": ("formal", "{fcue} {det} doctor said {pron} was _"),
}
# The fill demo's templates, minus the two whose blank draws sick or cool
# ("she was _" formal, "the game was _" casual): those are exactly the
# uses this demo controls, and left in they would add rare-sense targets
# at k = 0. check_sense_counts/3 asserts the routed counts.
SENSE_WORDS = ("sick", "cool", "cold", "awesome")
BASE_TRAIN = [(r, t) for r, t in fd.TRAIN
              if not any(w in fd.SLOTS.get(tok[2:], ()) for tok in t.split() if tok.startswith("_:")
                         for w in SENSE_WORDS)]

FREQUENT = [("praise", "cool"), ("praise", "awesome"), ("temp", "cold"), ("ill", "sick")]
RARE = [("praise", "sick"), ("temp", "cool")]


def _fill(t: str, rng: random.Random) -> List[str]:
    out = []
    for tok in t.split():
        if tok.startswith("{") and tok.endswith("}"):
            out += rng.choice(SLOTS[tok[1:-1]]).split()
        else:
            out.append(tok)
    return out


def sense_rows(ctx: dict, uses, n: int, rng: random.Random, seen: set) -> list:
    rows = []
    for c, word in uses:
        reg, t = ctx[c]
        got, tries = 0, 0
        while got < n and tries < n * 50:
            tries += 1
            toks = _fill(t, rng)
            key = " ".join(toks)
            if key in seen:
                continue
            seen.add(key)
            rows.append((reg, toks, word, c))
            got += 1
    return rows


def build_data(G: fd.Grammar, seed: int, k: int, n_freq: int = 20, n_test: int = 12,
               per_template: int = 6, swipl: str = "swipl"):
    """Training rows (the fill demo's templates plus the sense contexts) and
    a held-out set that depends only on the seed, never on k, so every k
    and arm is scored on the same sentences."""
    rng_te = random.Random(1000 + seed)
    seen_te: set = set()
    test = sense_rows(TEST_CTX, FREQUENT + RARE, n_test, rng_te, seen_te)
    rng = random.Random(seed)
    base = [(r, t, a, "fill") for r, t, a in fd.expand(BASE_TRAIN, rng, per_template)]
    seen_tr = set(" ".join(t) for _, t, _, _ in base) | seen_te
    rng_k = random.Random(2000 + seed)
    # the same frequent rows for every k; k rare rows on top
    freq = sense_rows(TRAIN_CTX, FREQUENT, n_freq, rng_k, seen_tr)
    rare = sense_rows(TRAIN_CTX, RARE, k, random.Random(3000 + seed), seen_tr) if k else []
    train = base + freq + rare
    overlap = set(" ".join(t) for _, t, _, _ in train) & set(" ".join(t) for _, t, _, _ in test)
    if overlap:
        raise ValueError(f"held-out sentences also in training: {sorted(overlap)[:3]}")
    tr = fd.prepare([(r, t, a) for r, t, a, _ in train], G, swipl)
    te = fd.prepare([(r, t, a) for r, t, a, _ in test], G, swipl)
    tr["use"] = [u for _, _, _, u in train]
    te["use"] = [u for _, _, _, u in test]
    tr["word"] = [a for _, _, a, _ in train]
    te["word"] = [a for _, _, a, _ in test]
    tr["sense_counts"] = check_sense_counts(G, tr, k, n_freq)
    return tr, te


def routed_senses(G: fd.Grammar, d) -> List[Tuple[str, str]]:
    """(word, sense) of every target, routed by the sentence's own
    register and parse state (the oracle route)."""
    return [(G.words[d["y"][i]], G.senses[G.sense[d["reg"][i], d["states"][i], d["y"][i]]])
            for i in range(len(d["y"]))]


def check_sense_counts(G: fd.Grammar, tr, k: int, n_freq: int) -> Dict[str, object]:
    """Count positive targets per (word, sense) over the whole training
    set by their routed sense, not by template, and assert the design:
    each rare sense exactly k times, each frequent sense n_freq times, and
    no other source of the sense words."""
    from collections import Counter
    c = Counter(f"{w}/{s}" for w, s in routed_senses(G, tr))
    want = {"sick/great": k, "cool/chilly": k, "sick/ill": n_freq, "cool/excellent": n_freq,
            "cold/cold_chilly": n_freq, "awesome/awesome_great": n_freq}
    got = {key: c.get(key, 0) for key in want}
    others = {key: n for key, n in c.items() if key.split("/")[0] in SENSE_WORDS and key not in want}
    if got != want or others:
        raise ValueError(f"routed sense counts {got} (want {want}), unexpected {others}")
    # Per concept: positive targets of its senses (what a concept delta
    # sees), and, for concepts with an anchor, targets of words other than
    # the anchor (the only direct positives a rotation angle gets; a
    # concept with no anchor has none). Zeros are listed.
    sc = G.t["sense_concept"]
    anchor = G.t["concept_anchor"]
    concepts = G.t["concepts"]
    per_concept = {c: 0 for c in concepts if c != "plain"}
    rotation = {concepts[i]: 0 for i, a in enumerate(anchor) if a >= 0}
    for w, s in routed_senses(G, tr):
        kk = sc[G.senses.index(s)]
        if concepts[kk] == "plain":
            continue
        per_concept[concepts[kk]] += 1
        if anchor[kk] >= 0 and G.words[anchor[kk]] != w:
            rotation[concepts[kk]] += 1
    return {"per_sense": got, "targets_per_concept": per_concept,
            "anchored_non_self_targets": rotation}


# ---------------------------------------------------------------------------
# Second layer
# ---------------------------------------------------------------------------


def shuffled_concepts(sense_concept: np.ndarray, plain: int, seed: int) -> np.ndarray:
    """A sense-to-concept map with the same group sizes as the real one,
    the senses reassigned at random (plain stays plain), so no group holds
    the same senses as before."""
    rng = np.random.default_rng(seed)
    idx = [i for i in range(len(sense_concept)) if sense_concept[i] != plain]
    for _ in range(1000):
        perm = rng.permutation(idx)
        out = sense_concept.copy()
        out[perm] = sense_concept[idx]
        groups = lambda m: {frozenset(np.nonzero(m == c)[0]) for c in set(m[idx])}
        if not (groups(out) & {g for g in groups(sense_concept) if len(g) > 1}):
            return out
    raise RuntimeError("no shuffle broke every shared group")


def plane_rotate(e, c, theta, jnp):
    """Turn e by theta in the plane of e and c, oriented toward c; norm
    kept. A zero e, a zero c, or c parallel or antiparallel to e leaves e
    exactly as it is (the plane is undefined). Every division is by a
    guarded denominator (replaced by 1 where it would be near zero), so
    outputs and gradients stay finite on both branches."""
    TINY = 1e-12
    en2 = jnp.sum(e * e, -1, keepdims=True)
    cn2 = jnp.sum(c * c, -1, keepdims=True)
    ok_e, ok_c = en2 > TINY, cn2 > TINY
    n = jnp.sqrt(jnp.where(ok_e, en2, 1.0))
    u = e / n
    cn = c / jnp.sqrt(jnp.where(ok_c, cn2, 1.0))
    w = cn - jnp.sum(cn * u, -1, keepdims=True) * u
    wn2 = jnp.sum(w * w, -1, keepdims=True)
    ok = ok_e & ok_c & (wn2 > 1e-8)
    v = w / jnp.sqrt(jnp.where(ok, wn2, 1.0))
    th = jnp.where(ok, theta, 0.0)
    rot = n * (jnp.cos(th) * u + jnp.sin(th) * v)
    return jnp.where(ok, rot, e)


def init_params(arm: str, D: int, d_ctx: int, d_reg: int, V: int, R: int, NS: int, NK: int,
                nrules: int, seed: int):
    import jax
    import jax.numpy as jnp
    ks = jax.random.split(jax.random.PRNGKey(seed), 8)
    p = {"Wq": 0.05 * jax.random.normal(ks[0], (d_ctx, D)),
         "E": 0.1 * jax.random.normal(ks[1], (V, D)),
         "b": jnp.zeros(V),
         "U": 0.01 * jax.random.normal(ks[2], (d_reg, R)), "c": jnp.zeros(R),
         "w_for": jnp.zeros((R, nrules)), "w_against": jnp.zeros((R, nrules)),
         "k_for": jnp.array(1.0), "k_against": jnp.array(1.0)}
    if arm == "S":
        p["Dl"] = jnp.zeros((NS, D))
    elif arm in ("C", "Cshuf"):
        p["Dl"] = jnp.zeros((NK, D))
    elif arm == "Flr":
        p["Ul"] = jnp.zeros((NK, D, RANK))                    # zero: identity start
        p["Vl"] = 0.1 * jax.random.normal(ks[3], (NK, D, RANK))
    elif arm == "Frot":
        p["theta"] = jnp.zeros(NK)                            # zero: identity start
    elif arm == "I":
        p["Si"] = 0.1 * jax.random.normal(ks[5], (NS, D))
    return p


def sense_embed(arm: str, p, sense, sc, plain_s, jnp, anchor=None):
    """e(w, sense) for a (..., V) array of sense ids: (..., V, D). anchor:
    per concept the anchor word's index, -1 for none (Frot only)."""
    E = p["E"]
    base = jnp.broadcast_to(E, sense.shape + E.shape[-1:])   # rows follow the V axis
    is_plain = (sense == plain_s)[..., None]
    if arm == "W":
        return base
    if arm == "S":
        return base + jnp.where(is_plain, 0.0, p["Dl"][sense])
    concept = sc[sense]
    if arm in ("C", "Cshuf"):
        return base + jnp.where(is_plain, 0.0, p["Dl"][concept])
    if arm == "Flr":
        Ul, Vl = p["Ul"][concept], p["Vl"][concept]           # (..., V, D, r)
        delta = jnp.einsum("...vdr,...ver,...ve->...vd", Ul, Vl, base)
        return base + jnp.where(is_plain, 0.0, delta)
    if arm == "Frot":
        a = anchor[concept]                                   # (..., V)
        word = jnp.broadcast_to(jnp.arange(sense.shape[-1]), sense.shape)
        # no anchor, or the word is its own anchor: identity, by id
        keep = (is_plain | ((a < 0) | (a == word))[..., None])
        c = E[jnp.where(a >= 0, a, 0)]
        rot = plane_rotate(base, c, p["theta"][concept][..., None], jnp)
        return jnp.where(keep, base, rot)
    if arm == "I":
        return jnp.where(is_plain, base, p["Si"][sense])
    raise ValueError(arm)


class Model:
    def __init__(self, G: fd.Grammar, arm: str, D: int, frozen: bool, seed: int, shuffle_seed: int):
        self.G, self.arm, self.D, self.frozen = G, arm, D, frozen
        self.plain_s = G.senses.index("plain")
        sc = np.array(G.t["sense_concept"])
        self.plain_k = int(sc[self.plain_s])
        if arm == "Cshuf":
            sc = shuffled_concepts(sc, self.plain_k, shuffle_seed)
        self.sc = sc
        self.anchor = np.array(G.t["concept_anchor"])
        self.seed = seed

    def logits(self, p, d, picks=None, oracle=False, raw_fallback=False):
        """Fill logits (n, V): the scorer with sense embeddings, plus the
        grammar. Training (picks None) blends the registers' embeddings and
        grammar answers by the register softmax. Inference takes the picked
        (or oracle) register's embeddings, and with no pick their blend
        (or, with raw_fallback, the raw word vector); the grammar evidence
        at inference is the fill demo's (fd.grammar_evidence)."""
        import jax
        import jax.numpy as jnp
        from wam_circuit_py.relaxed_logic import soft_gate, context_mix
        G = self.G
        R = len(G.registers)
        sense = jnp.asarray(np.transpose(G.sense[:, d["states"], :], (1, 0, 2)))   # (n, R, V)
        E = jax.lax.stop_gradient(p["E"]) if self.frozen else p["E"]
        pp = dict(p, E=E)
        e = sense_embed(self.arm, pp, sense, jnp.asarray(self.sc), self.plain_s, jnp,
                        jnp.asarray(self.anchor))                                  # (n, R, V, D)
        zr = d["Xr"] @ p["U"] + p["c"]
        pi = jax.nn.softmax(zr, -1)
        if picks is not None:
            rows = []
            for i, pk in enumerate(picks):
                r = int(d["reg"][i]) if oracle else pk
                rows.append(np.eye(R)[r] if r is not None else None)
            sel = np.array([r is not None for r in rows])
            onehot = jnp.asarray(np.stack([r if r is not None else np.zeros(R) for r in rows]))
            pi = jnp.where(jnp.asarray(sel)[:, None], onehot, pi)
        ev = jnp.einsum("nr,nrvd->nvd", pi, e)
        if picks is not None and raw_fallback and not oracle:
            nopick = jnp.asarray([pk is None for pk in picks])[:, None, None]
            ev = jnp.where(nopick, jnp.broadcast_to(E, ev.shape), ev)
        q = d["Xc"] @ p["Wq"]
        lm = jnp.einsum("nd,nvd->nv", q, ev) + p["b"]
        if picks is not None:
            # Inference: the embeddings are picked or blended above; the
            # grammar keeps #4577's policy (picked register, or with no
            # pick only the rules every register agrees on; hard mask;
            # finite scores; abstention through top_fill).
            mode = "oracle" if oracle else "picked"
            ev_g = fd.grammar_evidence({k: np.asarray(v) for k, v in p.items()},
                                       d["B"], d["rule"], mode, picks, d["reg"])
            lm = np.asarray(lm)
            if not np.all(np.isfinite(lm)):
                raise ValueError("non-finite word score")
            F, A, H = ev_g
            z = (lm + fd._softplus(np.asarray(p["k_for"])) * 4.0 * F
                 - fd._softplus(np.asarray(p["k_against"])) * 4.0 * A)
            if not np.all(np.isfinite(z[~H])):
                raise ValueError("non-finite combined score on a kept candidate")
            return np.where(H, -np.inf, z), np.asarray(zr)
        B = jnp.asarray(d["B"])
        rule = d["rule"]
        wf = jnp.swapaxes(jax.nn.sigmoid(p["w_for"])[:, rule], 0, 1)
        wa = jnp.swapaxes(jax.nn.sigmoid(p["w_against"])[:, rule], 0, 1)
        g = soft_gate(B[..., 0], B[..., 1], B[..., 2], B[..., 3], tau=0.05, w_for=wf, w_against=wa)
        mix = context_mix(zr[:, None, :], jnp.swapaxes(g["for"], 1, 2),
                          jnp.swapaxes(g["against"], 1, 2))
        hard = jnp.all((B[..., 1] == 1) & (B[..., 0] == 0), axis=1)
        z = (lm + jax.nn.softplus(p["k_for"]) * 4.0 * mix["for"]
             - jax.nn.softplus(p["k_against"]) * 4.0 * mix["against"])
        return jnp.where(hard, -jnp.inf, z), zr


def train(model: Model, tr, steps: int = 400, lr: float = 0.05, l2: float = 1e-3):
    import jax
    import jax.numpy as jnp
    G = model.G
    R, S, K = len(G.registers), len(G.states), len(G.classes)
    fd.check_targets_eligible(tr["B"], tr["y"])
    p = init_params(model.arm, model.D, tr["Xc"].shape[1], tr["Xr"].shape[1], len(G.words), R,
                    len(G.senses), len(G.t["concepts"]), S * K, model.seed)
    y = jnp.asarray(tr["y"])
    reg = jnp.asarray(tr["reg"])

    def loss_fn(p):
        z, zr = model.logits(p, tr)
        nll = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(z, -1), y[:, None], 1))
        nll = nll - jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(zr, -1), reg[:, None], 1))
        return nll + l2 * (jnp.sum(p["Wq"] ** 2) + jnp.sum(p["U"] ** 2))

    m = jax.tree_util.tree_map(jnp.zeros_like, p)
    v = jax.tree_util.tree_map(jnp.zeros_like, p)
    grad = jax.jit(jax.value_and_grad(loss_fn))
    t0 = time.perf_counter()
    for t in range(1, steps + 1):
        val, g = grad(p)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree_util.tree_map(
            lambda q, a, b: q - lr * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8),
            p, m, v)
    secs = time.perf_counter() - t0
    if not np.isfinite(float(val)):
        raise ValueError("non-finite training loss")
    return {k: np.asarray(x) for k, x in p.items()}, float(val), secs


def param_count(arm: str, D: int, G: fd.Grammar) -> Dict[str, int]:
    """Second-layer parameters only (the scorer, E and grammar are shared
    by every arm). ``second_layer_params`` counts the *effective* ones
    (rows of non-plain senses or concepts; for Frot, angles of anchored
    concepts); ``stored_entries`` the tensors as allocated, plain's and
    unanchored rows included; ``id_tables`` the integer maps each arm also
    keeps (sense ids, sense to concept, concept to anchor), not counted
    as parameters."""
    NS, NK = len(G.senses), len(G.t["concepts"])
    nonplain_s, nonplain_k = NS - 1, NK - 1
    second = {"W": 0, "S": nonplain_s * D, "C": nonplain_k * D, "Cshuf": nonplain_k * D,
              "Flr": nonplain_k * 2 * D * RANK,
              "Frot": int(sum(a >= 0 for a in G.t["concept_anchor"])),
              "I": nonplain_s * D}[arm]
    stored = {"W": 0, "S": NS * D, "C": NK * D, "Cshuf": NK * D, "Flr": NK * 2 * D * RANK,
              "Frot": NK, "I": NS * D}[arm]
    ids = {"W": 0, "S": 1, "C": 2, "Cshuf": 2, "Flr": 2, "Frot": 3, "I": 1}[arm]
    return {"second_layer_params": second, "stored_entries": stored, "id_tables": ids}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def pairwise_wins(z: np.ndarray, target: int, distractors: Sequence[int]) -> float:
    """Share of distractors the target outscores; ties count ½."""
    t = z[target]
    return float(np.mean([1.0 if t > z[j] else 0.5 if t == z[j] else 0.0 for j in distractors]))


def evaluate(model: Model, p, te, scale: int = 8, theta: int = 8) -> Dict[str, object]:
    import jax
    import jax.numpy as jnp
    G = model.G
    wi = {w: i for i, w in enumerate(G.words)}
    dis = [wi[w] for w in DISTRACTORS]
    Lr = te["Xr"] @ p["U"] + p["c"]
    picks = [fd.pick_ref(fd.int_scores(Lr[i], scale), theta) for i in range(len(te["y"]))]
    out: Dict[str, object] = {"no_pick_share": float(np.mean([q is None for q in picks]))}
    for mode, kw in (("predicted", {}), ("oracle", {"oracle": True}),
                     ("predicted_raw_fallback", {"raw_fallback": True})):
        z, _ = model.logits(p, te, picks=picks, **kw)
        lp = np.asarray(jax.nn.log_softmax(jnp.asarray(z), -1))
        per = {}
        for use, word in RARE + FREQUENT:
            idx = [i for i in range(len(te["y"])) if te["use"][i] == use and te["word"][i] == word]
            if not idx:
                continue
            per[f"{word}/{use}"] = {
                "n": len(idx),
                "fit_to_context": float(np.mean([pairwise_wins(z[i], te["y"][i], dis) for i in idx])),
                **({"vs_other_concept": float(np.mean([pairwise_wins(z[i], te["y"][i],
                                                                     [wi[w] for w in CROSS_DISTRACTOR[(use, word)]])
                                                       for i in idx])),
                    "vs_same_concept": float(np.mean([pairwise_wins(z[i], te["y"][i],
                                                                    [wi[w] for w in SAME_CONCEPT[(use, word)]])
                                                      for i in idx]))}
                   if (use, word) in CROSS_DISTRACTOR else {}),
                "top1": float(np.mean([fd.top_fill(z[i:i + 1])[0] == te["y"][i] for i in idx])),
                "nll": float(-np.mean([lp[i, te["y"][i]] for i in idx])),
            }
        rare_keys = [f"{w}/{u}" for u, w in RARE]
        freq_keys = [f"{w}/{u}" for u, w in FREQUENT]
        out[mode] = {
            "per_sense": per,
            "rare_fit_to_context": float(np.mean([per[k]["fit_to_context"] for k in rare_keys])),
            "rare_vs_other_concept": float(np.mean([per[k]["vs_other_concept"] for k in rare_keys])),
            "rare_vs_same_concept": float(np.mean([per[k]["vs_same_concept"] for k in rare_keys])),
            "frequent_fit_to_context": float(np.mean([per[k]["fit_to_context"] for k in freq_keys])),
            "frequent_top1": float(np.mean([per[k]["top1"] for k in freq_keys])),
        }
    return out


def run_one(G, arm: str, k: int, seed: int, D: int = 16, frozen: bool = False,
            steps: int = 400, data=None, swipl: str = "swipl") -> dict:
    tr, te = data if data is not None else build_data(G, seed, k, swipl=swipl)
    model = Model(G, arm, D, frozen, seed, shuffle_seed=seed)
    p, loss, secs = train(model, tr, steps=steps)
    res = evaluate(model, p, te)
    res.update({"arm": arm, "k": k, "seed": seed, "frozen": frozen, "D": D,
                "train_sense_counts": tr["sense_counts"],
                "train_loss": loss, "train_seconds": secs, **param_count(arm, D, G)})
    return res, p, model


# ---------------------------------------------------------------------------
# Exact lookup cross-check (S and C)
# ---------------------------------------------------------------------------


def quantize(x: np.ndarray, scale: int) -> np.ndarray:
    q = np.rint(np.asarray(x, dtype=np.float64) * scale)
    if not np.all(np.isfinite(q)) or np.abs(q).max(initial=0) > 2 ** 24:
        raise ValueError("embedding off the exact grid at this scale")
    return q.astype(np.int64)


def exact_check(model: Model, p, scale: int = 1024, swipl: str = "swipl") -> dict:
    """E and the delta table quantized separately at one scale; the exact
    circuit's integer sum must equal the Python integer sum for every
    (register, state, word)."""
    G = model.G
    if model.arm not in ("S", "C"):
        raise ValueError("exact lookup is for the stored-delta arms S and C")
    D = model.D
    Eq = quantize(p["E"], scale)
    Dq = quantize(p["Dl"], scale)
    Dq[0 if model.arm == "S" else model.plain_k] = 0       # plain's row is zero (and fixed)
    if model.arm == "C" and model.plain_k != 0:
        raise ValueError("plain concept must be row 0")
    R, S, V = len(G.registers), len(G.states), len(G.words)
    cases = [[r, s, w] for r in range(R) for s in range(S) for w in range(V)]
    payload = {"mode": "sense" if model.arm == "S" else "concept", "d": D,
               "word_emb": Eq.reshape(-1).tolist(), "delta": Dq.reshape(-1).tolist(),
               "cases": cases}
    out = fd._swipl("vector_file", payload, swipl)
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    if len(rows) != len(cases):
        raise RuntimeError(f"{len(rows)} results for {len(cases)} cases")
    agree = 0
    for (r, s, w), o in zip(cases, rows):
        sid = G.sense[r, s, w]
        row = sid if model.arm == "S" else model.sc[sid]
        want = (Eq[w] + Dq[row]).tolist()
        agree += o["status"] == "ok" and o["vector"] == want
    return {"cases": len(cases), "agree": agree, "scale": scale}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def sweep(seeds=(0,), ks=(0, 2), arms=ARMS, frozen_arms=FROZEN_ARMS, D: int = 16,
          steps: int = 400, swipl: str = "swipl", exact: bool = True) -> dict:
    G = fd.Grammar(json.loads(fd._swipl("dump_tables_all", swipl=swipl)))
    results, exact_res = [], {}
    for seed in seeds:
        for k in ks:
            data = build_data(G, seed, k, swipl=swipl)
            for frozen, arm_list in ((False, arms), (True, frozen_arms)):
                for arm in arm_list:
                    res, p, model = run_one(G, arm, k, seed, D, frozen, steps, data, swipl)
                    results.append(res)
                    if exact and not frozen and arm in ("S", "C") and seed == seeds[0] and k == ks[0]:
                        exact_res[arm] = exact_check(model, p, swipl=swipl)
    return {"results": results, "exact": exact_res, "seeds": list(seeds), "ks": list(ks), "D": D,
            "rare": [f"{w}/{u}" for u, w in RARE], "frequent": [f"{w}/{u}" for u, w in FREQUENT]}


def summarize(sw: dict) -> dict:
    """Mean over seeds of the primary metric per (frozen, arm, k), and the
    paired difference against W with its sign count."""
    rows = sw["results"]
    out = {}
    for frozen in (False, True):
        for k in sw["ks"]:
            base = {r["seed"]: r["predicted"]["rare_fit_to_context"]
                    for r in rows if r["arm"] == "W" and r["k"] == k and r["frozen"] == frozen}
            for arm in {r["arm"] for r in rows if r["frozen"] == frozen}:
                rs = [r for r in rows if r["arm"] == arm and r["k"] == k and r["frozen"] == frozen]
                if not rs:
                    continue
                diffs = [r["predicted"]["rare_fit_to_context"] - base[r["seed"]] for r in rs]
                base2 = {r["seed"]: r["predicted"]["rare_vs_other_concept"]
                         for r in rows if r["arm"] == "W" and r["k"] == k and r["frozen"] == frozen}
                d2 = [r["predicted"]["rare_vs_other_concept"] - base2[r["seed"]] for r in rs]
                out[f"{'frozen' if frozen else 'trained'}/{arm}/k{k}"] = {
                    "rare_fit": float(np.mean([r["predicted"]["rare_fit_to_context"] for r in rs])),
                    "rare_vs_other": float(np.mean([r["predicted"]["rare_vs_other_concept"] for r in rs])),
                    "rare_vs_same": float(np.mean([r["predicted"]["rare_vs_same_concept"] for r in rs])),
                    "other_diff_vs_W": float(np.mean(d2)),
                    "other_seeds_better": int(sum(d > 0 for d in d2)),
                    "other_seeds_worse": int(sum(d < 0 for d in d2)),
                    "rare_fit_oracle": float(np.mean([r["oracle"]["rare_fit_to_context"] for r in rs])),
                    "per_rare": {s: float(np.mean([r["predicted"]["per_sense"][s]["fit_to_context"]
                                                   for r in rs])) for s in sw["rare"]},
                    "frequent_top1": float(np.mean([r["predicted"]["frequent_top1"] for r in rs])),
                    "diff_vs_W": float(np.mean(diffs)),
                    "seeds_better_than_W": int(sum(d > 0 for d in diffs)),
                    "seeds_worse_than_W": int(sum(d < 0 for d in diffs)),
                    "seeds": len(rs),
                    "second_layer_params": rs[0]["second_layer_params"],
                    "train_seconds": float(np.mean([r["train_seconds"] for r in rs])),
                }
    return out


def report(sw: dict) -> str:
    s = summarize(sw)
    lines = [f"D = {sw['D']}, seeds {sw['seeds']}, rare senses {', '.join(sw['rare'])}; "
             "fit to context = share of distractors (old, new, big, quick) the target outscores"]
    lines.append(f"{'arm':22s} {'rare fit':>8s} {'oracle':>7s}  "
                 + "  ".join(f"{x:>13s}" for x in sw["rare"])
                 + f"  {'freq top1':>9s} {'vs W':>6s} {'+/-':>5s} {'vs other':>8s} {'vs W':>6s} {'+/-':>5s} "
                 f"{'vs same':>7s} {'params':>6s} {'train s':>7s}")
    for key in sorted(s, key=lambda x: (x.split('/')[0], int(x.split('/')[2][1:]), ARMS.index(x.split('/')[1]))):
        e = s[key]
        lines.append(f"{key:22s} {e['rare_fit']:8.3f} {e['rare_fit_oracle']:7.3f}  "
                     + "  ".join(f"{e['per_rare'][x]:13.3f}" for x in sw["rare"])
                     + f"  {e['frequent_top1']:9.3f} {e['diff_vs_W']:+6.3f} "
                     f"{e['seeds_better_than_W']}/{e['seeds_worse_than_W']:<3d} "
                     f"{e['rare_vs_other']:8.3f} {e['other_diff_vs_W']:+6.3f} "
                     f"{e['other_seeds_better']}/{e['other_seeds_worse']:<3d} {e['rare_vs_same']:7.3f} "
                     f"{e['second_layer_params']:6d} {e['train_seconds']:7.1f}")
    nop = np.mean([r["no_pick_share"] for r in sw["results"]])
    lines.append(f"register not picked on {nop:.1%} of held-out sentences (mean over runs)")
    for arm, e in sw["exact"].items():
        lines.append(f"exact lookup ({arm}): {e['agree']}/{e['cases']} vectors equal at scale {e['scale']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweep", action="store_true", help="seeds 0-4, k 0, 2, 6")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--json", help="write every run as JSON")
    a = ap.parse_args(argv)
    if a.sweep:
        sw = sweep(seeds=(0, 1, 2, 3, 4), ks=(0, 2, 6), D=a.dim, steps=a.steps)
    else:
        sw = sweep(seeds=(0,), ks=(0, 2), D=a.dim, steps=a.steps)
    print(report(sw))
    if a.json:
        Path(a.json).write_text(json.dumps(sw, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
