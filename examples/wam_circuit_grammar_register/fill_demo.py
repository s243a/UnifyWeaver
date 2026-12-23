# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Grammar as soft context for filling in a missing word (A7, #4521).

Builds on the context gating of #4539 and the "normal" demo of #4559. A
made-up sentence has one blank; the model scores every word in a small
lexicon for it. Three pieces:

* **A word scorer.** Frozen hashed features of the words around the blank
  (two left, two right, and the bag of the sentence), and a linear score
  per candidate word. This is the "neural" part, standing in for a
  language model.
* **The grammar as soft evidence.** The toy parser in
  ``grammar_register.pl`` turns the words left of the blank into a parse
  state (after a determiner, after the subject, ...). The state picks the
  rule rows, and each candidate's class picks the row: "a noun fits after
  a determiner" is a soft true, "a verb fits there" a soft false, "a
  determiner fits there" a hard false. Soft rules are A7's default layer
  (``relaxed_logic.soft_gate``) with a learnable weight per rule; hard
  false is a Boolean mask, never softened.
* **The register as the grammar's context.** formal is the base grammar
  and casual inherits it with a few overrides (subject drop, "gonna"). A
  classifier reads the words of the sentence itself (all but the blank;
  the markers "lol", "furthermore" are the cues the templates vary) and
  scores the registers, never who wrote it. Training blends the registers' answers by the
  softmax (``relaxed_logic.context_mix``); inference picks a register by
  its integer margin with the exact circuit (``cir_run_context_infer/4``).
  With no pick, the fill acts only on the rules both registers agree on:
  a conservative fill policy, while each register's own answer and sense
  are kept for inspection.

The fill score is ``lm(w) + c_for * for(w) - c_against * against(w)``,
with hard false removed (-inf), and the loss is cross entropy over the
candidates, plus (``reg_weight``, 1 by default) a cross entropy on the
templates' register labels. With the fill loss alone the register is
learned only from the few rows where the registers differ; that run is
reported as an ablation.

Usage (from repo root; needs swipl, numpy and jax):
  python3 examples/wam_circuit_grammar_register/fill_demo.py
  python3 examples/wam_circuit_grammar_register/fill_demo.py --json out.json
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
PL = HERE / "grammar_register.pl"
sys.path.insert(0, str(REPO / "src" / "unifyweaver" / "targets"))

SCORE_MAX = 2 ** 23
BLANK = "_"

# ---------------------------------------------------------------------------
# Exact tables and parser (from the Prolog side)
# ---------------------------------------------------------------------------


def _swipl(goal: str, payload=None, swipl: str = "swipl") -> str:
    args = [swipl, "-q", "-g", goal, "-t", "halt", str(PL)]
    path = None
    if payload is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        args += ["--", path]
    try:
        return subprocess.run(args, cwd=REPO, check=True, capture_output=True,
                              text=True).stdout
    finally:
        if path:
            os.unlink(path)


def load_tables(swipl: str = "swipl") -> dict:
    return json.loads(_swipl("dump_tables", swipl=swipl))


def parse_states(lefts: List[List[str]], swipl: str = "swipl") -> List[str]:
    return json.loads(_swipl("parse_file", lefts, swipl))


def exact_infer(cases: List[dict], swipl: str = "swipl") -> List[dict]:
    out = _swipl("infer_file", cases, swipl)
    return [json.loads(line) for line in out.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Made-up sentences
# ---------------------------------------------------------------------------
#
# A template is (register, text). "_:slot" is the blank, and its answer is
# drawn from that slot; "{slot}" is filled from the slot. Markers ("lol",
# "furthermore") are the register cues; nothing else marks the register.

SLOTS = {
    "det": ["the", "my", "this"],
    "adj": ["old", "new", "big", "quick"],
    "noun": ["report", "plan", "data", "meeting", "game", "team", "lunch"],
    "pron": ["we", "they", "she"],
    "aux": ["will", "should", "must", "can"],
    "slang": ["gonna", "wanna"],
    "past": ["grabbed", "wrote", "read", "sent", "saw", "reviewed", "liked"],
    "base": ["finish", "send", "grab"],
    "prep": ["with", "about", "for"],
    "fadj": ["sick", "old"],
    "cadj": ["sick", "cool"],
    "snack": ["can", "dog"],
    "fcue": ["furthermore", "therefore", "accordingly", "kindly"],
    "ccue": ["lol", "hey", "yeah", "btw", "ok"],
}

TRAIN = [
    ("formal", "{fcue} {pron} _:aux review {det} {noun}"),
    ("formal", "{fcue} {det} {noun} _:aux finish {prep} {det} team"),
    ("formal", "{fcue} {pron} _:past {det} {noun} {prep} {det} team"),
    ("formal", "{fcue} {det} _:noun was reviewed {prep} {det} team"),
    ("formal", "{fcue} {pron} will review {det} _:noun"),
    ("formal", "{fcue} {det} {adj} _:noun is ready"),
    ("formal", "{fcue} {pron} sent {det} {noun} _:prep {det} team"),
    ("formal", "{fcue} {pron} reviewed _:det {noun}"),
    ("formal", "{fcue} she was _:fadj"),
    ("formal", "{fcue} {pron} _:aux finish {det} {noun}"),
    ("casual", "{ccue} _:slang grab lunch {prep} {det} team"),
    ("casual", "{ccue} {pron} _:slang finish {det} {noun}"),
    ("casual", "{ccue} _:past {det} {noun} {ccue}"),
    ("casual", "{ccue} {det} _:noun was {adj}"),
    ("casual", "{ccue} {pron} gonna send {det} _:noun"),
    ("casual", "{ccue} {det} game was _:cadj {ccue}"),
    ("casual", "{ccue} {pron} grabbed {det} _:snack {prep} lunch"),
    ("casual", "{ccue} {pron} grabbed lunch _:prep {det} team"),
    ("casual", "{ccue} _:pron gonna grab {det} {noun}"),
    ("casual", "{ccue} _:aux grab lunch {ccue}"),
]

TEST = [
    ("formal", "{fcue} {det} team _:aux send {det} {noun}"),
    ("formal", "{fcue} {pron} _:past {det} {adj} {noun}"),
    ("formal", "{fcue} {pron} should finish _:det {noun} {prep} {det} team"),
    ("formal", "{fcue} {det} {noun} {prep} _:det team was reviewed"),
    ("formal", "{fcue} {det} _:adj {noun} is ready {prep} {det} team"),
    ("casual", "{ccue} {pron} _:slang send {det} {noun} {ccue}"),
    ("casual", "{ccue} _:slang finish {det} {noun} {ccue}"),
    ("casual", "{ccue} _:past lunch {prep} {det} team"),
    ("casual", "{ccue} {det} {adj} _:noun was {adj} {ccue}"),
    ("casual", "{ccue} {pron} wanna grab {det} _:noun {ccue}"),
]

# Sentences between registers (no marker, or both) and sense probes, for
# the weights and the top fills only.
PROBES = [
    "we _ finish the report",
    "lol furthermore we _ finish the report",
    "lol the game was _",
    "furthermore she was _",
    "hey they grabbed the _ for lunch",
    "furthermore they _ finish the plan",
    "hey the _ is old",
    "furthermore my _ is old",
]


def fill_template(t: str, rng: random.Random) -> Tuple[List[str], str]:
    toks, ans = [], None
    for tok in t.split():
        if tok.startswith("_:"):
            ans = rng.choice(SLOTS[tok[2:]])
            toks.append(BLANK)
        elif tok.startswith("{") and tok.endswith("}"):
            toks.append(rng.choice(SLOTS[tok[1:-1]]))
        else:
            toks.append(tok)
    assert ans is not None, t
    return toks, ans


def expand(templates, rng: random.Random, per: int) -> List[Tuple[str, List[str], str]]:
    out = []
    for reg, t in templates:
        seen = set()
        for _ in range(per * 6):
            if len(seen) >= per:
                break
            toks, ans = fill_template(t, rng)
            key = (" ".join(toks), ans)
            if key not in seen:
                seen.add(key)
                out.append((reg, toks, ans))
    return out


# ---------------------------------------------------------------------------
# Frozen hashed features
# ---------------------------------------------------------------------------


def _hash(feat: str, dim: int) -> Tuple[int, float]:
    h = hashlib.blake2b(feat.encode(), digest_size=8).digest()
    v = int.from_bytes(h, "little")
    return v % dim, (1.0 if (v >> 40) & 1 else -1.0)


def _vec(feats: Sequence[str], dim: int) -> np.ndarray:
    x = np.zeros(dim, dtype=np.float32)
    for f in feats:
        j, sg = _hash(f, dim)
        x[j] += sg
    n = np.linalg.norm(x)
    return x / n if n > 0 else x


def context_features(toks: Sequence[str], dim: int = 1024) -> np.ndarray:
    """The word scorer's input: the two words each side of the blank by
    position, and the bag of the sentence. Fixed, nothing learned."""
    i = toks.index(BLANK)
    feats = []
    for k in (1, 2):
        feats.append(f"L{k}:" + (toks[i - k] if i - k >= 0 else "<s>"))
        feats.append(f"R{k}:" + (toks[i + k] if i + k < len(toks) else "</s>"))
    feats += ["B:" + t for t in toks if t != BLANK]
    return _vec(feats, dim)


def register_features(toks: Sequence[str], dim: int = 256) -> np.ndarray:
    """The register classifier's input: the bag of every word in the
    sentence except the blank (markers and all other words; nothing about
    who wrote it)."""
    return _vec(["W:" + t for t in toks if t != BLANK], dim)


# ---------------------------------------------------------------------------
# Grammar evidence per candidate
# ---------------------------------------------------------------------------


class Grammar:
    """Arrays from ``dump_tables``: for each parse state s and candidate
    word v, the class v plays there, and each register's exact bits
    (hard for / against, soft for / against) for fits(s, class)."""

    def __init__(self, tables: dict):
        self.t = tables
        self.registers = tables["registers"]
        self.states = tables["states"]
        self.classes = tables["classes"]
        self.words = tables["words"]
        self.senses = tables["senses"]
        S, V, R, K = len(self.states), len(self.words), len(self.registers), len(self.classes)
        self.role = np.array([tables["role"][s] for s in self.states])          # (S, V)
        bits = np.zeros((R, S, K, 4), dtype=np.float32)                         # hf ha sf sa
        for si, s in enumerate(self.states):
            for ki, k in enumerate(self.classes):
                for ri, a in enumerate(tables["fits"][s][k]):
                    off = 0 if a["basis"] in ("hard", "hard_conflict") else 2
                    if a["basis"] == "none":
                        continue
                    bits[ri, si, ki, off] = a["for"]
                    bits[ri, si, ki, off + 1] = a["against"]
        self.bits = bits
        # The hard rows are the same in every register (no override
        # touches one), which the no-pick policy and the training mask
        # rely on.
        if not np.array_equal(bits[..., :2], np.broadcast_to(bits[:1, ..., :2], bits[..., :2].shape)):
            raise ValueError("hard rule rows differ between registers")
        self.sense = np.array([[tables["sense"][r][s] for s in self.states]
                               for r in self.registers])                          # (R, S, V)

    def candidate_bits(self, state_ids: np.ndarray) -> np.ndarray:
        """(n, R, V, 4) rule bits for every candidate in each sentence's
        state, and (n, V) the rule index s*K + class (for its weight)."""
        K = len(self.classes)
        cls = self.role[state_ids]                                               # (n, V)
        b = self.bits[:, state_ids[:, None], cls, :]                             # (R, n, V, 4)
        rule = state_ids[:, None] * K + cls
        return np.transpose(b, (1, 0, 2, 3)), rule

    def truth(self, ri: int, s: int, v: int) -> str:
        k = self.classes[self.role[s, v]]
        return self.t["fits"][self.states[s]][k][ri]["truth"]

    def basis(self, ri: int, s: int, v: int) -> str:
        k = self.classes[self.role[s, v]]
        return self.t["fits"][self.states[s]][k][ri]["basis"]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _init(d_ctx: int, d_reg: int, V: int, R: int, nrules: int, key):
    import jax
    import jax.numpy as jnp
    k1, k2 = jax.random.split(key)
    return {
        "W": 0.01 * jax.random.normal(k1, (d_ctx, V)), "b": jnp.zeros(V),
        "U": 0.01 * jax.random.normal(k2, (d_reg, R)), "c": jnp.zeros(R),
        # a default weight per register and rule row (sigmoid -> (0, 1)),
        # so a casual override and the formal rule it replaces each keep
        # their own weight; and the grammar's
        # overall strength on each channel (softplus -> > 0)
        "w_for": jnp.zeros((R, nrules)), "w_against": jnp.zeros((R, nrules)),
        "k_for": jnp.array(1.0), "k_against": jnp.array(1.0),
    }


def _fill_logits(p, Xc, Xr, B, rule, use_grammar: bool):
    """Training-mode fill logits, (n, V), and the register logits."""
    import jax
    import jax.numpy as jnp
    from wam_circuit_py.relaxed_logic import soft_gate, context_mix

    lm = Xc @ p["W"] + p["b"]
    zr = Xr @ p["U"] + p["c"]
    if not use_grammar:
        return lm, zr
    wf = jnp.swapaxes(jax.nn.sigmoid(p["w_for"])[:, rule], 0, 1)              # (n, R, V)
    wa = jnp.swapaxes(jax.nn.sigmoid(p["w_against"])[:, rule], 0, 1)
    g = soft_gate(B[..., 0], B[..., 1], B[..., 2], B[..., 3], tau=0.05,
                  w_for=wf, w_against=wa)                                      # (n, R, V)
    # blend registers: context_mix wants the context axis last
    mix = context_mix(zr[:, None, :], jnp.swapaxes(g["for"], 1, 2),
                      jnp.swapaxes(g["against"], 1, 2))
    hard_false = jnp.all((B[..., 1] == 1) & (B[..., 0] == 0), axis=1)        # (n, V)
    # A hard false removes the candidate (-inf), never a weighted penalty.
    z = (lm + jax.nn.softplus(p["k_for"]) * 4.0 * mix["for"]
         - jax.nn.softplus(p["k_against"]) * 4.0 * mix["against"])
    return jnp.where(hard_false, -jnp.inf, z), zr


def hard_false_all(B: np.ndarray) -> np.ndarray:
    """(n, V): hard false in every register (the training mask)."""
    return np.all((B[..., 1] == 1) & (B[..., 0] == 0), axis=1)


def check_targets_eligible(B: np.ndarray, y: np.ndarray) -> None:
    """Every training target survives the hard mask, and every sentence
    keeps at least one candidate; otherwise the loss would be -inf."""
    H = hard_false_all(B)
    bad = np.nonzero(H[np.arange(len(y)), y])[0]
    if len(bad):
        raise ValueError(f"training target ruled out by a hard rule in rows {bad.tolist()}")
    empty = np.nonzero(H.all(axis=1))[0]
    if len(empty):
        raise ValueError(f"every candidate ruled out in rows {empty.tolist()}")


def train(Xc, Xr, B, rule, y, R: int, nrules: int, use_grammar: bool = True,
          reg: Optional[np.ndarray] = None, reg_weight: float = 0.0,
          steps: int = 300, lr: float = 0.05, l2: float = 1e-3, seed: int = 0) -> Tuple[dict, List[float]]:
    """Cross entropy over the candidates. With reg_weight > 0, plus that
    weight times a cross entropy of the register logits against the
    sentences' register labels (reg)."""
    import jax
    import jax.numpy as jnp

    V = B.shape[2]
    if use_grammar:
        check_targets_eligible(B, y)
    Xc, Xr, B, rule, y = map(jnp.asarray, (Xc, Xr, B, rule, y))
    regj = jnp.asarray(reg if reg is not None else np.zeros(len(y), dtype=int))

    def loss_fn(p):
        z, zr = _fill_logits(p, Xc, Xr, B, rule, use_grammar)
        lp = jax.nn.log_softmax(z, axis=-1)
        nll = -jnp.mean(jnp.take_along_axis(lp, y[:, None], axis=1))
        if reg_weight:
            lr_ = jax.nn.log_softmax(zr, axis=-1)
            nll = nll - reg_weight * jnp.mean(jnp.take_along_axis(lr_, regj[:, None], axis=1))
        return nll + l2 * (jnp.sum(p["W"] ** 2) + jnp.sum(p["U"] ** 2))

    p = _init(Xc.shape[1], Xr.shape[1], V, R, nrules, jax.random.PRNGKey(seed))
    m = jax.tree_util.tree_map(jnp.zeros_like, p)
    v = jax.tree_util.tree_map(jnp.zeros_like, p)
    b1, b2 = 0.9, 0.999
    grad = jax.jit(jax.value_and_grad(loss_fn))
    hist = []
    for t in range(1, steps + 1):
        val, g = grad(p)
        m = jax.tree_util.tree_map(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
        v = jax.tree_util.tree_map(lambda v_, g_: b2 * v_ + (1 - b2) * g_ * g_, v, g)
        p = jax.tree_util.tree_map(
            lambda q, m_, v_: q - lr * (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + 1e-8),
            p, m, v)
        if t == 1 or t % 50 == 0:
            hist.append(float(val))
    return {k: np.asarray(x) for k, x in p.items()}, hist


# ---------------------------------------------------------------------------
# Inference: exact register pick, then the grammar evidence it allows
# ---------------------------------------------------------------------------


def int_scores(logits: np.ndarray, scale: int) -> np.ndarray:
    """Register logits onto the exact score grid; non-finite is an error."""
    if not np.all(np.isfinite(logits)):
        raise ValueError("non-finite register logit")
    return np.clip(np.rint(logits * scale), -SCORE_MAX, SCORE_MAX).astype(int)


def pick_ref(scores: Sequence[int], theta: int) -> Optional[int]:
    """context_pick_ref/3: the unique top score with margin >= theta."""
    s = list(scores)
    top = max(s)
    if s.count(top) != 1:
        return None
    i = s.index(top)
    second = max(x for j, x in enumerate(s) if j != i)
    return i if top - second >= theta else None


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.log1p(np.exp(x))


def register_evidence(p: dict, B: np.ndarray, rule: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each register's gated evidence from the exact bits B (n, R, V, 4):
    the staged gate (hard first, then the register's weighted defaults),
    and hard false. Returns F, A, hard_false, each (n, R, V)."""
    wf = np.swapaxes(_sigmoid(p["w_for"])[:, rule], 0, 1)
    wa = np.swapaxes(_sigmoid(p["w_against"])[:, rule], 0, 1)
    hf, ha, sf, sa = (B[..., j] for j in range(4))
    P = np.maximum(hf, ha) > 0
    F = np.where(P, hf, wf * sf)
    A = np.where(P, ha, wa * sa)
    return F, A, (ha == 1) & (hf == 0)


def grammar_evidence(p: dict, B: np.ndarray, rule: np.ndarray, mode: str,
                     picks: Sequence[Optional[int]] = (),
                     true_reg: Optional[np.ndarray] = None):
    """(F, A, hard_false), each (n, V), as inference uses them.

    picked:  the picked register's evidence. When nothing is picked, only
             the rules every register answers the same way, at the smaller
             of their weights; a rule the registers disagree on counts as
             no rule. Hard false only where every register says it.
    pooled:  every register's evidence joined (max on each channel, hard
             false from any): no context, so a rule the registers disagree
             on comes out both.
    wrong:   the other register (true_reg flipped), an ablation.
    oracle:  the sentence's own register.
    """
    F, A, H = register_evidence(p, B, rule)
    n = B.shape[0]
    idx = np.arange(n)
    if mode == "pooled":
        return F.max(1), A.max(1), H.any(1)
    if mode == "oracle":
        return F[idx, true_reg], A[idx, true_reg], H[idx, true_reg]
    if mode == "wrong":
        return F[idx, 1 - true_reg], A[idx, 1 - true_reg], H[idx, 1 - true_reg]
    Fo, Ao, Ho = np.zeros(F.shape[::2]), np.zeros(F.shape[::2]), np.zeros(F.shape[::2], bool)
    for i in range(n):
        if picks[i] is not None:
            Fo[i], Ao[i], Ho[i] = F[i, picks[i]], A[i, picks[i]], H[i, picks[i]]
        else:
            agree = np.all(B[i] == B[i, :1], axis=0).all(axis=-1)               # (V,)
            Fo[i] = np.where(agree, F[i].min(0), 0.0)
            Ao[i] = np.where(agree, A[i].min(0), 0.0)
            Ho[i] = H[i].all(0)
    return Fo, Ao, Ho


def infer_logits(p: dict, Xc: np.ndarray, ev=None) -> np.ndarray:
    """Inference fill logits: the word score plus the grammar evidence ev =
    (F, A, hard_false), hard false removed (-inf). ev None: the word score
    alone. A non-finite word score is an error, not a ranking."""
    lm = Xc @ p["W"] + p["b"]
    if not np.all(np.isfinite(lm)):
        raise ValueError("non-finite word score")
    if ev is None:
        return lm
    F, A, H = ev
    with np.errstate(over="ignore", invalid="ignore"):
        z = lm + _softplus(p["k_for"]) * 4.0 * F - _softplus(p["k_against"]) * 4.0 * A
    if not np.all(np.isfinite(z[~H])):
        raise ValueError("non-finite combined score on a candidate the mask keeps")
    # -inf is reserved for masked candidates
    return np.where(H, -np.inf, z)


def _check_scores(Z: np.ndarray) -> None:
    """Every entry is finite or -inf (masked); NaN or +inf is an error."""
    if np.isnan(Z).any() or np.isposinf(Z).any():
        raise ValueError("NaN or +inf fill score")


def top_fill(Z: np.ndarray) -> np.ndarray:
    """argmax per row over the candidates left after the mask; -1 when the
    mask removed every candidate (the model abstains, never returning a
    forbidden word)."""
    _check_scores(Z)
    top = Z.argmax(axis=1)
    alive = np.isfinite(Z).any(axis=1)
    return np.where(alive, top, -1)


def shortlist(z: np.ndarray, k: int = 3) -> List[int]:
    """Up to k candidates the mask keeps, best first (empty when none)."""
    _check_scores(z[None, :])
    order = [int(j) for j in np.argsort(-z, kind="stable") if np.isfinite(z[j])]
    return order[:k]


def evaluate(top: np.ndarray, y: np.ndarray, states: np.ndarray, reg: np.ndarray,
             G: Grammar) -> Dict[str, float]:
    """Word right; class right (the top fill plays the answer's class);
    and the toy grammar's verdict on the top fill in the sentence's own
    register: true, unknown, false or both. "Not rejected" is true or
    unknown. These describe made-up templates and a toy grammar, not
    grammaticality in real language. A row with no fill (top -1) counts
    as wrong and is reported as abstained."""
    n = len(y)
    verdicts = {"true": 0, "unknown": 0, "false": 0, "both": 0}
    cls_ok, abstained = [], 0
    for i in range(n):
        if top[i] < 0:
            abstained += 1
            cls_ok.append(False)
            continue
        cls_ok.append(G.role[states[i], top[i]] == G.role[states[i], y[i]])
        verdicts[G.truth(reg[i], states[i], top[i])] += 1
    answered = max(n - abstained, 1)
    return {
        "sentences": n,
        "word_accuracy": float(np.mean(top == y)),
        "class_accuracy": float(np.mean(cls_ok)),
        "not_rejected": (verdicts["true"] + verdicts["unknown"]) / answered,
        "verdicts": {k: v / answered for k, v in verdicts.items()},
        "abstained": abstained,
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def prepare(rows, G: Grammar, swipl: str):
    lefts = [toks[:toks.index(BLANK)] for _, toks, _ in rows]
    st_names = parse_states(lefts, swipl)
    si = {s: i for i, s in enumerate(G.states)}
    wi = {w: i for i, w in enumerate(G.words)}
    ri = {r: i for i, r in enumerate(G.registers)}
    states = np.array([si[s] for s in st_names])
    Xc = np.stack([context_features(t) for _, t, _ in rows])
    Xr = np.stack([register_features(t) for _, t, _ in rows])
    y = np.array([wi[a] for _, _, a in rows])
    reg = np.array([ri[r] for r, _, _ in rows])
    B, rule = G.candidate_bits(states)
    return dict(Xc=Xc, Xr=Xr, y=y, reg=reg, states=states, B=B, rule=rule,
                state_names=st_names)


def run(per_template: int = 6, steps: int = 300, scale: int = 8, theta: int = 8,
        seed: int = 0, reg_weight: float = 1.0, label_free: bool = True,
        swipl: str = "swipl", check_exact: bool = True) -> dict:
    """Train the grammar model (fill loss, plus reg_weight times the
    register cross entropy) and the word scorer alone, evaluate on
    held-out templates, and (check_exact) confirm the exact Prolog circuit
    agrees with the Python register pick and grammar lookup. label_free
    also trains with reg_weight = 0, to see what the fill loss alone
    teaches the register classifier."""
    G = Grammar(load_tables(swipl))
    R, V, K, S = len(G.registers), len(G.words), len(G.classes), len(G.states)
    rng = random.Random(seed)
    tr_rows = expand(TRAIN, rng, per_template)
    te_rows = expand(TEST, rng, per_template)
    tr = prepare(tr_rows, G, swipl)
    te = prepare(te_rows, G, swipl)
    overlap = ({" ".join(t) for _, t, _ in tr_rows} & {" ".join(t) for _, t, _ in te_rows})
    if overlap:
        raise ValueError(f"held-out masked sentences also in training: {sorted(overlap)[:3]}")
    p, hist = train(tr["Xc"], tr["Xr"], tr["B"], tr["rule"], tr["y"], R, S * K,
                    use_grammar=True, reg=tr["reg"], reg_weight=reg_weight,
                    steps=steps, seed=seed)
    p0, hist0 = train(tr["Xc"], tr["Xr"], tr["B"], tr["rule"], tr["y"], R, S * K,
                      use_grammar=False, steps=steps, seed=seed)

    def split_eval(pp, d):
        Lr = d["Xr"] @ pp["U"] + pp["c"]
        Sr = int_scores(Lr, scale)
        picks = [pick_ref(Sr[i], theta) for i in range(len(d["y"]))]
        covered = [q is not None for q in picks]
        out = {
            "register_picked": float(np.mean(covered)),
            "register_right_when_picked": float(np.mean(
                [picks[i] == d["reg"][i] for i in range(len(picks)) if picks[i] is not None]))
            if any(covered) else 0.0,
        }
        return out, picks

    res = {"registers": G.registers, "scale": scale, "theta": theta, "reg_weight": reg_weight,
           "loss": hist, "loss_word_scorer_only": hist0,
           "train_sentences": len(tr_rows), "test_sentences": len(te_rows),
           "masked_sentence_overlap": 0}
    for split, d in (("train", tr), ("test", te)):
        out, picks = split_eval(p, d)
        out["word_scorer_only"] = evaluate(
            top_fill(infer_logits(p0, d["Xc"])), d["y"], d["states"], d["reg"], G)
        # the grammar-trained word scorer with the evidence taken away at
        # inference: what the grammar adds at test time, same weights
        out["grammar_model_no_evidence"] = evaluate(
            top_fill(infer_logits(p, d["Xc"])), d["y"], d["states"], d["reg"], G)
        for mode in ("picked", "pooled", "wrong", "oracle"):
            ev = grammar_evidence(p, d["B"], d["rule"], mode, picks, d["reg"])
            out["grammar_" + mode] = evaluate(
                top_fill(infer_logits(p, d["Xc"], ev)), d["y"], d["states"], d["reg"], G)
        res[split] = out

    if label_free and reg_weight:
        pf, _ = train(tr["Xc"], tr["Xr"], tr["B"], tr["rule"], tr["y"], R, S * K,
                      use_grammar=True, steps=steps, seed=seed)
        out, picks = split_eval(pf, te)
        out["grammar_picked"] = evaluate(
            top_fill(infer_logits(pf, te["Xc"], grammar_evidence(pf, te["B"], te["rule"], "picked", picks))),
            te["y"], te["states"], te["reg"], G)
        res["test_label_free_register"] = out

    # Casual-only blanks (the overrides) on held-out sentences: does the
    # right register matter?
    cas = [i for i, (r, toks, a) in enumerate(te_rows)
           if r == "casual" and te["state_names"][i] in ("start", "after_subj")
           and G.classes[G.role[te["states"][i], te["y"][i]]] in ("slang_aux", "verb")]
    Lr = te["Xr"] @ p["U"] + p["c"]
    picks_te = [pick_ref(int_scores(Lr[i], scale), theta) for i in range(len(te_rows))]
    if cas:
        sub = {}
        for mode in ("picked", "pooled", "wrong"):
            ev = grammar_evidence(p, te["B"][cas], te["rule"][cas], mode,
                                  [picks_te[i] for i in cas], te["reg"][cas])
            sub[mode] = evaluate(top_fill(infer_logits(p, te["Xc"][cas], ev)),
                                 te["y"][cas], te["states"][cas], te["reg"][cas], G)
        sub["word_scorer_only"] = evaluate(
            top_fill(infer_logits(p0, te["Xc"][cas])),
            te["y"][cas], te["states"][cas], te["reg"][cas], G)
        res["test_casual_overrides"] = {"sentences": len(cas), **sub}

    # Probes: register weights, top fills, and the sense the register and
    # role give the top fill.
    probe_rows = [("formal", p_.split(), "the") for p_ in PROBES]
    pr = prepare(probe_rows, G, swipl)
    Lr = pr["Xr"] @ p["U"] + p["c"]
    Sr = int_scores(Lr, scale)
    pk = [pick_ref(Sr[i], theta) for i in range(len(PROBES))]
    Z = infer_logits(p, pr["Xc"], grammar_evidence(p, pr["B"], pr["rule"], "picked", pk))
    probes = []
    for i, s in enumerate(PROBES):
        e = np.exp(Lr[i] - Lr[i].max()); w = e / e.sum()
        order = shortlist(Z[i], 3)
        if order:
            top = order[0]
            sense = ({G.registers[pk[i]]: G.senses[G.sense[pk[i], pr["states"][i], top]]}
                     if pk[i] is not None else
                     {r: G.senses[G.sense[ri, pr["states"][i], top]]
                      for ri, r in enumerate(G.registers)})
            # each register's own answer and sense for the top fill, kept
            # for inspection even when one register is picked or none is
            per_reg = {r: {"truth": G.truth(ri, pr["states"][i], top),
                           "basis": G.basis(ri, pr["states"][i], top),
                           "sense": G.senses[G.sense[ri, pr["states"][i], top]]}
                       for ri, r in enumerate(G.registers)}
        else:                      # every candidate removed: no fill
            sense, per_reg = {}, {}
        probes.append({"sentence": s, "state": pr["state_names"][i],
                       "per_register": per_reg,
                       "weights": dict(zip(G.registers, [round(float(x), 3) for x in w])),
                       "picked": G.registers[pk[i]] if pk[i] is not None else None,
                       "top_fills": [G.words[j] for j in order],
                       "sense_of_top_fill": sense})
    res["probes"] = probes

    if check_exact:
        Ste = int_scores(te["Xr"] @ p["U"] + p["c"], scale)
        seen, cases, refs = set(), [], []
        for i in range(len(te_rows)):
            s = int(te["states"][i])
            for k in sorted(set(G.role[s].tolist())):
                key = (s, k, tuple(Ste[i].tolist()))
                if key in seen:
                    continue
                seen.add(key)
                cases.append({"state": G.states[s], "class": G.classes[k],
                              "scores": Ste[i].tolist(), "theta": theta})
                pk_ = pick_ref(Ste[i], theta)
                ans = [(G.t["fits"][G.states[s]][G.classes[k]][r]["truth"],
                        G.t["fits"][G.states[s]][G.classes[k]][r]["basis"]) for r in range(R)]
                refs.append((G.registers[pk_] if pk_ is not None else None,
                             [ans[pk_]] if pk_ is not None else ans))
        out = exact_infer(cases, swipl)
        if len(out) != len(cases):
            raise RuntimeError(f"exact circuit returned {len(out)} results for {len(cases)} cases")
        regs = G.registers
        agree = sum(1 for o, (pk_, tr_) in zip(out, refs)
                    if o["picked"] == pk_
                    and [(a["truth"], a["basis"]) for a in o["answers"]] == tr_
                    and [a["register"] for a in o["answers"]] == ([pk_] if pk_ else regs))
        res["exact_circuit_agreement"] = {"cases": len(cases), "results": len(out), "agree": agree}
    res["learned"] = {
        "k_for": float(_softplus(p["k_for"]) * 4.0),
        "k_against": float(_softplus(p["k_against"]) * 4.0),
    }
    return res


def _line(k: str, e: dict) -> str:
    v = e["verdicts"]
    return (f"  {k:25s} word {e['word_accuracy']:.1%}  class {e['class_accuracy']:.1%}  "
            f"not rejected {e['not_rejected']:.1%} (true {v['true']:.0%}, unknown {v['unknown']:.0%}, "
            f"false {v['false']:.0%}, both {v['both']:.0%})"
            + (f"  abstained {e['abstained']}" if e["abstained"] else "")
            + f"  (n={e['sentences']})")


def report(res: dict) -> str:
    lines = [f"registers: {', '.join(res['registers'])}; scores = round({res['scale']} * logit), "
             f"margin θ = {res['theta']}",
             f"loss: {res['loss'][0]:.3f} -> {res['loss'][-1]:.3f} "
             f"(word scorer only: {res['loss_word_scorer_only'][-1]:.3f})"]
    for split in ("train", "test"):
        r = res[split]
        lines.append(f"{split}: register picked {r['register_picked']:.1%}, "
                     f"right when picked {r['register_right_when_picked']:.1%}")
        for k in ("word_scorer_only", "grammar_model_no_evidence", "grammar_picked",
                  "grammar_pooled", "grammar_wrong", "grammar_oracle"):
            lines.append(_line(k, r[k]))
    if "test_label_free_register" in res:
        r = res["test_label_free_register"]
        e = r["grammar_picked"]
        lines.append(f"test, register trained by the fill loss alone: picked {r['register_picked']:.1%}, "
                     f"right when picked {r['register_right_when_picked']:.1%}")
        lines.append(_line("grammar_picked", e))
    if "test_casual_overrides" in res:
        c = res["test_casual_overrides"]
        lines.append(f"held-out casual blanks at subject drop or after the subject (n={c['sentences']}):")
        for k in ("word_scorer_only", "picked", "pooled", "wrong"):
            lines.append(_line(k, c[k]))
    if "exact_circuit_agreement" in res:
        e = res["exact_circuit_agreement"]
        lines.append(f"exact circuit agrees with the Python pick and lookup on {e['agree']}/{e['cases']} cases")
    lines.append("probes:")
    for pr in res["probes"]:
        w = " / ".join(f"{pr['weights'][k]:.2f}" for k in res["registers"])
        per = "; ".join(f"{r}: {v['truth']}/{v['basis']}, {v['sense']}"
                        for r, v in pr["per_register"].items())
        lines.append(f"  {w}  {pr['picked'] or 'no pick':8s} {pr['state']:10s} "
                     f"{', '.join(pr['top_fills']) or 'no fill'}  [{per}]:  {pr['sentence']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--theta", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reg-weight", type=float, default=1.0,
                    help="weight of the register cross entropy (0: fill loss only)")
    ap.add_argument("--json", help="write the full result as JSON")
    a = ap.parse_args(argv)
    res = run(steps=a.steps, scale=a.scale, theta=a.theta, seed=a.seed,
              reg_weight=a.reg_weight)
    print(report(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
