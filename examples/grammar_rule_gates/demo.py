# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Watch the grammar's rule gates learn, on sentences with a made-up judge.

    python3 examples/grammar_rule_gates/demo.py [--plot]

The judge is a few lines of this file, so the right answers are known. That shows
what each part of a gate can pick up, and says nothing about real text. Writes
``results.json`` beside this file, and ``demo.png`` with ``--plot``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src" / "unifyweaver" / "targets"))

from wam_circuit_py.grammar_gates import (  # noqa: E402
    GateGrammar, RuleGates, Sentence, WeightedChart, fit_link, rule_basis, valid_rules)

SEEN = ["cat", "dog", "store", "saw", "wood"]
NEW = ["sheep", "giant", "axe", "light", "milk"]
ALIVE = {"cat", "dog", "sheep", "giant"}


def train(gates: RuleGates, words: Sequence[Sequence[int]], right: torch.Tensor, keep_small: float) -> None:
    """Every sentence here has one reading, so its weight is the product of the
    gates in it. That is fitted as the chance that the judge says "right". It
    takes the uses of rules as independent, which is enough for a demonstration."""
    chart, moving = WeightedChart(gates.grammar), [p for p in gates.parameters() if p.requires_grad]
    step = torch.optim.LBFGS(moving, max_iter=80, line_search_fn="strong_wolfe")

    def loss() -> torch.Tensor:
        step.zero_grad()
        log = chart(words, gates())
        no = torch.log(-torch.expm1(log.clamp(max=-1e-12)))
        out = -(right * log + (1 - right) * no).sum() + keep_small * gates.penalty()
        out.backward()
        return out

    step.step(loss)


def one_reading(grammar: GateGrammar, texts: Sequence[str]) -> Tuple[List[str], List[Sentence]]:
    found = grammar.readings(texts)
    pairs = [(t, s) for t, s in zip(texts, found) if s.status == "complete" and s.trees == 1]
    return [t for t, _ in pairs], [s for _, s in pairs]


def check_training(grammar: GateGrammar, texts: Sequence[str], unseen: Sequence[str] = ()) -> None:
    """Stops unless SWI-Prolog finds exactly one complete reading of every
    sentence, and none of the ``unseen`` rules in any of them."""
    found = grammar.readings(texts)
    for text, s in zip(texts, found):
        if s.status != "complete" or s.trees != 1:
            raise ValueError(f"{text!r} is {s.status} with {s.trees} readings, not complete with one")
    used = valid_rules(grammar, found).any(0) if unseen else []
    for rule in unseen:
        if used[grammar.rules.index(rule)]:
            raise ValueError(f"{rule} is in training")


def chance(gates: RuleGates, texts: Sequence[str]) -> List[float]:
    return WeightedChart(gates.grammar)(gates.grammar.encode(texts), gates()).detach().exp().tolist()


def new_nouns() -> Dict[str, object]:
    """The judge: only something alive can chase or see. Learned on five nouns,
    then asked about five others that were never in training."""
    grammar = GateGrammar()

    def texts(nouns: Sequence[str]) -> List[Tuple[str, float]]:
        out = []
        for a in nouns:
            for b in nouns:
                if a != b:
                    alive = float(a in ALIVE)
                    out += [(f"the {a} chased the {b}", alive), (f"the {b} was seen by the {a}", alive)]
        return out

    learn, ask = texts(SEEN), texts(NEW)
    check_training(grammar, [t for t, _ in learn + ask])
    out: Dict[str, object] = {"learned_from": len(learn), "asked": len(ask)}
    for name, typed in (("with_types", True), ("without_types", False)):
        gates = RuleGates(grammar)
        gates.types.requires_grad_(typed)
        train(gates, grammar.encode([t for t, _ in learn]), torch.tensor([y for _, y in learn], dtype=torch.float64), 0.02)
        got = chance(gates, [t for t, _ in ask])
        yes = [p for p, (_, y) in zip(got, ask) if y]
        no = [p for p, (_, y) in zip(got, ask) if not y]
        out[name] = {"trust_when_right": sum(yes) / len(yes), "trust_when_wrong": sum(no) / len(no),
                     "correct": sum((p > 0.5) == bool(y) for p, (_, y) in zip(got, ask)) / len(ask)}
        if typed:
            out["examples"] = {t: round(p, 3) for t, p in zip([t for t, _ in ask], got)
                               if t in ("the giant chased the axe", "the axe chased the giant",
                                        "the milk was seen by the sheep", "the sheep was seen by the milk")}
    return out


def inheritance() -> Dict[str, object]:
    """The judge trusts plain sentences about acting on something 9 times in 10,
    and about travel 1 time in 10. No passive and no "went ... to buy ..." is
    ever shown. What do the gates say about those two?"""
    base = ["the cat {} the dog", "the dog {} the store that the cat saw", "the sheep that chased the cat {} the axe",
            "the giant {} the saw"]
    texts, labels = [], []
    for n in range(40):
        act, go = base[n % 4].format("chased"), base[n % 4].format("went to")
        texts += [act, go]
        labels += [float(n // 4 != 0), float(n // 4 == 0)]
    out: Dict[str, object] = {"learned_from": len(texts)}
    for name, link in (("none", "none"), ("soft", "soft(0.5)"), ("hard", "hard")):
        grammar = GateGrammar(f"[nested(true), implies([implies(passive_voice, acts_on, {link}), "
                              f"implies(intention, travel, {link})])]")
        check_training(grammar, texts, ("passive", "motion_purpose"))
        gates = RuleGates(grammar)
        gates.types.requires_grad_(False)
        train(gates, grammar.encode(texts), torch.tensor(labels, dtype=torch.float64), 0.02)
        now = gates()
        out[name] = {r: float(now.log(r, (), [], 0).detach().exp()) for r in ("transitive", "motion", "passive", "motion_purpose")}
    return out


def basis_and_link() -> Dict[str, object]:
    """Which rules tend to be valid together, and can words alone foresee it? The
    "embedding" is a count of each word, in place of a language model's."""
    grammar, r = GateGrammar("[nested(true)]"), random.Random(5)
    nouns = ["the cat", "the dogs", "the giant", "the store", "some milk"]

    def phrase(depth: int) -> str:
        n = r.choice(nouns)
        if not depth or r.random() < 0.5:
            return n
        return f"{n} that " + r.choice([f"chased {phrase(0)}", f"went to {phrase(0)}", f"{phrase(0)} saw",
                                        f"went to {phrase(0)} to buy {phrase(0)}"])

    shapes: List[Callable[[], str]] = [
        lambda: f"{phrase(1)} chased {phrase(1)}", lambda: f"{r.choice(['the cat', 'the giant'])} was seen by {phrase(1)}",
        lambda: f"{phrase(1)} went to {phrase(1)}", lambda: f"{phrase(1)} ran to {phrase(0)} to buy {phrase(1)}"]
    texts = list(dict.fromkeys(r.choice(shapes)() for _ in range(900)))
    texts, found = one_reading(grammar, texts)
    valid, half = valid_rules(grammar, found), len(texts) // 2
    vocabulary = sorted({w for t in texts[:half] for w in t.split()})
    counts = torch.tensor([[t.split().count(w) for w in vocabulary] for t in texts], dtype=torch.float64)
    basis, sizes = rule_basis(valid[:half], 3)
    gates = RuleGates(grammar, basis=basis)
    link = fit_link(gates, counts[:half], valid[:half])
    guess = link(counts[half:]).detach()
    place = (valid[half:] - valid[:half].mean(0)) @ basis
    unexplained = ((place - guess) ** 2).sum(0) / ((place - place.mean(0)) ** 2).sum(0)
    return {"learned_from": half, "asked": len(texts) - half, "share_of_variation": sizes.tolist(),
            "foreseen_on_new_sentences": (1 - unexplained).tolist(),
            "directions": [{rule: round(float(v), 3) for rule, v in zip(grammar.rules, basis[:, k])} for k in range(3)]}


def plot(results: Dict[str, Dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, gray, ink = "#257de0", "#f47230", "#c2c2c2", "#1a1a1a"
    plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#555555", "text.color": ink,
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, (one, two) = plt.subplots(2, 1, figsize=(6.4, 9.2), facecolor="white")
    fig.subplots_adjust(hspace=0.5, left=0.12, right=0.97, top=0.93, bottom=0.11)

    nouns = results["new_nouns"]
    for n, (key, color, name) in enumerate((("trust_when_right", blue, "judge says right"), ("trust_when_wrong", orange, "judge says wrong"))):
        at = [x + (n - 0.5) * 0.34 for x in range(2)]
        bars = one.bar(at, [nouns[k][key] for k in ("without_types", "with_types")], 0.31, color=color, label=name)
        one.bar_label(bars, fmt="%.2f", padding=3, color=ink)
    one.set_xticks(range(2), ["without logical types", "with logical types"])
    one.set_title("Nouns it never saw: how far is a sentence trusted?", loc="left", fontsize=13, pad=30)

    kin = results["inheritance"]
    for n, (key, color, name) in enumerate((("none", gray, "no inheritance"), ("soft", blue, "soft (0.5)"), ("hard", orange, "hard"))):
        bars = two.bar([x + (n - 1) * 0.27 for x in range(2)], [kin[key][r] for r in ("passive", "motion_purpose")], 0.25,
                       color=color, label=name)
        two.bar_label(bars, fmt="%.2f", padding=3, color=ink)
    two.set_xticks(range(2), ["passive\n(parent trusted)", "went ... to buy ...\n(parent not trusted)"])
    two.set_title("Rules it never saw: what do they inherit?", loc="left", fontsize=13, pad=30)
    for ax in (one, two):
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("trust, 0 to 1")
        ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=11, handlelength=1, columnspacing=1.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e7e7e7")
        ax.set_axisbelow(True)
    fig.text(0.12, 0.015, "Made-up judge. Shows the mechanism, not a result on real text.", color="#555555", fontsize=10)
    fig.savefig(path, dpi=150)


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--plot", action="store_true", help="also draw demo.png (needs matplotlib)")
    options.add_argument("--out", type=Path, default=HERE)
    given = options.parse_args()
    results = {"new_nouns": new_nouns(), "inheritance": inheritance(), "basis_and_link": basis_and_link()}
    (given.out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    print(json.dumps(results, indent=1))
    if given.plot:
        plot(results, given.out / "demo.png")


if __name__ == "__main__":
    main()
