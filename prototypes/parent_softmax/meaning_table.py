#!/usr/bin/env python3
"""Trains the direction layer on public links, tests it, and works out the new features for the 302 public examples, once.

    python3 meaning_table.py --intros FOLDER/intros.jsonl --texts WORK/texts.jsonl --texts-sha256 HEX

Needs the pinned encoder, on the processor and offline, with the packages that made `public_table.jsonl`. The pairs are chosen first,
which can be repeated. Then a mark is written, and from then on a second try is refused, even after a crash. Three files are written
beside this one: the layer with its test, the features, and a receipt. None holds any text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import direction as dr  # noqa: E402
import direction_pairs as dp  # noqa: E402
import feature_table as ft  # noqa: E402
import intros  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402
import softmax as sm  # noqa: E402
import summaries  # noqa: E402
from public_examples import plain  # noqa: E402

STARTED, LAYER = HERE / "public_meaning_started.json", HERE / "public_direction.json"
TABLE, RECEIPT = HERE / "public_meaning.jsonl", HERE / "public_meaning_receipt.json"
CODE = ("pins.py", "public_examples.py", "feature_table.py", "softmax.py", "direction_pairs.py", "direction.py", "intros.py",
        "summaries.py", "meaning_table.py", "../pearltrees_parent_rules/parent_rules.py")
ORIGINS = ("Wikipedia", "model", "name")


def packages():
    """The versions that made the public table, which this has to run with as well."""
    return json.loads(pins.RECEIPT.read_text(encoding="utf-8"))["packages"]


def unit(v):
    v = np.array(rules.checked(v))
    return v / np.sqrt(v @ v)


def vectors(names, encode):
    """(name -> row, each name as a question, each name as a passage). Each text is encoded alone."""
    texts = [rules.clean_title(plain(n)) for n in names]
    return ({n: i for i, n in enumerate(names)}, np.array([unit(encode("query: " + t)) for t in texts]),
            np.array([unit(encode("passage: " + t)) for t in texts]))


def learn(pairs, row, q, p):
    """(the layer, gamma, how the penalty was chosen).

    The penalty is chosen on a fifth of the families. There, pairs with one name on each side are left out, and gamma comes from the
    other four fifths alone. The layer itself is then fitted on all pairs, with the gamma of all."""
    a, b = [np.array([row[r[k]] for r in pairs]) for k in ("child", "other")]
    kind, far, x = np.array([r["kind"] for r in pairs]), 1 - (q[a] * p[b]).sum(1), dr.features(q, p, a, b)

    def answers(rows):
        """(gamma from these rows, the answer for every row with it)"""
        g = dr.drift(far[rows & (kind == "parent")], far[rows & (kind == "unrelated")])
        return g, np.array([dr.target(k, g) for k in kind])
    back = np.array([[dp.number("penalty", dp.family(r[k])) % 5 == 0 for k in ("child", "other")] for r in pairs])
    rest, held = ~back.any(1), back.all(1)
    inner, d = answers(rest)
    lam, miss = dr.choose(x[rest], d[rest], x[held], d[held])
    gamma, d = answers(np.ones(len(pairs), bool))
    return dr.fit(x, d, lam), gamma, {"gamma": inner, "pairs": int(rest.sum()), "pairs held back": int(held.sum()),
                                      "loss": {str(k): v for k, v in miss.items()}}


def better(a, b):
    """1 where a is larger, a half where they're equal."""
    return ((a > b) + 0.5 * (a == b)).tolist()


def part(v, groups):
    low, high = sm.interval(v, groups)
    return {"pairs": len(v), "effective parents": round(sm.effective(groups), 1),
            "percent": round(100 * float(np.mean(v)), 1), "95% interval": [round(100 * low, 1), round(100 * high, 1)]}


def test(pairs, layer, gamma, row, q, p):
    """What the layer does on categories that it hasn't seen."""
    a, b = [np.array([row[r[k]] for r in pairs]) for k in ("child", "other")]
    f, near, back = layer.score(q, p, a, b), (q[a] * p[b]).sum(1), (q[b] * p[a]).sum(1)
    by = {k: [i for i, r in enumerate(pairs) if r["kind"] == k] for k in dp.KINDS}
    group = lambda rows: [pairs[i]["group"] for i in rows]
    at = {r["child"]: i for i, r in enumerate(pairs) if r["kind"] == "parent"}
    sib = by["sibling"]
    own = [at[pairs[i]["child"]] for i in sib]
    floor = float((1 - near[by["unrelated"]]).mean())
    return {
        "upwards is scored above downwards": {k: part(better(f[by[k]], -f[by[k]]), group(by[k])) for k in dr.STEPS},
        "the same by plain closeness": {k: part(better(near[by[k]], back[by[k]]), group(by[k])) for k in dr.STEPS},
        "the parent is scored above a sibling": {"direction": part(better(f[own], f[sib]), group(sib)),
                                                 "closeness": part(better(near[own], near[sib]), group(sib))},
        "by kind": {k: {"pairs": len(v), "mean direction": round(float(np.tanh(f[v] / 2).mean()), 3),
                        "target": round(dr.target(k, gamma), 3), "mean distance": round(float((1 - near[v]).mean()), 4),
                        **({"distance by the drift": round(floor * (1 - gamma ** dr.STEPS[k]), 4)} if k in dr.STEPS else {})}
                    for k, v in by.items()}}


def table(rows, texts, layer, row, q, p, encode):
    """For each parent: its direction score, and its distance from the category by content. "content distance" uses every text, and
    "article distance" only the articles, with the name alone for the rest. `origin` tells what kind of text a category has."""
    seen = {}

    def vector(role, name, kinds):
        t = plain(name)
        origin, text = texts[t]
        said = f"{role}: {rules.clean_title(t)}" + (f". {text}" if text and origin in kinds else "")
        if said not in seen:
            seen[said] = unit(encode(said))
        return seen[said]
    out = []
    for r in rows:
        c, ps = r["category"], [v["name"] for v in r["candidates"]]
        f = layer.score(q, p, [row[c]] * len(ps), [row[v] for v in ps])
        far = {k: [round(1 - float(vector("query", c, kinds) @ vector("passage", v, kinds)), 6) for v in ps]
               for k, kinds in (("content distance", ("Wikipedia", "model")), ("article distance", ("Wikipedia",)))}
        out.append({"category": c, "origin": texts[plain(c)][0], "candidates": [
            {"name": v, "direction": round(float(s), 6), **{k: d[i] for k, d in far.items()}, "origin": texts[plain(v)][0]}
            for i, (v, s) in enumerate(zip(ps, f))]})
    return out


def totals(lines):
    cells = [c for r in lines for c in r["candidates"]]
    return {"examples": len(lines), "parents": len(cells),
            **{f"{what} by {k}": sum(r["origin"] == k for r in of) for what, of in (("categories", lines), ("parents", cells)) for k in ORIGINS}}


def read_texts(articles, data, want, rows):
    """{category: (origin, text)}. The texts have to follow from the articles by the fixed rule."""
    if hashlib.sha256(data).hexdigest() != want:
        raise SystemExit("these aren't the texts that were approved")
    both = [json.loads(v) for v in data.decode().splitlines()]
    summaries.check(both, summaries.read(articles, rows))
    return {t["category"]: (t["origin"], t["text"]) for t in both}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--intros", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--texts-sha256", required=True, help="hash of the texts that were approved")
    a = ap.parse_args(argv)
    if any(f.exists() for f in (STARTED, LAYER, TABLE, RECEIPT)):
        raise SystemExit("this was run before, and there is no second try")
    if ft.packages() != packages():
        raise SystemExit("other packages than those that made the public table")
    if pins.wrong_slices():
        raise SystemExit("not the pinned slices")
    rows, folder = intros.fit_side(pins.TABLE.read_bytes()), rules.snapshot()
    if rules.file_hashes(folder) != pins.ENCODER:
        raise SystemExit("not the pinned encoder")
    texts, pairs = read_texts(Path(a.intros).read_bytes(), Path(a.texts).read_bytes(), a.texts_sha256, rows), dp.build()
    names = sorted({r[k] for r in pairs for k in ("child", "other")} | {t for r in rows for t in [r["category"], *(c["name"] for c in r["candidates"])]})
    encode = rules.e5(folder)
    bound = {"public table": intros.PUBLIC_TABLE, "slices": pins.SLICES, "encoder": pins.ENCODER, "intros": summaries.INTROS,
             "texts": a.texts_sha256,
             "pairs": hashlib.sha256(ft.dump(pairs)).hexdigest(), "names": len(names), "penalties": dr.LAMBDAS, "steps up": dp.HOPS,
             "code": pins.code(CODE), "packages": ft.packages()}
    with open(STARTED, "x", encoding="utf-8") as f:
        json.dump(bound, f, indent=1)
    row, q, p = vectors(names, encode)
    side = {s: [r for r in pairs if dp.side(r["child"]) == s] for s in ("fit", "test")}
    layer, gamma, miss = learn(side["fit"], row, q, p)
    made = {"gamma": gamma, "penalty": layer.lam, "choosing the penalty": miss, "pairs": dp.totals(pairs),
            "test": test(side["test"], layer, gamma, row, q, p), "w": layer.w.tolist(), "scale": layer.scale.tolist()}
    lines = table(rows, texts, layer, row, q, p, encode)
    wrote = {LAYER: json.dumps(made, indent=1).encode() + b"\n", TABLE: ft.dump(lines)}
    for path, data in wrote.items():
        with open(path, "xb") as f:
            f.write(data)
    done = {**totals(lines), "layer": hashlib.sha256(wrote[LAYER]).hexdigest(), "table": hashlib.sha256(wrote[TABLE]).hexdigest(), "bound to": bound}
    with open(RECEIPT, "x", encoding="utf-8") as f:
        json.dump(done, f, indent=1)
    print(json.dumps({**{k: v for k, v in done.items() if k != "bound to"}, "gamma": gamma, "test": made["test"]}, indent=1))


if __name__ == "__main__":
    main()
