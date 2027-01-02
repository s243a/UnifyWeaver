#!/usr/bin/env python3
"""The three features of every candidate of the public examples.

    python3 feature_table.py --graph category_parent.tsv --counts counts.u32

Counts come from the full English graph and distances from the pinned encoder, both as in the Pearltrees test, whose
readers are used unchanged. Every input is held against `pins.py` before a name is encoded. Only names of public
Wikipedia categories are read. Runs on the processor, offline. Writes the table and its receipt beside this file, once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import category_pool as pool  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402
import public_examples as pub  # noqa: E402

ABSENT = "a name isn't in the full graph, or two categories there read the same"


def resolve(rows, graph):
    """([(row, number of the category, numbers of the candidates)], {category: why it's left out})."""
    found, missing, sides, used = [], {}, {}, set()
    for r in rows:
        ids = [graph.number.get(pool.name(c)) for c in [r["category"], *r["candidates"]]]
        if None in ids:
            missing[r["category"]] = ABSENT
            continue
        if len(set(ids)) < len(ids):
            raise SystemExit("two names of an example are the same category in the full graph")
        if ids[0] in used:
            raise SystemExit("two examples are the same category in the full graph")
        used.add(ids[0])
        for i in ids[1:]:
            if sides.setdefault(i, r["side"]) != r["side"]:
                raise SystemExit("a parent stands on both sides")
        found.append((r, ids[0], ids[1:]))
    return found, missing


def table(rows, graph, encode):
    """(lines, left out). Nothing is encoded before every name has been found and checked."""
    found, missing = resolve(rows, graph)
    seen, out = {}, []

    def vector(text):
        if text not in seen:
            seen[text] = rules.checked(encode(text))
        return seen[text]
    for r, _, ids in found:
        q = vector("query: " + rules.clean_title(pool.name(r["category"])))
        cells = []
        for c, i in zip(r["candidates"], ids):
            near = rules.cosine(q, vector("passage: " + rules.clean_title(pool.name(c))))
            cells.append({"name": c, "below": graph.below[i], "children": graph.children[i],
                          "distance": round(1 - near, rules.DECIMALS), "kept": c in r["kept"]})
        out.append({"category": r["category"], "group": r["group"], "side": r["side"], "candidates": cells})
    return out, missing


def dump(lines):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in lines).encode()


def packages():
    got = {"python": platform.python_version()}
    for p in ("numpy", "sentence-transformers", "tokenizers", "torch", "transformers"):
        got[p] = metadata.version(p)
    return got


def refuse_other_inputs(graph, counts, encoder_files):
    wrong = pins.wrong_slices()
    wrong += [n for n, path, want in (("graph", graph, pins.GRAPH), ("counts", counts, pins.COUNTS)) if pins.sha(path) != want]
    if encoder_files != pins.ENCODER:
        wrong.append("encoder")
    if wrong:
        raise SystemExit("not the pinned input: " + ", ".join(wrong))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("graph", "counts"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    if pins.TABLE.exists() or pins.RECEIPT.exists():
        raise SystemExit("the table exists already, and nothing is overwritten")
    folder = rules.snapshot()
    refuse_other_inputs(a.graph, a.counts, rules.file_hashes(folder))
    rows = pub.build()
    lines, missing = table(rows, pool.Graph(a.graph, a.counts), rules.e5(folder))
    data = dump(lines)
    receipt = {"expected": len(rows), "examples": len(lines), "left out": missing,
               "roster": hashlib.sha256(dump(rows)).hexdigest(), "table": hashlib.sha256(data).hexdigest(),
               "inputs": {**pins.SLICES, "graph": pins.GRAPH, "counts": pins.COUNTS, "encoder": pins.ENCODER},
               "code": pins.code(pins.TABLE_CODE), "packages": packages()}
    with open(pins.TABLE, "xb") as f:
        f.write(data)
    with open(pins.RECEIPT, "x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: receipt[k] for k in ("expected", "examples", "left out", "roster", "table", "packages")}, indent=1,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
