#!/usr/bin/env python3
"""The three features of every candidate of the public examples.

    python3 feature_table.py --graph category_parent.tsv --counts counts.u32 --out NEW.jsonl

Counts come from the full English graph and distances from the pinned encoder, both as in the Pearltrees test, whose
readers are used unchanged. Only names of public Wikipedia categories are read. Runs on the processor, offline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import category_pool as pool  # noqa: E402
import parent_rules as rules  # noqa: E402
import public_examples as pub  # noqa: E402


def table(rows, graph, encode):
    """(lines, left out). An example with a name that the full graph doesn't have, or has twice, is left out."""
    seen, out, missing = {}, [], 0

    def vector(text):
        if text not in seen:
            seen[text] = rules.checked(encode(text))
        return seen[text]
    for r in rows:
        ids = [graph.number.get(pool.name(c)) for c in [r["category"], *r["candidates"]]]
        if None in ids:
            missing += 1
            continue
        q = vector("query: " + rules.clean_title(pool.name(r["category"])))
        cells = []
        for c, i in zip(r["candidates"], ids[1:]):
            near = rules.cosine(q, vector("passage: " + rules.clean_title(pool.name(c))))
            cells.append({"name": c, "below": graph.below[i], "children": graph.children[i],
                          "distance": round(1 - near, rules.DECIMALS), "kept": c in r["kept"]})
        out.append({"category": r["category"], "group": r["group"], "side": r["side"], "candidates": cells})
    return out, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("graph", "counts", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit("the output exists already, and nothing is overwritten")
    folder = rules.snapshot()
    graph = pool.Graph(a.graph, a.counts)
    lines, missing = table(pub.build(), graph, rules.e5(folder))
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in lines).encode()
    with open(a.out, "xb") as f:
        f.write(data)
    print(json.dumps({"examples": len(lines), "left out, a name isn't in the full graph": missing, **graph.hashes,
                      "encoder": rules.file_hashes(folder), "table": hashlib.sha256(data).hexdigest()}, indent=1))


if __name__ == "__main__":
    main()
