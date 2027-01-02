#!/usr/bin/env python3
"""The content feature for the 302 public examples that the softmax may learn from, once.

    python3 content_table.py --graph category_parent.tsv --counts counts.u32

The other 139 were scored, and none of them is used or encoded. Needs the full English graph and the pinned encoder, on the
processor and offline, with the packages that made `public_table.jsonl`. Every input is held against `pins.py`.

First the names are chosen, which can be repeated. Then a mark is written, and from then on a second try is refused, even after a
crash. The table and its receipt are written beside this file.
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
import content as ct  # noqa: E402
import feature_table as ft  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402

PUBLIC_TABLE = "6419d24cd1795d4b4e908ecc3a271a024717b4f0d5ad66d74c04cc80ab7fe358"
STARTED = HERE / "public_content_started.json"
TABLE, RECEIPT = HERE / "public_content.jsonl", HERE / "public_content_receipt.json"
INPUTS = {"public table": PUBLIC_TABLE, "graph": pins.GRAPH, "counts": pins.COUNTS, "encoder": pins.ENCODER}
SETTINGS = {"most names": ct.MOST, "fewest names": ct.LEAST, "order": ct.ORDER, "decimals": rules.DECIMALS}
CODE = ("pins.py", "public_examples.py", "feature_table.py", "content.py", "content_table.py",
        "../pearltrees_parent_rules/category_pool.py", "../pearltrees_parent_rules/parent_rules.py")


def fit_side(data):
    """The examples to learn from, out of the public table with the approved hash."""
    if hashlib.sha256(data).hexdigest() != PUBLIC_TABLE:
        raise SystemExit("this isn't the public table")
    return [r for r in map(json.loads, data.decode().splitlines()) if r["side"] == "fit"]


def packages():
    """The versions that made the public table, which this has to run with as well."""
    return json.loads(pins.RECEIPT.read_text(encoding="utf-8"))["packages"]


def digest(names):
    return hashlib.sha256(ft.dump(names)).hexdigest()


def together(digests):
    """One hash for the names of every parent of every example, from the hash of each list."""
    return hashlib.sha256("\n".join(digests).encode()).hexdigest()


def choose(rows, graph):
    """[for each example [(names to use, how many there were) for each parent]]. Nothing is encoded."""
    down, chosen = ct.Down(graph), []
    for r in rows:
        number = [graph.number[pool.name(t)] for t in [r["category"], *(c["name"] for c in r["candidates"])]]
        if any((graph.below[i], graph.children[i]) != (c["below"], c["children"]) for i, c in zip(number[1:], r["candidates"])):
            raise SystemExit("the graph gives other counts than the public table")
        chosen.append(ct.rosters(down, number[0], number[1:]))
    return chosen


def table(rows, chosen, encode):
    encoder, out = ct.Encoder(encode), []
    for r, picked in zip(rows, chosen):
        cells = []
        for c, (names, there) in zip(r["candidates"], picked):
            value, stood_in = ct.distance(encoder, pool.name(r["category"]), names, c["distance"])
            cells.append({"name": c["name"], "content": value, "names used": len(names), "names there": there,
                          "stood in": stood_in, "names": digest(names)})
        out.append({"category": r["category"], "candidates": cells})
    return out


def totals(lines):
    """What the receipt says about the table, worked out from the table alone."""
    cells = [c for r in lines for c in r["candidates"]]
    return {"examples": len(lines), "parents": len(cells), "stood in": sum(c["stood in"] for c in cells),
            "names used": sum(c["names used"] for c in cells), "names": together(c["names"] for c in cells)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("graph", "counts"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    if STARTED.exists() or TABLE.exists() or RECEIPT.exists():
        raise SystemExit("this was run before, and there is no second try")
    if ft.packages() != packages():
        raise SystemExit("other packages than those that made the public table")
    rows, folder = fit_side(pins.TABLE.read_bytes()), rules.snapshot()
    ft.refuse_other_inputs(a.graph, a.counts, rules.file_hashes(folder))
    chosen = choose(rows, pool.Graph(a.graph, a.counts))
    encode = rules.e5(folder)
    bound = {"inputs": INPUTS, "settings": SETTINGS, "code": pins.code(CODE), "packages": ft.packages(),
             "names": together(digest(names) for picked in chosen for names, _there in picked)}
    with open(STARTED, "x", encoding="utf-8") as f:
        json.dump(bound, f, indent=1)
    lines = table(rows, chosen, encode)
    data = ft.dump(lines)
    receipt = {**totals(lines), "table": hashlib.sha256(data).hexdigest(), "bound to": bound}
    with open(TABLE, "xb") as f:
        f.write(data)
    with open(RECEIPT, "x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1)
    print(json.dumps({k: v for k, v in receipt.items() if k != "bound to"}, indent=1))


if __name__ == "__main__":
    main()
