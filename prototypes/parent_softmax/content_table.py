#!/usr/bin/env python3
"""The content feature for the 302 public examples that the softmax may learn from, once.

    python3 content_table.py --graph category_parent.tsv --counts counts.u32

The other 139 were scored and aren't touched. Needs the full English graph and the pinned encoder, on the processor and offline.
Every input is held against `pins.py`, and everything else that's known of the examples comes from `public_table.jsonl`. Writes
the table and its receipt beside this file, and refuses a second run.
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
TABLE, RECEIPT = HERE / "public_content.jsonl", HERE / "public_content_receipt.json"
CODE = ("pins.py", "public_examples.py", "feature_table.py", "content.py", "content_table.py",
        "../pearltrees_parent_rules/category_pool.py", "../pearltrees_parent_rules/parent_rules.py")


def fit_side(data):
    """The examples to learn from, out of the public table with the approved hash."""
    if hashlib.sha256(data).hexdigest() != PUBLIC_TABLE:
        raise SystemExit("this isn't the public table")
    return [r for r in map(json.loads, data.decode().splitlines()) if r["side"] == "fit"]


def table(rows, graph, encode):
    """(lines, every name that was used). All names are chosen before the first one is encoded."""
    down, chosen = ct.Down(graph), []
    for r in rows:
        number = [graph.number[pool.name(t)] for t in [r["category"], *(c["name"] for c in r["candidates"])]]
        if any((graph.below[i], graph.children[i]) != (c["below"], c["children"]) for i, c in zip(number[1:], r["candidates"])):
            raise SystemExit("the graph gives other counts than the public table")
        chosen.append(ct.rosters(down, number[0], number[1:]))
    encoder, out = ct.Encoder(encode), []
    for r, picked in zip(rows, chosen):
        cells = []
        for c, (names, there) in zip(r["candidates"], picked):
            value, stood_in = ct.distance(encoder, pool.name(r["category"]), names, c["distance"])
            cells.append({"name": c["name"], "content": value, "names used": len(names), "names there": there, "stood in": stood_in})
        out.append({"category": r["category"], "candidates": cells})
    return out, [[names for names, _there in picked] for picked in chosen]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("graph", "counts"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    if TABLE.exists() or RECEIPT.exists():
        raise SystemExit("the table exists already, and nothing is overwritten")
    rows, folder = fit_side(pins.TABLE.read_bytes()), rules.snapshot()
    ft.refuse_other_inputs(a.graph, a.counts, rules.file_hashes(folder))
    lines, used = table(rows, pool.Graph(a.graph, a.counts), rules.e5(folder))
    data, cells = ft.dump(lines), [c for r in lines for c in r["candidates"]]
    receipt = {"examples": len(lines), "parents": len(cells), "stood in": sum(c["stood in"] for c in cells),
               "different names": len({n for ps in used for names in ps for n in names}),
               "names used": hashlib.sha256(ft.dump(used)).hexdigest(), "table": hashlib.sha256(data).hexdigest(),
               "inputs": {"public table": PUBLIC_TABLE, "graph": pins.GRAPH, "counts": pins.COUNTS, "encoder": pins.ENCODER},
               "code": pins.code(CODE), "packages": ft.packages()}
    with open(TABLE, "xb") as f:
        f.write(data)
    with open(RECEIPT, "x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("inputs", "code")}, indent=1))


if __name__ == "__main__":
    main()
