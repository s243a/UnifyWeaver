#!/usr/bin/env python3
"""The direction layer's score and the closeness of each link in the planted loops, once.

    python3 loop_table.py --roster-sha256 HEX

Needs the pinned encoder, on the processor and offline, with the packages that made `public_table.jsonl`. Before it scores a loop it
works out the published direction scores of the 747 public parents again, and stops if one differs: then it isn't the same layer or
encoder. Then a mark is written, and from then on a second try is refused, even after a crash. It isn't told which link was added,
and it prints no score.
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
import feature_table as ft  # noqa: E402
import loops  # noqa: E402
import meaning_table as mt  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402

LAYER_SHA = "bf69be407e9ef98a042eddcb48b59871aa04d0694111d089af61d0dac88d874e"
SCORES_SHA = "32a325ef1651d7d364a97c9f580f20261a9df79f9126ad4b56d7e00e32e111ff"
STARTED, TABLE, RECEIPT = HERE / "loop_table_started.json", HERE / "loop_table.jsonl", HERE / "loop_table_receipt.json"
CODE = (*loops.CODE, "direction.py", "intros.py", "summaries.py", "meaning_table.py", "loop_table.py")
NEAR = 1e-5             # the published scores have six decimals


def read(path, want):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != want:
        raise SystemExit(f"{Path(path).name} isn't the one that was approved")
    return data


def lines(data):
    return [json.loads(v) for v in data.decode().splitlines()]


def layer(data):
    d = json.loads(data)
    return dr.Layer(np.array(d["w"]), np.array(d["scale"]), d["penalty"])


def same_layer(known, model, encode):
    """The largest gap between the published direction scores and the same ones worked out again."""
    row, q, p = mt.vectors(sorted({n for r in known for n in [r["category"], *(c["name"] for c in r["candidates"])]}), encode)
    links = [(r["category"], c["name"], c["direction"]) for r in known for c in r["candidates"]]
    got = model.score(q, p, [row[c] for c, _, _ in links], [row[n] for _, n, _ in links])
    gap = float(np.abs(got - np.array([d for *_, d in links])).max())
    if not gap <= NEAR:
        raise SystemExit("not the same layer or encoder: the published scores don't come back")
    return gap


def table(links, model, encode):
    """For each loop's links, in the list's order: f(child, parent), and the cosine of the child as a question and the parent as a passage."""
    row, q, p = mt.vectors(sorted({n for of in links for link in of for n in link}), encode)
    out = []
    for of in links:
        a, b = [[row[link[k]] for link in of] for k in (0, 1)]
        out.append({"direction": [round(float(v), 6) for v in model.score(q, p, a, b)],
                    "closeness": [round(float(v), 6) for v in (q[a] * p[b]).sum(1)]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--roster-sha256", required=True, help="hash of the list of loops that was approved")
    a = ap.parse_args(argv)
    if any(f.exists() for f in (STARTED, TABLE, RECEIPT)):
        raise SystemExit("this was run before, and there is no second try")
    if ft.packages() != mt.packages():
        raise SystemExit("other packages than those that made the public table")
    links = [r["links"] for r in lines(read(loops.ROSTER, a.roster_sha256))]
    model, known, folder = layer(read(mt.LAYER, LAYER_SHA)), lines(read(mt.TABLE, SCORES_SHA)), rules.snapshot()
    if rules.file_hashes(folder) != pins.ENCODER:
        raise SystemExit("not the pinned encoder")
    encode = rules.e5(folder)
    gap = same_layer(known, model, encode)
    bound = {"roster": a.roster_sha256, "layer": LAYER_SHA, "published scores": SCORES_SHA, "encoder": pins.ENCODER,
             "code": pins.code(CODE), "packages": ft.packages()}
    with open(STARTED, "x", encoding="utf-8") as f:
        json.dump(bound, f, indent=1)
    data = ft.dump(table(links, model, encode))
    with open(TABLE, "xb") as f:
        f.write(data)
    done = {"table": hashlib.sha256(data).hexdigest(), "loops": len(links), "links": sum(map(len, links)),
            "largest gap to the published scores": gap, "bound to": bound}
    with open(RECEIPT, "x", encoding="utf-8") as f:
        json.dump(done, f, indent=1)
    print(json.dumps({k: v for k, v in done.items() if k != "bound to"}, indent=1))


if __name__ == "__main__":
    main()
