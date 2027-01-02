#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The sixteen lists of the parent ballot, each alone in a folder of its own, for PARENT_BALLOT_READING.md:

    python3 parent_ballot_lists.py DIR

It makes the ballot again and stops if a list isn't byte for byte the one in results/parent_ballot_frozen.json.
The key is never written."""

import json
import sys
from pathlib import Path

import parent_ballot as P


def main(folder):
    want = json.loads((P.HERE / "results" / "parent_ballot_frozen.json").read_text(encoding="utf-8"))["files"]
    lists = {name: text for name, text in P.built()[0].items() if name != "key.json"}
    if {name: P.B.digest(text) for name, text in lists.items()} != {k: v for k, v in want.items() if k != "key.json"}:
        raise SystemExit("not the lists that were frozen")
    for name, text in lists.items():
        (folder / name[:-4]).mkdir(parents=True)
        (folder / name[:-4] / name).write_text(text, encoding="utf-8")
    print(f"{len(lists)} lists, all as frozen")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
