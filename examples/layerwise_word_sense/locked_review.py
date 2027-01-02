# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Blind review of the locked test's candidate families.

The items, the labels and the way a family fails are dev_review.py's, unchanged:
two readers, each alone, who never see a sense, a mark or a score. What differs is
the pool, the file names, and what follows: locked_pool.choose() picks the set. The
check that the anchors mean the same (dev_review's "words") covers the same 16
words and is not asked again.

    python3 locked_review.py sheets DIR    # the blinded items
    python3 locked_review.py gate          # both reviews, the counts, the chosen set
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402
import dev_review as R  # noqa: E402
import locked_pool as T  # noqa: E402

KINDS = (*R.SHEETS, "masked")


def path(kind, name):
    return HERE / f"locked_review_v1_{kind}_{name}.jsonl"


def write_sheets(outdir, families=None):
    fams = T.load() if families is None else families
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sheets = {f"{k}_{s + 1}": [x for q, x in xs if q == s]
              for k, xs in R.items(fams).items() for s in range(R.SHEETS[k])}
    sheets["masked_1"] = sorted({x["id"]: x for *_, x in R.masked_sample(fams)}.values(), key=lambda x: x["id"])
    for name, rows in sheets.items():
        (outdir / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(name, len(rows))


def load_reviews(name, families):
    want = {k: {x["id"]: x for _, x in v} for k, v in R.items(families).items()}
    return {k: R.read_pass(path(k, name), k, want[k]) for k in R.SHEETS}


def score_masked(name, families):
    """{group: {right, wrong, cannot tell}} on the fixed sample of masked sentences."""
    sample = R.masked_sample(families)
    want, got, out = {x["id"]: x for *_, x in sample}, {}, {}
    for line in path("masked", name).read_text().splitlines():
        a = json.loads(line)
        if a["id"] in got or a["id"] not in want or a["reading"] not in want[a["id"]]["options"]:
            raise ValueError(f"masked: bad or repeated answer {a['id']}")
        got[a["id"]] = a["reading"]
    if set(got) != set(want):
        raise ValueError(f"masked: {len(set(want) - set(got))} items have no answer")
    for g, f, row, x in sample:
        a = got[x["id"]]
        k = R.CANNOT if a == R.CANNOT else "right" if a == R.GLOSS[f.word][row.sense] else "wrong"
        out.setdefault(g, dict.fromkeys(("right", "wrong", R.CANNOT), 0))[k] += 1
    return out


def freeze(names, families=None):
    """What both reviews leave, and the set that the fixed order picks from it."""
    if sorted(names) != list(R.REVIEWERS):
        raise ValueError(f"two reviewers are needed, exactly {' and '.join(R.REVIEWERS)}")
    fams = T.load() if families is None else families
    fails = {n: R.judge(fams, load_reviews(n, fams)) for n in names}
    keep = [f for f in fams if not any(fails[n][f.fid] for n in names)]
    lost = set(P.mask_count(keep)["ineligible_families"]) if keep else set()
    eligible = [f.fid for f in keep if f.fid not in lost]
    pick = T.choose(eligible)
    chosen = [f for f in fams if f.fid in set(pick["chosen"])]
    files = [T.POOL, P.VOCAB] + [path(k, n) for n in sorted(names) for k in KINDS]
    return {"status": "candidate set; nothing is locked and no BERT model under test has seen it",
            "reviewers": sorted(names), "pool_sha256": P.digest(fams),
            "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "eligible": len(eligible), "eligible_by_word": dict(Counter(f.split("/")[0] for f in eligible)),
            "chosen": pick["chosen"], "reserves": pick["reserves"], "short": pick["short"],
            "dropped": {f.fid: {n: fails[n][f.fid] for n in names if fails[n][f.fid]}
                        for f in fams if any(fails[n][f.fid] for n in names)},
            "no_clue_under_the_masks": sorted(lost),
            "masks": P.mask_count(chosen) if chosen else None,
            "masked_sample": {n: score_masked(n, fams) for n in names},
            "go_on": len(pick["chosen"]) == T.TARGET}


if __name__ == "__main__":
    if sys.argv[1:2] == ["sheets"] and len(sys.argv) == 3:
        write_sheets(sys.argv[2])
    elif sys.argv[1:] == ["gate"]:
        out = freeze(R.REVIEWERS)
        (HERE / "results" / "locked_pool_freeze_v1.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k not in ("masks", "files_sha256")}, indent=1))
    else:
        raise SystemExit(__doc__)
