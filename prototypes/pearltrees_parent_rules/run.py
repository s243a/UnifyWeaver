#!/usr/bin/env python3
"""Check the structure, freeze, and score once. See README.md.

  python3 run.py structure EXPORT
  python3 run.py freeze EXPORT --private DIR --manifest manifest.json
  python3 run.py score --private DIR --manifest manifest.json --out result.json

Only totals and hashes are printed or written outside --private, which can't be inside a git checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import filing_pool as pool  # noqa: E402
import grading  # noqa: E402
import parent_rules as rules  # noqa: E402

CODE = ("filing_pool.py", "grading.py", "parent_rules.py", "run.py", "expected_structure.json")
PACKAGES = ("torch", "transformers", "sentence-transformers", "tokenizers", "numpy")


def dump(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def private_dir(path):
    d = Path(path).resolve()
    if any((p / ".git").exists() for p in [d, *d.parents]):
        raise SystemExit("--private is inside a git checkout")
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def check_structure(export, expect):
    """(roster, answers, totals), or a stop that lists the totals that differ from the plan."""
    roster, answers, counts = pool.build(export)
    got = pool.structure(export, roster, answers, counts)
    want = json.loads(Path(expect).read_text())
    off = [f"{k}: {json.dumps(got.get(k))}, and the plan says {json.dumps(want.get(k))}"
           for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)]
    if off:
        raise SystemExit("the structure isn't the one in the plan\n" + "\n".join(off))
    return roster, answers, got


def encoder(args):
    """(encode, hashes of its files). `fake` is for made-up exports and says so in every file it touches."""
    if args.encoder == "fake":
        return lambda: rules.fake, {"fake": "no weights"}
    folder = rules.snapshot()
    return lambda: rules.e5(folder), rules.file_hashes(folder)


def packages():
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def manifest_of(d, args, files):
    return {"encoder": args.encoder, "model": rules.MODEL, "revision": rules.REVISION,
            "encoder files": files, "packages": packages(),
            "code": {f: sha((HERE / f).read_bytes()) for f in CODE},
            "export": json.loads((d / "export.json").read_text())["sha256"],
            "roster": sha((d / "roster.json").read_bytes()), "answers": sha((d / "answers.json").read_bytes()),
            "folders": len(json.loads((d / "roster.json").read_text()))}


def cmd_structure(args):
    _r, _a, got = check_structure(pool.read_export(args.export), args.expect)
    print(json.dumps(got, indent=2))


def cmd_freeze(args):
    d = private_dir(args.private)
    if (d / "roster.json").exists():
        raise SystemExit("this folder already holds a frozen roster")
    roster, answers, _ = check_structure(pool.read_export(args.export), args.expect)
    if any(not rules.clean_title(t) for r in roster for t in [r["title"]] + [c["title"] for c in r["candidates"]]):
        raise SystemExit("a title is empty")
    _load, files = encoder(args)
    (d / "roster.json").write_bytes(dump(roster))
    (d / "answers.json").write_bytes(dump(answers))
    (d / "export.json").write_bytes(dump({"sha256": sha(Path(args.export).read_bytes())}))
    m = manifest_of(d, args, files)
    Path(args.manifest).write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: m[k] for k in ("folders", "roster", "answers", "encoder")}, indent=2))


def cmd_score(args):
    d = private_dir(args.private)
    load, files = encoder(args)
    now, then = manifest_of(d, args, files), json.loads(Path(args.manifest).read_text())
    if now != then:
        raise SystemExit("changed since the freeze: " + ", ".join(k for k in now if now[k] != then.get(k)))
    encode = load()
    encode("query: warm-up")                    # an encoder that can't run must fail before the one chance is used
    try:                                        # made before the first title is encoded, and never removed
        os.close(os.open(d / "SCORED", os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        raise SystemExit("these folders were already scored once") from None
    roster = json.loads((d / "roster.json").read_text())
    closest = rules.meaning(encode)
    picks = {"size": [rules.SIZE(r) for r in roster], "meaning": [closest(r) for r in roster],
             **{name: [f(r) for r in roster] for name, f in rules.REFERENCE.items()}}
    both = [rules.combined(s, m) for s, m in zip(picks["size"], picks["meaning"])]
    (d / "picks.json").write_bytes(dump({k: [sorted(p) for p in v] for k, v in picks.items()}))
    answers = json.loads((d / "answers.json").read_text())      # opened only once every pick is on disk
    public, rows = grading.grade(untitled(roster), answers, picks, both)
    (d / "rows.json").write_bytes(dump(rows))
    public = {"encoder": args.encoder, "manifest": sha(Path(args.manifest).read_bytes()), **public}
    check_public(public, roster, answers)
    Path(args.out).write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps(public, indent=2))


def untitled(roster):
    """The roster without titles, so the grading can't print one."""
    return [{"id": r["id"], "candidates": [{k: v for k, v in c.items() if k != "title"} for c in r["candidates"]]}
            for r in roster]


def check_public(public, roster, answers):
    """Stop if a folder's number got into the totals."""
    ids = {r["id"] for r in roster} | {c["id"] for r in roster for c in r["candidates"]}
    ids |= {a["branch"] for a in answers.values()}
    if any(json.dumps(i)[1:-1] in json.dumps(public) for i in ids):
        raise SystemExit("a folder's number is in the totals")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, f in (("structure", cmd_structure), ("freeze", cmd_freeze), ("score", cmd_score)):
        p = sub.add_parser(name)
        p.set_defaults(run=f)
        if name != "score":
            p.add_argument("export")
            p.add_argument("--expect", default=HERE / "expected_structure.json")
        if name != "structure":
            p.add_argument("--private", required=True)
            p.add_argument("--manifest", required=True)
            p.add_argument("--encoder", choices=("e5", "fake"), default="e5")
        if name == "score":
            p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        args.run(args)
    except pool.PoolError as err:
        raise SystemExit(str(err)) from None


if __name__ == "__main__":
    main()
