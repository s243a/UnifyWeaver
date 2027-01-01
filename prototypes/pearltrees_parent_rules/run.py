#!/usr/bin/env python3
"""Check the structure, freeze, and score once. See README.md.

  python3 run.py structure EXPORT
  python3 run.py freeze EXPORT --private NEWDIR --manifest manifest.json
  python3 run.py score --private DIR --manifest manifest.json --manifest-sha256 HEX --out result.json

Made-up exports need --made-up and --expect, and use an encoder without weights. Totals and hashes are all that is
printed or written outside the private folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import secrets
import stat
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import filing_pool as pool  # noqa: E402
import grading  # noqa: E402
import parent_rules as rules  # noqa: E402

CODE = ("filing_pool.py", "grading.py", "parent_rules.py", "run.py")
PLAN = HERE.parents[1] / "docs" / "proposals" / "PEARLTREES_PARENT_TEST_PLAN.md"
EXPECTED = HERE / "expected_structure.json"
PACKAGES = ("torch", "transformers", "sentence-transformers", "tokenizers", "numpy")
MADE_UP = "https://www.pearltrees.com/made_up"
FROZEN = {"roster.json", "answers.json", "freeze.json"}


def dump(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---- files -------------------------------------------------------------------------------------------------

def write_new(path, data, mode=0o600):
    """Write a file that doesn't exist yet. Nothing is ever replaced, and a link is never followed."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode)
    except FileExistsError:
        raise SystemExit(f"{Path(path).name} exists already, and nothing is overwritten") from None
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _plain(path):
    """The absolute path, if no part of it is a link and it isn't in a git checkout."""
    p = Path(os.path.abspath(path))
    if any(q.is_symlink() for q in [p, *p.parents]):
        raise SystemExit("the private folder's path goes through a link")
    if any((q / ".git").exists() for q in [p, *p.parents]):
        raise SystemExit("the private folder is inside a git checkout")
    return p


def _mine(path, folder):
    """Only this user can reach it. On a Windows drive the mode can't be narrowed, so this refuses there."""
    s = os.lstat(path)
    if not (stat.S_ISDIR if folder else stat.S_ISREG)(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise SystemExit("other users could read the private folder")


def new_private(path):
    d = _plain(path)
    try:
        d.mkdir(mode=0o700)
    except FileExistsError:
        raise SystemExit("the private folder exists already; freeze makes a new one") from None
    _mine(d, True)
    return d


def open_private(path):
    d = _plain(path)
    if not d.is_dir():
        raise SystemExit("there is no such private folder")
    _mine(d, True)
    names = {p.name for p in d.iterdir()}
    if "SCORED" in names:
        raise SystemExit("these folders were already scored once")
    if names != FROZEN:
        raise SystemExit("the private folder doesn't hold exactly what the freeze wrote")
    for n in names:
        _mine(d / n, False)
    return d


def outside(path, d):
    """An output that is published: new, and not in the private folder."""
    p = Path(path).resolve()
    if d in [p, *p.parents]:
        raise SystemExit("a published file can't go in the private folder")
    if os.path.lexists(path):
        raise SystemExit(f"{p.name} exists already, and nothing is overwritten")
    return p


# ---- steps -------------------------------------------------------------------------------------------------

def load_export(args):
    """(export, hash of the bytes that were read, expected totals, hash of the file they came from)"""
    data, expected = Path(args.export).read_bytes(), Path(args.expect or EXPECTED).read_bytes()
    e = pool.read_export(data)
    if args.made_up != (e.root == MADE_UP):
        raise SystemExit("--made-up is for the made-up account only, and that account needs it")
    if bool(args.expect) != args.made_up:
        raise SystemExit("--expect goes with --made-up, and only with it")
    return e, sha(data), json.loads(expected), sha(expected)


def check_structure(e, want):
    """(roster, answers). Prints the totals, and stops if any differs from the plan."""
    roster, answers, counts = pool.build(e)
    got = pool.structure(e, roster, answers, counts)
    print(json.dumps(got, indent=2))
    # Shows whether the pool is the same one even if a total has to be corrected. Keep it private.
    print("candidate sets, sha256:", sha(dump({r["id"]: [c["id"] for c in r["candidates"]] for r in roster})),
          file=sys.stderr)
    off = [f"{k}: {json.dumps(got.get(k))}, and the plan says {json.dumps(want.get(k))}"
           for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)]
    if off:
        raise SystemExit("the structure isn't the one in the plan\n" + "\n".join(off))
    return roster, answers


def encoder(made_up):
    """(loader, hashes of its files)"""
    if made_up:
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


def manifest_of(d, files):
    """Everything a score depends on, worked out from what is on disk now."""
    return {**json.loads((d / "freeze.json").read_bytes()),
            "roster": sha((d / "roster.json").read_bytes()), "answers": sha((d / "answers.json").read_bytes()),
            "model": rules.MODEL, "revision": rules.REVISION, "encoder files": files, "packages": packages(),
            "code": {f: sha((HERE / f).read_bytes()) for f in CODE}, "plan": sha(PLAN.read_bytes())}


def cmd_structure(args):
    e, _h, want, _w = load_export(args)
    check_structure(e, want)


def cmd_freeze(args):
    e, export, want, expected = load_export(args)
    roster, answers = check_structure(e, want)
    if any(not rules.clean_title(t) for r in roster for t in [r["title"]] + [c["title"] for c in r["candidates"]]):
        raise SystemExit("a title is empty")
    _load, files = encoder(args.made_up)
    target = outside(args.manifest, Path(os.path.abspath(args.private)))
    d = new_private(args.private)
    write_new(d / "roster.json", dump(roster))
    write_new(d / "answers.json", dump(answers))
    # The random mark makes this freeze unlike any other of the same export, so none can stand in for it.
    write_new(d / "freeze.json", dump({"freeze": secrets.token_hex(16), "made up": args.made_up, "export": export,
                                       "expected structure": expected, "folders": len(roster)}))
    data = json.dumps(manifest_of(d, files), indent=2, sort_keys=True).encode() + b"\n"
    write_new(target, data, 0o644)
    print("manifest, sha256:", sha(data))


def cmd_score(args):
    d = open_private(args.private)
    target = outside(args.out, d)
    data = Path(args.manifest).read_bytes()
    if sha(data) != args.manifest_sha256:
        raise SystemExit("this isn't the manifest that was approved")
    then = json.loads(data)
    if then["made up"] != args.made_up:
        raise SystemExit("--made-up has to be as it was at the freeze")
    load, files = encoder(args.made_up)
    now = manifest_of(d, files)
    if now != then:
        raise SystemExit("changed since the freeze: " + ", ".join(k for k in now if now[k] != then.get(k)))
    roster = json.loads((d / "roster.json").read_bytes())
    closest = rules.meaning(load())
    picks = {"size": [rules.SIZE(r) for r in roster], "meaning": [closest(r) for r in roster],
             **{name: [f(r) for r in roster] for name, f in rules.REFERENCE.items()}}
    both = [rules.combined(s, m) for s, m in zip(picks["size"], picks["meaning"])]
    # Up to here nothing has met an answer, so a crash in the encoder costs nothing. From here there is one chance.
    write_new(d / "SCORED", b"")
    write_new(d / "picks.json", dump({k: [sorted(p) for p in v] for k, v in picks.items()}))
    answers = json.loads((d / "answers.json").read_bytes())
    public, details = grading.grade(untitled(roster), answers, picks, both)
    write_new(d / "details.json", dump(details))
    public = {"made up": args.made_up, "manifest": args.manifest_sha256, **public}
    check_public(public, roster, answers)
    data = json.dumps(public, indent=2)
    write_new(target, data.encode() + b"\n", 0o644)
    print(data)


def untitled(roster):
    """The roster without titles, so the grading can't print one."""
    return [{"id": r["id"], "candidates": [{k: v for k, v in c.items() if k != "title"} for c in r["candidates"]]}
            for r in roster]


def check_public(public, roster, answers):
    """Stop if a folder's number got into the totals."""
    ids = {r["id"] for r in roster} | {c["id"] for r in roster for c in r["candidates"]}
    ids |= {a["branch"] for a in answers.values()}
    text = json.dumps({k: v for k, v in public.items() if k != "manifest"})
    if any(json.dumps(i)[1:-1] in text for i in ids):
        raise SystemExit("a folder's number is in the totals")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, f in (("structure", cmd_structure), ("freeze", cmd_freeze), ("score", cmd_score)):
        p = sub.add_parser(name)
        p.set_defaults(run=f)
        p.add_argument("--made-up", action="store_true", help="a made-up export, with an encoder that has no weights")
        if name != "score":
            p.add_argument("export")
            p.add_argument("--expect", help="expected totals of a made-up export")
        if name != "structure":
            p.add_argument("--private", required=True)
            p.add_argument("--manifest", required=True)
        if name == "score":
            p.add_argument("--manifest-sha256", required=True)
            p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if os.name != "posix":
        raise SystemExit("run this on Linux or WSL: the private folder's permissions can't be checked here")
    try:
        args.run(args)
    except (pool.PoolError, rules.VectorError) as err:
        raise SystemExit(str(err)) from None


if __name__ == "__main__":
    main()
