#!/usr/bin/env python3
"""Check the structure, freeze, and score once. See README.md.

  python3 run.py structure INPUTS
  python3 run.py freeze INPUTS --private NEWDIR --manifest manifest.json
  python3 run.py score --private DIR --manifest manifest.json --manifest-sha256 HEX --out result.json

INPUTS: --groups EXPORT --old EXPORT --graph GRAPH.tsv --counts COUNTS.u32 --inside ID

Made-up inputs need --made-up and --expect, and use an encoder without weights. Totals and hashes are all that is
printed or written outside the private folder, and `structure` prints totals that stay private.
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

import category_pool as pool  # noqa: E402
import grading  # noqa: E402
import parent_rules as rules  # noqa: E402

CODE = ("category_pool.py", "grading.py", "parent_rules.py", "run.py")
PLAN = HERE.parents[1] / "docs" / "proposals" / "PEARLTREES_PARENT_TEST_PLAN.md"
EXPECTED = HERE / "expected_structure.json"
PACKAGES = ("torch", "transformers", "sentence-transformers", "tokenizers", "numpy")
MADE_UP = "https://www.pearltrees.com/made_up"
FROZEN = {"roster.json", "answers.json", "totals.json", "freeze.json"}
SCORED_IF = 20                  # the second view counts only with this many folders
MAIN, HOMES, OLD = "older folders", "older folders, parents with a folder", "old account"
PUBLIC = {"made up", "manifest", "scope", "folders", "blind pick, percent", "rules", "comparisons", "folder by folder",
          "descendants and meaning agree, or no answer"}
COMPARED = {"lead, points", "wording", "same side without each of the three largest branches", "second view"}
INPUTS = ("groups", "old", "graph", "counts")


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

def read_inputs(args):
    """(rosters, answers, totals, hashes of what was read). The rosters are one list for each set of folders."""
    exports, hashes = {}, {}
    for k in ("groups", "old"):
        data = Path(getattr(args, k)).read_bytes()
        exports[k], hashes[k] = pool.read_export(data), sha(data)
        if args.made_up != (exports[k].root == MADE_UP):
            raise SystemExit("--made-up is for the made-up account only, and that account needs it")
    if bool(args.expect) != args.made_up:
        raise SystemExit("--expect goes with --made-up, and only with it")
    g = pool.Graph(args.graph, args.counts)
    main = pool.build(exports["groups"], g, args.inside)
    old = pool.build(exports["old"], g, skip={r["title"] for r in main[0]})
    totals = {"graph": {**g.size, **g.hashes},
              MAIN: pool.structure(exports["groups"], g, main, rules.COUNTS),
              OLD: pool.structure(exports["old"], g, old, rules.COUNTS)}
    return ({MAIN: main[0], HOMES: pool.with_homes(*main[:2]), OLD: old[0]}, {MAIN: main[1], OLD: old[1]}, totals,
            {**hashes, **g.hashes})


def off(want, got, at=""):
    """Every total that the plan states and that isn't so. Totals the plan doesn't state are only printed."""
    if isinstance(want, dict) and isinstance(got, dict):
        return [line for k, v in want.items() for line in off(v, got.get(k), f"{at}{k}: " if at else f"{k}: ")]
    return [] if want == got else [f"{at}{json.dumps(got)}, and the plan says {json.dumps(want)}"]


def check_structure(args):
    """(rosters, answers, totals, hashes). Stops if a total that the plan states differs."""
    rosters, answers, totals, hashes = read_inputs(args)
    want = Path(args.expect or EXPECTED).read_bytes()
    wrong = off(json.loads(want), totals)
    if wrong:
        raise SystemExit("the structure isn't the one in the plan\n" + "\n".join(wrong))
    print("every total that the plan states is right")
    return rosters, answers, totals, {**hashes, "expected structure": sha(want)}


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
    """Everything a score depends on, worked out from what is on disk now. What is private in freeze.json is covered by
    the hash of that file, and its salt keeps the folder's number from being guessed."""
    frozen = (d / "freeze.json").read_bytes()
    return {**{k: v for k, v in json.loads(frozen).items() if k not in ("inside", "salt")}, "freeze file": sha(frozen),
            "roster": sha((d / "roster.json").read_bytes()), "answers": sha((d / "answers.json").read_bytes()),
            "totals": sha((d / "totals.json").read_bytes()),
            "model": rules.MODEL, "revision": rules.REVISION, "encoder files": files, "packages": packages(),
            "code": {f: sha((HERE / f).read_bytes()) for f in CODE}, "plan": sha(PLAN.read_bytes())}


def cmd_structure(args):
    _r, _a, totals, _h = check_structure(args)
    print("All totals follow. Keep them private.", json.dumps(totals, indent=2), sep="\n")


def cmd_freeze(args):
    rosters, answers, totals, hashes = check_structure(args)
    if not rosters[MAIN]:
        raise SystemExit("no folder is left to test")
    _load, files = encoder(args.made_up)
    target = outside(args.manifest, Path(os.path.abspath(args.private)))
    d = new_private(args.private)
    write_new(d / "roster.json", dump(rosters))
    write_new(d / "answers.json", dump(answers))
    write_new(d / "totals.json", dump(totals))
    # The random mark makes this freeze unlike any other of the same inputs, so none can stand in for it.
    write_new(d / "freeze.json", dump({"freeze": secrets.token_hex(16), "made up": args.made_up, "inputs": hashes,
                                       "inside": args.inside, "salt": secrets.token_hex(16), "before": pool.BEFORE,
                                       "folders": {k: len(v) for k, v in rosters.items()}}))
    data = json.dumps(manifest_of(d, files), indent=2, sort_keys=True).encode() + b"\n"
    write_new(target, data, 0o644)
    print("folders:", ", ".join(f"{k} {len(v)}" for k, v in rosters.items()))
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
    rosters = json.loads((d / "roster.json").read_bytes())
    all_rules = {**rules.COUNTS, "meaning": rules.meaning(load())}
    picks = {s: {k: [f(r) for r in roster] for k, f in all_rules.items()} for s, roster in rosters.items()}
    both = {s: [rules.combined(a, b) for a, b in zip(p["descendants"], p["meaning"])] for s, p in picks.items()}
    # Up to here nothing has met an answer, so a crash in the encoder costs nothing. From here there is one chance.
    write_new(d / "SCORED", b"")
    write_new(d / "picks.json", dump({s: {k: [sorted(p) for p in v] for k, v in ps.items()} for s, ps in picks.items()}))
    answers = json.loads((d / "answers.json").read_bytes())
    views = {}
    for s, roster in rosters.items():
        if len(roster) >= (SCORED_IF if s == HOMES else 1):
            views[s] = grading.grade(untitled(roster), answers[OLD if s == OLD else MAIN], picks[s], both[s])
    public = {"made up": args.made_up, "manifest": args.manifest_sha256,
              "scope": "describes these folders only; no significance test",
              **grading.gate(views[MAIN][0], views[HOMES][0] if HOMES in views else None)}
    details = {s: {"totals": t, "breakdowns": b} for s, (t, b) in views.items()}
    write_new(d / "details.json", dump(details))
    check_public(public, rosters, answers, json.loads((d / "freeze.json").read_bytes())["inside"])
    data = json.dumps(public, indent=2)
    write_new(target, data.encode() + b"\n", 0o644)
    print(data)


def untitled(roster):
    """The roster without titles, so the grading can't print one."""
    return [{"id": r["id"], "candidates": [{k: v for k, v in c.items() if k != "title"} for c in r["candidates"]]}
            for r in roster]


def check_public(public, rosters, answers, inside):
    """Stop if anything but the agreed totals is there, or a name of a category or a folder's number."""
    if set(public) != PUBLIC or any(set(c) != COMPARED for c in public["comparisons"].values()):
        raise SystemExit("the totals hold something that isn't published")
    entries = [r for roster in rosters.values() for r in roster]
    words = {t["title"] for r in entries for t in [r, *r["candidates"]]}
    words |= {a["branch"] for part in answers.values() for a in part.values()} | {inside}
    text = json.dumps({k: v for k, v in public.items() if k != "manifest"}, ensure_ascii=False)
    quoted = {json.dumps(w, ensure_ascii=False) for w in words}
    if any(w in text for w in quoted) or inside in text:
        raise SystemExit("a folder is named in the totals")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, f in (("structure", cmd_structure), ("freeze", cmd_freeze), ("score", cmd_score)):
        p = sub.add_parser(name)
        p.set_defaults(run=f)
        p.add_argument("--made-up", action="store_true", help="made-up inputs, with an encoder that has no weights")
        if name != "score":
            for k, what in zip(INPUTS, ("export of the newer account", "export of the old account", "category graph",
                                        "categories below each category")):
                p.add_argument(f"--{k}", required=True, help=what)
            p.add_argument("--inside", required=True, help="number of the folder that the tested ones have to be in")
            p.add_argument("--expect", help="expected totals of made-up inputs")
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
