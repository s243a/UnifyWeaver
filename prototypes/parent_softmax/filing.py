#!/usr/bin/env python3
"""The softmax on John's folders. Everything it writes is private.

  python3 filing.py count INPUTS
  python3 filing.py train INPUTS --out NEWFILE
  python3 filing.py freeze INPUTS --private NEWDIR --manifest NEWFILE
  python3 filing.py score --private DIR --manifest FILE --manifest-sha256 HEX

INPUTS: --groups EXPORT --old EXPORT --graph GRAPH.tsv --counts COUNTS.u32 --inside ID --earlier-manifest FILE

The 100 folders to learn from have to be exactly those of the Pearltrees test, by the hashes in its manifest. Needs the same
computer and encoder as that test, on the processor and offline. Made-up inputs need --made-up.

`train` uses those 100 only and can be run while the model is still being built. `count` looks at the main parents of the new
folders to see which can be tested, and gives sizes and no score. `freeze` and `score` spend the new folders, so they wait until
every model that should be tested on them is ready. See docs/proposals/PARENT_SOFTMAX_DESIGN.md.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import stat
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import category_pool as pool  # noqa: E402
import folders as fo  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402
import run as first  # noqa: E402
import softmax as sm  # noqa: E402

EARLIER = "b36d91ea1482724a8bee9bc55c35261b2bfd3e0f8a5cd3f7f00ce92e3bb7647d"     # manifest of the test in RESULT.md
CODE = ("filing.py", "folders.py", "pins.py", "public_examples.py", "softmax.py", "trial.py", *(
    "../pearltrees_parent_rules/" + f for f in ("category_pool.py", "grading.py", "parent_rules.py", "run.py")))
DESIGN = pins.ROOT / "docs" / "proposals" / "PARENT_SOFTMAX_DESIGN.md"
FROZEN = {"learn.json", "new.json", "answers.json", "freeze.json"}
PRIVATE = "Keep these totals private."


def read_earlier(a):
    """(the sets of the Pearltrees test, the newer account, the graph, hashes of what was read). All that training needs."""
    exports, hashes = {}, {}
    for k in ("groups", "old"):
        data = Path(getattr(a, k)).read_bytes()
        exports[k], hashes[k] = pool.read_export(data), first.sha(data)
        if a.made_up != (exports[k].root == first.MADE_UP):
            raise SystemExit("--made-up is for the made-up account only, and that account needs it")
    graph = pool.Graph(a.graph, a.counts)
    hashes.update(graph.hashes)
    chosen = fo.earlier(exports["groups"], exports["old"], graph, a.inside)
    same_hundred(a, chosen, hashes)
    return chosen, exports["groups"], graph, hashes


def read_inputs(a):
    """({set: (roster, answers, left out)}, sizes, hashes of what was read), with the new folders."""
    chosen, groups, graph, hashes = read_earlier(a)
    chosen.update(fo.newer(groups, graph, a.inside, {r["title"] for r in chosen[fo.LEARN][0]}))
    cleaned = {k: fo.without_housekeeping(r, answers) for k, (r, answers, _c) in chosen.items()}
    return cleaned, fo.sizes(chosen, cleaned), hashes


def same_hundred(a, chosen, hashes):
    """Stop unless inputs, folders, candidates and main parents are those that the Pearltrees test froze."""
    data = Path(a.earlier_manifest).read_bytes()
    then = json.loads(data)
    if then["made up"] != a.made_up or not a.made_up and first.sha(data) != EARLIER:
        raise SystemExit("this isn't the manifest of the Pearltrees test")
    (roster, answers, _c), (old, old_answers, _d) = chosen[fo.LEARN], chosen[fo.OLD]
    rosters = {first.MAIN: roster, first.HOMES: pool.with_homes(roster, answers), first.OLD: old}
    now = {"roster": first.sha(first.dump(rosters)),
           "answers": first.sha(first.dump({first.MAIN: answers, first.OLD: old_answers}))}
    if any(then["inputs"][k] != h for k, h in hashes.items()) or any(then[k] != h for k, h in now.items()):
        raise SystemExit("these aren't the inputs or the folders of the Pearltrees test")


def private_output(path):
    """A new file in a folder that exists and that only this user can reach. No part of the path is a link or in a git
    checkout, and nobody else can swap a folder above it: each is this user's or the system's, and not open to writing. A
    shared folder like /tmp passes only if it keeps people from renaming what isn't theirs."""
    p = first._plain(path)
    if not p.parent.is_dir():
        raise SystemExit("the folder for the output isn't there")
    first._mine(p.parent, True)
    for q in p.parent.parents:
        s = os.lstat(q)
        if s.st_uid not in (0, os.getuid()) or s.st_mode & 0o022 and not s.st_mode & stat.S_ISVTX:
            raise SystemExit("other users could change a folder above the output")
    if os.path.lexists(p):
        raise SystemExit(f"{p.name} exists already, and nothing is overwritten")
    return p


def encoder(made_up):
    load, files = first.encoder(made_up)
    if not made_up and files != pins.ENCODER:
        raise SystemExit("not the pinned encoder")
    return load, files


def manifest_of(d, files):
    """Everything the score depends on, from what is on disk now. It holds hashes only, and stays private as well."""
    return {**{n: first.sha((d / n).read_bytes()) for n in sorted(FROZEN)}, "encoder files": files, "packages": first.packages(),
            "code": pins.code(CODE), "design": pins.sha(DESIGN), "public model": pins.sha(pins.RESULT)}


def opened(path):
    """The private folder, if it's this user's alone and holds exactly what the freeze wrote."""
    d = first._plain(path)
    if not d.is_dir():
        raise SystemExit("there is no such private folder")
    first._mine(d, True)
    names = {p.name for p in d.iterdir()}
    if "SCORED" in names:
        raise SystemExit("these folders were already scored once")
    if names != FROZEN:
        raise SystemExit("the private folder doesn't hold exactly what the freeze wrote")
    for n in names:
        first._mine(d / n, False)
    return d


def names(roster, answers):
    return {t["title"] for r in roster for t in [r, *r["candidates"]]} | {v["branch"] for v in answers.values()}


def nameless(totals, words):
    """The totals as text. Stops if a category's name or a folder's number is in them."""
    text = json.dumps(totals, indent=1, ensure_ascii=False)
    if any(json.dumps(w, ensure_ascii=False) in text for w in words):
        raise SystemExit("a folder is named in the totals")
    return text


# ---- steps -------------------------------------------------------------------------------------------------

def cmd_count(a):
    _sets, sizes, _h = read_inputs(a)
    print("the folders to learn from are those of the Pearltrees test",
          "main parents of new folders were only used to see which can be tested; nothing was picked or scored", PRIVATE,
          json.dumps(sizes, indent=1), sep="\n")


def cmd_train(a):
    """Fit on the 100 and say how it does on them with each branch left out. The sets of new folders aren't even made."""
    target = private_output(a.out)
    chosen, _groups, _graph, hashes = read_earlier(a)
    roster, answers, left = fo.without_housekeeping(*chosen[fo.LEARN][:2])
    load, files = encoder(a.made_up)
    cells = fo.measured(roster, load())
    fitted_on = fo.examples(roster, cells, answers)
    result = {"made up": a.made_up, "scope": "a sign for development: these folders were scored before",
              "left out as housekeeping": left, **fo.learned(*fo.learn(fitted_on), cells, fitted_on),
              "inputs": hashes, "encoder files": files, "packages": first.packages(), "code": pins.code(CODE),
              "design": pins.sha(DESIGN)}
    text = nameless(result, names(roster, answers) | {a.inside})
    first.write_new(target, text.encode() + b"\n")
    print(PRIVATE, text, sep="\n")


def cmd_freeze(a):
    target = private_output(a.manifest)
    first.outside(target, Path(os.path.abspath(a.private)))
    sets, sizes, hashes = read_inputs(a)
    if not sets[fo.TEST][0]:
        raise SystemExit("no new folder is left to test")
    _load, files = encoder(a.made_up)
    d = first.new_private(a.private)
    roster, answers, _left = sets[fo.LEARN]
    first.write_new(d / "learn.json", first.dump({"roster": roster, "answers": answers}))
    first.write_new(d / "new.json", first.dump({k: sets[k][0] for k in fo.NEW}))
    first.write_new(d / "answers.json", first.dump({k: sets[k][1] for k in fo.NEW}))
    # The random mark makes this freeze unlike any other of the same inputs, so none can stand in for it.
    first.write_new(d / "freeze.json", first.dump({"freeze": secrets.token_hex(16), "made up": a.made_up, "inputs": hashes,
                                                   "inside": a.inside, "before": fo.TEST_BEFORE, "sizes": sizes}))
    data = json.dumps(manifest_of(d, files), indent=1, sort_keys=True).encode() + b"\n"
    first.write_new(target, data)
    print(PRIVATE, json.dumps(sizes, indent=1), "manifest, sha256: " + first.sha(data), sep="\n")


def cmd_score(a):
    d = opened(a.private)
    data = Path(a.manifest).read_bytes()
    if first.sha(data) != a.manifest_sha256:
        raise SystemExit("this isn't the manifest that was approved")
    frozen = json.loads((d / "freeze.json").read_bytes())
    if frozen["made up"] != a.made_up:
        raise SystemExit("--made-up has to be as it was at the freeze")
    load, files = encoder(a.made_up)
    then, now = json.loads(data), manifest_of(d, files)
    if now != then:
        raise SystemExit("changed since the freeze: " + ", ".join(k for k in now if now[k] != then.get(k)))
    encode, past, new = load(), json.loads((d / "learn.json").read_bytes()), json.loads((d / "new.json").read_bytes())

    past_cells = fo.measured(past["roster"], encode)
    fitted_on = fo.examples(past["roster"], past_cells, past["answers"])
    models, limit, outside = fo.learn(fitted_on)
    models = {**models, fo.PUBLIC_MODEL: fo.public_model(json.loads(pins.RESULT.read_bytes()))}
    cells = {s: fo.measured(new[s], encode) for s in fo.NEW}
    asked = {s: fo.unanswered(new[s], cells[s]) for s in fo.NEW}
    probs = {s: {k: [sm.probabilities(m, e) for e in asked[s]] for k, m in models.items()} for s in fo.NEW}

    # Up to here no new folder's main parent was read, so a crash costs nothing. From here there is one chance.
    first.write_new(d / "SCORED", b"")
    first.write_new(d / "model.json", first.dump({"models": {k: fo.plain(m) for k, m in models.items()}, "limit": limit}))
    first.write_new(d / "picks.json", first.dump({s: {k: [p.tolist() for p in ps] for k, ps in v.items()} for s, v in probs.items()}))
    answers = json.loads((d / "answers.json").read_bytes())
    known = {s: fo.examples(new[s], cells[s], answers[s]) for s in fo.NEW}
    result = {"made up": a.made_up, "manifest": a.manifest_sha256, "scope": "describes these folders only",
              "learned": fo.learned(models, limit, outside, past_cells, fitted_on), **fo.report(cells, known, probs, limit)}
    words = names(past["roster"], past["answers"]).union({frozen["inside"]}, *(names(new[s], answers[s]) for s in fo.NEW))
    text = nameless(result, words)
    first.write_new(d / "result.json", text.encode() + b"\n")
    print(PRIVATE, text, sep="\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, f in (("count", cmd_count), ("train", cmd_train), ("freeze", cmd_freeze), ("score", cmd_score)):
        p = sub.add_parser(name)
        p.set_defaults(run=f)
        p.add_argument("--made-up", action="store_true", help="made-up inputs, with an encoder that has no weights")
        if name != "score":
            for k in ("groups", "old", "graph", "counts", "inside", "earlier-manifest"):
                p.add_argument(f"--{k}", required=True)
        if name == "train":
            p.add_argument("--out", required=True, help="a new file in a folder that only this user can read")
        if name in ("freeze", "score"):
            p.add_argument("--private", required=True)
            p.add_argument("--manifest", required=True)
        if name == "score":
            p.add_argument("--manifest-sha256", required=True)
    a = ap.parse_args(argv)
    if os.name != "posix":
        raise SystemExit("run this on Linux or WSL: the private folder's permissions can't be checked here")
    try:
        a.run(a)
    except (pool.PoolError, rules.VectorError) as err:
        raise SystemExit(str(err)) from None


if __name__ == "__main__":
    main()
