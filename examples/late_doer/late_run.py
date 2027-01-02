# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Part 1 of the late-doer test, from BERT's frozen states to its report. Nothing is trained.

Every rule is in late_plan.py and results/late_plan_v1.json, pinned by digest. The readouts, their scales and the
controls without BERT are those of the shapes test's development run, each by the digest in its committed report.

    python3 late_run.py --made-up --world "late and apart" --work D2 --from D1 --developed D1/out.json --out D2/out.json
    ... --tiny, or --full-size, in place of --made-up: a random BERT. D1 is a rehearsal of shape_run.py develop

    python3 late_run.py --real

A real run takes no other option, needs John's own yes in late_gate.json, and is done at most once. Everything it
writes is in REAL: the receipt, the mark that BERT began to read, the states, the scores, the report, and last an
outcome that says how it ended. If it stops after the mark, it can't be started or gone on with by this code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import late_plan as Q  # noqa: E402
import shape_plan as P  # noqa: E402
import shape_run as T  # noqa: E402  (rows, scores and the development report, as in the held-out run)
import shape_surface as F  # noqa: E402

I, R, S = T.I, T.R, T.S
GATE = HERE / "late_gate.json"
REAL = Path.home() / "late_doer_run_v1"
SHAPES = ("nested", "side")
ARM = "partner"                                  # the readout that counts


# --- BERT's only way in ---------------------------------------------------------------


def let_in(seqs, at, planned):
    """List one's planned inputs, whole and in order. Any other sentence is refused here, list two's among them."""
    if P.sha([seqs, at]) != planned["inputs_sha256"] or len(seqs) != planned["sentences"]:
        raise ValueError("BERT reads list one as planned and nothing else")


def in_order(model, seqs):
    """Every state that the model hands over must be the one that its own embedding or encoder layer just made, in order."""
    seen, hooks = [], []
    for part in (model.embeddings, *model.encoder.layer):
        hooks.append(part.register_forward_hook(lambda m, i, out: seen.append((out if torch.is_tensor(out) else out[0]).detach().clone())))
    try:
        with torch.no_grad():
            for s in seqs:
                seen.clear()
                ids = torch.tensor([s])
                hs = model(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=torch.zeros_like(ids), output_hidden_states=True).hidden_states
                if not len(hs) == len(seen) == P.LAYERS or any(not torch.equal(a, b) for a, b in zip(hs, seen)):
                    raise ValueError("the model's layers are not in their order")
                if any(torch.equal(a, b) for a, b in zip(hs, hs[1:])):
                    raise ValueError("two layers give the same state")
    finally:
        for h in hooks:
            h.remove()


def read(model, seqs, at, planned):
    """The only place where a model gets a sentence."""
    let_in(seqs, at, planned)
    model.eval()
    in_order(model, seqs[::len(seqs) // 8][:8])
    return R.states(model, seqs, at)


# --- the numbers ----------------------------------------------------------------------


def table(v, rows):
    """(layer, sentence, question) -> {who: {shape: (cell, family, layer)}}. Cells without all the people asked are left out (NaN)."""
    at = {}
    for i, (w, s) in enumerate(rows):
        at.setdefault((*Q.cell(w), s.shape), []).append(i)
    families = sorted({k[1] for k in at})
    if len({len(x) for x in at.values()}) != 1 or set(at) != {(c, f, s) for c in Q.CELLS for f in families for s in SHAPES}:
        raise ValueError("a cell, a family or a sentence is missing")
    asked = {c: w.asked for w, _ in rows for c in [Q.cell(w)[0]]}
    out = {}
    for who, places in Q.WHO.items():
        out[who] = {}
        for shape in SHAPES:
            got = np.full((len(Q.CELLS), len(families), v.shape[0]), np.nan)
            for i, c in enumerate(Q.CELLS):
                if set(places) <= set(asked[c]):
                    for j, f in enumerate(families):
                        got[i, j] = v[:, at[c, f, shape]][:, :, list(places)].mean((1, 2))
            out[who][shape] = got
    return out, families


def four(d):
    """One number per family -> all of them, their mean, and a nominal interval."""
    d = np.asarray(d, dtype=float)
    out = {"each family": T.three(d), "mean": round(float(d.mean()), 5)}
    if len(d) - 1 in I.T975:
        half = I.T975[len(d) - 1] * d.std(ddof=1) / len(d) ** 0.5
        out["nominal 95% interval"] = T.three([d.mean() - half, d.mean() + half])
    return out


def square(c):
    """(cell, family, layer) -> (family, layer): how much more being apart costs a late doer than an early one."""
    a, b, c_, d = (c[Q.CELLS.index(x)] for x in "ABCD")
    return (d - c_) - (b - a)


def clues(nested, first):
    """The fixed table, read on the nested shares at layers 8 to 10: {cell: (family, layer)} means."""
    share = {x: float(T.band(nested[i], Q.HIGH).mean()) for i, x in enumerate(Q.CELLS) if x != "G"}
    share["G"], share["D, first person"] = (float(T.band(first[Q.CELLS.index(x)], Q.HIGH).mean()) for x in "GD")
    if not all(np.isfinite(x) for x in share.values()):
        raise ValueError("a cell has no number")
    says = {k: Q.verdict(x) for k, x in share.items()}
    out = {"share right": {k: round(x, 5) for k, x in share.items()}, "verdict": says}
    if says["D"] != "fails":
        return {**out, "D fails again": False, "clues": {}, "what now": "stop: D doesn't fail, so this failure didn't come back on this practice set"}
    got = {k: what for k, (bad, good, what) in Q.CLUES.items() if all(says[x] == "fails" for x in bad) and all(says[x] == "holds" for x in good)}
    return {**out, "D fails again": True, "clues": got, "what now": "D fails again: each clue points to an explanation and proves none"}


def by_layer(t, families):
    return {c: {str(f): T.three(t[i, j]) for j, f in enumerate(families)} for i, c in enumerate(Q.CELLS) if np.isfinite(t[i]).all()}


def numbers(v, rows):
    """Everything about one arm's shares, (layer, sentence, question)."""
    got, families = table(v, rows)
    nested, first = got["all"]["nested"], got["first person"]["nested"]
    main = {name: four(T.band(square(nested), b)) for name, b in (("layers 8 to 10", Q.HIGH), ("layers 4 to 6", Q.LOW))}
    i, j = Q.CELLS.index("G"), Q.CELLS.index("D")
    return {"families": families, "main number, (D - C) - (B - A), nested": main, **clues(nested, first),
            "main number by layer": {str(f): T.three(x) for f, x in zip(families, square(nested))},
            "main number by who is asked": {who: four(T.band(square(got[who]["nested"]), Q.HIGH)) for who in ("outer pair", "inner pair")},
            "main number, side by side": four(T.band(square(got["all"]["side"]), Q.HIGH)),
            "G minus D, first person, nested": {n: four(T.band(first[i] - first[j], b)) for n, b in (("layers 8 to 10", Q.HIGH), ("layers 4 to 6", Q.LOW))},
            "share right by who is asked, shape, cell, family and layer": {who: {s: by_layer(x, families) for s, x in y.items()} for who, y in got.items()}}


def short(n):
    """Beside the readout that counts there are numbers and no clues."""
    return {k: n[k] for k in ("main number, (D - C) - (B - A), nested", "share right", "verdict")}


def without_bert(learned, rows):
    """{control: {shape: {wording: share right}}}. Every set of people and order gives these controls the same sentence."""
    known, got, one = json.loads(learned["text"].tobytes()), {}, {}
    for w, s in rows:
        k = (w.name, s.shape)
        if one.setdefault(k, (w, s)) and F.bare(one[k][1]) != F.bare(s):
            raise ValueError("a control would see the people")
    weight = known["simple"]
    score = lambda s, x, y: sum(weight.get(g, 0.0) for g in F.features(s, x, y))  # noqa: E731
    got["simple"] = {k: np.asarray(F.credit([score(s, x, a) - score(s, x, b) for x, a, b in F.asks(s)])) for k, (_, s) in one.items()}
    ids, q = F.table([s for _, s in one.values()], known["words"])
    nets = []
    for i in sorted({int(k.split("|")[0]) for k in learned if "|" in k}):
        net = F.Small(len(known["words"]) + 2)
        net.load_state_dict({k.split("|")[1]: torch.from_numpy(v) for k, v in learned.items() if k.startswith(f"{i}|")})
        net.eval()
        with torch.no_grad():
            nets.append(F.credit(net(ids, q).numpy()))
    got["strong"] = dict(zip(one, np.mean(nets, 0)))
    return {what: {who: {shape: {w.name: round(float(v[w.name, shape][list(places)].mean()), 5) for (_, sh), (w, _) in one.items()
                                 if sh == shape and set(places) <= set(w.asked)} for shape in SHAPES} for who, places in Q.WHO.items()}
            for what, v in got.items()}


def report(rows, part, scores, trained):
    mean = {(a, which): np.mean([scores[f"{a}, seed {s}"][which] for s in P.SEEDS], 0) for a in P.ARMS for which in ("own", "one")}
    main, out = mean[ARM, "own"], Q.marked()
    full = numbers(main, rows)
    got = {"all families": full}
    keep = [i for i, (w, _) in enumerate(rows) if Q.cell(w)[1] not in out]
    if not out:
        got["without families marked by a reader"] = "no family is marked, so this count is the same"
    elif not keep:
        got["without families marked by a reader"] = "no family is left, so this count can't be made"
    else:
        less = numbers(main[:, keep], [rows[i] for i in keep])
        got["without families marked by a reader"] = less
        got["the two counts"] = "agree" if (less["verdict"], less["clues"]) == (full["verdict"], full["clues"]) else "differ: the result hangs on the wording"
    first = trained[P.fits()[0][0]][1]
    beside = {"each seed": {str(s): short(numbers(scores[f"{ARM}, seed {s}"]["own"], rows)) for s in P.SEEDS},
              "one epoch for all layers": short(numbers(mean[ARM, "one"], rows)),
              "every other arm": {a: {**short(numbers(mean[a, "own"], rows)), "nested, by cell, family and layer": by_layer(*flat(mean[a, "own"], rows))}
                                  for a in P.ARMS if a != ARM},
              "no projection": short(numbers(T.raw(part, T.Scale(first["mean"], first["sd"])), rows))}
    beside["every other arm"]["role"]["note"] = "a role is not balanced against place, so this describes and is no control"
    return {**got, "beside": beside, "without BERT": without_bert(trained[T.SURFACE][1], rows)}


def flat(v, rows):
    got, families = table(v, rows)
    nested = got["all"]["nested"].copy()
    nested[Q.CELLS.index("G")] = got["first person"]["nested"][Q.CELLS.index("G")]
    return nested, families


# --- made-up states -------------------------------------------------------------------

WORLDS = {"late and apart": "DEFG", "late": "CDEFG", "apart": "BDEFG", "the one who": "DG", "all hold": ""}


def made_up(rows, world):
    """The made-up states of the shapes test. In the nested shape of the cells that a world names, nobody shares a mark with
    the partner, so the readout can only guess there. Everywhere else the partner shares one. They say nothing about BERT."""
    lost = [s.shape == "nested" and w.name[0] in WORLDS[world] for w, s in rows]
    return T.made_up([replace(s, kind="question" if x else "relative active") for x, (_, s) in zip(lost, rows)], "nowhere")


# --- the run --------------------------------------------------------------------------


def gate():
    """What late_gate.json says, or None while it is shut."""
    entry = json.loads(GATE.read_bytes())["one"]
    if entry is not None and (set(entry) != {"approved", "reviewed", "commit"} or not all(isinstance(v, str) and v for v in entry.values())):
        raise SystemExit("no run: late_gate.json is wrong")
    return entry


def places():
    return {"receipt": REAL / "receipt.json", "began": REAL / "bert_began_to_read.json", "states": REAL / "states.npy", "work": REAL / "work",
            "out": REAL / "late_one_v1.json", "outcome": REAL / "outcome.json"}


def open_folder(a):
    """Gate, the reviewed code with nothing but the gate changed since, a run that BERT hasn't begun, and a free machine."""
    if REAL.exists() and any(REAL.iterdir()):
        raise SystemExit(f"no run: {REAL} is there already. This run is done at most once")
    entry = gate()
    if entry is None:
        raise SystemExit("no run: it waits for John's yes")
    R.commit(False)
    changed = T.git("diff", "--name-only", entry["commit"], "HEAD")
    if T.git("merge-base", "--is-ancestor", entry["commit"], "HEAD") is None or changed is None \
            or changed.split() != [f"examples/late_doer/{GATE.name}"]:
        raise SystemExit("no run: this is not the reviewed code with its gate opened and nothing else")
    a.machine = R.before_start(REAL, True)
    at = places()
    a.receipt, a.states, a.work, a.out = (str(at[k]) for k in ("receipt", "states", "work", "out"))
    a.source, a.developed = str(T.places("develop")["work"]), str(Q.DEVELOPED)
    at["work"].mkdir(parents=True)


def development(a, play, now):
    """The development report and its readouts: the same model, settings, libraries and threads as now, every file of its
    code as it was, and the numbers of its own controls when they are asked again."""
    then = json.loads(Path(a.developed).read_bytes())["receipt"]
    root = HERE.parent
    code = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() if (root / f).is_file() else None for f in then["code_sha256"]}
    was, sha = T.development(a.developed, play, {**now, "code_sha256": code, "plan_sha256": P.PLAN_SHA}, P.check())
    if not play and sha != Q.DEVELOPED_SHA:
        raise ValueError("this is not the development report of the plan")
    trained = T.trained_before(a.source, was)
    if T.text_only(trained[T.SURFACE][1], "develop") != was["without BERT"]:
        raise ValueError("the controls without BERT don't give the development report's numbers again")
    return trained, sha, was["roster"]


def run(a, play, say):
    here, plan = R.commit(play), Q.check()
    planned, rows = plan["list one"], Q.rows()
    machine = R.before_start(a.work, False) if play else a.machine
    R.GUARD("the model")
    model, tok, who = (None, None, {"model": "made-up states", "world": "high"}) if a.made_up else \
        R.random_model(a.full_size) if play else R.real_model()
    seqs, at = Q.inputs(rows, None if tok is None else lambda text: tok(text, add_special_tokens=False)["input_ids"])
    let_in(seqs, at, planned)
    now = json.loads(json.dumps({
        "format": "late_doer_receipt/1", "commit": here, "model": who, "plan_sha256": Q.PLAN_SHA, "inputs_sha256": planned["inputs_sha256"],
        "settings": {"lr": P.LR, "limit": (play and a.limit) or P.LIMIT, "patience": P.PATIENCE}, "threads": torch.get_num_threads(), "bounds": T.BOUNDS,
        "gate": {} if play else gate(), "places": {} if play else {k: str(v) for k, v in places().items()}, "code_sha256": R.code(),
        "libraries": R.Pr.libraries()}))
    trained, now["development_sha256"], now["development_roster"] = development(a, play, now)   # before a receipt and before BERT
    receipt_at = Path(a.receipt or Path(a.work) / "receipt.json")
    R.Pr.write_receipt(receipt_at, now)
    receipt = R.Pr.check_receipt(receipt_at, now)
    if a.made_up:
        H, worst = made_up(rows, a.world), 0.0
    else:
        if not play:
            R.write_new(places()["began"], {"receipt_sha256": receipt, "inputs_sha256": planned["inputs_sha256"]})
        H, worst = read(model, seqs, at, planned)
    del model
    if a.states:
        R.save_states(a.states, H, {"receipt_sha256": receipt, "layer0_max_relative_deviation": worst})
        H, _ = R.load_states(a.states, receipt)
    looked = T.check_states(H, seqs, at, who.get("hidden", H.shape[-1]))
    say(f"{len(rows)} sentences, states {H.shape}, {R.GUARD.used()}")
    h_sha = R.digest(H)
    part = T.Rows([s for _, s in rows], H, Q.PART)
    if len(part.at) != len(rows):
        raise ValueError("a sentence is missing")
    scores = T.score(part, Q.PART, a.work, P.sha([receipt, h_sha]), trained)
    R.GUARD("the report")
    got = report(rows, part, scores, trained)
    R.write_new(a.out, {"format": "late_doer_part_one/1", "rehearsal": play, **({"world": a.world} if a.made_up else {}), "rules": plan["rules"],
                        "receipt": now, "receipt_sha256": receipt, "H_sha256": h_sha, "machine": machine, "used": R.GUARD.used(),
                        "states": dict(looked, layer0_max_relative_deviation=worst), "commands": (Path(a.work) / "commands.txt").read_text().splitlines(), **got})
    full = got["all families"]
    say(json.dumps({**short(full), "clues": full["clues"], "what now": full["what now"], "used": R.GUARD.used()}, indent=1))


def options(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", action="store_true", help="the real BERT, once, in the fixed places. Takes no other option")
    ap.add_argument("--made-up", action="store_true", help="rehearse on made-up states with known answers")
    ap.add_argument("--world", choices=tuple(WORLDS), default="late and apart", help="in which cells the made-up states hide the partner")
    ap.add_argument("--tiny", action="store_true", help="rehearse with a random tiny BERT")
    ap.add_argument("--full-size", action="store_true", help="rehearse with random weights at BERT's real size")
    ap.add_argument("--work", help="rehearsal: a new folder for the receipt and the scores")
    ap.add_argument("--from", dest="source", help="rehearsal: the work folder of a rehearsal of shape_run.py develop")
    ap.add_argument("--developed", help="rehearsal: and its report")
    ap.add_argument("--limit", type=int, help="rehearsal: the --limit which that one had")
    ap.add_argument("--out", help="rehearsal: the report, a new file")
    a = ap.parse_args(argv)
    a.receipt = a.states = None
    if a.real + a.made_up + a.tiny + a.full_size != 1:
        ap.error("one of --real, --made-up, --tiny and --full-size")
    given = (a.work, a.source, a.developed, a.out)
    if a.real:
        if any(given) or a.limit or a.world != "late and apart":
            ap.error("the real run has its own fixed places and settings")
        return a, False
    if not all(given):
        ap.error("needs --work, --from, --developed and --out")
    if Path(a.out).exists() or Path(a.work).exists() and any(Path(a.work).iterdir()):
        ap.error("the work folder and the report must be new")
    return a, True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    a, play = options(argv)
    torch.set_num_threads(T.BOUNDS["threads"])
    R.GUARD = R.Guard(on=not play, bounds=T.BOUNDS)
    if not play:
        try:
            open_folder(a)
        except R.Stopped as e:                                                               # a busy machine uses nothing up
            print(f"not started: {e}", file=sys.stderr, flush=True)
            return 3
    Path(a.work).mkdir(parents=True, exist_ok=True)
    (Path(a.work) / "commands.txt").write_text(" ".join(["late_run.py", *argv]) + (f" at {T.git('rev-parse', 'HEAD')}" if not play else "") + "\n")
    end = Path(a.work) / "outcome.json" if play else places()["outcome"]

    def stop(*_):
        raise R.Stopped("the run was told to stop")

    def close(how, **more):
        file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest() if p and Path(p).exists() else None  # noqa: E731
        began = not play and places()["began"]
        R.write_new(end, {"format": "late_doer_outcome/1", "rehearsal": play, "ended": how, "where": R.GUARD.where, "used": R.GUARD.used(),
                          "bert began to read": file(began), "receipt": file(a.receipt or Path(a.work) / "receipt.json"), "report": file(a.out),
                          "scored": sorted(p.name for p in Path(a.work).glob("*.score.npz")), **more})
    if not play:
        signal.signal(signal.SIGTERM, stop)
    try:
        run(a, play, lambda s: print(s, flush=True))
    except BaseException as e:
        close("stopped", why=f"{type(e).__name__}: {e}")
        if isinstance(e, R.Stopped):
            print(f"stopped: {e}", file=sys.stderr, flush=True)
            return 3
        raise
    close("finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
