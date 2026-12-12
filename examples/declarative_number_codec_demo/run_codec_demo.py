#!/usr/bin/env python3
"""Number codec demo: the generated codec, checked against SWI-Prolog.

First slice of docs/proposals/DECLARATIVE_NUMBER_REPRESENTATION_PROPOSAL.md
(#4456). codec_spec.pl declares tree distance on grid(0, 999) as residue
phases, moduli 7, 11 and 13 plus check modulus 17, overflow(trap).
codec_main.pl generates codec.py from that declaration and writes SWI's
results for every check to reference.json. This script loads the
generated codec and runs the checks of the proposal's section 5:

  1. resolution: the generated constants are SWI's resolved layout;
  2. round trip in SWI: decode(encode(x)) = value(x) on the whole grid;
  3. the generated encode table equals SWI's encode values, and matches
     an independent float64 cos/sin to 4e-16;
  4. round trip of the generated decoder on the float32 table;
  5. all 44,000 single-residue substitutions are refused, in both;
  6. 0 with its mod-13 and mod-17 residues replaced by 77's decodes to
     value(77), in both;
  7. every refusal case gives the same reason in both;
  8. -1 and 1000 are rejected at encode time, in both;
  9. tree distance on the seeded #4452 forest: every distance is in the
     grid and round-trips; with one residue corrupted, the code is
     refused and the exact distance, recomputed here from the parent
     array, is used instead. SWI's decoded teacher distances agree.

plus the stable-norm regression: components as large as 1.5e308 decode
without overflow, the same way in both.

Usage: python3 run_codec_demo.py [--seed N] [--workdir DIR] [--json OUT]
Needs swipl and numpy. Exit status 1 if any check fails.
"""

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = HERE / "codec_main.pl"


def generate(seed, work):
    proc = subprocess.run(["swipl", str(MAIN), "generate", str(seed), str(work)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("swipl failed: %s" % (proc.stderr or proc.stdout))
    spec = importlib.util.spec_from_file_location("dnc_codec", Path(work) / "codec.py")
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    ref = json.loads((Path(work) / "reference.json").read_text())
    return codec, ref


def text(result):
    kind, val = result
    return "value(%d)" % val if kind == "value" else "refused(%s)" % val


def level_pair(p, r):
    a = 2 * math.pi * r / p
    return (math.cos(a), math.sin(a))


def refusal_inputs(codec):
    """The refusal cases of codec_main.pl's refusal_case/3, by name."""
    five = list(codec.encode(5))
    half = 2 * math.pi * 0.5 / 7
    return {
        "empty": [],
        "three_pairs": five[1:],
        "five_pairs": five + [(1.0, 0.0)],
        "nan_component": [(float("nan"), 0.0)] + five[1:],
        "zero_pair": [(0.0, 0.0)] + five[1:],
        "half_bin_tie": [(math.cos(half), math.sin(half))] + five[1:],
        "huge_finite": [(1.0e308, 1.0e308)] + five[1:],
        "huge_finite_scaled": [(five[0][0] * 1.5e308, five[0][1] * 1.5e308)] + five[1:],
    }


def tree_dist(parents, a, b):
    """Exact distance between folders a and b (1-based), recomputed from
    the parent array; roots have parent 0, under a virtual super-root."""
    def path(v):
        out = []
        while v != 0:
            out.append(v)
            v = parents[v - 1]
        return out + [0]
    pa, pb = path(a), path(b)
    common = len(set(pa) & set(pb))
    return (len(pa) - common) + (len(pb) - common)


def corrupt(code):
    """Move the mod-7 pair forward by one level (as codec_main.pl does)."""
    c, s = code[0]
    a = math.atan2(s, c) + 2 * math.pi / 7
    return [(math.cos(a), math.sin(a))] + list(code[1:])


def run(seed, work):
    codec, ref = generate(seed, work)
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    lay = ref["layout"]
    check("1 resolution",
          list(codec.MODULI) == lay["moduli"] and list(codec.CHECK_MODULI) == lay["check_moduli"]
          and (codec.LO, codec.HI) == (lay["lo"], lay["hi"]),
          "moduli %s, check moduli %s, grid %d..%d"
          % (list(codec.MODULI), list(codec.CHECK_MODULI), codec.LO, codec.HI))

    check("2 round trip, SWI", ref["round_trip"] is True, "all %d values" % (codec.HI - codec.LO + 1))

    table = np.array(codec.TABLE, dtype=np.float64)
    swi = np.array(ref["encode_table"], dtype=np.float64)
    v = np.arange(codec.LO, codec.HI + 1, dtype=np.float64)[:, None] - codec.LO
    ang = 2 * np.pi * v / np.array(codec.PERIODS, dtype=np.float64)[None, :]
    indep = np.stack([np.cos(ang), np.sin(ang)], -1)
    exact = bool((table == swi).all())
    err = float(np.abs(table - indep).max())
    check("3 table vs. SWI", exact and err <= 4e-16,
          "equal to SWI's values: %s; max |table - numpy cos/sin| = %.1e" % (exact, err))

    t32 = table.astype(np.float32)
    bad = [x for x in range(codec.LO, codec.HI + 1)
           if codec.decode([tuple(map(float, p)) for p in t32[x - codec.LO]]) != ("value", x)]
    check("4 round trip, generated, float32", not bad, "%d failures" % len(bad))

    total = refused = 0
    for x in range(codec.LO, codec.HI + 1):
        code = list(codec.encode(x))
        for i, p in enumerate(codec.PERIODS):
            for r in range(p):
                if r == (x - codec.LO) % p:
                    continue
                total += 1
                bad_code = code[:i] + [level_pair(p, r)] + code[i + 1:]
                refused += codec.decode(bad_code)[0] == "refused"
    sub = ref["substitutions"]
    check("5 single substitutions",
          total == refused == sub["total"] == sub["refused"] == 44000,
          "generated %d of %d refused; SWI %d of %d (%s)"
          % (refused, total, sub["refused"], sub["total"], sub["reasons"]))

    zero = list(codec.encode(0))
    two = zero[:2] + [level_pair(13, 77 % 13), level_pair(17, 77 % 17)]
    got = text(codec.decode(two))
    check("6 two-error counterexample", got == ref["counterexample"]["result"] == "value(77)",
          "generated %s, SWI %s" % (got, ref["counterexample"]["result"]))

    inputs = refusal_inputs(codec)
    diffs = []
    for case in ref["refusals"]:
        if case["case"].startswith("huge"):
            continue
        got = text(codec.decode(inputs[case["case"]]))
        if got != case["result"] or not got.startswith("refused("):
            diffs.append((case["case"], got, case["result"]))
    check("7 refusals", not diffs,
          "; ".join("%s: %s" % (c["case"], c["result"])
                    for c in ref["refusals"] if not c["case"].startswith("huge"))
          if not diffs else "differ: %r" % diffs)

    over = []
    for case in ref["overflow"]:
        try:
            codec.encode(case["x"])
            over.append((case["x"], "encoded"))
        except ValueError:
            pass
    check("8 overflow", not over and all(c["result"].startswith("domain_error(in_grid") for c in ref["overflow"]),
          "generated rejects -1 and 1000; SWI: %s" % [c["result"] for c in ref["overflow"]])

    parents = ref["parents"]
    problems = []
    for row in ref["tree"]:
        d = tree_dist(parents, row["candidate"], row["home"])
        code = list(codec.encode(d))
        clean = codec.decode(code)
        bad_res = codec.decode(corrupt(code))
        from_code = d if bad_res[0] != "value" else bad_res[1]
        ok = (d == row["dist"] and clean == ("value", d) and bad_res[0] == "refused"
              and text(bad_res) == row["corrupted_decode"] and from_code == d
              and row["clean"] == row["corrupted"] == d)
        if not ok:
            problems.append(row)
    check("9 tree distance", not problems,
          "%d (home, candidate) pairs, distances %d..%d; all corrupted codes refused"
          % (len(ref["tree"]), min(r["dist"] for r in ref["tree"]), max(r["dist"] for r in ref["tree"]))
          if not problems else "%d mismatches, first %r" % (len(problems), problems[0]))

    huge = []
    for case in ref["refusals"]:
        if case["case"].startswith("huge"):
            got = text(codec.decode(inputs[case["case"]]))
            huge.append((case["case"], got, case["result"]))
    check("stable norm", all(g == s for _, g, s in huge),
          "; ".join("%s: %s" % (n, s) for n, _, s in huge))

    return {"seed": seed, "checks": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workdir")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.workdir:
        summary = run(a.seed, a.workdir)
    else:
        with tempfile.TemporaryDirectory() as work:
            summary = run(a.seed, work)
    for c in summary["checks"]:
        print("%-4s %-34s %s" % ("ok" if c["ok"] else "FAIL", c["name"], c["detail"]))
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=2))
    sys.exit(0 if all(c["ok"] for c in summary["checks"]) else 1)


if __name__ == "__main__":
    main()
