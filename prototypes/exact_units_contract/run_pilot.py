#!/usr/bin/env python3
"""Replay exact arithmetic pilot and six known broken copies; no corpus input."""
import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations, product
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
# Independent oracle definitions in canonical SI units: textual, exact
# factors and independently typed converted-value anchors below.
FACTORS = {"m": ("length", F(1)), "cm": ("length", F("0.01")),
           "ft": ("length", F("0.3048")), "km": ("length", F(1000)),
           "m_s": ("speed", F(1)), "km_h": ("speed", F(1000, 3600))}
OPS = {"lt": lambda x, t: x < t, "le": lambda x, t: x <= t,
       "gt": lambda x, t: x > t, "ge": lambda x, t: x >= t}
EPS = F(1, 1_000_000_000)


def q(x):
    x = F(x)
    return f"q({x.numerator},{x.denominator})"


@dataclass(frozen=True)
class Interval:
    lo: F
    lc: str
    hi: F
    hc: str
    unit: str

    def term(self):
        return f"interval({q(self.lo)},{self.lc},{q(self.hi)},{self.hc},{self.unit})"


def point(x, unit):
    return Interval(F(x), "closed", F(x), "closed", unit)


def oracle(intervals, op, threshold, target_unit):
    """Partition the interval by threshold, not production endpoint tests.

    An exact threshold comparison is constant between consecutive cut
    points. Check each nonempty segment's midpoint, and included cut points.
    There is at least one sample for a valid nonempty interval.
    """
    dim, target_scale = FACTORS[target_unit]
    t = F(threshold) * target_scale
    positive = negative = False
    for i in intervals:
        other_dim, scale = FACTORS[i.unit]
        if other_dim != dim:
            return "error(matching_dimension)"
        lo, hi = F(i.lo) * scale, F(i.hi) * scale
        if lo > hi or (lo == hi and (i.lc != "closed" or i.hc != "closed")):
            return "error(nonempty_interval)"
        # Include all cut points inside [lo,hi] and one midpoint per cell.
        cuts = sorted({lo, hi} | ({t} if lo <= t <= hi else set()))
        candidates = set(cuts) | {(a + b) / 2 for a, b in zip(cuts, cuts[1:])}
        inside = [x for x in candidates
                  if (x > lo or i.lc == "closed") and (x < hi or i.hc == "closed")]
        if not inside:
            raise RuntimeError("nonempty interval has no representative")
        truth = [OPS[op](x, t) for x in inside]
        positive |= all(truth)
        negative |= not any(truth)
    return f"signs({int(positive)},{int(negative)})"


def build_cases():
    # (name, data terms, query term, expected canonical answer)
    rows = []

    def add(name, obs, op, t, unit, expected=None):
        computed = oracle(obs, op, t, unit)
        if expected is not None and computed != expected:
            raise RuntimeError(f"independent anchor mismatch: {name}")
        rows.append((name, "[" + ",".join(i.term() for i in obs) + "]",
                     f"query({op},{q(t)},{unit})", computed))

    def raw(name, obs, query, answer):
        rows.append((name, obs, query, answer))

    # Exact independent values, strict/inclusive and below/equal/above.
    anchors = [("speed", point(36, "km_h"), F(10), "m_s"),
               ("foot", point(3, "ft"), F("0.9144"), "m"),
               ("cm", point(35, "cm"), F("0.35"), "m")]
    for tag, i, expected, u in anchors:
        for delta_name, delta in [("below", -EPS), ("equal", F(0)), ("above", EPS)]:
            for op in OPS:
                p = OPS[op](expected, expected + delta)
                add(f"{tag}-{delta_name}-{op}", [i], op, expected + delta, u,
                    f"signs({int(p)},{int(not p)})")
    # Query conversion is an independent path; invert the same physical
    # anchor in the other direction, including boundary neighbors.
    for tag, original, expected, u in anchors:
        for delta_name, delta in [("below", -EPS), ("equal", F(0)), ("above", EPS)]:
            for op in OPS:
                p = OPS[op](original.lo, original.lo + delta)
                add(f"inverse-{tag}-{delta_name}-{op}", [point(expected,u)],
                    op, original.lo + delta, original.unit,
                    f"signs({int(p)},{int(not p)})")

    # All four endpoint conventions, both endpoints and threshold neighbors.
    # Negative and zero values are valid arithmetic premises (no physical
    # sign constraint is introduced by this small declared-unit model).
    for u, (dim, scale) in FACTORS.items():
        target = "m_s" if dim == "speed" else "m"
        for lo, hi in [(F(-2), F(0)), (F(0), F(1)), (F(35), F(36)),
                       (F(1,3), F(2,3)), (F(3), F(3))]:
            for lc, hc in product(("open", "closed"), repeat=2):
                iv = Interval(lo, lc, hi, hc, u)
                for side, boundary in [("lo", lo), ("hi", hi)]:
                    for delta_name, delta in [("below", -EPS), ("equal", F(0)), ("above", EPS)]:
                        for op in OPS:
                            add(f"grid:{u}:{lo}:{hi}:{lc}:{hc}:{side}:{delta_name}:{op}",
                                [iv], op, boundary * scale + delta, target)
    # Mixed unit and conflict/absence checks; every permutation and duplicate
    # is sent through the real aggregation entry point.
    a, b, c = point(36, "km_h"), point(11, "m_s"), Interval(F(9),"open",F(11),"open","m_s")
    for op in OPS:
        for order in permutations([a,b,c]):
            add(f"permutation:{op}:{order}", list(order), op, F(10), "m_s")
            add(f"duplicate:{op}:{order}", list(order)+[order[0]], op, F(10), "m_s")
        add(f"empty:{op}", [], op, F(10), "m_s", "signs(0,0)")
    # No implicit hard assumption: valid straddling interval is silent,
    # while malformed input is refused (and never treated as silence).
    add("closed-boundary-unknown", [Interval(F(35),"closed",F(36),"open","cm")],
        "gt", F("0.35"), "m", "signs(0,0)")
    add("open-boundary-support", [Interval(F(35),"open",F(36),"closed","cm")],
        "gt", F("0.35"), "m", "signs(1,0)")
    add("wrong-dimension", [point(3, "ft")], "gt", F(1), "m_s",
        "error(matching_dimension)")
    add("empty-reversed", [Interval(F(2),"closed",F(1),"closed","m")],
        "gt", F(0), "m", "error(nonempty_interval)")
    add("empty-open-point", [Interval(F(1),"closed",F(1),"open","m")],
        "le", F(1), "m", "error(nonempty_interval)")
    # Invalid row after both valid signs (and its reverse order).
    for order in ([point(1,"m"), point(3,"m"),point(1,"m_s")],
                  [point(1,"m_s"),point(3,"m"),point(1,"m")]):
        add(f"invalid-even-after-conflict:{order}", order, "gt", F(2), "m",
            "error(matching_dimension)")
    raw("bad-denominator", "[interval(q(1,0),closed,q(2,1),closed,m)]",
        "query(gt,q(0,1),m)", "error(exact_fraction)")
    raw("negative-denominator", "[]", "query(gt,q(1,-1),m)", "error(exact_fraction)")
    raw("float-input", "[]", "query(gt,q(0.35,1),m)", "error(exact_fraction)")
    raw("unknown-unit", "[]", "query(gt,q(1,1),unknown)", "error(exact_unit)")
    raw("unknown-operator", "[]", "query(eq,q(1,1),m)", "error(comparison_operator)")
    raw("bad-end", "[interval(q(1,1),maybe,q(2,1),closed,m)]",
        "query(gt,q(0,1),m)", "error(interval_endpoint)")
    raw("bad-observation", "[not_an_interval]", "query(gt,q(0,1),m)", "error(exact_interval)")
    raw("bad-list", "not_a_list", "query(gt,q(0,1),m)", "error(type(list))")
    raw("bad-query", "[]", "not_a_query", "error(exact_query)")
    return rows


MUTANTS = {
    "rounded_speed": (
        "Value is X * (SN rdiv SD).",
        "( Unit == km_h -> Value is X * 0.2777778 ; Value is X * (SN rdiv SD) ).",
        "speed-equal-gt"),
    "decimal_drift": (
        "Value is X * (SN rdiv SD).",
        "( Unit == cm -> Value is X * 0.01 ; Value is X * (SN rdiv SD) ).",
        "cm-equal-gt"),
    "wrong_dimension": (
        "require((Dim == LD, Dim == HD), matching_dimension, Obs),",
        "true,",
        "wrong-dimension"),
    "empty_interval": (
        "require(valid_interval(Lo,LC,Hi,HC), nonempty_interval, Obs),",
        "true,",
        "empty-reversed"),
    "always_silent": (
        "Result = Computed.",
        "Result = signs(0,0).",
        "speed-equal-gt"),
    "last_wins": (
        "P1 is max(P,P0), N1 is max(N,N0).",
        "P1 = P, N1 = N.",
        "permutation:gt:")
}


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def execute(argv, out, name, stdin=None):
    p = subprocess.run(argv, input=stdin, capture_output=True, timeout=120)
    (out / (name + ".stdout")).write_bytes(p.stdout)
    (out / (name + ".stderr")).write_bytes(p.stderr)
    return p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--swipl", default="swipl")
    p.add_argument("--lean", default="lean")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(exist_ok=False)
    sources = ["exact_units.pl", "run_cases.pl", "ExactUnits.lean", "run_pilot.py"]
    for name in sources:
        (out/name).write_bytes((HERE/name).read_bytes())
    rows = build_cases()
    # Every row is independently identified; expected outputs are literal,
    # checked exactly in input order, with no skipped or duplicated results.
    inputs = "".join(f"case({i},{obs},{query}).\n" for i, (_,obs,query,_) in enumerate(rows)).encode()
    (out / "cases.pl").write_bytes(inputs)
    (out / "oracle.json").write_text(json.dumps(rows, indent=2) + "\n")
    expected = [f"result({i},{row[3]})" for i,row in enumerate(rows)]
    results = {}
    src=(out/"exact_units.pl").read_text()
    for name in ["exact", *MUTANTS]:
        engine = out/"exact_units.pl"
        witness = None
        if name != "exact":
            old,new,witness = MUTANTS[name]
            if src.count(old) != 1:
                raise RuntimeError(f"mutation failed: {name}")
            engine = out/(name+".pl")
            engine.write_text(src.replace(old,new))
        run = execute([a.swipl,"-q","-f","none","-F","none","-s",str(engine),
                       "-s",str(out/"run_cases.pl"),"-g","run_exact_unit_cases:run_cases","-t","halt"],out,name,inputs)
        got = run.stdout.decode().splitlines()
        if run.returncode != 0 or len(got) != len(rows):
            raise RuntimeError(f"failed execution or incomplete rows: {name}")
        if any(not line.startswith(f"result({i},") for i,line in enumerate(got)):
            raise RuntimeError(f"missing or reordered rows: {name}")
        mismatches = [{"row": i, "name": rows[i][0], "expected": wanted, "actual": actual}
                      for i,(wanted,actual) in enumerate(zip(expected,got)) if wanted != actual]
        if name == "exact":
            if mismatches or run.stderr:
                raise RuntimeError(f"exact model mismatch: {mismatches[:3]}")
        elif not mismatches or not any(x["name"].startswith(witness) for x in mismatches):
            raise RuntimeError(f"mutant passed or designated witness not detected: {name}")
        results[name] = {"exit": run.returncode, "rows":len(got),"mismatches":len(mismatches),
                         "witness": (next(x for x in mismatches if x["name"].startswith(witness))
                                     if witness else None)}
    direct = execute([a.swipl,"-q","-f","none","-F","none",
                      "-s",str(out/"exact_units.pl"),"-s",str(out/"run_cases.pl"),
                      "-g","run_exact_unit_cases:entry_controls","-t","halt"],out,"entry_controls")
    if direct.returncode != 0 or direct.stderr or direct.stdout != b"entry_controls_ok\n":
        raise RuntimeError("direct entry controls failed")
    proof = execute([a.lean,str(out/"ExactUnits.lean")],out,"lean")
    axiom_lines = proof.stdout.decode().splitlines()
    expected_axioms = {}
    for theorem in ("lt_scale_iff","le_scale_iff","compare_scale_iff","eq_scale_iff",
                    "valid_scale_iff","contains_scale_iff","supports_scale_iff","refutes_scale_iff",
                    "applicable_scale_iff","positive_scale_iff","negative_scale_iff"):
        expected_axioms[theorem] = "depends on axioms: [propext, Quot.sound]"
    for theorem in ("invalid_no_sign","aggregate_membership_iff","applicability_membership_iff"):
        expected_axioms[theorem] = "does not depend on any axioms"
    for theorem in ("speed_exact","foot_exact","centimetre_exact","rounded_speed_wrong"):
        expected_axioms[theorem] = "depends on axioms: [propext]"
    if (proof.returncode != 0 or proof.stderr or sorted(axiom_lines) !=
        sorted(f"'ExactUnits.{t}' {x}" for t,x in expected_axioms.items())):
        raise RuntimeError("Lean theorem suite or axiom scope failed")
    false_source = (out/"ExactUnits.lean").read_text() + """
-- Intentionally false equality, independently rejected by Lean.
theorem false_speed : ExactUnits.eqv
  (ExactUnits.scale ⟨2777778,10000000,by decide,by decide⟩ ⟨36,1,by decide⟩)
  ⟨10,1,by decide⟩ := by unfold ExactUnits.eqv; decide
"""
    bad = out/"false_speed.lean"
    bad.write_text(false_source)
    bad_result = execute([a.lean,str(bad)],out,"lean_false_speed")
    if (bad_result.returncode != 1 or b"tactic 'decide' proved that the proposition"
        not in bad_result.stdout + bad_result.stderr):
        raise RuntimeError("wrong Lean contract not rejected as the expected false proposition")
    for name, cmd in [("swipl_version",[a.swipl,"--version"]),("lean_version",[a.lean,"--version"])]:
        if execute(cmd,out,name).returncode != 0:
            raise RuntimeError("version probe failed")
    receipt = {"cases":len(rows),"runtime":results,"lean_exit":proof.returncode,
               "lean_axiom_lines":axiom_lines,"false_lean_exit":bad_result.returncode,
               "entry_controls_exit":direct.returncode,
               "files":{f.name:hash_file(f) for f in sorted(out.iterdir()) if f.is_file()}}
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({k:v for k,v in receipt.items() if k!="files"},indent=2))


if __name__ == "__main__":
    main()
