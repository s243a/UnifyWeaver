#!/usr/bin/env python3
"""The route setting of array_routes.pl: direct, circuit, fallback.

For a small spec that needs both routes (route_demo_spec.pl) and for the model
spec: what each route can do with each predicate and which route it took under
each setting; then every route that applies is run and compared.

  direct   the generated function on JAX and on PyTorch against NumPy
  circuit  ordinary Prolog resolution, the Prolog circuit evaluator, the NumPy
           and JAX circuit evaluators (answer read back in Python), and PyTorch

    python check_routes.py [--out results.json] [--skip-prolog-circuit]
The Prolog circuit evaluator takes tens of seconds a predicate.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SETTINGS = ("direct", "fallback", "circuit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--skip-prolog-circuit", action="store_true")
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    import torch
    torch.set_default_dtype(torch.float64)
    import array_runtime as ar

    tmp = tempfile.mkdtemp()
    ok, out = True, dict(specs={}, checks=[])

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        out["checks"].append(dict(check=name, passed=bool(passed), detail=detail))
        print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))

    def generate(spec, setting, slow=False, strict=False):
        base = os.path.join(tmp, f"{os.path.basename(spec)[:-3]}_{setting}")
        cmd = ["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_routes.pl"), "--",
               f"--route={setting}", f"--report={base}.json", f"--circuits={base}.circuits.json"]
        cmd += [] if strict else ["--allow-unrouted"]
        cmd += ["--prolog-answers"] if slow else []
        r = subprocess.run(cmd + [spec], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        report = json.load(open(base + ".json")) if os.path.exists(base + ".json") else None
        circuits = json.load(open(base + ".circuits.json")) if os.path.exists(base + ".circuits.json") else {}
        return r, report, circuits

    def load(source, name):
        path = os.path.join(tmp, name + ".py")
        open(path, "w").write(source)
        s = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return m

    plain = lambda spec: subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_gen.pl"),
                                         "--", spec], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    functions = lambda src: {b.split("(")[0]: b for b in src.split("\n\n\ndef ")[1:]}

    for spec_name in ("route_demo_spec.pl", "model_spec.pl"):
        spec = os.path.join(HERE, spec_name)
        runs = {s: generate(spec, s, slow=(s == "fallback" and not a.skip_prolog_circuit)) for s in SETTINGS}
        rows = {s: {p["name"]: p for p in runs[s][1]["predicates"]} for s in SETTINGS}
        names = list(rows["direct"])
        table = [dict(name=n, kind=rows["direct"][n]["kind"], direct=rows["direct"][n]["direct"],
                      direct_reason=rows["direct"][n]["direct_reason"], circuit=rows["direct"][n]["circuit"],
                      circuit_reason=rows["direct"][n]["circuit_reason"],
                      **{f"route_{s}": rows[s][n]["route"] for s in SETTINGS}) for n in names]
        out["specs"][spec_name] = table
        code = [t for t in table if t["kind"] != "declaration"]
        count = lambda f: sum(1 for t in code if f(t))
        summary = dict(predicates=len(code),
                       direct_only=count(lambda t: t["direct"] == "yes" and t["circuit"] != "yes"),
                       circuit_only=count(lambda t: t["direct"] != "yes" and t["circuit"] == "yes"),
                       both=count(lambda t: t["direct"] == "yes" and t["circuit"] == "yes"),
                       neither=count(lambda t: t["direct"] != "yes" and t["circuit"] != "yes"),
                       declarations=len(table) - len(code),
                       declarations_circuit_could_express=sorted(
                           t["name"] for t in table if t["kind"] == "declaration" and t["circuit"] == "yes"))
        out["specs"][spec_name + " summary"] = summary
        print(f"\n== {spec_name}: {summary}")
        print("| Predicate | Kind | Direct | Circuit IR | direct | fallback | circuit |\n| --- | --- | --- | --- | --- | --- | --- |")
        shown = table if len(table) <= 20 else [t for t in table if t["kind"] != "rule" or t["direct"] != "yes"]
        for t in shown:
            d = "yes" if t["direct"] == "yes" else "data" if t["direct"] == "data" else "no: " + t["direct_reason"]
            c = "yes" if t["circuit"] == "yes" else "no: " + t["circuit_reason"]
            print(f"| {t['name']} | {t['kind']} | {d} | {c} | {t['route_direct']} | {t['route_fallback']} | "
                  f"{t['route_circuit']} |")
        if len(shown) < len(table):
            print(f"| ({len(table) - len(shown)} more rules) | rule | yes | no | direct | direct | none |")

        # ---- the setting itself ----
        p = plain(spec)
        r_direct = runs["direct"][0]
        if p.returncode == 0:
            check(f"{spec_name}: setting direct writes exactly what array_gen.pl writes", r_direct.stdout == p.stdout)
        else:
            strict = generate(spec, "direct", strict=True)[0]
            check(f"{spec_name}: setting direct refuses the spec, as array_gen.pl does",
                  strict.returncode != 0 and strict.stdout == "")
        fb = runs["fallback"][0].stdout
        taken_direct = [t["name"] for t in table if t["route_fallback"] == "direct"]
        if p.returncode == 0:
            pf, ff = functions(p.stdout), functions(fb)
            same = all(pf[n].rstrip() == ff[n].split("\n\n\n#")[0].rstrip() for n in taken_direct)
            check(f"{spec_name}: under fallback, the {len(taken_direct)} directly lowered functions are the same text",
                  same and fb.startswith(p.stdout))
        unrouted = [t["name"] for t in table if t["route_fallback"] == "none"]
        strict = generate(spec, "fallback", strict=True)[0]
        check(f"{spec_name}: fallback without --allow-unrouted " +
              ("refuses, naming what has no route" if unrouted else "succeeds: every predicate has a route"),
              (strict.returncode != 0 and all(n in strict.stderr for n in unrouted)) if unrouted
              else strict.returncode == 0, ", ".join(unrouted))

        # ---- run each route that applies ----
        module = load(fb, spec_name[:-3] + "_fallback")
        circuits = runs["fallback"][2]
        routed = [t["name"] for t in table if t["route_fallback"] == "circuit"]
        check(f"{spec_name}: ROUTES in the module matches the report",
              module.ROUTES == {t["name"]: t["route_fallback"] for t in table
                                if t["route_fallback"] in ("direct", "circuit")})
        meta = dict(axes={}, members={}, index={}, trees=[], settings={})
        K = {b: ar.Context(b, meta, module=module, circuits=circuits) for b in ("jax", "torch")}
        cir = ar._circuit_package()
        for n in routed:
            e = circuits[n]
            want = e.get("prolog_answer")
            answers = {}
            if want is not None:
                answers["Prolog circuit evaluator"] = e["prolog_circuit_answer"] if e["prolog_circuit_status"] == "ok" \
                    else e["prolog_circuit_status"]
            _, final = cir.evaluate_steps(e["case"], backend=cir.NumpyBackend())
            answers["NumPy circuit evaluator"] = ar.answer_text(ar.read_circuit_answer(e, final.snapshot(cir.NumpyBackend())))
            answers["generated function, JAX"] = ar.answer_text(getattr(module, n)(K["jax"]))
            if want is None:
                want = answers["NumPy circuit evaluator"]
            check(f"{spec_name}: {n} through Circuit IR gives {want}",
                  all(v == want for v in answers.values()),
                  "; ".join(f"{k}: {v}" for k, v in answers.items()) +
                  ("" if "prolog_answer" in e else "; ordinary resolution not run"))
            try:
                got = ar.answer_text(getattr(module, n)(K["torch"]))
                check(f"{spec_name}: {n} through Circuit IR on PyTorch", got == want, got)
            except NotImplementedError as err:
                out["checks"].append(dict(check=f"{spec_name}: {n} on PyTorch", passed=None, detail=str(err)))
                print(f"wait  {spec_name}: {n} on PyTorch  ({err})")
        if spec_name == "route_demo_spec.pl":
            x = np.linspace(-1.0, 2.0, 7)
            for n, ref in (("scaled", 2.0 * x), ("shifted", 2.0 * x + 1.0)):
                for b in ("jax", "torch"):
                    K[b].s = {"scale": K[b].array(2.0) if b == "torch" else 2.0}
                    got = np.asarray(getattr(module, n)(K[b], K[b].array(x)))
                    check(f"{spec_name}: {n} lowered directly, {b}", np.abs(got - ref).max() < 1e-12)
        both = [t["name"] for t in code if t["direct"] == "yes" and t["circuit"] == "yes"]
        print(f"predicates both routes can lower (the two results would be compared): {both or 'none'}")

    # ---- two predicates that would be generated under one Python name ----
    # scaled/2 is lowered directly; a fact scaled/1 would go through Circuit IR as a second "def scaled".
    clash = os.path.join(tmp, "clash_spec.pl")
    open(clash, "w").write(open(os.path.join(HERE, "route_demo_spec.pl")).read() + "\nscaled(symbolic).\n")
    for setting in ("fallback", "circuit", "direct"):
        r, report, _ = generate(clash, setting)
        row = {p["predicate"]: p["route"] for p in report["predicates"]} if report else {}
        both = row.get("scaled/2") in ("direct", "circuit") and row.get("scaled/1") in ("direct", "circuit")
        if both:
            check(f"name clash, setting {setting}: refused, naming both predicates, nothing written",
                  r.returncode != 0 and r.stdout == "" and "scaled/1" in r.stderr and "scaled/2" in r.stderr,
                  r.stderr.strip().splitlines()[-1][:160] if r.stderr.strip() else "no message")
        else:
            # (setting direct still refuses this spec for its symbolic rules, as it did; not for the name)
            check(f"name clash, setting {setting}: only one of the two is generated, so the name is not refused",
                  "would both be generated" not in r.stderr and r.stdout.count("\ndef scaled(") <= 1,
                  f"scaled/2: {row.get('scaled/2')}, scaled/1: {row.get('scaled/1')}")

    print("\nPASS" if ok else "\nFAIL")
    if a.out:
        out["passed"] = bool(ok)
        json.dump(out, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
