#!/usr/bin/env python3
"""Declarative trained model demo: PyTorch side.

Section 8 of docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md.

The PyTorch model and loss are generated from the declared Prolog spec
(filing_spec.pl) by declarative_model_torch.pl. This script only loads
that generated module, feeds it the frozen expert tensors and the teacher
tensor exported by SWI-Prolog, and checks it against the SWI reference:

  * every student logit and the scalar loss at the starting values;
  * the teacher tensor, against tree distances recomputed here from the
    exported parent array;
  * the autograd gradient, against SWI central finite differences;
  * one optimizer step (then the nonneg projection) lowers the declared
    loss as computed by SWI;
  * round trip: the trained values are written as run-tagged fitted/3
    facts, loaded in SWI with load_params(run(R), Ps), and logits and
    loss are rechecked; init still reproduces the starting loss;
  * a run with one fitted fact deleted fails to load;
  * changing only the declared temperature changes the generated loss,
    which still matches SWI;
  * changing the student rule changes the generated logits, which still
    match SWI;
  * variable-free scalar math in the student rule (exp(1.0), log(2.0))
    is folded to constants, and the generated code still matches SWI.

Usage: python3 run_demo.py [--seed N] [--workdir DIR] [--json OUT]
Needs swipl and torch. Exit status 1 if any check fails.
"""

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE / "demo_main.pl"

TOL = 1e-12        # compiled vs. SWI, same float64 arithmetic up to order
GRAD_TOL = 1e-7    # autograd vs. central difference with h = 1e-6
LR = 1.0           # one plain SGD step


def swipl(*args):
    proc = subprocess.run(["swipl", str(MAIN), *map(str, args)],
                          capture_output=True, text=True)
    return proc


def must(proc):
    if proc.returncode != 0:
        raise RuntimeError("swipl failed: %s" % (proc.stderr or proc.stdout))
    return proc


def generate(variant, seed, out):
    must(swipl("generate", variant, seed, out))
    data = json.loads((out / "data.json").read_text())
    spec = importlib.util.spec_from_file_location(
        "dm_generated_%s_%d" % (variant, seed), out / "model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model, data


def evaluate(variant, seed, mode, fitted, out):
    must(swipl("evaluate", variant, seed, mode, fitted or "-", out))
    return json.loads(Path(out).read_text())


def tensors(torch, model, data):
    feats = {f: torch.tensor(data["features"][f], dtype=torch.float64)
             for f in model.FEATURES}
    teacher = torch.tensor(data["teacher_logits"], dtype=torch.float64)
    return feats, teacher


def max_err(torch, a, b):
    return float((torch.as_tensor(a, dtype=torch.float64)
                  - torch.as_tensor(b, dtype=torch.float64)).abs().max())


def tree_dist(parents, a, b):
    """Distance with NONE (0) as a virtual super-root."""
    def chain(v):
        out = [v]
        while v != 0:
            v = parents[v - 1]
            out.append(v)
        return out
    ca, cb = chain(a), chain(b)
    shared = len(set(ca) & set(cb))
    return len(ca) + len(cb) - 2 * shared


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, **detail):
        self.checks.append({"check": name, "ok": bool(ok), **detail})

    @property
    def ok(self):
        return all(c["ok"] for c in self.checks)


def run(seed=7, workdir=None):
    import torch

    rep = Report()
    work = Path(workdir or tempfile.mkdtemp(prefix="dm_demo_"))
    run_name = "demo_s%d" % seed

    # --- base spec ----------------------------------------------------
    model, data = generate("base", seed, work / "base")
    ref = data["reference"]
    rep.add("spec hash: generated model and exported data agree",
            model.SPEC_HASH == data["spec_hash"])
    rep.add("generated constants come from the spec",
            model.TEMPERATURE == ref["temperature"]
            and model.L2_LAMBDA == ref["l2_lambda"],
            temperature=model.TEMPERATURE, l2_lambda=model.L2_LAMBDA)

    feats, teacher = tensors(torch, model, data)
    B, K = teacher.shape
    student = model.Student().double()
    init_vals = {n: float(getattr(student, n).detach()) for n, _, _ in model.PARAMS}
    rep.add("starting values match init/2", init_vals == ref["params"],
            values=init_vals)

    logits = student(**feats)
    e = max_err(torch, logits.detach(), ref["student_logits"])
    rep.add("student logits vs SWI (every query, candidate)", e <= TOL,
            max_abs_err=e, pairs=B * K)

    want = [[-tree_dist(data["parents"], c, g) for c in cs]
            for cs, g in zip(data["candidates"], data["true_folder"])]
    rep.add("teacher tensor vs tree distance recomputed from parents",
            teacher.tolist() == [[float(x) for x in r] for r in want],
            pairs=B * K)

    loss = model.loss_fn(student, logits, teacher)
    e = abs(float(loss.detach()) - ref["loss"])
    rep.add("loss vs SWI at init", e <= TOL, torch=float(loss.detach()),
            swi=ref["loss"], abs_err=e)

    loss.backward()
    grads = {n: float(getattr(student, n).grad) for n, _, _ in model.PARAMS}
    errs = {n: abs(grads[n] - ref["fd_grad"][n]) for n in grads}
    rep.add("autograd vs SWI central difference", max(errs.values()) <= GRAD_TOL,
            autograd=grads, finite_difference=ref["fd_grad"], abs_err=errs)

    # --- one step ------------------------------------------------------
    opt = torch.optim.SGD(student.parameters(), lr=LR)
    opt.step()
    model.project_(student)
    opt.zero_grad()
    new_vals = {n: float(getattr(student, n).detach()) for n, _, _ in model.PARAMS}
    logits1 = student(**feats)
    loss1 = float(model.loss_fn(student, logits1, teacher).detach())

    fitted = work / "fitted.pl"
    fitted.write_text(model.fitted_facts(student, run_name))
    ev = evaluate("base", seed, run_name, fitted, work / "eval_run.json")
    rep.add("round trip: fitted/3 values reload exactly",
            ev["params"] == new_vals, values=new_vals)
    rep.add("one step lowers the declared loss (SWI)",
            ev["loss"] < ref["loss"], before=ref["loss"], after=ev["loss"],
            lr=LR)
    e1 = max_err(torch, logits1.detach(), ev["student_logits"])
    e2 = abs(loss1 - ev["loss"])
    rep.add("after the step: logits and loss vs SWI (reloaded run)",
            e1 <= TOL and e2 <= TOL, logits_max_abs_err=e1, loss_abs_err=e2)

    ev0 = evaluate("base", seed, "init", fitted, work / "eval_init.json")
    rep.add("init still reproduces the starting loss",
            ev0["loss"] == ref["loss"] and ev0["params"] == ref["params"])

    partial = work / "fitted_missing.pl"
    kept, dropped = fitted.read_text().splitlines()[0], model.PARAMS[1][0]
    partial.write_text(kept + "\n")
    proc = swipl("evaluate", "base", seed, run_name, partial,
                 work / "eval_missing.json")
    rep.add("a run with one fitted fact deleted fails to load",
            proc.returncode != 0
            and "param_value(run(%s))" % run_name in proc.stderr
            and "`%s' does not exist" % dropped in proc.stderr,
            deleted=dropped, exit=proc.returncode)

    # --- changed temperature ------------------------------------------
    m_t, d_t = generate("tau_half", seed, work / "tau_half")
    f_t, t_t = tensors(torch, m_t, d_t)
    s_t = m_t.Student().double()
    l_t = s_t(**f_t)
    loss_t = float(m_t.loss_fn(s_t, l_t, t_t).detach())
    base_loss = ref["loss"]
    rep.add("temperature(0.5): generated loss changes and matches SWI",
            m_t.TEMPERATURE == 0.5
            and abs(loss_t - base_loss) > 1e-6
            and abs(loss_t - d_t["reference"]["loss"]) <= TOL,
            base_loss=base_loss, new_loss=loss_t,
            swi=d_t["reference"]["loss"])

    # --- changed student rule ------------------------------------------
    m_s, d_s = generate("student_alt", seed, work / "student_alt")
    f_s, t_s = tensors(torch, m_s, d_s)
    s_s = m_s.Student().double()
    l_s = s_s(**f_s).detach()
    changed = int(((l_s - logits.detach()).abs() > 1e-9).sum())
    e = max_err(torch, l_s, d_s["reference"]["student_logits"])
    loss_s = float(m_s.loss_fn(s_s, l_s, t_s).detach())
    rep.add("changed student rule: logits change and match SWI",
            changed == B * K and e <= TOL
            and abs(loss_s - d_s["reference"]["loss"]) <= TOL,
            changed=changed, of=B * K, max_abs_err=e)

    # --- variable-free scalar math in the student rule ---------------------
    m_c, d_c = generate("student_const", seed, work / "student_const")
    src = (work / "student_const" / "model.py").read_text()
    f_c, t_c = tensors(torch, m_c, d_c)
    s_c = m_c.Student().double()
    l_c = s_c(**f_c).detach()
    e = max_err(torch, l_c, d_c["reference"]["student_logits"])
    loss_c = float(m_c.loss_fn(s_c, l_c, t_c).detach())
    rep.add("scalar math folded to constants: runs and matches SWI",
            "torch.exp(1.0" not in src and "torch.log(2.0" not in src
            and e <= TOL and abs(loss_c - d_c["reference"]["loss"]) <= TOL,
            max_abs_err=e)

    summary = {"seed": seed, "queries": B, "candidates": K,
               "workdir": str(work), "ok": rep.ok, "checks": rep.checks}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workdir")
    ap.add_argument("--json")
    a = ap.parse_args()
    s = run(a.seed, a.workdir)
    for c in s["checks"]:
        extra = {k: v for k, v in c.items() if k not in ("check", "ok")}
        print("%s  %s  %s" % ("PASS" if c["ok"] else "FAIL", c["check"],
                               json.dumps(extra) if extra else ""))
    print("%d/%d checks passed (seed %d, %d queries x %d candidates)" % (
        sum(c["ok"] for c in s["checks"]), len(s["checks"]), s["seed"],
        s["queries"], s["candidates"]))
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=2))
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
