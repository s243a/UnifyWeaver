#!/usr/bin/env python3
"""Pinned Stage A2d Phase-1 characterization: hybrid @wam_strnum_cmp_int vs gawk.

Does NOT port or emit runtime IR into products. Builds a standalone clang
module from:
  * llvm_awk_strnum_runtime_ir/1 (A2a @wam_looks_numeric, via swipl), and
  * tests/fixtures/plawk_stage_a2d/hybrid_awk_strnum_cmp_int.ll

Compares against live gawk under LC_ALL=C (no -M). Exits 0 when the pinned
agreement/disagreement set still holds; prints DISAGREE_OK for the known
lexical divergences and AGREE_OK for the numeric/strnum matrix.

Run from repo root:
  python3 tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIX = Path(__file__).resolve().parent
HYBRID_LL = FIX / "hybrid_awk_strnum_cmp_int.ll"

POW53 = 2**53
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)
TWO63 = 2**63

# Pinned disagreements (label -> (hybrid, gawk)). Update only with design-note review.
PINNED_DISAGREE = {
    "pos_2p53p1_eq_lex": (0, 1),
    "pos_2p53_vs_2p53p1_lex": (-1, 0),
    "neg_2p53p1_eq_lex": (0, 1),
    "imax_eq_lex": (0, -1),
    "imax_vs_imaxm1_lex": (1, -1),
    "left_2p63_vs_imax_lex": (1, 0),
}


def cases() -> list[tuple[str, str, int, int]]:
    out: list[tuple[str, str, int, int]] = []

    def add(label: str, left: str, kind: int, bval: int) -> None:
        out.append((label, left, kind, bval))

    add("ctrl_eq_num", "5", 0, 5)
    add("ctrl_lt_num", "5", 0, 6)
    add("ctrl_gt_num", "6", 0, 5)
    add("ctrl_eq_strnum", "5", 1, 5)
    add("ctrl_lex_abc", "abc", 2, 5)
    add("ctrl_lex_10_vs_9", "10", 2, 9)
    add("ctrl_strnum_nonnum", "9x", 1, 9)

    for kind, kname in [(0, "num"), (1, "strnum"), (2, "lex")]:
        for mag, name in [
            (POW53 - 1, "2p53m1"),
            (POW53, "2p53"),
            (POW53 + 1, "2p53p1"),
            (POW53 + 2, "2p53p2"),
        ]:
            for sign, sname in [(1, "pos"), (-1, "neg")]:
                v = sign * mag
                add(f"{sname}_{name}_eq_{kname}", str(v), kind, v)
                if sign == 1 and mag == POW53 + 1:
                    add(f"pos_2p53p1_vs_2p53_{kname}", str(v), kind, POW53)
                    add(f"pos_2p53_vs_2p53p1_{kname}", str(POW53), kind, POW53 + 1)
                    add(f"pos_2p53p2_vs_2p53p1_{kname}", str(POW53 + 2), kind, POW53 + 1)
                    add(f"pos_2p53p1_vs_2p53p2_{kname}", str(v), kind, POW53 + 2)

    for kind, kname in [(0, "num"), (1, "strnum"), (2, "lex")]:
        add(f"imax_eq_{kname}", str(INT64_MAX), kind, INT64_MAX)
        add(f"imin_eq_{kname}", str(INT64_MIN), kind, INT64_MIN)
        add(f"imax_vs_imaxm1_{kname}", str(INT64_MAX), kind, INT64_MAX - 1)
        add(f"imaxm1_vs_imax_{kname}", str(INT64_MAX - 1), kind, INT64_MAX)

    for kind, kname in [(0, "num"), (1, "strnum"), (2, "lex")]:
        add(f"left_2p63_vs_imax_{kname}", str(TWO63), kind, INT64_MAX)
        add(f"left_2p63_vs_imin_{kname}", str(TWO63), kind, INT64_MIN)
        add(f"left_m2p63m1_vs_imin_{kname}", str(-TWO63 - 1), kind, INT64_MIN)
        add(f"left_m2p63p1_vs_imin_{kname}", str(-TWO63 + 1), kind, INT64_MIN)
    return out


CASES = cases()

HYBRID_MOD = """
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i32 @snprintf(i8*, i64, i8*, ...)
declare i32 @printf(i8*, ...)
declare i32 @isdigit(i32)
"""


def gawk_cmp(left: str, kind: int, bval: int) -> int:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    bdec = str(bval)
    if kind == 0:
        prog = r"BEGIN{ln=L+0;rn=R+0;if(ln<rn)print -1;else if(ln>rn)print 1;else print 0}"
        cmd = ["gawk", "-v", f"L={left}", "-v", f"R={bdec}", prog]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    elif kind == 1:
        prog = r"{rn=R+0;if($1<rn)print -1;else if($1>rn)print 1;else print 0}"
        cmd = ["gawk", "-v", f"R={bdec}", prog]
        p = subprocess.run(
            cmd, input=left + "\n", capture_output=True, text=True, env=env, check=True
        )
    else:
        prog = r'BEGIN{ls=L"";rn=R+0;if(ls<rn)print -1;else if(ls>rn)print 1;else print 0}'
        cmd = ["gawk", "-v", f"L={left}", "-v", f"R={bdec}", prog]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    return int(p.stdout.strip())


def a2a_ir() -> str:
    script = (
        "use_module('src/unifyweaver/targets/wam_llvm_target',"
        "[llvm_awk_strnum_runtime_ir/1]),"
        "llvm_awk_strnum_runtime_ir(IR),write(IR),halt."
    )
    p = subprocess.run(
        ["swipl", "-q", "-g", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return p.stdout


def build_driver(cs: list[tuple[str, str, int, int]]) -> str:
    lines = ['@.outfmt = private constant [4 x i8] c"%d\\0A\\00"']
    for i, (_lab, left, _k, _b) in enumerate(cs):
        raw = left.encode("utf-8") + b"\0"
        esc = "".join(f"\\{b:02X}" for b in raw)
        n = len(raw)
        lines.append(f'@as.{i} = private constant [{n} x i8] c"{esc}"')
    lines.append("define i32 @main() {")
    lines.append("entry:")
    for i, (_lab, left, kind, bval) in enumerate(cs):
        n = len(left.encode("utf-8")) + 1
        lines.append(
            f"  %p{i} = getelementptr [{n} x i8], [{n} x i8]* @as.{i}, i64 0, i64 0"
        )
        lines.append(
            f"  %r{i} = call i32 @wam_strnum_cmp_int(i8* %p{i}, i8 {kind}, i64 {bval})"
        )
        lines.append(
            f"  %f{i} = getelementptr [4 x i8], [4 x i8]* @.outfmt, i64 0, i64 0"
        )
        lines.append(f"  call i32 (i8*, ...) @printf(i8* %f{i}, i32 %r{i})")
    lines.append("  ret i32 0")
    lines.append("}")
    return "\n".join(lines)


def main() -> int:
    for tool in ("clang", "gawk", "swipl"):
        if subprocess.call(["bash", "-lc", f"command -v {tool}"], stdout=subprocess.DEVNULL) != 0:
            print(f"FATAL: {tool} required", file=sys.stderr)
            return 2

    body = HYBRID_LL.read_text()
    mod = "\n".join([HYBRID_MOD, a2a_ir(), body, build_driver(CASES)])
    with tempfile.TemporaryDirectory(prefix="a2d_cmp_") as td:
        ll = Path(td) / "run.ll"
        bin_path = Path(td) / "run"
        ll.write_text(mod)
        c = subprocess.run(
            ["clang", "-O0", "-Wno-override-module", str(ll), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        if c.returncode != 0:
            print(c.stderr, file=sys.stderr)
            return 3
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        r = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env, check=True)
        hybrid = [int(x) for x in r.stdout.splitlines() if x != ""]

    if len(hybrid) != len(CASES):
        print(f"FATAL: result count {len(hybrid)} != cases {len(CASES)}", file=sys.stderr)
        return 4

    unexpected = []
    missing_pinned = set(PINNED_DISAGREE)
    num_agree = 0
    lex_agree = 0
    for (lab, left, kind, bval), href in zip(CASES, hybrid):
        gref = gawk_cmp(left, kind, bval)
        if lab in PINNED_DISAGREE:
            missing_pinned.discard(lab)
            exp_h, exp_g = PINNED_DISAGREE[lab]
            if (href, gref) != (exp_h, exp_g):
                unexpected.append(
                    f"{lab}: pinned hybrid/gawk={exp_h}/{exp_g} got {href}/{gref}"
                )
            else:
                print(f"DISAGREE_OK {lab} hybrid={href} gawk={gref}")
            continue
        if href != gref:
            unexpected.append(f"{lab}: expected agree got hybrid={href} gawk={gref}")
        elif kind == 2:
            lex_agree += 1
        else:
            num_agree += 1

    if missing_pinned:
        unexpected.append(f"missing pinned labels: {sorted(missing_pinned)}")

    print(f"AGREE_OK numeric_or_strnum={num_agree} lexical_exactish={lex_agree}")
    print(f"PINNED_DISAGREE_COUNT={len(PINNED_DISAGREE)}")
    if unexpected:
        print("UNEXPECTED:")
        for u in unexpected:
            print(" ", u)
        return 1
    print("CHARACTERIZATION_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
