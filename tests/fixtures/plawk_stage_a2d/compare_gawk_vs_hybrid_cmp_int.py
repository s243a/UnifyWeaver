#!/usr/bin/env python3
"""Pinned Stage A2d Phase-1 characterization: hybrid @wam_strnum_cmp_int vs gawk.

Helper-level evidence only: this script drives the hybrid *helper body*
(tests/fixtures/plawk_stage_a2d/hybrid_awk_strnum_cmp_int.ll) directly. It does
NOT exercise a PLAWK emitter call site of @wam_strnum_cmp_int (main has none
yet). Distinct from the hybrid field route @wam_atom_field_strnum_cmp_int
(fields.ll.mustache), which wraps field extract + optional fast i64 parse and
only calls @wam_strnum_cmp_int on its slow path with kind=1 -- that route is out
of scope for this characterization.

RHS alignment probes (gawk, LC_ALL=C, no -M):
  * string+0   -- R via ("DEC")+0
  * lit        -- real decimal literal baked into the gawk program text
  * arith      -- arithmetic-produced (e.g. 2^53 + 1)
Each probe asserts typeof of both operands.

Lexical divergence covers kind 2 AND kind 1 when @wam_looks_numeric is false.
The numeric branch (kind 0, or kind 1 with looks_numeric) agrees with gawk
including sitofp precision loss.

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

# Pinned disagreements (label -> (hybrid, gawk)). Hybrid formats exact i64 via
# %lld; gawk lexical tostring uses the rounded double. Includes kind-1
# nonnumeric discriminator.
PINNED_DISAGREE = {
    "pos_2p53p1_eq_lex": (0, 1),
    "pos_2p53_vs_2p53p1_lex": (-1, 0),
    "neg_2p53p1_eq_lex": (0, 1),
    "imax_eq_lex": (0, -1),
    "imax_vs_imaxm1_lex": (1, -1),
    "left_2p63_vs_imax_lex": (1, 0),
    # kind 1, looks_numeric=false: "9007199254740992x" vs i64 2^53+1
    # hybrid %lld -> "...993"; gawk tostring(double) -> "...992" -> signs flip
    "pos_2p53_x_vs_2p53p1_strnum_nonnum": (-1, 1),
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
    add("ctrl_strnum_nonnum", "9x", 1, 9)  # ordinary nonnumeric field control

    # Discriminator: kind-1 nonnumeric near 2^53
    add("pos_2p53_x_vs_2p53p1_strnum_nonnum", "9007199254740992x", 1, POW53 + 1)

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


def gawk_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    return env


def gawk_cmp(left: str, kind: int, bval: int) -> int:
    """Primary aligned probe: RHS via string+0 (same double parse as sitofp path)."""
    env = gawk_env()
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


def rhs_alignment_probes() -> None:
    """Pin lit / arith / string+0 RHS forms with typeof assertions (helper-level)."""
    env = gawk_env()
    # Decimal literal and arithmetic baked into program text (not -v).
    prog = r"""
BEGIN {
  lit = 9007199254740993;
  arith = 9007199254740992 + 1;
  plus0 = ("9007199254740993") + 0;
  printf "lit|%s|%s\n", typeof(lit), lit "";
  printf "arith|%s|%s\n", typeof(arith), arith "";
  printf "plus0|%s|%s\n", typeof(plus0), plus0 "";
  # Left as forced string vs each RHS form (lexical)
  ls = "9007199254740993";
  if (ls < lit) c1=-1; else if (ls > lit) c1=1; else c1=0;
  if (ls < arith) c2=-1; else if (ls > arith) c2=1; else c2=0;
  if (ls < plus0) c3=-1; else if (ls > plus0) c3=1; else c3=0;
  printf "lex_vs_lit|%d\n", c1;
  printf "lex_vs_arith|%d\n", c2;
  printf "lex_vs_plus0|%d\n", c3;
}
"""
    p = subprocess.run(["gawk", prog], capture_output=True, text=True, env=env, check=True)
    rows = {}
    for line in p.stdout.splitlines():
        if not line:
            continue
        k, rest = line.split("|", 1)
        rows[k] = rest
    for key in ("lit", "arith", "plus0"):
        typ, spelling = rows[key].split("|", 1)
        if typ != "number":
            raise SystemExit(f"RHS_ALIGN FAIL: {key} typeof={typ} want number")
        if spelling != "9007199254740992":
            raise SystemExit(
                f"RHS_ALIGN FAIL: {key} tostring={spelling!r} want '9007199254740992'"
            )
        print(f"RHS_ALIGN_OK {key} typeof=number tostring={spelling}")
    # All three RHS forms agree on the lexical cell (gawk=1).
    for key in ("lex_vs_lit", "lex_vs_arith", "lex_vs_plus0"):
        if rows[key] != "1":
            raise SystemExit(f"RHS_ALIGN FAIL: {key}={rows[key]} want 1")
        print(f"RHS_ALIGN_OK {key}=1")

    # Field left typeof for numeric vs nonnumeric strnum-ish inputs.
    for left, expect_type in (("5", "strnum"), ("9007199254740992x", "string"), ("abc", "string")):
        prog_f = r'{ printf "%s|%s\n", typeof($1), typeof(R+0) }'
        p = subprocess.run(
            ["gawk", "-v", "R=9007199254740993", prog_f],
            input=left + "\n",
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        lt, rt = p.stdout.strip().split("|")
        if lt != expect_type or rt != "number":
            raise SystemExit(
                f"RHS_ALIGN FAIL field left={left!r} typeof_L={lt} typeof_R={rt}"
            )
        print(f"RHS_ALIGN_OK field left={left!r} typeof_L={lt} typeof_R=number")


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

    print("EVIDENCE_SCOPE=helper_level_only")
    print("DISTINCT_FROM=wam_atom_field_strnum_cmp_int")
    rhs_alignment_probes()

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
        env = gawk_env()
        r = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env, check=True)
        hybrid = [int(x) for x in r.stdout.splitlines() if x != ""]

    if len(hybrid) != len(CASES):
        print(f"FATAL: result count {len(hybrid)} != cases {len(CASES)}", file=sys.stderr)
        return 4

    unexpected = []
    missing_pinned = set(PINNED_DISAGREE)
    num_branch_agree = 0
    lex_path_agree = 0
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
            continue
        # Numeric branch: kind 0, or kind 1 whose text is wholly numeric.
        # Lexical path: kind 2, or kind 1 with looks_numeric=false.
        if kind == 0 or (kind == 1 and left.replace("-", "", 1).isdigit()):
            num_branch_agree += 1
        else:
            lex_path_agree += 1

    if missing_pinned:
        unexpected.append(f"missing pinned labels: {sorted(missing_pinned)}")

    print(
        f"AGREE_OK numeric_branch≈{num_branch_agree} lexical_path_agree={lex_path_agree}"
    )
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
