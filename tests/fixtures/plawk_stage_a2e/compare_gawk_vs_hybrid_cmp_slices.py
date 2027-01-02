#!/usr/bin/env python3
"""Pinned Stage A2e characterization: hybrid and Option-2 port vs gawk.

Helper-level evidence only: drives either
  * hybrid helper body (tests/fixtures/plawk_stage_a2e/hybrid_awk_strnum_cmp_slices.ll), or
  * the product Option-2 port (llvm_awk_strnum_cmp_slices_runtime_ir/1)
plus already-ported A2a @wam_strnum_cmp. Distinct from field extractors
(@wam_atom_field_*), which are out of Stage A2e scope.

Default mode is READ-ONLY hybrid verification against committed receipts under
tests/fixtures/plawk_stage_a2e/. Regeneration writes into an explicit fresh
directory only when requested (DIR must not already contain receipt names):

  python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py
  python3 .../compare_gawk_vs_hybrid_cmp_slices.py --regenerate /tmp/a2e_receipts_XXXX
  python3 .../compare_gawk_vs_hybrid_cmp_slices.py --port

All clang/gawk scratch uses mktemp directories (never predictable /tmp paths).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIX = Path(__file__).resolve().parent
HYBRID_LL = FIX / "hybrid_awk_strnum_cmp_slices.ll"
RECEIPT_MD = FIX / "phase1_gawk_vs_hybrid.md"
RECEIPT_SPECIALS = FIX / "phase1_signed_specials.md"
RECEIPT_GAWK_VER = FIX / "gawk_version.txt"
RECEIPT_NAMES = {
    "phase1_gawk_vs_hybrid.md",
    "phase1_signed_specials.md",
    "gawk_version.txt",
    "phase1_port_vs_gawk.md",
}

POW53 = 2**53
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)

# Pinned three-way (hybrid sign, gawk if/<elif/>else sign). For NaN, gawk's
# collapsed 0 means neither < nor > held (unordered), NOT equality.
EXPECTED_PINNED_DISAGREE: dict[str, tuple[int, int]] = {
    "pinf_vs_1": (-1, 1),
    "pnan_vs_1": (-1, 0),  # gawk 0 = unordered collapse, not eq
    "nnan_vs_1": (-1, 0),  # gawk 0 = unordered collapse, not eq
    "ninf_vs_nm5": (1, -1),  # lexical "-inf" vs "-5" vs numeric -inf < -5
    "embed_nul_12x003_vs_12": (0, 1),
    "embed_nul_12_vs_12x003": (0, -1),
    "embed_nul_abx00c_vs_ab": (0, 1),
    "embed_nul_trailing_12x00_vs_12": (0, 1),
}
# Option-2 port also refuses former coincidental agrees that fall under the
# embedded-NUL / signed-special policy (still return 2, not gawk parity).
EXPECTED_PORT_EXTRA_REFUSALS = {
    "ninf_vs_1",
    "nINF_vs_1",
    "embed_nul_eq_both_12x003",
    "embed_nul_leading_x0012_vs_12",
}
EXPECTED_PORT_REFUSALS = set(EXPECTED_PINNED_DISAGREE) | EXPECTED_PORT_EXTRA_REFUSALS
PINNED_DISAGREE: dict[str, tuple[int, int]] = {}

HYBRID_MOD = """
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i8* @realloc(i8*, i64)
declare void @llvm.memcpy.p0i8.p0i8.i64(i8*, i8*, i64, i1)
declare i32 @printf(i8*, ...)
"""

PORT_MOD = """
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i8* @malloc(i64)
declare void @free(i8*)
declare void @llvm.memcpy.p0i8.p0i8.i64(i8*, i8*, i64, i1)
declare i32 @printf(i8*, ...)
declare i32 @isdigit(i32)
"""

def _ctrl(label: str, a: bytes, b: bytes, expect_typeof: tuple[str, str]) -> dict:
    return {
        "label": label,
        "a": a,
        "b": b,
        "a_mode": "full",
        "b_mode": "full",
        "gawk_a": a,
        "gawk_b": b,
        "expect_typeof": expect_typeof,
        "api_fail": False,
        "api_expect": 2,
    }


# Negative controls (port mode): guard must NOT over-refuse these.
# ±infinity / trailing junk are gawk lexical (string), not numeric specials.
PORT_NEG_CONTROLS: list[dict] = [
    _ctrl("negctrl_eq_slices", b"10", b"10", ("strnum", "strnum")),
    _ctrl("negctrl_ordinary_neg", b"-5", b"1", ("strnum", "strnum")),
    _ctrl("negctrl_unsigned_inf", b"inf", b"1", ("string", "strnum")),
    _ctrl("negctrl_unsigned_nan", b"nan", b"1", ("string", "strnum")),
    _ctrl("negctrl_unsigned_NAN", b"NAN", b"1", ("string", "strnum")),
    _ctrl("negctrl_nul_free_lookalike", b"12x3", b"12", ("string", "strnum")),
    _ctrl("negctrl_plus5_vs_1", b"+5", b"1", ("strnum", "strnum")),
    _ctrl("negctrl_plus_infinity_lexical", b"+infinity", b"1", ("string", "strnum")),
    _ctrl("negctrl_minus_Infinity_lexical", b"-Infinity", b"1", ("string", "strnum")),
    _ctrl("negctrl_plus_infx_junk", b"+infx", b"1", ("string", "strnum")),
]

# Extra port-only refusals: ASCII isspace around signed specials (gawk strnum).
PORT_WS_REFUSALS: list[dict] = [
    _ctrl("ws_refuse_pinf_sp", b"+inf ", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_sp_pinf", b" +inf", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_pinf_tab", b"+inf\t", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_tab_nnan", b"\t-nan", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_pinf_cr", b"+inf\r", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_vt_nnan", b"\v-nan", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_ff_pinf", b"\f+inf", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_vt_pinf_ff", b"\v+inf\f", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_pNaN", b"+NaN", b"1", ("strnum", "strnum")),
    _ctrl("ws_refuse_sp_nNaN_cr", b" -NaN\r", b"1", ("strnum", "strnum")),
]

OPS = ("<", "<=", "==", "!=", ">=", ">")


def gawk_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    return env


def cases() -> list[dict]:
    """Case dict keys:
      label, a, b, a_mode, b_mode, gawk_a, gawk_b (bytes for stdin fields),
      expect_typeof (ta, tb) or None for API-only,
      api_fail (bool), api_expect (int, default 2)
    """
    out: list[dict] = []

    def add(
        label: str,
        a: bytes,
        b: bytes,
        *,
        a_mode: str = "full",
        b_mode: str = "full",
        gawk_a: bytes | None = None,
        gawk_b: bytes | None = None,
        expect_typeof: tuple[str, str] | None = None,
        api_fail: bool = False,
        api_expect: int = 2,
    ) -> None:
        ga = gawk_a if gawk_a is not None else a
        gb = gawk_b if gawk_b is not None else b
        out.append(
            {
                "label": label,
                "a": a,
                "b": b,
                "a_mode": a_mode,
                "b_mode": b_mode,
                "gawk_a": ga,
                "gawk_b": gb,
                "expect_typeof": expect_typeof,
                "api_fail": api_fail,
                "api_expect": api_expect,
            }
        )

    # ---- controls ----
    add("ctrl_num_gt", b"10", b"9", expect_typeof=("strnum", "strnum"))
    add("ctrl_num_eq", b"10", b"10.0", expect_typeof=("strnum", "strnum"))
    add("ctrl_num_lt", b"9", b"10", expect_typeof=("strnum", "strnum"))
    add("ctrl_lex_lt", b"abc", b"abd", expect_typeof=("string", "string"))
    add("ctrl_lex_gt", b"abd", b"abc", expect_typeof=("string", "string"))
    add("ctrl_lex_eq", b"abc", b"abc", expect_typeof=("string", "string"))
    add("ctrl_mixed_num_lex", b"10", b"9x", expect_typeof=("strnum", "string"))
    add("ctrl_both_nonnum", b"9x", b"10", expect_typeof=("string", "strnum"))

    # ---- empty / length-0 ----
    add(
        "empty_null_vs_null",
        b"",
        b"",
        a_mode="nullzero",
        b_mode="nullzero",
        expect_typeof=("string", "string"),
    )
    add(
        "empty_ptr0_vs_ptr0",
        b"",
        b"",
        a_mode="zero",
        b_mode="zero",
        expect_typeof=("string", "string"),
    )
    add(
        "empty_vs_zero",
        b"",
        b"0",
        a_mode="nullzero",
        expect_typeof=("string", "strnum"),
    )
    add(
        "zero_vs_empty",
        b"0",
        b"",
        b_mode="nullzero",
        expect_typeof=("strnum", "string"),
    )
    add(
        "empty_vs_x",
        b"",
        b"x",
        a_mode="nullzero",
        expect_typeof=("string", "string"),
    )

    # ---- prefix / non-NUL-terminated views ----
    add(
        "prefix3_of_12345_vs_123",
        b"12345",
        b"123",
        a_mode="prefix3",
        gawk_a=b"123",
        gawk_b=b"123",
        expect_typeof=("strnum", "strnum"),
    )
    add(
        "prefix2_of_10x_vs_10",
        b"10x",
        b"10",
        a_mode="prefix2",
        gawk_a=b"10",
        gawk_b=b"10",
        expect_typeof=("strnum", "strnum"),
    )
    add(
        "prefix0_of_abc_vs_empty",
        b"abc",
        b"",
        a_mode="prefix0",
        b_mode="nullzero",
        gawk_a=b"",
        gawk_b=b"",
        expect_typeof=("string", "string"),
    )

    # ---- ±2^53 family (positive AND negative) ----
    for sign, sname in [(1, "pos"), (-1, "neg")]:
        for mag, name in [
            (POW53 - 1, "2p53m1"),
            (POW53, "2p53"),
            (POW53 + 1, "2p53p1"),
            (POW53 + 2, "2p53p2"),
        ]:
            s = str(sign * mag).encode()
            add(f"eq_{sname}_{name}", s, s, expect_typeof=("strnum", "strnum"))
        add(
            f"{sname}_2p53p1_vs_2p53",
            str(sign * (POW53 + 1)).encode(),
            str(sign * POW53).encode(),
            expect_typeof=("strnum", "strnum"),
        )
        add(
            f"{sname}_2p53_vs_2p53p1",
            str(sign * POW53).encode(),
            str(sign * (POW53 + 1)).encode(),
            expect_typeof=("strnum", "strnum"),
        )
        add(
            f"{sname}_2p53p1_vs_2p53p2",
            str(sign * (POW53 + 1)).encode(),
            str(sign * (POW53 + 2)).encode(),
            expect_typeof=("strnum", "strnum"),
        )

    # ---- INT64 / 2^63 spellings ----
    add("imax_eq", str(INT64_MAX).encode(), str(INT64_MAX).encode(), expect_typeof=("strnum", "strnum"))
    add("imin_eq", str(INT64_MIN).encode(), str(INT64_MIN).encode(), expect_typeof=("strnum", "strnum"))
    add(
        "imax_vs_imaxm1",
        str(INT64_MAX).encode(),
        str(INT64_MAX - 1).encode(),
        expect_typeof=("strnum", "strnum"),
    )
    add(
        "two63_vs_imax",
        str(2**63).encode(),
        str(INT64_MAX).encode(),
        expect_typeof=("strnum", "strnum"),
    )

    # ---- signed zero ----
    add("negzero_vs_zero", b"-0", b"0", expect_typeof=("strnum", "strnum"))
    add("poszero_vs_negzero", b"0", b"-0", expect_typeof=("strnum", "strnum"))

    # ---- specials in three-way matrix (sign collapse for NaN documented) ----
    add("inf_vs_1", b"inf", b"1", expect_typeof=("string", "strnum"))
    add("pinf_vs_1", b"+inf", b"1", expect_typeof=("strnum", "strnum"))
    add("ninf_vs_1", b"-inf", b"1", expect_typeof=("strnum", "strnum"))
    add("nINF_vs_1", b"-INF", b"1", expect_typeof=("strnum", "strnum"))
    add("nan_vs_1", b"nan", b"1", expect_typeof=("string", "strnum"))
    add("pnan_vs_1", b"+nan", b"1", expect_typeof=("strnum", "strnum"))
    add("nnan_vs_1", b"-nan", b"1", expect_typeof=("strnum", "strnum"))
    add("NAN_vs_1", b"NAN", b"1", expect_typeof=("string", "strnum"))
    add("ninf_vs_nm5", b"-inf", b"-5", expect_typeof=("strnum", "strnum"))

    # ---- embedded NUL via field-vs-field stdin (bytes spelled exactly) ----
    add(
        "embed_nul_12x003_vs_12",
        b"12\x003",
        b"12",
        expect_typeof=("string", "strnum"),
    )
    add(
        "embed_nul_12_vs_12x003",
        b"12",
        b"12\x003",
        expect_typeof=("strnum", "string"),
    )
    add(
        "embed_nul_abx00c_vs_ab",
        b"ab\x00c",
        b"ab",
        expect_typeof=("string", "string"),
    )
    add(
        "embed_nul_eq_both_12x003",
        b"12\x003",
        b"12\x003",
        expect_typeof=("string", "string"),
    )
    add(
        "embed_nul_leading_x0012_vs_12",
        b"\x0012",
        b"12",
        expect_typeof=("string", "strnum"),
    )
    add(
        "embed_nul_trailing_12x00_vs_12",
        b"12\x00",
        b"12",
        expect_typeof=("string", "strnum"),
    )

    # ---- API fail: null+nonzero, negative, size-overflow, alloc-failure ----
    # (No "one-past object" claim: helper cannot detect a non-null pointer whose
    # length extends past its object.)
    add("api_null_nz_a", b"x", b"y", a_mode="nullnz", api_fail=True)
    add("api_null_nz_b", b"x", b"y", b_mode="nullnz", api_fail=True)
    add("api_neg_a", b"x", b"y", a_mode="neg", api_fail=True)
    add("api_neg_b", b"x", b"y", b_mode="neg", api_fail=True)
    # Size overflow: alen=blen=INT64_MAX → need wraps u64 → ret 2 before memcpy.
    add(
        "api_size_overflow",
        b"x",
        b"y",
        a_mode="overflow_len",
        b_mode="overflow_len",
        api_fail=True,
    )
    # Alloc failure (hybrid): need == 2^63 with valid small bufs → realloc
    # fails → 2. Port mode replaces this with inject_alloc_fail (see
    # cases_for_mode) so Dot's injected-allocator requirement is met with
    # small readable inputs rather than a huge-length probe.
    add(
        "api_alloc_fail",
        b"x",
        b"",
        a_mode="alloc_fail_a",
        b_mode="zero",
        api_fail=True,
    )

    return out


def cases_for_mode(port: bool) -> list[dict]:
    """Return case list; port mode uses inject_alloc_fail for api_alloc_fail."""
    out = []
    for c in CASES:
        c2 = dict(c)
        if port and c2["label"] == "api_alloc_fail":
            c2["a"] = b"x"
            c2["b"] = b"y"
            c2["a_mode"] = "inject_alloc_fail"
            c2["b_mode"] = "full"
            c2["gawk_a"] = b"x"
            c2["gawk_b"] = b"y"
        out.append(c2)
    return out


CASES = cases()
CASE_LABELS = [c["label"] for c in CASES]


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


def port_ir(*, test_hooks: bool = True) -> str:
    """Return A2e fragment. test_hooks=True for inject/scan-counter (oracle/tests)."""
    pred = (
        "llvm_awk_strnum_cmp_slices_test_runtime_ir/1"
        if test_hooks
        else "llvm_awk_strnum_cmp_slices_runtime_ir/1"
    )
    call = (
        "llvm_awk_strnum_cmp_slices_test_runtime_ir(IR)"
        if test_hooks
        else "llvm_awk_strnum_cmp_slices_runtime_ir(IR)"
    )
    script = (
        "use_module('src/unifyweaver/targets/wam_llvm_target',"
        f"[{pred}]),"
        f"{call},write(IR),halt."
    )
    p = subprocess.run(
        ["swipl", "-q", "-g", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return p.stdout


WAM_STRNUM_SLICE_SCRATCH_CAP = 65536


def resolve_len(buf: bytes, mode: str) -> tuple[str, int]:
    if mode in ("full", "inject_alloc_fail"):
        return "buf", len(buf)
    if mode == "zero":
        return "buf", 0
    if mode == "nullzero":
        return "null", 0
    if mode == "nullnz":
        return "null", max(len(buf), 1)
    if mode == "neg":
        return "buf", -1
    if mode == "overflow_len":
        return "buf", INT64_MAX
    if mode == "alloc_fail_a":
        # alen such that need == 2^63 with blen=0: after_a=alen+1, need=after_a+1
        # ⇒ alen+2 == 2^63 ⇒ alen == 2^63-2
        return "buf", (1 << 63) - 2
    if mode == "cap_plus1":
        # need = alen + 0 + 2 = CAP+1 ⇒ alen = CAP-1 (must NOT scan)
        return "buf", WAM_STRNUM_SLICE_SCRATCH_CAP - 1
    if mode == "exact_cap":
        # need = alen + 0 + 2 = CAP ⇒ alen = CAP-2 (may scan after alloc/copy)
        return "buf", WAM_STRNUM_SLICE_SCRATCH_CAP - 2
    if mode.startswith("prefix"):
        n = int(mode[len("prefix") :])
        return "buf", n
    raise ValueError(mode)


def build_driver(cs: list[dict], *, reverse: bool = False) -> str:
    lines = ['@.outfmt = private constant [4 x i8] c"%d\\0A\\00"']
    for i, c in enumerate(cs):
        for side, key in (("a", "a"), ("b", "b")):
            raw = c[key] if c[key] else b"\0"
            if not c[key]:
                raw = b"\0"
            esc = "".join(f"\\{b:02X}" for b in raw)
            n = len(raw)
            lines.append(f'@{side}.{i} = private constant [{n} x i8] c"{esc}"')
    lines.append("define i32 @main() {")
    lines.append("entry:")
    for i, c in enumerate(cs):
        inject = c["a_mode"] == "inject_alloc_fail" or c["b_mode"] == "inject_alloc_fail"
        if inject:
            lines.append("  store i1 true, i1* @wam_strnum_slice_alloc_fail")
        for side, key, mode_key in (("a", "a", "a_mode"), ("b", "b", "b_mode")):
            mode = c[mode_key]
            raw = c[key] if c[key] else b"\0"
            nconst = len(raw) if c[key] else 1
            kind, length = resolve_len(c[key], mode)
            if kind == "null":
                lines.append(f"  %{side}p{i} = bitcast i8* null to i8*")
            else:
                lines.append(
                    f"  %{side}p{i} = getelementptr [{nconst} x i8], [{nconst} x i8]* @{side}.{i}, i64 0, i64 0"
                )
            lines.append(f"  %{side}l{i} = add i64 0, {length}")
        if reverse:
            lines.append(
                f"  %r{i} = call i32 @wam_strnum_cmp_slices(i8* %bp{i}, i64 %bl{i}, i8* %ap{i}, i64 %al{i})"
            )
        else:
            lines.append(
                f"  %r{i} = call i32 @wam_strnum_cmp_slices(i8* %ap{i}, i64 %al{i}, i8* %bp{i}, i64 %bl{i})"
            )
        lines.append(
            f"  %f{i} = getelementptr [4 x i8], [4 x i8]* @.outfmt, i64 0, i64 0"
        )
        lines.append(f"  call i32 (i8*, ...) @printf(i8* %f{i}, i32 %r{i})")
        if inject:
            lines.append("  store i1 false, i1* @wam_strnum_slice_alloc_fail")
    lines.append("  ret i32 0")
    lines.append("}")
    return "\n".join(lines)


def gawk_field_cmp(left: bytes, right: bytes) -> tuple[int, str, str]:
    """Always field-vs-field via raw stdin + FS=:, including embedded NUL bytes."""
    env = gawk_env()
    prog = (
        r'{ printf "%s|%s|", typeof($1), typeof($2); '
        r"if ($1 < $2) print -1; else if ($1 > $2) print 1; else print 0 }"
    )
    inp = left + b":" + right + b"\n"
    p = subprocess.run(
        ["gawk", "-F:", prog],
        input=inp,
        capture_output=True,
        env=env,
        check=True,
    )
    line = p.stdout.decode("latin1").strip()
    ta, rest = line.split("|", 1)
    tb, cmp_s = rest.split("|", 1)
    return int(cmp_s), ta, tb


def gawk_op_bool(left: bytes, right: bytes, op: str) -> tuple[bool, str, str]:
    env = gawk_env()
    prog = f'{{ printf "%s|%s|", typeof($1), typeof($2); if ($1 {op} $2) print 1; else print 0 }}'
    inp = left + b":" + right + b"\n"
    p = subprocess.run(
        ["gawk", "-F:", prog],
        input=inp,
        capture_output=True,
        env=env,
        check=True,
    )
    line = p.stdout.decode("latin1").strip()
    ta, rest = line.split("|", 1)
    tb, bit = rest.split("|", 1)
    return bit == "1", ta, tb


def hybrid_sign_to_op(sign: int, op: str) -> bool:
    """Apply awk-style relational op to a three-way sign. NaN cannot be represented."""
    if op == "<":
        return sign < 0
    if op == "<=":
        return sign <= 0
    if op == "==":
        return sign == 0
    if op == "!=":
        return sign != 0
    if op == ">=":
        return sign >= 0
    if op == ">":
        return sign > 0
    raise ValueError(op)


def _clang_run(mod: str, scratch: Path, name: str) -> list[int]:
    ll = scratch / f"{name}.ll"
    bin_path = scratch / name
    ll.write_text(mod)
    c = subprocess.run(
        ["clang", "-O0", "-Wno-override-module", str(ll), "-o", str(bin_path)],
        capture_output=True,
        text=True,
    )
    if c.returncode != 0:
        fail_ll = scratch / f"{name}_clang_fail.ll"
        fail_ll.write_text(mod)
        print(c.stderr, file=sys.stderr)
        print(f"clang failed; IR left at {fail_ll}", file=sys.stderr)
        raise SystemExit(3)
    r = subprocess.run(
        [str(bin_path)],
        capture_output=True,
        text=True,
        env=gawk_env(),
        check=True,
    )
    return [int(x) for x in r.stdout.splitlines() if x != ""]


def run_hybrid(cs: list[dict], scratch: Path, *, reverse: bool = False) -> list[int]:
    body = HYBRID_LL.read_text()
    if "define i32 @wam_strnum_cmp_slices" not in body:
        raise SystemExit("FATAL: hybrid fixture missing define")
    mod = "\n".join([HYBRID_MOD, a2a_ir(), body, build_driver(cs, reverse=reverse)])
    return _clang_run(mod, scratch, "hybrid_rl" if reverse else "hybrid")


def run_port(
    cs: list[dict],
    scratch: Path,
    *,
    reverse: bool = False,
    body: str | None = None,
    name: str | None = None,
) -> list[int]:
    if body is None:
        body = port_ir(test_hooks=True)
    if "define i32 @wam_strnum_cmp_slices" not in body:
        raise SystemExit("FATAL: port fragment missing define")
    mod = "\n".join([PORT_MOD, a2a_ir(), body, build_driver(cs, reverse=reverse)])
    tag = name or ("port_rl" if reverse else "port")
    return _clang_run(mod, scratch, tag)


def assert_production_has_no_test_hooks() -> None:
    prod = port_ir(test_hooks=False)
    if "@wam_strnum_slice_alloc_fail" in prod or "@wam_strnum_slice_scan_count" in prod:
        raise SystemExit("FATAL: production A2e fragment leaked test hooks")
    if "test_hooks" in prod:
        raise SystemExit("FATAL: mustache test_hooks leaked into production IR")
    print("PRODUCTION_NO_TEST_HOOKS_OK")


def run_cap_overflow_scan_probes(
    scratch: Path, body: str
) -> tuple[list[int], list[int]]:
    """Overflow + cap+1 must return 2 with scan_count=0; exact cap may scan.

    Uses malloc for the exact-cap readable buffer; overflow/cap+1 use a
    1-byte object with oversized lengths that must fail before any load.
    """
    if "@wam_strnum_slice_scan_count" not in body:
        raise SystemExit("FATAL: test fragment missing scan counter")
    cap = WAM_STRNUM_SLICE_SCRATCH_CAP
    driver = f"""
declare i8* @memset(i8*, i32, i64)
@.x = private constant [1 x i8] c"x"
@.one = private constant [2 x i8] c"1\\00"
@.outfmt = private constant [4 x i8] c"%d\\0A\\00"
define i32 @main() {{
entry:
  %fmt = getelementptr [4 x i8], [4 x i8]* @.outfmt, i64 0, i64 0
  %xp = getelementptr [1 x i8], [1 x i8]* @.x, i64 0, i64 0
  %one = getelementptr [2 x i8], [2 x i8]* @.one, i64 0, i64 0

  ; probe_size_overflow: INT64_MAX lengths — must fail before scan
  store i64 0, i64* @wam_strnum_slice_scan_count
  %r0 = call i32 @wam_strnum_cmp_slices(i8* %xp, i64 {INT64_MAX}, i8* %xp, i64 {INT64_MAX})
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r0)
  %sc0 = load i64, i64* @wam_strnum_slice_scan_count
  %sci0 = trunc i64 %sc0 to i32
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %sci0)

  ; probe_cap_plus_1: need = CAP+1 — must fail before scan
  store i64 0, i64* @wam_strnum_slice_scan_count
  %r1 = call i32 @wam_strnum_cmp_slices(i8* %xp, i64 {cap - 1}, i8* null, i64 0)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r1)
  %sc1 = load i64, i64* @wam_strnum_slice_scan_count
  %sci1 = trunc i64 %sc1 to i32
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %sci1)

  ; probe_exact_cap: need = CAP with a real readable buffer
  %buf = call i8* @malloc(i64 {cap - 2})
  call i8* @memset(i8* %buf, i32 49, i64 {cap - 2})  ; fill with '1'
  store i64 0, i64* @wam_strnum_slice_scan_count
  %r2 = call i32 @wam_strnum_cmp_slices(i8* %buf, i64 {cap - 2}, i8* null, i64 0)
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %r2)
  %sc2 = load i64, i64* @wam_strnum_slice_scan_count
  %sci2 = trunc i64 %sc2 to i32
  call i32 (i8*, ...) @printf(i8* %fmt, i32 %sci2)
  call void @free(i8* %buf)
  ret i32 0
}}
"""
    mod = "\n".join([PORT_MOD, a2a_ir(), body, driver])
    nums = _clang_run(mod, scratch, "port_cap_probe")
    if len(nums) != 6:
        raise SystemExit(f"FATAL: cap probe count {len(nums)} != 6")
    return nums[0::2], nums[1::2]


def build_matrix_md(
    rows: list[str],
    agree: int,
    unpinned: int,
    pinned: int,
    api_ok: int,
) -> str:
    ver = subprocess.check_output(["gawk", "--version"], text=True).splitlines()[0]
    return "\n".join(
        [
            "# Stage A2e Phase-1: gawk vs hybrid `@wam_strnum_cmp_slices`",
            "",
            f"- gawk: `{ver}`",
            "- LC_ALL=C, no `-M`",
            "- Hybrid: `1454df8cd25a0325be3cf6f8ad300a2e89c652d4`",
            "- Slice operands always kind=1/1 into `@wam_strnum_cmp`",
            "- gawk side: always field-vs-field via raw stdin + `FS=:` (incl. embedded NUL)",
            "- Three-way sign for NaN: gawk `0` from `if < / else if > / else` means "
            "**unordered** (neither < nor >), not equality",
            "",
            "| label | typeof L/R | hybrid | gawk | status |",
            "|-------|------------|-------:|-----:|--------|",
            *rows,
            "",
            f"Agree={agree} UnpinnedDisagree={unpinned} "
            f"PinnedDisagree={pinned} API_fail_ok={api_ok}",
            "",
            "## Expected labels",
            "",
            *[f"- `{lab}`" for lab in CASE_LABELS],
            "",
        ]
    )


def characterize_signed_specials(hybrid_by_label: dict[str, int]) -> str:
    """Six-operator matrix, both orders, signed/case variants. No parity claim."""
    variants = [
        (b"+nan", "pnan"),
        (b"-nan", "nnan"),
        (b"NAN", "NAN"),
        (b"nan", "nan"),
        (b"+inf", "pinf"),
        (b"-inf", "ninf"),
        (b"-INF", "nINF"),
        (b"inf", "inf"),
    ]
    lines = [
        "# Stage A2e signed-special operator matrix (characterization only)",
        "",
        "Field spellings exercised (stdin `FS=:`): `+nan`, `-nan`, `NAN`, `nan`,",
        "`+inf`, `-inf`, `-INF`, `inf`, and `-inf` vs `-5`.",
        "",
        "Hybrid three-way sign cannot represent unordered NaN. Mapping a sign",
        "through `< <= == != >= >` is shown for transparency; **do not claim",
        "signed-special parity** from agreement of a collapsed sign.",
        "A2a `@wam_awk_numeric_start` policy is unchanged in A2e.",
        "",
        "| cell | op | order | typeof L/R | gawk_bool | hybrid_sign | hybrid_as_op | note |",
        "|------|----|-------|------------|-----------|------------:|:------------:|------|",
    ]
    # Pair each variant against b"1", plus -inf vs -5.
    pairs: list[tuple[str, bytes, bytes, str | None]] = []
    for raw, name in variants:
        pairs.append((name, raw, b"1", None))
    pairs.append(("ninf_vs_nm5", b"-inf", b"-5", "ninf_vs_nm5"))

    for name, left, right, href_label in pairs:
        href = None
        if href_label and href_label in hybrid_by_label:
            href = hybrid_by_label[href_label]
        elif f"{name}_vs_1" in hybrid_by_label:
            href = hybrid_by_label[f"{name}_vs_1"]
        for op in OPS:
            for order, a, b in (("LR", left, right), ("RL", right, left)):
                gbool, ta, tb = gawk_op_bool(a, b, op)
                note = ""
                if href is None:
                    hsign = "n/a"
                    hop = "n/a"
                    note = "no hybrid three-way cell"
                else:
                    # For RL, hybrid three-way was measured as left-vs-right only;
                    # invert sign for the reversed order.
                    sign = href if order == "LR" else -href
                    # Special-case: NaN unordered on gawk means three-way 0 is NOT eq.
                    hsign = str(sign)
                    hop = str(hybrid_sign_to_op(sign, op)).lower()
                    if ta == "strnum" and left in (b"+nan", b"-nan") and order == "LR":
                        if op == "==" and hop == "true" and not gbool:
                            note = "hybrid sign0≠gawk unordered"
                        elif op == "!=" and hop == "false" and gbool:
                            note = "hybrid sign0≠gawk unordered"
                    if left in (b"+inf", b"+nan", b"-nan") or (
                        left == b"-inf" and right == b"1" and href is not None
                    ):
                        # Mark inherited A2a rejection when hybrid lexical differs.
                        if name in ("pinf", "pnan", "nnan") and order == "LR":
                            if hop != str(gbool).lower():
                                note = (note + "; " if note else "") + "A2a reject/lexical"
                lines.append(
                    f"| `{name}` | `{op}` | {order} | {ta}/{tb} | "
                    f"{int(gbool)} | {hsign} | {hop} | {note} |"
                )
    lines.append("")
    return "\n".join(lines)


def parse_receipt_labels(md_text: str) -> set[str]:
    labs = set(re.findall(r"^- `([^`]+)`$", md_text, flags=re.M))
    if not labs:
        # fallback: table rows
        labs = set(re.findall(r"^\| `([^`]+)` \|", md_text, flags=re.M))
    return labs


def parse_receipt_summary(md_text: str) -> dict[str, int]:
    m = re.search(
        r"Agree=(\d+) UnpinnedDisagree=(\d+) PinnedDisagree=(\d+) API_fail_ok=(\d+)",
        md_text,
    )
    if not m:
        raise SystemExit("FATAL: receipt summary line missing")
    return {
        "agree": int(m.group(1)),
        "unpinned": int(m.group(2)),
        "pinned": int(m.group(3)),
        "api": int(m.group(4)),
    }


def ensure_regenerate_dir(outdir: Path) -> None:
    """Dot R2: --regenerate is exclusive — fresh dir, refuse existing receipt names."""
    if outdir.exists():
        if not outdir.is_dir():
            raise SystemExit(f"FATAL: --regenerate path exists and is not a directory: {outdir}")
        existing = {p.name for p in outdir.iterdir()}
        clash = sorted(existing & RECEIPT_NAMES)
        if clash:
            raise SystemExit(
                "FATAL: --regenerate DIR already contains receipt names "
                f"{clash}; pass a fresh empty directory"
            )
        if existing:
            raise SystemExit(
                "FATAL: --regenerate DIR must be empty/new; found "
                f"{sorted(existing)}"
            )
    else:
        outdir.mkdir(parents=True, exist_ok=False)


def run_port_mode() -> int:
    """Option-2 port vs gawk: refusals=2, remaining agrees, neg controls, RL order."""
    cases = cases_for_mode(True)
    print("MODE=port_option2")
    print("EVIDENCE_SCOPE=helper_level_only")
    print("DISTINCT_FROM=wam_atom_field_slice_and_field_cmp_routes")
    print("SLICE_KIND_FIXED=1_strnum_both")
    print("GAWK_PROVENANCE=field_vs_field_stdin_FS_colon")
    print(f"CASE_LABEL_COUNT={len(cases)}")
    print(f"PORT_REFUSAL_COUNT={len(EXPECTED_PORT_REFUSALS)}")
    print("PORT_REFUSAL_LABELS=" + ",".join(sorted(EXPECTED_PORT_REFUSALS)))
    assert_production_has_no_test_hooks()

    test_body = port_ir(test_hooks=True)
    if "@wam_strnum_slice_alloc_fail" not in test_body:
        print("FATAL: test fragment missing alloc-fail inject hook", file=sys.stderr)
        return 16
    if "@wam_strnum_slice_scan_count" not in test_body:
        print("FATAL: test fragment missing scan counter", file=sys.stderr)
        return 16

    with tempfile.TemporaryDirectory(prefix="a2e_port_") as td:
        scratch = Path(td)
        port_lr = run_port(cases, scratch, reverse=False, body=test_body)
        # Directly exercise RL order on the same cases (not sign-inference alone).
        port_rl = run_port(cases, scratch, reverse=True, body=test_body)
        neg_lr = run_port(PORT_NEG_CONTROLS, scratch, reverse=False, body=test_body)
        ws_lr = run_port(PORT_WS_REFUSALS, scratch, reverse=False, body=test_body, name="port_ws")

        # Cap / overflow must fail with scan_count==0 (no buffer reads).
        # exact_cap uses a real malloc'd buffer of CAP-2 bytes (not a 64KiB constant).
        probe_results, probe_scans = run_cap_overflow_scan_probes(scratch, test_body)

    if len(port_lr) != len(cases) or len(port_rl) != len(cases):
        print("FATAL: port result count mismatch", file=sys.stderr)
        return 4

    unexpected: list[str] = []
    refuse_ok = 0
    agree = 0
    api_ok = 0
    typeof_ok = 0
    rl_ok = 0

    for c, lr, rl in zip(cases, port_lr, port_rl):
        lab = c["label"]
        # RL: refusal (2) stays 2; comparison signs negate; 0 stays 0.
        if lr == 2:
            if rl != 2:
                unexpected.append(f"{lab}: RL expected refusal 2 got {rl}")
            else:
                rl_ok += 1
                print(f"PORT_RL_OK {lab} both=2")
        elif lr == 0:
            if rl != 0:
                unexpected.append(f"{lab}: RL expected 0 got {rl}")
            else:
                rl_ok += 1
                print(f"PORT_RL_OK {lab} both=0")
        else:
            if rl != -lr:
                unexpected.append(f"{lab}: RL expected {-lr} got {rl} (LR={lr})")
            else:
                rl_ok += 1
                print(f"PORT_RL_OK {lab} LR={lr} RL={rl}")

        if c["api_fail"]:
            if lr != c["api_expect"]:
                unexpected.append(
                    f"{lab}: api_fail expected port={c['api_expect']} got {lr}"
                )
            else:
                api_ok += 1
                print(f"API_FAIL_OK {lab} port={lr}")
            continue

        if lab in EXPECTED_PORT_REFUSALS:
            if lr != 2:
                unexpected.append(f"{lab}: expected port refusal 2 got {lr}")
            else:
                refuse_ok += 1
                print(f"REFUSAL_OK {lab} port=2")
            # typeof still checked for provenance
            gref, ta, tb = gawk_field_cmp(c["gawk_a"], c["gawk_b"])
            exp_t = c["expect_typeof"]
            if exp_t and (ta, tb) == exp_t:
                typeof_ok += 1
                print(f"TYPEOF_OK {lab} {ta}/{tb}")
            elif exp_t:
                unexpected.append(
                    f"{lab}: typeof got {ta}/{tb} want {exp_t[0]}/{exp_t[1]}"
                )
            continue

        gref, ta, tb = gawk_field_cmp(c["gawk_a"], c["gawk_b"])
        exp_t = c["expect_typeof"]
        if exp_t is None:
            unexpected.append(f"{lab}: missing expect_typeof")
            continue
        if (ta, tb) != exp_t:
            unexpected.append(
                f"{lab}: typeof got {ta}/{tb} want {exp_t[0]}/{exp_t[1]}"
            )
        else:
            typeof_ok += 1
            print(f"TYPEOF_OK {lab} {ta}/{tb}")
        if lr != gref:
            unexpected.append(f"{lab}: port={lr} gawk={gref} (expected agree)")
            print(f"DISAGREE {lab} port={lr} gawk={gref}")
        else:
            agree += 1
            print(f"AGREE_OK {lab} port={lr} gawk={gref}")

    # Negative controls: must equal gawk (no over-refusal).
    neg_ok = 0
    for c, lr in zip(PORT_NEG_CONTROLS, neg_lr):
        lab = c["label"]
        gref, ta, tb = gawk_field_cmp(c["gawk_a"], c["gawk_b"])
        if lr == 2:
            unexpected.append(f"{lab}: over-refused (port=2) gawk={gref}")
            print(f"OVER_REFUSE {lab}")
            continue
        if lr != gref:
            unexpected.append(f"{lab}: port={lr} gawk={gref}")
            continue
        neg_ok += 1
        print(f"NEGCTRL_OK {lab} port={lr} gawk={gref} typeof={ta}/{tb}")

    ws_ok = 0
    for c, lr in zip(PORT_WS_REFUSALS, ws_lr):
        lab = c["label"]
        if lr != 2:
            unexpected.append(f"{lab}: expected ws refusal 2 got {lr}")
            continue
        ws_ok += 1
        print(f"WS_REFUSAL_OK {lab} port=2")

    # Scan probe: overflow + cap+1 => result 2 and scan_count 0; exact cap may scan.
    if probe_results[0] != 2 or probe_scans[0] != 0:
        unexpected.append(
            f"probe_size_overflow result={probe_results[0]} scans={probe_scans[0]}"
        )
    else:
        print("NOSCAN_OK probe_size_overflow result=2 scans=0")
    if probe_results[1] != 2 or probe_scans[1] != 0:
        unexpected.append(
            f"probe_cap_plus_1 result={probe_results[1]} scans={probe_scans[1]}"
        )
    else:
        print("NOSCAN_OK probe_cap_plus_1 result=2 scans=0")
    if probe_results[2] == 2:
        unexpected.append("probe_exact_cap unexpectedly refused")
    elif probe_scans[2] < 1:
        unexpected.append(f"probe_exact_cap expected scans>=1 got {probe_scans[2]}")
    else:
        print(f"CAP_OK probe_exact_cap result={probe_results[2]} scans={probe_scans[2]}")

    # The investigation's 43 agrees minus 4 policy reclassifications = 39.
    expected_agree = 43 - len(EXPECTED_PORT_EXTRA_REFUSALS)
    print(f"AGREE_COUNT={agree}")
    print(f"REFUSAL_OK_COUNT={refuse_ok}")
    print(f"PINNED_REFUSAL_COUNT={len(EXPECTED_PINNED_DISAGREE)}")
    print(f"EXTRA_POLICY_REFUSAL_COUNT={len(EXPECTED_PORT_EXTRA_REFUSALS)}")
    print(f"API_FAIL_OK_COUNT={api_ok}")
    print(f"TYPEOF_OK_COUNT={typeof_ok}")
    print(f"PORT_RL_OK_COUNT={rl_ok}")
    print(f"NEGCTRL_OK_COUNT={neg_ok}")
    print(f"WS_REFUSAL_OK_COUNT={ws_ok}")
    print(f"EXPECTED_AGREE_COUNT={expected_agree}")

    for lab in sorted(EXPECTED_PINNED_DISAGREE):
        print(f"PINNED_REFUSAL_OK {lab}")

    if refuse_ok != len(EXPECTED_PORT_REFUSALS):
        unexpected.append(
            f"refusal count {refuse_ok} != {len(EXPECTED_PORT_REFUSALS)}"
        )
    if agree != expected_agree:
        unexpected.append(f"agree count {agree} != {expected_agree}")
    if api_ok != 6:
        unexpected.append(f"api_ok {api_ok} != 6")
    if neg_ok != len(PORT_NEG_CONTROLS):
        unexpected.append(f"negctrl {neg_ok} != {len(PORT_NEG_CONTROLS)}")
    if ws_ok != len(PORT_WS_REFUSALS):
        unexpected.append(f"ws_refuse {ws_ok} != {len(PORT_WS_REFUSALS)}")
    if rl_ok != len(cases):
        unexpected.append(f"rl_ok {rl_ok} != {len(cases)}")

    if unexpected:
        print("UNEXPECTED:")
        for u in unexpected:
            print(" ", u)
        return 1

    print("PORT_CHARACTERIZATION_OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--regenerate",
        metavar="DIR",
        help="write fresh receipts into DIR (must be empty/new; refuse existing receipt names)",
    )
    ap.add_argument(
        "--port",
        action="store_true",
        help="drive Option-2 product port instead of hybrid characterization",
    )
    args = ap.parse_args()

    for tool in ("clang", "gawk", "swipl"):
        if subprocess.call(["bash", "-lc", f"command -v {tool}"], stdout=subprocess.DEVNULL) != 0:
            print(f"FATAL: {tool} required", file=sys.stderr)
            return 2

    if args.port:
        if args.regenerate:
            print("FATAL: --port does not write hybrid receipts; omit --regenerate", file=sys.stderr)
            return 15
        return run_port_mode()

    print("EVIDENCE_SCOPE=helper_level_only")
    print("DISTINCT_FROM=wam_atom_field_slice_and_field_cmp_routes")
    print("SLICE_KIND_FIXED=1_strnum_both")
    print("GAWK_PROVENANCE=field_vs_field_stdin_FS_colon")
    print(f"CASE_LABEL_COUNT={len(CASE_LABELS)}")

    with tempfile.TemporaryDirectory(prefix="a2e_cmp_") as td:
        scratch = Path(td)
        hybrid = run_hybrid(CASES, scratch)
        # Direct RL exercise on hybrid (Dot R2): reverse operands for all cells.
        hybrid_rl = run_hybrid(CASES, scratch, reverse=True)

    if len(hybrid) != len(CASES):
        print(f"FATAL: result count {len(hybrid)} != cases {len(CASES)}", file=sys.stderr)
        return 4

    hybrid_by_label = {c["label"]: h for c, h in zip(CASES, hybrid)}

    # Discover disagreements to pin (closed set computed below).
    discovered: dict[str, tuple[int, int]] = {}
    agree = 0
    api_ok = 0
    unexpected: list[str] = []
    md_rows: list[str] = []
    typeof_ok = 0
    rl_ok = 0

    for c, href, hrl in zip(CASES, hybrid, hybrid_rl):
        lab = c["label"]
        if href == 2:
            if hrl != 2:
                unexpected.append(f"{lab}: hybrid RL expected 2 got {hrl}")
            else:
                rl_ok += 1
                print(f"HYBRID_RL_OK {lab} both=2")
        elif href == 0:
            if hrl != 0:
                unexpected.append(f"{lab}: hybrid RL expected 0 got {hrl}")
            else:
                rl_ok += 1
                print(f"HYBRID_RL_OK {lab} both=0")
        else:
            if hrl != -href:
                unexpected.append(f"{lab}: hybrid RL expected {-href} got {hrl}")
            else:
                rl_ok += 1
                print(f"HYBRID_RL_OK {lab} LR={href} RL={hrl}")

        if c["api_fail"]:
            if href != c["api_expect"]:
                unexpected.append(
                    f"{lab}: api_fail expected hybrid={c['api_expect']} got {href}"
                )
            else:
                api_ok += 1
                print(f"API_FAIL_OK {lab} hybrid={href}")
            md_rows.append(f"| `{lab}` | API fail | {href} | n/a | api |")
            continue

        gref, ta, tb = gawk_field_cmp(c["gawk_a"], c["gawk_b"])
        exp_t = c["expect_typeof"]
        if exp_t is None:
            unexpected.append(f"{lab}: missing expect_typeof")
            continue
        if (ta, tb) != exp_t:
            unexpected.append(
                f"{lab}: typeof got {ta}/{tb} want {exp_t[0]}/{exp_t[1]}"
            )
        else:
            typeof_ok += 1
            print(f"TYPEOF_OK {lab} {ta}/{tb}")

        status = "agree" if href == gref else "DISAGREE"
        md_rows.append(f"| `{lab}` | {ta}/{tb} | {href} | {gref} | {status} |")
        if href != gref:
            discovered[lab] = (href, gref)
            print(f"DISAGREE {lab} hybrid={href} gawk={gref} typeof={ta}/{tb}")
        else:
            agree += 1

    # Fail closed: discovered set must match the expected pin table exactly.
    global PINNED_DISAGREE
    PINNED_DISAGREE = dict(sorted(discovered.items()))
    if PINNED_DISAGREE != dict(sorted(EXPECTED_PINNED_DISAGREE.items())):
        unexpected.append(
            "pin set drift discovered="
            f"{PINNED_DISAGREE} expected={EXPECTED_PINNED_DISAGREE}"
        )
    pinned_n = len(PINNED_DISAGREE)
    unpinned = 0
    for lab, (href, gref) in PINNED_DISAGREE.items():
        print(f"DISAGREE_OK {lab} hybrid={href} gawk={gref}")

    md = build_matrix_md(md_rows, agree, unpinned, pinned_n, api_ok)
    specials_md = characterize_signed_specials(hybrid_by_label)
    gawk_ver = subprocess.check_output(["gawk", "--version"], text=True).splitlines()[0] + "\n"

    print(f"AGREE_COUNT={agree}")
    print(f"DISAGREE_COUNT={unpinned}")
    print(f"PINNED_DISAGREE_COUNT={pinned_n}")
    print(f"API_FAIL_OK_COUNT={api_ok}")
    print(f"TYPEOF_OK_COUNT={typeof_ok}")
    print(f"HYBRID_RL_OK_COUNT={rl_ok}")
    print("PINNED_DISAGREE_LABELS=" + ",".join(PINNED_DISAGREE.keys()))

    if rl_ok != len(CASES):
        unexpected.append(f"hybrid rl_ok {rl_ok} != {len(CASES)}")

    if unexpected:
        print("UNEXPECTED:")
        for u in unexpected:
            print(" ", u)
        return 1

    # Label presence: every expected case label must appear in the matrix text.
    missing = [lab for lab in CASE_LABELS if f"`{lab}`" not in md]
    if missing:
        print("MISSING_LABELS:", missing, file=sys.stderr)
        return 5

    if args.regenerate:
        outdir = Path(args.regenerate)
        ensure_regenerate_dir(outdir)
        # Exclusive create (mode 'x'): refuse if a name races into existence.
        for name, text in (
            ("phase1_gawk_vs_hybrid.md", md),
            ("phase1_signed_specials.md", specials_md),
            ("gawk_version.txt", gawk_ver),
        ):
            path = outdir / name
            try:
                with open(path, "x", encoding="utf-8") as fh:
                    fh.write(text)
            except FileExistsError as exc:
                raise SystemExit(
                    f"FATAL: --regenerate refused existing name {path}"
                ) from exc
        print(f"REGENERATED dir={outdir}")
        print("CHARACTERIZATION_OK")
        return 0

    # Read-only: verify against committed receipts.
    if not RECEIPT_MD.is_file() or not RECEIPT_SPECIALS.is_file() or not RECEIPT_GAWK_VER.is_file():
        print(
            "FATAL: committed receipts missing; run with "
            f"--regenerate <fresh-empty-dir> once to refresh",
            file=sys.stderr,
        )
        return 6

    committed = RECEIPT_MD.read_text()
    committed_labs = parse_receipt_labels(committed)
    expected_labs = set(CASE_LABELS)
    if committed_labs != expected_labs:
        only_c = sorted(committed_labs - expected_labs)
        only_e = sorted(expected_labs - committed_labs)
        print(f"FATAL: receipt labels drift only_committed={only_c} only_expected={only_e}", file=sys.stderr)
        return 7

    summary = parse_receipt_summary(committed)
    if (
        summary["agree"] != agree
        or summary["pinned"] != pinned_n
        or summary["api"] != api_ok
        or summary["unpinned"] != unpinned
    ):
        print(
            f"FATAL: receipt summary drift live=({agree},{unpinned},{pinned_n},{api_ok}) "
            f"committed={summary}",
            file=sys.stderr,
        )
        return 8

    # Spot-check pinned cells appear as DISAGREE in committed matrix.
    for lab in PINNED_DISAGREE:
        if f"`{lab}`" not in committed or "DISAGREE" not in committed:
            print(f"FATAL: pinned label {lab} missing DISAGREE in receipt", file=sys.stderr)
            return 9
        # stronger: the row itself
        row_ok = any(
            line.startswith(f"| `{lab}` |") and "DISAGREE" in line
            for line in committed.splitlines()
        )
        if not row_ok:
            print(f"FATAL: pinned row {lab} not DISAGREE in receipt", file=sys.stderr)
            return 9

    if RECEIPT_GAWK_VER.read_text() != gawk_ver:
        print(
            f"FATAL: gawk_version.txt drift live={gawk_ver!r} "
            f"committed={RECEIPT_GAWK_VER.read_text()!r}",
            file=sys.stderr,
        )
        return 10

    # Signed-specials receipt must exist and mention six ops + unordered note.
    sp = RECEIPT_SPECIALS.read_text()
    for needle in (
        "unordered",
        "`<`",
        "`<=`",
        "`==`",
        "`!=`",
        "`>=`",
        "`>`",
        "`-inf`",
        "`+nan`",
        "`-INF`",
        "`-nan`",
        "vs `-5`",
    ):
        if needle not in sp:
            print(f"FATAL: signed-specials receipt missing {needle!r}", file=sys.stderr)
            return 11

    # Live specials MD should match committed (byte compare of regenerated content).
    if sp != specials_md:
        # Allow regenerating content drift detection
        print(
            "FATAL: phase1_signed_specials.md drift vs live characterization; "
            "re-run with --regenerate <fresh-empty-dir>",
            file=sys.stderr,
        )
        return 12

    if committed != md:
        print(
            "FATAL: phase1_gawk_vs_hybrid.md drift vs live characterization; "
            "re-run with --regenerate <fresh-empty-dir>",
            file=sys.stderr,
        )
        return 13

    print("RECEIPT_OK read-only verification against committed fixtures")
    print("CHARACTERIZATION_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
