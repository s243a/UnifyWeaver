#!/usr/bin/env python3
"""Pinned Stage A2e Phase-1 characterization: hybrid @wam_strnum_cmp_slices vs gawk.

Helper-level evidence only: drives the hybrid helper body
(tests/fixtures/plawk_stage_a2e/hybrid_awk_strnum_cmp_slices.ll) plus the
already-ported A2a @wam_strnum_cmp cluster. Distinct from field extractors
(@wam_atom_field_*), which are out of Stage A2e scope.

Caller provenance for slices is fixed by the hybrid body: both operands are
passed to @wam_strnum_cmp as kind=1 (input-derived strnum). Live gawk probes
use field-vs-field ($1 OP $2) under LC_ALL=C without -M, with typeof asserted.

Slice edges covered explicitly: empty (null+0 / ptr+0), exact end of a larger
buffer (non-NUL-terminated view), one-past / negative / null+nonzero (API fail
→ 2), and embedded NUL (length-aware vs C-string stop).

Run from repo root:
  python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIX = Path(__file__).resolve().parent
HYBRID_LL = FIX / "hybrid_awk_strnum_cmp_slices.ll"

POW53 = 2**53
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)

# Cases that are expected to disagree (hybrid, gawk). Filled after first run if
# any appear; start empty and fail closed on unexpected mismatches.
PINNED_DISAGREE: dict[str, tuple[int, int]] = {
    # Signed specials: gawk typeof=strnum; hybrid @wam_awk_numeric_start rejects
    # leading "+inf"/"+nan" (inherited A2a divergence). Lexical "+..." vs "1".
    "pinf_vs_1": (-1, 1),
    "pnan_vs_1": (-1, 0),
    # Embedded NUL: hybrid NUL-terminates then uses C strtod/strcmp (stops at
    # first NUL). gawk length-aware strings keep bytes after NUL. Silent wrong
    # on the hybrid path for ptr+len inputs containing NUL.
    "embed_nul_12_3_vs_12": (0, 1),
    "embed_nul_ab_c_vs_ab": (0, 1),
}

# API-only cells: hybrid returns reserved 2; no gawk analogue. Tracked separately.
API_FAIL_LABELS: set[str] = set()


HYBRID_MOD = """
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)
declare i8* @realloc(i8*, i64)
declare void @llvm.memcpy.p0i8.p0i8.i64(i8*, i8*, i64, i1)
declare i32 @printf(i8*, ...)
"""


def gawk_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    return env


def cases() -> list[dict]:
    """Each case: label, a_bytes, a_len_mode, b_bytes, b_len_mode, gawk_left, gawk_right.

    len_mode:
      'full'     -- use len(bytes)
      'zero'     -- length 0 (ptr may still be non-null)
      'nullzero' -- null pointer + length 0
      'nullnz'   -- null pointer + nonzero length (API fail)
      'neg'      -- negative length (API fail)
      'prefixN'  -- use first N bytes of the buffer (non-NUL-terminated view)
    """
    out: list[dict] = []

    def add(
        label: str,
        a: bytes,
        b: bytes,
        *,
        a_mode: str = "full",
        b_mode: str = "full",
        gawk_a: str | None = None,
        gawk_b: str | None = None,
        api_fail: bool = False,
    ) -> None:
        out.append(
            {
                "label": label,
                "a": a,
                "b": b,
                "a_mode": a_mode,
                "b_mode": b_mode,
                "gawk_a": gawk_a if gawk_a is not None else a.decode("latin1"),
                "gawk_b": gawk_b if gawk_b is not None else b.decode("latin1"),
                "api_fail": api_fail,
            }
        )

    # Controls: numeric / lexical / empty
    add("ctrl_num_gt", b"10", b"9")
    add("ctrl_num_eq", b"10", b"10.0")
    add("ctrl_num_lt", b"9", b"10")
    add("ctrl_lex_lt", b"abc", b"abd")
    add("ctrl_lex_gt", b"abd", b"abc")
    add("ctrl_lex_eq", b"abc", b"abc")
    add("ctrl_mixed_num_lex", b"10", b"9x")  # one looks numeric, one not -> lexical
    add("ctrl_both_nonnum", b"9x", b"10")

    # Empty / length-0 edges
    add("empty_null_vs_null", b"", b"", a_mode="nullzero", b_mode="nullzero", gawk_a="", gawk_b="")
    add("empty_ptr0_vs_ptr0", b"", b"", a_mode="zero", b_mode="zero", gawk_a="", gawk_b="")
    add("empty_vs_zero", b"", b"0", a_mode="nullzero", gawk_a="", gawk_b="0")
    add("zero_vs_empty", b"0", b"", b_mode="nullzero", gawk_a="0", gawk_b="")
    add("empty_vs_x", b"", b"x", a_mode="nullzero", gawk_a="", gawk_b="x")

    # Exact-end / prefix views into larger buffers (non-NUL-terminated)
    add(
        "prefix3_of_12345_vs_123",
        b"12345",
        b"123",
        a_mode="prefix3",
        gawk_a="123",
        gawk_b="123",
    )
    add(
        "prefix2_of_10x_vs_10",
        b"10x",
        b"10",
        a_mode="prefix2",
        gawk_a="10",
        gawk_b="10",
    )
    add(
        "prefix0_of_abc_vs_empty",
        b"abc",
        b"",
        a_mode="prefix0",
        b_mode="nullzero",
        gawk_a="",
        gawk_b="",
    )

    # Boundaries around 2^53 (both operands kind=1 strnum via slices)
    for mag, name in [
        (POW53 - 1, "2p53m1"),
        (POW53, "2p53"),
        (POW53 + 1, "2p53p1"),
        (POW53 + 2, "2p53p2"),
    ]:
        s = str(mag).encode()
        add(f"eq_{name}", s, s)
    add("2p53p1_vs_2p53", str(POW53 + 1).encode(), str(POW53).encode())
    add("2p53_vs_2p53p1", str(POW53).encode(), str(POW53 + 1).encode())
    add("2p53p1_vs_2p53p2", str(POW53 + 1).encode(), str(POW53 + 2).encode())

    # INT64 / 2^63 spellings as field text (numeric when wholly numeric)
    add("imax_eq", str(INT64_MAX).encode(), str(INT64_MAX).encode())
    add("imin_eq", str(INT64_MIN).encode(), str(INT64_MIN).encode())
    add("imax_vs_imaxm1", str(INT64_MAX).encode(), str(INT64_MAX - 1).encode())
    add("two63_vs_imax", str(2**63).encode(), str(INT64_MAX).encode())

    # Signed zero / specials
    add("negzero_vs_zero", b"-0", b"0")
    add("poszero_vs_negzero", b"0", b"-0")
    add("inf_vs_1", b"inf", b"1")
    add("pinf_vs_1", b"+inf", b"1")
    add("ninf_vs_1", b"-inf", b"1")
    add("nan_vs_1", b"nan", b"1")
    add("pnan_vs_1", b"+nan", b"1")

    # Embedded NUL (latin1). gawk length-aware; hybrid C-string stops at NUL.
    add(
        "embed_nul_12_3_vs_12",
        b"12\x003",
        b"12",
        gawk_a="12\x003",
        gawk_b="12",
    )
    add(
        "embed_nul_ab_c_vs_ab",
        b"ab\x00c",
        b"ab",
        gawk_a="ab\x00c",
        gawk_b="ab",
    )
    add(
        "embed_nul_eq_both",
        b"12\x003",
        b"12\x003",
        gawk_a="12\x003",
        gawk_b="12\x003",
    )

    # API failure modes (hybrid returns 2)
    add("api_null_nz_a", b"x", b"y", a_mode="nullnz", api_fail=True, gawk_a="x", gawk_b="y")
    add("api_null_nz_b", b"x", b"y", b_mode="nullnz", api_fail=True, gawk_a="x", gawk_b="y")
    add("api_neg_a", b"x", b"y", a_mode="neg", api_fail=True, gawk_a="x", gawk_b="y")
    add("api_neg_b", b"x", b"y", b_mode="neg", api_fail=True, gawk_a="x", gawk_b="y")

    return out


CASES = cases()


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


def resolve_len(buf: bytes, mode: str) -> tuple[str, int]:
    """Return (ptr_expr_kind, length) description for driver generation."""
    if mode == "full":
        return "buf", len(buf)
    if mode == "zero":
        return "buf", 0
    if mode == "nullzero":
        return "null", 0
    if mode == "nullnz":
        return "null", max(len(buf), 1)
    if mode == "neg":
        return "buf", -1
    if mode.startswith("prefix"):
        n = int(mode[len("prefix") :])
        return "buf", n
    raise ValueError(mode)


def build_driver(cs: list[dict]) -> str:
    lines = ['@.outfmt = private constant [4 x i8] c"%d\\0A\\00"']
    # Materialize backing buffers (always non-empty placeholder for null modes).
    for i, c in enumerate(cs):
        for side, key in (("a", "a"), ("b", "b")):
            raw = c[key] if c[key] else b"\0"
            # Ensure at least 1 byte so getelementptr types are valid when mode uses buf.
            if not c[key]:
                raw = b"\0"
            esc = "".join(f"\\{b:02X}" for b in raw)
            n = len(raw)
            lines.append(f'@{side}.{i} = private constant [{n} x i8] c"{esc}"')
    lines.append("define i32 @main() {")
    lines.append("entry:")
    for i, c in enumerate(cs):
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
        lines.append(
            f"  %r{i} = call i32 @wam_strnum_cmp_slices(i8* %ap{i}, i64 %al{i}, i8* %bp{i}, i64 %bl{i})"
        )
        lines.append(
            f"  %f{i} = getelementptr [4 x i8], [4 x i8]* @.outfmt, i64 0, i64 0"
        )
        lines.append(f"  call i32 (i8*, ...) @printf(i8* %f{i}, i32 %r{i})")
    lines.append("  ret i32 0")
    lines.append("}")
    return "\n".join(lines)


def gawk_field_cmp(left: str, right: str) -> tuple[int, str, str]:
    """Field-vs-field compare with typeof assertions. FS=: so empties work."""
    env = gawk_env()
    # Encode possibly-NUL-containing strings via -v is unsafe; use a small
    # BEGIN program that builds strings from hex escapes when needed.
    if "\x00" in left or "\x00" in right:

        def lit(s: str) -> str:
            parts = []
            buf = ""
            for ch in s:
                if ch == "\x00":
                    if buf:
                        parts.append(f'"{_escape(buf)}"')
                        buf = ""
                    parts.append('"\\0"')
                else:
                    buf += ch
            if buf:
                parts.append(f'"{_escape(buf)}"')
            return " ".join(parts) if parts else '""'

        prog = f"""BEGIN {{
  a = {lit(left)};
  b = {lit(right)};
  printf "%s|%s|", typeof(a), typeof(b);
  if (a < b) print -1; else if (a > b) print 1; else print 0;
}}"""
        p = subprocess.run(["gawk", prog], capture_output=True, text=True, env=env, check=True)
    else:
        prog = r'{ printf "%s|%s|", typeof($1), typeof($2); if ($1 < $2) print -1; else if ($1 > $2) print 1; else print 0 }'
        inp = f"{left}:{right}\n"
        p = subprocess.run(
            ["gawk", "-F:", prog],
            input=inp,
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
    line = p.stdout.strip()
    ta, rest = line.split("|", 1)
    tb, cmp_s = rest.split("|", 1)
    return int(cmp_s), ta, tb


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def provenance_probes() -> None:
    env = gawk_env()
    prog = r'{ printf "L=%s R=%s\n", typeof($1), typeof($2) }'
    for left, right, el, er in (
        ("10", "9", "strnum", "strnum"),
        ("abc", "abd", "string", "string"),
        ("10", "9x", "strnum", "string"),
        ("9007199254740993", "9007199254740992", "strnum", "strnum"),
    ):
        p = subprocess.run(
            ["gawk", "-F:", prog],
            input=f"{left}:{right}\n",
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        want = f"L={el} R={er}"
        got = p.stdout.strip()
        if got != want:
            raise SystemExit(f"PROVENANCE FAIL {left!r}/{right!r}: {got} want {want}")
        print(f"PROVENANCE_OK {left!r}/{right!r} {got}")


def main() -> int:
    for tool in ("clang", "gawk", "swipl"):
        if subprocess.call(["bash", "-lc", f"command -v {tool}"], stdout=subprocess.DEVNULL) != 0:
            print(f"FATAL: {tool} required", file=sys.stderr)
            return 2

    print("EVIDENCE_SCOPE=helper_level_only")
    print("DISTINCT_FROM=wam_atom_field_slice_and_field_cmp_routes")
    print("SLICE_KIND_FIXED=1_strnum_both")
    provenance_probes()

    body = HYBRID_LL.read_text()
    if "@wam_strnum_cmp_slices" not in body:
        print("FATAL: hybrid fixture missing define", file=sys.stderr)
        return 2

    mod = "\n".join([HYBRID_MOD, a2a_ir(), body, build_driver(CASES)])
    with tempfile.TemporaryDirectory(prefix="a2e_cmp_") as td:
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
            # keep ll for debug
            Path("/tmp/a2e_fail.ll").write_text(mod)
            print("wrote /tmp/a2e_fail.ll", file=sys.stderr)
            return 3
        env = gawk_env()
        r = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env, check=True)
        hybrid = [int(x) for x in r.stdout.splitlines() if x != ""]

    if len(hybrid) != len(CASES):
        print(f"FATAL: result count {len(hybrid)} != cases {len(CASES)}", file=sys.stderr)
        return 4

    agree = 0
    disagree_rows: list[str] = []
    api_ok = 0
    unexpected: list[str] = []
    md_rows: list[str] = []

    for c, href in zip(CASES, hybrid):
        lab = c["label"]
        if c["api_fail"]:
            API_FAIL_LABELS.add(lab)
            if href != 2:
                unexpected.append(f"{lab}: api_fail expected hybrid=2 got {href}")
            else:
                api_ok += 1
                print(f"API_FAIL_OK {lab} hybrid=2")
            md_rows.append(f"| `{lab}` | API fail | {href} | n/a | api |")
            continue

        gref, ta, tb = gawk_field_cmp(c["gawk_a"], c["gawk_b"])
        status = "agree" if href == gref else "DISAGREE"
        md_rows.append(
            f"| `{lab}` | {ta}/{tb} | {href} | {gref} | {status} |"
        )
        if lab in PINNED_DISAGREE:
            exp_h, exp_g = PINNED_DISAGREE[lab]
            if (href, gref) != (exp_h, exp_g):
                unexpected.append(
                    f"{lab}: pinned {exp_h}/{exp_g} got {href}/{gref}"
                )
            else:
                print(f"DISAGREE_OK {lab} hybrid={href} gawk={gref} typeof={ta}/{tb}")
            continue
        if href != gref:
            disagree_rows.append(
                f"{lab}: hybrid={href} gawk={gref} typeof={ta}/{tb} "
                f"A={c['gawk_a']!r} B={c['gawk_b']!r}"
            )
            print(f"DISAGREE {lab} hybrid={href} gawk={gref} typeof={ta}/{tb}")
        else:
            agree += 1

    # Write matrix markdown
    md = [
        "# Stage A2e Phase-1: gawk vs hybrid `@wam_strnum_cmp_slices`",
        "",
        f"- gawk: `{subprocess.check_output(['gawk','--version'], text=True).splitlines()[0]}`",
        "- LC_ALL=C, no `-M`",
        "- Hybrid: `1454df8cd25a0325be3cf6f8ad300a2e89c652d4`",
        "- Slice operands always kind=1 into `@wam_strnum_cmp`",
        "",
        "| label | typeof L/R | hybrid | gawk | status |",
        "|-------|------------|-------:|-----:|--------|",
        *md_rows,
        "",
        f"Agree={agree} UnpinnedDisagree={len(disagree_rows)} "
        f"PinnedDisagree={len(PINNED_DISAGREE)} API_fail_ok={api_ok}",
        "",
    ]
    (FIX / "phase1_gawk_vs_hybrid.md").write_text("\n".join(md) + "\n")
    (FIX / "gawk_version.txt").write_text(
        subprocess.check_output(["gawk", "--version"], text=True).splitlines()[0] + "\n"
    )

    print(f"AGREE_COUNT={agree}")
    print(f"DISAGREE_COUNT={len(disagree_rows)}")
    print(f"API_FAIL_OK_COUNT={api_ok}")
    print(f"PINNED_DISAGREE_COUNT={len(PINNED_DISAGREE)}")
    if disagree_rows:
        print("UNPINNED_DISAGREEMENTS:")
        for u in disagree_rows:
            print(" ", u)
    if unexpected:
        print("UNEXPECTED:")
        for u in unexpected:
            print(" ", u)
        return 1
    if disagree_rows:
        print("CHARACTERIZATION_HAS_UNPINNED_DISAGREE")
        return 10
    print("CHARACTERIZATION_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
