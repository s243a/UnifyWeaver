#!/usr/bin/env python3
"""Compare Stage A1 awk-fatal define bodies: hybrid fixture vs ported mustache."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HYBRID = Path(__file__).with_name("hybrid_awk_fatal_checks.ll")
PORT = ROOT / "templates/targets/llvm_wam/runtime/awk_fatal_checks.ll.mustache"
NAMES = [
    "wam_awk_field_index_checked",
    "wam_awk_divisor_checked",
    "wam_awk_divisor_checked_i64",
    "wam_awk_div_zero_fatal",
]


def defs(text: str) -> dict[str, str]:
    out = {}
    for m in re.finditer(
        r"define\s+[^\n]*?@([A-Za-z0-9_]+)\s*\([^\)]*\)\s*\{.*?\n\}",
        text,
        re.S,
    ):
        name = m.group(1)
        if name in NAMES:
            out[name] = re.sub(r"\s+", " ", m.group(0)).strip()
    return out


def main() -> int:
    h = defs(HYBRID.read_text())
    p = defs(PORT.read_text())
    missing = [n for n in NAMES if n not in h or n not in p]
    if missing:
        print("MISSING", missing, file=sys.stderr)
        return 1
    diffs = [n for n in NAMES if h[n] != p[n]]
    if diffs:
        for n in diffs:
            print("DIFF", n, file=sys.stderr)
            print(" hybrid:", h[n][:160], file=sys.stderr)
            print(" port  :", p[n][:160], file=sys.stderr)
        return 1
    print("IDENTICAL", ",".join(NAMES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
