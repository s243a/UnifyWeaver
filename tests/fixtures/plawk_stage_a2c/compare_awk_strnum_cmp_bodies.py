#!/usr/bin/env python3
"""Compare Stage A2c @wam_strnum_cmp_double bodies: hybrid fixture vs port.

Expects a deliberate DEVIATION only in the cd.lexical block (64-byte
snprintf via @wam_awk_num_fmt -> 400-byte @wam_awk_num_text). All other
instructions must match after whitespace normalization.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HYBRID = Path(__file__).with_name("hybrid_awk_strnum_cmp_double.ll")
PORT = ROOT / "templates/targets/llvm_wam/runtime/awk_strnum_cmp_double.ll.mustache"
NAME = "wam_strnum_cmp_double"


def extract_define(text: str, name: str) -> str:
    m = re.search(
        rf"define\s+[^\n]*?@{re.escape(name)}\s*\([^\)]*\)\s*\{{.*?\n\}}",
        text,
        re.S,
    )
    if not m:
        raise SystemExit(f"MISSING define @{name}")
    return m.group(0)


def normalize(body: str) -> str:
    # Drop pure comment lines / trailing comment tails for instruction compare.
    lines = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        # Strip end-of-line comments.
        if ";" in s:
            s = s.split(";", 1)[0].rstrip()
        if s:
            lines.append(re.sub(r"\s+", " ", s))
    return "\n".join(lines)


def split_blocks(norm: str) -> dict[str, list[str]]:
    """Map label -> instruction lines (excluding the label itself)."""
    blocks: dict[str, list[str]] = {"__pre__": []}
    cur = "__pre__"
    for line in norm.splitlines():
        if line.endswith(":") and " " not in line and line.startswith(("cd.", "entry")):
            cur = line[:-1]
            blocks.setdefault(cur, [])
            continue
        if line.startswith("define "):
            continue
        if line == "}":
            continue
        blocks.setdefault(cur, []).append(line)
    return blocks


def main() -> int:
    h = normalize(extract_define(HYBRID.read_text(), NAME))
    p = normalize(extract_define(PORT.read_text(), NAME))
    hb = split_blocks(h)
    pb = split_blocks(p)

    # Labels must match.
    if set(hb) != set(pb):
        print("LABEL_SET_DIFF", sorted(set(hb) ^ set(pb)), file=sys.stderr)
        return 1

    identical = []
    for lab in sorted(hb):
        if lab == "cd.lexical":
            continue
        if hb[lab] != pb[lab]:
            print("UNEXPECTED_DIFF", lab, file=sys.stderr)
            print(" hybrid:", hb[lab], file=sys.stderr)
            print(" port  :", pb[lab], file=sys.stderr)
            return 1
        identical.append(lab)

    # Document the expected lexical deviation.
    print("IDENTICAL_BLOCKS", ",".join(identical))
    print("DEVIATION_BLOCK cd.lexical")
    print("HYBRID_LEXICAL:")
    for line in hb["cd.lexical"]:
        print(" ", line)
    print("PORT_LEXICAL:")
    for line in pb["cd.lexical"]:
        print(" ", line)

    # Sanity: hybrid uses 64 + num_fmt; port uses 400 + num_text.
    h_join = "\n".join(hb["cd.lexical"])
    p_join = "\n".join(pb["cd.lexical"])
    if "alloca [64 x i8]" not in h_join or "i64 64" not in h_join:
        print("FATAL: hybrid lexical missing 64-byte path", file=sys.stderr)
        return 1
    if "@wam_awk_num_fmt" not in h_join:
        print("FATAL: hybrid lexical missing @wam_awk_num_fmt", file=sys.stderr)
        return 1
    if "alloca [400 x i8]" not in p_join or "@wam_awk_num_text" not in p_join:
        print("FATAL: port lexical missing 400-byte @wam_awk_num_text path", file=sys.stderr)
        return 1
    if "@wam_awk_num_fmt" in p_join or "i64 64" in p_join:
        print("FATAL: port lexical still references hybrid 64/num_fmt path", file=sys.stderr)
        return 1
    print("DEVIATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
