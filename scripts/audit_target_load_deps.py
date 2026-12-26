#!/usr/bin/env python3
"""Static audit of target load edges under src/unifyweaver/targets/.

Compares discovered literal use_module/reexport/consult/ensure_loaded/include
edges (including nested helper files) against declarations in
src/unifyweaver/core/target_load_deps.pl.

- Peer *_target → *_target edges ↔ target_module_depends/2
- Nested helper relative paths ↔ target_module_nested_depends/2
- library(...), ../core, ../bindings, ../sources classified as retained shared
  (not required in the targets-only dep list)

Exit 0 on match + cycle-free; exit 1 on mismatch.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGETS = REPO / "src" / "unifyweaver" / "targets"
DEPS_PL = REPO / "src" / "unifyweaver" / "core" / "target_load_deps.pl"

LOAD_RE = re.compile(
    r":-\s*(?:use_module|reexport|consult|ensure_loaded)\s*\(\s*"
    r"(?:'([^']+)'|\"([^\"]+)\"|(library\([^)]+\))|([a-zA-Z_][a-zA-Z0-9_./]*))",
    re.MULTILINE,
)
INCLUDE_RE = re.compile(
    r":-\s*include\s*\(\s*(?:'([^']+)'|\"([^\"]+)\"|([a-zA-Z_][a-zA-Z0-9_./]*))\s*\)",
    re.MULTILINE,
)
DEPENDS_RE = re.compile(
    r"target_module_depends\(\s*([a-zA-Z0-9_]+)\s*,\s*\[([^\]]*)\]\s*\)\s*\."
)
NESTED_RE = re.compile(
    r"target_module_nested_depends\(\s*([a-zA-Z0-9_]+)\s*,\s*\[([^\]]*)\]\s*\)\s*\.",
    re.MULTILINE,
)


def strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        lines.append(line)
    return "\n".join(lines)


def classify(arg: str) -> tuple[str, str]:
    """Return (kind, normalized) where kind is peer|helper|shared."""
    arg = arg.strip()
    if arg.startswith("library("):
        return "shared", arg
    # ../targets/foo → treat as in-package
    for prefix in ("../targets/", "./"):
        if arg.startswith(prefix):
            arg = arg[len(prefix) :]
            break
    if arg.startswith("../") or arg.startswith("../../"):
        return "shared", arg
    if arg.endswith(".pl"):
        arg = arg[: -len(".pl")]
    base = arg.split("/")[-1]
    if base.endswith("_target") and re.fullmatch(r"[a-zA-Z0-9_]+_target", base):
        return "peer", base
    return "helper", arg


def resolve_helper(from_rel: str, arg: str) -> str:
    arg = arg[:-3] if arg.endswith(".pl") else arg
    if arg.startswith("./"):
        arg = arg[2:]
    parent = "/".join(from_rel.split("/")[:-1])
    cand = arg
    if "/" not in arg and parent:
        nested = f"{parent}/{arg}"
        if (TARGETS / f"{nested}.pl").exists():
            return nested
        if (TARGETS / f"{arg}.pl").exists():
            return arg
        return nested
    return cand


def iter_load_args(text: str):
    for m in list(LOAD_RE.finditer(text)) + list(INCLUDE_RE.finditer(text)):
        arg = next(g for g in m.groups() if g is not None)
        yield arg


def discover() -> tuple[set[tuple[str, str]], dict[str, set[str]]]:
    peer_edges: set[tuple[str, str]] = set()
    nested: dict[str, set[str]] = defaultdict(set)
    queue: list[tuple[str, str]] = []  # (root_target_mod, helper_rel)

    for path in sorted(TARGETS.glob("*_target.pl")):
        if path.stem.startswith("test_"):
            continue
        text = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        for arg in iter_load_args(text):
            kind, norm = classify(arg)
            if kind == "peer" and norm != path.stem:
                peer_edges.add((path.stem, norm))
            elif kind == "helper":
                nested[path.stem].add(norm)
                queue.append((path.stem, norm))

    # wam_target special: '../targets/wam_text_parser' becomes helper wam_text_parser
    # (already handled by ../targets/ strip above when present)

    seen: set[tuple[str, str]] = set()
    while queue:
        root, rel = queue.pop()
        key = (root, rel)
        if key in seen:
            continue
        seen.add(key)
        p = TARGETS / f"{rel}.pl"
        if not p.exists():
            continue
        text = strip_comments(p.read_text(encoding="utf-8", errors="replace"))
        for arg in iter_load_args(text):
            kind, norm = classify(arg)
            if kind == "peer" and norm != root:
                peer_edges.add((root, norm))
            elif kind == "helper":
                rel2 = resolve_helper(rel, norm)
                nested[root].add(rel2)
                queue.append((root, rel2))

    return peer_edges, nested


def declared_peers() -> set[tuple[str, str]]:
    text = DEPS_PL.read_text(encoding="utf-8")
    edges: set[tuple[str, str]] = set()
    for m in DEPENDS_RE.finditer(text):
        frm = m.group(1)
        raw = m.group(2)
        deps = [d.strip() for d in raw.split(",") if d.strip()]
        for d in deps:
            edges.add((frm, d))
    return edges


def declared_nested() -> dict[str, set[str]]:
    text = DEPS_PL.read_text(encoding="utf-8")
    out: dict[str, set[str]] = defaultdict(set)
    for m in NESTED_RE.finditer(text):
        frm = m.group(1)
        raw = m.group(2)
        # entries are 'path' atoms
        for item in re.findall(r"'([^']+)'", raw):
            out[frm].add(item)
    return out


def find_cycle(edges: set[tuple[str, str]]) -> list[str] | None:
    graph: dict[str, list[str]] = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
    visiting: set[str] = set()
    done: set[str] = set()
    stack: list[str] = []

    def dfs(n: str) -> list[str] | None:
        visiting.add(n)
        stack.append(n)
        for m in graph.get(n, []):
            if m in visiting:
                i = stack.index(m)
                return stack[i:] + [m]
            if m not in done:
                c = dfs(m)
                if c:
                    return c
        stack.pop()
        visiting.remove(n)
        done.add(n)
        return None

    for n in list(graph):
        if n not in done:
            c = dfs(n)
            if c:
                return c
    return None


def main() -> int:
    found_peers, found_nested = discover()
    declared = declared_peers()
    declared_n = declared_nested()
    ok = True

    missing = sorted(found_peers - declared)
    extra = sorted(declared - found_peers)
    if missing or extra:
        ok = False
        print("FAIL: target_module_depends mismatch", file=sys.stderr)
        if missing:
            print(f"  Missing from declared deps: {missing}", file=sys.stderr)
        if extra:
            print(f"  Declared but not found in audit: {extra}", file=sys.stderr)
    else:
        print(f"OK: target_module_depends matches static audit ({len(found_peers)} edges)")

    # Nested: every discovered helper must be declared; extras are allowed only
    # if they exist on disk (conservative retain). Missing declarations fail.
    nested_missing = []
    for mod, helpers in sorted(found_nested.items()):
        for h in sorted(helpers):
            if h not in declared_n.get(mod, set()):
                nested_missing.append((mod, h))
    if nested_missing:
        ok = False
        print("FAIL: target_module_nested_depends missing helpers", file=sys.stderr)
        for mod, h in nested_missing:
            print(f"  {mod}: {h}", file=sys.stderr)
    else:
        n_edges = sum(len(v) for v in found_nested.values())
        print(f"OK: nested helpers covered ({n_edges} discovered edges)")

    # Declared nested helpers that do not exist on disk
    for mod, helpers in sorted(declared_n.items()):
        for h in sorted(helpers):
            if not (TARGETS / f"{h}.pl").exists() and not (TARGETS / h).exists():
                ok = False
                print(
                    f"FAIL: declared nested helper missing on disk: {mod} -> {h}",
                    file=sys.stderr,
                )

    cycle = find_cycle(declared)
    if cycle:
        ok = False
        print(f"FAIL: cycle in declared deps: {cycle}", file=sys.stderr)
    else:
        print("OK: declared target_module_depends is cycle-free")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
