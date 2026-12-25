#!/usr/bin/env python3
"""Static audit of target→target load edges under src/unifyweaver/targets/.

Compares discovered literal use_module/reexport/consult/ensure_loaded edges
against target_module_depends/2 declared in
src/unifyweaver/core/target_load_deps.pl.

Exit 0 on match + cycle-free; exit 1 on mismatch.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGETS = REPO / "src" / "unifyweaver" / "targets"
DEPS_PL = REPO / "src" / "unifyweaver" / "core" / "target_load_deps.pl"

LOAD_RE = re.compile(
    r":-\s*(?:use_module|reexport|consult|ensure_loaded)\s*\(\s*"
    r"(?:'([^']+)'|\"([^\"]+)\"|([a-zA-Z_][a-zA-Z0-9_/]*))",
    re.MULTILINE,
)
DEPENDS_RE = re.compile(
    r"target_module_depends\(\s*([a-zA-Z0-9_]+)\s*,\s*\[([^\]]*)\]\s*\)\s*\."
)


def peer_target_from_arg(arg: str) -> str | None:
    arg = arg.strip()
    # strip path prefixes
    for prefix in ("../targets/", "./", "targets/"):
        if arg.startswith(prefix):
            arg = arg[len(prefix) :]
    if arg.endswith(".pl"):
        arg = arg[: -len(".pl")]
    # only peer *_target modules (not helpers)
    base = arg.split("/")[-1]
    if base.endswith("_target") and "/" not in arg.replace("../", "").replace("./", ""):
        # allow plain foo_target or path ending in foo_target
        if re.fullmatch(r"[a-zA-Z0-9_]+_target", base):
            return base
    if re.fullmatch(r"[a-zA-Z0-9_]+_target", arg):
        return arg
    return None


def discover_edges() -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for path in sorted(TARGETS.glob("*_target.pl")):
        from_mod = path.stem
        # Skip test harness modules under targets/
        if from_mod.startswith("test_"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # Drop line comments to reduce false positives in docs/strings — crude but ok
        lines = []
        for line in text.splitlines():
            if line.lstrip().startswith("%"):
                continue
            lines.append(line)
        body = "\n".join(lines)
        for m in LOAD_RE.finditer(body):
            arg = next(g for g in m.groups() if g is not None)
            to_mod = peer_target_from_arg(arg)
            if to_mod and to_mod != from_mod:
                edges.add((from_mod, to_mod))
    return edges


def declared_edges() -> set[tuple[str, str]]:
    text = DEPS_PL.read_text(encoding="utf-8")
    edges: set[tuple[str, str]] = set()
    for m in DEPENDS_RE.finditer(text):
        frm = m.group(1)
        raw = m.group(2)
        deps = [d.strip() for d in raw.split(",") if d.strip()]
        for d in deps:
            edges.add((frm, d))
    return edges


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
    found = discover_edges()
    declared = declared_edges()
    missing = sorted(found - declared)
    extra = sorted(declared - found)
    ok = True
    if missing or extra:
        ok = False
        print("FAIL: target_module_depends mismatch", file=sys.stderr)
        if missing:
            print(f"  Missing from declared deps: {missing}", file=sys.stderr)
        if extra:
            print(f"  Declared but not found in audit: {extra}", file=sys.stderr)
    else:
        print(f"OK: target_module_depends matches static audit ({len(found)} edges)")

    cycle = find_cycle(declared)
    if cycle:
        ok = False
        print(f"FAIL: cycle in declared deps: {cycle}", file=sys.stderr)
    else:
        print("OK: declared target_module_depends is cycle-free")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
