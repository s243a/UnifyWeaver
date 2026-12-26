#!/usr/bin/env python3
"""Resolve filtered-archive target selection and file lists.

Reads packaging/targets/registry.json and src/unifyweaver/core/target_load_deps.pl.
Used by scripts/build_default_archive.sh.

Exit codes:
  0 success (or --list-targets / --dry-run)
  1 validation / selection error (unknown target, empty selection, broken dep)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO / "packaging" / "targets" / "registry.json"
DEPS_PL = REPO / "src" / "unifyweaver" / "core" / "target_load_deps.pl"
TARGETS_DIR = REPO / "src" / "unifyweaver" / "targets"
TMPL_TARGETS = REPO / "templates" / "targets"
MANIFEST = REPO / "packaging" / "default_archive.manifest"

DEPENDS_RE = re.compile(
    r"target_module_depends\(\s*([a-zA-Z0-9_]+)\s*,\s*\[([^\]]*)\]\s*\)\s*\."
)
NESTED_RE = re.compile(
    r"target_module_nested_depends\(\s*([a-zA-Z0-9_]+)\s*,\s*\[([^\]]*)\]\s*\)\s*\.",
    re.MULTILINE,
)


def die(msg: str, code: int = 1) -> None:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(code)


def parse_csv(raw: str | None) -> list[str]:
    if raw is None or raw.strip() == "":
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


def load_registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def parse_load_deps() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    text = DEPS_PL.read_text(encoding="utf-8")
    peers: dict[str, list[str]] = {}
    for m in DEPENDS_RE.finditer(text):
        deps = [d.strip() for d in m.group(2).split(",") if d.strip()]
        peers[m.group(1)] = deps
    nested: dict[str, list[str]] = {}
    for m in NESTED_RE.finditer(text):
        nested[m.group(1)] = re.findall(r"'([^']+)'", m.group(2))
    return peers, nested


def discover_packagable_targets() -> dict[str, str]:
    """Map short name -> module stem (e.g. bash -> bash_target)."""
    out: dict[str, str] = {}
    for path in sorted(TARGETS_DIR.glob("*_target.pl")):
        if path.stem.startswith("test_"):
            continue
        mod = path.stem
        name = mod[: -len("_target")]
        out[name] = mod
    return out


def module_to_name(module: str) -> str:
    if module.endswith("_target"):
        return module[: -len("_target")]
    return module


def template_dirs_for(name: str, registry: dict) -> list[str]:
    aliases = registry.get("template_aliases", {}).get(name)
    if aliases is not None:
        return [d for d in aliases if (TMPL_TARGETS / d).is_dir()]
    dirs: list[str] = []
    exact = TMPL_TARGETS / name
    if exact.is_dir():
        dirs.append(name)
    if name.startswith("wam_"):
        alt = f"{name[4:]}_wam"
        if (TMPL_TARGETS / alt).is_dir() and alt not in dirs:
            dirs.append(alt)
    return dirs


def runtime_dirs_for(name: str) -> list[str]:
    owned: list[str] = []
    if not TARGETS_DIR.is_dir():
        return owned
    for p in sorted(TARGETS_DIR.iterdir()):
        if not p.is_dir():
            continue
        n = p.name
        if n == f"{name}_runtime" or n.startswith(f"{name}_runtime"):
            owned.append(n)
        elif name == "wam_circuit" and n.startswith("wam_circuit"):
            owned.append(n)
    return owned


def path_prefix_files(prefix: str, tracked: set[str]) -> list[str]:
    prefix = prefix.rstrip("/")
    files = []
    for f in tracked:
        if f == prefix or f.startswith(prefix + "/"):
            files.append(f)
    return files


def owned_paths_for_target(
    name: str,
    module: str,
    registry: dict,
    nested: dict[str, list[str]],
    tracked: set[str],
) -> set[str]:
    paths: set[str] = set()
    mod_file = f"src/unifyweaver/targets/{module}.pl"
    if mod_file in tracked:
        paths.add(mod_file)

    for rel in nested.get(module, []):
        for cand in (
            f"src/unifyweaver/targets/{rel}.pl",
            f"src/unifyweaver/targets/{rel}",
        ):
            paths.update(path_prefix_files(cand, tracked))

    for rdir in runtime_dirs_for(name):
        paths.update(
            path_prefix_files(f"src/unifyweaver/targets/{rdir}", tracked)
        )

    for tdir in template_dirs_for(name, registry):
        paths.update(path_prefix_files(f"templates/targets/{tdir}", tracked))

    for extra in registry.get("extra_sources", {}).get(name, []):
        paths.update(path_prefix_files(extra, tracked))

    return paths


def peer_deps_names(
    name: str,
    module: str,
    peers: dict[str, list[str]],
    registry: dict,
) -> list[str]:
    deps = [module_to_name(m) for m in peers.get(module, [])]
    for extra in registry.get("extra_packaging_deps", {}).get(name, []):
        if extra not in deps:
            deps.append(extra)
    return deps


def closure(
    roots: list[str],
    peers: dict[str, list[str]],
    name_to_mod: dict[str, str],
    registry: dict,
) -> tuple[set[str], dict[str, list[str]]]:
    """Return selected set and map requested -> auto-included deps."""
    selected: set[str] = set()
    auto: dict[str, list[str]] = defaultdict(list)
    stack = list(roots)
    while stack:
        n = stack.pop()
        if n in selected:
            continue
        selected.add(n)
        mod = name_to_mod[n]
        for dep in peer_deps_names(n, mod, peers, registry):
            if dep not in name_to_mod:
                die(
                    f"packaging dependency {dep!r} of {n!r} is not a "
                    f"packagable target"
                )
            if dep not in selected and dep not in roots:
                auto[n].append(dep)
            if dep not in selected:
                stack.append(dep)
    # Flatten auto: only deps not in the original include request
    root_set = set(roots)
    auto_flat = {
        k: sorted(set(v) - root_set)
        for k, v in auto.items()
        if set(v) - root_set
    }
    return selected, auto_flat


def read_manifest_entries(commit_manifest_text: str) -> list[str]:
    entries: list[str] = []
    for line in commit_manifest_text.splitlines():
        line = line.replace("\r", "").strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line.rstrip("/"))
    return entries


def expand_manifest_to_files(entries: list[str], tracked: set[str]) -> list[str]:
    files: set[str] = set()
    for e in entries:
        if e.endswith("/") or any(
            f == e or f.startswith(e + "/") for f in tracked
        ):
            matched = path_prefix_files(e, tracked)
            if not matched and e in tracked:
                files.add(e)
            else:
                files.update(matched)
        elif e in tracked:
            files.add(e)
        else:
            # Directory without trailing slash in manifest
            matched = path_prefix_files(e, tracked)
            if matched:
                files.update(matched)
            else:
                die(f"manifest entry not in commit tree: {e}")
    return sorted(files)


def all_target_scoped_files(tracked: set[str]) -> set[str]:
    scoped: set[str] = set()
    for f in tracked:
        if f.startswith("src/unifyweaver/targets/") or f.startswith(
            "templates/targets/"
        ):
            scoped.add(f)
    return scoped


def resolve_selection(
    include: list[str],
    exclude: list[str],
    name_to_mod: dict[str, str],
    peers: dict[str, list[str]],
    registry: dict,
) -> tuple[set[str], dict[str, list[str]], list[str]]:
    """Returns (selected, auto_included_by, requested_roots)."""
    known = set(name_to_mod)

    for t in include + exclude:
        if t not in known:
            die(f"unknown target name: {t}")

    if not include:
        # Full selection (all packagable targets); exclude may still apply
        roots = sorted(known)
    else:
        roots = list(include)

    selected, auto = closure(roots, peers, name_to_mod, registry)

    # Apply excludes: may not break required deps of remaining selected
    for ex in exclude:
        if ex not in selected:
            continue
        # Who requires ex?
        dependents = []
        for s in sorted(selected):
            if s == ex:
                continue
            mod = name_to_mod[s]
            if ex in peer_deps_names(s, mod, peers, registry):
                # direct dep
                dependents.append(s)
            # also transitive: if s's closure includes ex and s stays
            else:
                clos, _ = closure([s], peers, name_to_mod, registry)
                if ex in clos and s not in exclude:
                    dependents.append(s)
        # After removing ex, check each non-excluded selected still has deps
        remaining_roots = [s for s in selected if s != ex and s not in exclude]
        # Simpler: if any selected-after-exclude still needs ex via closure
        will_keep = set(selected) - set(exclude)
        for s in sorted(will_keep):
            if s == ex:
                continue
            needed, _ = closure([s], peers, name_to_mod, registry)
            if ex in needed:
                die(
                    f"exclusion of {ex!r} breaks required dependency of "
                    f"selected target {s!r} (needs {ex})"
                )
        selected.discard(ex)

    for ex in exclude:
        selected.discard(ex)

    if not selected:
        die("empty final target selection (nothing left after include/exclude)")

    return selected, auto, roots


def build_file_list(
    mode: str,
    selected: set[str],
    name_to_mod: dict[str, str],
    nested: dict[str, list[str]],
    registry: dict,
    tracked: set[str],
    manifest_entries: list[str],
) -> tuple[list[str], set[str], set[str]]:
    """Return (files, owned_kept, owned_omitted)."""
    base_files = expand_manifest_to_files(manifest_entries, tracked)
    scoped = all_target_scoped_files(tracked)

    if mode == "full":
        return base_files, scoped, set()

    owned_by: dict[str, set[str]] = {}
    all_owned: set[str] = set()
    for name, mod in name_to_mod.items():
        owned = owned_paths_for_target(name, mod, registry, nested, tracked)
        owned_by[name] = owned
        all_owned |= owned

    keep_owned: set[str] = set()
    for name in selected:
        keep_owned |= owned_by[name]

    omit_owned = set()
    for name, owned in owned_by.items():
        if name not in selected:
            omit_owned |= owned - keep_owned

    retain_always = set()
    for p in registry.get("always_retain_targets_files", []):
        retain_always.update(path_prefix_files(p, tracked))

    # Unclaimed scoped files: not in any target's owned set
    unclaimed = scoped - all_owned
    keep_scoped = keep_owned | unclaimed | retain_always
    omit_scoped = scoped - keep_scoped

    files = [f for f in base_files if f not in omit_scoped]
    # Ensure packaging registry ships
    for f in tracked:
        if f.startswith("packaging/targets/") and f not in files:
            files.append(f)
    return sorted(set(files)), keep_scoped, omit_scoped


def git_rev_parse(commit: str) -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--verify", f"{commit}^{{commit}}"],
        text=True,
    ).strip()


def git_tracked_at(commit: str) -> set[str]:
    import subprocess

    out = subprocess.check_output(
        ["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", commit],
        text=True,
    )
    return {line for line in out.splitlines() if line}


def git_show(commit: str, path: str) -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{commit}:{path}"],
        text=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--include", default=None, help="comma-separated targets")
    ap.add_argument("--exclude", default=None, help="comma-separated targets")
    ap.add_argument(
        "--list-targets",
        action="store_true",
        help="print packagable target names and exit",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print selection + file list JSON to stdout",
    )
    ap.add_argument(
        "--json-out",
        default=None,
        help="write resolution JSON (selection + files) to this path",
    )
    ap.add_argument(
        "--files-out",
        default=None,
        help="write NUL-separated file list for git archive",
    )
    args = ap.parse_args(argv)

    registry = load_registry()
    peers, nested = parse_load_deps()
    name_to_mod = discover_packagable_targets()

    if args.list_targets:
        for name in sorted(name_to_mod):
            mod = name_to_mod[name]
            dep_names = peer_deps_names(name, mod, peers, registry)
            tmpl = template_dirs_for(name, registry)
            print(f"{name}\tmodule={mod}\tdeps={','.join(dep_names) or '-'}\ttemplates={','.join(tmpl) or '-'}")
        return 0

    include = parse_csv(args.include)
    exclude = parse_csv(args.exclude)
    filtered = bool(include or exclude)

    commit = git_rev_parse(args.commit)
    tracked = git_tracked_at(commit)
    try:
        manifest_text = git_show(commit, "packaging/default_archive.manifest")
    except Exception:
        # Working-tree fallback when the path is not yet at this commit.
        manifest_text = MANIFEST.read_text(encoding="utf-8")
    manifest_entries = read_manifest_entries(manifest_text)
    if "packaging/targets" not in manifest_entries:
        if any(f.startswith("packaging/targets/") for f in tracked):
            manifest_entries.append("packaging/targets")

    if filtered:
        mode = "filtered"
        selected, _auto, _roots = resolve_selection(
            include, exclude, name_to_mod, peers, registry
        )
        file_mode = "filtered"
    else:
        mode = "full"
        selected = set(name_to_mod)
        file_mode = "full"

    files, _keep_scoped, omit_scoped = build_file_list(
        file_mode,
        selected,
        name_to_mod,
        nested,
        registry,
        tracked,
        manifest_entries,
    )

    # Auto-include reporting: deps of explicitly included targets
    auto_report: dict[str, list[str]] = {}
    if include:
        for root in include:
            if root not in selected:
                continue
            needed, _ = closure([root], peers, name_to_mod, registry)
            extras = sorted(
                (needed - {root} - set(include)) & selected
            )
            if extras:
                auto_report[root] = extras

    meta = {
        "schema_version": 1,
        "mode": mode,
        "source_commit": commit,
        "requested_include": include,
        "requested_exclude": exclude,
        "selected_targets": sorted(selected),
        "auto_included_dependencies": auto_report,
        "omitted_targets": sorted(set(name_to_mod) - selected),
        "file_count": len(files),
        "omitted_target_file_count": len(omit_scoped),
    }

    if args.dry_run:
        print(json.dumps({**meta, "files": files}, indent=2))
        return 0

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({**meta, "files": files}, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.files_out:
        Path(args.files_out).write_bytes(b"\0".join(f.encode() for f in files) + (b"\0" if files else b""))

    # Human-readable summary on stderr when writing outputs
    if args.json_out or args.files_out:
        print(f"mode: {mode}", file=sys.stderr)
        print(f"selected ({len(selected)}): {', '.join(sorted(selected))}", file=sys.stderr)
        if auto_report:
            print("auto-included required dependencies:", file=sys.stderr)
            for root, deps in sorted(auto_report.items()):
                print(f"  {root} -> {', '.join(deps)}", file=sys.stderr)
        if mode == "filtered":
            print(
                f"omitted targets ({len(meta['omitted_targets'])}): "
                f"{', '.join(meta['omitted_targets'][:20])}"
                + ("..." if len(meta["omitted_targets"]) > 20 else ""),
                file=sys.stderr,
            )
        print(f"files: {len(files)}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
