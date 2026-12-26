#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
"""Build the relocatable UnifyWeaver archive, optionally filtered by target.

Run it through scripts/build_default_archive.sh. Needs a git checkout; it
publishes nothing.

Everything comes from one commit (HEAD): the files, the manifest, the target
registry, the load dependencies and the list of targets. The working tree is
never read, so a new target counts once it is committed.

With no filter the archive holds every target. A filter comes from, in this
order: --include/--exclude, the --config file, then the environment variables
UW_ARCHIVE_INCLUDE and UW_ARCHIVE_EXCLUDE (ignored when --config is given).

A config file holds one "key = value" per line, and # starts a comment:

    include = bash, go
    exclude = rust
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "output" / "unifyweaver-default.tar.gz"

MANIFEST = "packaging/default_archive.manifest"
REGISTRY = "packaging/targets/registry.json"
METADATA = "packaging/archive_metadata.json"
LOAD_DEPS = "src/unifyweaver/core/target_load_deps.pl"
TARGETS = "src/unifyweaver/targets"
TEMPLATES = "templates/targets"
PREFIX = "unifyweaver/"
# Every archive has these, whatever the manifest says.
REQUIRED = (
    "init.pl",
    "src",
    "templates",
    "bin",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    MANIFEST,
    "packaging/targets",
)

DEPENDS_RE = re.compile(
    r"^target_module_depends\(\s*(\w+)\s*,\s*\[([^\]]*)\]\s*\)\s*\.", re.MULTILINE
)
NESTED_RE = re.compile(
    r"^target_module_nested_depends\(\s*(\w+)\s*,\s*\[([^\]]*)\]\s*\)\s*\.",
    re.MULTILINE,
)


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(1)


# ---------------------------------------------------------------- the commit


def git(*args: str) -> bytes:
    run = subprocess.run(["git", "-C", str(REPO), *args], stdout=subprocess.PIPE)
    if run.returncode != 0:
        die(f"git {args[0]} failed")
    return run.stdout


class Commit:
    """The tracked files of one commit."""

    def __init__(self, rev: str) -> None:
        self.sha = git("rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()
        listing = git("ls-tree", "-r", "-z", "--name-only", self.sha).decode("utf-8")
        self.files = {name for name in listing.split("\0") if name}

    def read(self, path: str) -> str:
        if path not in self.files:
            die(f"{path} is not in commit {self.sha}")
        return git("show", f"{self.sha}:{path}").decode("utf-8")

    def under(self, path: str) -> set[str]:
        """The file at path, or every file below it."""
        path = path.rstrip("/")
        return {f for f in self.files if f == path or f.startswith(path + "/")}


# --------------------------------------------------------------- the targets


class Targets:
    """What each target in the commit needs, and which files belong to it."""

    def __init__(self, commit: Commit) -> None:
        self.commit = commit
        self.registry = json.loads(commit.read(REGISTRY))
        self.modules = self._modules()
        self.deps = self._deps()
        self.owned = {name: self._owned(name) for name in self.modules}

    def _modules(self) -> dict[str, str]:
        """Short name -> module, e.g. bash -> bash_target."""
        found = {}
        for path in sorted(self.commit.files):
            m = re.fullmatch(re.escape(TARGETS) + r"/((\w+)_target)\.pl", path)
            if m and not m.group(1).startswith("test_"):
                found[m.group(2)] = m.group(1)
        return found

    def _deps(self) -> dict[str, set[str]]:
        text = self.commit.read(LOAD_DEPS)
        names = {module: name for name, module in self.modules.items()}
        deps: dict[str, set[str]] = {name: set() for name in self.modules}
        self.helpers: dict[str, list[str]] = {name: [] for name in self.modules}
        for module, listed in DEPENDS_RE.findall(text):
            for dep in re.findall(r"\w+", listed):
                for m in (module, dep):
                    if m not in names:
                        die(f"{LOAD_DEPS} names {m}, which has no module file")
                deps[names[module]].add(names[dep])
        for module, listed in NESTED_RE.findall(text):
            if module not in names:
                die(f"{LOAD_DEPS} names {module}, which has no module file")
            self.helpers[names[module]] = re.findall(r"'([^']+)'", listed)
        for name, extra in self.registry.get("extra_packaging_deps", {}).items():
            for t in (name, *extra):
                if t not in self.modules:
                    die(f"{REGISTRY} names {t}, which is not a target")
            deps[name].update(extra)
        return deps

    def _required(self, path: str, source: str) -> set[str]:
        files = self.commit.under(path)
        if not files:
            die(f"{source} needs {path}, which is not in commit {self.commit.sha}")
        return files

    def _owned(self, name: str) -> set[str]:
        owned = {f"{TARGETS}/{self.modules[name]}.pl"}
        for helper in self.helpers[name]:
            path = f"{TARGETS}/{helper}"
            owned |= self.commit.under(path) or self._required(f"{path}.pl", LOAD_DEPS)

        # <name>_runtime* folders; wam_circuit also owns its wam_circuit* folders.
        runtime = "wam_circuit" if name == "wam_circuit" else f"{name}_runtime"
        owned |= {
            f
            for f in self.commit.files
            if f.startswith(f"{TARGETS}/{runtime}") and "/" in f[len(TARGETS) + 1 :]
        }

        aliases = self.registry.get("template_aliases", {})
        if name in aliases:
            for folder in aliases[name]:
                owned |= self._required(f"{TEMPLATES}/{folder}", REGISTRY)
        else:
            owned |= self.commit.under(f"{TEMPLATES}/{name}")

        for path in self.registry.get("extra_sources", {}).get(name, []):
            owned |= self._required(path, REGISTRY)
        return owned

    def templates(self, name: str) -> list[str]:
        cut = len(TEMPLATES) + 1
        return sorted(
            {f[cut:].split("/")[0] for f in self.owned[name] if f.startswith(TEMPLATES)}
        )

    def closure(self, roots: list[str]) -> set[str]:
        seen: set[str] = set()
        todo = list(roots)
        while todo:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                todo.extend(self.deps[name])
        return seen

    def select(self, include: list[str], exclude: list[str]) -> set[str]:
        for name in include + exclude:
            if name not in self.modules:
                die(
                    f"unknown target name: {name} "
                    f"(targets are read from commit {self.commit.sha[:12]})"
                )
        roots = sorted(set(include or self.modules) - set(exclude))
        if not roots:
            die("empty final target selection (nothing left after include/exclude)")
        for root in roots:
            broken = sorted(self.closure([root]) & set(exclude))
            if broken:
                die(
                    f"exclusion of {broken[0]!r} breaks required dependency of "
                    f"selected target {root!r} (needs {broken[0]})"
                )
        return self.closure(roots)

    def omitted_files(self, selected: set[str]) -> set[str]:
        """Files that belong to left-out targets only."""
        keep: set[str] = set()
        for path in self.registry.get("always_retain_targets_files", []):
            keep |= self._required(path, REGISTRY)
        for name in selected:
            keep |= self.owned[name]
        return set().union(*self.owned.values()) - keep


def manifest_entries(commit: Commit) -> list[str]:
    entries = []
    for line in commit.read(MANIFEST).splitlines():
        entry = line.strip().rstrip("/")
        if not entry or entry.startswith("#"):
            continue
        if not commit.under(entry):
            die(f"manifest entry is not in commit {commit.sha}: {entry}")
        entries.append(entry)
    listed = set().union(*(commit.under(e) for e in entries))
    for path in REQUIRED:
        if not commit.under(path) or not commit.under(path) <= listed:
            die(f"{MANIFEST} has to list {path}")
    if METADATA in commit.files:
        die(f"{METADATA} is written by the build and can't be in the commit")
    return entries


# ---------------------------------------------------------------- the filter


def target_names(raw: str, source: str) -> list[str]:
    """Split a list. A filter that was asked for has to name something."""
    names = [n for n in re.split(r"[\s,]+", raw) if n]
    if not names:
        die(f"{source} names no target; leave it out to build every target")
    return names


def read_config(path: str) -> dict[str, list[str]]:
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        die(f"cannot read config file {path}: {e}")
    config: dict[str, list[str]] = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        key, equals, value = (part.strip() for part in line.partition("="))
        if not equals or key not in ("include", "exclude"):
            die(f"{path}:{number}: expected 'include = ...' or 'exclude = ...'")
        if key in config:
            die(f"{path}:{number}: {key} is given twice")
        config[key] = target_names(value, f"{path}:{number}: {key}")
    if not config:
        die(f"{path} has no include or exclude line")
    return config


def read_filter(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    if args.config is not None:
        config = read_config(args.config)
    else:
        config = {}
        for key in ("include", "exclude"):
            variable = f"UW_ARCHIVE_{key.upper()}"
            if os.environ.get(variable):  # an empty variable counts as unset
                config[key] = target_names(os.environ[variable], variable)
    for key in ("include", "exclude"):
        if getattr(args, key) is not None:
            config[key] = target_names(getattr(args, key), f"--{key}")
    return config.get("include", []), config.get("exclude", [])


# --------------------------------------------------------------- the archive


def write_archive(
    out: Path, commit: Commit, entries: list[str], files: set[str], metadata: str
) -> int:
    """Copy the chosen files out of `git archive`, and add the metadata.

    Owner, modes and dates stay as git wrote them, so nothing about the
    builder's account or umask gets in. out is replaced on success only.
    """
    folders = {str(p) for f in files for p in Path(f).parents} - {"."}
    folders = {f.replace("\\", "/") for f in folders}
    seen: set[str] = set()
    count = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=out.name + ".", dir=out.parent)
    try:
        with os.fdopen(fd, "wb") as raw:
            source = subprocess.Popen(
                ["git", "-C", str(REPO), "archive", "--format=tar"]
                + [f"--prefix={PREFIX}", commit.sha, "--", *entries],
                stdout=subprocess.PIPE,
            )
            with source, tarfile.open(fileobj=source.stdout, mode="r|") as tar_in:
                when = 0
                zipped = None
                for member in tar_in:
                    if zipped is None:
                        when = int(member.mtime)
                        zipped = gzip.GzipFile("", "wb", fileobj=raw, mtime=when)
                        tar_out = tarfile.open(
                            fileobj=zipped,
                            mode="w",
                            format=tarfile.PAX_FORMAT,
                            pax_headers=tar_in.pax_headers,  # git's commit id
                        )
                    name = member.name[len(PREFIX) :]
                    if member.isdir():
                        if name and name not in folders:
                            continue
                    elif name in files:
                        seen.add(name)
                    else:
                        continue
                    # The commit id belongs to the archive, not to each file.
                    member.pax_headers = {}
                    tar_out.addfile(
                        member, tar_in.extractfile(member) if member.isreg() else None
                    )
                    count += 1
                    if name == MANIFEST:
                        extra = tarfile.TarInfo(PREFIX + METADATA)
                        extra.mode, extra.mtime = member.mode, member.mtime
                        extra.uid, extra.gid = member.uid, member.gid
                        extra.uname, extra.gname = member.uname, member.gname
                        body = metadata.encode("utf-8")
                        extra.size = len(body)
                        tar_out.addfile(extra, io.BytesIO(body))
                        count += 1
                if zipped is not None:
                    tar_out.close()
                    zipped.close()
            if source.returncode != 0:
                die("git archive failed")
        if seen != files:
            die(f"missing from the archive: {', '.join(sorted(files - seen)[:5])}")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp makes it private
        os.replace(tmp, out)
    except tarfile.TarError as e:
        die(f"could not read what git archive wrote: {e}")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return count


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="build_default_archive.sh",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    ap.add_argument("out", nargs="?", metavar="OUT.tar.gz", help=f"default: {DEFAULT_OUT}")
    ap.add_argument("--include", metavar="NAMES", help="comma-separated targets to keep")
    ap.add_argument("--exclude", metavar="NAMES", help="comma-separated targets to leave out")
    ap.add_argument("--config", metavar="FILE", help="read include and exclude from FILE")
    ap.add_argument("--list-targets", action="store_true", help="print the target names")
    ap.add_argument(
        "--dry-run", action="store_true", help="print the selection as JSON, write nothing"
    )
    return ap.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    commit = Commit("HEAD")
    targets = Targets(commit)

    if args.list_targets:
        for name, module in sorted(targets.modules.items()):
            deps = ",".join(sorted(targets.deps[name])) or "-"
            templates = ",".join(targets.templates(name)) or "-"
            print(f"{name}\tmodule={module}\tdeps={deps}\ttemplates={templates}")
        return 0

    include, exclude = read_filter(args)
    mode = "filtered" if include or exclude else "full"
    selected = targets.select(include, exclude)
    auto = {}
    for name in include:
        added = sorted(targets.closure([name]) - set(include)) if name in selected else []
        if added:
            auto[name] = added

    entries = manifest_entries(commit)
    files = set().union(*(commit.under(e) for e in entries))
    omitted = targets.omitted_files(selected) & files
    files -= omitted
    lost = set().union(*(targets.owned[n] for n in selected)) - files
    if lost:
        die(f"the manifest leaves out {sorted(lost)[0]}, which a selected target needs")

    meta = {
        "schema_version": 1,
        "mode": mode,
        "source_commit": commit.sha,
        "requested_include": include,
        "requested_exclude": exclude,
        "selected_targets": sorted(selected),
        "auto_included_dependencies": auto,
        "omitted_targets": sorted(set(targets.modules) - selected),
        "file_count": len(files),
        "omitted_target_file_count": len(omitted),
    }
    if args.dry_run:
        print(json.dumps({**meta, "files": sorted(files)}, indent=2))
        return 0

    if git("status", "--porcelain", "--", *entries):
        print("note: uncommitted changes are not included in the archive", file=sys.stderr)

    out = Path(args.out) if args.out else DEFAULT_OUT
    count = write_archive(out, commit, entries, files, json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {out} from commit {commit.sha} (mode={mode})")
    print(f"Archive contains {count} entries")
    if mode == "filtered":
        print(f"Selected targets: {', '.join(meta['selected_targets'])}")
        for name, added in sorted(auto.items()):
            print(f"  {name} also needs {', '.join(added)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
