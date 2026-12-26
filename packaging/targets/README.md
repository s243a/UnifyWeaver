# Packaging target registry

Separate from the runtime `target_registry.pl`. This tree describes what a
**filtered UnifyWeaver archive** may include or omit for each compilation
target.

## Format

`registry.json` holds:

- **classification** — how tree regions are treated (core / shared / filtered)
- **template_aliases** — atom name → `templates/targets/<dir>` when naming differs
  (e.g. `wam_go` → `go_wam`)
- **extra_sources** — paths under `src/unifyweaver/targets/` owned by a target
  beyond the module file, nested load helpers, and `{name}_runtime*` dirs
- **extra_packaging_deps** — packaging-only edges beyond load-time peers in
  `src/unifyweaver/core/target_load_deps.pl` (emit-time needs)

Load-time peer + nested helper edges come from `target_load_deps.pl` (kept in
sync by `scripts/audit_target_load_deps.py`). Packaging deps = those load deps
plus templates/runtimes/extra sources.

## Classification (filtered archives)

| Region | Class | Filtered archive |
|--------|-------|------------------|
| `init.pl`, `bin/`, licenses, `packaging/` | **core** | always |
| `src/unifyweaver/core/`, `cli/`, `bindings/`, `sources/`, `runtime/`, and other non-`targets/` packages under `src/unifyweaver/` (examples, docs, mindmap, ui, glue, graph, …) | **shared** | always kept — not optional groups in this PR |
| `src/unifyweaver/core/backends/` | **shared** | always (parallel backends used by core) |
| `src/unifyweaver/targets/*_target.pl`, nested helpers, `*_runtime*`, related helpers | **per-target** | only for the resolved selection |
| `templates/` root + `templates/playbook/` | **shared** | always |
| `templates/targets/<dir>` | **per-target** | only for the resolved selection |
| Unclaimed files under `targets/` (dynamic / undeclared loads) | **shared-within-targets** | retained conservatively (see #4620 exceptions) |

The **default** archive (no `--include` / `--exclude`) remains the full
`packaging/default_archive.manifest` tree and is unchanged in scope.

A target's files are left out only when no selected target needs them.

`uw compile --target bash` is part of the core, so it works in every archive.
Leaving out `bash` only drops the separate `bash_target` module and its templates.

## Building

```bash
./scripts/build_default_archive.sh                          # every target
./scripts/build_default_archive.sh --include bash,go out.tar.gz
./scripts/build_default_archive.sh --exclude rust out.tar.gz
./scripts/build_default_archive.sh --config my-targets.conf out.tar.gz
./scripts/build_default_archive.sh --list-targets
./scripts/build_default_archive.sh --dry-run --include wat  # writes nothing
```

A config file saves a selection, so the same build is easy to repeat:

```
# my-targets.conf
include = bash, go
exclude = rust
```

- Both lines are optional, but the file needs at least one.
- `--include` and `--exclude` override the line of the same name.
- Without `--config`, `UW_ARCHIVE_INCLUDE` and `UW_ARCHIVE_EXCLUDE` are the
  defaults. An empty variable counts as unset.
- A filter that is given but names no target, such as `--include ""`, is an
  error. It doesn't build everything. That holds for a config line or a
  variable too, even where an option overrides it.

Everything in the archive comes from the commit at HEAD: the files, this
registry, the load dependencies and the list of targets. Uncommitted changes
are left out, so commit a new target before you build with it. Owner, modes and
dates are the ones `git archive` writes, whoever builds.

Building needs Python 3.8 or newer. The archive itself doesn't.
