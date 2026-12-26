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

## Builder

See `scripts/build_default_archive.sh` and `scripts/packaging/resolve_archive_selection.py`.
