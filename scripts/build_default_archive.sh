#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Build the default relocatable archive from packaging/default_archive.manifest,
# optionally filtered by compilation target.
#
# Needs a git checkout. Does not publish or upload anything.
#
# Usage:
#   ./scripts/build_default_archive.sh [OUT.tar.gz]
#   ./scripts/build_default_archive.sh --include bash[,go,...] [OUT]
#   ./scripts/build_default_archive.sh --exclude rust [OUT]
#   ./scripts/build_default_archive.sh --list-targets
#   ./scripts/build_default_archive.sh --dry-run --include wat
#
# Environment (CLI options win when both are set):
#   UW_ARCHIVE_INCLUDE   comma-separated target names
#   UW_ARCHIVE_EXCLUDE   comma-separated target names
#
# Dirty working tree policy:
#   Archives are built only from git-tracked content at HEAD (git archive /
#   git ls-tree). Uncommitted edits and untracked files never enter the
#   archive. If tracked paths that would be packaged differ from HEAD, a
#   note is printed on stderr and the build still proceeds from the commit
#   (same as #4544). This keeps the default-archive smoke test working.
#
# Filtered archives always keep core + shared trees (see
# packaging/targets/README.md). Omitted targets must be absent from
# targets/ and templates/targets/ so #4620 preflight yields
# target_unavailable rather than a missing-file crash mid-load.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
RESOLVER="$ROOT/scripts/packaging/resolve_archive_selection.py"
MANIFEST="packaging/default_archive.manifest"

INCLUDE=""
EXCLUDE=""
LIST_TARGETS=0
DRY_RUN=0
OUT=""
CLI_INCLUDE=0
CLI_EXCLUDE=0

usage() {
  sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --include)
      [[ $# -ge 2 ]] || { echo "error: --include needs a value" >&2; exit 1; }
      INCLUDE="$2"
      CLI_INCLUDE=1
      shift 2
      ;;
    --exclude)
      [[ $# -ge 2 ]] || { echo "error: --exclude needs a value" >&2; exit 1; }
      EXCLUDE="$2"
      CLI_EXCLUDE=1
      shift 2
      ;;
    --list-targets)
      LIST_TARGETS=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "$OUT" ]]; then
        echo "error: unexpected argument: $1" >&2
        exit 1
      fi
      OUT="$1"
      shift
      ;;
  esac
done

# Env defaults; CLI wins.
if [[ "$CLI_INCLUDE" -eq 0 && -n "${UW_ARCHIVE_INCLUDE:-}" ]]; then
  INCLUDE="$UW_ARCHIVE_INCLUDE"
fi
if [[ "$CLI_EXCLUDE" -eq 0 && -n "${UW_ARCHIVE_EXCLUDE:-}" ]]; then
  EXCLUDE="$UW_ARCHIVE_EXCLUDE"
fi

if [[ "$LIST_TARGETS" -eq 1 ]]; then
  exec python3 "$RESOLVER" --list-targets
fi

COMMIT="$(git -C "$ROOT" rev-parse --verify 'HEAD^{commit}')"
OUT="${OUT:-$ROOT/output/unifyweaver-default.tar.gz}"

RESOLVE_ARGS=(--commit "$COMMIT")
[[ -n "$INCLUDE" ]] && RESOLVE_ARGS+=(--include "$INCLUDE")
[[ -n "$EXCLUDE" ]] && RESOLVE_ARGS+=(--exclude "$EXCLUDE")

if [[ "$DRY_RUN" -eq 1 ]]; then
  exec python3 "$RESOLVER" "${RESOLVE_ARGS[@]}" --dry-run
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/uw-archive-build.XXXXXX")"
cleanup() { rm -rf -- "$WORKDIR"; }
trap cleanup EXIT

JSON_OUT="$WORKDIR/resolution.json"
FILES_OUT="$WORKDIR/files.nul"
python3 "$RESOLVER" "${RESOLVE_ARGS[@]}" --json-out "$JSON_OUT" --files-out "$FILES_OUT"

mapfile -d '' -t FILES < "$FILES_OUT"
# Drop a trailing empty field some bash versions add after a final NUL.
_tmp_files=()
for _f in "${FILES[@]+"${FILES[@]}"}"; do
  [[ -n "$_f" ]] && _tmp_files+=("$_f")
done
FILES=( "${_tmp_files[@]}" )
if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "error: resolved file list is empty" >&2
  exit 1
fi

# Note dirty tracked paths under the resolved set; never pack the working tree.
if ! git -C "$ROOT" diff --quiet "$COMMIT" -- "${FILES[@]}"; then
  echo "note: uncommitted changes are not included in the archive (built from $COMMIT)" >&2
fi

# Stage from git archive (tracked content only), then add generated metadata.
STAGE="$WORKDIR/stage"
mkdir -p "$STAGE"
git -C "$ROOT" archive --format=tar --prefix=unifyweaver/ "$COMMIT" -- "${FILES[@]}" \
  | tar -x -C "$STAGE"

META_DIR="$STAGE/unifyweaver/packaging"
mkdir -p "$META_DIR"
# Embed source commit explicitly (resolver may have been called with HEAD).
python3 - "$JSON_OUT" "$COMMIT" "$META_DIR/archive_metadata.json" <<'PY'
import json, sys
src, commit, dest = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.loads(open(src, encoding="utf-8").read())
data["source_commit"] = commit
# Keep metadata compact in the archive (omit full file list).
data.pop("files", None)
open(dest, "w", encoding="utf-8").write(json.dumps(data, indent=2) + "\n")
PY

mkdir -p "$(dirname -- "$OUT")"
TMP="$(mktemp -- "$OUT.XXXXXX")"
tar -C "$STAGE" -czf "$TMP" unifyweaver
chmod =rw "$TMP"
mv -f -- "$TMP" "$OUT"

MODE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["mode"])' "$JSON_OUT")"
echo "Wrote $OUT from commit $COMMIT (mode=$MODE)"
COUNT="$(tar -tzf "$OUT" | wc -l)"
echo "Archive contains $COUNT entries (showing first 20):"
tar -tzf "$OUT" | sed -n '1,20p' || true
if [[ "$MODE" == "filtered" ]]; then
  echo "Selected targets:"
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(" ", ", ".join(d["selected_targets"]))' "$JSON_OUT"
  python3 - "$JSON_OUT" <<'PY'
import json, sys
a = json.load(open(sys.argv[1])).get("auto_included_dependencies") or {}
if not a:
    print("Auto-included deps: (none)")
else:
    print("Auto-included deps:")
    for k, v in sorted(a.items()):
        print(f"  {k} -> {', '.join(v)}")
PY
fi
