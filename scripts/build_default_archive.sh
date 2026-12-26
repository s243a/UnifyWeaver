#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Build the default relocatable archive from packaging/default_archive.manifest.
# Needs a git checkout. Does not publish or upload anything.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
MANIFEST="packaging/default_archive.manifest"
OUT="${1:-$ROOT/output/unifyweaver-default.tar.gz}"

# Everything, the manifest included, comes from one commit. Ignored, untracked
# or edited files in the working tree can never end up in a release.
COMMIT="$(git -C "$ROOT" rev-parse --verify 'HEAD^{commit}')"

mapfile -t ENTRIES < <(
  git -C "$ROOT" show "$COMMIT:$MANIFEST" | awk '
    /^[[:space:]]*#/ { next }
    /^[[:space:]]*$/ { next }
    { gsub(/\r/, ""); sub(/\/$/, ""); print }
  '
)
if [[ ${#ENTRIES[@]} -eq 0 ]]; then
  echo "error: no manifest entries in $COMMIT:$MANIFEST" >&2
  exit 1
fi

if ! git -C "$ROOT" diff --quiet "$COMMIT" -- "${ENTRIES[@]}"; then
  echo "note: uncommitted changes are not included in the archive" >&2
fi

# git archive fails on an entry the commit lacks. OUT is replaced on success only.
mkdir -p "$(dirname -- "$OUT")"
TMP="$(mktemp -- "$OUT.XXXXXX")"
trap 'rm -f -- "$TMP"' EXIT
git -C "$ROOT" archive --format=tar.gz --prefix=unifyweaver/ "$COMMIT" -- "${ENTRIES[@]}" > "$TMP"
chmod =rw "$TMP" # mktemp makes it private; use the umask like any other file
mv -f -- "$TMP" "$OUT"

echo "Wrote $OUT from commit $COMMIT"
COUNT="$(tar -tzf "$OUT" | wc -l)"
echo "Archive contains $COUNT entries (showing first 20):"
tar -tzf "$OUT" | sed -n '1,20p' || true
