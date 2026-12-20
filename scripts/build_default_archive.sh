#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Build the default relocatable archive from packaging/default_archive.manifest.
# Does not publish or upload anything.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
MANIFEST="$ROOT/packaging/default_archive.manifest"
OUT="${1:-$ROOT/output/unifyweaver-default.tar.gz}"

if [[ ! -f "$MANIFEST" ]]; then
  echo "error: manifest not found: $MANIFEST" >&2
  exit 1
fi

mapfile -t ENTRIES < <(
  awk '
    /^[[:space:]]*#/ { next }
    /^[[:space:]]*$/ { next }
    { gsub(/\r/, ""); sub(/\/$/, ""); print }
  ' "$MANIFEST"
)

if [[ ${#ENTRIES[@]} -eq 0 ]]; then
  echo "error: manifest has no entries: $MANIFEST" >&2
  exit 1
fi

for entry in "${ENTRIES[@]}"; do
  if [[ ! -e "$ROOT/$entry" ]]; then
    echo "error: manifest entry missing in tree: $entry" >&2
    exit 1
  fi
done

mkdir -p "$(dirname -- "$OUT")"
TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

STAGE="$TMP/unifyweaver"
mkdir -p "$STAGE"

for entry in "${ENTRIES[@]}"; do
  parent="$(dirname -- "$entry")"
  if [[ "$parent" != "." ]]; then
    mkdir -p "$STAGE/$parent"
  fi
  if [[ -d "$ROOT/$entry" ]]; then
    mkdir -p "$STAGE/$entry"
    # Prefer rsync when available; fall back to cp -a.
    if command -v rsync >/dev/null 2>&1; then
      rsync -a "$ROOT/$entry/" "$STAGE/$entry/"
    else
      cp -a "$ROOT/$entry/." "$STAGE/$entry/"
    fi
  else
    cp -a "$ROOT/$entry" "$STAGE/$entry"
  fi
done

chmod +x "$STAGE/bin/uw" 2>/dev/null || true

tar -C "$TMP" -czf "$OUT" unifyweaver
echo "Wrote $OUT"
COUNT="$(tar -tzf "$OUT" | wc -l)"
echo "Archive contains $COUNT entries (showing first 20):"
tar -tzf "$OUT" | sed -n '1,20p' || true
