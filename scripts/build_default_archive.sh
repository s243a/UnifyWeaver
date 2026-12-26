#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Build the default relocatable archive from packaging/default_archive.manifest,
# with every target or only the ones you choose. Needs a git checkout and
# Python 3.8+ (to build only; the archive itself doesn't need Python).
# Does not publish or upload anything.
#
#   ./scripts/build_default_archive.sh [OUT.tar.gz]
#   ./scripts/build_default_archive.sh --include bash,go [OUT.tar.gz]
#   ./scripts/build_default_archive.sh --config my-targets.conf [OUT.tar.gz]
#   ./scripts/build_default_archive.sh --help
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Try it, don't just look for it: Windows has a python3 that only opens the Store.
for PYTHON in python3 python; do
  if "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
    exec "$PYTHON" "$SCRIPT_DIR/packaging/build_archive.py" "$@"
  fi
done
echo "error: building an archive needs Python 3.8 or newer on PATH" >&2
exit 1
