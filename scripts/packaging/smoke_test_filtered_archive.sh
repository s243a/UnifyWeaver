#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Filtered-archive smoke tests. Complements smoke_test_default_archive.sh.
# Runs in isolated temp dirs with fresh processes.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
BUILD="$ROOT/scripts/build_default_archive.sh"

PASS=0
FAIL=0
report() {
  local status="$1"; shift
  if [[ "$status" == "PASS" ]]; then
    PASS=$((PASS + 1))
    printf 'PASS: %s\n' "$*"
  else
    FAIL=$((FAIL + 1))
    printf 'FAIL: %s\n' "$*"
  fi
}

WORKDIR="$(mktemp -d /tmp/uw-filtered-archive.XXXXXX)"
OUT="$WORKDIR/stdout.txt"
ERR="$WORKDIR/stderr.txt"
cleanup() { rm -rf "$WORKDIR"; }
trap cleanup EXIT

expect_exit() {
  local expected="$1"; shift
  local ec=0
  "$@" >"$OUT" 2>"$ERR" || ec=$?
  if [[ "$ec" -eq "$expected" ]]; then
    return 0
  fi
  echo "expected exit $expected, got $ec" >&2
  echo "--- stdout ---" >&2; cat "$OUT" >&2 || true
  echo "--- stderr ---" >&2; cat "$ERR" >&2 || true
  return 1
}

must_grep() {
  local file="$1"; shift
  if ! grep "$@" "$file"; then
    echo "assertion failed: grep $* -- $file" >&2
    cat "$file" >&2 || true
    exit 1
  fi
}

must_not_grep() {
  local file="$1"; shift
  if grep "$@" "$file"; then
    echo "assertion failed: must NOT match grep $* -- $file" >&2
    cat "$file" >&2 || true
    exit 1
  fi
}

COMMIT="$(git -C "$ROOT" rev-parse HEAD)"

echo "== list-targets =="
if (
  expect_exit 0 "$BUILD" --list-targets || exit 1
  must_grep "$OUT" -q '^bash'$'\t'
  must_grep "$OUT" -q '^go'$'\t'
  must_grep "$OUT" -q '^wat'$'\t'
  must_grep "$OUT" -q '^rust'$'\t'
); then
  report PASS "list-targets prints packagable names"
else
  report FAIL "list-targets"
fi

echo "== dry-run writes nothing =="
if (
  DRY_OUT="$WORKDIR/should-not-exist.tar.gz"
  expect_exit 0 "$BUILD" --dry-run --include bash "$DRY_OUT" || exit 1
  [[ ! -e "$DRY_OUT" ]] || exit 1
  must_grep "$OUT" -q '"mode": "filtered"'
  must_grep "$OUT" -q '"bash"'
  test -s "$OUT" || exit 1
); then
  report PASS "dry-run prints selection and writes no archive"
else
  report FAIL "dry-run"
fi

echo "== env defaults vs CLI precedence =="
if (
  # Env alone
  expect_exit 0 env UW_ARCHIVE_INCLUDE=wat "$BUILD" --dry-run || exit 1
  must_grep "$OUT" -q '"wat"'
  must_grep "$OUT" -q '"llvm"'
  # CLI wins over env (selected_targets must be bash-only, not wat)
  expect_exit 0 env UW_ARCHIVE_INCLUDE=wat "$BUILD" --dry-run --include bash || exit 1
  python3 - "$OUT" <<'PY' || exit 1
import json, sys
d = json.load(open(sys.argv[1]))
assert d["requested_include"] == ["bash"], d
assert d["selected_targets"] == ["bash"], d
assert "wat" not in d["selected_targets"]
PY
  # Exclude via env
  expect_exit 1 env UW_ARCHIVE_INCLUDE=wat UW_ARCHIVE_EXCLUDE=llvm \
    "$BUILD" --dry-run || exit 1
  must_grep "$ERR" -qi 'breaks required dependency'
); then
  report PASS "env defaults; CLI include wins; env exclude enforced"
else
  report FAIL "env vs CLI"
fi

echo "== rejections: unknown / empty / broken dep (no archive written) =="
if (
  BAD="$WORKDIR/should-remain-absent.tar.gz"
  echo keep > "$WORKDIR/sentinel"
  expect_exit 1 "$BUILD" --include nosuch "$BAD" || exit 1
  must_grep "$ERR" -qi 'unknown target'
  [[ ! -e "$BAD" ]] || exit 1

  expect_exit 1 "$BUILD" --include go --exclude go "$BAD" || exit 1
  must_grep "$ERR" -qi 'empty final'
  [[ ! -e "$BAD" ]] || exit 1

  expect_exit 1 "$BUILD" --include wat --exclude llvm "$BAD" || exit 1
  must_grep "$ERR" -Eqi 'breaks required dependency|needs llvm'
  [[ ! -e "$BAD" ]] || exit 1
  [[ -f "$WORKDIR/sentinel" ]] || exit 1
); then
  report PASS "rejections clear error, nonzero exit, no archive"
else
  report FAIL "rejections"
fi

echo "== default full archive still builds with metadata =="
FULL="$WORKDIR/full.tar.gz"
FULL_DIST="$WORKDIR/full_dist"
if (
  expect_exit 0 "$BUILD" "$FULL" || exit 1
  mkdir -p "$FULL_DIST"
  tar -xzf "$FULL" -C "$FULL_DIST"
  DIST="$FULL_DIST/unifyweaver"
  test -f "$DIST/packaging/archive_metadata.json" || exit 1
  python3 - "$DIST/packaging/archive_metadata.json" "$COMMIT" <<'PY' || exit 1
import json, sys
meta = json.load(open(sys.argv[1]))
assert meta["mode"] == "full", meta
assert meta["source_commit"] == sys.argv[2], meta
assert "bash" in meta["selected_targets"]
assert "go" in meta["selected_targets"]
PY
  # Spot-check full archive still has go + bash
  test -f "$DIST/src/unifyweaver/targets/go_target.pl" || exit 1
  test -f "$DIST/src/unifyweaver/targets/bash_target.pl" || exit 1
  # Doctor + targets listing
  chmod +x "$DIST/bin/uw"
  "$DIST/bin/uw" doctor >"$OUT" 2>"$ERR" || exit 1
  must_grep "$OUT" -q 'archive mode : full'
  must_grep "$OUT" -q "source commit: $COMMIT"
  "$DIST/bin/uw" targets >"$OUT" 2>"$ERR" || exit 1
  must_grep "$OUT" -q 'Packaged targets (mode=full)'
  must_grep "$OUT" -q '^  bash$'
  must_grep "$OUT" -q '^  go$'
); then
  report PASS "default full archive metadata + doctor/targets"
else
  report FAIL "default full archive metadata"
fi

echo "== bash-only package =="
BASH_ARCH="$WORKDIR/bash-only.tar.gz"
BASH_DIST="$WORKDIR/bash_dist"
BASH_PROJ="$WORKDIR/bash_proj"
mkdir -p "$BASH_PROJ/output"
cat > "$BASH_PROJ/family.pl" <<'EOF'
parent(alice, bob).
parent(bob, carol).
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
EOF
if (
  expect_exit 0 "$BUILD" --include bash "$BASH_ARCH" || exit 1
  mkdir -p "$BASH_DIST"
  tar -xzf "$BASH_ARCH" -C "$BASH_DIST"
  DIST="$BASH_DIST/unifyweaver"
  chmod +x "$DIST/bin/uw"
  test -f "$DIST/src/unifyweaver/targets/bash_target.pl" || exit 1
  test ! -e "$DIST/src/unifyweaver/targets/go_target.pl" || exit 1
  test ! -e "$DIST/src/unifyweaver/targets/rust_target.pl" || exit 1
  test ! -d "$DIST/templates/targets/go" || exit 1
  test -d "$DIST/templates/targets/bash" || exit 1
  tar -tzf "$BASH_ARCH" > "$WORKDIR/bash-list.txt"
  must_not_grep "$WORKDIR/bash-list.txt" -E 'go_target\.pl|rust_target\.pl|templates/targets/go/'

  python3 - "$DIST/packaging/archive_metadata.json" "$COMMIT" <<'PY' || exit 1
import json, sys
meta = json.load(open(sys.argv[1]))
assert meta["mode"] == "filtered"
assert meta["selected_targets"] == ["bash"]
assert meta["source_commit"] == sys.argv[2]
assert "go" in meta["omitted_targets"]
PY

  cd "$BASH_PROJ"
  expect_exit 0 env UNIFYWEAVER_ROOT="$DIST" "$DIST/bin/uw" \
    compile --target bash --output output family.pl grandparent/2 || exit 1
  test -f output/grandparent.sh || exit 1
  # shellcheck disable=SC1091
  source output/parent.sh
  # shellcheck disable=SC1091
  source output/grandparent.sh
  out="$(grandparent)"
  echo "$out" | grep -q 'alice:carol' || exit 1

  # Omitted go -> target_unavailable (fresh process, no missing-file crash)
  expect_exit 1 env UNIFYWEAVER_ROOT="$DIST" swipl -q -g "
    asserta(user:file_search_path(unifyweaver, '$DIST/src/unifyweaver')),
    asserta(user:library_directory('$DIST/src')),
    use_module(unifyweaver(core/target_registry)),
    catch(ensure_target_available(go), E,
          (print_message(error, E), halt(1))),
    halt(0)
  " -t 'halt(1)' || exit 1
  must_grep "$ERR" -Eqi 'target_unavailable|unavailable'
  must_not_grep "$ERR" -Eqi 'existence_error\(source_sink'
); then
  report PASS "bash-only: compile works; go unavailable; no go files"
else
  report FAIL "bash-only package"
fi

echo "== mixed bash+go+wat (deps auto-resolve) =="
MIX_ARCH="$WORKDIR/mixed.tar.gz"
MIX_DIST="$WORKDIR/mix_dist"
if (
  expect_exit 0 "$BUILD" --include bash,go,wat "$MIX_ARCH" || exit 1
  must_grep "$ERR" -qi 'auto-included' || must_grep "$ERR" -q 'wat -> llvm' || true
  mkdir -p "$MIX_DIST"
  tar -xzf "$MIX_ARCH" -C "$MIX_DIST"
  DIST="$MIX_DIST/unifyweaver"
  python3 - "$DIST/packaging/archive_metadata.json" <<'PY' || exit 1
import json, sys
meta = json.load(open(sys.argv[1]))
sel = set(meta["selected_targets"])
assert sel >= {"bash", "go", "wat", "llvm"}, meta
auto = meta.get("auto_included_dependencies") or {}
assert "wat" in auto and "llvm" in auto["wat"], auto
assert "rust" not in sel
PY
  test -f "$DIST/src/unifyweaver/targets/go_target.pl" || exit 1
  test -f "$DIST/src/unifyweaver/targets/wat_target.pl" || exit 1
  test -f "$DIST/src/unifyweaver/targets/llvm_target.pl" || exit 1
  test ! -e "$DIST/src/unifyweaver/targets/rust_target.pl" || exit 1

  # Load go from extracted tree
  expect_exit 0 env UNIFYWEAVER_ROOT="$DIST" swipl -q -g "
    asserta(user:file_search_path(unifyweaver, '$DIST/src/unifyweaver')),
    asserta(user:library_directory('$DIST/src')),
    use_module(unifyweaver(core/target_registry)),
    ensure_target_available(go),
    ensure_target_available(wat),
    halt(0)
  " -t 'halt(1)' || exit 1

  # rust omitted -> unavailable
  expect_exit 1 env UNIFYWEAVER_ROOT="$DIST" swipl -q -g "
    asserta(user:file_search_path(unifyweaver, '$DIST/src/unifyweaver')),
    asserta(user:library_directory('$DIST/src')),
    use_module(unifyweaver(core/target_registry)),
    catch(ensure_target_available(rust), E,
          (print_message(error, E), halt(1))),
    halt(0)
  " -t 'halt(1)' || exit 1
  must_grep "$ERR" -Eqi 'target_unavailable|unavailable'
); then
  report PASS "mixed bash+go+wat; llvm auto-included; rust unavailable"
else
  report FAIL "mixed-target package"
fi

echo "== rust package pulls WAM stack =="
RUST_ARCH="$WORKDIR/rust.tar.gz"
RUST_DIST="$WORKDIR/rust_dist"
if (
  expect_exit 0 "$BUILD" --include rust "$RUST_ARCH" || exit 1
  mkdir -p "$RUST_DIST"
  tar -xzf "$RUST_ARCH" -C "$RUST_DIST"
  DIST="$RUST_DIST/unifyweaver"
  python3 - "$DIST/packaging/archive_metadata.json" <<'PY' || exit 1
import json, sys
meta = json.load(open(sys.argv[1]))
sel = set(meta["selected_targets"])
assert sel >= {"rust", "wam", "wam_rust"}, meta
auto = meta.get("auto_included_dependencies") or {}
assert "rust" in auto
PY
  test -f "$DIST/src/unifyweaver/targets/rust_target.pl" || exit 1
  test -f "$DIST/src/unifyweaver/targets/wam_target.pl" || exit 1
  test -f "$DIST/src/unifyweaver/targets/wam_rust_target.pl" || exit 1
  expect_exit 0 env UNIFYWEAVER_ROOT="$DIST" swipl -q -g "
    asserta(user:file_search_path(unifyweaver, '$DIST/src/unifyweaver')),
    asserta(user:library_directory('$DIST/src')),
    use_module(unifyweaver(core/target_registry)),
    ensure_target_available(rust),
    halt(0)
  " -t 'halt(1)' || exit 1
); then
  report PASS "rust include auto-resolves wam + wam_rust and loads"
else
  report FAIL "rust WAM stack package"
fi

echo "== uncommitted content never lands in archive =="
if (
  REPO="$WORKDIR/dirty_repo"
  DIRTY="$WORKDIR/dirty-filtered.tar.gz"
  git clone -q "$ROOT" "$REPO" || exit 1
  # tracked edit + untracked file under packaged paths
  echo '% EDITED' >> "$REPO/init.pl"
  echo untracked > "$REPO/src/unifyweaver/targets/bash_target_UNTRACKED.pl"
  echo 'sneaky' > "$REPO/src/untracked_pkg.txt"
  "$REPO/scripts/build_default_archive.sh" --include bash "$DIRTY" >"$OUT" 2>"$ERR" || exit 1
  must_grep "$OUT" -q "from commit $(git -C "$REPO" rev-parse HEAD)"
  tar -tzf "$DIRTY" > "$WORKDIR/dirty-list.txt" || exit 1
  must_not_grep "$WORKDIR/dirty-list.txt" -E 'UNTRACKED|untracked_pkg'
  tar -xzOf "$DIRTY" unifyweaver/init.pl > "$WORKDIR/dirty-init.pl" || exit 1
  must_not_grep "$WORKDIR/dirty-init.pl" 'EDITED'
); then
  report PASS "dirty tracked/untracked never packaged"
else
  report FAIL "uncommitted content check"
fi

echo
echo "Filtered smoke summary: $PASS passed, $FAIL failed (workdir was $WORKDIR)"
if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
exit 0
