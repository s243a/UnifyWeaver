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
  must_grep "$OUT" -q 'Target modules in this archive (mode=full)'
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
  must_grep "$OUT" -q 'wat also needs llvm'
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

echo "== a filter that names nothing is an error =="
if (
  KEPT="$WORKDIR/kept.tar.gz"
  echo 'old archive' > "$KEPT"
  : > "$WORKDIR/empty.conf"
  printf 'include =\n' > "$WORKDIR/blank.conf"
  for args in '--include|' '--include|,' '--exclude| ' "--config|$WORKDIR/empty.conf" \
      "--config|$WORKDIR/blank.conf" "--config|$WORKDIR/no-such.conf"; do
    expect_exit 1 "$BUILD" "${args%%|*}" "${args#*|}" "$KEPT" || exit 1
    must_grep "$ERR" -Eq '^error: .*(names no target|no include or exclude|cannot read)'
  done
  expect_exit 1 env UW_ARCHIVE_INCLUDE=, "$BUILD" "$KEPT" || exit 1
  [[ "$(cat "$KEPT")" == 'old archive' ]] || exit 1
  [[ -z "$(find "$WORKDIR" -name 'kept.tar.gz.*')" ]] || exit 1
  # An empty variable is an unset one, and no filter means every target.
  expect_exit 0 env UW_ARCHIVE_INCLUDE= "$BUILD" --dry-run || exit 1
  must_grep "$OUT" -q '"mode": "full"'
); then
  report PASS "blank filters rejected; old archive kept; no filter builds everything"
else
  report FAIL "blank filters"
fi

echo "== config file =="
if (
  CONF="$WORKDIR/my targets.conf"
  selected() { python3 -c 'import json, sys; print(*json.load(open(sys.argv[1]))["selected_targets"])' "$OUT"; }
  # As a Windows editor might save it: byte order mark and CRLF.
  printf '\xef\xbb\xbf# mine\r\ninclude = bash, go # two\r\n\r\nexclude = rust\r\n' > "$CONF"
  expect_exit 0 "$BUILD" --dry-run --config "$CONF" || exit 1
  [[ "$(selected)" == 'bash go' ]] || exit 1
  expect_exit 0 env UW_ARCHIVE_INCLUDE=wat UW_ARCHIVE_EXCLUDE=go "$BUILD" --dry-run --config "$CONF" || exit 1
  [[ "$(selected)" == 'bash go' ]] || exit 1
  expect_exit 0 "$BUILD" --dry-run --config "$CONF" --include awk || exit 1
  [[ "$(selected)" == 'awk' ]] || exit 1
  printf 'include = bash\ntargets = go\n' > "$CONF"
  expect_exit 1 "$BUILD" --dry-run --config "$CONF" || exit 1
  must_grep "$ERR" -q "my targets.conf:2: expected"
  printf 'include = bash\ninclude = go\n' > "$CONF"
  expect_exit 1 "$BUILD" --dry-run --config "$CONF" || exit 1
  must_grep "$ERR" -q 'given twice'
); then
  report PASS "config file read; options override it; bad lines rejected"
else
  report FAIL "config file"
fi

echo "== archive without the bash module =="
if (
  NOBASH="$WORKDIR/no-bash.tar.gz"
  expect_exit 0 "$BUILD" --include awk -- "$NOBASH" || exit 1
  mkdir -p "$WORKDIR/no_bash" "$WORKDIR/no_bash_out"
  tar -xzf "$NOBASH" -C "$WORKDIR/no_bash"
  DIST="$WORKDIR/no_bash/unifyweaver"
  test ! -e "$DIST/src/unifyweaver/targets/bash_target.pl" || exit 1
  cd "$BASH_PROJ"
  expect_exit 0 env UNIFYWEAVER_ROOT="$DIST" "$DIST/bin/uw" \
    compile --target bash --output "$WORKDIR/no_bash_out" family.pl grandparent/2 || exit 1
  cmp output/grandparent.sh "$WORKDIR/no_bash_out/grandparent.sh" || exit 1
); then
  report PASS "uw compile works without the separate bash module"
else
  report FAIL "archive without the bash module"
fi

echo "== nothing about the builder gets in =="
if (
  REF="$WORKDIR/reference.tar"
  PRIVATE="$WORKDIR/private.tar.gz"
  # The full archive is git's own, plus the metadata.
  git -C "$ROOT" archive --format=tar --prefix=unifyweaver/ "$COMMIT" -- init.pl src templates \
    bin LICENSE-MIT LICENSE-APACHE packaging/default_archive.manifest packaging/targets > "$REF"
  (umask 077 && "$BUILD" "$PRIVATE" > /dev/null 2>&1) || exit 1
  tar -tvf "$REF" > "$WORKDIR/ref-list.txt"
  tar -tvzf "$PRIVATE" > "$WORKDIR/private-all.txt"
  grep -v 'packaging/archive_metadata.json$' "$WORKDIR/private-all.txt" > "$WORKDIR/private-list.txt"
  cmp "$WORKDIR/ref-list.txt" "$WORKDIR/private-list.txt" || exit 1
  must_grep "$WORKDIR/private-all.txt" -Eq '^-rw-rw-r-- root/root .*archive_metadata\.json$'
  mkdir -p "$WORKDIR/ref_tree" "$WORKDIR/private_tree"
  tar -xf "$REF" -C "$WORKDIR/ref_tree"
  tar -xzf "$PRIVATE" -C "$WORKDIR/private_tree"
  rm "$WORKDIR/private_tree/unifyweaver/packaging/archive_metadata.json"
  diff -r "$WORKDIR/ref_tree" "$WORKDIR/private_tree" || exit 1
); then
  report PASS "owner, modes and content are git's, also with umask 077"
else
  report FAIL "builder details in the archive"
fi

echo "== short git commands; clear error without Python =="
if (
  SHIM="$WORKDIR/shim"
  mkdir -p "$SHIM"
  # Windows caps a command line at 32767 characters.
  printf '#!/bin/bash\nargs="$*"\n(( ${#args} < 8000 )) || { echo "command too long" >&2; exit 99; }\nexec %q "$@"\n' \
    "$(command -v git)" > "$SHIM/git"
  chmod +x "$SHIM/git"
  expect_exit 0 env PATH="$SHIM:$PATH" "$BUILD" "$WORKDIR/short.tar.gz" || exit 1
  expect_exit 0 env PATH="$SHIM:$PATH" "$BUILD" --exclude awk "$WORKDIR/short.tar.gz" || exit 1
  printf '#!/bin/bash\nexit 9\n' > "$SHIM/python3"
  cp "$SHIM/python3" "$SHIM/python"
  chmod +x "$SHIM/python3" "$SHIM/python"
  expect_exit 1 env PATH="$SHIM:$PATH" "$BUILD" "$WORKDIR/no-python.tar.gz" || exit 1
  must_grep "$ERR" -q 'needs Python 3.8'
); then
  report PASS "git commands stay short; missing Python is reported"
else
  report FAIL "command length or Python check"
fi

echo "== the working tree changes nothing =="
if (
  REPO="$WORKDIR/dirty_repo"
  git clone -q "$ROOT" "$REPO" || exit 1
  build() { "$REPO/scripts/build_default_archive.sh" "$@" >"$OUT" 2>"$ERR"; }
  build --include bash,wat "$WORKDIR/clean.tar.gz" || exit 1
  # Edited, deleted and new files, the target list's own sources among them.
  echo '% EDITED' >> "$REPO/init.pl"
  sed -i '/^target_module_depends(wat_target/d' "$REPO/src/unifyweaver/core/target_load_deps.pl"
  echo '{}' > "$REPO/packaging/targets/registry.json"
  rm "$REPO/src/unifyweaver/targets/llvm_target.pl"
  echo ':- module(zzz_target, []).' > "$REPO/src/unifyweaver/targets/zzz_target.pl"
  build --include bash,wat "$WORKDIR/dirty.tar.gz" || exit 1
  must_grep "$ERR" -q 'uncommitted changes are not included'
  must_grep "$OUT" -q "from commit $(git -C "$REPO" rev-parse HEAD)"
  cmp "$WORKDIR/clean.tar.gz" "$WORKDIR/dirty.tar.gz" || exit 1
  build --list-targets || exit 1
  must_not_grep "$OUT" -q '^zzz'
  ! build --include zzz "$WORKDIR/zzz.tar.gz" || exit 1
  must_grep "$ERR" -q 'unknown target name: zzz'
  [[ ! -e "$WORKDIR/zzz.tar.gz" ]] || exit 1

  # A commit that lacks a file its own target needs is an error, not a gap.
  git -C "$REPO" checkout -q -- . || exit 1
  git -C "$REPO" -c user.name=smoke -c user.email=smoke@example.com \
    rm -q src/unifyweaver/targets/wam_text_parser.pl || exit 1
  git -C "$REPO" -c user.name=smoke -c user.email=smoke@example.com commit -q -m 'lose a helper' || exit 1
  ! build "$WORKDIR/gap.tar.gz" || exit 1
  must_grep "$ERR" -q 'needs src/unifyweaver/targets/wam_text_parser.pl'
  [[ ! -e "$WORKDIR/gap.tar.gz" ]] || exit 1
); then
  report PASS "same archive from a clean and a dirty checkout; a missing helper is an error"
else
  report FAIL "working tree check"
fi

echo "== a committed manifest can't drop what every archive needs =="
if (
  REPO="$WORKDIR/manifest_repo"
  KEPT="$WORKDIR/kept-manifest.tar.gz"
  git clone -q "$ROOT" "$REPO" || exit 1
  echo 'old archive' > "$KEPT"
  refuses() {
    git -C "$REPO" -c user.name=smoke -c user.email=smoke@example.com commit -q -m bad || exit 1
    ! "$REPO/scripts/build_default_archive.sh" "$KEPT" >"$OUT" 2>"$ERR" || exit 1
    must_grep "$ERR" -qF "$1"
    [[ "$(cat "$KEPT")" == 'old archive' ]] || exit 1
    git -C "$REPO" reset -q --hard "$COMMIT" || exit 1
  }
  for entry in init.pl src/ bin/ packaging/default_archive.manifest; do
    sed -i "\#^$entry\$#d" "$REPO/packaging/default_archive.manifest"
    git -C "$REPO" add packaging
    refuses "has to list ${entry%/}"
  done
  echo '{}' > "$REPO/packaging/archive_metadata.json"
  git -C "$REPO" add packaging
  refuses 'is written by the build'
  [[ -z "$(find "$WORKDIR" -name 'kept-manifest.tar.gz.*')" ]] || exit 1
); then
  report PASS "incomplete manifest and committed metadata rejected; old archive kept"
else
  report FAIL "incomplete manifest"
fi

echo
echo "Filtered smoke summary: $PASS passed, $FAIL failed (workdir was $WORKDIR)"
if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
exit 0
