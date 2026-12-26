#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Linux smoke tests against an ACTUAL built default archive, unpacked outside
# the checkout. Not part of the default archive (test script).
#
# Note: bash ignores set -e inside `if ( ... ); then` conditions, so every
# required assertion below uses `|| exit 1` (or a helper that exits).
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

WORKDIR="$(mktemp -d /tmp/uw-archive-smoke.XXXXXX)"
ARCHIVE="$WORKDIR/unifyweaver-default.tar.gz"
DIST_PARENT="$WORKDIR/dist with spaces"
PROJ="$WORKDIR/project with spaces"
CACHE="$WORKDIR/cache with spaces"
SMOKE_OUT="$WORKDIR/stdout.txt"
SMOKE_ERR="$WORKDIR/stderr.txt"
FIND_INSTALL_BEFORE="$WORKDIR/install_before.txt"
FIND_INSTALL_AFTER="$WORKDIR/install_after.txt"
INSTALL_DIFF="$WORKDIR/install_diff.txt"

cleanup() { rm -rf "$WORKDIR"; }
trap cleanup EXIT

mkdir -p "$DIST_PARENT" "$PROJ/output" "$CACHE"
export UNIFYWEAVER_CACHE_DIR="$CACHE"

expect_exit() {
  local expected="$1"; shift
  local ec=0
  "$@" >"$SMOKE_OUT" 2>"$SMOKE_ERR" || ec=$?
  if [[ "$ec" -eq "$expected" ]]; then
    return 0
  fi
  echo "expected exit $expected, got $ec" >&2
  echo "--- stdout ---" >&2
  cat "$SMOKE_OUT" >&2 || true
  echo "--- stderr ---" >&2
  cat "$SMOKE_ERR" >&2 || true
  return 1
}

# Fail the surrounding `( ... )` group when a required grep misses.
must_grep() {
  local file="$1"; shift
  if ! grep "$@" "$file"; then
    echo "assertion failed: grep $* -- $file" >&2
    echo "--- file begin ---" >&2
    cat "$file" >&2 || true
    echo "--- file end ---" >&2
    exit 1
  fi
}

must_not_grep() {
  local file="$1"; shift
  if grep "$@" "$file"; then
    echo "assertion failed: must NOT match grep $* -- $file" >&2
    echo "--- file begin ---" >&2
    cat "$file" >&2 || true
    echo "--- file end ---" >&2
    exit 1
  fi
}

# Make a path unreadable even when the suite runs as root (root can read mode 000).
# Non-root: chmod a-r. Root: chown to nobody and run the compile as nobody.
UNREADABLE_RUN_AS=""
make_unreadable() {
  local path="$1"
  UNREADABLE_RUN_AS=""
  if [[ "$(id -u)" -eq 0 ]]; then
    if id -u nobody >/dev/null 2>&1; then
      chown nobody "$path" 2>/dev/null || chown nobody:nogroup "$path"
      chmod 000 "$path"
      # mktemp -d is 0700: let nobody reach the package and write its output.
      chmod 755 "$WORKDIR"
      chmod -R a+rwX "$PROJ" "$CACHE"
      UNREADABLE_RUN_AS=nobody
    else
      echo "error: running as root but no 'nobody' user to make files unreadable" >&2
      exit 1
    fi
  else
    chmod a-r "$path"
  fi
}

run_as_unreadable_user() {
  if [[ -n "$UNREADABLE_RUN_AS" ]]; then
    if command -v runuser >/dev/null 2>&1; then
      runuser -u "$UNREADABLE_RUN_AS" -- env \
        HOME="${HOME:-/tmp}" \
        UNIFYWEAVER_ROOT="$DIST" \
        UNIFYWEAVER_CACHE_DIR="$CACHE" \
        "$@"
    else
      su -s /bin/bash "$UNREADABLE_RUN_AS" -c \
        "env HOME='${HOME:-/tmp}' UNIFYWEAVER_ROOT='$DIST' UNIFYWEAVER_CACHE_DIR='$CACHE' $(printf '%q ' "$@")"
    fi
  else
    "$@"
  fi
}

echo "== Building archive =="
"$BUILD" "$ARCHIVE"

echo "== Archive comes from the commit, not the working tree =="
if (
  REPO="$WORKDIR/repo copy"
  DIRTY="$WORKDIR/dirty.tar.gz"
  git clone -q "$ROOT" "$REPO" || exit 1
  echo untracked > "$REPO/src/untracked.txt"
  echo ignored > "$REPO/templates/ignored.log"
  git -C "$REPO" check-ignore -q templates/ignored.log || exit 1
  echo '% EDITED' >> "$REPO/init.pl"
  echo 'src/untracked.txt' >> "$REPO/packaging/default_archive.manifest"
  "$REPO/scripts/build_default_archive.sh" "$DIRTY" > "$SMOKE_OUT" 2> "$SMOKE_ERR" || exit 1
  must_grep "$SMOKE_OUT" -q "from commit $(git -C "$REPO" rev-parse HEAD)"
  tar -tzf "$DIRTY" > "$WORKDIR/dirty-list.txt" || exit 1
  must_not_grep "$WORKDIR/dirty-list.txt" -E 'untracked\.txt|ignored\.log'
  tar -xzOf "$DIRTY" unifyweaver/init.pl > "$WORKDIR/dirty-init.pl" || exit 1
  must_not_grep "$WORKDIR/dirty-init.pl" 'EDITED'
  tar -tvzf "$DIRTY" unifyweaver/bin/uw > "$WORKDIR/uw-mode.txt" || exit 1
  must_grep "$WORKDIR/uw-mode.txt" -q '^-rwxr.xr.x'

  # A manifest entry the commit lacks is an error and leaves the old archive alone.
  cp "$DIRTY" "$WORKDIR/before.tar.gz"
  git -C "$REPO" checkout -q -- packaging/default_archive.manifest || exit 1
  echo 'no_such_entry' >> "$REPO/packaging/default_archive.manifest"
  git -C "$REPO" -c user.name=smoke -c user.email=smoke@localhost -c commit.gpgsign=false \
    commit -q -m 'bad manifest' packaging/default_archive.manifest || exit 1
  ! "$REPO/scripts/build_default_archive.sh" "$DIRTY" > "$SMOKE_OUT" 2> "$SMOKE_ERR" || exit 1
  must_grep "$SMOKE_ERR" -q 'no_such_entry'
  cmp "$DIRTY" "$WORKDIR/before.tar.gz" || exit 1
  [[ "$(ls "$WORKDIR"/dirty.tar.gz*)" == "$DIRTY" ]] || exit 1
); then
  report PASS "archive built from the commit; bad manifest leaves the old archive"
else
  report FAIL "archive source"
fi
rm -rf "$WORKDIR/repo copy"

echo "== Unpacking outside checkout =="
tar -xzf "$ARCHIVE" -C "$DIST_PARENT"
DIST="$DIST_PARENT/unifyweaver"
UW="$DIST/bin/uw"
chmod +x "$UW"

( cd "$DIST" && find . -type f | sort > "$FIND_INSTALL_BEFORE" )

echo "== S1/S2: bash generate from unrelated project dir (paths with spaces) =="
cat > "$PROJ/family.pl" <<'EOF'
parent(alice, bob).
parent(bob, carol).
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
EOF

if (
  cd "$PROJ"
  expect_exit 0 "$UW" compile --target bash --output output family.pl grandparent/2 || exit 1
  test -f output/grandparent.sh || exit 1
  test -f output/parent.sh || exit 1
); then
  report PASS "out-of-tree bash compile with spaces in package and project paths"
else
  report FAIL "out-of-tree bash compile with spaces"
fi

echo "== Banner must not appear on CLI stdout =="
if (
  cd "$PROJ"
  "$UW" doctor >"$WORKDIR/doctor-out.txt" || exit 1
  must_not_grep "$WORKDIR/doctor-out.txt" -q 'Environment initialized'
  "$UW" compile --target bash --output output2 family.pl grandparent/2 >"$WORKDIR/compile-out.txt" || exit 1
  must_not_grep "$WORKDIR/compile-out.txt" -q 'Environment initialized'
); then
  report PASS "CLI stdout has no init.pl startup banner"
else
  report FAIL "CLI stdout leaked init.pl startup banner"
fi

echo "== Packaged template fixture =="
if (
  cd "$PROJ"
  expect_exit 0 "$UW" smoke-check-template simple_function || exit 1
  must_grep "$SMOKE_OUT" -q 'ok: loaded template simple_function from'
); then
  report PASS "fixture reads packaged template from install root"
else
  report FAIL "packaged template load"
fi

echo "== Template search: no project dir => package only (ignore CWD templates/) =="
if (
  cd "$PROJ"
  mkdir -p templates
  cat > templates/simple_function.tmpl.sh <<'EOF'
# FROM_CWD
# Template: simple_function
EOF
  cat > templates/cwd_only.tmpl.sh <<'EOF'
# FROM_CWD
# Template: cwd_only
EOF
  expect_exit 0 "$UW" smoke-check-template simple_function || exit 1
  must_grep "$SMOKE_OUT" -q 'ok: content=OTHER'
  must_grep "$SMOKE_OUT" -q "$DIST/templates"
  must_not_grep "$SMOKE_OUT" -Eq 'FROM_CWD|content=FROM_CWD'
  expect_exit 1 "$UW" smoke-check-template cwd_only || exit 1
); then
  report PASS "no project dir searches package only (CWD templates ignored)"
else
  report FAIL "package-only template search ignored CWD incorrectly"
fi

echo "== Template search: project dir via env (project first, then package) =="
PROJECT_A="$WORKDIR/project A with spaces"
PROJECT_B="$WORKDIR/project B with spaces"
mkdir -p "$PROJECT_A/templates" "$PROJECT_B/templates"
cat > "$PROJECT_A/templates/simple_function.tmpl.sh" <<'EOF'
# FROM_PROJECT
# Template: simple_function
EOF
cat > "$PROJECT_B/templates/simple_function.tmpl.sh" <<'EOF'
# FROM_WRONG_ENV_PROJECT
# Template: simple_function
EOF
if (
  cd "$PROJ"
  expect_exit 0 env UW_PROJECT_DIR="$PROJECT_A" "$UW" smoke-check-template simple_function || exit 1
  must_grep "$SMOKE_OUT" -q 'ok: content=FROM_PROJECT'
  must_grep "$SMOKE_OUT" -q "$PROJECT_A/templates"
); then
  report PASS "UW_PROJECT_DIR searches project templates first"
else
  report FAIL "project dir via env template search"
fi

echo "== Template search: --project-dir overrides UW_PROJECT_DIR =="
if (
  cd "$PROJ"
  expect_exit 0 env UW_PROJECT_DIR="$PROJECT_B" \
    "$UW" smoke-check-template --project-dir "$PROJECT_A" simple_function || exit 1
  must_grep "$SMOKE_OUT" -q 'ok: content=FROM_PROJECT'
  must_grep "$SMOKE_OUT" -q "$PROJECT_A/templates"
  must_not_grep "$SMOKE_OUT" -Eq 'FROM_WRONG_ENV_PROJECT|content=FROM_WRONG'
); then
  report PASS "--project-dir overrides UW_PROJECT_DIR"
else
  report FAIL "CLI project-dir override of env"
fi

echo "== Template search: relative --project-templates under project dir =="
mkdir -p "$PROJECT_A/custom tmpl"
cat > "$PROJECT_A/custom tmpl/rel_probe.tmpl.sh" <<'EOF'
# FROM_RELATIVE
# Template: rel_probe
EOF
if (
  cd "$PROJ"
  expect_exit 0 "$UW" smoke-check-template \
    --project-dir "$PROJECT_A" \
    --project-templates "custom tmpl" \
    rel_probe || exit 1
  must_grep "$SMOKE_OUT" -q 'ok: content=FROM_RELATIVE'
  must_grep "$SMOKE_OUT" -q "$PROJECT_A/custom tmpl"
); then
  report PASS "relative project template location (path with spaces)"
else
  report FAIL "relative --project-templates lookup"
fi

echo "== Template search: --project-templates . uses project root =="
# Header lives directly under the project root (not under templates/).
mkdir -p "$PROJECT_A/bash"
cat > "$PROJECT_A/bash/header.tmpl.sh" <<'EOF'
#!/bin/bash
# FROM_DOT_ROOT
# {{pred}} - fact lookup

EOF
if (
  cd "$PROJ"
  expect_exit 0 "$UW" compile --target bash --output out_dot_root \
    --project-dir "$PROJECT_A" --project-templates . family.pl parent/2 || exit 1
  must_grep out_dot_root/parent.sh -q 'FROM_DOT_ROOT'
  must_not_grep out_dot_root/parent.sh -Eq 'FROM_CWD|FROM_PACKAGE|FROM_PROJECT'
); then
  report PASS "--project-templates . uses project root via uw compile"
else
  report FAIL "--project-templates . project-root template"
fi

echo "== Template search: custom --template-path-order package,project =="
if (
  cd "$PROJ"
  expect_exit 0 "$UW" smoke-check-template \
    --project-dir "$PROJECT_A" \
    --template-path-order 'package,project' \
    simple_function || exit 1
  must_grep "$SMOKE_OUT" -q 'ok: content=OTHER'
  must_grep "$SMOKE_OUT" -q "$DIST/templates"
  must_not_grep "$SMOKE_OUT" -q 'content=FROM_PROJECT'
); then
  report PASS "custom template-path-order package,project"
else
  report FAIL "custom template-path-order"
fi

echo "== Empty / comma-only --template-path-order is an error =="
if (
  cd "$PROJ"
  expect_exit 1 "$UW" doctor --project-dir "$PROJECT_A" --template-path-order '' || exit 1
  must_grep "$SMOKE_ERR" -qi 'empty or comma-only\|template-path-order'
  expect_exit 1 "$UW" doctor --project-dir "$PROJECT_A" --template-path-order ',' || exit 1
  must_grep "$SMOKE_ERR" -qi 'empty or comma-only\|template-path-order'
  expect_exit 1 env UW_TEMPLATE_PATH_ORDER=',' "$UW" doctor --project-dir "$PROJECT_A" || exit 1
  must_grep "$SMOKE_ERR" -qi 'empty or comma-only\|template-path-order'
); then
  report PASS "empty/comma-only template-path-order rejected"
else
  report FAIL "empty template-path-order rejection"
fi

echo "== Relative --project-templates without project dir is an error =="
if (
  cd "$PROJ"
  expect_exit 1 "$UW" smoke-check-template --project-templates templates simple_function || exit 1
  must_grep "$SMOKE_ERR" -Eqi 'requires.*project-dir|UW_PROJECT_DIR'
  expect_exit 1 env UW_PROJECT_TEMPLATES=templates "$UW" smoke-check-template simple_function || exit 1
  must_grep "$SMOKE_ERR" -Eqi 'requires.*project-dir|UW_PROJECT_DIR'
); then
  report PASS "relative project-templates without project root errors"
else
  report FAIL "project-templates without project root should error"
fi

echo "== Three-way via uw compile: CWD vs project vs package (bash/header) =="
HEADER_CWD="$PROJ/templates/bash/header.tmpl.sh"
HEADER_PROJ="$PROJECT_A/templates/bash/header.tmpl.sh"
HEADER_PKG="$DIST/templates/bash/header.tmpl.sh"
mkdir -p "$(dirname "$HEADER_CWD")" "$(dirname "$HEADER_PROJ")" "$(dirname "$HEADER_PKG")"
cat > "$HEADER_CWD" <<'EOF'
#!/bin/bash
# FROM_CWD
# {{pred}} - fact lookup

EOF
cat > "$HEADER_PROJ" <<'EOF'
#!/bin/bash
# FROM_PROJECT
# {{pred}} - fact lookup

EOF
cat > "$HEADER_PKG" <<'EOF'
#!/bin/bash
# FROM_PACKAGE
# {{pred}} - fact lookup

EOF
if (
  cd "$PROJ"
  expect_exit 0 "$UW" compile --target bash --output out_pkg_hdr family.pl parent/2 || exit 1
  must_grep out_pkg_hdr/parent.sh -q 'FROM_PACKAGE'
  must_not_grep out_pkg_hdr/parent.sh -Eq 'FROM_CWD|FROM_PROJECT'
  expect_exit 0 "$UW" compile --target bash --output out_proj_hdr \
    --project-dir "$PROJECT_A" family.pl parent/2 || exit 1
  must_grep out_proj_hdr/parent.sh -q 'FROM_PROJECT'
  must_not_grep out_proj_hdr/parent.sh -Eq 'FROM_CWD|FROM_PACKAGE'
); then
  report PASS "three-way uw compile: package without --project-dir, project with it"
else
  report FAIL "three-way uw compile template search"
fi
rm -f "$HEADER_PKG"
rmdir "$DIST/templates/bash" 2>/dev/null || true

echo "== Missing project templates dir falls back to package =="
PROJECT_NO_TMPL="$WORKDIR/project no templates dir"
mkdir -p "$PROJECT_NO_TMPL"
mkdir -p "$(dirname "$HEADER_PKG")"
cat > "$HEADER_PKG" <<'EOF'
#!/bin/bash
# FROM_PACKAGE
# {{pred}} - fact lookup

EOF
if (
  cd "$PROJ"
  expect_exit 0 "$UW" compile --target bash --output out_missing_tmpl \
    --project-dir "$PROJECT_NO_TMPL" family.pl parent/2 || exit 1
  must_grep out_missing_tmpl/parent.sh -q 'FROM_PACKAGE'
); then
  report PASS "missing <project>/templates falls back to package"
else
  report FAIL "missing project templates dir fallback"
fi
rm -f "$HEADER_PKG"
rmdir "$DIST/templates/bash" 2>/dev/null || true

echo "== Broken (unreadable) project template is an error (no package fallback) =="
mkdir -p "$(dirname "$HEADER_PROJ")" "$(dirname "$HEADER_PKG")"
cat > "$HEADER_PROJ" <<'EOF'
#!/bin/bash
# FROM_PROJECT
# {{pred}} - fact lookup

EOF
cat > "$HEADER_PKG" <<'EOF'
#!/bin/bash
# FROM_PACKAGE
# {{pred}} - fact lookup

EOF
make_unreadable "$HEADER_PROJ"
if (
  cd "$PROJ"
  # Must fail: existing project template is unreadable — do not silently use package.
  expect_exit 1 run_as_unreadable_user "$UW" compile --target bash --output out_broken_tmpl \
    --project-dir "$PROJECT_A" family.pl parent/2 || exit 1
  if [[ -f out_broken_tmpl/parent.sh ]]; then
    must_not_grep out_broken_tmpl/parent.sh -q 'FROM_PACKAGE'
  fi
  # Require the dedicated error term, not just any error text.
  if ! grep -q 'template_unreadable' "$SMOKE_ERR" && ! grep -q 'template_unreadable' "$SMOKE_OUT"; then
    echo "assertion failed: expected template_unreadable in output" >&2
    cat "$SMOKE_ERR" >&2 || true
    cat "$SMOKE_OUT" >&2 || true
    exit 1
  fi
); then
  report PASS "unreadable project template errors without package fallback"
else
  echo "--- broken template stderr ---" >&2
  cat "$SMOKE_ERR" >&2 || true
  echo "--- broken template stdout ---" >&2
  cat "$SMOKE_OUT" >&2 || true
  report FAIL "broken project template should error"
fi
if [[ -n "$UNREADABLE_RUN_AS" ]]; then
  chown "$(id -u):$(id -g)" "$HEADER_PROJ" 2>/dev/null || true
fi
chmod u+r "$HEADER_PROJ" 2>/dev/null || true
rm -f "$HEADER_PKG"
rmdir "$DIST/templates/bash" 2>/dev/null || true

echo "== Bash generate with unrelated compilers removed from PATH =="
if (
  cd "$PROJ"
  STRIPPED_PATH="/usr/bin:/bin"
  if [[ -x /usr/local/bin/swipl ]]; then
    STRIPPED_PATH="/usr/local/bin:$STRIPPED_PATH"
  fi
  env -i \
    PATH="$STRIPPED_PATH" \
    HOME="${HOME:-/tmp}" \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    UNIFYWEAVER_ROOT="$DIST" \
    UNIFYWEAVER_CACHE_DIR="$CACHE" \
    /bin/bash "$UW" compile --target bash --output output_stripped family.pl grandparent/2 \
      >"$WORKDIR/stripped-out.txt" 2>"$WORKDIR/stripped-err.txt" || exit 1
  test -f "$PROJ/output_stripped/grandparent.sh" || exit 1
  if command -v cargo >/dev/null 2>&1; then
    case ":$STRIPPED_PATH:" in
      *":$(dirname "$(command -v cargo)")":*) exit 1 ;;
    esac
  fi
); then
  report PASS "bash generate without cargo/rustc/dotnet on PATH"
else
  report FAIL "bash generate with stripped PATH"
fi

echo "== Non-zero exits: invalid input =="
if (
  cd "$PROJ"
  expect_exit 1 "$UW" compile --target bash --output output missing.pl grandparent/2 || exit 1
  must_grep "$SMOKE_ERR" -Eqi 'not found|error:'
  expect_exit 1 "$UW" compile --target bash --output output family.pl not_a_pred || exit 1
  must_grep "$SMOKE_ERR" -Eqi 'invalid predicate|error:'
  expect_exit 1 "$UW" compile --target rust --output output family.pl grandparent/2 || exit 1
  must_grep "$SMOKE_ERR" -Eqi 'unsupported target|error:'
); then
  report PASS "invalid input returns non-zero with clear messages"
else
  report FAIL "invalid input error handling"
fi

echo "== Success means the compile step finished =="
if (
  cd "$PROJ"
  printf 'parent(alice, bob).\nparent(bob carol).\n' > bad_clause.pl
  printf ':- ensure_loaded(bad_clause).\nchild(X, Y) :- parent(Y, X).\n' > bad_include.pl
  printf 'parent(alice, bob).\n:- initialization(true).\n' > init_returns.pl
  printf 'parent(alice, bob).\n:- initialization(main).\nmain :- halt(0).\n' > init_halt0.pl
  printf 'parent(alice, bob).\n:- halt(3).\n' > halt3.pl
  mkdir -p out_keep
  echo keep > out_keep/parent.sh
  for input in bad_clause bad_include init_halt0 halt3; do
    expect_exit 1 "$UW" compile --target bash --output out_keep "$input.pl" parent/2 || exit 1
    must_grep "$SMOKE_ERR" -q 'compile did not finish'
    [[ "$(ls out_keep)" == parent.sh && "$(cat out_keep/parent.sh)" == keep ]] || exit 1
  done
  # A stray variable must not switch the parent's check off.
  expect_exit 1 env UW_COMPILE_RECEIPT="$WORKDIR/stray" "$UW" \
    compile --target bash --output out_keep init_halt0.pl parent/2 || exit 1
  mkdir -p "$WORKDIR/receipts"
  expect_exit 0 env TMP="$WORKDIR/receipts" TEMP="$WORKDIR/receipts" "$UW" \
    compile --target bash --output out_receipt init_returns.pl parent/2 || exit 1
  [[ -z "$(ls "$WORKDIR/receipts")" ]] || exit 1
  expect_exit 0 "$UW" compile --target bash --output out_init init_returns.pl parent/2 || exit 1
  test -s out_init/parent.sh || exit 1
); then
  report PASS "load errors and early halt fail and leave the output directory alone"
else
  report FAIL "compile reported success without finishing"
fi

echo "== Non-zero exits: missing SWI =="
if (
  cd "$PROJ"
  EMPTY_BIN="$WORKDIR/empty_bin"
  mkdir -p "$EMPTY_BIN"
  env -i PATH="$EMPTY_BIN" HOME="${HOME:-/tmp}" UNIFYWEAVER_ROOT="$DIST" \
    /bin/bash "$UW" doctor >"$SMOKE_OUT" 2>"$SMOKE_ERR"
  ec=$?
  [[ "$ec" -eq 2 ]] || exit 1
  must_grep "$SMOKE_ERR" -Eqi 'swipl|SWI-Prolog'
); then
  report PASS "missing SWI returns exit 2 with clear message"
else
  echo "--- missing SWI stderr ---" >&2
  cat "$SMOKE_ERR" >&2 || true
  report FAIL "missing SWI handling"
fi

echo "== Non-zero exits: invalid explicit SWI override =="
if (
  cd "$PROJ"
  expect_exit 2 env SWIPL_CMD="/no/such/swipl-binary" "$UW" doctor || exit 1
  must_grep "$SMOKE_ERR" -qi 'SWIPL_CMD'
  expect_exit 2 env SWIPL_CMD="$PROJ" "$UW" doctor || exit 1
  must_grep "$SMOKE_ERR" -q 'not an existing file'
); then
  report PASS "invalid SWIPL_CMD returns exit 2 (no silent fallback)"
else
  report FAIL "invalid SWIPL_CMD handling"
fi

echo "== doctor reports SWI + package root only =="
if (
  cd "$PROJ"
  "$UW" doctor >"$WORKDIR/doctor.txt" || exit 1
  must_grep "$WORKDIR/doctor.txt" -q "package root"
  must_grep "$WORKDIR/doctor.txt" -q "swipl"
  must_not_grep "$WORKDIR/doctor.txt" -Eqi 'cargo|rustc|Cargo.toml|UW_TOOL_CARGO'
); then
  report PASS "doctor reports only SWI discovery and package root"
else
  report FAIL "doctor output scope"
fi

echo "== No cache files written into unpacked install tree =="
( cd "$DIST" && find . -type f | sort > "$FIND_INSTALL_AFTER" )
if diff -u "$FIND_INSTALL_BEFORE" "$FIND_INSTALL_AFTER" >"$INSTALL_DIFF"; then
  if [[ -d "$DIST/templates/cache" ]]; then
    report FAIL "templates/cache appeared under install tree"
  else
    report PASS "install tree unchanged (no cache writes into package)"
  fi
else
  cat "$INSTALL_DIFF" || true
  report FAIL "install tree gained/lost files during smoke"
fi

echo "== Generated bash executes =="
if (
  cd "$PROJ/output"
  # shellcheck disable=SC1091
  source ./parent.sh
  # shellcheck disable=SC1091
  source ./grandparent.sh
  out="$(grandparent)"
  echo "$out" | grep -q 'alice:carol' || exit 1
); then
  report PASS "generated bash runs and prints alice:carol"
else
  report FAIL "generated bash execution"
fi

echo
echo "Smoke summary: $PASS passed, $FAIL failed (workdir was $WORKDIR)"
if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
exit 0
