#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2025 John William Creighton (@s243a)
#
# Linux smoke tests against an ACTUAL built default archive, unpacked outside
# the checkout. Not part of the default archive (test script).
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

expect_exit() {
  local expected="$1"; shift
  local ec=0
  "$@" >/tmp/uw-smoke-stdout.txt 2>/tmp/uw-smoke-stderr.txt || ec=$?
  if [[ "$ec" -eq "$expected" ]]; then
    return 0
  fi
  echo "expected exit $expected, got $ec" >&2
  echo "--- stdout ---" >&2
  cat /tmp/uw-smoke-stdout.txt >&2 || true
  echo "--- stderr ---" >&2
  cat /tmp/uw-smoke-stderr.txt >&2 || true
  return 1
}

WORKDIR="$(mktemp -d /tmp/uw-archive-smoke.XXXXXX)"
ARCHIVE="$WORKDIR/unifyweaver-default.tar.gz"
DIST_PARENT="$WORKDIR/dist with spaces"
PROJ="$WORKDIR/project with spaces"
CACHE="$WORKDIR/cache with spaces"

cleanup() { rm -rf "$WORKDIR"; }
trap cleanup EXIT

mkdir -p "$DIST_PARENT" "$PROJ/output" "$CACHE"
export UNIFYWEAVER_CACHE_DIR="$CACHE"

echo "== Building archive =="
"$BUILD" "$ARCHIVE"

echo "== Unpacking outside checkout =="
tar -xzf "$ARCHIVE" -C "$DIST_PARENT"
DIST="$DIST_PARENT/unifyweaver"
UW="$DIST/bin/uw"
chmod +x "$UW"

# Snapshot install tree mtimes/contents for cache-write detection.
FIND_INSTALL_BEFORE="$(mktemp)"
FIND_INSTALL_AFTER="$(mktemp)"
( cd "$DIST" && find . -type f | sort > "$FIND_INSTALL_BEFORE" )

echo "== S1/S2: bash generate from unrelated project dir (paths with spaces) =="
cat > "$PROJ/family.pl" <<'EOF'
parent(alice, bob).
parent(bob, carol).
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
EOF

if (
  cd "$PROJ"
  expect_exit 0 "$UW" compile --target bash --output output family.pl grandparent/2
  test -f output/grandparent.sh
  test -f output/parent.sh
); then
  report PASS "out-of-tree bash compile with spaces in package and project paths"
else
  report FAIL "out-of-tree bash compile with spaces"
fi

echo "== Banner must not appear on CLI stdout =="
if (
  cd "$PROJ"
  "$UW" doctor > /tmp/uw-smoke-doctor-out.txt
  if grep -q 'Environment initialized' /tmp/uw-smoke-doctor-out.txt; then
    exit 1
  fi
  if grep -q '\[UnifyWeaver\]' /tmp/uw-smoke-doctor-out.txt; then
    # doctor output should not reuse the interactive init banner phrasing
    grep -q 'Environment initialized' /tmp/uw-smoke-doctor-out.txt && exit 1
  fi
  # Also check compile stdout
  "$UW" compile --target bash --output output2 family.pl grandparent/2 > /tmp/uw-smoke-compile-out.txt
  if grep -q 'Environment initialized' /tmp/uw-smoke-compile-out.txt; then
    exit 1
  fi
); then
  report PASS "CLI stdout has no init.pl startup banner"
else
  report FAIL "CLI stdout leaked init.pl startup banner"
fi

echo "== Packaged template fixture =="
if (
  cd "$PROJ"
  expect_exit 0 "$UW" smoke-check-template simple_function
  grep -q 'ok: loaded template simple_function from' /tmp/uw-smoke-stdout.txt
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
  # Without --project-dir / UW_PROJECT_DIR, CWD/templates must not win.
  expect_exit 0 "$UW" smoke-check-template simple_function
  grep -q 'ok: content=OTHER' /tmp/uw-smoke-stdout.txt
  grep -q "$DIST/templates" /tmp/uw-smoke-stdout.txt
  if grep -q 'FROM_CWD\|content=FROM_CWD' /tmp/uw-smoke-stdout.txt; then
    exit 1
  fi
  # A template that exists only under CWD must not resolve.
  expect_exit 1 "$UW" smoke-check-template cwd_only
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
  expect_exit 0 env UW_PROJECT_DIR="$PROJECT_A" "$UW" smoke-check-template simple_function
  grep -q 'ok: content=FROM_PROJECT' /tmp/uw-smoke-stdout.txt
  grep -q "$PROJECT_A/templates" /tmp/uw-smoke-stdout.txt
); then
  report PASS "UW_PROJECT_DIR searches project templates first"
else
  report FAIL "project dir via env template search"
fi

echo "== Template search: --project-dir overrides UW_PROJECT_DIR =="
if (
  cd "$PROJ"
  expect_exit 0 env UW_PROJECT_DIR="$PROJECT_B" \
    "$UW" smoke-check-template --project-dir "$PROJECT_A" simple_function
  grep -q 'ok: content=FROM_PROJECT' /tmp/uw-smoke-stdout.txt
  grep -q "$PROJECT_A/templates" /tmp/uw-smoke-stdout.txt
  if grep -q 'FROM_WRONG_ENV_PROJECT\|content=FROM_WRONG' /tmp/uw-smoke-stdout.txt; then
    exit 1
  fi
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
    rel_probe
  grep -q 'ok: content=FROM_RELATIVE' /tmp/uw-smoke-stdout.txt
  grep -q "$PROJECT_A/custom tmpl" /tmp/uw-smoke-stdout.txt
); then
  report PASS "relative project template location (path with spaces)"
else
  report FAIL "relative --project-templates lookup"
fi

echo "== Template search: custom --template-path-order package,project =="
if (
  cd "$PROJ"
  expect_exit 0 "$UW" smoke-check-template \
    --project-dir "$PROJECT_A" \
    --template-path-order 'package,project' \
    simple_function
  # Package copy has no FROM_PROJECT marker.
  grep -q 'ok: content=OTHER' /tmp/uw-smoke-stdout.txt
  grep -q "$DIST/templates" /tmp/uw-smoke-stdout.txt
  if grep -q 'content=FROM_PROJECT' /tmp/uw-smoke-stdout.txt; then
    exit 1
  fi
); then
  report PASS "custom template-path-order package,project"
else
  report FAIL "custom template-path-order"
fi

echo "== Relative --project-templates without project dir is an error =="
if (
  cd "$PROJ"
  expect_exit 1 "$UW" smoke-check-template --project-templates templates simple_function
  grep -qi 'requires.*project-dir\|UW_PROJECT_DIR' /tmp/uw-smoke-stderr.txt
  expect_exit 1 env UW_PROJECT_TEMPLATES=templates "$UW" smoke-check-template simple_function
  grep -qi 'requires.*project-dir\|UW_PROJECT_DIR' /tmp/uw-smoke-stderr.txt
); then
  report PASS "relative project-templates without project root errors"
else
  report FAIL "project-templates without project root should error"
fi

echo "== Three-way via uw compile: CWD vs project vs package (bash/header) =="
# Distinctive file templates for the bash compose name 'bash/header'.
# CLI uses source_order([file, generated]) so file wins when present.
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
  # No project dir: package wins (CWD templates ignored even though present).
  expect_exit 0 "$UW" compile --target bash --output out_pkg_hdr family.pl parent/2
  grep -q 'FROM_PACKAGE' out_pkg_hdr/parent.sh
  if grep -q 'FROM_CWD\|FROM_PROJECT' out_pkg_hdr/parent.sh; then
    exit 1
  fi
  # With project dir: project wins over package and CWD.
  expect_exit 0 "$UW" compile --target bash --output out_proj_hdr \
    --project-dir "$PROJECT_A" family.pl parent/2
  grep -q 'FROM_PROJECT' out_proj_hdr/parent.sh
  if grep -q 'FROM_CWD\|FROM_PACKAGE' out_proj_hdr/parent.sh; then
    exit 1
  fi
); then
  report PASS "three-way uw compile: package without --project-dir, project with it"
else
  report FAIL "three-way uw compile template search"
fi
# Remove the package-side override so later install-tree check stays clean.
rm -f "$HEADER_PKG"
rmdir "$DIST/templates/bash" 2>/dev/null || true

echo "== Missing project templates dir falls back to package =="
PROJECT_NO_TMPL="$WORKDIR/project no templates dir"
mkdir -p "$PROJECT_NO_TMPL"
# Recreate package header so fallback is observable through compile.
mkdir -p "$(dirname "$HEADER_PKG")"
cat > "$HEADER_PKG" <<'EOF'
#!/bin/bash
# FROM_PACKAGE
# {{pred}} - fact lookup

EOF
if (
  cd "$PROJ"
  expect_exit 0 "$UW" compile --target bash --output out_missing_tmpl \
    --project-dir "$PROJECT_NO_TMPL" family.pl parent/2
  grep -q 'FROM_PACKAGE' out_missing_tmpl/parent.sh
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
chmod a-r "$HEADER_PROJ"
if (
  cd "$PROJ"
  # Must fail: existing project template is unreadable — do not silently use package.
  expect_exit 1 "$UW" compile --target bash --output out_broken_tmpl \
    --project-dir "$PROJECT_A" family.pl parent/2
  # Ensure we did not produce package-marked output either.
  if [[ -f out_broken_tmpl/parent.sh ]] && grep -q 'FROM_PACKAGE' out_broken_tmpl/parent.sh; then
    exit 1
  fi
  grep -Eqi 'template_unreadable|Error|error|Permission|cannot' /tmp/uw-smoke-stderr.txt \
    || grep -Eqi 'template_unreadable|Error|error|Permission|cannot' /tmp/uw-smoke-stdout.txt
); then
  report PASS "unreadable project template errors without package fallback"
else
  echo "--- broken template stderr ---" >&2
  cat /tmp/uw-smoke-stderr.txt >&2 || true
  echo "--- broken template stdout ---" >&2
  cat /tmp/uw-smoke-stdout.txt >&2 || true
  report FAIL "broken project template should error"
fi
chmod u+r "$HEADER_PROJ" 2>/dev/null || true
rm -f "$HEADER_PKG"
rmdir "$DIST/templates/bash" 2>/dev/null || true

echo "== Bash generate with unrelated compilers removed from PATH =="
if (
  cd "$PROJ"
  # Keep only essential dirs; drop cargo/rustc/dotnet locations.
  STRIPPED_PATH="/usr/bin:/bin"
  if [[ -x /usr/local/bin/swipl ]]; then
    STRIPPED_PATH="/usr/local/bin:$STRIPPED_PATH"
  fi
  # Ensure system swipl still visible if it lives under /usr/bin
  env -i \
    PATH="$STRIPPED_PATH" \
    HOME="${HOME:-/tmp}" \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    UNIFYWEAVER_ROOT="$DIST" \
    UNIFYWEAVER_CACHE_DIR="$CACHE" \
    /bin/bash "$UW" compile --target bash --output output_stripped family.pl grandparent/2 \
      >/tmp/uw-smoke-stripped-out.txt 2>/tmp/uw-smoke-stripped-err.txt
  test -f "$PROJ/output_stripped/grandparent.sh"
  # cargo/rustc/dotnet must not be required for bash generate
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
  expect_exit 1 "$UW" compile --target bash --output output missing.pl grandparent/2
  grep -qi 'not found\|error:' /tmp/uw-smoke-stderr.txt
  expect_exit 1 "$UW" compile --target bash --output output family.pl not_a_pred
  grep -qi 'invalid predicate\|error:' /tmp/uw-smoke-stderr.txt
  expect_exit 1 "$UW" compile --target rust --output output family.pl grandparent/2
  grep -qi 'unsupported target\|error:' /tmp/uw-smoke-stderr.txt
); then
  report PASS "invalid input returns non-zero with clear messages"
else
  report FAIL "invalid input error handling"
fi

echo "== Non-zero exits: missing SWI =="
if (
  cd "$PROJ"
  # This environment may ship swipl under /bin as well as /usr/bin, so use an
  # empty PATH directory that cannot resolve swipl.
  EMPTY_BIN="$WORKDIR/empty_bin"
  mkdir -p "$EMPTY_BIN"
  # Invoke via absolute bash so the empty PATH cannot break the uw shebang
  # (/usr/bin/env bash), while still hiding swipl from command discovery.
  env -i PATH="$EMPTY_BIN" HOME="${HOME:-/tmp}" UNIFYWEAVER_ROOT="$DIST" \
    /bin/bash "$UW" doctor >/tmp/uw-smoke-stdout.txt 2>/tmp/uw-smoke-stderr.txt
  ec=$?
  [[ "$ec" -eq 2 ]]
  grep -qi 'swipl\|SWI-Prolog' /tmp/uw-smoke-stderr.txt
); then
  report PASS "missing SWI returns exit 2 with clear message"
else
  echo "--- missing SWI stderr ---" >&2
  cat /tmp/uw-smoke-stderr.txt >&2 || true
  report FAIL "missing SWI handling"
fi

echo "== Non-zero exits: invalid explicit SWI override =="
if (
  cd "$PROJ"
  expect_exit 2 env SWIPL_CMD="/no/such/swipl-binary" "$UW" doctor
  grep -qi 'SWIPL_CMD' /tmp/uw-smoke-stderr.txt
); then
  report PASS "invalid SWIPL_CMD returns exit 2 (no silent fallback)"
else
  report FAIL "invalid SWIPL_CMD handling"
fi

echo "== doctor reports SWI + package root only =="
if (
  cd "$PROJ"
  "$UW" doctor > /tmp/uw-smoke-doctor.txt
  grep -q "package root" /tmp/uw-smoke-doctor.txt
  grep -q "swipl" /tmp/uw-smoke-doctor.txt
  if grep -Eqi 'cargo|rustc|Cargo.toml|UW_TOOL_CARGO' /tmp/uw-smoke-doctor.txt; then
    exit 1
  fi
); then
  report PASS "doctor reports only SWI discovery and package root"
else
  report FAIL "doctor output scope"
fi

echo "== No cache files written into unpacked install tree =="
( cd "$DIST" && find . -type f | sort > "$FIND_INSTALL_AFTER" )
if diff -u "$FIND_INSTALL_BEFORE" "$FIND_INSTALL_AFTER" >/tmp/uw-smoke-install-diff.txt; then
  if [[ -d "$DIST/templates/cache" ]]; then
    report FAIL "templates/cache appeared under install tree"
  else
    report PASS "install tree unchanged (no cache writes into package)"
  fi
else
  cat /tmp/uw-smoke-install-diff.txt || true
  report FAIL "install tree gained/lost files during smoke"
fi

# Run generated bash quickly
echo "== Generated bash executes =="
if (
  cd "$PROJ/output"
  # shellcheck disable=SC1091
  source ./parent.sh
  # shellcheck disable=SC1091
  source ./grandparent.sh
  out="$(grandparent)"
  echo "$out" | grep -q 'alice:carol'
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
