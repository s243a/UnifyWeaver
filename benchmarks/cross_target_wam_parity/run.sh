#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
#
# Small cross-target parity matrix against SWI:
#   keyed lookup of 200 edge(kN, N) facts (JS/Rust clause search, not T9)
#   recursion cfib/2
#   member enumeration cmem(X, [a,b,c])
#   retry with nested failure and a duplicate
#
#   bash benchmarks/cross_target_wam_parity/run.sh
#   bash benchmarks/cross_target_wam_parity/run.sh --root /path/to/checkout --out /tmp/parity
#
# Exit status is nonzero if a build fails, a harness is broken, or any
# answer list mismatches SWI. Missing and extra answers are counted with
# multiplicity, so a dropped duplicate is reported as missing.
#
set -euo pipefail

DRIVER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DRIVER_DIR/../.." && pwd)"
OUT=""
RC=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) ROOT="$(cd "$2" && pwd)"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT" ]]; then
  OUT="$(mktemp -d /tmp/wam_parity.XXXXXX)"
fi
mkdir -p "$OUT"

echo "root=$ROOT"
echo "sha=$(git -C "$ROOT" rev-parse HEAD)"
echo "swi=$(swipl --version | head -n 1)"
echo "node=$(node --version)"
echo "rustc=$(rustc --version)"

mark_broken() {
  echo "HARNESS_BROKEN $*"
  RC=1
}

compile_t0=$(date +%s.%N)
(
  cd "$ROOT"
  swipl -q -g true -t halt "$DRIVER_DIR/compile.pl" -- "$ROOT" "$OUT"
)
compile_t1=$(date +%s.%N)
python3 -c "print('generation_s=%.3f' % (float('$compile_t1') - float('$compile_t0')))"

# Build Rust crates once; Cells is a runtime flag on the same binary.
# Drop any previous binary first so a failed rebuild cannot run a stale one.
for name_mod in lookup:uw_parity_lookup fib:uw_parity_fib member:uw_parity_member retry:uw_parity_retry; do
  name="${name_mod%%:*}"
  mod="${name_mod##*:}"
  rsdir="$OUT/$name/rsproj"
  sed "s/uw_parity/${mod}/g" "$DRIVER_DIR/rust_enum.rs" > "$rsdir/src/main.rs"
  rm -f "$rsdir/target/debug/bench" "$rsdir/target/debug/bench.exe"
  build_t0=$(date +%s.%N)
  if (cd "$rsdir" && cargo build --offline -q); then
    build_t1=$(date +%s.%N)
    python3 -c "print('rust_build_${name}_s=%.3f' % (float('$build_t1') - float('$build_t0')))"
  else
    mark_broken "rust_build $name"
  fi
done

compare_lists() {
  local case="$1" target="$2" swi="$3" got="$4"
  python3 - "$case" "$target" "$swi" "$got" <<'PY'
import sys
from collections import Counter
case, target, swi_path, got_path = sys.argv[1:]

def load(p):
    try:
        with open(p) as f:
            return [ln.strip() for ln in f if ln.strip()]
    except FileNotFoundError:
        return None

def bag_diff(need, have):
    remaining = Counter(have)
    out = []
    for item in need:
        if remaining[item] > 0:
            remaining[item] -= 1
        else:
            out.append(item)
    return out

swi = load(swi_path)
got = load(got_path)
if got is None:
    print(f"{case} {target} HARNESS_BROKEN missing_output")
    raise SystemExit(1)
if swi is None:
    print(f"{case} {target} HARNESS_BROKEN missing_swi")
    raise SystemExit(1)
missing = bag_diff(swi, got)
extra = bag_diff(got, swi)
# order-sensitive: also report ordered mismatch even if bags match
ordered = swi != got
status = "OK"
exit_code = 0
if missing or extra or ordered:
    status = "MISMATCH"
    exit_code = 1
print(f"{case} {target} {status} n_swi={len(swi)} n_got={len(got)} missing={len(missing)} extra={len(extra)} ordered_mismatch={ordered}")
if missing[:8]:
    print("  missing_sample", missing[:8])
if extra[:8]:
    print("  extra_sample", extra[:8])
if ordered and not missing and not extra:
    print("  swi", swi)
    print("  got", got)
raise SystemExit(exit_code)
PY
}

run_js_lookup() {
  local jsdir="$OUT/lookup/jsproj/js"
  : > "$OUT/js_lookup.txt"
  local i
  for i in $(seq 0 199); do
    if ! node "$DRIVER_DIR/enum_js.js" "$jsdir" lookup/2 "k$i" _ >> "$OUT/js_lookup.txt"; then
      mark_broken "js_lookup k$i"
    fi
  done
}
run_js_fib() {
  local jsdir="$OUT/fib/jsproj/js"
  : > "$OUT/js_fib.txt"
  local n
  for n in $(seq 0 10); do
    if ! node "$DRIVER_DIR/enum_js.js" "$jsdir" cfib/2 "$n" _ >> "$OUT/js_fib.txt"; then
      mark_broken "js_fib $n"
    fi
  done
}
run_js_member() {
  if ! node "$DRIVER_DIR/enum_js.js" "$OUT/member/jsproj/js" cmem/2 _ "[a,b,c]" > "$OUT/js_member.txt"; then
    mark_broken "js_member"
  fi
}
run_js_retry() {
  if ! node "$DRIVER_DIR/enum_js.js" "$OUT/retry/jsproj/js" js_retry_enum/1 _ > "$OUT/js_retry.txt"; then
    mark_broken "js_retry"
  fi
}

run_rs() {
  local cells="$1" tag="$2"
  local envpref=()
  if [[ "$cells" == "1" ]]; then
    envpref=(env UW_WAM_CELLS=1)
  else
    # Rust enables Cells when UW_WAM_CELLS is present, including the value 0.
    envpref=(env -u UW_WAM_CELLS)
  fi
  local bin_lookup="$OUT/lookup/rsproj/target/debug/bench"
  local bin_fib="$OUT/fib/rsproj/target/debug/bench"
  local bin_member="$OUT/member/rsproj/target/debug/bench"
  local bin_retry="$OUT/retry/rsproj/target/debug/bench"
  : > "$OUT/${tag}_lookup.txt"
  local i n
  if [[ -x "$bin_lookup" ]]; then
    for i in $(seq 0 199); do
      if ! "${envpref[@]}" "$bin_lookup" lookup/2 "k$i" _ >> "$OUT/${tag}_lookup.txt"; then
        mark_broken "${tag}_lookup k$i"
      fi
    done
  else
    mark_broken "${tag}_lookup missing_bin"
    : > "$OUT/${tag}_lookup.txt"
  fi
  : > "$OUT/${tag}_fib.txt"
  if [[ -x "$bin_fib" ]]; then
    for n in $(seq 0 10); do
      if ! "${envpref[@]}" "$bin_fib" cfib/2 "$n" _ >> "$OUT/${tag}_fib.txt"; then
        mark_broken "${tag}_fib $n"
      fi
    done
  else
    mark_broken "${tag}_fib missing_bin"
  fi
  if [[ -x "$bin_member" ]]; then
    if ! "${envpref[@]}" "$bin_member" cmem/2 _ "[a,b,c]" > "$OUT/${tag}_member.txt"; then
      mark_broken "${tag}_member"
    fi
  else
    mark_broken "${tag}_member missing_bin"
    : > "$OUT/${tag}_member.txt"
  fi
  if [[ -x "$bin_retry" ]]; then
    if ! "${envpref[@]}" "$bin_retry" js_retry_enum/1 _ > "$OUT/${tag}_retry.txt"; then
      mark_broken "${tag}_retry"
    fi
  else
    mark_broken "${tag}_retry missing_bin"
    : > "$OUT/${tag}_retry.txt"
  fi
}

swipl -q -g true -t halt "$DRIVER_DIR/swi_oracle.pl" -- "$ROOT" lookup > "$OUT/swi_lookup.txt"
swipl -q -g true -t halt "$DRIVER_DIR/swi_oracle.pl" -- "$ROOT" fib > "$OUT/swi_fib.txt"
swipl -q -g true -t halt "$DRIVER_DIR/swi_oracle.pl" -- "$ROOT" member > "$OUT/swi_member.txt"
swipl -q -g true -t halt "$DRIVER_DIR/swi_oracle.pl" -- "$ROOT" retry > "$OUT/swi_retry.txt"

run_js_lookup
run_js_fib
run_js_member
run_js_retry
run_rs 0 rust_value
run_rs 1 rust_cells

echo "=== SWI oracle ==="
echo -n "lookup "; wc -l < "$OUT/swi_lookup.txt"
echo -n "fib "; cat "$OUT/swi_fib.txt" | tr '\n' ';'; echo
echo -n "member "; cat "$OUT/swi_member.txt" | tr '\n' ' '; echo
echo -n "retry "; cat "$OUT/swi_retry.txt" | tr '\n' ' '; echo

echo "=== matrix ==="
for case in lookup fib member retry; do
  compare_lists "$case" js "$OUT/swi_$case.txt" "$OUT/js_$case.txt" || RC=1
  compare_lists "$case" rust_value "$OUT/swi_$case.txt" "$OUT/rust_value_$case.txt" || RC=1
  compare_lists "$case" rust_cells "$OUT/swi_$case.txt" "$OUT/rust_cells_$case.txt" || RC=1
done

exit "$RC"
