#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
#
# Warmed JavaScript WAM timing for cfib(10,55), cmem/2, and retry
# enumeration of js_retry_enum/1 (ordered answers a, b, a).
# Profiling is off.  Point --root at a UnifyWeaver checkout to compile
# that revision's runtime (before/after comparison).
#
#   bash benchmarks/js_wam_fib_member/run.sh
#   bash benchmarks/js_wam_fib_member/run.sh --root /path/to/other/checkout
#
set -euo pipefail

DRIVER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DRIVER_DIR/../.." && pwd)"
OUT=""
TRIALS=7
FIB_WARMUP=200
FIB_ITERS=400
MEM_WARMUP=400
MEM_ITERS=2000
RETRY_WARMUP=400
RETRY_ITERS=4000

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) ROOT="$(cd "$2" && pwd)"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --trials) TRIALS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "${UW_PROFILE:-}" ]]; then
  echo "UW_PROFILE is set; timing runs require profiling off" >&2
  exit 2
fi
unset UW_PROFILE || true

if [[ -z "$OUT" ]]; then
  OUT="$(mktemp -d /tmp/js_wam_fib_member.XXXXXX)"
fi
mkdir -p "$OUT"

SHA="$(git -C "$ROOT" rev-parse HEAD)"
NODE_VER="$(node --version)"
SWI_VER="$(swipl --version | head -n 1)"

echo "root=$ROOT"
echo "sha=$SHA"
echo "node=$NODE_VER"
echo "swi=$SWI_VER"
echo "trials=$TRIALS"
echo "profiling=off"

# Compile with the target checkout's compiler and templates.
(
  cd "$ROOT"
  swipl -q -g true -t halt "$DRIVER_DIR/compile.pl" -- "$ROOT" "$OUT"
)

median_and_range() {
  python3 - "$1" <<'PY'
import json, sys
vals = [float(x) for x in sys.argv[1].split()]
vals.sort()
n = len(vals)
if n == 0:
    raise SystemExit("no samples")
if n % 2:
    med = vals[n // 2]
else:
    med = 0.5 * (vals[n // 2 - 1] + vals[n // 2])
print(f"median={med:.6f} min={vals[0]:.6f} max={vals[-1]:.6f} n={n}")
PY
}

run_workload() {
  local name="$1" jsdir="$2" pred="$3" warmup="$4" iters="$5" expect="$6"
  shift 6
  local samples=()
  local i json ms
  echo "workload=$name pred=$pred warmup=$warmup iters=$iters expect=$expect args=$*"
  for i in $(seq 1 "$TRIALS"); do
    json="$(node "$DRIVER_DIR/time_queries.js" "$jsdir" "$pred" "$warmup" "$iters" "$expect" "$@")"
    ms="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["ms_per_query"])' "$json")"
    echo "  trial=$i ms_per_query=$ms"
    samples+=("$ms")
  done
  echo -n "  summary $name "
  median_and_range "${samples[*]}"
}

run_workload fib "$OUT/fib/js" "cfib/2" "$FIB_WARMUP" "$FIB_ITERS" true 10 55
# First-solution success on the shared member fixture list, then a miss
# that walks the whole list (choice-point retry path).
run_workload member_hit "$OUT/member/js" "cmem/2" "$MEM_WARMUP" "$MEM_ITERS" true a "[a,b,c]"
run_workload member_miss "$OUT/member/js" "cmem/2" "$MEM_WARMUP" "$MEM_ITERS" false z "[a,b,c]"

run_enum() {
  local name="$1" jsdir="$2" pred="$3" warmup="$4" iters="$5" expect="$6"
  local samples=()
  local i json ms
  echo "workload=$name pred=$pred warmup=$warmup iters=$iters expect=$expect"
  for i in $(seq 1 "$TRIALS"); do
    json="$(node "$DRIVER_DIR/time_enum.js" "$jsdir" "$pred" "$warmup" "$iters" "$expect")"
    ms="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["ms_per_query"])' "$json")"
    echo "  trial=$i ms_per_query=$ms"
    samples+=("$ms")
  done
  echo -n "  summary $name "
  median_and_range "${samples[*]}"
}

run_enum retry_enum "$OUT/retry/js" "js_retry_enum/1" "$RETRY_WARMUP" "$RETRY_ITERS" "a|b|a"
