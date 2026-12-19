#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
#
# check_value_reference.sh -- the byte-identity gate against the old `Value`
# machine, without the `Value` machine.
#
# Until R6a the gates compared the heap-cell machine's output with the same
# binary run under UW_WAM_VALUE=1. That switch is gone from the shims; the
# `Value` machine's outputs were frozen at main f4f8c28 (the last commit with
# the complete old engine) under tests/fixtures/wam_rust_value_reference/.
# This script regenerates the same inputs, checks they are the inputs the
# reference was made from, runs the current binaries on them and `cmp`s the
# output with the frozen reference.
#
#   bash examples/pkg_resolver/rust/check_value_reference.sh            # term + bench + store
#   bash examples/pkg_resolver/rust/check_value_reference.sh --no-store # term + bench only
#
# The term lane uses the binary build.sh made (run build.sh first). The store
# lane builds rust_store twice (against the 5k scale stores, then against the
# corpus stores), as run_differential_rust_store.sh and
# run_corpus_rust_store.sh do. Exit 0 = every comparison identical.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$PKG/../.." && pwd)"
REF="$ROOT/tests/fixtures/wam_rust_value_reference"
BIN="$HERE/uw_resolve_wam/target/release/uw_resolve"
STORE_HERE="$PKG/rust_store"
STORE_BIN="$STORE_HERE/uw_resolve_wam_store/target/release/uw_resolve_store"

export LANG="${LANG:-C.UTF-8}"
export LC_ALL="${LC_ALL:-C.UTF-8}"

DO_STORE=1
for a in "$@"; do
  case "$a" in
    --no-store) DO_STORE=0 ;;
    *) echo "usage: $0 [--no-store]" >&2; exit 2 ;;
  esac
done

if [ ! -x "$BIN" ]; then
  echo "check_value_reference.sh: $BIN missing -- run build.sh first" >&2
  exit 2
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
FAILS=0

( cd "$REF" && sha256sum --quiet -c SHA256SUMS ) || {
  echo "check_value_reference.sh: fixture checksums do not match SHA256SUMS" >&2
  exit 2
}

# input_ok <name> <file>: the regenerated input must be the one the
# reference was made from (INPUTS.sha256), or the comparison means nothing.
input_ok() {
  local want got
  want="$(awk -v n="$1" '$2 == n { print $1 }' "$REF/INPUTS.sha256")"
  got="$(sha256sum < "$2" | cut -d' ' -f1)"
  if [ "$want" != "$got" ]; then
    echo "INPUT CHANGED  $1 (reference made from $want, now $got)"
    FAILS=$((FAILS + 1))
    return 1
  fi
}

# same <name> <fixture.gz> <actual>
same() {
  if gzip -dc "$REF/$2" | cmp -s - "$3"; then
    echo "identical      $1 ($(wc -l < "$3") lines)"
  else
    echo "DIFFERS        $1"
    gzip -dc "$REF/$2" | cmp - "$3" || true
    FAILS=$((FAILS + 1))
  fi
}

cd "$ROOT"

echo "== term lane =="
node "$PKG/gen_catalogs.mjs" > "$WORK/cases.jsonl"
if input_ok term_differential "$WORK/cases.jsonl"; then
  "$BIN" < "$WORK/cases.jsonl" > "$WORK/term_differential.jsonl"
  same term_differential term_differential.jsonl.gz "$WORK/term_differential.jsonl"
fi
swipl -q -g dump_corpus -t halt "$PKG/dump_corpus.pl" > "$WORK/corpus.jsonl"
if input_ok term_corpus "$WORK/corpus.jsonl"; then
  "$BIN" < "$WORK/corpus.jsonl" > "$WORK/term_corpus.jsonl"
  same term_corpus term_corpus.jsonl.gz "$WORK/term_corpus.jsonl"
fi

echo "== bench (--bench stdout) =="
node "$PKG/store/gen_scale_catalog.mjs" "$WORK/scale" > /dev/null
for n in 40 5000; do
  node "$HERE/scale_to_case.mjs" "$WORK/scale" "$n" > "$WORK/case_$n.json"
  if input_ok "bench_$n" "$WORK/case_$n.json"; then
    "$BIN" --bench < "$WORK/case_$n.json" > "$WORK/bench_$n.out" 2> "$WORK/bench_$n.err"
    same "bench_$n" "bench_$n.out.gz" "$WORK/bench_$n.out"
  fi
done

if [ "$DO_STORE" = 1 ]; then
  echo "== store lane (indexed) =="
  SCALE="$PKG/store/.out/scale"
  CORPUS="$PKG/store/.out/corpus"
  mkdir -p "$SCALE" "$CORPUS"
  node "$PKG/store/gen_scale_catalog.mjs" "$SCALE" > /dev/null
  if [[ ! -f "$SCALE/pkg.jsonl" ]]; then
    node "$PKG/store/rich_to_p2.mjs" "$SCALE/rich.jsonl" "$SCALE"
  fi
  if [[ ! -f "$SCALE/pkg.data" ]]; then
    bash "$PKG/store/build_stores.sh" "$SCALE" > /dev/null
  fi
  if input_ok store_differential "$SCALE/cases.jsonl"; then
    STORE_DIR="$SCALE" UW_STORE_BACKEND=indexed bash "$STORE_HERE/build.sh" > "$WORK/store_build.log" 2>&1 \
      || { tail -20 "$WORK/store_build.log"; exit 1; }
    "$STORE_BIN" < "$SCALE/cases.jsonl" > "$WORK/store_differential.jsonl"
    same store_differential store_differential.jsonl.gz "$WORK/store_differential.jsonl"
  fi
  if [[ ! -f "$CORPUS/cases.jsonl" ]]; then
    swipl -q -g dump_store_data -t halt "$PKG/dump_store_data.pl" -- "$CORPUS"
  fi
  if input_ok store_corpus "$CORPUS/cases.jsonl"; then
    STORE_DIR="$CORPUS" UW_STORE_BACKEND=indexed bash "$STORE_HERE/build.sh" > "$WORK/store_build.log" 2>&1 \
      || { tail -20 "$WORK/store_build.log"; exit 1; }
    "$STORE_BIN" --corpus < "$CORPUS/cases.jsonl" > "$WORK/store_corpus.jsonl"
    same store_corpus store_corpus.jsonl.gz "$WORK/store_corpus.jsonl"
  fi
fi

if [ "$FAILS" -ne 0 ]; then
  echo "check_value_reference.sh: $FAILS comparison(s) failed"
  exit 1
fi
echo "check_value_reference.sh: all identical to the frozen Value reference (f4f8c28)"
