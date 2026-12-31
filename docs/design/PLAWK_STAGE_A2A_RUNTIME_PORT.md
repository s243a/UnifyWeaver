# PLAWK Stage A2a — C-string Numeric / Strnum Runtime Port

**Stage:** A2a (narrow additive runtime port)
**Status:** Draft PR — do not merge without exact-head review, green CI, and owner approval.
**Depends on:** Stage A1 (`docs/design/PLAWK_STAGE_A1_RUNTIME_PORT.md`) inventory; A1 merge is on `main`.

This document is the Stage A2a port record for the closed C-string numeric/strnum
cluster. It does **not** replace main `strtod` call sites or WAM files.

Reproduce pins and hybrid extracts from the repo root:

```bash
git rev-parse HEAD
git show 1454df8cd25a0325be3cf6f8ad300a2e89c652d4:templates/targets/llvm_wam/runtime/strnum.ll.mustache | sed -n '1,170p;450,535p'
python3 tests/fixtures/plawk_stage_a2a/compare_awk_strnum_bodies.py
```

## Exact pins

| Ref | Full SHA |
|-----|----------|
| Integration base (`origin/main` / A1 merge) | `b1dbe5356bf4d8899548b054577d58e6eacc92b5` |
| Hybrid reference (pinned) | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |

## Chosen cluster

**Cluster:** `awk_strnum_numeric` (C-string only)

| Symbol | Role |
|--------|------|
| `@wam_awk_numeric_start` | Leading-decimal gate shared by looks-numeric and awk strtod |
| `@wam_awk_strtod` | Awk-style numeric coercion (leading number; reject hex/specials) |
| `@wam_looks_numeric` | Whole-string numeric recognizer (POSIX blanks) |
| `@wam_strnum_truth` | Boolean truth of strnum text |
| `@wam_strnum_cmp` | Kind-tagged numeric-vs-lexical compare (-1/0/1) |

**Deferred (not in this fragment):** field/slice ops, integer/float formatting,
`@wam_strnum_cmp_{int,double,slices}`, SV ownership (`@wam_sv_*`), assoc tables,
state-layout reconciliation, replacing main `@strtod` paths.

## Dependency closure (verified closed)

### Defines (5)

`@wam_awk_numeric_start`, `@wam_awk_strtod`, `@wam_looks_numeric`,
`@wam_strnum_truth`, `@wam_strnum_cmp`

### Internal call graph

```
wam_awk_numeric_start     (no callees)
wam_awk_strtod            -> wam_awk_numeric_start, strtod
wam_looks_numeric         -> wam_awk_numeric_start, strtod
wam_strnum_truth          -> wam_looks_numeric, strtod
wam_strnum_cmp            -> wam_looks_numeric, strtod, strcmp
```

### Types / globals

None. No `%Value`, `%WamState`, `%WamFieldBuf`, `%WamStrBuf`, SV handles, or
strnum slice buffers.

### Libc declarations (host module must provide)

Default `write_wam_llvm_project/3` modules already declare both:

- `declare double @strtod(i8*, i8**)`
- `declare i32 @strcmp(i8*, i8*)`

The A2a fragment does **not** re-declare them (avoids duplicates with the host
and with A1+A2a combined emit).

### A1 interaction

`emit_awk_fatal_runtime(true)` + `emit_awk_strnum_runtime(true)` is safe: A1
adds `@fflush` + fatal helpers; A2a adds the five defines above. Suite asserts
each relevant declare/define appears exactly once.

## Pointer preconditions

| Helper | Null / pointer contract |
|--------|-------------------------|
| `@wam_awk_numeric_start` | `%s` must be non-null NUL-terminated (no null check; null is UB) |
| `@wam_awk_strtod` | Same as numeric_start |
| `@wam_looks_numeric` | Null treated as non-numeric |
| `@wam_strnum_truth` | Null treated as false / empty |
| `@wam_strnum_cmp` | Both `%as` and `%bs` must be non-null NUL-terminated; kind tags are caller provenance (0=number, 1=strnum, 2=string literal) |

## Emission policy

**OPT-IN** via `emit_awk_strnum_runtime(true)` (or append
`llvm_awk_strnum_runtime_ir/1`). Default-generated LLVM and PTX stay unchanged.
Explicit `emit_awk_strnum_runtime(false)` equals option absent.

- Fragment: `templates/targets/llvm_wam/runtime/awk_strnum_numeric.ll.mustache`
- Export: `llvm_awk_strnum_runtime_ir/1`

## Inherited divergences (documented, not widened)

Live `gawk` probes under `LC_ALL=C` (Ubuntu `gawk` 5.2.x):

1. **Signed specials** (`+inf`, `-inf`, `+nan`, `-nan`): gawk fields are
   `strnum`; plawk `@wam_awk_numeric_start` rejects them (no digit/dot after the
   optional sign), so looks-numeric is false and `@wam_awk_strtod` returns `0.0`.
   Hybrid comments call this a deliberate, negligible divergence.
2. **Signed zero presentation:** libc `strtod("-0")` preserves a negative-zero
   bit pattern (`printf "%.1f"` may show `-0.0`); gawk `($1+0)` normalizes to
   `+0` (`0.0`). Numeric equality to zero still holds.
3. **Whitespace-only raw strings:** with default FS, gawk may strip or split
   whitespace before `$1`; suite oracles use `FS="\n"` so `$1` is the whole
   record (spaces/tabs preserved), matching the raw C strings these helpers
   see. Callers that pass FS-trimmed fields are outside this fragment.
4. **Cmp kind tags:** whether an operand is number / strnum / string literal is
   decided by the caller (provenance). The suite pins those cells in
   `pinned_cmp_matrix_kinds_caller_decided` — that matrix is **not** a live
   gawk oracle (live type/coercion/truth claims are separate `gawk_oracle_*`
   tests).

## Compatibility tests

`tests/core/test_wam_llvm_awk_strnum_runtime.pl`

- Base evidence: default module lacks helpers; linking a driver that calls
  `@wam_looks_numeric` fails (undefined symbol).
- Opt-in: hybrid body identity; hybrid/port behavior parity; live gawk oracles
  for looks-numeric / strtod / truth (incl. tab-padded numerics under
  `FS="\n"`); pinned cmp-kind matrix (caller provenance, not a live oracle);
  hex LLVM `\\09` tab escapes; null-safe helpers; A1+A2a no duplicates;
  default ≡ explicit false; argv-safe clang with spaces in paths.

### Suite commands and counts (local verification)

```bash
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_fatal_runtime.pl
python3 tests/fixtures/plawk_stage_a2a/compare_awk_strnum_bodies.py
```

| Suite | exit | executed | skipped | failed |
|-------|-----:|---------:|--------:|-------:|
| `tests/core/test_wam_llvm_awk_strnum_runtime.pl` | 0 | 17 | 0 | 0 |
| `tests/core/test_wam_llvm_awk_fatal_runtime.pl` (A1) | 0 | 16 | 0 | 0 |
| `tests/core/test_wam_llvm_assoc_i64_runtime.pl` | 0 | 2 | 0 | 0 |
| `tests/test_ptx_body_shape.pl` | 0 | 113 | 0 | 0 |

Body compare: `IDENTICAL` for all five defines.

### Default LLVM / PTX

| Artifact | Result |
|----------|--------|
| plain `write_wam_llvm_project/3` module | **byte-identical** SHA `5e3366f298da4014…` |
| `make_list/2` default emit | **byte-identical** SHA `400980c062d4f35d…` |
| plain + `emit_awk_strnum_runtime(true)` | differs by A2a fragment only |
| A1+A2a combined opt-in | no duplicate decls/defines |
| PTX sources / `ptx_body_shape` / `ptx_row_lower` | untouched (identical file SHAs; 113/113 ptx body-shape tests) |

Base link receipt (`b1dbe5356…` default module + driver calling `@wam_looks_numeric`):
clang `use of undefined value '@wam_looks_numeric'`. Head opt-in links and runs.

### Pre-existing failures (same text on base and head)

| Suite | Shared failure |
|-------|----------------|
| `test_wam_llvm_aggregate.pl` | `number_fact/1` not in predicate list |
| `test_wam_llvm_builtin_execution.pl` | `setof/3` compile route missing |
| `test_wam_llvm_lowered_emitter.pl` | `lw_choice/2` unexpected_shape(clause_chain) |

## CI

Primary Linux `test` job runs the focused suite with fail-closed counts
(`clang`, `gawk`, `python3` required; install `gawk` narrowly if missing;
expects executed=17 passed=17 skipped=0 failed=0).
