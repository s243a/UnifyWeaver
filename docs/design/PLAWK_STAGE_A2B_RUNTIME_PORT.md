# PLAWK Stage A2b — Closed AWK Numeric Formatting Helpers

**Stage:** A2b (narrow additive runtime port)
**Status:** Draft PR — stacked on Stage A2a (#4741); do not merge without
exact-head review, green CI, and owner approval. Retarget to `main` after A2a
merges.
**Depends on:** Stage A2a (`docs/design/PLAWK_STAGE_A2A_RUNTIME_PORT.md`) head
`077ca1dc352e459c0ce4e6c935b226741f24323e`.

This document is the Stage A2b port record for the closed AWK numeric
formatting cluster. It does **not** change state layout, SV ownership, fields,
assoc tables, the WAM dispatcher, or main `strtod`/print paths.

Reproduce pins and hybrid extracts from the repo root:

```bash
git rev-parse HEAD
git show 1454df8cd25a0325be3cf6f8ad300a2e89c652d4:templates/targets/llvm_wam/runtime/strnum.ll.mustache | sed -n '331,415p'
python3 tests/fixtures/plawk_stage_a2b/compare_awk_numfmt_bodies.py
```

## Exact pins

| Ref | Full SHA |
|-----|----------|
| Integration base (A2a cleared head / PR #4741) | `077ca1dc352e459c0ce4e6c935b226741f24323e` |
| Hybrid reference (pinned) | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |

## Chosen cluster

**Cluster:** `awk_numfmt` (AWK number → text / print)

| Symbol | Role |
|--------|------|
| `@wam_awk_num_is_integral` | True iff value prints as an integer under awk OFMT/CONVFMT rule |
| `@wam_awk_num_fmt` | Selects `%.0f` (integral) or `%.6g` (else) format string |
| `@wam_print_awk_number` | `print` of a double (empty fmt → nothing; else OFMT rule) |
| `@wam_awk_num_text` | Number-as-text into caller buffer (CONVFMT rule; cap 400) |

**Deferred (not in this fragment):**

| Symbol | Reason |
|--------|--------|
| `@wam_awk_i64_text` | Hybrid formats `i64` with `"%ld"`. Scoped to the **supported 64-bit LP64 host** (Linux x86_64 CI): `long` is 64-bit so `%ld` happens to match `i64`, but that is still the wrong portable format (hybrid elsewhere uses `"%lld"` for i64). On LLP64 (Windows) `%ld` + `i64` is ABI-unsafe. Defer until a portable `"%lld"` (or platform-conditioned) port. The host’s `declare i32 @snprintf(i8*, i64, i8*, ...)` uses an `i64` size argument matching LP64 `size_t`; that is **not** a verified 32-bit `size_t` ABI and is out of scope for this 64-bit host port. |
| `@wam_strnum_cmp_int` / `@wam_strnum_cmp_double` / slices | Next cluster (see §Next cluster); not formatting. |
| SV / fields / assoc / state layout | Out of Stage A2 scope. |

## Dependency closure (verified closed)

### Defines (4)

`@wam_awk_num_is_integral`, `@wam_awk_num_fmt`, `@wam_print_awk_number`,
`@wam_awk_num_text`

### Private globals (2)

- `@.wam_awk_int_fmt` = `"%.0f"`
- `@.wam_awk_ofmt` = `"%.6g"`

### Internal call graph

```
wam_awk_num_is_integral     (no callees; fptosi gated to [-2^63, 2^63))
wam_awk_num_fmt             -> wam_awk_num_is_integral
wam_print_awk_number        -> wam_awk_num_fmt, printf
wam_awk_num_text            -> wam_awk_num_fmt, snprintf
```

### Types / state

None. No `%Value`, `%WamState`, `%WamFieldBuf`, `%WamStrBuf`, SV handles, or
strnum slice buffers.

### Libc declarations (host module must provide)

Default `write_wam_llvm_project/3` modules already declare both (64-bit host):

- `declare i32 @printf(i8*, ...)`
- `declare i32 @snprintf(i8*, i64, i8*, ...)`

The `i64` size parameter matches LP64 `size_t` on the supported 64-bit Linux
host; it is **not** claimed as a verified 32-bit `size_t` ABI. The A2b
fragment does **not** re-declare these symbols (avoids duplicates with the host
and with A1+A2a+A2b combined emit).

### A1 / A2a interaction

`emit_awk_fatal_runtime(true)` + `emit_awk_strnum_runtime(true)` +
`emit_awk_numfmt_runtime(true)` is safe: disjoint symbols. Suite asserts each
relevant declare/define appears exactly once.

## Pointer / buffer preconditions

| Helper | Null / buffer contract |
|--------|------------------------|
| `@wam_awk_num_is_integral` | No pointers |
| `@wam_awk_num_fmt` | No pointers; returns pointer into private constant globals |
| `@wam_print_awk_number` | `%fmt` must be non-null NUL-terminated (no null check; null is UB). Empty string (first byte 0) prints nothing. Format contents otherwise ignored — formatting always uses `@wam_awk_num_fmt`. |
| `@wam_awk_num_text` | `%buf` must be non-null writable with capacity ≥ **400** (`WAM_AWK_NUM_TEXT_CAP`). No null/size check; undersize is UB / truncation. Returns `%buf`. |

## `%ld` / `%lld` and buffer-capacity audit

### Format-string ABI

| Site (hybrid) | Format | Arg type | Verdict for A2b |
|---------------|--------|----------|-----------------|
| `@.wam_awk_int_fmt` | `%.0f` | `double` | Safe — ported |
| `@.wam_awk_ofmt` | `%.6g` | `double` | Safe — ported |
| `@.wam_awk_i64_fmt` | `%ld` | `i64` | Deferred: wrong portable format even on LP64; ABI-unsafe on LLP64 |
| `@.wam_strnum_int_fmt` (cmp_int / intern) | `%lld` | `i64` | Portable for i64 on 64-bit hosts; not in this cluster |

Supported target for this port: **64-bit LP64 Linux** (CI). Do not treat the
host `snprintf(..., i64, ...)` declaration as evidence of a 32-bit `size_t`
ABI. Do not silently copy hybrid `%ld` + `i64`.

### Buffer capacities

| Buffer | Cap | Worst-case need | Verdict |
|--------|----:|-----------------|---------|
| `@wam_awk_num_text` snprintf | 400 | `%.0f` of +DBL_MAX = 309 digits + NUL; −DBL_MAX = 310 chars + NUL (= 311) | **OK** (canary-tested) |
| `@wam_awk_num_text` for `%.6g` | 400 | short (scientific / small) | OK |
| inf / nan via `%.6g` | 400 | short (libc-dependent spelling) | OK |
| Next-cluster `@wam_strnum_cmp_double` lexical alloca | **64** | same `%.0f` of large finite → up to ~311 bytes | **truncation / semantic risk** — see §Next cluster (read-only); not a stack buffer overflow (`snprintf` caps at 64) |

`fptosi` in `@wam_awk_num_is_integral` is gated to `[-2^63, 2^63)` before the
cast, so the hybrid body does **not** invoke LLVM’s out-of-range `fptosi` UB.
That guard is preserved byte-identically.

## Emission policy

**OPT-IN** via `emit_awk_numfmt_runtime(true)` (or append
`llvm_awk_numfmt_runtime_ir/1`). Default-generated LLVM and PTX stay unchanged.
Explicit `emit_awk_numfmt_runtime(false)` equals option absent.

- Fragment: `templates/targets/llvm_wam/runtime/awk_numfmt.ll.mustache`
- Export: `llvm_awk_numfmt_runtime_ir/1`

## Hybrid body identity / deliberate deviations

Ported define bodies are **byte-identical** to the hybrid extract (fixture
`tests/fixtures/plawk_stage_a2b/hybrid_awk_numfmt.ll`). Compare script prints
`IDENTICAL`.

**Deliberate omissions (not body edits):**

1. `@wam_awk_i64_text` + `@.wam_awk_i64_fmt` omitted (ABI; see above).
2. `@.wam_strnum_dbl_fmt` (`%g`) omitted — belongs to deferred
   `@wam_strnum_cmp_double`, not this closed formatting cluster.

No silent guards were added inside the four ported helpers (would diverge from
hybrid). Preconditions are documented and tested where meaningful (empty fmt;
400-byte capacity for DBL_MAX).

## Inherited divergences vs live gawk (`LC_ALL=C`)

Aligned cases (suite oracles): integral and fractional print/tostring for
`0`, `1`, `1.5`, `1250000`, `2^53`, `1e20` — hybrid/port match gawk print and
`v""` tostring (both use the integral-vs-OFMT rule; raw `sprintf("%.6g")` alone
is **not** the awk number-to-string path for integrals).

Documented divergences (pinned, not widened):

1. **Signed specials presentation:** gawk tostring of `+inf` / `+nan` keeps a
   leading `+`; helpers follow recorded libc `%.6g` (often without `+`). Suite
   asserts print≡text under that libc and that the spelling differs from gawk —
   not a universal inf/nan spelling claim.
2. **Signed zero:** both gawk and hybrid/port normalize `-0` to print/text
   `"0"` (hybrid via `fadd %v, 0.0` before format). Aligns for this cluster.
3. **`@wam_print_awk_number` format argument:** only the empty-check is honored;
   a non-empty caller format does not override OFMT selection. This matches
   hybrid (unset-aware empty gate).

## Compatibility tests

`tests/core/test_wam_llvm_awk_numfmt_runtime.pl`

### Suite commands and counts (local verification)

```bash
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_numfmt_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_fatal_runtime.pl
python3 tests/fixtures/plawk_stage_a2b/compare_awk_numfmt_bodies.py
```

| Suite | exit | executed | skipped | failed |
|-------|-----:|---------:|--------:|-------:|
| `tests/core/test_wam_llvm_awk_numfmt_runtime.pl` | 0 | 16 | 0 | 0 |
| `tests/core/test_wam_llvm_awk_strnum_runtime.pl` (A2a) | 0 | 17 | 0 | 0 |
| `tests/core/test_wam_llvm_awk_fatal_runtime.pl` (A1) | 0 | 16 | 0 | 0 |

Body compare: `IDENTICAL` for all four defines.

### Default LLVM / PTX vs base `077ca1dc…`

| Artifact | Result |
|----------|--------|
| `parent/2` + `foreign_lowering(true)` | **byte-identical** SHA `5bb7c7e7fef2aec06c…` |
| PTX sources / `ptx_body_shape` / row_lower / group | untouched (no diff vs base; 113/113 body-shape) |
| plain + `emit_awk_numfmt_runtime(true)` | differs by A2b fragment only |

### Base-fail receipt

Default module (option absent) + driver calling `@wam_awk_num_fmt`: clang
`use of undefined value '@wam_awk_num_fmt'`.

## Next cluster (read-only investigation — no behavior change in A2b)

**Next:** `@wam_strnum_cmp_int`, then `@wam_strnum_cmp_double`, then slices.

### `@wam_strnum_cmp_double` 64-byte formatting buffer

Hybrid lexical path (`strnum.ll.mustache` around the `cd.lexical` block):

```llvm
%cd.buf = alloca [64 x i8]
%cd.fmt = call i8* @wam_awk_num_fmt(double %bval)
%cd.w = call i32 (i8*, i64, i8*, ...) @snprintf(i8* %cd.bufp, i64 64, i8* %cd.fmt, double %bval)
```

When `%bval` is a large finite integral (e.g. `1e300`, DBL_MAX),
`@wam_awk_num_fmt` selects `%.0f`, whose output is **hundreds of digits**.
`snprintf(..., 64, ...)` **truncates** and NUL-terminates within 64 bytes —
this is a **truncation / semantic risk** for the lexical `strcmp` operand (not
a stack buffer overflow). Comparisons against a full-precision string operand
can disagree with awk’s true lexical/numeric intent. Later PR options: raise
the alloca to match `WAM_AWK_NUM_TEXT_CAP` (400), or format via a shared helper
that owns a sufficient buffer. **Do not change behavior in A2b.**

### i64 precision near `2^53`

- Doubles exactly represent all integers in `[-2^53, 2^53]`.
- Beyond that, not every integer is representable; `2^53+1` collapses to
  `2^53` in IEEE double.
- `@wam_awk_num_is_integral` round-trips through `i64` only inside
  `[-2^63, 2^63)`. Inside that window, a value that is not an exact integer
  (e.g. `1.5`) correctly returns false; exact integers (including `±2^53`,
  `INT64_MIN` as `-2^63`) return true.
- `@wam_strnum_cmp_int` converts `i64 %bval` with `sitofp` before numeric
  compare — integers outside the exact-double range lose low bits when
  compared numerically as doubles. That is a separate semantic risk for the
  cmp_int port (document + decide in that PR; do not “fix” here).

## Out of scope (unchanged)

- `%WamState` / choicepoint widths
- String-value (SV) ownership helpers
- Field buffers / FS regex
- Associative tables
- WAM dispatcher / main print/`strtod` call-site replacement
- Typed/slice comparisons
