# PLAWK Stage A2c — `@wam_strnum_cmp_double` (64-byte truncation fixed)

**Stage:** A2c (narrow additive runtime port)
**Status:** Draft PR — do not merge without exact-head review, green CI, and owner approval.
**Depends on:** Stage A2b (`docs/design/PLAWK_STAGE_A2B_RUNTIME_PORT.md`) on `main`
(merge `07844422c0d181407bc13a88476bef2ac610d1bc`).

This document is the Stage A2c port record for `@wam_strnum_cmp_double` only.
It does **not** change state layout, SV ownership, fields, assoc tables, the
WAM dispatcher, main `strtod`/print paths, or `@wam_strnum_cmp_int` / slices.

Reproduce pins and hybrid extracts from the repo root:

```bash
git rev-parse HEAD
git show 1454df8cd25a0325be3cf6f8ad300a2e89c652d4:templates/targets/llvm_wam/runtime/strnum.ll.mustache | sed -n '417,460p'
python3 tests/fixtures/plawk_stage_a2c/compare_awk_strnum_cmp_bodies.py
```

## Exact pins

| Ref | Full SHA |
|-----|----------|
| Integration base (`origin/main` / A2b merge #4745) | `07844422c0d181407bc13a88476bef2ac610d1bc` |
| Hybrid reference (pinned) | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |

## Chosen cluster

**Cluster:** `awk_strnum_cmp_double` (one helper)

| Symbol | Role |
|--------|------|
| `@wam_strnum_cmp_double` | Kind-tagged string-vs-double compare (−1/0/1); numeric or lexical |

**Deferred (not in this fragment):**

| Symbol | Reason |
|--------|--------|
| `@wam_strnum_cmp_int` | Separate stage (A2d investigation of `sitofp` past 2^53); see §Stage A2d |
| Slice comparisons | Later stage |
| SV / fields / assoc / state layout | Out of Stage A2 scope |

## Dependency closure (verified closed)

### Defines (1)

`@wam_strnum_cmp_double`

### Internal / prerequisite call graph

```
wam_strnum_cmp_double
  -> wam_looks_numeric          (A2a)
  -> strtod                     (host libc)
  -> wam_awk_num_text           (A2b; lexical path only)
       -> wam_awk_num_fmt       (A2b)
       -> snprintf              (host libc, inside A2b)
  -> strcmp                     (host libc)
```

### Types / globals

None new. No `%Value`, `%WamState`, field buffers, SV handles, or the unused
hybrid `@.wam_strnum_dbl_fmt` (`%g`) — hybrid never referenced it from this
body (formatting always went through `@wam_awk_num_fmt`).

### Libc declarations (host module must provide)

Default `write_wam_llvm_project/3` modules already declare:

- `declare double @strtod(i8*, i8**)`
- `declare i32 @strcmp(i8*, i8*)`

(and `@snprintf` for the implied A2b fragment). The A2c fragment does **not**
re-declare libc symbols.

## Prerequisite / opt-in policy (Reviewer condition A)

**Chosen approach:** `emit_awk_strnum_cmp_runtime(true)` **implies** Stage A2a
and A2b fragments when they are not also requested explicitly.

- Alone: A2c opt-in splices A2a + A2b + A2c (no unresolved
  `@wam_looks_numeric` / `@wam_awk_num_text`).
- Combined: `emit_awk_strnum_runtime(true)` + `emit_awk_numfmt_runtime(true)` +
  `emit_awk_strnum_cmp_runtime(true)` (+ optional A1) still emits each define
  / host declare **exactly once** (suite-asserted).
- Explicit `emit_awk_strnum_cmp_runtime(false)` equals option absent.
- Standalone export: `llvm_awk_strnum_cmp_runtime_ir/1` (callers who append
  manually must still include A2a+A2b).

Fragment: `templates/targets/llvm_wam/runtime/awk_strnum_cmp_double.ll.mustache`

## Pointer / buffer preconditions

| Helper | Null / buffer contract |
|--------|------------------------|
| `@wam_strnum_cmp_double` | `%as` must be non-null NUL-terminated (no null check; null is UB). `%akind` is caller provenance: 0=number, 1=strnum, 2=string literal. Numeric iff kind 0, or kind 1 and `@wam_looks_numeric(%as)`. Kind 2 is always lexical. Lexical path uses a local `[400 x i8]` stack buffer with `@wam_awk_num_text` (A2b `WAM_AWK_NUM_TEXT_CAP`). |

## Deliberate deviation vs hybrid (precise body diff)

Every non-lexical block is instruction-identical to the hybrid extract
(`tests/fixtures/plawk_stage_a2c/hybrid_awk_strnum_cmp_double.ll`). The only
body change is `cd.lexical`:

**Hybrid (defective 64-byte path):**

```llvm
cd.lexical:
  %cd.buf = alloca [64 x i8]
  %cd.bufp = getelementptr [64 x i8], [64 x i8]* %cd.buf, i64 0, i64 0
  %cd.fmt = call i8* @wam_awk_num_fmt(double %bval)
  %cd.w = call i32 (i8*, i64, i8*, ...) @snprintf(i8* %cd.bufp, i64 64, i8* %cd.fmt, double %bval)
  %cd.rc = call i32 @strcmp(i8* %as, i8* %cd.bufp)
  ...
```

**Port (400-byte `@wam_awk_num_text`):**

```llvm
cd.lexical:
  %cd.buf = alloca [400 x i8]
  %cd.bufp = getelementptr [400 x i8], [400 x i8]* %cd.buf, i64 0, i64 0
  %cd.txt = call i8* @wam_awk_num_text(double %bval, i8* %cd.bufp)
  %cd.rc = call i32 @strcmp(i8* %as, i8* %cd.txt)
  ...
```

**Why:** `%.0f` of large integral doubles (e.g. `1e300`, `±DBL_MAX`) needs up
to ~311 bytes. Hybrid `snprintf(..., 64, ...)` silently truncates the lexical
operand (wrong strcmp result, not a stack overflow). A2b already owns the
400-byte contract; reuse it.

**Secondary effect of routing through `@wam_awk_num_text`:** A2b applies
`fadd %v, 0.0` (signed-zero normalize) before format; hybrid lexical skipped
that. Live gawk 5.2.x under `LC_ALL=C` with *genuine* negative zero
(`nz=(-1)*0`, sign-printed as `-0` via `%+g` before compare — note
`("-0"+0)` alone erases the sign) stringifies to `"0"` for lexical
string-vs-number cells (`"0"`→0, `"-0"`→−1, `"0.0"`→1). Reusing A2b’s
normalize therefore **aligns with gawk** and is a deliberate hybrid
deviation (hybrid would strcmp against libc `%.0f`/`%.6g` of raw −0.0 =
`"-0"`). A2b itself is not rewritten. Compare script prints `DEVIATION_OK`.

## Inherited divergences vs live gawk (`LC_ALL=C`)

Aligned (suite oracles): ordinary string-vs-number lexical cells such as
`"abc"` vs `1.5`, `"10"` vs `9`, `"1.5"` vs `1.5`; ±DBL_MAX / ±1e300 full
text and 63-char prefix cells; and genuine −0 lexical cells above.

Documented divergences (pinned, not widened):

1. **Signed specials presentation (live probe):** this recorded gawk 5.2.x
   tostring of `+inf` / `+nan` keeps a leading `+`; lexical text follows
   recorded libc `%.6g` (often without `+`), same as A2b. Not a universal
   spelling claim.
2. **Kind tags are caller provenance** (0/1/2), as in A2a — not a live gawk
   type-inference oracle.
3. **Hybrid 64-byte truncation** is intentionally *not* preserved.
4. **Numeric NaN collapse (inherited hybrid body):** both ordered
   `fcmp olt` / `ogt` fail for unordered NaN, so the body returns `0`.
   Pinned as unordered-comparison collapse — **not** a gawk-parity claim.

## Compatibility tests

`tests/core/test_wam_llvm_awk_strnum_cmp_runtime.pl`

### Suite commands and counts (local verification)

```bash
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_numfmt_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_fatal_runtime.pl
python3 tests/fixtures/plawk_stage_a2c/compare_awk_strnum_cmp_bodies.py
```

| Suite | exit | executed | skipped | failed |
|-------|-----:|---------:|--------:|-------:|
| `tests/core/test_wam_llvm_awk_strnum_cmp_runtime.pl` | 0 | 18 | 0 | 0 |
| `tests/core/test_wam_llvm_awk_numfmt_runtime.pl` (A2b) | 0 | 16 | 0 | 0 |
| `tests/core/test_wam_llvm_awk_strnum_runtime.pl` (A2a) | 0 | 17 | 0 | 0 |
| `tests/core/test_wam_llvm_awk_fatal_runtime.pl` (A1) | 0 | 16 | 0 | 0 |

### Truncation receipts (Reviewer condition B)

- Exact `DBL_MAX` / `-DBL_MAX` decimal (Prolog bigint) vs lexical compare:
  hybrid → `1|0` (full wrongly non-equal; 63-prefix wrongly equal); port →
  `0|-1`.
- First-63-agree / differ-past-byte-64: hybrid cannot distinguish Full vs
  Mutated (same non-zero sign); port returns `0` for Full and the **exact**
  strcmp sign for Mutated (digit-100 flip on DBL_MAX → `-1`).
- Independent Python/Prolog full-length text for `±1e300`, `±DBL_MAX`,
  kind-2 lexical `2^53` / `±2^63` neighbors, true `%.6g` rounding
  (`1.23456789` → `1.23457`), inf/nan under recorded libc, numeric NaN
  collapse to `0`, signed-zero pins, and numeric-vs-lexical kind paths.
- Live gawk `LC_ALL=C` for ±DBL_MAX / ±1e300 full vs 63-prefix aligns with
  the port on this recorded gawk 5.2.x.


### Broader regression receipts (Round 1 refresh)

| Suite | exit | executed | skipped | failed | notes |
|-------|-----:|---------:|--------:|-------:|-------|
| `test_wam_llvm_heap_grow` | 0 | — | 0 | 0 | init `test_all` OK |
| `test_wam_llvm_switch` | 0 | — | 0 | 0 | init `test_all` OK (llvm-as) |
| `test_pattern_stache` | 0 | 76 | 0 | 0 | |
| `test_pattern_stache_whitespace` | 0 | 33 | 0 | 0 | |
| `test_wam_llvm_target` | 0 | 82 | 0 | 0 | |
| `test_wam_object` | 0 | 6 | 0 | 0 | |
| `test_wam_llvm_stream_runtime` | 0 | 2 | 0 | 0 | |
| `test_wam_llvm_stream_state_runtime` | 0 | 1 | 0 | 0 | plunit single |
| `test_wam_llvm_meta_call_runtime` | 0 | 1 | 0 | 0 | plunit single |
| `test_wam_llvm_findall_execution` | 0 | — | 0 | 0 | init M9 OK |
| `test_wam_text_parser` | 0 | 34 | 0 | 0 | |
| `test_ptx_row_lower` | 0 | 82 | 0 | 0 | |
| `test_ptx_method_policy` | 0 | 45 | 0 | 0 | |
| `test_ptx_group` | 0 | 21 | 0 | 0 | |
| `test_ptx_body_shape` | 0 | 113 | 0 | 0 | |

Inherited (identical on base `07844422…`):

| Suite | Shared failure |
|-------|----------------|
| `test_wam_llvm_aggregate` | `number_fact/1` not in predicate list |
| `test_wam_llvm_builtin_execution` | `setof/3` compile route missing |
| `test_wam_llvm_lowered_emitter` | `lw_choice/2` unexpected_shape(clause_chain) |

### Default LLVM / PTX vs base `07844422…`

Default emit (option absent) stays byte-identical; PTX untouched.
`parent/2` + `foreign_lowering(true)` SHA-256 identical on base and head:
`696c30f66f2fe61c740aeef60e7fa10f895a196df32ade92ed13f2df70ffc489`.

### Base-fail receipt

Default module (option absent) + driver calling `@wam_strnum_cmp_double`:
clang `undefined` / unresolved `@wam_strnum_cmp_double`.

## Stage A2d (framing only — no code in A2c)

**Separate investigation:** whether `@wam_strnum_cmp_int`'s `sitofp i64 →
double` before numeric compare matches plain gawk (double) semantics for
integers past `2^53` (and near `±2^63`). Beyond the exact-double integer
range, low bits are not representable in IEEE double; gawk also stores
numbers as doubles, so the loss may be *aligned* rather than a plawk-only
bug — but that must be measured against live gawk, documented, and decided
in the cmp_int port. **Do not change or port `cmp_int` in A2c.**

## Out of scope (unchanged)

- `%WamState` / choicepoint widths
- String-value (SV) ownership helpers
- Field buffers / FS regex
- Associative tables
- WAM dispatcher / main print/`strtod` call-site replacement
- `@wam_strnum_cmp_int` / typed slice comparisons
