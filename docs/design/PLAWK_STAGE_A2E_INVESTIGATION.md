# PLAWK Stage A2e -- Investigation: typed / slice comparison helpers

**Stage:** A2e Phase 1 (investigation only)
**Status:** STOP before port -- meaningful hybrid-vs-gawk divergences on the
selected cluster. Draft PR for review; do not merge; do not port without a
fresh owner decision on the alternatives below.
**Evidence scope:** **Helper-level only.** Oracle
`tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py` drives the
hybrid *helper body* extract plus already-ported A2a `@wam_strnum_cmp`. There
is no PLAWK-on-`main` emitter call site of `@wam_strnum_cmp_slices` to quote.
**Distinct** from hybrid field routes (`@wam_atom_field_*`,
`@wam_atom_field_strnum_cmp_{int,double}`, field slice extractors) which need
`%Value` / field buffers and are out of Stage A2e scope.

The plunit file `tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl`
is a **local characterization receipt** only -- not a hosted CI step (no
product fragment exists yet).

**Stacked on:** Stage A2d head `4edbef109ea10f858d007726ba16bb3684ce0ab1`
(`cursor/plawk-a2d-strnum-cmp-int-a91b` / #4771).

Reproduce:

```bash
git rev-parse HEAD
python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py
# expect: CHARACTERIZATION_OK, PINNED_DISAGREE_COUNT=4, AGREE_COUNT=33
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl
```

## Exact pins

| Ref | Full SHA / version |
|-----|--------------------|
| A2d base (stack parent) | `4edbef109ea10f858d007726ba16bb3684ce0ab1` |
| Hybrid reference | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Recorded gawk | 5.2.1, `LC_ALL=C`, no `-M` |

## Inventory (hybrid typed / slice comparison helpers)

| Symbol | Sig (abbrev) | Hybrid callers | Callees / closure | State touched | A2-ready? |
|--------|--------------|----------------|-------------------|---------------|-----------|
| `@wam_strnum_cmp` | `(i8*,i8,i8*,i8)->i32` | `@wam_strnum_cmp_slices`; A2a suite; hybrid tests | `@wam_looks_numeric`, `strtod`, `strcmp` | none | **Already A2a** |
| `@wam_strnum_cmp_slices` | `(i8*,i64,i8*,i64)->i32` | `plawk_native_codegen` `$I OP $J` / field-vs-strnum-scalar (`field_cmp2`) | `realloc`, `llvm.memcpy`, `@wam_strnum_cmp` (kind=1/1) | private `@wam_strnum_slice_{buf,cap}` scratch globals (not `%WamState` / SV / fields / assoc) | **Candidate** |
| `@wam_strnum_cmp_int` | `(i8*,i8,i64)->i32` | field slow-path | A2d wrapper → A2c | none new | Already A2d |
| `@wam_strnum_cmp_double` | `(i8*,i8,double)->i32` | field double route | A2a+A2b | stack 400-byte text buf via A2b | Already A2c |
| `@wam_i64_cmp_value` | `(i64,i64,i32)->i1` | many field cmp wrappers | none | none | Exact-i64 op encoder; not AWK typed/strnum |
| `@wam_slice_i64_parse_value` | `(i8*,i64)->%WamI64Parse` | slice i64 cmp | none | needs `%WamI64Parse` type | Strict decimal parse; not strnum |
| `@wam_slice_i64_cmp_value` | `(i8*,i64,i64,i32)->i1` | runtime_libs | parse + `@wam_i64_cmp_value` | `%WamI64Parse` | Closed but **not** typed/strnum; bypasses A2a–A2d |
| `@wam_atom_field_strnum_cmp_int` | `(%Value,…)->i1` | emitter guards | field i64 parse / `@wam_atom_field_cstr` / `@wam_strnum_cmp_int` / `@wam_i64_cmp_value` | `%Value`, field extract | **Blocked** (fields) |
| `@wam_atom_field_strnum_cmp_double` | `(%Value,…)->i1` | emitter | field cstr + `@wam_strnum_cmp_double` | `%Value`, fields | **Blocked** |
| `@wam_atom_field_i64_cmp_value` | `(%Value,…)->i1` | emitter | field i64 parse + i64 cmp | `%Value`, fields | **Blocked** |
| `@wam_atom_field_str_cmp_value` | `(%Value,…)->i1` | emitter | field slice + `memcmp` + i64 cmp | `%Value`, fields | **Blocked** |
| `@wam_atom_field_slice_value` / subslice / eq | slice extractors | emitter / other field helpers | atom/string + sep scan | `%Value`, `%WamSlice`, fields | **Blocked** |

Emitter call-site excerpts (hybrid):
`tests/fixtures/plawk_stage_a2e/hybrid_emitter_call_sites.txt`.

## Selected cluster

**Cluster:** `awk_strnum_cmp_slices` — **one** helper: `@wam_strnum_cmp_slices`.

**Why smallest closed:**

- Depends only on already-ported **A2a** `@wam_strnum_cmp` (+ `@wam_looks_numeric` closure) and host libc/`llvm` symbols already present in default modules: `realloc`, `llvm.memcpy.p0i8.p0i8.i64`.
- Does **not** require A2b/A2c/A2d formatters, `%Value`, field buffers, SV/assoc, `%WamState` layout changes, or a new format API.
- Scratch globals `@wam_strnum_slice_buf` / `@wam_strnum_slice_cap` are private NUL-termination buffers (constant-memory streaming), not field/SV/state-layout expansion.
- Next-smaller “typed” helper `@wam_strnum_cmp` is already on main via A2a.
- `@wam_slice_i64_cmp_value` cluster is closed but is **exact-integer parse/compare**, not POSIX typed/strnum; porting it would not advance the deferred “typed/slice comparisons” line from A2a–A2d notes.

**Deferred with this selection:** all `@wam_atom_field_*` cmp/slice routes; `@wam_i64_cmp_value` / slice-i64 parse cluster; any format API.

## Hybrid body (extract)

Fixture: `tests/fixtures/plawk_stage_a2e/hybrid_awk_strnum_cmp_slices.ll`

1. Validate pointers/lengths (null+0 = empty; null+nonzero / negative / size overflow → **2**).
2. Geometrically grow private scratch via `realloc`.
3. `memcpy` both slices, write NULs, call
   `@wam_strnum_cmp(a, kind=1, b, kind=1)`.
4. Return -1/0/1, or 2 on failure.

## Caller provenance / boundary controls

| Control | How exercised |
|---------|---------------|
| Field strnum | Live gawk `$1`/`$2` with `FS=:`; hybrid always kind=1/1 |
| String constant / concat | Nonnumeric cells (`abc`/`abd`, `9x`) → typeof `string` |
| Numeric literal / arith | N/A as slice operands (slices are text views); 2^53 cells use decimal field text |
| `typeof` asserted | Oracle prints `typeof` L/R for every non-API cell |
| ±2^53 / ±(2^53+1) | `eq_2p53*`, `2p53p1_vs_*` — **agree** (both double) |
| INT64_MAX/MIN, ±2^63 | `imax_*`, `imin_*`, `two63_vs_imax` — **agree** |
| Signed zero | `-0` vs `0` — **agree** |
| NaN/inf | `inf`/`nan` (no sign) agree lexically; **`+inf`/`+nan` disagree** (below) |
| Slice edges | empty null+0 / ptr+0; prefix views (`prefix3_of_12345`); API fail null+nz / neg |
| Embedded NUL | `embed_nul_*` — **disagree** (below) |
| Non-NUL-terminated | prefix modes into larger buffers — **agree** with gawk substr-equivalent text |

## Results

**Agree:** 33 cells (numeric both-looks-numeric branch, lexical when either side nonnumeric, empties, prefix views, 2^53 coalescing, i64-range spellings, signed zero, unsigned `inf`/`nan` lexical, equal embedded-NUL both sides).

**API fail:** 4 cells return hybrid `2` as designed (no gawk analogue).

### Pinned hybrid-vs-gawk disagreements (`PINNED_DISAGREE_COUNT=4`)

| label | hybrid | gawk | typeof | Mechanism |
|-------|-------:|-----:|--------|-----------|
| `pinf_vs_1` | -1 | 1 | strnum/strnum | gawk numeric `+inf`; hybrid `@wam_awk_numeric_start` rejects → lexical `"+inf"` vs `"1"` (`+` `<` `1`). **Inherited A2a** signed-special divergence. |
| `pnan_vs_1` | -1 | 0 | strnum/strnum | gawk numeric NaN unordered/`==` path → 0; hybrid lexical `"+nan"` vs `"1"`. **Inherited A2a**. |
| `embed_nul_12_3_vs_12` | 0 | 1 | string/string | Hybrid copies `12\0 3`, C `strtod`/`strcmp` stop at NUL → treats as `"12"` (**numeric equal**). gawk length-4 string > `"12"`. **Silent wrong** vs gawk on ptr+len inputs containing NUL. |
| `embed_nul_ab_c_vs_ab` | 0 | 1 | string/string | Same C-string stop; hybrid `"ab"` eq; gawk longer string wins. **Silent wrong**. |

Note: `-inf` vs `1` **agrees** only coincidentally (hybrid lexical `"-inf"` vs `"1"` also yields -1). Do not treat that cell as proof that signed specials are aligned.

Full matrix: `tests/fixtures/plawk_stage_a2e/phase1_gawk_vs_hybrid.md`.

## Decision: STOP before port

Two of the four cells are **silent wrong results** on the helper’s documented
ptr+len contract when a slice contains an embedded NUL. Owner hard rule:
silent wrongs matter more than clean refusals. Combined with the inherited
`+inf`/`+nan` cells, this is a **meaningful** divergence — not a formatter
tweak like A2d Option 2.

No product fragment, no `emit_awk_*` option, and no CI step are added in this
investigation slice.

## Alternatives (owner choice)

1. **Port hybrid byte-identical anyway**, pin the 4 cells as documented
   inherited/edge divergences. Rationale: text field slices from newline-delimited
   records never contain NUL; `+inf`/`+nan` already documented under A2a.
   Risk: any future ptr+len caller that can pass embedded NUL gets silent wrong
   compares.
2. **Port with a small NUL guard:** if either slice contains a `0` byte, return
   `2` (existing API-fail code) instead of calling `@wam_strnum_cmp`. Clean
   refusal; tiny deliberate deviation from hybrid; avoids silent wrongs; still
   no field/SV/format expansion.
3. **Length-aware rewrite** of numeric/lexical compare for slices (memcmp /
   ptr+len `looks_numeric`). True gawk parity on embedded NUL — **rewrite**, out
   of “small port” scope; larger than Stage A2e.
4. **Defer slices**; optionally investigate the exact-i64
   `@wam_slice_i64_cmp_value` cluster as a different Stage A slice (preserves
   native exact integers; does not advance typed/strnum field-vs-field).

**Recommendation:** Option **2** if the goal is a small safe AWK-compat port;
Option **4** if embedded-NUL policy should wait for a broader string model.
Option 1 only if the owner explicitly accepts pinned silent wrongs for NUL
bytes. Option 3 needs a separate approved scope.

## Hard-rule checklist (this investigation)

- No port / no default-emission change / no format API / no field-SV-state expansion.
- Native exact-integer paths untouched.
- Characterization uses sandbox temp dirs for clang-built drivers.
- Stacked draft only; never merge without separate approval.
