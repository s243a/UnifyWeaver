# PLAWK Stage A2e -- Investigation: typed / slice comparison helpers

**Stage:** A2e Phase 1 (investigation) + owner **Option 2** port
**Status:** Owner chose Option 2. Port lives in
`docs/design/PLAWK_STAGE_A2E_RUNTIME_PORT.md`. This note remains the
characterization receipt. Draft PR only; do not merge; do not mark ready.
**Evidence scope:** **Helper-level only.** Oracle
`tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py` drives the
hybrid *helper body* extract (default) or the Option-2 product port (`--port`)
plus already-ported A2a `@wam_strnum_cmp`. There is still no PLAWK-on-`main`
emitter call site of `@wam_strnum_cmp_slices` to quote (port adds **no callers**).
**Distinct** from hybrid field extractors (`@wam_atom_field_*`).

The plunit file `tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl`
is a **local characterization receipt** only — not a hosted CI step. The port
suite `tests/core/test_wam_llvm_awk_strnum_cmp_slices_runtime.pl` is CI.

**Base:** main after A2d merge `15844e8d2f448bc6f2316853a7f2a86d6e59eeb1`.

Reproduce (default = **read-only** hybrid verify against committed receipts):

```bash
git rev-parse HEAD
python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py
# expect: CHARACTERIZATION_OK, RECEIPT_OK, PINNED_DISAGREE_COUNT=8, AGREE_COUNT=43, API_FAIL_OK_COUNT=6
python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py --port
# expect: PORT_CHARACTERIZATION_OK, PINNED_REFUSAL_COUNT=8, AGREE_COUNT=39
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl
# regenerate only into a fresh empty directory (refuse existing receipt names):
#   python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py \
#     --regenerate /tmp/a2e_receipts_XXXX
```

## Exact pins

| Ref | Full SHA / version |
|-----|--------------------|
| Base main (A2d merged) | `15844e8d2f448bc6f2316853a7f2a86d6e59eeb1` |
| Hybrid reference | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Recorded gawk | 5.2.1, `LC_ALL=C`, no `-M` |
| Default-emit SHA256 (`module_name('awk_scmps_sha')`) | `910fdd9332ea59bc77d35bd4d2b49ec1b463025e3bba57864e5ff8f96f80f087` |

## Inventory (hybrid typed / slice comparison helpers)

| Symbol | Sig (abbrev) | Hybrid callers | Callees / closure | State touched | A2-ready? |
|--------|--------------|----------------|-------------------|---------------|-----------|
| `@wam_strnum_cmp` | `(i8*,i8,i8*,i8)->i32` | `@wam_strnum_cmp_slices`; A2a suite | `@wam_looks_numeric`, `strtod`, `strcmp` | none | **Already A2a** |
| `@wam_strnum_cmp_slices` | `(i8*,i64,i8*,i64)->i32` | `field_cmp2` (`$I OP $J`); `field_scalar_str_resolved` (see callers) | `realloc`, `llvm.memcpy`, `@wam_strnum_cmp` (kind=1/1) | process-global `@wam_strnum_slice_{buf,cap}` | **Ported (Option 2)** |
| `@wam_strnum_cmp_int` / `_double` | A2d / A2c | field routes | A2 cascade | none new / A2b text buf | Already ported |
| `@wam_i64_cmp_value` / `@wam_slice_i64_*` | exact i64 | field wrappers | `%WamI64Parse` | type only | Not typed/strnum |
| `@wam_atom_field_*` cmp/slice | `%Value…` | emitter | field extract | `%Value`, fields | **Blocked** |

Emitter excerpts: `tests/fixtures/plawk_stage_a2e/hybrid_emitter_call_sites.txt`.

## Selected cluster

**Cluster:** `@wam_strnum_cmp_slices` (one helper). Dot Round 1 confirmed the
one-helper selection and that the extract matches hybrid
`strnum.ll.mustache`. Depends only on A2a + host alloc /
`llvm.memcpy`. No field buffers / SV / assoc / `%WamState` layout / format API.

### Hybrid callers (mask-2 and deferred scalar route)

| Caller | Masks `rc==2`? | Kind tags into cmp | Notes |
|--------|----------------|--------------------|-------|
| `plawk_field_cmp2_guard_ir` (`$I OP $J`) | **yes** (`icmp ne rc, 2` then `and`) | always 1/1 via helper | In-scope for this cluster; **not wired in this PR** |
| `plawk_pattern_guard_ir(field_scalar_str_resolved…)` | **yes** | always 1/1 via helper | Resolves for **both** `scalar_strnum` and `scalar_string`. **Deferred** until provenance is fixed |

### Scratch / bounds (port requirements — satisfied in Option 2)

- Hybrid process-global `@wam_strnum_slice_buf` / `@wam_strnum_slice_cap`: **not reentrant / not thread-safe**.
- Port uses per-call `malloc`/`free` with explicit `WAM_STRNUM_SLICE_SCRATCH_CAP=65536`
  and inject hook `@wam_strnum_slice_alloc_fail` (small readable inputs).
- Caller guarantees `[ptr,ptr+len)` readable; helper cannot detect one-past lengths.
- API failure cells: `null+nonzero`, `negative`, size-overflow, alloc-failure → 2.

## Hybrid body (extract)

Fixture: `tests/fixtures/plawk_stage_a2e/hybrid_awk_strnum_cmp_slices.ll`

1. Validate pointers/lengths (null+0 = empty; null+nonzero / negative / size
   overflow / realloc null → **2**).
2. Grow process-global scratch via `realloc`.
3. `memcpy` both slices, write NULs, call `@wam_strnum_cmp(a,1,b,1)`.
4. Return -1/0/1, or 2 on failure.

## Oracle provenance / controls (Dot Round 1 + R2)

| Control | How |
|---------|-----|
| Field strnum | **Always** gawk `$1`/`$2` via **raw stdin** + `FS=:` (including embedded NUL bytes). No BEGIN-literal bypass. |
| `typeof` | Asserted for **every** non-API cell against a pinned expected pair |
| ±2^53 | Positive **and negative** eq/cross cells |
| INT64 / ±2^63 | `imax_*`, `imin_*`, `two63_vs_imax` |
| Signed zero | `-0` vs `0` |
| Slice edges | empty null+0 / ptr+0; prefix views; API null+nz / neg / overflow / alloc-fail |
| Embedded NUL | left/right/`12\x003`, leading `\x0012`, trailing `12\x00`, equal both; bytes spelled exactly |
| RL order | Oracle **directly** runs reverse-operand drivers for hybrid and port (not sign-inference alone) |
| Receipts | Default **read-only**; `--regenerate DIR` requires a **fresh empty** dir (refuse existing receipt names); clang scratch in `mktemp` |

Signed-special **six-operator** matrix (both orders, signed/case variants,
`-inf` vs `-5`): `tests/fixtures/plawk_stage_a2e/phase1_signed_specials.md`.
A three-way sign **cannot represent unordered NaN**; gawk `else print 0` after
failed `<`/`>` means unordered, **not** equality.

## Results (Round 1 revise — hybrid)

| Metric | Count |
|--------|------:|
| Agree | **43** |
| Pinned disagree | **8** |
| Unpinned disagree | 0 |
| API fail OK | **6** |
| typeof OK | 51 |

### Pinned disagreements (hybrid)

| label | hybrid | gawk | typeof | Mechanism |
|-------|-------:|-----:|--------|-----------|
| `pinf_vs_1` | -1 | 1 | strnum/strnum | Inherited A2a: hybrid rejects `+inf` → lexical `"+inf"` vs `"1"` |
| `pnan_vs_1` | -1 | 0 | strnum/strnum | Inherited A2a lexical; gawk **0 = unordered**, not eq |
| `nnan_vs_1` | -1 | 0 | strnum/strnum | Same unordered collapse on gawk |
| `ninf_vs_nm5` | 1 | -1 | strnum/strnum | Hybrid lexical `"-inf"` vs `"-5"`; gawk numeric `-inf < -5`. Shows `-inf` vs `1` “agree” was **coincidental** |
| `embed_nul_12x003_vs_12` | 0 | 1 | string/strnum | C-string stop at NUL → treat as `"12"`; **silent wrong** |
| `embed_nul_12_vs_12x003` | 0 | -1 | strnum/string | NUL on **right** operand; same mechanism |
| `embed_nul_abx00c_vs_ab` | 0 | 1 | string/string | Silent wrong |
| `embed_nul_trailing_12x00_vs_12` | 0 | 1 | string/strnum | Trailing NUL edge; silent wrong |

`embed_nul_leading_x0012_vs_12` **agreed on sign** (-1/-1) under hybrid but still
used C-string truncation; under Option 2 it is an explicit refusal (2).

Full matrix: `tests/fixtures/plawk_stage_a2e/phase1_gawk_vs_hybrid.md`.

## Owner decision: Option 2

Port with explicit NUL / signed-special refusal → return **2**, isolated capped
scratch, inject alloc-fail, A2a-only cascade, **no callers**. See
`PLAWK_STAGE_A2E_RUNTIME_PORT.md` for the refusal policy table and port counts
(8 pinned refusals + 4 extra policy refusals; **39** remaining agrees).

**Local policy (John):** embedded-NUL refusal is **only** for values compared by
`@wam_strnum_cmp_slices` — not a PLAWK-wide NUL ban. NUL-delimited records
(RS/ORS-style) and length-aware embedded-NUL compare are separate/later work.

## Alternatives (historical Dot Round 1)

1. Port hybrid byte-identical, pin the 8 cells (accepts silent NUL wrongs) — **not chosen**.
2. **Chosen:** Port with NUL/length/ownership guard + refuse unsupported signed specials.
3. Length-aware rewrite — **separate project**.
4. Defer.

## Hard-rule checklist

- Opt-in only; default emission byte-identical to base main (SHA pinned).
- No format API / no field-SV-assoc / state-layout expansion / no A2a–A2d define edits.
- Native exact-integer paths untouched.
- Sandbox/`mktemp` scratch only; read-only receipts by default; exclusive `--regenerate`.
- Draft only; never merge without separate approval.
