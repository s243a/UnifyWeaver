# PLAWK Stage A2e -- Investigation: typed / slice comparison helpers

**Stage:** A2e Phase 1 (investigation only) — **Dot Round 1 revise**
**Status:** STOP before port. John has not chosen an option. Draft PR only;
do not merge; do not mark ready; no product fragment.
**Evidence scope:** **Helper-level only.** Oracle
`tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py` drives the
hybrid *helper body* extract plus already-ported A2a `@wam_strnum_cmp`. There
is no PLAWK-on-`main` emitter call site of `@wam_strnum_cmp_slices` to quote.
**Distinct** from hybrid field extractors (`@wam_atom_field_*`).

The plunit file `tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl`
is a **local characterization receipt** only — not a hosted CI step.

**Stacked on:** Stage A2d head `4edbef109ea10f858d007726ba16bb3684ce0ab1`
(`cursor/plawk-a2d-strnum-cmp-int-a91b` / #4771).

Reproduce (default = **read-only** verify against committed receipts):

```bash
git rev-parse HEAD
python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py
# expect: CHARACTERIZATION_OK, RECEIPT_OK, PINNED_DISAGREE_COUNT=8, AGREE_COUNT=43, API_FAIL_OK_COUNT=6
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl
# regenerate only when intentionally refreshing fixtures:
#   python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py \
#     --regenerate tests/fixtures/plawk_stage_a2e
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
| `@wam_strnum_cmp` | `(i8*,i8,i8*,i8)->i32` | `@wam_strnum_cmp_slices`; A2a suite | `@wam_looks_numeric`, `strtod`, `strcmp` | none | **Already A2a** |
| `@wam_strnum_cmp_slices` | `(i8*,i64,i8*,i64)->i32` | `field_cmp2` (`$I OP $J`); `field_scalar_str_resolved` (see callers) | `realloc`, `llvm.memcpy`, `@wam_strnum_cmp` (kind=1/1) | process-global `@wam_strnum_slice_{buf,cap}` | **Candidate** |
| `@wam_strnum_cmp_int` / `_double` | A2d / A2c | field routes | A2 cascade | none new / A2b text buf | Already ported |
| `@wam_i64_cmp_value` / `@wam_slice_i64_*` | exact i64 | field wrappers | `%WamI64Parse` | type only | Not typed/strnum |
| `@wam_atom_field_*` cmp/slice | `%Value…` | emitter | field extract | `%Value`, fields | **Blocked** |

Emitter excerpts: `tests/fixtures/plawk_stage_a2e/hybrid_emitter_call_sites.txt`.

## Selected cluster

**Cluster:** `@wam_strnum_cmp_slices` (one helper). Dot Round 1 confirmed the
one-helper selection and that the extract matches hybrid
`strnum.ll.mustache`. Depends only on A2a + host `realloc` /
`llvm.memcpy`. No field buffers / SV / assoc / `%WamState` layout / format API.

### Hybrid callers (mask-2 and deferred scalar route)

| Caller | Masks `rc==2`? | Kind tags into cmp | Notes |
|--------|----------------|--------------------|-------|
| `plawk_field_cmp2_guard_ir` (`$I OP $J`) | **yes** (`icmp ne rc, 2` then `and`) | always 1/1 via helper | In-scope for this cluster |
| `plawk_pattern_guard_ir(field_scalar_str_resolved…)` | **yes** | always 1/1 via helper | Resolves for **both** `scalar_strnum` (field/getline/ARGV-derived) **and** `scalar_string` (literal-assigned). Hybrid itself notes the rare divergence: literal-assigned NAME vs numeric-looking field compares strnum-style, whereas gawk forces lexical when a true string is involved (`$1` vs `"9"`). **Not guaranteed input-derived-only → mark this caller deferred** for any future A2e port scope; do not treat it as proven AWK-compat without a kind/provenance fix |

### Scratch / bounds (future-port requirements)

- Process-global `@wam_strnum_slice_buf` / `@wam_strnum_slice_cap`: **not reentrant / not thread-safe**.
  Capacity grows geometrically with the largest `alen+blen+2` seen → **O(max input)**,
  not constant memory for the scratch itself (streaming is preserved only in the
  sense of avoiding per-record interning).
- Any future port must document: valid readable lengths; lifetime/ownership of
  input pointers; an **explicit capacity limit**; and prefer
  **reentrant/per-call or isolated scratch** over process globals.
- API failure cells exercised live (no invalid deref): `null+nonzero`,
  `negative`, **size-overflow** (`alen=blen=INT64_MAX` → u64 `need` wrap → `2`
  before `memcpy`), **alloc-failure** (`need=2^63` → `realloc` null → `2`).
- **Removed claim:** “one-past end API fail”. The helper cannot detect a
  non-null pointer whose length extends past its object.

## Hybrid body (extract)

Fixture: `tests/fixtures/plawk_stage_a2e/hybrid_awk_strnum_cmp_slices.ll`

1. Validate pointers/lengths (null+0 = empty; null+nonzero / negative / size
   overflow / realloc null → **2**).
2. Grow process-global scratch via `realloc`.
3. `memcpy` both slices, write NULs, call `@wam_strnum_cmp(a,1,b,1)`.
4. Return -1/0/1, or 2 on failure.

## Oracle provenance / controls (Dot Round 1)

| Control | How |
|---------|-----|
| Field strnum | **Always** gawk `$1`/`$2` via **raw stdin** + `FS=:` (including embedded NUL bytes). No BEGIN-literal bypass. |
| `typeof` | Asserted for **every** non-API cell against a pinned expected pair |
| ±2^53 | Positive **and negative** eq/cross cells |
| INT64 / ±2^63 | `imax_*`, `imin_*`, `two63_vs_imax` |
| Signed zero | `-0` vs `0` |
| Slice edges | empty null+0 / ptr+0; prefix views; API null+nz / neg / overflow / alloc-fail |
| Embedded NUL | left/right/`12\x003`, leading `\x0012`, trailing `12\x00`, equal both; bytes spelled exactly |
| Receipts | Default **read-only** vs committed `phase1_*.md` / `gawk_version.txt`; `--regenerate DIR` only; clang scratch in `mktemp`; every expected label must be present |

Signed-special **six-operator** matrix (both orders, signed/case variants,
`-inf` vs `-5`): `tests/fixtures/plawk_stage_a2e/phase1_signed_specials.md`.
A three-way sign **cannot represent unordered NaN**; gawk `else print 0` after
failed `<`/`>` means unordered, **not** equality. Do not claim signed-special
parity from a sign. **A2a policy is not changed in A2e** — characterize only.

## Results (Round 1 revise)

| Metric | Count |
|--------|------:|
| Agree | **43** |
| Pinned disagree | **8** |
| Unpinned disagree | 0 |
| API fail OK | **6** |
| typeof OK | 51 |

### Pinned disagreements

| label | hybrid | gawk | typeof | Mechanism |
|-------|-------:|-----:|--------|-----------|
| `pinf_vs_1` | -1 | 1 | strnum/strnum | Inherited A2a: hybrid rejects `+inf` → lexical `"+inf"` vs `"1"` |
| `pnan_vs_1` | -1 | 0 | strnum/strnum | Inherited A2a lexical; gawk **0 = unordered**, not eq |
| `nnan_vs_1` | -1 | 0 | strnum/strnum | Same unordered collapse on gawk |
| `ninf_vs_nm5` | 1 | -1 | strnum/strnum | Hybrid lexical `"-inf"` vs `"-5"` (`i`>`5`); gawk numeric `-inf < -5`. Shows `-inf` vs `1` “agree” was **coincidental** |
| `embed_nul_12x003_vs_12` | 0 | 1 | string/strnum | C-string stop at NUL → treat as `"12"`; **silent wrong** |
| `embed_nul_12_vs_12x003` | 0 | -1 | strnum/string | NUL on **right** operand; same mechanism |
| `embed_nul_abx00c_vs_ab` | 0 | 1 | string/string | Silent wrong |
| `embed_nul_trailing_12x00_vs_12` | 0 | 1 | string/strnum | Trailing NUL edge; silent wrong |

`embed_nul_leading_x0012_vs_12` **agrees on sign** (-1/-1) but still uses
C-string truncation (leading NUL → empty); do not treat as proof of
length-aware parity.

Full matrix: `tests/fixtures/plawk_stage_a2e/phase1_gawk_vs_hybrid.md`.

## Decision: STOP before port

Embedded-NUL silent wrongs remain decisive. Signed-special divergences are
real (including `-inf` vs `-5`) and cannot be papered over with three-way
sign “parity”. No port until John chooses among the alternatives.

## Alternatives (Dot Round 1)

1. **Port hybrid byte-identical**, pin the 8 cells. Accepts silent wrongs on
   embedded NUL — only if John explicitly accepts that risk.
2. **Dot’s recommendation (conditional):** Port with an **explicit
   NUL/length/ownership guard** (e.g. embedded NUL → `2` / clean refusal) **and**
   a clear signed-special policy on the AWK-compat path: **refuse unsupported
   signed-special cases** rather than promise parity, **or defer** if refusal
   needs a new outcome protocol beyond `-1/0/1/2`. Also document scratch
   lifetime/capacity/reentrancy as above. Still no fields/SV/format rewrite.
3. **Length-aware rewrite** (ptr+len looks_numeric / memcmp) — **separate
   project**, not Stage A2e.
4. **Defer** the slices port (and keep `field_scalar_str_resolved` /
   `scalar_string` deferred regardless until provenance is fixed).

**Dot recommendation:** Option **2** under those conditions; Option **3** =
separate project. John has not chosen yet.

## Hard-rule checklist

- No port / no default-emission change / no format API / no field-SV-assoc /
  state-layout expansion.
- Native exact-integer paths untouched.
- Sandbox/`mktemp` scratch only; read-only receipts by default.
- Stacked draft only; never merge without separate approval.
