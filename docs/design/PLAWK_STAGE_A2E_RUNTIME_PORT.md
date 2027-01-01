# PLAWK Stage A2e -- `@wam_strnum_cmp_slices` (Option 2 with refusal guards)

**Stage:** A2e (narrow additive runtime port)
**Status:** Draft PR -- do not merge; do not mark ready without owner approval.
**Decision:** Option 2 with owner's conditions (see investigation note).
**Depends on:** Stage A2a only (`docs/design/PLAWK_STAGE_A2A_RUNTIME_PORT.md`).
**Does not depend on / does not modify:** A2b, A2c, A2d defines.

Investigation (Round 1 revise + owner Option 2): `docs/design/PLAWK_STAGE_A2E_INVESTIGATION.md`.

Reproduce:

```bash
git rev-parse HEAD
python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py
python3 tests/fixtures/plawk_stage_a2e/compare_gawk_vs_hybrid_cmp_slices.py --port
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_slices_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl
```

## Exact pins

| Ref | Role |
|-----|------|
| Hybrid reference | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Base main (A2d merge) | `15844e8d2f448bc6f2316853a7f2a86d6e59eeb1` |
| Recorded gawk | 5.2.1, `LC_ALL=C`, no `-M` |

## Chosen cluster

**Cluster:** `awk_strnum_cmp_slices` (one helper + small private helpers)

| Symbol | Role |
|--------|------|
| `@wam_strnum_cmp_slices` | Length-aware slice compare → kind 1/1 `@wam_strnum_cmp`, or **2** on refusal/API fail |
| `@wam_strnum_slice_has_nul` | Embedded-NUL scan |
| `@wam_strnum_slice_is_refused_special` | Signed ±inf/±nan/±infinity detector |
| `@wam_strnum_slice_alloc` / `_free` | Per-call scratch (cap + inject hook) |
| `@wam_strnum_slice_alloc_fail` | Test-only inject flag (global i1, default false) |

**Deferred (not in this fragment):**

| Symbol / topic | Reason |
|----------------|--------|
| Length-aware looks_numeric / memcmp rewrite | Later slice / separate project |
| Emitter callers / field routes | No callers in this PR; future integration must define refusal-2 handling |
| `@wam_atom_field_*` | Distinct hybrid field routes |
| A2b/A2c/A2d edits | Untouched |

## Dependency closure (verified closed)

```
wam_strnum_cmp_slices
  -> wam_strnum_slice_has_nul          (local)
  -> wam_strnum_slice_alloc / free     (local; malloc/free)
  -> llvm.memcpy                       (host intrinsic)
  -> wam_strnum_slice_is_refused_special (local)
  -> wam_strnum_cmp (kind 1/1)         (A2a)
```

No A2b/A2c/A2d symbols. No new libc declares in the fragment (host provides
`malloc`/`free`; `llvm.memcpy` is intrinsic).

## Prerequisite / opt-in policy

**Chosen approach:** `emit_awk_strnum_cmp_slices_runtime(true)` **implies** Stage
A2a (`emit_awk_strnum_runtime`), including when that option is explicitly
`false`.

- Alone: A2e opt-in splices A2a + A2e.
- Combined with A1/A2a/A2b/A2c/A2d: each define / host declare exactly once.
- Explicit `emit_awk_strnum_cmp_slices_runtime(false)` equals option absent.
- Standalone export: `llvm_awk_strnum_cmp_slices_runtime_ir/1`.

Fragment: `templates/targets/llvm_wam/runtime/awk_strnum_cmp_slices.ll.mustache`

## Refusal policy (deliberate deviation from hybrid)

Hybrid copies slices into a process-global scratch and calls A2a, so embedded
NUL truncates like a C string (silent wrongs) and signed specials fall through
to A2a's lexical path (including coincidental agrees such as `-inf` vs `1`).

**Port returns `i32` 2 (refusal / API failure) instead of a comparison sign when:**

| Class | Exact spellings / checks | Notes |
|-------|--------------------------|-------|
| Embedded NUL | any `0` byte in `[ptr,ptr+len)` on either operand | Includes leading/trailing/equal-both |
| Signed special | optional leading/trailing space/tab; required leading `+` or `-`; then case-insensitive whole-token `inf` \| `infinity` \| `nan` | Examples: `+inf`, `-INF`, `+nan`, `-Nan`, `+infinity`. **Unsigned** `inf`/`nan`/`NAN` are **not** refused |
| Length / pointer API | negative len; null+nonzero; size overflow (`len+1`, `a+b`) | Same failure code 2 |
| Capacity | `need = alen+blen+2` > `WAM_STRNUM_SLICE_SCRATCH_CAP` (65536) | Explicit hard cap |
| Alloc failure | `@wam_strnum_slice_alloc` returns null | Tests inject via `@wam_strnum_slice_alloc_fail` with **small readable** inputs (not a huge-length probe) |

**Unordered NaN is never treated as equality.** Any signed NaN operand on this
path is refused (2) rather than mapped through A2a's lexical fallback.

### Refusal policy table (matrix labels)

| label | Port | Why |
|-------|-----:|-----|
| `pinf_vs_1` | 2 | signed `+inf` |
| `pnan_vs_1` | 2 | signed `+nan` (not unordered-eq) |
| `nnan_vs_1` | 2 | signed `-nan` |
| `ninf_vs_nm5` | 2 | signed `-inf` (must not be coincidentally right) |
| `embed_nul_12x003_vs_12` | 2 | embedded NUL |
| `embed_nul_12_vs_12x003` | 2 | embedded NUL |
| `embed_nul_abx00c_vs_ab` | 2 | embedded NUL |
| `embed_nul_trailing_12x00_vs_12` | 2 | embedded NUL |
| `ninf_vs_1` | 2 | extra policy (former coincidental agree) |
| `nINF_vs_1` | 2 | extra policy (case variant) |
| `embed_nul_eq_both_12x003` | 2 | extra policy (NUL, former sign-agree) |
| `embed_nul_leading_x0012_vs_12` | 2 | extra policy (NUL, former sign-agree) |

Investigation had **43** gawk agrees + **8** pinned divergences. Under Option 2
the **8** become refusals, and **4** former agrees that match the refusal class
are also refusals. The remaining **39** controls stay equal-to-gawk. Negative
controls (unsigned inf/nan, ordinary negatives, equal slices, NUL-free
lookalikes) must not be over-refused.

## Pointer / buffer / scratch contract

- When `ptr != null` and `len > 0`, **caller guarantees** `[ptr, ptr+len)` is
  readable. The helper **cannot** detect a non-null pointer whose length
  extends past its object (no one-past detection).
- `null + len==0` = empty; `null + len!=0` → 2.
- Lifetime: inputs valid for the call; scratch allocated and freed inside the
  call (no returned pointers).
- Ownership: caller owns inputs; helper does not free them.
- Capacity: `WAM_STRNUM_SLICE_SCRATCH_CAP = 65536`.
- Reentrancy / threads: per-call `malloc`/`free` scratch is reentrant if the
  host allocator is. No process-global slice buffer. The inject flag
  `@wam_strnum_slice_alloc_fail` is a process-global test hook (not for
  production callers).

## Future integration (callers)

**No emitter callers are added in this PR.** Hybrid callers mask `rc==2`; any
future PLAWK integration **must** define how return code 2 is handled and
**must not** treat 2 as an ordinary comparison failure / miss.

## Compatibility tests

| Suite | expected | CI? |
|-------|---------:|:---:|
| `tests/core/test_wam_llvm_awk_strnum_cmp_slices_runtime.pl` | 12 | yes (fail-closed `plunit_counts`) |
| `tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl` | 4 | **no** -- local characterization |
| Oracle `--port` | refusals 12, agree 39, api 6, negctrl 6 | via runtime suite |

### Base-fail / head-pass

Default module + driver calling `@wam_strnum_cmp_slices`: unresolved symbol.
Opt-in head links; pinned cells return 2; remaining controls match gawk.

### Default LLVM

Default emit (option absent) stays byte-identical to base main (SHA pinned in
suite / report). No `%WamState`, SV, fields, assoc, or A2a–A2d define edits.
