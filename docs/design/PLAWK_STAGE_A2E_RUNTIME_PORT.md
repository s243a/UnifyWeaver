# PLAWK Stage A2e -- `@wam_strnum_cmp_slices` (Option 2 with refusal guards)

**Stage:** A2e (narrow additive runtime port) — Dot Round-2 revise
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
| `@wam_strnum_cmp_slices` | Slice compare → kind 1/1 `@wam_strnum_cmp`, or **2** on refusal/API fail |
| `@wam_strnum_slice_has_nul` | Embedded-NUL scan (post-cap scratch only) |
| `@wam_strnum_slice_is_ws` | ASCII `isspace` (9..13, 32) |
| `@wam_strnum_slice_is_refused_special` | Signed ±inf/±nan detector (not ±infinity) |
| `@wam_strnum_slice_alloc` / `_free` | Per-call scratch |
| `@wam_strnum_slice_alloc_fail` / `_scan_count` | **TEST-ONLY** (`llvm_awk_strnum_cmp_slices_test_runtime_ir/1`) |

**Deferred (not in this fragment):**

| Symbol / topic | Reason |
|----------------|--------|
| Length-aware comparison that accepts embedded-NUL values | **Later slice** (John) |
| NUL-delimited record handling (RS/ORS-style separators) | **Separate future investigation** — distinct from embedded NULs inside a value |
| Emitter callers / field routes | No callers in this PR; future integration must define refusal-2 handling |
| `@wam_atom_field_*` | Distinct hybrid field routes |
| A2b/A2c/A2d edits | Untouched |

## Local policy only (John)

The A2e refusal policy is **local to `@wam_strnum_cmp_slices`**:

1. **Embedded-NUL refusal applies only to values compared by this helper** — it is
   not a PLAWK-wide policy on NUL bytes. NUL bytes remain useful record
   separators elsewhere in PLAWK.
2. **NUL-delimited record handling** (RS/ORS-style separators) is a **separate
   future investigation**, distinct from embedded NULs inside a compared value.
   This PR adds **no** NUL-record code.
3. A **genuinely length-aware comparison** that can accept embedded-NUL values
   (instead of refusing) is a **later slice**, not Stage A2e.

## Dependency closure (verified closed)

```
wam_strnum_cmp_slices
  -> (bounds/cap first — no input loads)
  -> malloc / llvm.memcpy into per-call scratch
  -> wam_strnum_slice_has_nul          (scratch only)
  -> wam_strnum_slice_is_refused_special (scratch only)
  -> wam_strnum_cmp (kind 1/1)         (A2a)
```

No A2b/A2c/A2d symbols. No new libc declares in the fragment (host provides
`malloc`/`free`; `llvm.memcpy` is intrinsic).

## Prerequisite / opt-in policy

**Chosen approach:** `emit_awk_strnum_cmp_slices_runtime(true)` **implies** Stage
A2a (`emit_awk_strnum_runtime`), including when that option is explicitly
`false`.

- Alone: A2e opt-in splices A2a + A2e (**production** fragment: no test hooks).
- Combined with A1/A2a/A2b/A2c/A2d: each define / host declare exactly once.
- Explicit `emit_awk_strnum_cmp_slices_runtime(false)` equals option absent.
- Standalone export: `llvm_awk_strnum_cmp_slices_runtime_ir/1`.
- Test-only export: `llvm_awk_strnum_cmp_slices_test_runtime_ir/1` (inject +
  scan counter via mustache `test_hooks`; never spliced by the emit option).

Fragment: `templates/targets/llvm_wam/runtime/awk_strnum_cmp_slices.ll.mustache`

## Check order (Dot Round 2)

**ALL** pointer / null+nonzero / negative / size-overflow / capacity checks
complete BEFORE any load from either input buffer. NUL scans and specials
run only on the post-cap scratch copy. Overflow and `need > CAP` paths cannot
reach the scan (proven with instrumented `@wam_strnum_slice_scan_count` and a
mmap `PROT_NONE` guard-page driver; ASan/UBSan when available).

Exact capacity: `need == 65536` succeeds (may scan); `need == 65537` fails with
scan count 0.

## Refusal policy (deliberate deviation from hybrid)

Hybrid copies slices into a process-global scratch and calls A2a, so embedded
NUL truncates like a C string (silent wrongs) and signed specials fall through
to A2a's lexical path (including coincidental agrees such as `-inf` vs `1`).

**Port returns `i32` 2 (refusal / API failure) instead of a comparison sign when:**

| Class | Exact spellings / checks | Notes |
|-------|--------------------------|-------|
| Embedded NUL | any `0` byte in `[ptr,ptr+len)` on either operand | **Local to this helper** (see above) |
| Signed special | optional leading/trailing ASCII `isspace` (9..13,32); required `+`/`-`; case-insensitive whole-token `inf` \| `nan` only | gawk 5.2.1 strnum specials. **Not** `±infinity` (gawk field typeof=string / lexical). **Unsigned** `inf`/`nan`/`NAN` stay lexical |
| Length / pointer API | negative len; null+nonzero; size overflow (`len+1`, `a+b`) | Before any buffer read |
| Capacity | `need = alen+blen+2` > `WAM_STRNUM_SLICE_SCRATCH_CAP` (65536) | Before any buffer read |
| Alloc failure | `@wam_strnum_slice_alloc` returns null | Tests inject via **test-only** `@wam_strnum_slice_alloc_fail` with small readable inputs |

**Unordered NaN is never treated as equality.** Any signed NaN operand on this
path is refused (2) rather than mapped through A2a's lexical fallback.

### Refusal policy table (matrix labels)

| label | Port | Why |
|-------|-----:|-----|
| `pinf_vs_1` | 2 | signed `+inf` |
| `pnan_vs_1` | 2 | signed `+nan` (not unordered-eq) |
| `nnan_vs_1` | 2 | signed `-nan` |
| `ninf_vs_nm5` | 2 | signed `-inf` (must not be coincidentally right) |
| `embed_nul_12x003_vs_12` | 2 | embedded NUL (helper-local) |
| `embed_nul_12_vs_12x003` | 2 | embedded NUL |
| `embed_nul_abx00c_vs_ab` | 2 | embedded NUL |
| `embed_nul_trailing_12x00_vs_12` | 2 | embedded NUL |
| `ninf_vs_1` | 2 | extra policy (former coincidental agree) |
| `nINF_vs_1` | 2 | extra policy (case variant) |
| `embed_nul_eq_both_12x003` | 2 | extra policy (NUL, former sign-agree) |
| `embed_nul_leading_x0012_vs_12` | 2 | extra policy (NUL, former sign-agree) |

Plus port-only whitespace refusals (`+inf `, `\v-nan`, `+NaN`, …). Lexical
controls that must **not** over-refuse: unsigned `inf`/`nan`/`NAN`, `±infinity`,
`+infx`, ordinary negatives, equal slices.

Investigation had **43** gawk agrees + **8** pinned divergences. Under Option 2
the **8** become refusals, and **4** former agrees that match the refusal class
are also refusals. The remaining **39** controls stay equal-to-gawk.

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
  host allocator is. Production emission has **no** process-global inject
  flag. Test hooks exist only in `llvm_awk_strnum_cmp_slices_test_runtime_ir/1`.

## Future integration (callers)

**No emitter callers are added in this PR.** Hybrid callers mask `rc==2`; any
future PLAWK integration **must** define how return code 2 is handled and
**must not** treat 2 as an ordinary comparison failure / miss.

## Compatibility tests

| Suite | expected | CI? |
|-------|---------:|:---:|
| `tests/core/test_wam_llvm_awk_strnum_cmp_slices_runtime.pl` | 13 | yes (fail-closed `plunit_counts`) |
| `tests/core/test_wam_llvm_awk_strnum_cmp_slices_investigation.pl` | 4 | **no** -- local characterization |
| Oracle `--port` | refusals 12 + ws extras, agree 39, api 6, negctrl 10 | via runtime suite |

### Base-fail / head-pass

Default module + driver calling `@wam_strnum_cmp_slices`: unresolved symbol.
Opt-in head links; pinned cells return 2; remaining controls match gawk.

### Default LLVM

Default emit (option absent) stays byte-identical to base main (SHA pinned in
suite / report). No `%WamState`, SV, fields, assoc, or A2a–A2d define edits.
