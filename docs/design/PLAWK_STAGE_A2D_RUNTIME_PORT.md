# PLAWK Stage A2d -- `@wam_strnum_cmp_int` (Option 2 thin wrapper)

**Stage:** A2d (narrow additive runtime port)
**Status:** Draft PR -- do not merge without exact-head review, green CI, and owner approval.
**Decision:** Option 2 with owner's conditions (see investigation note).
**Depends on:** Stage A2c (`docs/design/PLAWK_STAGE_A2C_RUNTIME_PORT.md`).

Investigation (Round 1 revise): `docs/design/PLAWK_STAGE_A2D_INVESTIGATION.md`.

Reproduce:

```bash
git rev-parse HEAD
python3 tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_int_runtime.pl
swipl -g run_tests -t halt tests/core/test_wam_llvm_awk_strnum_cmp_int_investigation.pl
```

## Exact pins

| Ref | Role |
|-----|------|
| Hybrid reference | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Recorded gawk | 5.2.1, `LC_ALL=C`, no `-M` |

## Chosen cluster

**Cluster:** `awk_strnum_cmp_int` (one helper)

| Symbol | Role |
|--------|------|
| `@wam_strnum_cmp_int` | Kind-tagged string-vs-i64 compare (-1/0/1) under AWK double semantics |

**Deferred (not in this fragment):**

| Symbol / topic | Reason |
|----------------|--------|
| Exact-i64 text formatting API | Future **separately named** explicit operation -- NOT in this PR; no new formatting API now. Exact i64 values remain exact everywhere outside this AWK-compatible comparison path; other i64 handling is unchanged. |
| Slice comparisons | Later stage |
| `@wam_atom_field_strnum_cmp_int` | Distinct hybrid field route; not this helper port |
| SV / fields / assoc / state layout | Out of Stage A2 scope |

## Dependency closure (verified closed)

### Defines (1)

`@wam_strnum_cmp_int`

### Internal / prerequisite call graph

```
wam_strnum_cmp_int
  -> sitofp i64 %bval to double     (the one NEW RHS conversion)
  -> wam_strnum_cmp_double          (A2c; %as and %akind passed unchanged)
       -> wam_looks_numeric         (A2a)
       -> strtod / strcmp           (host libc)
       -> wam_awk_num_text          (A2b; lexical only)
            -> wam_awk_num_fmt      (A2b)
            -> snprintf             (host libc, inside A2b)
```

There is exactly **one new RHS conversion** in this fragment: `sitofp i64 %bval
to double`. A2b's existing integral-classification round trip (`fptosi` /
`sitofp` inside `@wam_awk_num_is_integral`) is a **format choice** for picking
`%.0f` vs `%.6g` -- it is not an extra rounding of the compare operand. Exactly
**one** lexical formatter: A2b `@wam_awk_num_text` via A2c. No `%lld` buffer, no
new libc declarations in this fragment.

Pinned wrapper body (comments/labels excluded) is exactly three instructions:
`sitofp` / `call @wam_strnum_cmp_double` / `ret` -- suite-asserted so no extra
rounding op or replacement formatter can slip in.

### Libc declarations

None new. Host module already provides `strtod` / `strcmp` / `snprintf` for
A2a-A2c.

## Prerequisite / opt-in policy

**Chosen approach:** `emit_awk_strnum_cmp_int_runtime(true)` **implies** Stage
A2c (which already implies A2a+A2b), including when those options are
explicitly `false`.

- Alone: A2d opt-in splices A2a + A2b + A2c + A2d.
- Combined with explicit A1/A2a/A2b/A2c: each define / host declare exactly once.
- Explicit `emit_awk_strnum_cmp_int_runtime(false)` equals option absent.
- Standalone export: `llvm_awk_strnum_cmp_int_runtime_ir/1`.

Fragment: `templates/targets/llvm_wam/runtime/awk_strnum_cmp_int.ll.mustache`

## Pointer / buffer preconditions

Inherited from `@wam_strnum_cmp_double`: `%as` non-null NUL-terminated (null is
UB); `%akind` caller provenance 0/1/2. Where the original value is a string or
field strnum, its **original text and classification are preserved** -- the
string side still goes through A2c's existing kind/status rules after the
single `sitofp` of `%bval`.

## Deliberate deviation vs hybrid (precise body diff)

**Hybrid** (`tests/fixtures/plawk_stage_a2d/hybrid_awk_strnum_cmp_int.ll`):
inlines numeric `strtod`/`sitofp`/`fcmp` and lexical `snprintf("%lld")` into a
32-byte buffer (exact i64 spelling).

**Port:**

```llvm
define i32 @wam_strnum_cmp_int(i8* %as, i8 %akind, i64 %bval) {
entry:
  %ci.bv = sitofp i64 %bval to double
  %ci.r = call i32 @wam_strnum_cmp_double(i8* %as, i8 %akind, double %ci.bv)
  ret i32 %ci.r
}
```

**Why:** Owner Option 2 -- gawk parity on the lexical path must come from the
existing AWK numeric representation and A2b formatting after one `sitofp`,
not a new explicit rounding op or `%lld` exact spelling. Hybrid lexical
disagreements (7 pinned cells, including kind-1 nonnumeric discriminator)
become agreements under the port.

## Investigation -> port closure

| Class | Hybrid vs gawk | Port vs gawk |
|-------|----------------|--------------|
| Numeric branch (kind 0 / looks-numeric kind 1) | Agree (incl. past 2^53) | Agree (unchanged) |
| Lexical path (kind 2 / nonnumeric kind 1) | 7 pinned disagrees | Agree (Option 2) |

## Compatibility tests

| Suite | expected | CI? |
|-------|---------:|:---:|
| `tests/core/test_wam_llvm_awk_strnum_cmp_int_runtime.pl` | 12 | yes (fail-closed `plunit_counts`) |
| `tests/core/test_wam_llvm_awk_strnum_cmp_int_investigation.pl` | 4 | **no** -- local characterization receipts only |
| A1 / A2a / A2b / A2c | 16 / 17 / 16 / 18 | yes (existing steps) |

The investigation suite re-drives the hybrid extract vs gawk (helper-level) and
default-emission isolation; it is **not** part of the A2d CI step and does not
need to be added to CI.

Native Integer regression (in the 12-test CI suite): compiled Prolog
`a2d_i64_eq/2` (`X =:= Y`) keeps `2^53` and `2^53+1` **distinct** under both
default and A2d-enabled modules (identical miss/hit exits), while
`@wam_strnum_cmp_int` equates them numerically -- John's exact-i64 condition.

### Base-fail / head-pass

Default module (option absent) + driver calling `@wam_strnum_cmp_int`: clang
`undefined` / unresolved `@wam_strnum_cmp_int`. Opt-in head links and matches
gawk on the former disagreement set.

### Default LLVM / PTX

Default emit (option absent) stays byte-identical; PTX untouched. No
`%WamState`, SV, fields, assoc, dispatcher, or main strtod/print changes.

## Out of scope (unchanged)

- Exact-i64 text formatting as a new API
- `@wam_atom_field_strnum_cmp_int` / field buffers
- Slice comparisons
- Other i64 handling outside this AWK-compatible compare path
