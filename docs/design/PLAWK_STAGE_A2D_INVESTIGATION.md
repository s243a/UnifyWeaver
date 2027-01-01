# PLAWK Stage A2d — Investigation: `@wam_strnum_cmp_int` (no runtime port)

**Stage:** A2d Phase 1 (investigation only)
**Status:** Draft PR — **no runtime code**. Owner decides before any port.
**Decision branch applied:** **DISAGREE → do not port** (lexical kind-2
mismatches on non-exact-double i64 values). Numeric/strnum paths agree with
plain gawk, including `sitofp` precision loss past `2^53`.

**Depends on:** Stage A2c on `main` (merge `aced29de9f35c95219a57796b3bf5beab66a7950`).
**Integration base for this investigation:** `ca400b0c4912cd9e4896947086a0efbead6f91c0`
(`origin/main` at investigation time; includes A1 #4706, A2a #4741, A2b #4745,
A2c #4754).

Reproduce:

```bash
git rev-parse HEAD
git show 1454df8cd25a0325be3cf6f8ad300a2e89c652d4:templates/targets/llvm_wam/runtime/strnum.ll.mustache | sed -n '261,331p'
python3 tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py
# expect: CHARACTERIZATION_OK, six DISAGREE_OK lines, AGREE_OK for the rest
```

## Exact pins

| Ref | Full SHA |
|-----|----------|
| Investigation base (`origin/main`) | `ca400b0c4912cd9e4896947086a0efbead6f91c0` |
| A2c merge (#4754) | `aced29de9f35c95219a57796b3bf5beab66a7950` |
| Hybrid reference (pinned) | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Recorded gawk | GNU Awk 5.2.1 (no `-M`; `LC_ALL=C`) |

## Hybrid body (extract)

Fixture: `tests/fixtures/plawk_stage_a2d/hybrid_awk_strnum_cmp_int.ll`

```llvm
@.wam_strnum_int_fmt = private constant [5 x i8] c"%lld\00"
define i32 @wam_strnum_cmp_int(i8* %as, i8 %akind, i64 %bval) {
  ; kind 0 → numeric; kind 1 → looks_numeric? numeric : lexical; kind 2 → lexical
  ; numeric: strtod(as)  fcmp  sitofp(bval)
  ; lexical: snprintf(buf, 32, "%lld", bval); strcmp(as, buf)
}
```

### Transitive dependency closure (for a future port)

```
wam_strnum_cmp_int
  -> wam_looks_numeric     (A2a)
  -> strtod                (host libc)
  -> snprintf              (host libc; lexical only)
  -> strcmp                (host libc)
  + @.wam_strnum_int_fmt   ("%lld")
```

**Not required by this body:** `@wam_intern_i64_decimal`, `@wam_awk_i64_text`,
`@.wam_awk_i64_fmt` (`%ld`), A2b numfmt, A2c cmp_double, slices, SV, fields.

Shared constant note: hybrid colocates `@.wam_strnum_int_fmt` with
`@wam_intern_i64_decimal` in the same mustache case, but `cmp_int` only needs
the constant + the define. A future port should emit the constant with the
cmp_int fragment (not the intern helper).

## Buffer / ABI audit

| Item | Finding |
|------|---------|
| Lexical buffer | `[32 x i8]` + `snprintf(..., 32, "%lld", i64)` |
| Worst-case `%lld` text | `INT64_MIN` = `-9223372036854775808` → **20** chars + NUL = **21** |
| Truncation risk | **None** (21 ≤ 32). Unlike A2c's 64-byte `%.0f` path, this is safe. |
| Format ABI | `%lld` with `i64` is correct on LP64 and LLP64. (Hybrid `@.wam_awk_i64_fmt` `%ld` is a *different* helper — out of scope.) |
| Silent-wrong truncation defect | **Not demonstrated** for this helper. |

## Operand alignment (how values enter)

`@wam_strnum_cmp_int` is documented for `strnum CMP <integer literal>`: the
right operand is an **exact i64** in PLAWK lowering; the left is a C string
plus caller kind tag (0=number, 1=strnum, 2=string literal).

Plain gawk (no `-M`) has **no i64 number type** — numeric literals become
IEEE doubles at parse time. Aligned probes therefore:

| Kind | PLAWK | Aligned gawk probe (`LC_ALL=C`) |
|------|-------|----------------------------------|
| 0 number | `strtod(as)` vs `sitofp(bval)` | `L+0` vs `R+0` where `R` is the decimal spelling of the i64 |
| 1 strnum | field-like left; numeric if looks numeric | `$1` from `printf '%s\n' left \| gawk` vs `R+0` |
| 2 string | always lexical vs `%lld(bval)` | `L""` vs number `R+0` (awk converts the number to a string, then strcmp) |

Important: for kind 2, gawk's number→string uses the **already-rounded
double**, which for exact integers stringifies as a full decimal of that
double (e.g. `2^53+1` → `"9007199254740992"`), **not** the original i64
spelling. Hybrid lexical keeps the exact `%lld` spelling.

## Phase 1 results (summary)

Recorded matrix: `tests/fixtures/plawk_stage_a2d/phase1_gawk_vs_hybrid.md`
Re-run oracle: `tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py`

| Class | Count | Result |
|-------|------:|--------|
| Controls (small) | 7 | **Agree** |
| kind 0/1 at ±2^53 neighborhood, ±INT64, outside-as-left | all | **Agree** (incl. precision loss) |
| kind 2 where `bval` exact in double | all tested | **Agree** |
| kind 2 where `bval` **not** exact in double | **6** | **Disagree** |

### Numeric precision loss is gawk-aligned

Examples (kind 0 and 1 identical story):

| left | bval | sitofp(bval) | hybrid | gawk | agree |
|------|-----:|-------------:|-------:|-----:|:-----:|
| `9007199254740993` | 2^53+1 | 2^53 | 0 | 0 | yes |
| `9007199254740992` | 2^53+1 | 2^53 | 0 | 0 | yes |
| `9007199254740994` | 2^53+1 | 2^53 | 1 | 1 | yes |
| `9223372036854775807` | INT64_MAX | 2^63 | 0 | 0 | yes |
| `9223372036854775808` | INT64_MAX | 2^63 | 0 | 0 | yes |

So the hybrid `sitofp i64 → double` before numeric compare matches plain gawk
double semantics. **That part is not a plawk-only bug.**

### Pinned lexical disagreements (kind 2)

| label | left | bval | hybrid (`%lld`) | gawk (tostring of double) |
|-------|------|-----:|----------------:|--------------------------:|
| `pos_2p53p1_eq_lex` | `9007199254740993` | 2^53+1 | 0 | 1 |
| `pos_2p53_vs_2p53p1_lex` | `9007199254740992` | 2^53+1 | -1 | 0 |
| `neg_2p53p1_eq_lex` | `-9007199254740993` | -(2^53+1) | 0 | 1 |
| `imax_eq_lex` | `9223372036854775807` | INT64_MAX | 0 | -1 |
| `imax_vs_imaxm1_lex` | `9223372036854775807` | INT64_MAX-1 | 1 | -1 |
| `left_2p63_vs_imax_lex` | `9223372036854775808` | INT64_MAX | 1 | 0 |

Mechanism: hybrid strcmp against exact i64 decimal; gawk strcmp against the
decimal of `double(bval)` (e.g. INT64_MAX → `"9223372036854775808"`).

## Decision

**Do not port in this PR.** Decision rule: disagreement on aligned kind-2
cases at the requested ±2^53 / ±2^63 neighborhood values → owner chooses
semantics; agent must not pick silently.

No demonstrated buffer-truncation / UB defect that would force a body rewrite
for safety (contrast A2c).

## Options for owner (future A2d port PR)

1. **Port hybrid body byte-identical** (32-byte `%lld` lexical; `sitofp`
   numeric). Document the six kind-2 divergences as intentional
   “exact-i64 lexical spelling vs gawk double-tostring” gaps. Matches PLAWK’s
   typed i64 operand; diverges from plain gawk on string-vs-huge-int cells.

2. **Port numeric path as-is; change lexical** to format `sitofp(bval)` via
   A2b `@wam_awk_num_text` (or equivalent integer-of-double decimal) so kind-2
   matches gawk. Document a deliberate hybrid deviation (exact diff). Loses
   exact i64 lexical spelling.

3. **Split / narrow the API** (e.g. only emit/use cmp_int when the left kind
   is numeric/strnum; refuse or route kind-2 through a different helper).
   Larger design change.

4. **Defer indefinitely** and keep relying on `@wam_strnum_cmp_double` after
   an explicit i64→double at the call site (callers absorb `sitofp`; lexical
   then follows A2c/gawk). May duplicate conversion and still need a typed
   entry for exact `%lld` keys elsewhere (`@wam_intern_i64_decimal` is still
   deferred).

**Recommendation (non-binding):** Option 1 if PLAWK call sites for cmp_int
are predominantly kind 0/1 (the documented `strnum CMP <integer literal>`
shape) and kind-2 huge-int cells are rare; Option 2 if gawk lexical parity
for string-vs-integer is a hard requirement.

## Explicitly not in this PR

- No `templates/targets/llvm_wam/runtime/awk_strnum_cmp_int.ll.mustache`
- No `emit_awk_strnum_cmp_int_runtime` option / `llvm_awk_*_runtime_ir/1`
- No changes to `wam_llvm_target.pl` emission, default LLVM/PTX, CI port step
- No slices, SV, fields, assoc, dispatcher, main strtod/print changes

## Next deferred stage (after owner decision)

- Conditional A2d **runtime** port of `@wam_strnum_cmp_int` only (A2c pattern:
  opt-in, prerequisites auto-spliced, no libc redeclares, fail-closed CI).
- Then typed **slice** comparisons (still deferred).
