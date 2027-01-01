# PLAWK Stage A2d -- Investigation: `@wam_strnum_cmp_int`

**Stage:** A2d Phase 1 (investigation) + Round 1 revise
**Status:** Owner chose **Option 2** (see `PLAWK_STAGE_A2D_RUNTIME_PORT.md`).
**Evidence scope:** **Helper-level only.** This note and
`tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py` drive the
hybrid *helper body* extract directly. There is no PLAWK-on-`main` emitter
call site of `@wam_strnum_cmp_int` to quote. **Distinct** from the hybrid
field route `@wam_atom_field_strnum_cmp_int` (`fields.ll.mustache`), which
wraps field extract + optional fast i64 parse and only calls
`@wam_strnum_cmp_int` on its slow path with kind=1 -- that route is a
**separate** field helper and must not be conflated with this helper
characterization.

The plunit file `tests/core/test_wam_llvm_awk_strnum_cmp_int_investigation.pl`
(4 tests) is a **local characterization receipt** only -- it is **not** in the
hosted A2d CI step (that step runs the larger port suite alone).

**Depends on:** Stage A2c on `main` (merge `aced29de9f35c95219a57796b3bf5beab66a7950`).

Reproduce:

```bash
python3 tests/fixtures/plawk_stage_a2d/compare_gawk_vs_hybrid_cmp_int.py
# expect: CHARACTERIZATION_OK, PINNED_DISAGREE_COUNT=7, RHS_ALIGN_OK lines
```

## Exact pins

| Ref | Full SHA |
|-----|----------|
| Original investigation base | `ca400b0c4912cd9e4896947086a0efbead6f91c0` |
| Hybrid reference | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Recorded gawk | GNU Awk 5.2.1 (no `-M`; `LC_ALL=C`) |

## Hybrid body (extract)

Fixture: `tests/fixtures/plawk_stage_a2d/hybrid_awk_strnum_cmp_int.ll`

- Numeric: `strtod(as)` fcmp `sitofp(bval)`
- Lexical: `snprintf(buf, 32, "%lld", bval)` then `strcmp`
- Buffer audit: `%lld` of i64 needs <=21 bytes (`INT64_MIN`); **32 is safe** (no A2c-style truncation). Format ABI `%lld` is correct for i64.

## Operand alignment / RHS provenance (Round 1)

Plain gawk (no `-M`) has no i64 number type. Aligned probes for the i64-shaped
RHS decimal:

| Probe | How RHS enters | `typeof(RHS)` | tostring of `2^53+1` |
|-------|----------------|---------------|----------------------|
| `plus0` | `("9007199254740993")+0` | `number` | `9007199254740992` |
| `lit` | real decimal literal in program text | `number` | `9007199254740992` |
| `arith` | `9007199254740992 + 1` | `number` | `9007199254740992` |

All three agree on the lexical cell `"9007199254740993" ? RHS` -> **1**.
Field left `typeof`: numeric-looking -> `strnum`; `9007199254740992x` / `abc` -> `string`.

## Results (revised wording)

**The numeric branch agrees** with plain gawk (kind 0, or kind 1 when
`@wam_looks_numeric` is true), including `sitofp` precision loss past `2^53`
and near `+/-2^63`.

**Lexical-path divergences** (hybrid exact `%lld` vs gawk tostring of the
rounded double) apply to:

- kind 2 (string literal), and
- kind 1 when `@wam_looks_numeric` is false

### Pinned hybrid-vs-gawk disagreements (`PINNED_DISAGREE_COUNT=7`)

| label | kind | left | bval | hybrid | gawk |
|-------|-----:|------|-----:|-------:|-----:|
| `pos_2p53p1_eq_lex` | 2 | `9007199254740993` | 2^53+1 | 0 | 1 |
| `pos_2p53_vs_2p53p1_lex` | 2 | `9007199254740992` | 2^53+1 | -1 | 0 |
| `neg_2p53p1_eq_lex` | 2 | `-9007199254740993` | -(2^53+1) | 0 | 1 |
| `imax_eq_lex` | 2 | `9223372036854775807` | INT64_MAX | 0 | -1 |
| `imax_vs_imaxm1_lex` | 2 | `9223372036854775807` | INT64_MAX-1 | 1 | -1 |
| `left_2p63_vs_imax_lex` | 2 | `9223372036854775808` | INT64_MAX | 1 | 0 |
| `pos_2p53_x_vs_2p53p1_strnum_nonnum` | 1 | `9007199254740992x` | 2^53+1 | -1 | 1 |

Discriminator: exact decimal `"...992x"` vs `"...993"` -> -1; vs rounded `"...992"` -> +1.
Ordinary nonnumeric control `9x` vs `9` **agrees** (both lexical against `"9"`).

Full matrix: `tests/fixtures/plawk_stage_a2d/phase1_gawk_vs_hybrid.md` (regenerate via the oracle).

## Owner decision

**Option 2 (chosen):** keep numeric `sitofp` semantics; make lexical follow
gawk by routing through A2c `@wam_strnum_cmp_double` after one `sitofp` (no
new formatter). See `docs/design/PLAWK_STAGE_A2D_RUNTIME_PORT.md`.

Options considered but not chosen: (1) port hybrid `%lld` byte-identical with
documented lexical divergence; (3) narrow API; (4) defer.
