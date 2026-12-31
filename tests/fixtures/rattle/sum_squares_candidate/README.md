# Sum-of-squares left-fold proof research archive

This inert research fixture is not a trusted admission path. At the
archival revision (`1b97aa34109a970e850fe28e10cc51086666eae7`),
`rattle_fold_package/4` refused this composite step; no default,
runtime, golden, tool pin or CI behavior changed. A later explicit
opt-in emission path is described in the [target guide](../../../../docs/RATTLE_TARGET.md#opt-in-proof-sidecars-for-partial-left-folds).
It does not change this historical evidence. The [native evidence
ZIP](Sum-squares-native-d2a844a9.zip) (2,032,838 bytes, SHA-256
`c0261e938f0b5c3d66e1b002f400d50426c4e0c9fab64343e4376be5f7a50ffd`)
preserves both the original failed candidate and corrected successful partial
library check, together with diagnostic and focused mutant runs. The
[receipt](proof-receipt.md) and [native index](native-index.json) are exact
copies of ZIP members. They preserve historical private status and paths.

| Historical revision | Commit | Tree |
|---|---|---|
| Reference main | `84a61d23917affd0afb9849ec99524a82b0a030d` | `b7f8ba53fe9cad27706e2b513793e3dbeda3b9e6` |
| Original research candidate | `ed9cb650afc6256dd67b946dad39781e375a5d74` | `1bf8598b1b8beb72cd6c34191eb7c6d6faa9b183` |
| Corrected candidate | `d2a844a9384141f3fdde4875b05715efcb8cc42d` | `c2179e80a8cd8a598b3956c81e10c0ef9d6971e5` |

No native Rattle check had run when the original research candidate was
emitted. Its later native run failed at RattleContracts because the
nonempty prefix proof is a flat three-field product. The correction uses
`h.1` for the square bound and `h.2` for the residual predicate
(`h.0` is the current accumulator bound); it also updates the mutation
patterns in the research generator. The original source, golden
specification, shared Fold and proof consumer are unchanged. The corrected
six-file package `variants/sq_fixed` then passed the historical partial
library check. The generator always labels fresh output
`native_status=not_run`, including re-emissions of these bytes; its
historical result belongs to the separate archive, not the new output.

## Two-step safety

The generated [partial function](../sum_squares.rt) iterates a shared i64
slice starting at the seed and evaluates `acc += item * item`.
The [original prefix condition](../sum_squares_specs.antt) requires three
pieces at each nonempty suffix: Fits on the accumulator, Fits on the
square and the residual predicate on the next accumulator and rest.
Empty suffix requires Fits on the final accumulator.

The corrected adapter exposes `peel`, `square` and `current`.
It instantiates the unchanged `Fold.Law` with the pair
`Fits 64 (x *ℤ x) × Fits 64 (op a x)`. The first proof is the square
projection; the second is current on the residual tail. This requires no
arithmetic commutativity, associativity or cancellation. The shared
`Fold.State/start/advance/finish` track the processed front and residual
suffix using the existing list lemmas.

The omitted-answer diagnostic `sq_diag` on the corrected adapter reached
RattleTheorem and confirmed five generated obligations. Its actual
`overflow_mul-acc` and `overflow_add-acc` goals require respectively the
square and the sum of the pre-update accumulator with the square. Only
after those goals does the context contain the updated machine
accumulator equality. Init, invariant preservation and returns are
separate goals. The original source-derived name hypotheses are thus
resolved for this exact package; see `logs/sq_diag.theorem.log` in the ZIP.

## Recorded outcomes

All 18 code-only builds passed. Of the 18 default library builds, one
passed, eight stopped at contracts, four omitted-answer diagnostics
exposed theorem obligations and five targeted negative probes were
rejected at the theorem stage. There were 38 guarded invocations
including two preflight checks.

All seven **original** generated packages (`sq_candidate`,
`sq_wrong_projection`, `sq_drop_square`, `sq_wrong_op`,
`sq_wrong_group`, `sq_wrong_seed`, `sq_goals`) stopped at
RattleContracts. All but the weakened-square variant encountered one
or both projection errors; `sq_drop_square` had the correct
two-field residual projection for the weakened predicate, but its tactic
could not supply the square bound. These do not establish the intended
theorem-stage negative results. The corrected generator's output and
the focused scaffolds are separate from those historical original runs.

| Corrected or focused package | Actual native result |
|---|---|
| `sq_fixed` | code and default library succeeded; contracts, theorem and typing artifacts nonempty |
| `sq_diag`, `sq_diag_op`, `sq_diag_group`, `sq_diag_seed` | RattleTheorem diagnostic, answers omitted |
| `sq_bad_projection` | RattleContracts type mismatch, accumulator evidence instead of square |
| `sq_probe_projection` | RattleTheorem proof-type mismatch for the valid program |
| `sq_probe_drop` | RattleTheorem, only overflow_mul-acc unanswered with weaker safety predicate |
| `sq_bad_op` | RattleTheorem subtraction range and update equality rejected, after adapting the answer name to overflow_sub-acc |
| `sq_bad_group` | RattleTheorem changed addition, multiplication and update equality rejected |
| `sq_bad_seed` | RattleTheorem initializer type mismatch: pos 0 versus supplied seed |

The focused packages retain the corresponding mutant code and relevant
contract. Their additional proof-only scaffolds are reconstructed by
`scaffolds.py` in the ZIP. A failure to find a proof alone is not a
counterexample. Distinct exact-integer witnesses include:
- `3037000499² = 9223372030926249001` fits;
  `3037000500² = 9223372037000250000` does not.
  `i64::MIN + 3037000500² = 145474192` fits despite the intermediate overflow.
- MAX and [1] has a fitting square but overflowing addition.
- Seed 7 and [2,3] should give 20; subtraction gives -6.
  Seed 1 and [2] should give 5; regrouping gives 6.
  Seed -7 and [] should give -7; zero initialization gives 0.

| Corrected positive output | Bytes | SHA-256 |
|---|---:|---|
| contracts | 266490 | `ff2468c6f2fd23ef436a59a21193eecdfe9032a6ebaab66122778c7f2f1dc4ac` |
| theorem | 1455748 | `249a80b0483567b374b428aa94bd93e370701640e1b0dbda4527c2f1b967d72c` |
| typing | 1643013 | `4b98734f3d29f1858d606d84938121847d85f0814f30484e77f0e2b970891953` |

The official source revision identified by the unofficial community
toolchain is anthropics/rattle `3237c1496bb7566637d2bacf51c67d8c984d4e56`.
The pinned compiler and cached core were reused; `--untracked` was
visible. This is experimental evidence, not authenticated default-build
provenance or trusted theorem admission. The receipt gives full binary
pins, limits and commands. The result concerns the exact partial library
and arithmetic obligations under the supplied contract on return, not
termination, linked executables, ABI, compiler, generic codegen
equivalence, WAM, stack or memory availability. CI does not run the
native proofs.

## Lightweight archive and deterministic re-emission

From repo root on an LF checkout with Bash, GNU coreutils, Python 3 and
unzip:

```bash
set -eu
D=tests/fixtures/rattle/sum_squares_candidate
(cd "$D" && sha256sum -c SHA256SUMS)
R="$(mktemp -d)"
unzip -q "$D/Sum-squares-native-d2a844a9.zip" -d "$R/evidence"
(cd "$R/evidence" && sha256sum -c SHA256SUMS && python3 -B verify.py)
cmp "$D/proof-receipt.md" "$R/evidence/README.md"
cmp "$D/native-index.json" "$R/evidence/index.json"
export BUNDLE="$R/corrected"
python3 "$D/emit.py" --repo . --out "$BUNDLE"
cmp "$D/corrected-manifest.json" "$BUNDLE/manifest.json"
python3 -B "$D/oracle.py" --repo . --bundle "$BUNDLE" \
  --observed "$R/evidence/minimal.log"
python3 -B "$R/evidence/scaffolds.py" "$BUNDLE" "$R/variants"
diff -qr "$R/evidence/variants" "$R/variants"
```

The archive verifier checks 190 inner checksums, 189 indexed payloads,
18 packages and 38 guarded runs. The original generator manifest
SHA-256 `7e4de65601962090de7fe8194ac0ce746640bf17a8bec790651b148e72bf2e86`
is preserved inside the native ZIP. The
[corrected manifest](corrected-manifest.json) SHA-256
`4bc2401585c171b0d987c283f7bc67022981358085449edf989f81a9efcbeac3`
is separate evidence, regenerated from the reviewed correction during
archival preparation, not an original ZIP member. The generator verifies
its four pinned inputs and refuses existing output directories. The
oracle verifies all 50 generated payloads and compares all 119 ordered
minimal-spec classifications. Reconstructed focused variants comprise
66 files, all byte-identical to the archive. None of these commands
invokes Rattle.

## Optional existing entry point replay

This historical replay explicitly tests that the then-current sidecar
emitter refused the composite source. Run it in a scratch checkout of
the archival revision `1b97aa34109a970e850fe28e10cc51086666eae7`,
not in a later checkout with opt-in square emission. With SWI-Prolog 9.2.9
and the pinned Maraca checkout, repeat the lightweight commands above in
that checkout to set `R`, `D`, and `BUNDLE`, then in the same shell:

```bash
test "$(git -C tests/rattle_check/maraca-pl rev-parse HEAD)" = be212771914a232ea6ddd5fb3f855a9f14e2af3b
swipl -q -g "consult('$D/replay.pl'),square_candidate_replay" \
  -t halt tests/test_rattle_fold_sidecars.pl > "$R/maraca.log"
cmp "$R/evidence/maraca-fix.log" "$R/maraca.log"
sed -n 's/^minimal|//p' "$R/maraca.log" > "$R/minimal.log"
python3 -B "$D/oracle.py" --repo . --bundle "$BUNDLE" --observed "$R/minimal.log"
swipl -q -g run_sidecar_tests -t halt tests/test_rattle_fold_sidecars.pl
```

Recorded Maraca replay: one ordinary generation/refusal check, 35
syntax successes, 119 supported minimal bounded rows, and 119 extended
rows outside the fragment (274 lines total). Syntax and bounded checking
are not AnTT elaboration or Rattle theorem checking. For a future native
replay, use the archived receipt and qualified warm isolated sandbox;
do not interpret the original diagnostic's contract rejection as an
unanswered theorem obligation.
