# Shared-slice multiplication proof archive

The [reviewed ZIP](Product-fold-32c1bc01b.zip) preserves historical Rattle
library checks at UnifyWeaver `32c1bc01b847ee6ecc464e45ba3f214af65ff96e`.
Its 113,499 bytes have SHA-256
`083ecc0213e8955bc1609c517b1f99f3d0ae9df43472f804b53cb3608f150436`.
The [receipt](proof-receipt.md), [manifest](manifest.json) and
[Maraca handoff](MARACA.md) are exact copies of ZIP members. References
there to private status, pending review, paths and opt-in support describe
the original experiment. This directory is inert. CI does not run the proofs.

## What the checks cover

The original [partial function](../mul_fold.rt) and
[PrefixProductsFit definition](../mul_fold_specs.antt) are preserved.
The extra proof files track a processed prefix and the remaining slice.
The residual predicate on the tail establishes that the **next** product
fits in i64. A fitting final product alone would allow MAX with [2, 0]
and MIN with [−1, 0], which both overflow before reaching zero.

All ten packages built in the code-only group. The library theorem
checks had the following outcomes under the pinned community toolchain.

| Package | Recorded result |
|---|---|
| `mp_mul` | Generated partial source passed multiplication safety and the forward fold result on return |
| `mp_total` | Separate total copy passed with strict decrease of the remaining slice length |
| `mp_missing`, `mp_wrong` | Missing or mistyped safety evidence rejected for a valid program |
| `mp_final`, `mp_init`, `mp_op`, `mp_result` | Final-only safety, zero initialization, addition and returning the seed rejected. The receipt gives concrete witnesses |
| `mp_const` | Constant measure failed strict decrease |
| `mp_goals` | Omitted answers exposed six obligations for inspection |

Failure to prove a goal alone gives no counterexample. The total copy
adds a termination claim under the model. Neither check certifies a linked
executable, ABI, compiler, generator, WAM or resource availability.

## Lightweight replay

From the repository root on an LF checkout with Bash, GNU coreutils,
unzip and Python 3, check the four outer files, 107 inner checksums,
106 manifest entries and ten re-emitted packages.

```bash
set -eu
fixture=tests/fixtures/rattle/product_iterator
(cd "$fixture" && sha256sum -c SHA256SUMS)
export BUNDLE="$(mktemp -d)"
unzip -q "$fixture/Product-fold-32c1bc01b.zip" -d "$BUNDLE"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS && python3 verify.py)
cmp "$fixture/manifest.json" "$BUNDLE/manifest.json"
cmp "$fixture/proof-receipt.md" "$BUNDLE/README.md"
cmp "$fixture/MARACA.md" "$BUNDLE/MARACA.md"
cmp tests/fixtures/rattle/mul_fold.rt "$BUNDLE/mp_mul/src/lib.rt"
cmp tests/fixtures/rattle/mul_fold_specs.antt "$BUNDLE/reference/mul_fold_specs.antt"
cmp src/unifyweaver/targets/rattle_fold/Fold.antt "$BUNDLE/mp_mul/specs/Fold.antt"
```

In the same shell with SWI-Prolog 9.2.9 and the pinned Maraca-PL checkout,
compare all 405 rows. These comprise 45 syntax checks and 360 classification
requests. Of those requests, 140 have bounded verdicts and 220 are outside
the checker fragment due to extended declarations or the total attribute.

```bash
test "$(git -C tests/rattle_check/maraca-pl rev-parse HEAD)" = be212771914a232ea6ddd5fb3f855a9f14e2af3b
swipl -q -g "getenv('BUNDLE',D),directory_file_path(D,'maraca.pl',P),consult(P),study" \
  -t halt tests/test_rattle_target.pl > "$BUNDLE/replayed.txt"
test "$(wc -l < "$BUNDLE/replayed.txt")" -eq 405
cmp "$BUNDLE/logs/maraca.log" "$BUNDLE/replayed.txt"
```

These checks do not invoke the Rattle theorem checker. The independent
archive review checked the recorded data without rerunning SWI or Rattle.
For the original generation and proof commands use the historical revision
and the warm sandbox described in the receipt.
