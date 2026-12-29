# Symbolic slice sum proof archive

The [reviewed ZIP](Sum-iterator-09cdd2a1e.zip) preserves the Rattle library
checks for [test_sum/3](../test_sum.rt) at UnifyWeaver
`09cdd2a1efd4e0629bdac17fa8dac4ddd8e80f77`. Its 107,326 bytes have SHA-256
`a459c48dca2449a612d1a420ad05104653fede96fe6938fc6018a9e2e5c6529a`.
The [receipt](proof-receipt.md), [manifest](manifest.json) and
[Maraca handoff](MARACA.md) are exact copies of ZIP members. The archive
includes sources, proof files, logs, commands and historical sandbox wrappers.
Regular tests and CI do not run these proofs.

## Scope

The input slice has no added length bound. The original `PrefixSumsFit`
requires every running total, including the seed, to fit in i64. At each
iteration the input splits into a processed prefix and the remaining slice.
The accumulator is the forward fold of the prefix. Transferring the safety
predicate to the tail proves the next addition fits.

| ZIP package | Recorded result |
|---|---|
| `sum00` | Code built. The default tactic left overflow and return goals open |
| `sum02` | Generated partial body with proof sidecars passed addition safety and the postcondition on return |
| `sum_length` | Separate total copy passed with strict decrease of the remaining slice length |
| `sum_pins` | Three total callers passed. The witness proves MAX with [1, −1] has a fitting final sum and an overflowing intermediate |
| `sum_init`, `sum_final`, `sum_const` | Code built. Theorem checks left initialization, addition safety and decrease open respectively |
| `sum_false` | Code built. The theorem checker rejected the claim that MAX + 1 fits |

The open goals alone establish no counterexample. See the receipt for the
witnesses and diagnostic attempts, including the wrong type of length in
`sum_total`. The total proof establishes termination and nonpanic for admitted
inputs under Rattle's model. It gives no guarantee against stack or memory
exhaustion. The checks cover these libraries with extra proofs. They do not
certify a linked binary, the generator, WAM or the compiler distribution.

## Lightweight integrity check

From the repository root on an LF checkout with Bash, GNU coreutils,
unzip and Python 3, verify the outer files and the 95 inner checksums.
The bundled verifier also checks the 94 manifest entries and recorded
relationships without invoking Rattle.

```bash
set -eu
fixture=tests/fixtures/rattle/sum_iterator
(cd "$fixture" && sha256sum -c SHA256SUMS)
export BUNDLE="$(mktemp -d)"
unzip -q "$fixture/Sum-iterator-09cdd2a1e.zip" -d "$BUNDLE"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS && python3 verify.py)
cmp "$fixture/manifest.json" "$BUNDLE/manifest.json"
cmp "$fixture/proof-receipt.md" "$BUNDLE/README.md"
cmp "$fixture/MARACA.md" "$BUNDLE/MARACA.md"
cmp tests/fixtures/rattle/test_sum.rt "$BUNDLE/sum02/src/lib.rt"
cmp tests/fixtures/rattle/test_sum_specs.antt "$BUNDLE/reference/test_sum_specs.antt"
```

## Optional bounded replay

With the same shell, pinned submodule and SWI-Prolog 9.2.9, compare all
120 lines. An independent replay matched 20 syntax results and 100 input
classifications. Of those classifications, 30 were supported and 70 were
outside the checker fragment because of extended declarations or the total
attribute. Syntax acceptance and bounded examples give no theorem verdict.

```bash
test "$(git -C tests/rattle_check/maraca-pl rev-parse HEAD)" = be212771914a232ea6ddd5fb3f855a9f14e2af3b
swipl -q -g "getenv('BUNDLE',D),directory_file_path(D,'maraca.pl',P),consult(P),study" \
  -t halt tests/test_rattle_target.pl > "$BUNDLE/replayed.txt"
test "$(wc -l < "$BUNDLE/replayed.txt")" -eq 120
cmp "$BUNDLE/logs/maraca.log" "$BUNDLE/replayed.txt"
```

For historical reproduction use the revision above. Paths in the receipt
and handoff refer to the extracted ZIP and the original sandbox layout.
The proof wrappers assume a warm cache and the pinned community toolchain.
Neither is bundled.
