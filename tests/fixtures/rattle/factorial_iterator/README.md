# Factorial iterator proof archive

This fixture preserves the 28 December 2026 Rattle library checks for
[`factorial/2`](../factorial.rt) at UnifyWeaver
`6ee4151ecdf88a70c4b4d40949cc6c3c9b891b12`. The
[proof receipt](proof-receipt.md) explains the invariant, the exact toolchain,
the commands and resource limits. The [manifest](manifest.json) records each
input, command, outcome and output digest. Both files are byte copies from
the [reviewed archive](Factorial-iterator-6ee4151ec.zip), which also contains
the raw logs, proof sources and historical sandbox scripts. Nothing runs on
checkout or as part of the regular target tests.

## What was checked

For `0 ≤ n ≤ 20`, the original `#[partial]` function passed Rattle's library
theorem and typing checks with additional spec lemmas and proof files.
The postcondition holds when the function returns. The generator emits
the original definitions, not the extra proof files. A separate `#[total]`
copy passed with a decreasing measure of `n − k` for `k` completed steps.
The result is subject to Rattle's resource assumptions, including stack
and memory limits. Separate callers checked the two empty-range cases
at 0 and 1. These results cover the archived library functions and callers.
They give no verdict for a linked binary, the generator, other targets or WAM.

| Paths in the ZIP | Result |
|---|---|
| `iter01`, `iter_total` | Partial and total proofs passed |
| `pins_partial`, `pins_total` | Callers at 0 and 1 proved result 1 |
| `iter_add`, `iter_init2`, `iter_21` | Code builds passed. The theorem checker rejected the proofs |
| `br_21`, `br_constant` | Widening the invariant exposed the bound needed for multiplication. A constant measure failed strict decrease |
| `iter00`, `iter_goals` | Deliberately incomplete diagnostics showing generated obligations |

The independent Maraca-PL check reproduced **155 verdict lines** from
`logs/maraca.log` (20 syntax, 20 extended-spec classifications and
115 original-spec classifications). The extended spec declarations
and the total attribute are outside the pinned bounded checker's fragment.
Syntax acceptance does not establish proof or termination. With the original
spec, the partial body matched SWI on 0 through 20. The addition mutant
returned 2 at 1, the altered initializer returned 2 at 0 and the widened
contract admitted multiplication overflow at 21. The independent rewrite
check skipped samples in all ten combinations. The four partial bodies
with the original spec did not match the left-fold rule.

## Check the bytes without running a proof

Run from the repository root with Bash, GNU coreutils and unzip.
The reviewed ZIP contains 90,090 bytes. Its SHA-256 is
`5bb244ed6a0233361099a3d5a6bb1fe74e0438d9a601cfc306d5c2599dbd4c67`.

```bash
set -eu
fixture=tests/fixtures/rattle/factorial_iterator
(cd "$fixture" && sha256sum -c SHA256SUMS)
BUNDLE="$(mktemp -d)"
export BUNDLE
unzip -q "$fixture/Factorial-iterator-6ee4151ec.zip" -d "$BUNDLE"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
cmp "$fixture/manifest.json" "$BUNDLE/manifest.json"
cmp "$fixture/proof-receipt.md" "$BUNDLE/README.md"
cmp tests/fixtures/rattle/factorial.rt "$BUNDLE/iter01/src/lib.rt"
cmp tests/fixtures/rattle/factorial_specs.antt "$BUNDLE/reference/Lib.antt"
```

The inner checksum list covers the manifest and its 82 files. The
manifest's `archive_sha256` identifies the earlier **generation corpus**.
Use the outer checksum list here for the iterator ZIP. Inspect
`iter01/proofs/Lib.antt`, `iter_total/proofs/Invariants.antt` and
`logs/*.theorem.log` in the extracted directory to review the evidence.

## Optional bounded replay

Use the same shell, SWI-Prolog 9.2.9 and a checkout of the pinned
Maraca-PL submodule at `be212771914a232ea6ddd5fb3f855a9f14e2af3b`.
For historical reproduction use the UnifyWeaver revision above.
The comparison excludes timing counters. The Prolog command alone
does not assert that each verdict matched.

```bash
test "$(git -C tests/rattle_check/maraca-pl rev-parse HEAD)" = be212771914a232ea6ddd5fb3f855a9f14e2af3b
swipl -q -g "getenv('BUNDLE',D),directory_file_path(D,'maraca.pl',P),consult(P),study" \
  -t halt tests/test_rattle_target.pl > "$BUNDLE/replayed.txt"
sed '/Command being timed/,$d' "$BUNDLE/logs/maraca.log" > "$BUNDLE/expected.txt"
test "$(wc -l < "$BUNDLE/expected.txt")" -eq 155
cmp "$BUNDLE/expected.txt" "$BUNDLE/replayed.txt"
```

The historical proof wrappers assume a prepared sandbox with the pinned
community compiler and a warm Bazel cache. They contain absolute sandbox
paths. Use the receipt for the original layout and keep any replay logs
separate from the archived files. No compiler or cache is bundled.
