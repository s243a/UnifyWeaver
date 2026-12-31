# Total square-add fold: bounded private proof fixture

**Research only.** The existing canonical partial sidecar and its defaults
stay byte-identical. The total variant is an isolated derived package;
it does not extend `rattle_fold_package/4` to accept a total function.
It is not theorem admission.

The exact input comes from the pinned prior `sq_fixed` archive
and all six hashes are enforced. When `--fresh-partial` is provided,
the newly emitted six-file package must also equal those bytes.
The already-checked partial proof uses a distinct square and addition
range obligation, both independent of termination. The total experiment
changes only `#[partial]` to `#[total]` in source and adds
`loop-item-measure = λ now. length now.item-iterator;` to the
existing invariant, using the existing `native.List` import.
The latter is the exact measure shape accepted for previous add/sub/product
folds. The remaining-suffix length decreases on each iterator yield under
Rattle's modeled iterator contract. The invariant, specification, square
bound, result proof and the other arithmetic obligations are unchanged.

## Derive and verify

From the repository root (pinned reviewed #4726 tree), supply a new
destination path. In the fresh case generate the original partial by the
public sidecar API from the `RATTLE_TARGET.md` command with
`PI = sum_squares/3`. Then:

```sh
python3 tests/fixtures/rattle/sum_squares_total/emit.py NEW_DEST --fresh-partial FOLD_DIR
(cd NEW_DEST && sha256sum -c SHA256SUMS)
python3 tests/fixtures/rattle/sum_squares_total/test_emit.py
export BUNDLE=/absolute/path/to/NEW_DEST
swipl -q -g "consult('tests/fixtures/rattle/sum_squares_total/replay.pl'),total_square_replay" \
  -t halt tests/test_rattle_fold_sidecars.pl
```

Without `--fresh-partial`, the archive anchor is sufficient for
isolated package derivation; the manifest distinguishes these two
sources. The replay uses the pinned Maraca submodule, verifies the exact
partial API output and rejection of total source by the production sidecar
API, then checks all five source/proof files per package. Seven concrete
inputs cover empty, sign, square and addition boundaries, including a
second-iteration overflow. Only the ordinary partial spec is classified;
total packages return `not_in_fragment(attribute(total))` and the full
partial proof module returns `not_in_fragment(specs_declaration)`.
All re-emissions state `native_status: not_run` regardless of
historical or future independent native results.

The four packages have fresh directory names but all retain the same
`sum_squares` build target, crate and predicate:

| Package | Diff from positive total | Expected, not a recorded result |
|---|---|---|
| sqtot_length_20261230 | none | code build and library proof accept: nonempty contracts, theorem, typing |
| sqtot_const_20261230 | length → 0, all other bytes unchanged | code build passes; RattleTheorem rejects strict decrease (e.g. 0 < 0 on one yielded item) |
| sqtot_goals_20261230 | answers omitted, all other bytes unchanged | code build passes; RattleTheorem exposes actual total goals |
| sqtot_partial_anchor_20261230 | partial attribute; measure removed | exact prior partial anchor (optional replay) |

A constant-measure failure refutes the proposed decrease proof, not
the actual program's termination. A fail at setup, code generation or
contracts is not the intended theorem-stage negative. Neither syntax
checks nor finite arithmetic classifications establish totality.
Only a successful native library proof can establish the checked
termination obligations in that specific Rattle semantics and execution
model, conditional on the declared precondition and trusted core.

## Independent native replay protocol

Use the prior qualified isolated warm worker, exact source/archive pins,
toolchain and module lock, cgroup guards, one job, 120 s command cap,
1400m JVM, no fetch/network in actions and preflight no-op core cache.
Stop if cache identity, available memory/disk, compiler identity or
telemetry differs. Copy variant package directories fresh (no replacement)
and preserve exact effective flags, all exits, actual stages, full logs and
output artifact digests. First code-only, then default library for
length and constant. Omitted-answer diagnostic next; optional partial
anchor if budget permits. Record all diagnostics, even unexpected ones.
Require actual theorem-stage rejection for a negative verdict, and
do not treat a stale theorem artifact as acceptance.

The unofficial community 0.2.0 compiler, cached core and explicit
`--untracked` remain experimental. Even a passing total proof is not
authenticated default-build provenance, resource/stack safety,
machine-code or linked-binary equivalence, WAM correctness, ABI
certification, or trusted theorem admission.
