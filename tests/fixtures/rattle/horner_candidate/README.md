# Horner digit-fold candidates (research only)

The existing factorial, sum, multiplication and square-add iterator archives
already include native totality experiments. This isolated candidate adds
a non-commutative accumulator-dependent step, `acc = acc * 10 + item`.
It is not a new production sidecar, theorem admission, or a claim of
machine-code correctness. The ordinary Horner source and prefix definition
are unchanged and pinned by hash.

The invariant reuses the existing Fold state: the original input is the
processed prefix concatenated with the iterator remainder, the accumulator
is the mathematical fold of that prefix, and the original safety predicate
holds for the remainder. A native-checked square-add proof motivates the
candidate proof shape; those results do not transfer to Horner. The flat
three-field conjunction supplies the current accumulator bound, intermediate
product bound, and residual prefix condition (projections 0, 1, 2).
In particular, the multiplication and subsequent addition must fit
separately; the residual condition establishes the next running value.

For example, the seed `922337203685477581` with item `-3` has a fitting
mathematical final value (MAX), but the intermediate product overflows.
The symmetric negative seed and item `2` also expose the missing guard.
The boundary seed `922337203685477580` permits its product but item 8
overflows addition. Later-iteration witnesses prevent conflating initial
seed safety with all-step safety.

The total candidate changes exactly the attribute and adds the
`native.List.length` of the remaining iterator as a decreasing measure.
No bound on the list's length is imposed by the supplied contract. This is
a candidate termination proof in Rattle's model, not a resource guarantee.

## Derive and check the bytes

From an LF checkout at the reference or later unchanged pinned sources:

```sh
python3 tests/fixtures/rattle/horner_candidate/emit.py --repo . --out NEW_DIR
(cd NEW_DIR && sha256sum -c SHA256SUMS)
python3 tests/fixtures/rattle/horner_candidate/test_emit.py
export BUNDLE=/absolute/path/to/NEW_DIR
swipl -q -g "consult('tests/fixtures/rattle/horner_candidate/replay.pl'),horner_candidate_replay" -t halt tests/test_rattle_fold_sidecars.pl
```

The latter requires SWI-Prolog and the pinned Maraca submodule. It checks
actual registry bytes, refusal by the production proof-sidecar API, five
syntax results per package and 14 bounded input verdicts per view/package.
It checks the Prolog mathematical result as well. The full spec introduces
extended declarations beyond the bounded checker. A total attribute also
lies outside that checker. These are syntax and bounded classifications
only. The pure Python checks enforce deterministic variant differences,
arithmetic witnesses, upstream hashes, manifest integrity and refusal to
overwrite an output directory, not successful proof execution.

## Native handoff (all expected, not observed)

Each package is a fresh directory with the same crate/target name `horner`.
Use a qualified isolated warm native worker, the previously pinned unofficial
community 0.2.0 toolchain, upstream 3237c149, Bazel 9.3.1 and unchanged module
lock, one job, existing memory guards, no fetch/network actions, command
timeouts, and core cache checks. Preserve all exits, logs, stages, effective
flags and output hashes. No compiler or cache is bundled.

| Package | Expected native behavior |
|---|---|
| `horner_goals_20261231` | First diagnostic: code accepted, theorem exposes actual goal names, including totality. |
| `horner_partial_20261231` | Candidate explicit arithmetic proofs and result invariant accept, with original partial source. |
| `horner_total_20261231` | Same, plus strict decrease and termination obligations under the declared precondition. |
| `horner_const_20261231` | Only total measure changed to zero, theorem rejection for strict decrease if positive passes. |
| `horner_drop_mul_20261231` | Remove intermediate multiplication bound, adjust projections and omit that answer; expect multiplication goal open, not a setup/contracts failure. |

The diagnostic is intentionally first: generated Horner goal names are not
yet observed and must be verified before interpreting candidate outcomes.
Stop and report a setup/contract/goal-shape failure; it is not the requested
negative or proof result. New emissions always record
`native_status: not_run` regardless of subsequent archived replays.
Native outputs must be freshly produced, not inferred from file existence.

The unofficial compiler, cached core and any explicit `--untracked` are
research constraints. Even a successful native check is not authenticated
default-build provenance, source-to-target equivalence, resource/stack
safety, linked-binary/WAM/ABI correctness, or trusted theorem admission.
