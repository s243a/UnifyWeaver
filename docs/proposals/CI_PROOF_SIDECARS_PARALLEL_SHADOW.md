# Parallel shadow experiment for isolated proof sidecars

Status: private candidate for review, not wired into CI. Base: `d4ed59039863f7a1a5742af916f9733880c1cf43`.

## Decision requested

Review one additional, independently identified **offline** selection experiment. Do not
replace `scripts/ci/ci_plan.py`, activate skipping, or count this experiment as evidence for
the unchanged seven-day trial. The current planner's earliest evaluation remains
6 January 2027 at 15:51:41 UTC. This proposal adds no workflow or required-check change.

## Why this slice

The current policy recognizes Rattle sidecars, but not the opt-in Lean/AnTT sidecar
modules or their inert research fixtures. Unrecognized paths select all checks, including
three expensive circuit jobs unrelated to those namespaces. In a retrospective sample of
20 completed PR-run reports, the existing policy narrows 3 runs. This experiment would
narrow 9, adding 79 hypothetical logical-check omissions over six already-completed runs.
All 79 have successful required-step/exit evidence in their historical workflows,
but only **73/79** are comparable successful checks against the current named-step
inventory. The six historical `leg_rust` runs lack the newer `Run Rust WAM aggregate
result regressions` step and are **incomplete** for that inventory. This is retrospective
projection, not prospective validation or saved runner time.

## Audited dependency boundary

At the pinned base:

- `tests/test_wam_cross_target_conformance.pl:65-100` imports the 13 WAM compiler modules,
  not `lean_sidecars` or `antt_sidecars`. Therefore a WAM compiler edit still selects all
  WAM legs; this experiment does not weaken that rule.
- `wam_circuit_target.pl:80-85` and the circuit dump scripts import `wam_target`, circuit
  modules and SWI libraries. They do not import these proof sidecars or read their fixture
  directories. Python circuit code has no sidecar-directory discovery rule in this tree.
- Lean/AnTT sidecar modules are standalone explicit APIs, not default registry dispatch.
  Their callers and assets live in the corresponding sidecar test/asset namespaces.
- The packaging and registry audits may enumerate repository files. The entire `core`
  check remains selected, including packaging, load-dependency and lazy-loading checks.
- Scala and C# remain selected because their dependencies are not fully traced. F#'s
  kernel step is not treated as F#-only: it also tests C/Rust/Go/Haskell/Elixir/LLVM.

This is a static, literal-reference audit, not a proof against dynamically constructed
paths. Before any future promotion, refresh dependency tracing on the actual workflow and
candidate tree. A new literal external consumer makes this experiment fail full already.

## Candidate behavior

`scripts/ci/ci_plan_proof_sidecars_shadow.py` invokes the current policy first. Only paths
that the baseline rejects solely as **unclaimed** may receive the new classification:

- exact `src/unifyweaver/targets/lean_sidecars.pl` and `antt_sidecars.pl`;
- `src/unifyweaver/targets/lean_sidecar_assets/`;
- `tests/lean_sidecar/`, `tests/antt_sidecar/`, and `tests/fixtures/antt/`.

A scan of the evaluated Git tree refuses narrowing if another non-Markdown file names
those APIs/directories, or if Git cannot establish absence. Internal sidecar namespaces
and this experiment's own source/tests are excluded from that scan. A Markdown exclusion
is a judgment, not a claim that documentation can never affect tests.

The scan is rooted at the repository even if called from a subdirectory, and is
performed at most once per plan without a cross-plan cache. Thus reusing `HEAD` in
another repository, or after moving it, cannot reuse an earlier negative scan.
This is still only a literal-reference test, not a proof against dynamic paths.

All original status/mode/build-file safeguards remain: deleted, renamed/type-changed,
symlink/submodule, added build/loader file, unknown/shared path, absent diff, and non-PR
event select everything. Within the added allowlist, **both added and modified**
build/loader files select everything, including the baseline `BUILD_FILE` names and
proof-specific markers such as `lean-toolchain`, `lakefile.lean`, `lake-manifest.json`
and Bazel build descriptors. This list is conservative, not exhaustive; unfamiliar
build or dependency conventions must be audited before a live policy. A changed
workflow still selects everything. Main/manual runs
stay full. Existing matches are joined, so e.g. `docs/WAM_*.md` still keeps `kernels`.
No existing policy global is mutated. Output records the experiment SHA-256, original
policy SHA-256, exact evaluated tree, baseline choice and additional hypothetical omissions.

Example, offline only:

```bash
python3 scripts/ci/ci_plan_proof_sidecars_shadow.py BASE TESTED_MERGE --event pull_request
python3 -m unittest tests/test_ci_plan_proof_sidecars_shadow.py tests/test_ci_plan.py -v
```

The command is advisory JSON output only. It does not install tools, run/skips tests,
write workflow state, use GitHub credentials, or mutate GitHub. A blob-filtered checkout
can cause Git's read commands to fetch missing objects; use a complete review checkout
if network-free execution is required.

## Evidence and limits

- 51 Python unit tests pass locally (38 unchanged baseline tests plus 13 candidate tests).
- Replay uses the exact tested merge and first parent for each of 20 completed reports,
  not today's PR base and not just the branch head. The repeated #4734 run is retained as
  a separate run: the denominator is **20 runs, not 20 independent PRs**.
- The six newly narrowed runs are #4720, #4721, #4727, #4728, #4729 and #4731. Added build
  files in the archival #4724/#4725 runs still force full selection.
- The six corresponding 17-job runs were independently fetched and their named required
  steps checked against each run's own workflow. Recount against the pinned current
  workflow gives 73 comparable successes and six incomplete Rust inventories. The
  older workflow results are not current coverage and named-step matching does not
  prove identical step commands or that assertions hidden behind a successful exit ran.
- Green jobs can contain inherited false-green subtests. In three later sampled `test`
  logs, two Haskell compilation failures print `[FAIL]` yet the selected-goal F# wrapper
  exits zero. That is a separate failure-propagation repair, not hidden by this proposal.
- Lean/AnTT proof suites are not presently invoked by this workflow. Retaining core does
  not create native proof-kernel coverage. Their separate native review receipts remain
  necessary. This experiment must not advertise new proof verification.

## Rollout, if reviewed

1. Keep this candidate offline initially and let Claude/Neon challenge the dependency map,
   external-reference guard, all fallbacks and exact tested-merge replay.
2. If approved, add a separately named parallel report (not active skip) and prospective
   evidence keyed by its own policy digest. Do not relabel old trial reports.
3. Consider live selection only after the existing trial gate and explicit owner approval,
   with a fresh prospective evidence window for this broader rule and full main CI.

Independent Gemini review cleared the original private tree
`3266d86dbeab6e59f6526998eef3ca97e05495e2` (commit
`b43cf1853abf76d3e30feb6bb33ffc3eaa4b4b61`) for this offline scope only. That review
independently ran all ten original candidate tests and 35 of 38 baseline tests;
three baseline cases were receipt-only because the archive omitted the full repo.
The separate hardening follow-up adds the build-file and repository-scan controls
above, and corrects the historical inventory count. It does not change the current
trial or carry clearance to live skipping. This document is not merge authorization.
