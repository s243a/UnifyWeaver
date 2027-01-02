# Offline circuit fixture timing and provenance pilot

**Status: opt-in research/engineering pilot only.** This proposal changes no
workflow, default parity loader, required check, existing CI plan/trial, DAG,
fixture reuse policy, or cache. It is separate from the proof-sidecar shadow
work. No remote PR or merge is authorized by this document.

## Motivation and scope

At audit base `a5027ee48a500fd917bf826c7d61909eb5662367` (tree
`9d92c41d45f11a543b76988239d1e15375f45512`), both
`wam_circuit_backend_parity` and `wam_circuit_torch_parity` in
`.github/workflows/test.yml` generate the exact same three files before their
backend tests:

| Fixture | Existing SWI script | In-source seeds | Expected rows |
|---|---|---|---:|
| `m1.jsonl` | `tests/wam_circuit_numpy_parity_dump.pl` | 4411 | 333 (33 + 300) |
| `m2a.jsonl` | `tests/wam_circuit_numpy_step_parity_dump.pl` | 7026 | 183 (12 + 11 + 160) |
| `m2bc.jsonl` | `tests/wam_circuit_m2bc_parity_dump.pl` | 7026, 9102 | 63 (14 + 9 + 24 + 16) |

The 238–318-second historical pre-pip intervals were observed across six
instances of those two jobs. They include mkdir, the three dumps and pip
startup, and are **not isolated dump timings**. The goal here is to measure
actual generation, prove byte/schema consistency against explicit receipts,
and learn what a safe follow-up producer would need. Do not convert those old
intervals into promised savings or change job dependencies yet.

## Current consumers and boundary

`tests/wam_circuit_fixture_cache.py:86-124` reads a named JSONL file from
`WAM_CIRCUIT_FIXTURE_CACHE_DIR` whenever present and nonempty. Otherwise it
runs the corresponding dump and optionally writes the file locally. NumPy,
JAX and Torch parity use this helper. `test_wam_circuit_handwired_parity.mjs`
also independently reads those named files or runs SWI. Neither path presently
validates source/toolchain/fixture provenance. This is tolerable for the
existing **fresh per-job** fixture directory, not for cross-job/cross-run reuse.
The native SWI circuit job does not need these exports.

The new standalone `scripts/ci/circuit_fixture_pilot.py` does **not** alter
that loader or enable its environment variable. It generates a fresh directory
with these three exact commands, separately timed, and a manifest plus stderr
receipts. The verifier is an explicit offline command, not a trust shim in the
normal loader. No automatic fallback to stale fixtures or rerun on refusal.

## Reproducible provenance boundary

- Source must be a clean exact Git checkout, checked against HEAD's entire
  tracked file tree by independently re-hashing bytes as Git blobs, with mode
  checks. It does not rely only on Git stat-cache/assume-unchanged. It walks all
  files (including ignored/untracked data), rejects extra files, source
  symlinks and populated gitlinks; empty directories are recorded. The four
  unused gitlinks are only represented by recorded commits and empty/absent
  placeholders, never fetched or executed. The commit, tree, object format,
  regular-file count/bytes and actual directory-roster digest are retained.
- Toolchain: resolved SWI executable path, SHA-256 and `--version`, SWI home
  directory content digest, explicit extra shared-library directory digests,
  host/kernel/architecture/libc identification, and fixed environment. The
  SWI home probe uses `-f none` for inspection; actual dump argv exactly match
  the workflow suffix `-q -g main -t halt SCRIPT`. Each subprocess has a fresh
  temporary HOME/XDG/TMPDIR, UTF-8 C locale, UTC and minimal PATH, no inherited
  user config or Python/cache/loader injection. Actual SWI_HOME_DIR and
  LD_LIBRARY_PATH if needed are explicit. The pilot does **not** attest every
  OS library or external file, guarantee a pure build closure, or prove that
  absolute install paths are portable. The deliberately conservative verifier
  requires the same fingerprint and resolved implementation paths.
- Each recipe fixes exact argv, repository-root working directory, script
  SHA-256, source seed list (checked against the script) and expected row
  roster. A producer change requires a new audited recipe or refusal.
- Every JSONL record is UTF-8, terminated by newline, a unique-key object with
  the correct M1/step case fields, declaration/table/wire structure, finite
  numeric values, six primitive operation schemas, bounded trace, and
  halted-entry direct-state condition. Both deterministic names and random
  trial index rosters are fixed from the generators; a missing case cannot be
  disguised by another row. This is structural validation, not a semantic
  interpreter or proof of correct expected values.
- Output folder must be new and outside source; each subprocess has a 600s
  time limit, 4 GiB address-space limit, 1 GiB file-size limit, is started in
  its own session and killed/reaped on timeout or ordinary interruption.
  Parser bounds lines and stderr; nonzero exit, SWI error/encoding diagnostics,
  malformed/empty/truncated/duplicate/unexpected rows, missing files, size or
  digest mismatch, invalid context, and unreadable source refuse. No system
  installation. All durations are monotonic walltime. No RSS claim.
- Manifest is published only after every validated fixture plus final source,
  toolchain and payload recheck. A failed run leaves partial files but no new
  complete manifest, and an existing folder is never overwritten. Verification
  requires an **out-of-band expected manifest SHA-256** from the producer's
  receipt, re-evaluates source/toolchain/recipe/policy, re-hashes/re-parses all
  three fixtures and rejects an altered/extra/missing/linked artifact. It does
  not trust an arbitrary locally supplied nonempty JSONL file or a manifest
  whose trusted pin is missing. A digest is integrity, not a signature or
  proof that a malicious producer honestly generated the data. Assume an
  isolated checkout, toolchain and output directory, not an adversary changing
  files concurrently and restoring them between observations. This tool is
  not an OS sandbox, proof kernel, authenticated artifact service, or protection
  against an authorized caller bypassing it and invoking the old loader directly.

## Run in a disposable Linux checkout

With a separately established SWI toolchain, empty output dirs as in current
CI (`mkdir -p output/advanced`), clean source tree, and new artifact dirs
outside the checkout:

```sh
python3 /path/to/circuit_fixture_pilot.py generate --repo /path/to/clean/repo \
  --swipl /absolute/path/to/swipl --folder /new/path/fixtures
# Record the manifest SHA256 from the independent generation receipt.
python3 /path/to/circuit_fixture_pilot.py verify --repo /path/to/clean/repo \
  --swipl /absolute/path/to/swipl --folder /new/path/fixtures \
  --manifest-sha256 EXACT_RECORDED_DIGEST
```

`--swi-home` and repeatable `--libdir` are optional for an explicitly extracted
SWI installation. Use the same settings to verify. The runner is opt-in and
runs none of the parity backends; after verification an independently approved
consumer test can use the existing loader in a separate process with the
verified directory. The full context comparison is deliberately more costly
than a simple cache hit; measure that overhead separately.

Timing definitions: setup is the initial source/tool identity and recipe
checks; per-dump walltime includes actual SWI startup, loading, internal
circuit compilation/evaluation and JSON serialization to disk. It excludes
pip, backend imports/compilation, and the subsequent Python validation.
Validation and final recheck are reported separately. Do not infer internal
compilation time from total dump time. OS filesystem/page caches are not
flushed. Fresh subprocesses do not imply cold disk caches.

## Next decision (not implemented)

Only after independent review and measured separate production/validation
cost: consider one *dedicated fresh* producer, with same-run provenance and
verified immutable/owned artifact handoff. First estimate runner queue,
artifact size/transfer and producer critical-path costs; don't make PyTorch
wait for the whole backend-parity job. Keep all parity suites, required-check
names and full main CI. No persistent cross-run cache or selective test
activation from this pilot. Before any reuse, authenticate the run identity,
expected digest and toolchain/dependency closure appropriate to its trust
boundary, and design verified consumer handoff so a mutable directory cannot
change after verification. No current reporting trial changes.

## Evidence

Cloud-native attempts and test receipts are in the separate reviewer archive;
see its report for exact source/pilot hashes, locale/setup diagnostics, measured
per-dump/validation times and independently compared payload digests. The pilot
has 18 offline unit tests covering actual hidden/ignored Git-source changes,
submodule placeholders, exact seed/argv, tool/environment drift, missing,
extra, linked, tampered, re-pinned malformed and stale manifests/files,
truncation/duplicate/nonfinite fields, schema/roster, error-exit/diagnostic and
timeout handling, and no manifest upon failed production.
