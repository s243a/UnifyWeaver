# Private multiplication fold proof receipt

The Rattle library theorem checks passed for the byte-identical generated partial function and a separately labelled total copy. Each produced nonempty contracts, theorem and typing outputs. Both use the same generic Fold module as the reviewed add/sub prototype. Production opt-in emission still declines multiplication. No repository edits, pin changes or public actions.

## Provenance and boundary

- UnifyWeaver `32c1bc01b847ee6ecc464e45ba3f214af65ff96e`, tree `7e188290dab8fe58291b83b13aee8a830d2dae5f`. SWI-Prolog 9.2.9, Maraca-PL `be212771914a232ea6ddd5fb3f855a9f14e2af3b`. See logs/generate.log and logs/sidecar.log for registry generation, exact comparisons, opt-in refusal and five focused baseline checks.
- Reviewed shared-slice prototype ZIP SHA-256 `667952150b3f2515ac30bdaffc185cb256b772a9474a2624ae212d9cbac94662`. All four templates copied intact. Fold SHA-256 `d5f360630b5ea233f99b64dace65117a94b3269ee43ff77795bc52c31555eabe` also matches the production template.
- The installed unofficial rattle-tools/rattle-toolchain 0.2.0 identifies anthropics/rattle `3237c1496bb7566637d2bacf51c67d8c984d4e56`. All 32,695 local SHA256SUMS entries matched. Compiler SHA-256 `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`. Bazel 9.3.1 SHA-256 `7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c`. See TOOLCHAIN.json, MODULE.bazel.lock and logs/identity.log. The installed distribution and its declared upstream are trusted here. No source bootstrap or claim of reproducible compiler provenance.
- This experiment checks source-level Rattle library obligations under that toolchain and its core contracts. Coverage excludes binary execution or equivalence, WAM, generator-wide correctness, resource exhaustion, stack safety and GPU behavior. No new axioms, admitted goals in positives, checked-error API or Maraca trust activation.

## Inputs and proof

The registry regenerated the plain mul_fold/3 fixture from tests/test_rattle_target.pl. The .rt SHA-256 is `53693c649bbb7b09626539355780c5bcd3effd27ec97e81d99a98c9c6e08d373`. The original spec SHA-256 is `9325a8cb023473bcae9f6f3dbcb9a2bd783a4a6d969a67c8a658a80360cc3573`. Its bytes sit between a Fold module declaration and adapter definitions in the positive specs/Lib.antt. The generated headers are preserved. emit.py is an isolated experiment. It creates an extra total case with only the attribute changed in source, SHA-256 `204f6524927adf87b1a2c632e2ff78c5780a637a55f21c65d404beb939493fbc`.

For arbitrary i64 seed and shared slice, PrefixProductsFit requires Fits 64 on the current accumulator, including the seed and the final empty suffix. On a nonempty suffix, peel projects the residual hypothesis for the mathematical product and tail. Applying current there proves Fits 64 on the next product. This pair proves Law. Only the adapter unfolds the predicate. There is no bound on length or magnitude beyond the input types and required signed representability.

The invariant keeps the residual predicate and a processed front with items = front ++ rest and acc = foldl op seed front. start chooses the empty front. advance uses Law and extends the front by a singleton. The executable overflow goal takes the safety projection. The preserved-state goal separately equates the machine result to op a x. finish uses the empty suffix. Only list concatenation needs associativity. No step associativity or commutativity is assumed.

In the pinned Rust core model, src/slice/iter.rt lines 53 and 109 give the initial items.now and the Lifted YieldsFirstRef relation. specs/Traits/Iterator.antt lines 27–28, 126–128 and 142–143 identify the previous suffix with the yielded value followed by the new suffix, or two empty lists on None. In the total sidecar native.List.length strictly drops from suc(length xs) to length xs on each yield. The default tactic checks the decrease. Partial makes no termination claim.

## Controls and interpretation

All ten targets succeeded in the grouped code build. Seven deliberately defective packages failed at RattleTheorem, each with exit 1. An additional diagnostic omits the answers and lists open obligations. See logs/mp_*.theorem.log for exact diagnostics. A failed tactic alone cannot show that a statement is false.

| Package | Theorem evidence | Independent interpretation |
|---|---|---|
| mp_missing | grind_qf cannot supply the post-step bound | Valid program, missing evidence |
| mp_wrong | Fits on a supplied where Fits on a * x is required | Wrong proof term for a valid program |
| mp_final | Law safety left open with only final representability | MAX with [2,0] and MIN with [-1,0] overflow before returning to zero mathematically |
| mp_init | loop-item-init left open with acc = 0 | Seed 7 and [] require 7 |
| mp_op | Addition overflow and update equality unproved | MAX and [1] overflow on addition. Seed 7 and [2,3] give 12 instead of 42 |
| mp_result | returns left open with seed returned | Seed 7 and [2,3] return 7 instead of 42 |
| mp_const | loop-item-smaller left open | Even one yield would require 0 < 0. This refutes the measure, with no implication of nontermination |
| mp_goals | Total answers omitted. Open goals are loop-item-settled, loop-item-init, overflow_mul-acc, loop-item-preserved, loop-item-smaller and returns | Diagnostic only |

Maraca-PL accepted 45 syntax checks. Among 360 classifications, 140 were supported and 220 outside its fragment. MARACA.md gives the complete breakdown and independent replay. Python exact-integer checks matched the entire recorded matrix. These are bounded local results. An independent agent has yet to replay this pilot.

## Reproduction

From the extracted root run `sha256sum -c SHA256SUMS` and `python3 verify.py`. The verifier re-emits inputs, checks byte preservation and recorded stages, and runs the oracle. manifest.json records output hashes and sizes for review. Compiler binaries, caches and build outputs are excluded. Verifying hashes and logs alone does not rerun the proof.

Use a scratch copy with BUNDLE set to its absolute path. In the pinned UnifyWeaver checkout with the pinned submodule and SWI available, run the following commands.

```bash
bash scripts/setup_local.sh
mkdir -p output/advanced
bash "$BUNDLE/generate.sh"
timeout 120 swipl -q -g run_sidecar_tests -t halt tests/test_rattle_fold_sidecars.pl
timeout 120 bash "$BUNDLE/bounded.sh" > ../product-replay.log
diff -u "$BUNDLE/logs/maraca.log" ../product-replay.log
```

Proof replay needs the same warm sandbox under /workspace, installed sibling toolchain, existing Bazel output root, trust store, GNU time, proxy environment and identical caps. Use a clean /workspace/product/bundle scratch copy with empty logs, and the supplied MODULE files and audit wrappers in /workspace/proof. No mp_* packages should preexist there. Stop on a missing warm core. The runner records individual exits and tolerates checker errors for controls. Check each stage and exit explicitly against manifest.json.

```bash
set -eu
cd /workspace/rattle-0.2.0-linux-x86_64
timeout 120 sha256sum --check SHA256SUMS
cd /workspace/proof
python3 audit-core.py core > ../product/bundle/logs/cache.log 2>&1
grep -F 'Build completed successfully, 0 total actions' ../product/bundle/logs/cache.log
cd ../product/bundle
python3 emit.py /workspace/proof
bash run.sh mp_mul mp_total
bash code.sh >logs/group.code.log 2>&1
bash run.sh mp_missing mp_wrong mp_init mp_final mp_op mp_result mp_const mp_goals
```

## Resource observations

The sandbox cgroup enforced 16 GiB and four CPU equivalents. Each Bazel invocation used one job, memory resource 9000, JVM heap cap 1400m, 120 s timeout with 10 s kill grace, and guards at anonymous memory above 12 GiB or free disk below 4 GiB. No timeout, guard or OOM. GNU time reports peak process RSS in KiB, without summing concurrent processes. Cgroup samples at about 100 ms include file cache and concurrent activity such as distribution checks and SWI. Anonymous memory is sampled separately. Samples can miss short peaks. The grouped code run waited on the total build's output lock, then reused available objects. Its single duration covers all ten targets.

| Run | Exit | m:ss | Peak RSS KiB | Cgroup B | Anon B | Outcome |
|---|---:|---:|---:|---:|---:|---|
| cache | 0 | 0:17.75 | 421960 | 5341720576 | 594722816 | cached |
| group.code | 0 | 0:23.88 | 432836 | 6375419904 | 961105920 | code built |
| mp_mul.theorem | 0 | 0:18.92 | 515752 | 6302445568 | 986214400 | theorem checked |
| mp_total.theorem | 0 | 0:21.95 | 519700 | 6372945920 | 959463424 | theorem checked |
| mp_missing.theorem | 1 | 0:17.92 | 526132 | 6367531008 | 946708480 | proof rejected |
| mp_wrong.theorem | 1 | 0:17.44 | 526212 | 6399000576 | 976437248 | proof rejected |
| mp_init.theorem | 1 | 0:17.58 | 521952 | 6370004992 | 946323456 | proof rejected |
| mp_final.theorem | 1 | 0:17.69 | 521424 | 6396211200 | 982171648 | proof rejected |
| mp_op.theorem | 1 | 0:18.73 | 524964 | 6353723392 | 938156032 | proof rejected |
| mp_result.theorem | 1 | 0:18.24 | 533780 | 6371024896 | 954208256 | proof rejected |
| mp_const.theorem | 1 | 0:18.03 | 523432 | 6405619712 | 987451392 | proof rejected |
| mp_goals.theorem | 1 | 0:16.70 | 516084 | 6357852160 | 941539328 | open obligations |

## Gemini review prompt

Check all hashes and regenerate the ten cases. Verify source and contract preservation, the exact shared Fold bytes, post-step Fits evidence and strict suffix decrease. Separate the two successful theorem checks from code-only success, seven rejected controls and the diagnostic. Replay MARACA.md, distinguish exclusions from counterexamples and flag any scope overclaim.
