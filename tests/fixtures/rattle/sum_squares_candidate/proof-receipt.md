# Private Rattle sum-of-squares native check

**The original head failed at contract elaboration. The private two-file correction passed the partial library check.** These are experimental results from the previously installed community compiler and cached core. Production remains unchanged.

All 18 code-only builds passed. The 18 default library checks comprise one corrected success, eight rejections at contracts, four omitted-answer diagnostics at the theorem stage and five targeted rejections at the theorem stage. These counts include the original and revised packages and additional isolated probes. The strict distribution and warm-cache gates bring the total to 38 guarded invocations. No resource guard fired. In particular, the original arithmetic mutants failed too early to count as semantic tests. Only the focused probes support the corresponding rejection claims.

| Revision | Commit | Tree |
|---|---|---|
| UnifyWeaver base | `84a61d23917affd0afb9849ec99524a82b0a030d` | `b7f8ba53fe9cad27706e2b513793e3dbeda3b9e6` |
| Original private candidate | `ed9cb650afc6256dd67b946dad39781e375a5d74` | `1bf8598b1b8beb72cd6c34191eb7c6d6faa9b183` |
| Local correction | `d2a844a9384141f3fdde4875b05715efcb8cc42d` | `c2179e80a8cd8a598b3956c81e10c0ef9d6971e5` |

## Inputs and correction

The private transfers reproduced both sealed ZIPs exactly. The replay ZIP (candidate.zip) has 71,635 bytes and SHA-256 `eb010a174e7e90e79fa1b4add90ba6858c67e72b918ff5352531ed2ebabd9bd2`. The handoff ZIP (handoff.zip) has 10,830 bytes and SHA-256 `b021ddae96cf6eeb06473540d1b17fac0f0b1e8fa3bf131f1457c29942d6d3f9`. Both transfers were checked before extraction. All 71 and 6 inner checksums matched respectively. The original Git bundle verified against its base. All seven added files matched the original checkout. Byte-for-byte re-emission reproduced the 50 payloads and the original manifest (`7e4de65601962090de7fe8194ac0ce746640bf17a8bec790651b148e72bf2e86`). The historical `native_status=not_run` in the generator and supplied records describes their creation. The separate native receipts here record the subsequent checks.

The no-answer diagnostic sq_goals built as code but failed at RattleContracts. The supplied diagnostic driver exited 2 because its expected unanswered theorem was never reached. Its native library subprocess exited 1. The full original candidate had the same two errors at specs/Lib.antt lines 25 and 29. In the compiler's interpretation the nonempty prefix fact has three fields. The old h.1.1 selected the square upper bound and h.1.0 its lower bound. Neither supplies the requested residual or entire square bound.

| Projection | Meaning |
|---|---|
| h.0 | Current accumulator fits in signed 64 bits |
| h.1 | The square fits independently |
| h.2 | The recursive prefix condition holds for the updated accumulator and remaining slice |

The corrected adapter uses h.2 for peel and h.1 for square. Three matching edit patterns in the research emit.py keep the original control mutations effective. See candidate-fix.patch and revised.bundle. No proof consumer change was needed for the positive. Both the opaque predicate and the exact generated code are preserved. No axiom, extra input bound or admission was added. Changes to negative scaffolds are separate from the private commit.

## Actual obligations

The corrected diagnostic sq_diag reached RattleTheorem and reported five unanswered goals. The complete contexts are in logs/sq_diag.theorem.log.

| Generated goal | Relevant context and proof |
|---|---|
| loop-item-init | The iterator result represents items.now and initial acc is seed. Transport the initial predicate into the empty-front State. |
| overflow_mul-acc | Given the invariant, iterator next fact and Some item x, prove InRange (int_sort i64) (x *ℤ x). The updated accumulator is not available yet. |
| overflow_add-acc | Same pre-update context. Prove InRange (int_sort i64) (a +ℤ (x *ℤ x)) separately. |
| loop-item-preserved | acc.result now equals the mathematical update. Transport the next State to that machine result and borrow-next.new. |
| returns | On None, the remaining iterator is empty. The processed prefix covers the input and the accumulator equals the specified forward fold. |

For the two overflow answers the consumer reconstructs the split at the yielded head and tail. The checked law supplies both pieces of Fits evidence, using square for the intermediate and current after peel for the next accumulator. The unchanged Fold module requires no associativity or commutativity of the step. The partial result is conditional on the original prefix hypothesis and return. There is no termination claim.

## Positive library output

The exact generated source digest is `049e71169608f9de80098f8bbf63db7efbc82acb4b597db98817f70880fe3828`, the ordinary spec digest `3784bb3b27a9e77f96f4cf89256435f05c80351de5147e8430a4b28b8aba4d0f` and the shared Fold digest `d5f360630b5ea233f99b64dace65117a94b3269ee43ff77795bc52c31555eabe`. The ordinary spec appears unchanged within the corrected extended spec. The corrected six-file positive is variants/sq_fixed.

| Output | Bytes | SHA-256 |
|---|---:|---|
| contracts | 266490 | `ff2468c6f2fd23ef436a59a21193eecdfe9032a6ebaab66122778c7f2f1dc4ac` |
| theorem | 1455748 | `249a80b0483567b374b428aa94bd93e370701640e1b0dbda4527c2f1b967d72c` |
| typing | 1643013 | `4b98734f3d29f1858d606d84938121847d85f0814f30484e77f0e2b970891953` |

## Negative controls

Seven sealed packages were checked unchanged, including the omitted-answer diagnostic. All passed code-only compilation. All stopped at RattleContracts. In sq_wrong_op, sq_wrong_group and sq_wrong_seed the original adapter errors masked the intended failures. The original sq_wrong_projection had both the residual projection error and the wrong square type. The original sq_drop_square already had the proper two-field residual projection for its weakened predicate. Its tactic could not prove the intermediate Fits fact.

The separate variants reuse the exact mutant .rt and the relevant prefix definitions. The corrected no-answer packages sq_diag_op, sq_diag_group and sq_diag_seed give the actual contexts for subtraction, changed arithmetic grouping and zero initialization. Each code-only target was checked before its own default library invocation. The test-only proof scaffolds are outside the two-file revision.

| Control | Actual interpretation |
|---|---|
| sq_bad_projection | With the residual projection repaired, RattleContracts rejects the current accumulator bound in place of the square bound at specs/Lib.antt line 29 |
| sq_probe_projection | RattleTheorem rejects current a (x ∷ xs) h in place of square a x xs h in the law, at proofs/Lib.antt line 20. This is a proof type mismatch for a valid program |
| sq_probe_drop | The weakened predicate is unchanged. Remove the unprovable square lemma, carry just the post-addition bound through the law and let the default tactic attempt the square. Exactly overflow_mul-acc remains open at RattleTheorem |
| sq_bad_op | The renamed answer cannot establish the subtraction range at line 50 or machine result equality with the specified addition at line 62. Both are RattleTheorem failures |
| sq_bad_group | RattleTheorem rejects proof attempts for (a + x) * x at line 38, the preceding a + x at line 50 and the update equality at line 62 |
| sq_bad_seed | RattleTheorem rejects the initialization answer at line 26. The loop expects pos 0 but the proof supplies k.args.seed |

The subtraction diagnostic generates overflow_sub-acc, so subtraction-scaffold.patch renames only the corresponding answer and goal reference. Regrouping still names the two obligations overflow_add-acc and overflow_mul-acc but evaluates addition first. Its original proof names are valid. The initializer diagnostic starts the loop with pos 0 even though the contract retains the supplied seed. No rejected case issued a library theorem.

## Bounded replay and independent witnesses

Maraca-PL `be212771914a232ea6ddd5fb3f855a9f14e2af3b`, SWI-Prolog 9.2.9. On both revisions the registry replay matched all 274 historical output lines. One line confirms ordinary generation and production refusal. All 35 syntax checks returned ok. The 119 minimal-spec rows matched the exact-integer oracle. All 119 extended-spec requests were outside the supported fragment. No bounded verdict tests the proof scaffold.

- Seed MIN and either sign of 3037000500 give a square of 9223372037000250000 and a fitting mathematical sum of 145474192. The square overflows first. The original contract excludes this input. The weakened one admits it.
- Seed MAX and [1] give a fitting square and an overflowing addition.
- Seed 7 and [2,3] should give 20. Subtraction gives −6. Seed 1 and [2] should give 5. Regrouping gives 6. Seed −7 with [] should return −7. Starting at zero returns 0.

Six extra Maraca rows in witnesses.log compare the original and mutated sources under the same original specification. On seed MIN and [1], subtraction underflows. On seed MIN and [−1], regrouping underflows on its first addition. On seed MAX−4 and [2], regrouping first adds 2 safely but then overflows multiplying by 2. The original is admitted and succeeds on all three cases. From the original repository root with the same BUNDLE as below, set REVIEW to this evidence root and invoke the extra replay with the following command.

```bash
swipl -q -g "consult('tests/fixtures/rattle/sum_squares_candidate/replay.pl'),consult('$REVIEW/witnesses.pl'),more_witnesses" -t halt tests/test_rattle_fold_sidecars.pl
```

These examples distinguish false behavior from a failed tactic or an ill-typed proof. A failure to find a proof alone establishes no counterexample.

## Native provenance and limits

The same cloud worker used the unofficial rattle-tools/rattle-toolchain 0.2.0 distribution identifying anthropics/rattle `3237c1496bb7566637d2bacf51c67d8c984d4e56`. Compiler SHA-256 `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`. Bazel 9.3.1 SHA-256 `7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c`. MODULE.bazel.lock SHA-256 `d27c0baad0207070a6e24a86d7eca7ea514d02cc7938c37bd2981ca037b10665`. All 32,695 distribution checksums matched. The no-fetch core check reported zero actions. No compiler or core bootstrap took place. The existing cache was reused, including 17 action cache hits on the corrected default library run. Each experiment used a previously absent package and output path. Bazel updates shared action metadata during normal builds. The log for sq_fixed shows the actual compiler actions, including a theorem invocation with `--untracked`. This is experimental evidence from the community binary and cached dependencies, without authenticated default-build provenance or trusted theorem admission.

Linux x86-64 with AVX2, 16 GiB dedicated cgroup, four CPU equivalents, no available swap. Each Bazel invocation used one job, memory resource 9000, 1400m JVM heap, strict action environment, sandbox action network disabled, no fetch, lockfile mode error and 120 s guard. The compiler reports 12 internal threads within the CPU quota. The script polls about every 100 ms and aborts at 12 GiB anonymous memory, 14 GiB current memory, less than 4 GiB free disk or lost telemetry. Cgroup measurements include file cache and other activity. They may miss brief peaks. RSS is the GNU time per-process maximum where collected. The original handoff records cgroup measurements only and allows 180 s for its distribution checksum stage. No resource stop or OOM was observed.

The result covers only the specific partial library with sidecars. It does not certify termination, a linked binary, ABI, the compiler or generator in general, WAM, stack usage, memory availability or any production proof import. No public action was taken.

## Per-invocation measurements

Each row gives the actual subprocess exit. The library column in the index points to the default build log even when the earlier contracts action rejected it. A log ending in .theorem.log is not by itself evidence of reaching RattleTheorem.

| Stage | Exit | Wall s | RSS KiB | Cgroup bytes | Anon bytes | Outcome |
|---|---:|---:|---:|---:|---:|---|
| distribution | 0 | 0.813 | — | 5742895104 | 78295040 | Matched |
| core-check | 0 | 15.704 | — | 6215725056 | 539197440 | Warm |
| sq_goals.code | 0 | 12.425 | — | 6206697472 | 525885440 | Code |
| sq_goals.library | 1 | 18.383 | — | 6559031296 | 845156352 | RattleContracts |
| sq_diag.code | 0 | 16.683 | 464404 | 6237499392 | 531693568 | Code |
| sq_diag.library | 1 | 28.281 | 513760 | 7015022592 | 949653504 | Open goals |
| sq_candidate.code | 0 | 18.979 | 481948 | 6590398464 | 546525184 | Code |
| sq_candidate.library | 1 | 25.618 | 443408 | 6858690560 | 764051456 | RattleContracts |
| sq_fixed.code | 0 | 14.284 | 435672 | 6608703488 | 531435520 | Code |
| sq_fixed.library | 0 | 25.32 | 521004 | 7048105984 | 948154368 | Library passed |
| sq_wrong_projection.code | 0 | 21.87 | 441380 | 6603702272 | 506781696 | Code |
| sq_wrong_projection.library | 1 | 16.326 | 427696 | 6850125824 | 747286528 | RattleContracts |
| sq_drop_square.code | 0 | 17.237 | 459368 | 6617817088 | 523718656 | Code |
| sq_drop_square.library | 1 | 17.171 | 427284 | 6858362880 | 743325696 | RattleContracts |
| sq_wrong_op.code | 0 | 9.36 | 423156 | 6579843072 | 488456192 | Code |
| sq_wrong_op.library | 1 | 17.714 | 442216 | 6856691712 | 763469824 | RattleContracts |
| sq_wrong_group.code | 0 | 11.546 | 424856 | 6563225600 | 479838208 | Code |
| sq_wrong_group.library | 1 | 18.16 | 473844 | 6897160192 | 796262400 | RattleContracts |
| sq_wrong_seed.code | 0 | 14.5 | 423352 | 6567124992 | 487014400 | Code |
| sq_wrong_seed.library | 1 | 15.157 | 450272 | 6864896000 | 772341760 | RattleContracts |
| sq_diag_op.code | 0 | 13.591 | 425484 | 6567641088 | 491061248 | Code |
| sq_diag_op.library | 1 | 18.433 | 516872 | 7049084928 | 949968896 | Open goals |
| sq_diag_group.code | 0 | 14.666 | 460528 | 6604812288 | 526688256 | Code |
| sq_diag_group.library | 1 | 21.054 | 517068 | 7056556032 | 955375616 | Open goals |
| sq_diag_seed.code | 0 | 12.508 | 427556 | 6574936064 | 493965312 | Code |
| sq_diag_seed.library | 1 | 18.705 | 515176 | 7062089728 | 955830272 | Open goals |
| sq_bad_projection.code | 0 | 12.247 | 455536 | 6595588096 | 522649600 | Code |
| sq_bad_projection.library | 1 | 18.357 | 478908 | 6885109760 | 797700096 | RattleContracts |
| sq_probe_projection.code | 0 | 15.446 | 417864 | 6513336320 | 480174080 | Code |
| sq_probe_projection.library | 1 | 22.127 | 526336 | 7012155392 | 955416576 | RattleTheorem |
| sq_probe_drop.code | 0 | 13.476 | 421616 | 6521835520 | 486387712 | Code |
| sq_probe_drop.library | 1 | 25.379 | 531356 | 7030611968 | 979890176 | RattleTheorem |
| sq_bad_op.code | 0 | 16.343 | 443980 | 6539980800 | 510246912 | Code |
| sq_bad_op.library | 1 | 25.342 | 524212 | 7036575744 | 983478272 | RattleTheorem |
| sq_bad_group.code | 0 | 14.083 | 446700 | 6543687680 | 512139264 | Code |
| sq_bad_group.library | 1 | 23.666 | 530148 | 7061811200 | 1006776320 | RattleTheorem |
| sq_bad_seed.code | 0 | 14.752 | 471260 | 6576701440 | 546799616 | Code |
| sq_bad_seed.library | 1 | 20.826 | 526240 | 7032647680 | 976011264 | RattleTheorem |

## Review and reproduction

From the extracted evidence root run `sha256sum -c SHA256SUMS` and `python3 verify.py`. These inspect the historical receipts and inputs without invoking build tools. Run index-builder.py only from the parent of a native directory with the original proof workspace available at ../proof. It regenerates the index and checksum files. See index.json for exact SHA-256 digests per input, log and build output, resource telemetry, and stage classification. The received archives, original generated inputs, local patch and prerequisite-bearing bundle are included. The three nonempty library outputs are included as inert data in checked-outputs for hash comparison only. Treat them as untrusted. The compiler, object files and caches are excluded.

1. In a scratch clone with the recorded base object, verify candidate.zip and extract its sum-squares.bundle. Use `git bundle verify`, fetch HEAD from that local bundle and check the original commit and tree. Verify revised.bundle with the original as prerequisite. Fetch its HEAD into a separate scratch checkout and check the revised commit and tree. The candidate-fix.patch is an equivalent diff against the original.
2. For each revision, use the normal repository setup and the pinned Maraca checkout. With D=tests/fixtures/rattle/sum_squares_candidate and BUNDLE pointing to a fresh absolute path, run the commands below from the repository root. The generator deliberately marks its outputs as unexecuted. Native receipts live separately.
3. To re-create the control files run `python3 scaffolds.py "$BUNDLE" "$FRESH"` from the evidence directory with BUNDLE set to the revised output. Compare FRESH against variants. The subtraction scaffold patch is separate from the research commit. Only the proof binding name changes to follow the generated obligation.
4. Native reruns require an approved isolated warm builder with the pinned paths and no preexisting experiment packages or outputs. Inspect the scripts first. In a separate copy retain diagnostic.py and run.py alongside candidate.zip, candidate and variants. Provide an empty logs directory and no gate directory. Run `python3 diagnostic.py candidate.zip --run-diagnostic --logs gate`. Expect driver exit 2 for this exact original. Stop on a resource or prerequisite failure. Inspect the two contract errors before running `python3 run.py sq_diag` on the corrected no-answer diagnostic. Inspect the generated contexts before proceeding. The commands below reproduce the later packages. run.py tolerates expected native rejection and preserves the exact exit in each log. Check the actual stage, diagnostics and artifact table for each package.

```bash
# Lightweight replay from each pinned repository root
export BUNDLE
python3 "$D/emit.py" --repo . --out "$BUNDLE"
swipl -q -g "consult('$D/replay.pl'),square_candidate_replay" -t halt tests/test_rattle_fold_sidecars.pl > "$BUNDLE.log"
sed -n 's/^minimal|//p' "$BUNDLE.log" > "$BUNDLE.minimal"
python3 -B "$D/oracle.py" --repo . --bundle "$BUNDLE" --observed "$BUNDLE.minimal"
```

```bash
# Native stages from the prepared evidence scratch directory after sq_diag
python3 run.py sq_candidate sq_fixed sq_wrong_projection sq_drop_square sq_wrong_op sq_wrong_group sq_wrong_seed
python3 run.py sq_diag_op sq_diag_group sq_diag_seed sq_bad_projection sq_probe_projection sq_probe_drop
# Inspect the preceding mutant contexts first
python3 run.py sq_bad_op sq_bad_group sq_bad_seed
```
