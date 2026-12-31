# Factorial iterator proof

28 December 2026 UTC · Cloud sandbox · UnifyWeaver `6ee4151ecdf88a70c4b4d40949cc6c3c9b891b12` · Maraca-PL `be212771914a232ea6ddd5fb3f855a9f14e2af3b`

**The unchanged generated partial function and the separate total function passed the Rattle library theorem and typing checks.** Both retain the requirement 0 ≤ n ≤ 20 and the postcondition result ≡ FactorialSpec(n). No proof obligation remains open on either positive target. The separate clients proved that both n = 0 and n = 1 yield 1, using the corresponding partial or total contract.

## Identity and claim

| Package | Source SHA-256 | Theorem output SHA-256 |
|---|---|---|
| iter01 | `34fc82805b29054be9e8891ed5abed43eee05a16c6cc034b31e79e0270432760` | `fd619cea2867a5ce6c58d860297471b10bcaf44e6a86098129ffe3f456765881` |
| iter_total | `d73eb6a87fe9a9df83f30326255db735266e4784d06ebf71a05f6f993232f73e` | `2a942607055c13a978002dc866a3959da9ce097a4a500e80e507e2c6b557a5b4` |

The generated source resides at src/lib.rt. The partial file is byte-identical to factorial/src/lib.rt from the shared corpus SHA-256 `dfeb21429ca3d862a38219756906653007d0b94e77af6319bccc4badc9a9b6c6`. Its original header was retained. The total copy changes only the attribute. The spec is exactly the reviewed final_suite/specs/Lib.antt from the pure lemma bundle SHA-256 `47aa709c789ea00628f88ed82b2661fcb45613ebca80810fb6ab08da709e5ee0`. Both archives and internal checksums were rechecked. The original FactorialNat and FactorialSpec definitions are verbatim. The added lemmas reside in the defining module. The consumer imports them without unfolding. No new axioms, admissions or core edits were used.

The partial postcondition applies when the function returns. The separate total proof establishes termination and nonpanic under Rattle's model for admitted arguments. It promises no immunity to resource aborts, including exhausted stack or memory. See docs/REFERENCE.md lines 130–143 and docs/THREAT_MODEL_DETAILS.md lines 21–27 in the pinned toolchain. These are proofs of the function body and its callers in Rattle libraries. No linked Linux process, binary verdict, WAM or generator was tested by this proof.

## Iterator and arithmetic

The pinned `library/core/src/iter/step.rt` lines 159–190 associate the inclusive range with CountsThrough. For i64, `library/core/src/iter/step/integers.rt` selects ComparesSigned and FollowsSigned. In `library/third_party/rust/core/specs/Traits/Iterator.antt` lines 201–206 and 268–282, a yield requires an unexhausted iterator with start ≤ end. It returns start, keeping end fixed. The next range either advances start by one or, on the final yield, holds start fixed and sets the flag. No yield is possible if exhausted or end < start. The proof never treats remaining.at_most as an exact count.

In proofs/Invariants.antt, k is end when exhausted and start − 1 otherwise. The invariant keeps end = n, 0 ≤ k ≤ n ≤ 20 and acc = F(k). While the flag is clear, start = k + 1 and k < n or n = 0. When set, start = k = n ≥ 1. This includes both boundary cases.

* For n = 0, start = 1 > end = 0 with a clear flag. There are no steps, k = 0 and the accumulator is 1.
* For n = 1, one yield leaves start = end = k = 1 with a set flag. The result is 1.

The total measure is positive_part(n − k). The invariant makes it exactly n − k. Each yield raises k by one, including the last yield, and the measure decreases to zero. The diagnostic iter_goals omits answers and the default tactic. The generated obligations are loop-i-settled, loop-i-init, overflow_mul-acc, loop-i-preserved, loop-i-smaller and returns. The strict-decrease goal compares the post-update measure with the pre-step measure.

The partial diagnostic iter00 supplies the invariant and auto tactic alone. Rattle lists loop-i-init, overflow_mul-acc and loop-i-preserved. The completed consumer uses base for initialization. The advance lemma uses multiplication commutativity and the successor equation in the direction needed by acc *= i. The bounded lemma uses positivity, monotonicity and fits20 for the next factorial. This covers intermediate results, including 20! = 2432902008176640000. The default tactic handles the remaining obligations. The total copy uses the same consumer verbatim.

## Negative evidence

All three requested mutants built the code output group and were rejected by RattleTheorem with exit 1. These are failed proof attempts. The concrete violations are separately supported by arithmetic and the bounded checker.

* **iter_add** uses the corpus addition mutant. Only the generated overflow goal name changes in the proof file. The supplied tactics fail at addition safety and preservation. This does not demonstrate an addition overflow. At n = 1 the first update gives 2 where F(1) = 1.
* **iter_init2** fails initialization. At n = 0 there is no update and the result is 2.
* **iter_21** admits 21. Rattle gives n = 21 as a counterexample to the initial invariant end ≤ 20. The multiplication at the 21st step would require 51090942171709440000, exceeding 9223372036854775807. The supplemental br_21 case widens the invariant as well. Its theorem rejection moves to the proof of the bound k + 1 ≤ 20, with 21 in the diagnostic.
* **br_constant** retains the total source and replaces the measure with zero. Rattle rejects the proof with exactly one open goal, loop-i-smaller, confirming that strict decrease was checked.

## Replay and measurements

Run `sha256sum -c SHA256SUMS` from the extracted root. Exact commands, source digests, raw logs and successful output digests are in manifest.json. The archived sources include diagnostic cases. Binaries and caches are excluded. The primary proof command is a default Bazel build with Rattle proof checks enabled. The separate code group lacks theorem checking. It was run after the main proof builds and may reuse their objects. The runner records each underlying exit separately, including expected failures.

Use the prepared warm sandbox only. Place case directories, MODULE.bazel and audit wrappers under /workspace/proof. Place run.sh and pins.sh in /workspace/bridge/bundle with a fresh logs directory separate from the archived evidence. Stop on a failed cache preflight. The original commands ran in this order.

```bash
cd /workspace/proof
python3 audit-core.py core > ../bridge/bundle/logs/cache.log 2>&1 || exit 1
bash ../bridge/bundle/run.sh iter00.theorem
bash ../bridge/bundle/run.sh iter01.theorem
# Only after checking the partial success
bash ../bridge/bundle/run.sh iter_total.theorem iter01.code iter_add.code iter_add.theorem iter_init2.code iter_init2.theorem iter_21.code iter_21.theorem iter_total.code
bash ../bridge/bundle/pins.sh pins_partial.theorem pins_total.theorem
bash ../bridge/bundle/run.sh iter_goals.theorem
bash ../bridge/bundle/run.sh br_21.theorem br_constant.theorem
```

The pinned unofficial rattle-tools/rattle-toolchain 0.2.0 identifies upstream `3237c1496bb7566637d2bacf51c67d8c984d4e56`. Rechecked compiler SHA-256 `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`, Bazel 9.3.1 SHA-256 `7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c`. The core preflight ran zero build actions. Limits were 16 GiB cgroup memory, four CPU equivalents, one Bazel job, 9000 Bazel memory resource, 1400m JVM heap cap and 120 s timeout per invocation with 10 s grace. The guard stops above 12 GiB anonymous memory or below 4 GiB free disk. No guard, timeout or OOM occurred.

| Run | Exit | m:ss | Peak RSS KiB | Cgroup B | Anon B | Outcome |
|---|---:|---:|---:|---:|---:|---|
| cache | 0 | 0:17.49 | 470084 | 5095964672 | 542138368 | cached |
| iter00.theorem | 1 | 0:20.93 | 545356 | 5685993472 | 1003311104 | diagnostic goals |
| iter01.code | 0 | 0:11.98 | 434528 | 5193953280 | 497782784 | code built |
| iter01.theorem | 0 | 0:27.38 | 535768 | 5699817472 | 1014628352 | theorem checked |
| iter_total.code | 0 | 0:12.56 | 450700 | 5200662528 | 524902400 | code built |
| iter_total.theorem | 0 | 0:23.35 | 536196 | 5669085184 | 955797504 | theorem checked |
| iter_add.code | 0 | 0:11.55 | 434036 | 5165273088 | 492867584 | code built |
| iter_add.theorem | 1 | 0:20.73 | 537220 | 5739618304 | 1018511360 | proof rejected |
| iter_init2.code | 0 | 0:11.66 | 489656 | 5266722816 | 564248576 | code built |
| iter_init2.theorem | 1 | 0:18.90 | 544472 | 5728616448 | 1003884544 | proof rejected |
| iter_21.code | 0 | 0:10.20 | 448060 | 5200998400 | 520720384 | code built |
| iter_21.theorem | 1 | 0:20.33 | 542000 | 5769588736 | 1064906752 | proof rejected |
| pins_partial.theorem | 0 | 0:20.78 | 502496 | 5657571328 | 969990144 | theorem checked |
| pins_total.theorem | 0 | 0:22.10 | 493764 | 5657235456 | 962772992 | theorem checked |
| iter_goals.theorem | 1 | 0:20.90 | 523888 | 5661032448 | 968941568 | diagnostic goals |
| br_21.theorem | 1 | 0:18.80 | 535848 | 5630181376 | 939302912 | proof rejected |
| br_constant.theorem | 1 | 0:21.30 | 548188 | 5713465344 | 1020760064 | proof rejected |

GNU time reports largest individual process RSS. Cgroup columns give independent whole-sandbox peaks sampled every 100 ms in bytes, including file cache in total. They are warm-build observations.

The original Maraca-PL invocation from the pinned UnifyWeaver root after loading the sandbox environment was as follows.

```bash
BUNDLE=/workspace/bridge/bundle /workspace/local/usr/bin/time -v timeout 60 swipl -q -g "consult('../bridge/bundle/maraca.pl'),study" -t halt tests/test_rattle_target.pl > ../bridge/bundle/logs/maraca.log 2>&1
```

See MARACA.md and logs/maraca.log for SWI-Prolog 9.2.9 syntax, fragment limits and witness checks. The independent handoff command reproduced the same checker output. No original checkout, generator or submodule pin changed.
