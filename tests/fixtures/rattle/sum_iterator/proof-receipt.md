# Symbolic sum over an i64 slice

UnifyWeaver `09cdd2a1efd4e0629bdac17fa8dac4ddd8e80f77` · Maraca-PL `be212771914a232ea6ddd5fb3f855a9f14e2af3b` · isolated Linux cloud sandbox

**The generated partial function passed the Rattle theorem and typing checks with proof sidecars.** The separate total copy and a library of three total callers also passed. The slice may have any length allowed by the target model. Each input element and the seed are i64. The required condition remains PrefixSumsFit seed items.now and the postcondition remains the left fold of mathematical addition starting at the seed. There is no new numeric bound or assumption.

| Checked target | Evidence | Theorem output SHA-256 |
|---|---|---|
| sum02 | Original partial source | `bf027f0acfadefad7de966be0f7ebfd4c3a2029b519b90eb6be403a256f81933` |
| sum_length | Total copy with suffix length | `291a73b2cc5521cbacba47c0a01a02dc6a1d54f0f2d8a9147eb959a5a9b429a9` |
| sum_pins | Total clients, boundary cases and overflow witness | `4bc09aa816f84721e3ba48db4f18341d6112a15727b9f004989016796488141f` |

The registry regenerated tests/fixtures/rattle/test_sum.rt (SHA-256 `0a55482213565f0388c021f1bbfd6e8128917ef96038cb43e97834cdbaa7b5cd`) and test_sum_specs.antt (`d374c90b500893721f0bfbe141a728f9ddb70324d2d22b146c3d523705b23795`) exactly. Both originals are in reference/. sum02/src/lib.rt retains every byte including the historical warning. sum_length changes only #[partial] to #[total]. The extended spec copies preserve the recursive predicate verbatim, add imports and prove lemmas in the defining module. The two consumers use identical proofs/Lib.antt without unfolding PrefixSumsFit. The total module also exports two introduction rules for callers. No new axiom, admission, unsafe assumption, generator or core change was used.

## What the proof establishes

The original code-only build succeeds. With only the default tactic, sum00 leaves overflow_add-acc and returns open. sum01 adds the invariant and checked spec lemmas, leaving overflow_add-acc, loop-item-preserved and returns. sum02 supplies the bridge proofs. With all tactics and answers removed, sum_goals exposes the six total obligations for settling, initialization, addition safety, preservation, strict decrease and return. The first total attempt sum_total was rejected for a type error. std.List.length returns a different Nat type. The successful sum_length uses native.List.length in the generated measure type.

The pinned shared slice contracts are in library/third_party/rust/core/src/slice/iter.rt lines 48–53 and 106–110 and library/third_party/rust/core/specs/Traits/Iterator.antt lines 27–28, 126–128 and 142–143. The initial iterator equals the input list. Lifted YieldsFirstRef on Some x says the old list equals x.now followed by the new list. None requires both lists to be empty.

At the loop head there exists a processed prefix p such that items = p ++ rest, acc = foldl(add, seed, p) and PrefixSumsFit(acc, rest). The empty prefix initializes this state. On a yield, peel transfers the running fit predicate to the tail with the new mathematical sum. current extracts its i64 bounds even for the empty tail. This discharges the actual overflow obligation before using the update. step appends the singleton to p with append associativity and foldl-append. At None, finish uses the empty suffix to give the exact postcondition. For a yield, length(x ∷ xs) = 1 + length(xs), so the new suffix has strictly smaller natural length. The default tactic proves the decrease. No estimate of remaining work is used.

The partial contract promises the result on return. The total contract additionally establishes termination and nonpanic for admitted inputs under Rattle's model. See docs/REFERENCE.md lines 130–143 and docs/THREAT_MODEL_DETAILS.md lines 21–27 of the pin. This evidence covers Rattle library checks. It gives no stack or OOM guarantee and no linked binary, WAM, generator-wide or Prolog equivalence theorem.

## Controls and boundary clients

Code-only builds succeeded for the baseline, the three checked packages and four negative controls. Each control exited 1 at RattleTheorem. A missing proof alone does not establish falsity.

* **sum_init** initializes to zero. The seed-specific initialization answer is omitted. Only loop-item-init remains. With [] and seed 7 the result is 0 instead of 7.
* **sum_final** retains the original source. The spec drops the running-head fit check and recursively checks only the final total, as in the repository mutant. Its peel rule becomes identity. The invalid current lemma and its dependent addition proof are omitted. Only overflow_add-acc remains. With MAX and [1,-1] the first result is 9223372036854775808, while the final mathematical result is MAX. The checked sum_pins witness proves final fit, failure of the original prefix condition and failure of the intermediate fit. Maraca independently exhibits the overflow under the weakened requirement.
* **sum_const** replaces only the measure with zero. Only loop-item-smaller remains. Even a single yield would require 0 < 0. This refutes the measure and leaves the program's actual termination intact.
* **sum_false** adds a standalone claim that MAX + 1 fits i64 to the accepted client proofs. Rattle reports the concrete failed comparison `9223372036854775808 ≤ 9223372036854775807`.

The diagnostic sum_caller leaves three call preconditions open. In sum_pins, imported empty_fit and cons_fit establish the prefixes. The total callers check [] starting at 7 returns 7, [1] starting at MAX − 1 returns MAX, and [-1,1] starting at MAX returns MAX. The opposite ordering is checked mathematically without an invalid call.

## Reproduction

Run `sha256sum -c SHA256SUMS` and `python3 verify.py` in the extracted root. The verifier checks recorded results and byte relationships. Rerunning the theorem check requires the warm toolchain. The manifest lists per-package input hashes, exact commands, observed output digests, raw logs, diagnostics and measurements. Compiled objects, caches and credentials are excluded.

From the pinned UnifyWeaver checkout with the pinned submodule, run `bash scripts/setup_local.sh`, `mkdir -p output/advanced` and `timeout 120 bash ../sum/bundle/regenerate.sh` with the bundle at ../sum/bundle and SWI-Prolog 9.2.9 available. This writes scratch copies in ../sum. The six selected native contract checks passed. See MARACA.md for exact cross-check commands, supported cases and limitations. The original registry-only invocation was silent. Its repeat and the six checks are in logs/regenerate.log.

The prepared sandbox uses /workspace/proof with the recorded Bazel executable, Java trust store, MODULE files, case directories, audit wrappers and warm output root /workspace/bcache. The local Rattle distribution is its sibling as specified in MODULE.bazel. Use a separate copy of the scripts under /workspace/sum/bundle with a fresh logs directory. Do not overwrite the evidence. These are the replay commands, ordered for serial execution. The runners tolerate expected theorem exit 1 and print the underlying result. Compare each against the table. Stop if the core is cold.

```bash
cd /workspace/proof
python3 audit-core.py core > ../sum/bundle/logs/cache.log 2>&1 || exit 1
bash ../sum/bundle/run.sh sum00.theorem sum00.code sum01.theorem sum02.theorem
bash ../sum/bundle/run.sh sum_total.theorem sum_final.theorem sum_init.theorem sum_length.theorem
bash ../sum/bundle/pins.sh sum_caller.theorem
bash ../sum/bundle/run.sh sum_const.theorem sum_goals.theorem
bash ../sum/bundle/code.sh > ../sum/bundle/logs/group.code.log 2>&1
bash ../sum/bundle/pins.sh sum_pins.theorem sum_false.code sum_false.theorem
```

Code-only uses --output_groups=code and can reuse cached objects. The default builds check proofs. The positive primary .theorem, .typing and .contracts files were nonempty. Empty .tests.theorem files were excluded from that evidence.

## Toolchain and limits

Unofficial rattle-tools/rattle-toolchain 0.2.0, upstream anthropics/rattle `3237c1496bb7566637d2bacf51c67d8c984d4e56`. Compiler SHA-256 `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`. Bazel 9.3.1 SHA-256 `7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c`. The retained release archive matched its checksum and all 32,695 installed entries matched its SHA256SUMS. See logs/toolchain.log. These checks identify the community distribution. They do not establish a source bootstrap or independent trust in the compiler.

Warm core preflight ran zero build actions. The cgroup allowed 16 GiB and four CPU equivalents. Each Bazel invocation used one job, a 9000 memory resource setting, a 1400m JVM heap cap, a 120 s timeout with 10 s grace and a guard at 12 GiB anonymous memory or below 4 GiB free disk. No timeout, guard or OOM occurred. GNU time reports max RSS for a process in the timed invocation, not aggregate simultaneous memory. Cgroup memory.current includes cache and other activity. Anonymous memory is separately sampled. Both are sampled at approximately 100 ms and may miss short peaks. Some clients waited on the same Bazel lock. Times include such waits. The grouped code row covers six targets together.

| Run | Exit | m:ss | Peak RSS KiB | Cgroup B | Anon B | Outcome |
|---|---:|---:|---:|---:|---:|---|
| cache | 0 | 0:15.39 | 439492 | 5426880512 | 500723712 | cached |
| group.code | 0 | 0:17.54 | 431236 | 6426877952 | 967393280 | code built |
| sum00.code | 0 | 0:15.23 | 481004 | 5547171840 | 562413568 | code built |
| sum00.theorem | 1 | 0:31.05 | 528372 | 6009229312 | 985468928 | open goals (diagnostic) |
| sum01.theorem | 1 | 0:32.18 | 529264 | 6020186112 | 993263616 | open goals (diagnostic) |
| sum02.theorem | 0 | 0:20.13 | 514784 | 6038433792 | 1009496064 | theorem checked |
| sum_total.theorem | 1 | 0:17.50 | 516940 | 6023700480 | 967827456 | measure type error |
| sum_length.theorem | 0 | 0:43.19 | 519676 | 6023761920 | 989798400 | theorem checked |
| sum_goals.theorem | 1 | 0:17.34 | 511644 | 6428499968 | 968368128 | open goals (diagnostic) |
| sum_init.theorem | 1 | 0:18.24 | 522024 | 6022430720 | 988692480 | open goal (control) |
| sum_final.theorem | 1 | 0:16.72 | 524484 | 6026108928 | 970567680 | open goal (control) |
| sum_const.theorem | 1 | 0:19.67 | 522692 | 6396661760 | 943296512 | open goal (control) |
| sum_caller.theorem | 1 | 0:18.86 | 489600 | 6185713664 | 912330752 | open goals (diagnostic) |
| sum_pins.theorem | 0 | 0:48.82 | 522164 | 6493179904 | 1034674176 | theorem checked |
| sum_false.code | 0 | 0:10.59 | 414444 | 5901086720 | 472399872 | code built |
| sum_false.theorem | 1 | 0:17.58 | 512020 | 6375616512 | 920457216 | false fact rejected |

## Smallest next abstraction

Generate only a proof sidecar for a single accumulator over a shared slice. Parameterize the pure fold step and a residual safety predicate with one-step safety and tail-preservation lemmas. Reuse the split, singleton-extension, empty-suffix and suffix-length proofs. Require representability of each machine update by proof, or separately design a checked error-returning implementation where that precondition is absent. No such generator change was made here.
