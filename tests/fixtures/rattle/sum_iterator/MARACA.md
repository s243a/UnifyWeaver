# Maraca-PL handoff for the symbolic sum

Use the private archive with UnifyWeaver `09cdd2a1efd4e0629bdac17fa8dac4ddd8e80f77` and its `tests/rattle_check/maraca-pl` gitlink `be212771914a232ea6ddd5fb3f855a9f14e2af3b`. No submodule changes. My check used SWI-Prolog 9.2.9. The independent pass should preserve the exact inputs, including negative controls.

In the extracted bundle run `sha256sum -c SHA256SUMS`. In the pinned UnifyWeaver checkout, with the submodule present, run the following using an absolute path to the extracted bundle. Keep the new log outside the evidence directory.

```bash
export BUNDLE=/absolute/path/to/bundle
swipl -q -g "consult('$BUNDLE/maraca.pl'),study" -t halt tests/test_rattle_target.pl > ../independent.log
diff -u "$BUNDLE/logs/maraca.log" ../independent.log
```

The driver reads the exact src/lib.rt, specs/Lib.antt, proofs/Lib.antt and proofs/Invariants.antt of five packages. Each gets four syntax checks, then ten calls of classify_input with the full module and ten with the minimal module. The source oracle is source_sum/2 in tests/test_rattle_target.pl. The ten inputs include i64 minimum and maximum, zero, an empty list, cancellation in both orders and a longer mixed-sign prefix. This is a bounded checker on concrete inputs. It does not interpret the AnTT proof terms or the decreasing measure.

| Package | Full module | Minimal module |
|---|---|---|
| sum02 | 10 unsupported declarations | 7 held(ok), 3 refused(panics) |
| sum_init | 10 unsupported declarations | 5 postcondition counterexamples, 2 held(ok), 2 refused(stronger), 1 refused(panics) |
| sum_final | 10 unsupported declarations | 7 held(ok), 3 overflow counterexamples under requires |
| sum_length | 10 unsupported total attributes | 10 unsupported total attributes |
| sum_const | 10 unsupported total attributes | 10 unsupported total attributes |

All 20 syntax results were ok. Of 100 classifications, 70 are outside this pinned fragment, 30 supported. Treat not_in_fragment as unsupported. A syntax pass gives no theorem verdict. A refused(panics) input lies outside the precondition. A held(cex(...)) result witnesses a violation under the precondition.

Minimal uses reference/test_sum_specs.antt, except sum_final which uses reference/final_only.antt. Each minimal predicate definition is byte-identical to the definition in its extended file. The only semantic mutation of the final-only definition deletes the running-head fit check and retains the base fit check. The original generated comments on this mutant describe the original. No source attributes were rewritten for Maraca.

* With seed 9223372036854775807, [-1,1] passes the original contract and [1,-1] is refused. The final-only variant admits [1,-1], then overflows on the very first addition. Compare the independent theorem witness in sum_pins/proofs/Lib.antt and the failed false_fit in logs/sum_false.theorem.log.
* With [] and seed 7 the initializer mutant returns 0. The expected result is 7.
* sum_length and sum_const have identical executable input bytes. Their measures differ only in proofs/Invariants.antt. An interpreter cannot discriminate those proofs. See logs/sum_const.theorem.log for the failed strict decrease.
