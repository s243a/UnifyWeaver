# Conformance compiler loading: private opt-in pilot

This is a harness-only isolation slice on `b49423e41d7a41199ba8efb5190e96822dae4b67`.
It is **not deployed**, not a change to selected CI jobs, and not a claim that
the selected backend has no shared dependencies. No workflow, live planner,
required-check name, or #4715 report-only trial rule is changed. The January 6
trial gate is untouched. Independent review precedes any draft publication.

## Behavior

`tests/test_wam_cross_target_conformance.pl` formerly imported all 13 backend
compiler modules before reading the target filter. A small explicit loader now
does that at initialization. Its default mode is still `all`: every compiler
loads, even if only one target is to run. The historical default execution
selection is still Scala and Elixir; missing default toolchains still skip.
An explicitly requested target with no toolchain still fails through the old
selection rules. No query, expectation, xfail, skip, or adapter body is changed.

`CONFORMANCE_LOAD_MODE=selected` opts into loading only the compiler families
named by `CONFORMANCE_TARGETS` (or the same defaults when unset). Kotlin, F# and R
mode aliases share their one family, and family load order remains historical.
The public `run_target_conformance/1` path also ensures its compiler is loaded,
so direct calls after initialization do not depend on the original selection.
Unknown load modes/target names, including mixed valid/invalid selections,
fail nonzero instead of accidentally running zero tests. The selected runtime
compiler's actual transitive/shared dependencies remain loaded normally.

The fresh all-compiler syntax/import/directive check is:

```sh
swipl -q -f init.pl -s tests/check_wam_conformance_loads.pl
```

It ignores the target filter and loads all 13 families without their external
runtime toolchains. All existing workflow invocations still get that coverage
through the default `all` mode. If selected mode is ever proposed for CI, first
wire a separate fail-closed fresh-process full-load check into full/main/core
coverage, independently review transitive dependencies, and only then consider
selector narrowing. This pilot does none of those workflow/selector changes.

## Failures are not warnings of success

SWI 9.2.9 can print syntax, import or directive errors without making
`use_module/2` fail; a final `halt(0)` can turn that into a false green. During
each compiler load the helper observes error messages and the specific failed
directive/initializer warning terms, without suppressing their diagnostics.
It verifies the writer is defined, exported and imported from the expected
module. Harness initialization and the standalone check catch failure and
exit 1, even with the existing `-g run_tests -t halt` invocation.

Normal singleton/discontiguous warnings are not promoted to errors. The first
family's time includes shared compiler loading. Load checks must run in a
fresh process: this is not an audit of modules loaded earlier by arbitrary
callers. These message shapes were tested on native SWI 9.2.9; rerun the fault
suite on the deployment SWI version before promoting the pilot. No dependency
on the separate unreviewed Haskell false-green repair is introduced.

## Native commands and observations

Native SWI 9.2.9 was run through the isolated Debian-package wrapper shared by
the proof tests on the Dot cloud. Python and GCC backends actually executed.
No run on John's computer, no installation there, no GitHub push or CI trigger.

```sh
# Unchanged full-load behavior; same test selection as before:
CONFORMANCE_TARGETS=python swipl -q -f init.pl \
  -s tests/test_wam_cross_target_conformance.pl \
  -g '(run_tests(wam_cross_target_conformance)->halt(0);halt(1))'

# Private opt-in selected loading, same Python query set:
CONFORMANCE_LOAD_MODE=selected CONFORMANCE_TARGETS=python swipl -q -f init.pl \
  -s tests/test_wam_cross_target_conformance.pl \
  -g '(run_tests(wam_cross_target_conformance)->halt(0);halt(1))'

SWIPL=/path/to/swipl python3 -m unittest tests/test_wam_conformance_loading.py -v
```

- **19 Python subprocess tests pass.** Every child is fresh; faults are planted
  in a disposable copy, never in the checkout. Controls cover an unrelated
  Haskell syntax error with a real Python `member` run, selected Python syntax
  error, selected missing module, shared WAM syntax error, imported Python
  emitter syntax error, failed directive, failed initializer and throwing
  initializer. All applicable selected/full checks end nonzero. The original
  file is restored after each control. Unknown targets/modes, every registered
  target, aliases, default families, later explicit loads and xfail policy
  are covered. The standalone full check catches the unrelated syntax fault.
- **Full Python conformance:** all 496 vectors in 64 nonempty generated
  projects were run on the base and both candidate modes (69 registered
  program names, 68 unskipped, four with no queries). All three end nonzero
  with the *same* existing mismatch: `python/clause_redo`,
  `crd_ok/1([select])`, expected true, got false. No other hard discrepancy
  was reported; existing tolerated xfails and `catch_goal` skip remain.
- **C smoke:** `CONFORMANCE_PROGRAMS=member,builtins,fib`, 3 programs and 14
  vectors, passes on the base and both candidate modes.
- **Existing xfail-policy + runner-contract suites:** 27 available tests
  execute on both base and candidate, 25 pass. The same two Go controls
  `go_true_control` and `go_false_control` fail on both. Unavailable external
  runtimes are condition-skipped as before. The 13 xfail-policy tests pass.
- **All compiler load checks:** all 13 families load cleanly on the candidate
  in default mode and in the fresh standalone command. This does not mean all
  backend runtime conformance suites were executed.

The policy/runner and full Python failures above are inherited, not silenced,
and are not evidence of a regression-free full CI matrix. No new discrepancy
was found in the selected/all comparisons. The review package retains raw logs.

## Timings: diagnostic load cost only

`prototypes/ci_lazy_targets/measure_loads.py` starts a new SWI process three
times per case. The local observed median is 2.408 s for the original eager
harness, 2.403 s for candidate `all`, and 0.744 s for candidate selected Python.
Selected family medians range from 0.596 s (Kotlin) to 1.261 s (Go). Every
family's measured load time is available as `ct_compiler_load_seconds/2` and
printed with `[conformance-load]`; the JSON receipt includes all observations.

These are cloud load-only observations with warm/unspecified OS caches and
concurrent work, not controlled performance benchmarks. They neither estimate
the 10–20 minute backend suites nor show a critical-path CI throughput gain.
The main value is a testable dependency boundary; future selectors still need
their own coverage/failure evidence.

## Post-review target-selection hardening

The separately reviewed parent could load a whitespace-bearing target (for
example tab and CR/LF surrounding `python`) but silently skip its conformance
test: loading trimmed more characters than runtime selection. Both now use
one tokenizer. Unset and exactly empty environment values still select the
historical defaults; an explicit whitespace-only list, blank list member or
unknown target fails closed. The runtime re-reads temporary selections and
still supports the synthetic missing-toolchain policy probe without admitting
it as an initial compiler target.

The 19 original controls plus four new regression tests pass on native SWI
9.2.9. The actual whitespace Python `member` test passes in both all/selected
modes; on the parent both subcases fail the execution-marker regression even
though the subprocess exits successfully. A fresh all-compiler load still
loads 13 families. Recent hosted job 53160196184/164618905918 reports SWI 9.2.9
(Ubuntu `9.2.9+dfsg-1.1build1`); the local replay uses Debian
`9.2.9+dfsg-1+b1`, the same upstream release, not the identical hosted build.
No live workflow or planner change is made.
