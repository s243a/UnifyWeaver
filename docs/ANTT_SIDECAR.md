# Standalone AnTT mathematical sidecar (first experimental slice)

This is an opt-in model emitter, deliberately independent of Rattle
code generation, the target registry and the Maraca-PL theorem-admission
workflow. It generates **candidate** AnTT mathematical models and proofs.
No AnTT checker is run by the emitter. The native build/proof gate is still
blocked until an approved isolated worker and authenticated toolchain inputs
are available; Maraca syntax acceptance is not a proof verdict.

## API and accepted source

Load `src/unifyweaver/targets/antt_sidecars.pl` explicitly. Call
`antt_sidecar_package(+Profile, +SourceText, -Package)` with the sole profile
`factorial_nat`, a SWI string (at most 16384 characters) containing exactly
these two ordered clauses modulo variable and predicate renaming, and a
fresh, unattributed output variable:

    factorial(0, 1).
    factorial(N, F) :- N > 0, N1 is N - 1, factorial(N1, F1), F is N * F1.

The clause text is parsed as terms, not consulted or executed. The complete
stored term shape is matched by variant equality, not by unification with a
pattern. This matters for variable aliasing, guard/decrement/order and
additional clauses/goals. It assumes standalone clauses with ordinary Prolog
arithmetic; no user/module-specific operator or predicate overrides are
modeled. The name must be 1–64 ASCII characters, lowercase first, followed
by ASCII alphanumerics/underscore; existing system predicates of arity 2
are refused. The API rejects directives, quasiquotations, literal EOF terms,
extra terms, attributed outputs and anything else outside this exact slice.
Rejection raises `refused(Reason)`; unexpected runtime errors propagate.

Result:

    package(Name/2, factorial_nat,
            [file('antt-project.json', Project),
             file('src/Lib.antt', Root),
             file('src/Model.antt', Model),
             file('src/Consumer.antt', Consumer)])

The model/member names are fixed rather than interpolated from source;
`Name/2` records the corresponding predicate in package metadata. Aliases
and variable renaming yield identical text. Nothing is written, loaded,
registered, compiled or admitted by this API.

The model uses the ordinary inductive `std.Nat.ℕ`, not `RattleIntegers`
or an i64. At nonnegative integral input the source recurrence maps to
`factorial zero = suc zero` and
`factorial (suc n) = suc n * factorial n`. Two candidate public path lemmas
state these equations and open the definition *locally* for `refl`.
The separate `Consumer` names the public exports without unfolding.
Recurrence is structural over ℕ; the eventual AnTT checker must validate
this, the proof terms, imports, and the published interfaces.

This is not a general Prolog semantics proof, an i64 or overflow/termination
contract for machine code, positivity/monotonicity proof, an actual Rattle
library proof, a WAM/binary/compiler-wide equivalence result, or certification
of any resource bound. It is not an admitted theorem. Negative input is
outside the Nat model. SWI exact integers above i64 are part of the
mathematical source oracle only.

## Use and lightweight tests

For example, from the root of a checkout:

    swipl -q -s tests/antt_sidecar/emit_cli.pl -- --source tests/antt_sidecar/inputs/factorial.pl --part model

The test CLI prints one member on stdout with UTF-8, returns 2 for refused
input, and 3 for unexpected errors. `--part` can be `project`, `lib`, `model`
or `consumer`; users can save these into a fresh directory with their
corresponding names. The CLI is not target registration.

Require the existing Maraca submodule pinned by the checkout. The lightweight
test fails if the parser is missing or not accepted; it is not a skip:

    swipl -q -s tests/antt_sidecar/test_sidecar.pl -- tests/rattle_check/maraca-pl/prolog/antt_syntax.pl

It checks the package and all four golden files, deterministic alpha-renaming
and name-boundary behavior, shape/API refusals, directive/attribute callback
non-execution, and a finite oracle through the two trusted Prolog fixtures.
Maraca syntax is separately checked on all three emitted AnTT files, on two
well-formed false-proof controls, and on an intentionally malformed control.
The two mathematical controls are independent of source refusal tests:
`controls/false_theorem.antt` changes only the base equation's RHS to `zero`;
`controls/wrong_base.antt` changes only the model's base body to `suc (suc zero)`.
For both the `factorial_base = refl` proof remains unchanged. The former
changes the theorem, the latter the definition; a future theorem checker
should reject each at the base declaration. **Maraca's acceptance of both is
expected and establishes only grammar**, not type checking or proof failure.

## Future native proof gate (not run or authorized here)

The intended upstream AnTT version is
`anthropics/rattle@3237c1496bb7566637d2bacf51c67d8c984d4e56`.
With separately approved authenticated AnTT binaries and standard-library
tree, place that `antt/lib` directory as the read-only sibling `std` of
each generated package (not an ambient mutable library). The fixed
`antt-project.json` mounts it as `../std`, without native extensions, axioms
or extra project flags. `src/Lib.antt` declares both modules.

In a future isolated bounded worker, independently regenerate the exact
positive files and both control packages, use separate fresh directories
and caches, and run a whole-library source check, for example:

    ANTT_CACHE_DIR=<fresh-private-cache> antt check --no-cache src

The positive package must check both `Model` and `Consumer`, without holes or
axioms, and the negative controls must obtain a concrete theorem rejection of
`factorial_base`, not just a process timeout, import/build failure, memory
error or separately broken consumer. Record exact source/tool/library hashes,
actual flags, module coverage and complete diagnostics; recheck with an
approved independent slow kernel if appropriate. Do not pass
`--allow-holes`, `--allow-axioms`, `--interfaces` or link/cached proof evidence
as a substitute. Treat resource exhaustion as inconclusive.
Nothing in this recipe authorizes a build or proof run today.

Reference anchors read at the upstream pin, for the syntax/architecture
choices (full proof checking is deferred):

- `antt/README.md`: blob `e4bd253a3aefd489ba5b06c89bc88b93e9a6024e`
  (trusted base and fresh-cache slow kernel distinction).
- `antt/docs/primer.md`: blob `ba58a416cce223b308f3d156526f83ea69da5368`
  (§2.1 project/whole-library check; §4.8 module paths; §4.11 controlled
  unfolding).
- `antt/lib/antt-project.json`: blob `cbde88242e19ef9c76f34b6e70a4c398063172dc`.
- `antt/lib/src/Nat.antt`: blob `529ec35a331dd934800bf4c7e01a08322fc7eae5`
  (inductive `zero`, `suc`, `ℕ`; multiplication `◌*◌`).
- `antt/lib/src/Path.antt`: blob `cf8d736247280eb722645b410c885e339b22446f`
  (`refl`, `◌≡◌`).
- Existing UnifyWeaver Rattle factorial fixture uses a different mathematical
  representation (`Prim.Native.Nat`, `RattleIntegers.Integer`) required by that
  target. This new model does not change its fixture or specs.

The Lean and AnTT pilot APIs both classify the exact ordered two-clause
factorial shape as mathematical recursion. That source-shape normal form
is a possible reusable lowering seam later; avoid coupling or a broad IR
redesign until several independently checked proof slices exist.
