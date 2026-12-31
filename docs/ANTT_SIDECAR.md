# Standalone AnTT mathematical sidecars (experimental)

This is an opt-in model emitter, deliberately independent of Rattle
code generation, the target registry and the Maraca-PL theorem-admission
workflow. It generates **candidate** AnTT mathematical models and proofs.
No AnTT checker is run by the emitter. A separate opt-in replay using the
unofficial rattle-tab WASM build and the separate archived native research
receipts are documented below. A production trust-admission or independent
reproduction gate remains outstanding; Maraca syntax acceptance is not a
proof verdict.

## API and accepted source

Load `src/unifyweaver/targets/antt_sidecars.pl` explicitly. Call
`antt_sidecar_package(+Profile, +SourceText, -Package)` with one of the
explicit profiles, `factorial_nat` or `sum_to_nat`, a SWI string (at most
16384 characters) containing exactly the profile's two ordered clauses
modulo variable and predicate renaming, and a fresh, unattributed output
variable. For `factorial_nat`, the accepted shape is:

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
extra terms, attributed outputs and anything else outside the selected
exact profile. Unknown or unbound profiles are refused without unifying
them. No implicit or inferred profile is selected.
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
Recurrence is structural over ℕ; the AnTT checker must validate this,
the proof terms, imports, and the published interfaces. The separate
archived evidence below records this check on the fixed factorial fixture.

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
changes the theorem, the latter the definition; a theorem checker should
reject each at the base declaration. **Maraca's acceptance of both is
expected and establishes only grammar**, not type checking or proof failure.

## Second experimental profile: `sum_to_nat`

This represents mathematical unary natural sum `n+(n-1)+…+0`, not a
signed integer list fold. It accepts **only** the following two ordered
clauses modulo variable and predicate renaming:

    sum_to(0, 0).
    sum_to(N, S) :- N > 0, N1 is N - 1, sum_to(N1, S1), S is N + S1.

The source guard, decrement, recursive call, base/result variables,
operator, and operand order are exact; even the commuted `S1 + N`
expression is refused. Factorial text is refused under `sum_to_nat`;
sum text is refused under `factorial_nat`. The output metadata is
`package(Name/2, sum_to_nat, Files)` with the same four fixed relative
paths as the factorial profile. The manifest names the separate
`uwsumto` project and mounts the same sibling std library. The model
uses the public inductive `std.Nat.ℕ` and `◌+◌` operator:

    pub sum_to : ℕ → ℕ
    sum_to zero = zero
    sum_to (suc n) = suc n + sum_to n

The candidate public path lemmas `sum_to_base` and `sum_to_suc`
express these base/successor equations with local `unfolding sum_to`
and `refl`. The separate Consumer's local `base_again` and `suc_again`
use the public lemmas, not direct unfolding. The source result is a
mathematical Nat model; no closed-form triangular-number identity,
general operation/refinement theorem, signed arithmetic/overflow,
runtime or machine termination guarantee is claimed.

This profile is an explicit opt-in model candidate. Its grammar and
SWI finite oracle checks do not establish AnTT acceptance or
mathematical proof validity. Native or browser-port checker evidence
for the earlier factorial profile does not transfer to it.

### Sum profile lightweight checks

The test CLI recognizes an explicit profile; omitting the profile
still uses the original factorial selection and yields unchanged bytes:

    swipl -q -s tests/antt_sidecar/emit_cli.pl -- --profile sum_to_nat --source tests/antt_sidecar/inputs/sum_to.pl --part model

Run the separate sum regression (still no native execution) against the
existing pinned Maraca parser:

    swipl -q -s tests/antt_sidecar/test_sum_to.pl -- tests/rattle_check/maraca-pl/prolog/antt_syntax.pl

It checks the four golden members and deterministic alias and name
behavior, cross-profile refusals, the original factorial bytes,
exact source-shape/API refusals, callback/directive non-execution, and
a finite SWI oracle against `n*(n+1)//2` for the supplied trusted source
fixtures. That oracle is not an AnTT proof of this closed form.
Three intentionally negative proof controls live under
`tests/antt_sidecar/sum_to/controls/`:
the false base theorem changes only the RHS to `suc zero`;
the wrong base changes only the model's initializer to `suc zero`;
the opaque consumer imports `refl` and replaces only
`base_again = sum_to_base` with `base_again = refl`.
The latter is a true proposition with insufficient local proof access,
not a false theorem. **All three are expected to pass Maraca grammar**;
their native proof outcomes are a separate research check. No normal
workflow, runtime registry, or trust-admission path is added here.

## Optional local replay with the unofficial browser-port WASM

This independent research check does not add a compiler target, CI job,
runtime dependency or theorem-admission path. It replays the exact factorial
golden package in a locally downloaded [rattle-tab](https://yacinealloul.github.io/rattle-tab/)
WASM checker, using its published JavaScript WASI host under Node (not a
native executable, not the browser UI). The host is in-memory and the
harness does not send source or results to a service. The browser replay does not modify the emitter or the
existing factorial SWI/Maraca test. Run the factorial SWI/Maraca test above
separately to establish equality of emitter output to the golden files.

The unofficial port's published page labels the upstream revision
`3237c14`; this is a label from its publisher, **not independently
reproduced compiler/build provenance or an authenticated upstream binary**.
The checked artifact bytes are pinned by SHA-256:

| Local asset | SHA-256 |
| --- | --- |
| `antt.wasm.gz` | `8bd3cb8e4133746feab5ceb6a7e0ee82a448dbc28088c30ffe48f3071b779f88` |
| unpacked `antt.wasm` | `c5625f0f9fa450c1910dc11796171b05f846fbec2e23ddf738ab0dbcf53d3f12` |
| `files.json` | `24efee2b8f2c1b9a1b4978da27bce0911b4ebfe5345296a69862785670932fdf` |
| `wasi.js` | `e14bc4e9ecb8442e8afd44628778628ba61ae6cf1f5a9020668bd3e2a4d9b578` |

Obtain the three published assets yourself in a fresh local directory;
review their provenance/host before running executable code. The harness
does not download anything and refuses altered assets before importing the
host or instantiating the checker. The packed library is kept byte-for-byte
and its `lib/` root becomes the sibling directory `std/` named by the
golden package's manifest. Do not substitute an ambient mutable standard
library. Browser-port assets, including the symlink-resolved virtual files,
are not a native authenticated standard-library inventory. In particular, the
packed `Nat.antt` and `Path.antt` bytes independently matched their resolved
upstream symlink targets at the full pin
`3237c1496bb7566637d2bacf51c67d8c984d4e56` (not an audit of the remaining
packed files or the WASM build).

From the repository root using Node 24.24.0:

    node tests/antt_sidecar/browser_wasm_check.mjs /path/to/local-assets

The driver starts four fresh child processes sequentially. Each has a
45-second wall-clock timeout, a 256 MiB V8 old-space setting, a 768 MiB
WASM linear-memory ceiling, a 256 MiB WASM code-space ceiling and one
WASM compilation task. These V8 settings are **not** a bound on total process
RSS, nor a substitute for OS or native-build resource isolation. Each
checker uses a fresh in-memory filesystem with exact fixed arguments
`antt check --no-cache -j 1 --arena-nodes 500000 package/src`. There
are no allow-holes, allow-axioms or interface shortcuts.

Expected and observed on the pinned published build:

| Case | Whole-package result | Model | Consumer |
| --- | --- | --- | --- |
| positive | exit 0; 5 declarations | 3 accepted, 0 rejected, 0 holes | 2 accepted, 0 rejected, 0 holes |
| false theorem | exit 1; expected `Path ℕ 1 0`, found `Path ℕ 1 1` | `factorial_base` TypeMismatch; 2 other declarations accepted | 1 accepted; `base_again` skipped as dependent on rejected lemma |
| wrong base body | exit 1; expected `Path ℕ 2 1`, found `Path ℕ 2 2` | `factorial_base` TypeMismatch; 2 other declarations accepted | 1 accepted; same dependency refusal |
| opaque consumer | exit 1 | all 3 accepted | `base_again = refl` fails TypeMismatch, explicitly reports `factorial` does not unfold here; successor lemma consumer still accepted |

All four check `Lib` (no declarations), with seven dependency modules
elaborated. The opacity control adds the `refl` import and replaces only
`base_again = factorial_base` with `base_again = refl`; the unchanged
positive consumer thereby demonstrates use of the exported lemma where
reduction alone is insufficient. The driver specifically checks these
diagnostics and per-module counts, not just exit codes. It prints one JSON
receipt per case with actual arguments, package member hashes, asset hashes,
diagnostics, checker exit and measured linear memory/time. Traps, timeouts,
resource failures, missing imports and digest mismatches are inconclusive
and fail the research harness.

These results are evidence from the **unofficial browser-port checker**.
They do not themselves establish native pinned-toolchain results,
authenticated provenance, independent kernel review, theorem-import trust,
machine or resource verification.

## Archived native research checks (separate from browser replay)

The [native factorial evidence archive](../tests/fixtures/antt/factorial_native/README.md)
contains the exact fast- and proved-kernel ZIPs and the corresponding
worker receipts. The native worker built from the upstream pin in private
scratch and recorded five accepted declarations in the positive source
fixture and three expected negative source controls. It subsequently checked
1,172 submitted core items across 10 modules with the proved kernel, including
five explicitly checked names and three further core negative controls.
The three Model names are public; the two Consumer names are local definitions,
not new public exports. The records distinguish source rejection from
dependent declarations being skipped.

The checked core types and assumptions are evidence about the submitted
terms, not a source-to-core fidelity or general module-privacy proof.
The kernels share provenance, toolchain and parts of their infrastructure;
the upstream account of its translated kernel's Lean proof says it is
unpublished. Offline receipt validation is not another kernel run, and the
recorded sampled limits are not a resource guarantee. No theorem-import
authority, production trust, executable Rattle, machine arithmetic, ABI,
WAM or codegen claim follows. The emitter and browser replay harness are
unchanged.

## Future native reproduction and trust gate (not authorized by the harness)

The intended upstream AnTT version is
`anthropics/rattle@3237c1496bb7566637d2bacf51c67d8c984d4e56`.
With separately approved authenticated AnTT binaries and standard-library
tree, place that `antt/lib` directory as the read-only sibling `std` of
each generated package (not an ambient mutable library). The fixed
`antt-project.json` mounts it as `../std`, without native extensions, axioms
or extra project flags. `src/Lib.antt` declares both modules.

For independent reproduction in a separately approved isolated bounded
worker, independently regenerate the exact positive files and all three
control packages (including the opacity variant), use separate fresh directories
and caches, and run a whole-library source check, for example:

    ANTT_CACHE_DIR=<fresh-private-cache> antt check --no-cache src

The positive package must check both `Model` and `Consumer`, without holes or
axioms, and the false-theorem and wrong-base controls must obtain a concrete theorem
rejection of `factorial_base`. The opacity control must reject direct
`refl` for `base_again` while the Model still checks. A process timeout,
import/build failure, memory error or separately broken consumer is not
a proof rejection. Record exact source/tool/library hashes,
actual flags, module coverage and complete diagnostics; recheck with an
approved independent slow kernel if appropriate. Do not pass
`--allow-holes`, `--allow-axioms`, `--interfaces` or link/cached proof evidence
as a substitute. Treat resource exhaustion as inconclusive.
Nothing in this recipe authorizes a build or proof run today.

Reference anchors read at the upstream pin, for the syntax/architecture
choices (including archived fixture verification and outstanding trust gates):

- `antt/README.md`: blob `e4bd253a3aefd489ba5b06c89bc88b93e9a6024e`
  (trusted base and fresh-cache slow kernel distinction).
- `antt/docs/primer.md`: blob `ba58a416cce223b308f3d156526f83ea69da5368`
  (§2.1 project/whole-library check; §4.8 module paths; §4.11 controlled
  unfolding).
- `antt/lib/antt-project.json`: blob `cbde88242e19ef9c76f34b6e70a4c398063172dc`.
- `antt/lib/src/Nat.antt`: symlink blob `529ec35a331dd934800bf4c7e01a08322fc7eae5`;
  resolved `antt/third_party/lean4/lib/src/Nat.antt`, content blob
  `67d3bf4d95cda92efb5a1976cb5d03c497667b6d`
  (inductive `zero`, `suc`, `ℕ`; multiplication `◌*◌`).
- `antt/lib/src/Path.antt`: symlink blob `cf8d736247280eb722645b410c885e339b22446f`;
  resolved `antt/third_party/redtt/lib/src/Path.antt`, content blob
  `779a737c116845f97fa68c056f497cd5c5481ca7`
  (`refl`, `◌≡◌`).
- Existing UnifyWeaver Rattle factorial fixture uses a different mathematical
  representation (`Prim.Native.Nat`, `RattleIntegers.Integer`) required by that
  target. This new model does not change its fixture or specs.

The Lean and AnTT pilot APIs both classify the exact ordered two-clause
factorial shape as mathematical recursion. That source-shape normal form
is a possible reusable lowering seam later; avoid coupling or a broad IR
redesign until several independently checked proof slices exist.
