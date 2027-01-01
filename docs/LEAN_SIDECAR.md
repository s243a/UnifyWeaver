# Experimental Lean mathematical sidecar (opt-in)

This isolated API mirrors the narrow proof exploration for the Rattle
factorial and ordered slice-fold fixtures. It is **not** a registered
UnifyWeaver target, compiler-driver option, or a trusted theorem importer.
It does not change Rattle, existing code generation, default dispatch,
runtime, golden fixtures, CI or project pins.

## API (source text as data)

From the repository root with SWI-Prolog 9.x:

```prolog
?- use_module('src/unifyweaver/targets/lean_sidecars').
?- Text = "factorial(0,1). factorial(N,F):-N>0,N1 is N-1,factorial(N1,F1),F is N*F1.",
   lean_sidecar_package(factorial_i64, Text, Package),
   Package = package(PI, Profile, Files).
```

The return value is `package(Name/Arity, Profile, Files)` with three
`file(Filename, Contents)` entries: `lean-toolchain` (Lean v4.19.0),
`Pilot.lean` (fixed proof library), and `UW_<predicate>.lean` (generated
model and theorems). The output argument must be a fresh, unattributed variable; no
filesystem writes or Lean invocation occur. A valid output is mathematical
source, **not** evidence that Lean accepted it.

| Profile | Exact source mode and operation |
|---|---|
| `factorial_i64` | input integer, output fresh; base 0/1, positive guard, n-1 recursion, n times recursive result |
| `fold_add_i64` | input finite integer list and integer seed, output fresh; empty returns seed; accumulator + head, recurse on tail |
| `fold_sub_i64` | same as addition, accumulator - head (ordered, not head - accumulator) |
| `fold_mul_i64` | same as addition, accumulator * head, recurse on tail (reversed operands refused even though integer multiplication commutes) |
| `fold_sumsq_i64` | same as addition, exact accumulator + (head * head), recurse on tail; both operands of the inner square are the same head variable |
| `sum_to_nat` | input mathematical natural number, output fresh; exact base 0/0, positive guard, n-1 recursion, n plus recursive result |
| `sum_squares_to_nat` | same Nat mode and base/guard/recursion; exact n * n plus recursive result, both factors the input variable |

The caller selects an explicit profile. Unsupported profile, operator,
operand order, variable aliasing, clause shape, additional clauses/goals,
non-ASCII names, and system predicate-name collisions are refused. Source
must be a ground SWI string at most 16,384 characters containing exactly two
terms and physical EOF. It is parsed using the dedicated module's ordinary
operators, with quasiquotation retained as data then refused, cyclic-term
syntax disabled, and no consultation, expansion, execution, assertion or
user-provided callbacks. The API assumes a normal trusted SWI host, not an
adversarial process changing parser/module behavior. It does not inspect
loaded caller modules or assert that an existing predicate with the same
name has these clauses. For use with a larger compiler, a future integration
must isolate original source and justify its mode, domain and meaning.

Refusal is `throw(refused(Reason))`; unexpected internal or I/O errors
also return no package. The API reads exactly three fixed repository assets per
emission. The test runner pins their SHA-256 hashes, including every pinned
input template; the API trusts its local checkout, not a signed authority.
The module-name prefix and strict ASCII name grammar exclude path
injection, reserved package filenames, and system name/arity collision.
The multiplication extension adds only `mulStep` to the common reviewed
Pilot library; existing generated factorial/add/sub models and templates
are unchanged. Multiplication previously returned `unsupported_step`
under the add profile, and now returns `profile_step_mismatch` there.
The sum-of-squares extension uses a separate pinned template; all prior
model files, shared library, old templates and toolchain pin stay unchanged.
The exact sum-of-squares AST is refused by old profiles.
The independent `sum_to_nat` template adds a Nat recurrence without changing
any previous library or model bytes. For example:

```prolog
?- Text = "sum_to(0,0). sum_to(N,S):-N>0,N1 is N-1,sum_to(N1,S1),S is N+S1.",
   lean_sidecar_package(sum_to_nat, Text, Package).
```

Its canonical fixture is byte-identical to the AnTT triangular-sum source;
this does not establish a common trusted lowering or cross-kernel proof.
Reversed operands, a changed base, a guard other than exact N > 0, aliased variables,
and other recursive operations are refused rather than normalized.
The independent `sum_squares_to_nat` profile specializes the same
two-clause shape to the prefix of squares, not the earlier signed
list/seed fold. Its accepted combination is exactly `N * N + S1`;
the square must be the first addend and both operands must be the
same input variable, not an alias of the recursive result or another value.

```prolog
?- Text = "sum_squares_to(0,0). sum_squares_to(N,S):-N>0,N1 is N-1,sum_squares_to(N1,S1),S is N*N+S1.",
   lean_sidecar_package(sum_squares_to_nat, Text, Package).
```

Prior templates, shared Pilot, and the existing classifier paths are
unchanged. Equivalent but differently written arithmetic, including
exponent syntax and reversed addition, is outside this exact shape.
Each package describes just one predicate. The API never overwrites a
file or combines packages; write only to a fresh private output directory.
Across multiple independently emitted packages, reject duplicate or
case-fold-equivalent module names (including same spelling at different
arity) rather than coalescing or overwriting. There is no package manager.

## Proof boundary

* The reviewed library uses mathematical Nat/Int and Lean's structural
  recursion, core/Std only. Generated factorial equals the library's
  natural model and checked input rejects negative and >20. Negative
  mathematical spec values are zero fillers, not admitted inputs.
* For ordered add/sub/mul, the actual emitted step agrees with the library
  step, returns the left fold in original order, and requires every item
  and the seed plus all intermediate accumulators to fit signed 64 bits
  (not just the final total). For multiplication with seed MAX and items
  [2,0], the mathematical final total is zero but a prior product overflows;
  the same holds for MIN with [-1,0]. A zero also cannot conceal an
  out-of-range input item or seed. Generic State/Law uses independent
  actual-step equality; subtraction does not assume commutativity.
* Sum-of-squares has a separate per-item square-fit requirement, in
  addition to original item, seed and every prefix-sum fits. For example,
  with seed -9223372036854775808 and item 3037000500, the updated mathematical
  sum is 145474192 and fits, but the square 9223372037000250000 does not.
  The checked wrapper refuses this case. Conversely a square of 1 fits but
  addition to MAX does not. Both obligations are proved for a residual
  suffix using the generic ordered State/Law; actual-square and actual-sum
  equalities are separate assumptions for the proposed actual update,
  not machine arithmetic or source-to-machine equivalence evidence.
* The triangular sum model is only mathematical `Nat`: `model 0 = 0`
  and `model (n+1) = (n+1) + model n` by construction. The additional
  theorem `twice_model` proves `2 * model n = n * (n+1)` for every natural
  n by structural induction, with explicit Nat distributivity and
  arithmetic equalities; no division or rounding assumption is needed.
  A separate importing consumer reuses all three exported proofs. The
  pinned checker audit requires all fourteen generated and imported
  Nat declarations across the two fixture namespaces to be axiom-free. The
  model is not an Int wrapper or a machine-bounded profile: there is no
  negative input inhabiting Nat, and no signed-range or runtime overflow
  contract is claimed. SWI independently checks the pinned clauses for
  inputs 0..65 plus negative-input refusal; this is finite evidence only.
* The prefix sum of squares uses only mathematical `Nat`:
  `model 0 = 0` and `model (n+1) = (n+1) * (n+1) + model n`
  by construction. The theorem `six_model` establishes
  `6 * model n = n * (n+1) * (2*n+1)` by structural induction, using
  a separate polynomial step identity with Nat distributivity,
  association and commutation. The pinned checker's general
  `Nat.add_mul` and `Nat.mul_assoc` lemmas depend on propext, so
  this profile derives those identities locally from simpler
  axiom-free Nat equalities and induction. No division or rounding
  is involved.
  The importing consumer reuses the base, successor and closed
  equality proofs. The runner requires all sixteen new named model
  and consumer declarations across the two fixtures to be axiom-free.
  The finite SWI oracle again tests inputs 0..65 and rejection of -1;
  the Lean consumer compares the same nonnegative results. Neither
  the theorem nor these finite comparisons assert signed 64-bit
  safety, source-to-target equivalence, or runtime resource bounds.
* The checked wrappers in the older i64 profiles return `Option Int`;
  this is a mathematical range test after unbounded calculation, not machine checked arithmetic or a
  distinction between all possible runtime errors. Bounded wrappers use
  mathematical subtype values, not an i64 ABI.
* Structural termination only for these Lean definitions; no claim about
  the executable generated Rattle/Lean binary, compiler/Prolog semantic
  equivalence, arbitrary modes, runtime stack or OOM, WAM, GPU, package
  trust or Maraca theorem admission. A finite SWI oracle is complementary
  evidence, not a formal proof of source lowering.

## Offline tests

From the repo root, no downloads or installs performed by the runner.
Python 3 and SWI-Prolog 9.x are required; exact proof runs use Lean 4.19.0
(x86_64 Linux). Set SWIPL or LEAN to existing executables if not on PATH.

```bash
swipl -q -f none -s tests/lean_sidecar/test_api.pl
python3 tests/lean_sidecar/test_sidecars.py --emit-only /tmp/lean-sidecar-emission-new
python3 tests/lean_sidecar/test_sidecars.py --prove /tmp/lean-sidecar-proof-new
```

Use new output directories and ordinary Python (not `-O`).
`--emit-only` runs direct API checks, fourteen canonical/renamed emissions,
exact refusal diagnostics, and finite mathematical SWI oracle for reviewed
fixtures. It explicitly reports that Lean did not execute. It does not
require Lean. `--prove` requires the pinned Lean version and fails if
missing; fresh generated filenames and imports use the actual API package
names. It compiles a separate importing consumer, checks the same oracle
rows and checked-domain cases in Lean using kernel decide, checks expected
false-theorem and missing-exported-proof failures/no .olean, and audits
generated named constants for axiom dependencies. The triangular-sum and prefix-square
controls reject a false closed equality in an imported consumer and
reject altered generated recurrence and base with the claimed proofs
unchanged. Existing source and template fixtures are protected by SHA-256;
only the fourteen exact known test fixture files are consulted by the finite
SWI oracle after admission, never a refusal or arbitrary source.
This suite is explicit and separate from the normal test workflow; no CI
claim is made before it is wired and run.
