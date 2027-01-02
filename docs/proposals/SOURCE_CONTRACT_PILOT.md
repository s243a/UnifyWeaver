# Shared source-contract pilot: explicit mathematical Nat sums

**Status:** experimental, standalone and opt-in. This first slice implements
an inert source/metadata reader, exact shape validation, and bounded
mathematical model samples for two fixed predicates. There is no default compiler,
target-dispatch, executable program, proof-import or trust-policy change.

## Plan and boundary

1. Settle one shared, typed representation of a source-level mathematical
   proposition before adapting any proof target. Use the same two-clause
   `sum_to/2` shape accepted by today's Lean and AnTT opt-in sidecars.
2. Bind the declaration to exact source bytes and a caller-selected logical
   predicate identity, not a live Prolog module. Reject unsupported or
   malformed source/metadata; do not consult it, expand it, execute it, or
   infer any other contract.
3. Provide bounded, finite sample evidence for the abstract mathematical
   recurrence and check it with the one byte-pinned source fixture in tests.
   A mechanized source-semantics proof, and any target lowering or
   representation-safety proof, remain separate future work.
4. Check actual SWI reader/mode/shape refusals and non-execution, and smoke
   test the unchanged existing target registry, Rattle default dispatch and
   Lean/AnTT sidecar emissions. Only after review consider adapters.

## Source and separate metadata

The original supported source shape, modulo variable renaming and ordinary
formatting, is two ordered clauses:

```prolog
sum_to(0, 0).
sum_to(N, S) :- N > 0, N1 is N - 1, sum_to(N1, S1), S is N + S1.
```

The checked-in `tests/source_contracts/fixtures/sum_to.pl` has the same bytes
as the existing Lean and AnTT sum fixture. Its separate `sum_to.contract`
is an inert data file, not a Prolog module or a directive to run:

```prolog
proof_contract(v1,
    source(logical_module(sum_to_pilot), sum_to/2,
           sha256('c83a5ddfabf11516977020fc2902ceda85182bf6378920388cc2090d845d583b')),
    mode([in(ground,nat), out(fresh,nat)]),
    scope(one_answer),
    ensures(eq(mul(2,output(2)), mul(input(1),add(input(1),1))))).
```

The proposition is **twice the result equals n times (n+1)**, without
division.

The second closed case is `sum_squares_to/2`, using the exact bytes
of the existing Lean fixture:

```prolog
sum_squares_to(0, 0).
sum_squares_to(N, S) :- N > 0, N1 is N - 1, sum_squares_to(N1, S1), S is N * N + S1.
```

The byte-pinned `tests/source_contracts/fixtures/sum_squares_to.contract`
has the same v1 schema, logical identity `sum_squares_to_pilot`, the
same ground Nat/fresh Nat mode and requested one-answer scope, and
the exact typed tree:

```prolog
ensures(eq(mul(6,output(2)),mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1))))
```

It asserts the mathematical identity 6S = N(N+1)(2N+1). The two
closed cases are selected by strict logical identity, predicate indicator,
formula and clause shape; a hash rebound to a different recurrence cannot
authorize it. The square case returns model `sum_squares_to_nat_v1` and
preserves the same unproved/unchecked/not-admitted status. The independent
bounded sampler sums squares by recurrence, not by source execution or
dividing the postcondition. The previous `sum_to/2` output terms are
unchanged. A relation between these Nat identities and actual source or
machine-integer semantics remains unproved. The executable source predicate and its postcondition are
different things. `eq` is a proposition over Nat expressions, **not an
executable Prolog equality, arithmetic expression or arbitrary goal**.
The positional references must be `input(1)` and `output(2)`. The tiny
type checker recognizes nonnegative integer literals, those two Nat
references, `add` and `mul` with Nat operands, and equality of two Nat
expressions. It bounds expression depth and then admits only the exact
proposition associated with that case; even equivalent reordered formulas are outside
this pilot. The vocabulary has no arbitrary calls, quantifiers, I/O,
policy overrides, target-specific bounds or recursive inference.

`scope(one_answer)` is a **requested contract scope**, not a report
that a checker proved determinism or termination. The intended mode
has an actual ground nonnegative integral input and a fresh ordinary
unattributed output variable. No other Prolog mode is covered.
`logical_module(sum_to_pilot)` and `logical_module(sum_squares_to_pilot)`
are the only supported **standalone logical identities**, not a `module/2` header or evidence about a loaded/exported
predicate; the reader installs neither namespace nor clauses.

## Reader and sample API

Run from the repository root with SWI-Prolog 9.x:

```prolog
?- use_module('src/unifyweaver/proof/source_contracts').
?- read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', S, [type(binary)]),
   read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', M, [type(binary)]),
   validate_source_contract(sum_to_pilot, sum_to/2, S, M, Record),
   sample_contract_model(sum_to_pilot, sum_to/2, S, M, [5, Slot], Sample).
```

Both APIs take literal source and metadata **byte lists**, not paths,
strings, loaded predicate references, or executable goal arguments.
Only bounded ASCII text is admitted in v1 (printable bytes plus tab/CR/LF),
16,384 bytes per file. The walk stops at the budget even on cyclic byte
lists and never fills an open tail. The source hash is SHA-256 over the
exact source bytes: a changed comment or line ending changes the binding,
and no normalization occurs before hashing. Rebinding an alpha-renamed
or reformatted exact shape creates a *different source claim*; it cannot
reuse the old hash. Rebinding an unsupported changed clause still fails.

The parser uses `read_term/3` with a fixed module, ordinary operator
context, quasiquotation collection/rejection, cyclic-term decoding disabled,
and physical EOF checks. On pinned SWI 9.2.9, actual EOF is a
parser-synthesized `end_of_file` atom whose reported subterm span extends
past the exact ASCII text length; a literal atom's span is within it.
The reader requires both exhausted stream state and that synthesized
boundary span, not stream state alone. This is SWI-version-dependent:
unrecognized or ambiguous position behavior fails closed.
It reads exactly one ground metadata fact and two source terms;
missing, duplicate, additional and conflicting declarations,
module directives, literal EOF sentinels and quasiquotations are refused.
No untrusted code is consulted or expanded. This is a validator in a normal
trusted SWI host, not a sandbox against a host changing module operators or
builtins. No source text is retained as executable code. Errors outside the
supported fragment never yield an accepted record.

A success is a ground `contract_candidate(...)` record:
source logical identity, predicate indicator, exact SHA-256, mode,
**requested** scope, typed `ensures` AST, model identifier
`sum_to_nat_v1` or `sum_squares_to_nat_v1`, and exact-clause-shape evidence. Its status is explicitly
`source_proof(not_proved)`, `lowering_proof(not_proved)`,
`target_safety(not_checked)`, and `admission(not_admitted)`.
It is ordinary inspectable Prolog data, not a capability or immutable
proof token. Future consumers must revalidate source and metadata bytes
when using it, rather than trusting arbitrary record terms.

The separate sample helper revalidates those bytes, checks the described
call `[N, Slot]` and limits model evaluation to `0..256` (only a finite
test budget, not the intended mathematical domain). It does not bind
`Slot` or invoke source code. In the example it returns an evidence record
with `input(5)`, `model_output(15)`, `proposition_holds(true)`,
`evidence(finite_model_only)` and `source_proof(not_proved)`.

## Semantics and evidence

In the ideal mathematical recurrence, the base gives zero and a positive
natural n decreases by one before adding n to its recursive result.
Under the intended ground/fresh mode and ordinary pure integer operations,
that suggests a deterministic one-answer reading; the square case decreases
by one before adding the square of n. Each model implements just its recurrence and checks the proposition with typed, explicitly handled
Nat AST nodes. This slice does **not** formalize the SWI operational
semantics or prove source-to-model fidelity. It neither proves successful
termination of actual Prolog in all environments nor promises execution
time, stack space or machine arithmetic safety. The finite test separately
consults only the exact byte-pinned trusted fixtures in separate test-only modules
and enumerates all answers for each n in 0..256 in each case. Unknown source and refusal
text are never consulted.

Native checks (no downloads or installs by the tests):

```sh
swipl -q -f none -g run_tests -t halt tests/source_contracts/test_source_contracts.pl
swipl -q -f none -s tests/source_contracts/test_isolation.pl
```

The first tests byte binding, supported shape, proposition types and
positions, mode and sample budget, parser/attribute/term-expansion/
directive/quasiquotation non-execution (including live marker controls),
and all 514 finite model/SWI rows across both shapes. The second exercises the actual
existing registry, Rattle default `hello/0` dispatch and explicit Lean/
AnTT sidecar APIs before and after loading the pilot and compares them.
This is an isolation smoke, not a compiler-wide conformance run. No
target checker is run or required by the reader or these tests.

## Next adapter seams (not implemented)

- **Lean and AnTT:** the strict existing source checkers independently
  recognize the same recurrence. The pilot deliberately duplicates only
  the tiny whole-AST variant matcher while those target drafts are separate,
  rather than taking a dependency on either emitter. A subsequent small
  refactor can share it, and adapt the validated Nat proposition plus model
  identifier to each language's typed model/proof interface. Independently
  checked mathematical theorems still need a source-semantics bridge.
- **Rattle:** the existing plain/dialect compiler and ordered fold proof
  package use their own admitted source shapes. A later adapter may consume
  the same mathematical contract but must separately establish signed-i64
  input representation, every intermediate operation and accumulated result,
  and any relevant totality or effects. The triangular Nat formula alone
  is not a machine-integer contract or a generated program proof.
- **Maraca-PL:** its existing concrete i64 argument checks, bounded
  contract interpreter, grammar and closed-export inspector remain
  independent. It may later inspect a common typed claim/provenance record
  offline; that cannot grant a source proof or trust in an external theorem.

No global proof policy, recursive search, provider import or admission
is introduced. Scope changes and each provider's proof semantics require
separate review.
