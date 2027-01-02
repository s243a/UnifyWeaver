# Lean adapter for the shared source-contract pilot

**Experimental, explicitly opt-in; mathematical Nat model only.** This
adapter connects the existing standalone byte-level source-contract pilot to
the existing `sum_to_nat` Lean sidecar. It changes no target registration,
default dispatch, compiler execution, shared reader, existing sidecar
classifier, proof library, Lean template, trust policy, workflow, or pins.

## API and exact mapping

From the repository root:

```prolog
?- use_module('src/unifyweaver/targets/lean_contract_adapter').
?- read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', S, [type(binary)]),
   read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', M, [type(binary)]),
   lean_contract_package(sum_to_pilot, sum_to/2, S, M, Result).
```

The adapter accepts neither a caller-provided candidate record nor an
executable source predicate. Every call revalidates the exact source byte
list and metadata byte list with `validate_source_contract/5`. It also
matches the entire validated v1 candidate before selecting the fixed
`sum_to_nat` profile. There is no generic AST-to-Lean translator here.
The only mapping is:

| Shared contract claim | Lean mathematical model |
|---|---|
| `logical_module(sum_to_pilot), sum_to/2` | `UW_sum_to` namespace |
| `[in(ground,nat),out(fresh,nat)]` | `model : Nat → Nat` |
| `model(sum_to_nat_v1)` | `UW_sum_to.model` |
| `eq(mul(2,output(2)),mul(input(1),add(input(1),1)))` | `UW_sum_to.twice_model (n : Nat) : 2 * UW_sum_to.model n = n * (n + 1)` |

The returned ground data has shape
`contract_sidecar(v1, Candidate, metadata_hash(sha256(Hash)), Mapping,
verification(not_checked), Package)`. The original shared candidate
retains the source SHA-256 and all its scope and status fields, including
`source_proof(not_proved)`, `lowering_proof(not_proved)`,
`target_safety(not_checked)` and `admission(not_admitted)`. The metadata
digest is over exactly the supplied bytes. The returned package is
byte-identical to a direct emission by the existing Lean sidecar API
under this fixed profile. The adapter does not run Lean or write files;
`verification(not_checked)` describes an emission, not a kernel report.

An alpha-renamed or reformatted exact clause shape needs a newly bound
source hash. The generated mathematical artifact can be identical while
the source claim differs. Equivalent but unsupported formulas or changed
source operations are refused rather than normalized. Fresh output
variables, physical EOF, byte limits, mode, logical identity, and
non-execution requirements remain those of the shared reader; malformed
or unsupported input returns no result (`refused(Reason)`). This code
uses the existing trusted local SWI host and reviewed repository assets.
The result is ordinary data, not a capability, signed certificate or
admission token.

## Proof boundary

The mathematical theorem proves the fixed triangular identity for every
Lean natural number by structural induction on the existing recurrence.
This does **not** establish the operational semantics of Prolog
`sum_to/2`, determinism or termination in a running Prolog host,
compiler equivalence, finite machine arithmetic/ranges, resource bounds
or trusted theorem admission. `requested_scope(one_answer)` stays a
requested scope. Checking the emitted Lean theorem is separate from
source-to-model fidelity, which remains unproved.

## Native verification (offline, no installs by tests)

With pinned SWI-Prolog 9.2.9 and the official pinned x86-64 Linux Lean
4.19.0 binary (the runner pins the PLUnit summary API and versions):

```sh
swipl -q -f none -g run_tests -t halt tests/lean_sidecar/test_contract_adapter.pl
python3 tests/lean_sidecar/test_contract_adapter.py /path/to/new/log-dir
swipl -q -f none -g run_tests -t halt tests/source_contracts/test_source_contracts.pl
swipl -q -f none -s tests/source_contracts/test_isolation.pl
```

The adapter tests check exact candidate/digests, deterministic package
parity with the independent existing matcher, rebindings, invalid
mode/identity/formula/source/metadata, unsupported bytes, fresh output
and non-execution. The native runner independently imports the emitted
model into a consumer with the full mathematical formula, checks the
kernel's axiom audit and negative controls, and preserves logs in a
fresh directory. It also compares the existing target registry, Rattle
default `hello/0` dispatch and direct Lean/AnTT sidecar outputs before
and after loading and using the adapter. It never executes refusal inputs or interprets a
generated source file as proof of Prolog lowering fidelity.

## Second closed case: prefix square sum

The shared contract reader's `sum_squares_to_pilot` / `sum_squares_to/2`
case, with `sum_squares_to_nat_v1`, uses the unchanged independent
`sum_squares_to_nat` sidecar classifier and its mathematical Nat theorem
`UW_sum_squares_to.six_model`. The exact postcondition is
`6*S = N*(N+1)*(2*N+1)` with multiplication associated as in the existing
Lean theorem. This is an explicit second complete candidate mapping, not a
generic translation of arbitrary propositions, and the original triangular
mapping and package bytes are unchanged. The proof establishes a mathematical
model identity, not source execution fidelity or machine integer safety.
No caller-provided candidate can select either profile; the shared reader
must validate the source bytes and metadata anew. Both remain opt-in,
unchecked package data and not admitted theorem evidence.

Run the native second-case checks (SWI 9.2.9, Lean 4.19.0) independently:
`python3 tests/lean_sidecar/test_square_contract_adapter.py NEW_LOG_DIR`.
The script compares exact package bytes to the existing direct profile,
compiles the package and an explicit typed consumer, audits axioms, and
requires failure of a wrong formula and a nonexistent theorem.
