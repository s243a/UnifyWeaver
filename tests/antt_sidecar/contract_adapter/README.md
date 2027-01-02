# AnTT shared source-contract adapter (research only)

This opt-in adapter joins the shared `sum_to/2` contract candidate
to the already-reviewed AnTT triangular model/proof package. It does
not register a target, extend the shared contract grammar, alter
legacy sidecar output, or authorize any theorem. It is **research-only**.

From the repository root on SWI-Prolog 9.2.9:

```prolog
?- use_module('src/unifyweaver/targets/antt_contract_adapter').
?- read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', S, [type(binary)]),
   read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', M, [type(binary)]),
   antt_contract_package(sum_to_pilot, sum_to/2, S, M, Result).
```

The whole two-clause source and inert metadata bytes are validated afresh
by `source_contracts:validate_source_contract/5`. Output must be a fresh,
ordinary unattributed variable. This API takes bytes, not a candidate
record. It rejects unsupported identity, source, hash, mode, requested
scope, typed AST and malformed metadata; no executable input is consulted.
The exact model identifier and equation are matched explicitly again.
No general formula lowering or algebraic rewriting is inferred.

The returned ground `contract_sidecar(v1, Candidate,
metadata_hash(sha256(Hash)), Mapping, verification(not_checked,research_only),
Package)` contains the original candidate's exact source hash and unchanged
unproved/unadmitted status, SHA-256 of exact metadata octets, the fixed
model/theorem mapping and six relative filenames/text strings. In particular
the shared AST means

```text
eq(mul(2,output(2)), mul(input(1),add(input(1),1)))
```

which is mapped to this fixed mathematical Nat declaration:

```text
uwsumto.ClosedForm.sum_to_twice : (n : ℕ) → two * sum_to n ≡ n * suc n
```

The adapter asks the existing `sum_to_nat` emitter for the opaque Model,
checks exact UTF-8 digests of its four reviewed base members, then adds the
same fixed ClosedForm and private ProofConsumer text as the
[triangular fixture](../sum_to_closed_form/README.md). The package label
`sum_to_contract_nat` is metadata, not a new registered legacy profile.
All six emitted members must be byte-identical to that fixture, including
the project file and module wiring. The proof uses the public base and
successor equations only; it does not unfold the Model. Equivalent
alpha-renamed/reformatted source can be revalidated with a new hash, which
creates a different source claim but the same model; changed metadata layout
has a new metadata hash. A changed base emitter member is refused pending
review rather than silently used. Tests verify the bytes and refusal.

Run:

```sh
swipl --on-error=halt -q -f none -g run_tests -t halt tests/antt_sidecar/test_contract_adapter.pl
swipl --on-error=halt -q -f none -g run_tests -t halt tests/source_contracts/test_source_contracts.pl
swipl --on-error=halt -q -f none -s tests/source_contracts/test_isolation.pl
```

These SWI checks validate adapter wiring, identity/refusal and byte parity,
not AnTT theorem acceptance. For native proof verification use the actual
materialized six member package, sibling exact pinned std, fresh cache and
both independently described checker paths and negative controls from the
triangular fixture. Native fast and proved-kernel results for the prior
fixture are prior evidence, not a new checked verdict for a new executable
or source-semantics proof. The adapter never runs a checker, writes files
or imports proofs. It always reports `verification(not_checked,research_only)`.

The theorem concerns a mathematical function over unary naturals, not
Prolog operational semantics, one-answer/termination guarantee, source-to-core
fidelity, signed machine arithmetic, ABI or WAM behavior. Shared checker
infrastructure and toolchain provenance remain research limitations. Any
trusted admission or source/lowering correctness bridge is separate work.

## Shared prefix-square contract (second closed case)

The adapter also accepts the shared validator's exact
`sum_squares_to_pilot` / `sum_squares_to/2` candidate with model
`sum_squares_to_nat_v1`, the same ground-Nat/fresh-Nat mode and one-answer
requested scope, and the precise typed AST for
`6*S = N*(N+1)*(2*N+1)`. Source and metadata bytes are revalidated
before selecting either profile; a caller-supplied candidate is never
authority. The old triangular path and output remain unchanged.

Unlike the triangular profile, there is no square legacy generator.
The new mapping returns six fixed UTF-8 members byte-identical to the
reviewed hand-written `sum_squares_to_closed_form/positive/package` fixture
(#4742), including its opaque public equation interface, closed-form
proof and external proof consumer. No caller text is interpolated.
The returned package is labeled `sum_squares_to_contract_nat`; its
mapping names `uwsumsquares.Model.sum_squares_to` and
`uwsumsquares.ClosedForm.sum_squares_six`.

Tests cover all six emitted byte digests/text, single ground result,
cross-contract swaps, malformed formula/mode/scope/schema, stale and
rebound source/metadata, an altered recurrence, extra directive,
plain-output guards and nonexecution. Native SWI and Maraca grammar
checks establish interface and syntax only. No native AnTT replay
is claimed on this candidate. Existing proof-fixture receipts (where
available) retain their original provenance limits. Both profiles are
research-only, with source/lowering proof not proved, target safety not
checked and admission not admitted. No registry or default wiring.
