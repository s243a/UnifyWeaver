# Optional proof contracts for Prolog in UnifyWeaver

**Status:** design proposal, not an implementation or an admission policy.  
**Baseline:** UnifyWeaver main at `a124f4c4384763145d9ff1894e83d02ea7849396` (2027-01-02 UTC).  
**Decision requested:** adopt an explicit, optional source-contract layer, with per-predicate and shared build-context controls. Keep proof generation, checking, and use as separate steps. The first implementation should be a small extension of the existing source-contract pilot, not a general theorem prover or a change to default compilation.

## 1. Philosophy

### 1.1 State the intended behavior at the source

A Prolog predicate is executable logic. A contract is a declarative claim about that logic, under a stated call mode and assumptions. It should be possible to read the contract beside the predicate, ask what it means, translate it into a proof target, and inspect which parts of the claim have actually been established.

For example, the mathematical contract for `sum_to/2` says that twice its result equals `N(N+1)` for a natural-number input. The clauses and contract should not have to mention Lean, AnTT, Rattle, the WAM, or a particular machine integer size. The same source-level intent can support several targets.

Contracts are optional. A program without contracts or an explicit inference request must compile as it does today. A program with declarations must be able to disable contract processing without deleting or commenting out the declarations. Proof search can be far more expensive than compilation, and some recursive predicates have no convenient proof in the supported fragment.

Three questions should never be conflated:

1. **What has been claimed?** A programmer declaration or an inferred candidate.
2. **What has been established?** A mathematical theorem, an operational semantics theorem, a lowering theorem, a machine-domain proof, or something weaker such as finite testing.
3. **What may be used?** Documentation, diagnostics, an independently checked proof artifact, a certified build, or a compiler assumption admitted by a separate trust policy.

The existence of a contract, or the success of a proof about a mathematical model, is not permission to remove checks or alter Prolog answers.

### 1.2 Explicit first; inference when requested

Prefer a small, typed, inspectable language of explicit contracts. Inference is useful for familiar patterns (a decreasing natural-number argument, a fold invariant, a length bound), but should propose claims rather than silently establish or replace them. The user may ask for inference for a predicate, a module, a proof context, or a build. Inference must be bounded, especially across recursion and mutual recursion, with explicit opt-in for deeper recursive analysis.

A programmer can override inferred candidates; the compiler must not silently weaken an explicit contract to make a proof succeed. A timeout, unsupported feature, or counterexample is a visible outcome, never a certificate.

### 1.3 Policy is not part of the proposition

A mathematically identical assertion may be documented in a fast development build, checked in a proof build and required in a release build. Whether to process it should be a separate decision from the assertion's meaning. Shared settings are useful for a project or family of microtheories: a single resolved build option can disable explicit contracts and inference throughout that scope.

Use an immutable, ground compiler context after option resolution. Avoid mutable global flags or relations whose variable bindings leak across unrelated compilation requests. Ordinary Prolog variables share bindings within a term, query or clause, not across independently read source clauses. Section 3 supplies an explicit mechanism for expressing a shared switch.

### 1.4 Preserve Prolog semantics

Contracts describe admissible calls and expected behavior. They do not automatically add guards to ordinary calls, prune answers, change cuts or reorder clauses. In particular, a precondition is not an implicit runtime guard. A caller can violate the stated mode; the normal Prolog call is still governed by the existing language semantics unless a separate checked wrapper is explicitly selected.

A contract for a deterministic, ground arithmetic mode says nothing about a different relational mode, attributed variables, delayed constraints, or the behavior of a meta-call with an unknown goal. Keep the supported subset small and grow it with evidence.

## 2. What we already have

The following are existing mechanisms, not hypothetical additions.

| Component | Current mechanism | Evidence boundary |
|---|---|---|
| [Rattle target](../RATTLE_TARGET.md) | Recognizes specific Prolog recursion/fold shapes; plain `.rt` emits `requires`/`ensures` and `rattle_specs/2` emits AnTT specifications; dialect `.rs` emits executable Rust-style code without contracts. | Generated contracts, syntax, finite behavior checks, and reviewed proof sidecars are distinct. A generated contract is not a checked theorem. |
| [Shared source-contract pilot](SOURCE_CONTRACT_PILOT.md) | `validate_source_contract/5` reads bounded inert source and separate metadata bytes, checks exact SHA-256, logical predicate identity, mode, scope, proposition AST and exact recurrence. `sample_contract_model/6` samples the independent mathematical model for inputs 0–256. | Exact shape and finite model evidence; no proof of operational semantics, lowering, machine safety or admission. |
| [Lean adapter](LEAN_SOURCE_CONTRACT_ADAPTER.md) | Maps a validated triangular-sum candidate to a fixed Nat model/theorem package; a native Lean kernel can check the mathematical identity. | Package emission and kernel success are separate; the theorem concerns the model, not arbitrary Prolog execution. |
| [AnTT adapter](../../tests/antt_sidecar/contract_adapter/README.md) | Maps the same candidate to the reviewed opaque model, public equations and proof consumer package. | Research-only adapter; byte/grammar checks are not fresh native proof replay. |
| [Maraca-PL](https://github.com/s243a/maraca-pl) | Grammar, supported contract interpreter, counterexample search, rewrite/closed-export inspection and finite comparison with Prolog. | Useful offline validation and counterexamples; not interchangeable with native Rattle proof checking or an admitted Lean theorem. |

The source-contract pilot already has the central design choice right: the proposition is typed **data**, not a Prolog goal that is called. Existing candidate records retain `source_proof(not_proved)`, `lowering_proof(not_proved)`, `target_safety(not_checked)` and `admission(not_admitted)`.

The square-sum expansion is being reviewed in separate drafts [#4780](https://github.com/s243a/UnifyWeaver/pull/4780), [#4783 (Lean)](https://github.com/s243a/UnifyWeaver/pull/4783), [#4782 (AnTT)](https://github.com/s243a/UnifyWeaver/pull/4782), and [#4784 (Rattle)](https://github.com/s243a/UnifyWeaver/pull/4784). The Maraca-PL finite interpreter counterpart is [#22](https://github.com/s243a/maraca-pl/pull/22). Treat each according to its actual evidence and merge state; this design does not depend on those drafts being merged yet.

**The new work** is to evolve the shared contract language and its policy resolution, to make declarations convenient in Prolog, and then to build an actual source-to-model proof bridge. It is not another independent target-specific contract vocabulary.

## 3. Specification: declarations and control

All syntax and API names in this section are proposed unless expressly identified as existing.

### 3.1 A unified contract record

Retain the existing v1 typed proposition and positional references. For a source-level declaration, propose a reserved, qualified metadata predicate `uw_contract/3` (the name and owning module are provisional):

~~~prolog
sum_to(0, 0).
sum_to(N, S) :-
    N > 0,
    N1 is N - 1,
    sum_to(N1, S1),
    S is N + S1.

uw_contract(sum_to/2, nat_sum,
    contract([
        mode([in(ground,nat), out(fresh,nat)]),
        scope(one_answer),
        ensures(eq(mul(2,output(2)),
                   mul(input(1),add(input(1),1))))
    ])).
~~~

This is a ground data fact, not a runtime check. It describes the call `sum_to(+N,-S)` with N a ground natural and S a fresh, plain variable. The second argument is a contract identifier, so future multiple modes for the same predicate can be distinguished without conflating their claims.

An explicitly selected metadata namespace distinguishes this from arbitrary user predicates. Ordinary SWI-Prolog can read the fact as an ordinary fact; it does not thereby verify anything. The proof reader recognizes only the reserved declaration in an authorized metadata source, does not call `uw_contract/3` or arbitrary rules, and does not term-expand or consult untrusted input. In the first implementation, use a separate companion file or a trusted opt-in compiler reader; do not change SWI loading semantics. Inline declarations are a convenience layer to add only after that reader is safe. Ordinary compilation of projects not using the new metadata namespace is unchanged.

The declaration normalizes into a record with at least:

- logical module and predicate indicator, plus the contract ID and schema version;
- exact source-byte hash, exact declaration/metadata hash and origin (declared, inferred, imported);
- argument modes, types and aliasing assumptions;
- preconditions and postconditions in a typed AST;
- requested result/termination/failure scope;
- model identifier when a supported translation exists;
- independently tracked evidence and unresolved obligations.

For inline metadata, compute the hash of the **whole original source file** externally after reading its bytes; do not embed a self-referential digest in the file. The parser can separately extract the clauses and metadata and pin their exact spans, normalized clause representation and declaration identity. The exact full-file hash binds the claim; a normalized AST hash can help with diagnostics but is not an authorization substitute. Multi-file modules eventually need an explicit source manifest and ordered clause/dependency provenance. The first reader should refuse such cases until supported.

The original `proof_contract(v1,...)` companion format remains accepted by its existing API. Don't silently reinterpret existing contracts as the new schema. A versioned adapter can preserve v1's exact restrictions.

### 3.2 Scope and modes

A contract declaration should distinguish the following obligations instead of using an ambiguous "verified" label:

| Obligation | Informal meaning |
|---|---|
| Precondition | Assumptions about a call in this mode. |
| Postcondition on success | For every successful answer in this mode, the result satisfies the proposition. No promise of success or termination. |
| Existence | At least one answer for every admissible input. |
| Uniqueness | No two distinct answer occurrences (not just no two different output values) in the covered execution model, if that is what is requested. |
| Termination | Execution enumerates the covered answers and terminates under the stated semantics, rather than merely having an answer somewhere. |
| No exception/panic | Absence of specified exceptional exits under the precondition. |
| Effects and resources | Optional restricted I/O, allocation, recursion depth, time, ABI and machine representation properties. |

Initially keep `scope(one_answer)` as the existing **requested** scope. If it is to become a proved guarantee, define precisely which of the above obligations it includes: existence, one success and finite exhaustion in the chosen operational semantics, with no exceptional exit. A mathematical function being total does not prove that Prolog produces exactly one answer. A partial-correctness assertion is not vacuously promoted to total correctness if all calls fail or loop.

The first fragment is pure ordered definite clauses in the stated ground/fresh Nat mode, with only explicitly modeled operations. Reject unmodeled cuts, negation, dynamic clauses, meta-calls, foreign calls, effects, rational trees, attributed variables, exceptions and arithmetic outside the fragment. Later extensions should specify their semantics rather than approximate them with the pure subset. A type such as Nat refers to mathematical values, not an i64 or a machine-register allocation.

### 3.3 Optional activation and inference

Keep policy choices small and explicit:

| Policy | Explicit declarations | New inference | Existing proof evidence |
|---|---|---|---|
| `off` | Stored/ordinary metadata only; not used by the proof pipeline. | Never. | Not consulted as a contract-derived assurance. |
| `explicit_only` | Process declarations for selected predicates. | Never search for new contracts. | May be checked/reused if matching and separately authorized. |
| `infer` | Keep declared claims authoritative. | Bounded candidate generation for supported predicates. | Same evidence rules; inference does not establish truth. |

Ordinary no-contract programs should take a fast path, with no proof discovery, proof-target invocation or inference cost. `explicit_only` is the default **when the source-contract facility is selected** (for example, a companion contract was supplied or a recognized inline declaration is enabled). No contract facility selection and no declaration/inference request means the existing compiler's default behavior, including its existing Rattle shape-specific output; the new policy does not disable legacy Rattle contracts.

Proof processing and build assurance are separate axes. A second option such as `proof_check(none|report|required)` describes whether to check requested obligations: `none` allows declaration/inspection only, `report` records supported evidence or the reason it is unavailable, and `required` fails the contract build unless its specified obligations are discharged by the chosen accepted checkers. `required` must name a scope of obligations; "required" with no defined obligation list is invalid. The first pilot is reporting only, with no new trusted admission. Required source-proof builds are a future slice; a selected current mathematical model check can already be required by an explicit standalone test without claiming source verification.

Policy off never turns a required assurance into an apparently successful certified build. An explicit request requiring a disabled contract is a configuration error. A normal build may deliberately choose off, but then it carries no contract-derived assurance from that disabled path. Proof checking and proof-based optimization/admission remain different operations.

### 3.4 Shared settings, variables and overrides

A simple proposed compiler metadata surface is:

~~~prolog
% Illustrative recognized declarations, not implemented directives.
proof_policy(default, explicit_only).
proof_policy(sum_to/2, off).
proof_policy(sum_squares_to/2, infer).
~~~

Predicate keys should ultimately be explicitly module-qualified; local shorthand must be resolved in its declaring module, never guessed by a global name search. For a separate companion file, these are inert ground terms. If a directive spelling is desirable later, such as `:- proof_policy(sum_to/2,off).`, it needs a registered, deliberate handler for the opt-in compiler. Do not execute an unknown directive as part of proof extraction.

For a shared variable, let the *build request* or a configuration term contain the variable, then resolve it once:

~~~prolog
% Illustrative future API: the same Enable enters both policy entries.
contract_profile(Enable,
    [contracts_enabled(Enable),
     default_policy(explicit_only),
     predicate_policy(math:sum_to/2, explicit_only),
     predicate_policy(math:sum_squares_to/2, infer)]).

% Example query inside one clause or build request:
?- contract_profile(false, Raw),
   resolve_proof_context(Raw, Context),
   compile_with_context(math:sum_to/2, Context, Output).
~~~

If the shared variable is `false`, the master switch suppresses **both** explicit declarations and inference for that build. The two predicates' own policies remain intact as metadata for another build. If true, ordinary per-scope resolution applies. A context builder can use normal Prolog relations to set several options together, but the resolved context must be ground, validated and passed explicitly. Do not allow an unbound user-supplied term, attributed variable or executable option as a switch. A separate process or concurrent build gets its own independent context.

Proposed effective-policy order:

1. Resolve build master switch and hard limits. If disabled, all selected source-contract processing is off. A child may not re-enable it. If a required obligation selects an off predicate, report the configuration conflict.
2. Resolve inherited project/context defaults and module defaults. Inheritance is opt-in and finite; reject cycles and ambiguous same-priority parents. The first release may support only a single linear parent chain.
3. Resolve the most specific predicate/contract policy; explicit request scoped to that predicate can override a source recommendation, but not a hard master-off, resource ceiling, trust policy or required-obligation conflict. Same-priority duplicates or contradictions are errors, not last-fact-wins.
4. Resolve selected checker, requested obligations and inference budget. Reject unknown settings, undeclared context references and illegal combinations. Store the effective policies and their origins in the build receipt.

For general microtheories, a context can share a proof profile without sharing all proofs. For example, two domain-specific contexts inherit `arithmetic_defaults`, but one might opt in to infer a decreasing argument for a particular predicate and the other might disable all proof processing. A theorem imported from a context is usable only when its assumptions and scope match the current context. Context names and mutable state are not proof evidence. Do not introduce a general microtheory or multiple-inheritance mechanism in this first slice.

### 3.5 Inference limits

Inference should operate on a finite, typed clause/dependency representation, not execute the predicate on unknown data. Begin with patterns already supported by the source matcher and Rattle: Nat recursion, simple accumulator folds and existing arithmetic identities. Distinguish inferred preconditions and postconditions, and show any narrowing of the domain.

Use a versioned budget, for example a bounded node/edge count, maximum recursion-analysis depth, maximum candidate count and wall-clock ceiling for external checking. Exact defaults are an implementation decision to be measured and frozen; do not promise that arbitrary recursion is tractable. Analyze strongly connected components once, memoize by identity and bounded analysis state, and treat mutually recursive obligations as a later opt-in feature. A structural recursion pattern recognized within budget is evidence about the syntax, not a termination theorem until it has been checked. On unsupported cases or exhausted budget, return a reason and no usable certificate. If an explicit claim was also supplied, retain it as unproved; never substitute a weaker inferred assertion without author approval.

## 4. Mapping to proof targets

Illustration: the existing `sum_to/2` and proposed square-sum companion use the same ground Nat mode. The second assertion is `6S = N(N+1)(2N+1)`. These mathematical equalities avoid Nat division/truncation conventions.

| Provider | What to lower or check | What remains separate |
|---|---|---|
| Lean | Typed Nat expression AST; recurrence/model; checked equality theorem. Later formalize the fragment's evaluation and prove agreement with model. | Kernel and axiom audit, source semantics, lowering relation, machine representation. |
| AnTT | Typed model interface, public base/step lemmas, closed-form proposition, proof consumer using the public interface rather than unfolding private implementation. | Native replay with pinned checker and imports; distinguish research artifacts from trusted proof evidence. |
| Rattle | Translate supported mathematical contract into an appropriate executable-function spec and generate distinct obligations for representation, preconditions, each operation, no panic and termination/effects when requested. | Do not transfer a Nat theorem directly to i64. Existing Rattle proof machinery and native checker status remain separate from model evidence. |
| Maraca-PL | Interpret supported finite instances of the same claim, validate grammar/closed exports, test boundaries and counterexamples, and compare with the pinned source where appropriate. | Finite observations cannot establish all-input theorem, exact lowering identity or trusted native acceptance. |

For a concrete example, a Lean model theorem can have the form:

~~~lean
theorem twice_model (n : Nat) :
    2 * model n = n * (n + 1) := by
  -- A checked proof belongs in the actual target artifact.
  ...
~~~

This illustrative fragment is deliberately incomplete, not a proof script. The existing adapter has the actual checked mathematical proof package; reuse it rather than inventing a competing theorem.

The corresponding AnTT interface should have a model of unary naturals plus its public base and successor equations and a theorem `two * sum_to n ≡ n * suc n`. The current adapter uses exactly this mapping; the proposal adds source semantics evidence later, not a new syntax for AnTT.

For Rattle, an i64 fold requires the **intermediate** results to fit as well as the final result. The current `PrefixSumsFit` requirement illustrates why final-result-only specifications are unsafe: input seed `i64::MAX` and list `[1,-1]` finish within range mathematically but overflow on the first step. With square sums all terms are nonnegative; the recurrence and a raw closed-form multiplication can still need very different bounds because their intermediates differ. A mathematical postcondition can use unbounded integers in a specification without requiring that the executable evaluate that formula in i64. Prove the actual lowered operations, not just the identity. Resource and ABI bounds remain explicit.

### 4.1 The next proof that matters

A useful target-independent bridge is:

> For every admissible input in a precisely defined operational subset, evaluating the parsed ordered source clauses terminates without exceptional exit and produces exactly one answer; its output equals the model result.

Start with `sum_to/2`. Give a small formal evaluation relation for the exact supported fragment: ordered clauses, fresh variables, ground comparison, exact integer arithmetic, substitution, recursion and enumeration of the base/recursive cases. State the natural-number precondition and fresh output mode. Prove by induction on N that the two-branch source has precisely the model's behavior, including finite exhaustion, then separately apply the triangular mathematical identity. Show that changing the base, guard, step or recursive call invalidates the theorem or the classifier. The proof must relate the **parsed source representation** to the formal evaluator; merely restating the recurrence in Lean and proving it correct is not a source bridge.

The proof is about that abstract operational subset and its modeled builtins. A claim about real SWI-Prolog or generated runtime behavior needs additional justification that these semantics actually apply to the implementation and dependencies. An all-language SWI correctness theorem is not a reasonable first milestone. Prove each lowering separately before attaching proof-derived assumptions to compiled executable code.

## 5. Proposed implementation

### 5.1 Stage A — contract declaration and policy, no proof search

After the already reviewed pilot slices settle, make one narrow opt-in PR:

- Keep `source_contracts.pl` as the reusable typed-data validator; do not replace its v1 exact byte-level API or broaden its existing acceptance accidentally.
- Add a small separate `proof_context.pl` module for deterministic policy normalization and resolution.
- Add a companion metadata loader (or a versioned reader) that collects ground `uw_contract/3` and policy terms without execution. Resolve identity and schema, validate duplicates, bind exact source and metadata bytes, and reject anything not in the supported fragment.
- Normalize the triangular and square-sum cases into candidate records. Make policy off bypass the validation/proof pipeline, retaining normal execution and a clear skipped status; do not mistake skipping for successfully validating malformed claims.
- Provide explicit standalone entry points to inspect, resolve or request a contract. Reuse existing emitter adapters by exact v1 translation wherever possible; the new interface should not register or modify a compiler target.
- In tests, exercise a shared master switch, module/predicate overrides, inference-disabled and inference-requested-but-unsupported paths, conflicts, groundness, no execution, and isolation. No real inference engine in this PR.

Proposed pipeline:

~~~text
ordinary compile request ── unchanged ordinary compiler
         │
         └─ explicit contract facility selected
              → resolve ground proof context
              → OFF?  record skipped; do not enter proof pipeline
              → inert declaration reader (or bounded candidate generator later)
              → validate typed candidate + exact source provenance
              → explicit provider adapter / generated obligations
              → check only when requested
              → report evidence and open obligations
~~~

No default registry, workflow, trust, or optimization changes. Where inline metadata is not yet supported, a companion file and an explicit command are sufficient. New metadata must never run as a directive in the proof reader.

### 5.2 Stage B — source-to-model correctness

Use the existing triangular example and one proof provider initially (Lean is a sensible first choice because the current native model theorem and kernel tooling are established). Freeze the formal fragment semantics, certificate binding, and positive and mutation controls. Prove source-to-model fidelity and requested one-answer scope as in section 4.1. Compare with SWI finite samples as a sanity check; never count samples as the proof. Have an independent reviewer verify the theorem's premises, encoding and actual kernel evidence. Only then consider extending to square sums and translating the source relation to an AnTT interface.

### 5.3 Stage C — bounded inference

Add a separately opt-in pattern-based candidate generator. Begin with recognized arithmetic/recursion shapes. It emits the exact same typed candidate format with origin and analysis-budget receipt. It must refuse if policy is off, if required source identity is unresolved, or if its budget is exhausted. Verify it never overrides explicit claims. Compare cost and coverage against declarations. No arbitrary recursive theorem search, recursive meta-call evaluation, or automated proof admission.

### 5.4 Stage D — target-specific obligations and proof use

Connect the source proof to target lowering one narrow fragment at a time. Prove representation and safety separately for Rattle i64 and its actual lowering, and any additional target-specific assumptions. Use actual native checker replay for stronger evidence rather than extrapolating from grammar or finite tests. A trusted proof-admission layer would require a separate design/review that addresses toolchain provenance, exact mapping, trust/revocation, cache invalidation and current-call preconditions. Until then, artifacts are inspectable evidence only, not authority to optimize away checks.

### 5.5 Receipt and caching

Record evidence per obligation, not a single Boolean "proved":

- declaration origin and effective policy/context, including inheritance and budget;
- exact source/dependency and metadata hashes; normalized AST and schema versions;
- source mode/scope/precondition, model and target mapping identifiers;
- checker/toolchain versions, binary/library/dependency pins, exact input artifact hashes and checker options;
- separate model proof, source proof, lowering proof, machine-domain/resource proof and exceptional behavior statuses;
- finite test domains and native-checker receipts as separate evidence;
- counterexamples, unsupported features, skipped/disabled status, timeouts, and unproved obligations.

A proof-cache key must bind the whole relevant claim, context assumptions, source/dependencies, mapping, target and checker pins, and requested scope. Revalidate every cache hit against current inputs and applicable trust policy. A changed source byte, dependency, assumption, proof provider or checker invalidates its matching receipt. The first slice should use no persistent cache; add content-addressed caching only after measured overhead shows a need. Never cache an incomplete search as a positive result. Hashes bind integrity, not trust or independent authorization by themselves.

## 6. Acceptance tests and limits

| Test family | What must be demonstrated |
|---|---|
| Ordinary compile isolation | No contracts and no opt-in: existing artifacts, answers, target dispatch and default output byte-identical where deterministic; proof subsystem not entered. |
| Master switch | Explicit declarations and inference requests skipped under off, even with per-predicate infer; no provider work or contract-derived authority. Same source in enabled build still retains declarations. |
| Shared context | Two predicates share one bound switch; two concurrent builds with opposite settings do not affect each other; unresolved/attributed/cyclic configuration rejected; no global state. |
| Resolution | Per-predicate override, module/project defaults, master-off precedence, invalid conflicts and duplicate claims, inheritance cycle/ambiguity refusal; required assurance plus off refuses certification. |
| Parsing/provenance | Ground AST, typed references, proper mode/arity, exact formula and byte pin, duplicate/foreign metadata, executable terms, expansion/quasiquotation/literal EOF refusal; no side effects. Inline extraction later gets separate tests. |
| Inference | Default no search, explicit_only no search; infer only enabled and bounded; unsupported/recursive exhaustion is not success; explicit declarations never silently rewritten. |
| Evidence | A model theorem cannot satisfy a source/lowering requirement; finite sample cannot satisfy unbounded proof requirement; tampered or stale artifacts fail matching; off gives skipped, not verified. |
| Source proof | Pinned accepted recurrence, altered base/guard/step/order/recursive call, wrong mode and failure/extra-answer controls; kernel axiom and assumption audit; finite SWI agreement kept separate. |
| Machine safety | Bounds for each intermediate vs final result, signed limits, documented exceptions and resource/ABI limits; no unchecked result of a Nat theorem. |
| Compatibility | Preserve existing shared-pilot tests, direct Lean/AnTT sidecars, Rattle plain/dialect output and 47-target isolation; follow actual hosted checks and independent review for any implementation PR. |

Measure default compilation overhead before proposing a live integration. With contract processing disabled, there should be no proof checker launch, inference traversal or provider import. Any additional metadata-ingestion overhead should be reported separately from compilation and proof search. No CI required-check policy changes are part of the proposal.

## 7. Decisions still to make

1. **Surface syntax:** choose a qualified metadata predicate and companion format first; add inline source declarations/directives only after safe discovery and an explicit namespace decision.
2. **Initial operational semantics:** specify the precise supported arithmetic and answer-exhaustion relation for triangular sum.
3. **Required assurance:** define obligation sets for a mathematical proof check versus a source-semantic check; leave admission disabled.
4. **Inheritance:** start with a single scoped project/module chain and a build-level master switch. General microtheory inheritance can follow once the conflict and assumption rules are understood.
5. **Inference budgets:** decide limits after profiling a bounded fragment; no unrestricted recursion and no automatic proof activation.
6. **Publication:** merge or finalize the current shared-contract drafts first, then review the narrow declaration/policy slice and the source-proof slice separately.

**Recommended first implementation:** companion metadata declarations plus the immutable policy resolver, with no general inference and no default compiler integration. Then a checked source-to-model theorem for triangular sum. This makes source contracts genuinely useful without pretending that today's model proofs already certify Prolog code.

## References

- [Existing source-contract pilot](SOURCE_CONTRACT_PILOT.md)
- [Lean adapter and native verification boundary](LEAN_SOURCE_CONTRACT_ADAPTER.md)
- [AnTT adapter and proof consumer](../../tests/antt_sidecar/contract_adapter/README.md)
- [Rattle target](../RATTLE_TARGET.md), including `rattle_specs/2`, plain/dialect modes and prefix-fit obligations
- [Existing shared validator](../../src/unifyweaver/proof/source_contracts.pl)
- [Maraca-PL](https://github.com/s243a/maraca-pl)

No code, compiler option, registry entry, CI workflow, proof admission or merge is authorized by this design document.
