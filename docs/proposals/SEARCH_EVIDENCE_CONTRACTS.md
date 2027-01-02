# Search microtheories: evidence preservation and contradiction contracts

**Status:** proposal with a replayed, isolated proof pilot; not a deployed compiler feature. Companion to the optional Prolog proof-contract and microtheory proof designs. Nothing changes default Prolog execution, the search ranking, rule training, target registration, proof admission, or CI.

## 1. Philosophy: justify a filter, not the truth of the world

When a search query asks for rivers longer than 300 km, the relevant guarantee is that the information extracted from a sentence supports, refutes, or leaves open that proposition. A parser may be wrong, a source may be wrong, and sources may disagree. A proof over extracted facts does not establish their factual accuracy or the correctness of unrestricted natural-language parsing. Separate these questions:

1. **Interpretation:** identify the entity, dimension, time, event, and measurement, and retain the source and reading. Competing parses are hypotheses, not independent sources.
2. **Hard inference:** derive signed evidence using explicit rules. Rule applicability and input validity are preconditions; a failure to establish them is not negative evidence.
3. **Conflict and decision:** preserve both signs, expose disagreement, and select a search policy. This layer must not mistake an unknown for a refutation.
4. **Soft ranking:** learned features, defaults, BERT masked-token priors, language-model suggestions, and database/search results may help find evidence or rank it, with provenance. Model scores are not certified facts; their presence must not establish a hard derivation.

For example, an equality `length = 250 km` and independent information that two nonoverlapping sections total `240 km` conflict as exact measurements but both refute `length > 300 km`. The comparison can be settled conditional on either reading without averaging the two. If the equality was calculated from the sum, the two derivations must not count as independent corroboration. If instead the sources say 250 miles (402.336 km) and 200 km, they support opposite signs of the comparison. Report that conflict rather than hiding it. No comparison between different rivers, dimensions, or time contexts follows from this example.

Optional statistical resolution for sufficiently many distinct, comparable sources can use a declared robust policy (e.g. a 25% trimmed/interquartile mean). It must specify source independence, units, minimum sample size, ties, and rejection criteria before seeing a query result. Two measurements alone generally cannot establish which is an outlier. If every retained value lies on the same side of a threshold then every nonnegative normalized weighted mean also lies on that side; a proof of that fact is not a proof that the retained values are accurate. The first pilot needs no aggregation at all.

## 2. Specification: two evidence bits and policy-specific decisions

For a ground query `Q` in a fixed context, maintain independently derived booleans `P` (a positive witness) and `N` (a negative witness). The two bits encode four states:

| P | N | Evidence state | Strict inclusion policy |
|---|---|---|---|
| 0 | 0 | unknown | abstain |
| 1 | 0 | supported | include |
| 0 | 1 | contradicted | exclude |
| 1 | 1 | conflict | abstain and flag |

This is a four-state evidence interface, not an instruction to adopt a four-valued logic for every Prolog predicate. A three-valued public decision can map conflict to unknown while retaining the conflict flag and both derivations for explanation. For exploratory or dispute-oriented search, a conflict may be more relevant than an unknown. For strict filtering it must not be silently included or excluded. Relevance and support are distinct, so the default ranking should not impose a universal ordering of conflict versus unknown. `false` is refutation (not merely failure to prove support). Negative evidence is explicit; the closed-world convention may still be used for declared complete finite relations, but not as an implicit rule of text entailment.

A future context resolver may use an explicitly configured priority between sources or microtheories. Its decisions must retain the original evidence and policy, be independent of rule enumeration order, and return unknown on unresolved ties. Defaults are tagged, optional, and can produce a suggested answer for an unknown. They never create a hard witness, erase a hard conflict, or change a hard-only query's answer. A local hard/soft separation can make this structural; alternatively a bounded soft activation `s` with `|s| ≤ B` and hard margins `|h| > B + ε` can prove that signed hard decisions cannot be reversed even with a numerical error bound ε. This does not settle two competing hard signs; preserve both first. The bound must be certified for the actual model, input ranges and arithmetic, or enforced by a final bounded activation. Do not interpret model scores as independent factual evidence.

## 3. Negative controls: why a source-level contract is useful

The following executable Prolog program is the positive source in the pilot. `evidence/2` is the fixed context's signed relation, and these queries are ground:

```prolog
supported(Q) :- evidence(positive, Q).
contradicted(Q) :- evidence(negative, Q).
```

The first deliberately invalid control uses negation as failure:

```prolog
supported(Q) :- evidence(positive, Q).
contradicted(Q) :- \+ supported(Q).
```

With no evidence at all, `contradicted(river)` succeeds in the invalid version. With both signs present it fails, losing genuine negative evidence. Ordinary Prolog accepts and runs both versions. The type of error matters directly for search: a missing measurement must not be treated as a reason to exclude a result.

A second invalid version has an explicit negative witness but suppresses it whenever there is also support:

```prolog
supported(Q) :- evidence(positive, Q).
contradicted(Q) :- evidence(negative, Q), \+ supported(Q).
```

This looks safer than the first and passes the empty-evidence case, but turns conflict into support-only. It demonstrates why checking only the unknown case would be insufficient.

**Contract:** for every combination of positive and negative evidence for the query, and both signs of an unrelated query, returned support equals positive evidence and returned refutation equals negative evidence. This is stronger than merely excluding a false answer on a missing fact. It proves soundness and completeness for the two-bit projection, preservation of conflict, and noninterference from the unrelated signed evidence in this small fragment. It neither proves a sentence has a valid parse nor proves that the world is consistent.

The proposed surface can eventually be an opt-in source contract for a named ground predicate/mode, with explicit open-world evidence semantics. The actual compiler directive syntax belongs in the existing proof-contract design; do not reserve new syntax in this pilot.

## 4. Replayed proof and source connection

The isolated files in `prototypes/search_evidence_contract/` make the examples run and submit the *same contract* for all three source programs. No general Prolog translation is claimed.

- SWI-Prolog reads exactly the two supported clauses as inert terms, checking their variable sharing (`=@=`), and selects one of three known fragment expressions. It refuses other source shapes, including an incorrect head/body variable, a directive (including a stderr-writing one), and an attempted trailing directive. It does not consult a supplied source during lowering. Only those accepted, isolated fixtures are executed for the runtime cross-check; this is not a sandbox for arbitrary source code.
- The finite Prolog harness runs 16 contexts per source (four signs of evidence for the query and unrelated query). All 48 rows match the translated Boolean expression. Ground query, finite extensional evidence, no recursion, no general negation are deliberate limits.
- A Lean model is generated from the recognized source shape, not picked independently of the program. For explicit refutation the model is `contradicted p n u v := n`; for the closed-world control it is `!p`; for the conflict mask it is `n && !p`. In each case support is `p`. The theorem is identical:

```lean
def Contract : Prop := ∀ p n u v : Bool,
  supported p n u v = p ∧ contradicted p n u v = n

theorem preservesEvidence : Contract := by
  unfold Contract
  intro p n u v
  cases p <;> cases n <;> cases u <;> cases v <;> decide
```

Native replay with SWI-Prolog 9.2.9 and Lean 4.19.0:

| Source | SWI/translated-model parity | Contract submitted to Lean | Independent theorem of violation |
|---|---:|---|---|
| `explicit.pl` | 16/16 | passes, axiom-free | not applicable |
| `closed_world.pl` | 16/16 | rejected (exit 1) | passes, axiom-free; empty query evidence |
| `masks_conflict.pl` | 16/16 | rejected (exit 1) | passes, axiom-free; both signs present |

The failed theorem logs may show Lean's recovery `sorryAx`; no failed proof is accepted, and each separate negative witness theorem must compile with no axioms. A tool crash or unsupported source is not a successful negative proof. The runner requires the expected false-proposition rejection and a successfully checked theorem negating the contract for each mutant. The wrong-variable and three directive-shape controls are refused before execution. The runner checks the specific refusal exit code and absence of an execution marker on both stdout and stderr. SWI starts with `-f none -F none` to disable user and site startup files (SWI 9.2.9 does not support a `--no-init` switch). See `native_receipt.zip` archived alongside the examples (including rejected Lean source and log files, not active build inputs). Replay:

```
python3 prototypes/search_evidence_contract/run_pilot.py --swipl swipl --lean lean --out /tmp/new-search-evidence-receipt
```

Use an absent output directory. The runner copies each source, hashes source/runner/lowering/runtime artifacts and generated models/logs, and checks the native exit statuses. The Lean kernel proves the finite Boolean contract; the correspondence with the selected Prolog fragment is checked by exhaustive concrete runtime controls, not a formally verified general compiler or arbitrary Prolog proof checker. The trusted computing base includes SWI, the narrow recognizer, the expression map, and the evaluation harness. Future proofs of compiler lowering/refinement are separate milestones. No default behavior, theorem admission, or general source-to-target soundness is authorized by these results.

## 5. Implementation roadmap and microtheory boundaries

1. **Evidence states first.** Extend the tiny sign-projection fragment only after review. Define stable context and ground proposition identifiers and return explicit witness provenance. Test unknown, each sign, both signs, duplicate derivations, unrelated facts, and a disabled/default-only context. Default must not enter the hard evidence relation. Restrict recursion to a finite, range-restricted, signed rule closure; test termination and well-formedness before asserting general properties. Empty, missing, and unsupported are separate outcomes at the API boundary.
2. **Numeric and measurement microtheories.** Use exact rationals and positive-scale unit conversions for a fixed entity/dimension/time. Prove that normalization preserves comparisons and refutations, including strict/non-strict boundaries, unit incompatibility and malformed inputs. Bounds from sums are conditional on a proven disjoint/exhaustive partition. Do not collapse competing measurements into a single value. A numerical microtheory provides shared laws for measurements and temporal computations.
3. **Semantic roles and temporal contexts.** Prove conflict propagation when role reversal or an incompatible event interval is asserted. Do not compare different entities or events merely because their words look similar. Subject/object and correct event attachment are measured against annotated data, not assumed perfect.
4. **Syntax microtheory.** Treat syntax and parse alternatives as an evidence producer usable by those theories. Prove well-formed mappings for restricted grammar constructs (roles, polarity, scopes, supported comparisons); assess coverage and erroneous exclusions empirically. Do not require that real text is consistent. Do not merge incompatible parses as if both were established facts; record interpretation identity and distinguish conflict across alternatives from within one interpretation.
5. **Query policy and soft integration.** Prove that a strict filter cannot exclude an unknown merely by closed-world failure, that genuine hard conflicts remain observable, and that bounded learned gates cannot override an unopposed hard sign. Expose optional defaults and ranking strategies as explicit metadata. Choose different relevance policies for contradictory-document searches and strict searches. Compare the effect on real search quality, including coverage, false exclusion and calibration, not just the number of formally accepted facts.

Annotated public corpora in the five areas (quantities/ownership, numerical inference, semantic roles, dates/durations, human-checked treebanks) supply development and evaluation evidence. A dataset does not itself define a microtheory or confer truth. Text and labels should remain tied to pinned corpus versions and applicable licenses. Use disjoint evaluation data and negative controls; retain both successful and inconclusive results.

An initial target is the shared source-contract layer with Lean checking the small semantic statement. Rattle can later express analogous pre/postconditions and checked finite arithmetic/resource obligations; AnTT can replay typed proofs when the native checker supports the required fragment. Neither adapter makes the Prolog source verified unless the supported lowering and proof boundary are established. Keep all proof steps optional unless the user explicitly requests inference or contracts. Avoid automatic cross-theory conflict resolution, unconstrained proof search, and treating unknown as false in open-world text reasoning.
