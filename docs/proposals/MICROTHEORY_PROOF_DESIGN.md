# Proof obligations for microtheories, inheritance, and three-valued defaults

**Status:** companion design proposal to [Optional proof contracts for Prolog](PROLOG_PROOF_CONTRACTS_DESIGN.md). This is a separate future research slice, not a change to the currently implemented context or grammar gates. The objective is to prove the guarantees of a context's hard rules and its interaction with defaults, with explicit limits on what can be established about learned soft rules.

## 1. Starting point

UnifyWeaver already has an unusually appropriate foundation for this:

- [WAM Circuit IR proposal A7](WAM_CIRCUIT_IR_PROPOSAL.md#a7-quantifiers-and-truth-values) distinguishes strong Kleene three-valued logic, two-channel evidence (including contradiction), hard/soft defaults, and context gates.
- [Exact context implementation](../../src/unifyweaver/targets/wam_circuit_contexts.pl) pools active hard and soft rule rows on separate evidence channels. Inheritance is resolved before the hard layer; a child's rule replaces a parent's by ID and `off(Id)` explicitly disables an inherited rule. The classifier selects scope, not truth.
- [Grammar gates](../../src/unifyweaver/grammar/README.md) describe rule membership in microtheories with hard implications and learned group contributions. A learned contribution is not an assertion of logical truth.
- [Proofs in compilation](PROOFS_IN_COMPILATION.md) distinguishes goal derivations, compiler precondition evidence, and all-input program contracts.

The new question is whether independent proof targets can establish reusable properties about these mechanisms and the rule sets that use them, rather than merely evaluate them on examples.

## 2. Hard-layer proof goals

A microtheory is a context with a collection of active rules, facts and assumptions. Its effective hard theory is assembled only after resolving inheritance and explicit scope overrides. Define the following proof requests separately.

| Claim | What it would establish |
|---|---|
| Internal consistency | Within a stated domain and semantics, the effective hard theory does not derive both a proposition and its explicit negation. Alternatively, identify a model satisfying its hard assertions and constraints. These are distinct formulations outside restricted fragments. |
| Parent compatibility | All inherited hard rules that remain active are jointly satisfiable with the child's local hard rules. If an override is explicit, the proof identifies the parent rule that was removed and why. |
| Strict extension | No parent's hard commitments are removed; the child adds compatible assumptions. A stronger conservative-extension property would show that the child introduces no new consequences over the parent's public vocabulary, under the declared conditions. This is not implied by consistency. |
| Multiple-parent compatibility | The combined effective parents and child do not conflict. Consistency with each parent separately is insufficient. Diamonds, duplicate rule identities and ambiguous priority must be resolved explicitly. |
| Entailment and refutation | From named hard assumptions a conclusion or its negation follows, with a checkable derivation whose scope is the selected context. |
| Rule properties | Exclusive alternatives, exhaustiveness for a specified finite domain, stratification, termination of a bounded decision procedure, and soundness of its proof/refutation reports. |
| Inheritance fidelity | Every emitted effective rule is the correct inherited or local rule; an explicit override was applied only in its allowed scope. |
| Context isolation | Facts in a fictional world, a report or a hypothetical do not silently become facts of the real-world context. |

Parent compatibility means compatibility with a **defined** parent interface. A child which legitimately disables a hard parent rule is a scoped revision, not a strict extension of that parent's full theory. Report both the resolved effective theory and the override inventory. If the intended guarantee is consistency with the unmodified parent, check that stronger claim separately.

For a first pilot, choose a finite set of ground atoms and signed hard Horn rules with positive premises over signed literals. A negative fact is a distinct literal, not negation-as-failure. Use a finite monotone closure of those rules, retaining derivations. A finite universe of m atoms has at most 2m signed literals, so closure reaches a fixed point after at most 2m successful new-literal insertions. Prove soundness and completeness of the worklist for this fragment, and absence of contradictory derived pairs for a pinned theory. This is an exact, decidable consistency check for the restricted signed closure; do not equate it with arbitrary first-order/Prolog satisfiability. For additional hard integrity constraints, define their semantics and prove model satisfaction separately.

Bounded domains must be part of the contract. A conflict-free closure on ten named birds is not evidence of consistency for every bird. In general, Prolog with arbitrary recursion, builtins, function symbols, negation, effects or unknown domain cannot be decided this way. An exhausted bound, unsupported construct or unresolved parent produces `not_proved`, not a consistency certificate.

### Example: a hard parent and a child

~~~prolog
% Illustrative inert theory declarations, not implemented predicates.
hard_fact(world, bird(tweety)).
hard_rule(world, penguin_flight, [penguin(X)], neg(flies(X))).

inherits(penguin_case, world).
hard_fact(penguin_case, penguin(tweety)).
default_rule(world, ordinary_bird_flight, [bird(X)], flies(X)).
~~~

Here `X` denotes a universally quantified rule variable in the proposed syntax and is grounded over an explicit finite domain by the safe rule reader, never executed as an arbitrary Prolog goal. The child retains the parent hard rule, derives `neg(flies(tweety))`, and can prove that no positive default may override it.

A story context might explicitly disable `penguin_flight` and assert `flies(tweety)`. In that effective story context, the hard facts can be consistent; it is **not** a proof of compatibility with the world's unmodified penguin rule. Omitting the declared override would expose a real hard contradiction rather than silently choose a winning assertion.

## 3. Three truth values with an optional default

The source-contract vocabulary should be able to express proofs and refutations in open-world logic. Reuse the exact separation in A7 instead of introducing an incompatible third probability scale.

For conflict-free values, the three-valued interpretation is true, false or unknown. Strong Kleene K3 has an exact implementation with scaled integers:

| Value | K3 code | Hard support (for, against) |
|---|---|---|
| True | 2 | (1,0) |
| Unknown | 1 | (0,0) |
| False | 0 | (0,1) |
| Conflict (diagnostic, not K3) | no valid K3 projection | (1,1) |

Proof artifacts should retain the full two-channel representation even when the external presentation uses three values. A hard contradiction is not an unknown. Do not fold it into the middle value or prove everything from it by classical explosion. Projection to K3 is appropriate only when no contradictory evidence applies (or genuinely established consistency of the relevant scope guarantees this). For conflict-free inputs, K3 connectives use min for conjunction, max for disjunction, and `2 − x` for negation; quantifiers use these operations over the declared finite domain.

A separate tagged default can be selected only when the **completed hard layer** has no applicable evidence in either direction. This is not a claim that failure to prove P establishes ¬P. Model the stages as:

~~~text
hard assessment of proposition P:
  proved_for  = 1 or 0
  proved_against = 1 or 0

hard_presence = proved_for OR proved_against

if hard_presence:
    report exact hard value or hard conflict
else if default mode is enabled and a declared default applies:
    report a tagged default suggestion (or a soft conflict)
else:
    report unknown
~~~

A proof of **no derivation** of either literal requires a sound and complete decision procedure for the agreed fragment, not a timed-out search. If completeness is unavailable, an ordinary "not proved" finding is not permission to apply a default certified as safe. For interactive use, a policy may still give an explicitly provisional suggestion, but never call it a proved truth or proved absence of hard evidence.

Example external API, illustrative only:

~~~prolog
% No default:
?- context_verdict(penguin_case, flies(tweety), default(none), V).
V = verdict(false, hard_refutation).

% A different context, no hard information about flight:
?- context_verdict(ordinary_bird, flies(robin), default(allow), V).
V = verdict(unknown, default(true, ordinary_bird_flight)).

% If both directions have been proved:
V = conflict(hard, ForProof, AgainstProof).
~~~

The second answer preserves the underlying unknown plus the default. A UI can display "presumed true"; a compiler or proof consumer can see that no hard proof was supplied. Declared negative defaults are symmetric. A rule-specific exception blocks its corresponding default without proving the opposite. If both soft directions are applicable and no declared priority settles them, retain a tagged soft conflict or abstain.

There is a useful distinction between these statements:

- `P` follows from the hard theory.
- `P` does not follow from the complete hard closure.
- a specific default rule provisionally recommends `P`.
- the hard closure cannot decide `P` because the search or scope was incomplete.

Only the first is an ordinary positive derivation. An absence result can itself have a proof in the bounded fragment, and the rule for applying the default can be verified, but the resulting default is still defeasible. A later hard fact may supersede it without invalidating the earlier proof about the earlier pinned knowledge base.

## 4. What can be proved in the soft case?

Learned weights, embeddings and fuzzy gates complicate claims about truth, not necessarily claims about how the system behaves.

**Prove structural invariants first.** For all valid inputs, weights and contexts:

1. The hard layer does not depend on soft readouts. The default gate is zero wherever hard support exists; neither training scores nor soft defaults can reopen a hard veto or hide a hard contradiction.
2. Rule selection and context routing respect declared scopes. A weighted average of answers from different contexts is a training readout, not a new logical fact.
3. Exact Boolean/K3 operations and their compiled lowering agree on the declared input domain; probability/weight values satisfy the chosen range and finiteness requirements. Any range preservation, normalization or monotonicity theorem must name its actual operators.
4. A given threshold decision is robust for a specified interval of scores, or the system abstains when the evidence is too close to the boundary. Integer-grid and floating-point error or overflow bounds are distinct obligations.
5. Conflicts and unknowns are not silently collapsed, and missing/error/incomplete states do not look like negative hard conclusions.

The A7 gate is especially attractive because its key invariant is small:

~~~text
P = H_for OR H_against
S_for     = (1 - P) * default_for
S_against = (1 - P) * default_against
~~~

For Boolean P, whenever P = 1 both soft contributions are zero, independent of the learned weights. A proof target can check the algebraic property, and a separate lowering proof can show that the actual compiled circuit realizes these equations. The existing exact and relaxed implementations supply test/reference evidence; a new proof should bind the precise implementations and declare their assumptions rather than assert that all training code is already proved.

### Weight-bounded noninterference: a conditional alternative

The Boolean hard-presence gate is the strongest choice for genuinely hard implications: its noninterference claim is independent of the magnitude of each valid soft weight. For other architectures, including shared weighted scores, the claim can be conditional on certified weight and feature bounds. Do not assume that simply assigning a large weight to a hard rule makes it inviolable.

Let `y ∈ {-1,+1}` be the intended hard decision in a context with no hard conflict. Suppose the hard score `h` satisfies `y*h ≥ H > 0` on the covered domain. Let the complete soft contribution be

~~~text
s = sum_i w_i * x_i
|w_i| <= W_i
|x_i| <= B_i
S = sum_i W_i * B_i
~~~

The triangle inequality gives `|s| <= S`. If the deployed computed score differs from `h+s` by at most `epsilon`, then a sufficient precondition for preserving the sign of the hard decision is

~~~text
H > S + epsilon
~~~

because the resulting signed score is at least `H-S-epsilon > 0`. Strict inequality matters: equality can give a tie. For a nonzero decision threshold, use the hard margin relative to that threshold in place of H. Where an asymmetric bound on the opposing contribution is tighter than an absolute bound, use that bound instead; a global sum is sufficient, not necessary. For multi-class selection, certify the corresponding pairwise hard margin over each competing class's maximum soft advantage and numerical error.

For instance, a hard margin of 5, aggregate possible opposing soft score of at most 3.5, and numerical error bounded by 0.1 leaves at least 1.4 of protected margin. If retraining raises the certified opposing bound to 5 or the features fall outside their certified range, the theorem no longer applies. The certificate must refuse that weighted decision, fall back to a separately verified hard gate, or abstain; it cannot merely report the weighted score as hard.

The bound must cover the **actual deployed computation**, including bias terms, every active inherited contribution, multiplicity of any repeated rule, normalization or nonlinear transforms, feature validity and the final quantized weights. If the allowed context changes which rules apply, verify the bound for each relevant effective context or a conservative maximum over them. A weaker bound for ordinary cases is not enough. Floating-point rounding, finite-value validation, overflow and representable input/index ranges are independent lowering obligations; multiplication by zero is not a reliable veto for NaN or infinity in floating-point arithmetic. Use an exact Boolean selector or validate the inputs and prove the masked arithmetic is safe.

Constrain the training parameterization or project weights into allowed ranges if useful, but independently certify the frozen artifact after training and after quantization/export. Bind weight bytes, feature-domain assumptions, context/rule-roster hashes, margin, arithmetic format and checker evidence. A weight or range change, changed inheritance, or new numerical representation invalidates the corresponding certificate. Learnable scores must not get to widen their own certified bounds during deployment. If no proof of the bounds is available, the result is not a hard guarantee.

This distinguishes three cases: an unconditional structural veto over valid inputs, a conditional numeric noninterference theorem for bounded soft contributions, and a statistical "nearly hard" preference with no such guarantee. A bounded numeric architecture may implement logically hard decisions **within the certified domain**, while truly hard rules are better protected structurally when feasible. At both hard conflict and unknown, retain the evidence-state semantics from section 3 rather than treating a large score as a proof.

### Composition by a bounded soft layer

Rather than giving every soft rule a separate contribution at the final decision, aggregate them into a single activation with a certified output range. For example, in ideal real arithmetic,

~~~text
z = sum_i w_i * gate_i
soft = B * tanh(z)     # |soft| <= B

hard layer:
    for-only      -> h - threshold >= H
    against-only  -> threshold - h >= H
    unknown       -> separate unknown/default path
    both          -> separate conflict path

final score on a decided hard path = h + soft
~~~

If `H > B + epsilon`, the final threshold decision cannot change. The proof of the soft bound is local to the bounded activation, independent of the number or magnitude of the contributing valid soft weights. A clipped or bounded piecewise-linear activation is another candidate if exact integer or fixed-point lowering makes the range proof easier. The trainable activation's saturation and gradients affect learning quality, not the range theorem. The actual implementation still must validate finite inputs and prove safe accumulation, activation/output bounds, rounding and comparison; bounded mathematical tanh alone does not justify unchecked overflow or NaN in the preceding sum.

Combining several hard gates through an unconstrained scalar sum is more difficult: a positive and negative hard gate may cancel, and a small residual margin may permit the soft layer to decide an actual contradiction. Instead use a separate hard-evidence aggregation layer, retaining both evidence channels and resolving scopes before aggregation. Establish the sign and minimum margin only for the decided, conflict-free cases. Unknown and both are tagged outcomes and do not traverse that signed hard-decision contract. If several stages contribute to a final hard margin, each stage needs a stated input/output invariant and its own error budget, or a compositional certificate for the combined margin.

This gives two small, reusable proof interfaces: the hard layer establishes its status and minimum decided margin; the soft layer establishes a maximum perturbation. The composition theorem consumes those facts. A structural veto can still suppress the whole soft layer when hard evidence exists; the bounded perturbation variant is useful where soft scores are also retained for ranking or a common activation. It never makes opposing hard evidence disappear. If the architecture needs the soft gates to retain more influence on ambiguous cases, those cases can use a separate default or abstention path, not a reduced hard margin.

**Measure empirical performance separately.** Calibration, whether the classifier selected the correct microtheory, whether the learned default is helpful, and the reliability of "usually" claims depend on data. Report errors, calibration and uncertainty on independent held-out examples; a formal noninterference theorem is not evidence that the learned rule is semantically right. A well-calibrated probability is not a hard truth value.

Potential later work: prove satisfiability of hard constraints alongside soft preferences, prove bounds on an objective or stability under allowed changes, then evaluate learned rankings empirically. Avoid treating a weight of 1 or an especially high learned score as a proof.

## 5. Integration with the source-contract design

Use the same separation between a claim, evidence and authorized use. A future context-scoped declaration could be:

~~~prolog
% Proposed metadata:
uw_contract(ctx(penguin_case), inheritance_and_defaults,
    contract([
        scope(finite_domain(birds_v1)),
        ensures(hard_consistent),
        ensures(compatible_with_effective_parents),
        ensures(defaults_only_when_hard_unknown)
    ])).
~~~

These new proposition forms need explicit types and semantics before they become supported syntax. The first proof target may check a fixed closure invariant and a proof of the A7 gate property. No arbitrary untrusted rules are called by the validator. Bind the effective rule table and its resolution trace, exact source/declaration hashes, parent dependency/policy hashes, finite domain, selected logic, default policy, checker/mapping versions, and requested proof scope. Any hard rule change, parent change, different context or changed override invalidates the affected receipt. A context's proof is reusable only for the same assumptions and matching scope.

Build-level `contracts_enabled(false)` disables **proof work**, not the existing behavior of a context gate or its hard/default rule execution. Those are different policies. A context-specific default switch `default(none)` disables fallback conclusions, not proof verification. Likewise `proof_policy(off)` must not implicitly drop a hard logical rule. This is a crucial distinction for the proposed shared configuration.

## 6. Suggested incremental work

After the source-level triangular sum proof/policy work is stable:

1. **Design and test the finite signed-Horn reference subset.** Two-level parent example with compatible extension, declared override, unauthorized conflict, unknown and an incomplete-domain control. Pin sources/domains and rule identities; no change to default compilation.
2. **Lean proof sidecar first.** Formalize signed closure and prove the worklist and consistency criterion for the supported subset. Prove the small hard/default noninterference equation for every Boolean state. Check actual native kernel and axiom evidence. Keep rule-table/Prolog-to-model binding and any Circuit IR lowering proof separate explicit obligations.
3. **AnTT proof consumer.** Expose the verified invariants of context closure and default gating via typed interfaces, with native replay and separately pinned imports. Avoid claiming a proof of learned semantics.
4. **Rattle / Maraca-PL checks.** For an executable finite closure or gate, specify bounds, termination, indexing, arithmetic plus equivalence to the abstract reference. Use Maraca finite samples and boundary/counterexample search; native Rattle proof obligations are separate.
5. **Only then extend inheritance or inference.** Multiple parents, cycles/refinement rules, rule-specific exceptions, alternative three-valued connectives and soft interval properties each need deliberate tests and scope. Add neither live theorem admission nor default proof inference as part of this research slice.

The first meaningful deliverable is a proof that a particular small hard microtheory is internally consistent (in its defined finite fragment), compatible with its effective parent, and cannot have its hard verdict overwritten by an optional default. It is modest enough to check independently and directly useful for larger context systems.

No changes to existing grammar/circuit code, policies, target registration, CI, or proof admission are authorized by this proposal.
