# Proposal: WAM → Circuit IR (Handwired-inspired neural/symbolic target)

Status: Draft / discussion (second-round addendum A1–A15 at the end)

Progress, with Mermaid charts of what is merged and what is next:
- [WAM Circuit IR status](../WAM_CIRCUIT_STATUS.md): the implementation checklist for the Circuit IR, its backends, the PTX predicates and the three-valued quantifiers.
- [Declarative model status](../DECLARATIVE_MODEL_STATUS.md): what a model author can declare in Prolog, what UnifyWeaver generates from it, and which connections to these kernels are tested.

Inspiration: [chenglou/handwired](https://github.com/chenglou/handwired)

## Motivation

Handwired builds exact FP32 circuits from a tiny set of primitives
(`affine`, `reglu`, `boolean`, `indexRead`) over a fixed table of source
cells, executed as a recurrent loop (`state` → `next`). A WAM step is a
fixed state transition, so it can be expressed as such a circuit. The
resulting network is an exact symbolic WAM at initialization, and can then
be trained on general logic problems and allowed to drift away from the
strict WAM architecture.

Rather than transpiling WAM → JavaScript → Handwired (JS is only Handwired's
host builder language, and dynamic objects/loops would have to be stripped
back out), UnifyWeaver should lower WAM directly into a small **Circuit IR**
with multiple backends (Handwired first, then PyTorch/JAX/ONNX).

## Theory

1. **WAM as initialization.** Compile a WAM step into exact weights. This is
   a structured prior, not a fixed final architecture; training on logic
   tasks fine-tunes it (frozen kernel first, then gradual unfreezing).
2. **Gradients through discontinuities.** Comparisons, booleans and table
   reads are step functions. Use statistical gradients / describing
   functions (expected gain of a nonlinearity under an input distribution)
   to linearize them during training; straight-through and backward-difference
   estimators are fallbacks. Exact versions are restored at inference.
3. **Inputs.** Text (JSON) is encoded with a pretrained model's hidden layer
   (e.g. Qwen 0.5B) and mapped into the circuit's input space either by an
   MLP projection or by attention over the token-embedding stream.
4. **Memory.** External memory is a JSON object; updates are a stream of JSON
   diffs, processed the same way (embedding + attention). After training,
   the text form of memory may be discarded and only embeddings kept.
   Exactness tradeoff: a split of latent memory (compressed, heuristic) and
   a small symbolic working memory (exact heap/trail) may be needed.
5. **Feedback loops.** Feeding outputs back to inputs gives a loop transform.
   Vector feedback generalizes better and is differentiable (BPTT);
   text feedback is valuable for generating inspectable training data.
6. **Hybrid training via masking.** Randomly mask portions of the text input
   (modality dropout) so the system relies on latent/vector state and is
   less dependent on text.

## Circuit IR sketch

Every wire is FP32 with a declared domain (`bool`, `grid(Lo,Hi)`) so backends
can check exactness (integers exact within ±2^24).

```prolog
state_table(heap_tag, size(H), grid(0,3)).      % 0=REF 1=CON 2=STR 3=LIS
state_table(heap_val, size(H), grid(0,MaxId)).
state_table(reg_tag,  size(R), grid(0,3)).
state_table(reg_val,  size(R), grid(0,MaxId)).
state_wire(fail, grid(0,1)).
```

Primitives:

- `affine(Out, Bias, [W*X, ...])`
- `reglu(Out, Gate, Val)` — relu(Gate)*Val
- `boolean(Out, Expr)` — exact `{0,1}` comparison/logic
- `index_read(Out, Table, Index)` — exact `Table[Index]`
- `param(Out, Init, frozen|learnable)`

Macros (expand to primitives): `select/4`, `table_write/5`
(masked write: slot i updated when `Enable * (Index == i)`), `unroll/5`.

### Example: deref step and get_constant

```prolog
step_deref(A0, A1, [
    index_read(Tag, heap_tag, A0),
    index_read(Val, heap_val, A0),
    boolean(IsRef, eq(Tag,0)),
    boolean(NotSelf, neq(Val,A0)),
    reglu(Follow, IsRef, NotSelf),
    select(A1, Follow, Val, A0)
]).

op_get_constant(C, Ai, [
    index_read(Start, reg_val, Ai),
    unroll(K, step_deref, Start, Addr),
    index_read(Tag, heap_tag, Addr),
    index_read(Val, heap_val, Addr),
    boolean(IsRef, eq(Tag,0)),
    boolean(IsCon, eq(Tag,1)),
    boolean(Match, eq(Val,C)),
    table_write(heap_tag, Addr, 1, IsRef),
    table_write(heap_val, Addr, C, IsRef),
    boolean(Ok, or(IsRef, and(IsCon,Match))),
    boolean(fail, or(fail, not(Ok)))
]).
```

Note: a JSON property lookup is not directly compilable; JSON memory is
lowered to interned integer IDs in parallel numeric tables.

## Relation to TensorFlow/XLA

Structurally the IR is a minimal static graph like TF1 `GraphDef` / XLA:
`index_read` ≈ `tf.gather`, `select` ≈ `tf.where`, `table_write` ≈
`tensor_scatter_nd_update`, `param` ≈ `tf.Variable(trainable=...)`. It
differs by enforcing exact integer grids and a 4–5 op surface. TF/JAX/PyTorch
are natural training backends.

## Prototype milestones

1. Define IR terms + an interpreter in Prolog for reference semantics.
2. Lower `deref` (bounded K), `put_variable`, `get_constant`, `unify_value`.
3. Handwired backend; verify against existing WAM tests.
4. PyTorch backend with describing-function gradients.
5. Attach Qwen 0.5B embedding encoder, JSON-diff memory stream, masking.
6. Train on general logic problems; measure drift vs. exactness.

## Open questions

- Cost of masked writes as heap grows (banking, host-applied writes).
- Choice of unroll bound K and step budget per query.
- How much symbolic working memory must stay exact after training.

---

# Addendum: second review round

The sections above are the first draft and are unchanged, apart from the
status line. This addendum extends them. Where it qualifies a claim above,
it says so explicitly.

## A1. Two experiments, kept separate

The theory above combines two different research questions. They should be
tested separately.

- **Experiment 1: learn where to search, keep the WAM exact.** A learned
  component orders clauses or proposes bindings, and the exact WAM checks
  every step.
  - Baseline: the plain WAM with the same step budget, on held-out logic
    problems.
  - Metrics: number of verified answers and number of search steps.
  - Soundness holds by construction. Within a budget, a bad heuristic can
    miss an answer, but it cannot turn a wrong answer into a valid one.
- **Experiment 2: learn part of the transition itself.** Compare three
  starting points for the same circuit:
  - WAM-initialized weights;
  - random weights;
  - the exact-core hybrid from Experiment 1.

  Measure both generalization and loss of WAM behavior, using parity
  against the existing WAM reference tests.

**Qualification of Theory item 2.** Restoring exact gates at inference
gives back the WAM only if training kept the parameters near their WAM
values. A hard comparison applied to drifted weights is a different
machine. This should be measured, not assumed.

**Precedent.** Differentiable Forth (Bošnjak et al., 2017) is the closest
prior work. It kept the interpreter fixed and learned the holes ("slots") in
program sketches. Learning *away* from WAM semantics is the new hypothesis
to test here.

The first comparison should leave out Qwen, JSON diffs and text masking, so
that the effect of WAM initialization is measured on its own.

## A2. What is being learned

A WAM step circuit has two separate parts, and "letting it drift" means
something different for each:

| Learned part | What drift means | Prior work |
|---|---|---|
| Interpreter weights (deref, unify, backtrack) | The semantics of logic change for *every* program at once | — |
| Program tables (bytecode and clauses held as data) | Rules are edited | ∂ILP, Differentiable Forth |
| Specialized circuit (WAM step partially evaluated against one predicate's bytecode, i.e. the first Futamura projection) | Weights correspond to clause structure, so drift is a program edit | Partial evaluation |

The third option matches how UnifyWeaver already compiles per predicate to
its other targets. Experiment 2 should use this three-way split as its main
axis. Program-side learning is the more promising of the two sides: it
leaves the meaning of unification and backtracking intact.

## A3. Smoothing turns the WAM into an attention machine

Theory item 2 relies on describing functions. Concretely, add Gaussian noise
with scale σ to the inputs of each discrete operation and take the expected
output:

- **`boolean` threshold.** The expected output is the Gaussian CDF
  Φ((x − θ)/σ). Its slope is a surrogate gradient concentrated near the
  threshold.
  - A first test on one gate: compare this surrogate with straight-through
    estimation on a small problem, and score both with the hard circuit at
    inference.
- **`index_read(T, i)`.** Center the bins on the integers so the zero-noise
  limit recovers the exact read: `p_σ(j | i) = P(round(i + ε) = j) = P(j − 0.5 ≤ i + ε < j + 0.5)`
  (using `⌊i + ε⌋` would put ~50% of the mass on `i − 1` at any exact interior
  integer `i`, even for arbitrarily small symmetric noise). Because Handwired's
  `indexRead` evaluates `candidates[floor(index)]`, the exact circuit should
  read at `floor(i + 0.5)` (one extra affine bias `+0.5`) so `σ → 0` agrees
  with the hard read at every address (e.g., `3.7 → 4`), not only at exact
  integers. The expected output is `Σ_j p_σ(j | i) · T[j]`, which is soft
  attention with location-based addressing as in a Neural Turing Machine.
  Out-of-range addresses must still be tested explicitly (A4) rather than
  relying on clamping or zero-padding.
- **`table_write`.** The expected update is an NTM-style soft write,
  T[j] ← T[j] + p_σ(j | i) · e · (v − T[j]), where e is the write-enable
  signal.

As σ → 0 (with centered bins, `floor(i + 0.5)` in the exact read, and explicit
bounds checks) the exact operations return. So σ is a single temperature dial
between "soft-attention memory network" and "exact WAM". The Qwen attention
front end (Theory item 3) and the WAM core then belong to one family, and σ
can be annealed during training.

**Per-step reliability and the noise baseline.** At a given temperature σ, each
noisy step has a per-step reliability `p(σ)`. If steps fail independently,
`k`-step all-match reliability is `p(σ)^k` (e.g., 99% per step gives 95.1%
over 5 steps). In practice, shared disturbances can correlate steps, and
interior errors can self-correct before final snapping—so the right reference
is an **empirical noise baseline** `E_baseline(σ, k)`, measured as whole-chunk
agreement directly on the frozen WAM at each `(σ, k)`:

- **Training vs. held-out interpretation:** beating `E_baseline(σ, k)` only on
  training data is an overfitting warning (memorization). Beating it on
  held-out problems counts as genuine learned robustness only when weight-scale
  gaming is ruled out (see next bullet)—because scaling weights up reduces
  fixed post-sum noise on held-out inputs just as it does on training inputs.
- **Where noise enters:** specify whether noise is injected *before* or *after*
  the weighted sum. Fixed noise added after the weighted sum can be drowned out
  by scaling weights up (shrinking effective temperature `σ_eff = σ / ‖w‖`) on
  both training and held-out inputs. A held-out win therefore indicates true
  robustness only if one of three conditions holds: (1) noise is added before
  the weights so it scales with them, (2) weight norms are fixed or normalized,
  or (3) the comparison is made at equal effective noise `σ / ‖w‖`.
- **Annealing and chunk-length schedule:** lower σ once held-out agreement
  plateaus near `E_baseline(σ, k)`, and keep chunk size `k` small enough at a
  given σ that the baseline stays informative.

## A4. Bounded operations report a status: ok, fail or incomplete

Two problems in the sketch above:

- **Long reference chains.** As sketched, `deref` follows at most K links.
  A chain longer than K leaves `get_constant` looking at a reference it has
  not finished following, and it can then report a wrong success.
- **Out-of-range addresses.** Handwired's `indexRead` can clamp an
  out-of-range index or return zero (see the "Index reads" section of
  Handwired's `docs/execution-model.md`). Neither behavior is a WAM fault
  signal.

**Fix.** Every bounded operation also returns a status: `ok`, `fail` or
`incomplete`. `incomplete` covers both an exhausted bound and an
out-of-range address. It is sticky: once set, the step cannot report `ok`.

**Exact-mode arithmetic contract.** In exact mode every wire value, every
index, every affine term product, every ReGLU product, and every
left-to-right affine partial sum (bias included) must be an integer in
`[-16777216, 16777216]` (±2^24, the IEEE float32 exact-integer range).
Both the Prolog reference evaluator and the NumPy backend check this and
raise (`domain_error` / `ValueError`) instead of computing a value FP32
cannot represent exactly. Under this rule FP32 and exact arithmetic agree
by construction, whatever the summation order. The check applies
everywhere a product or running sum is computed, including ReGLU and
anything `select` expands into.

Two known FP32-vs-Prolog divergences are closed by this contract rather
than by matching float32 rounding in Prolog:

- **Case A (`index_read` near 0.5).** For
  `index = nextafter(float32(0.5), 0)` (= `0.4999999701976776`), FP32
  `floor(index + 0.5)` is `1` while Prolog FP64 yields `0`. Exact mode
  rejects a non-integer index. `floor(i + 0.5)` with fractional `i`
  belongs to smoothed mode (A3), defined as FP32 arithmetic, where
  bit-exact parity with Prolog is not claimed.
- **Case B (affine intermediate past 2^24).** Affines such as
  `bias=0, weights=[2^24, 1, -2^24], inputs=[1,1,1]` have LTR partial
  sum `2^24 + 1`, which FP32 rounds back to `2^24` (final sum `0`) while
  Prolog yields `1`. Exact mode rejects the out-of-range partial.

```prolog
% One deref step carrying an incomplete flag (0 = fine, 1 = incomplete)
step_deref(A0-I0, A1-I1, [
    boolean(InRange, and(ge(A0, 0), lt(A0, heap_size))),
    index_read(Tag, heap_tag, A0),
    index_read(Val, heap_val, A0),
    boolean(IsRef,   eq(Tag, 0)),
    boolean(NotSelf, neq(Val, A0)),
    boolean(Follow,  and(IsRef, NotSelf)),
    select(A1, Follow, Val, A0),
    boolean(I1, or(I0, not(InRange)))
]).

% After unrolling K steps, a still-followable reference means incomplete:
%   boolean(Incomplete, or(I_K, Follow_K))
```

Section A8 turns `incomplete` from an error into a resumable suspension.
Parity with the reference WAM on the four-instruction fragment, including
correct `incomplete` reporting, should be shown before the prototype is
widened.

## A5. Checked answers and proof traces

- Experiment 1 is sound by construction, because the exact WAM checks every
  answer.
- Experiment 2 loses that guarantee unless the network also outputs a
  **proof trace**: the clauses used and the bindings made. Replaying a trace
  in the WAM is cheap and exact, even when finding it was heuristic. That
  gives generate-and-verify soundness for a single completed answer even for
  drifted networks; it does *not* by itself certify a resumable intermediate
  continuation (for which see A10's continuation replay check).
- This gives text/JSON feedback (Theory item 5) a specific job: **text is
  the certificate**, and vectors are the internal computation.

## A6. Training targets: queries over knowledge bases

**The network outputs a Prolog query, and the WAM runs it exactly against a
knowledge base.** The learned component writes the program (the program
side of A2), and every output can be checked by running it.

- **Output form.** Two options, and training on both is reasonable:
  - Prolog text: easy to inspect, and fits the text-feedback loop.
  - Compiled WAM query code (`put_*` instructions followed by `call`):
    stays inside the circuit.
- **Constrained output.** Outputs must parse. Constants should point into
  the interned atom table (a copy or pointer mechanism) rather than spell out
  names. This stops the network from naming things the knowledge base
  doesn't contain.
- **Training signal.**
  1. Supervised training on gold queries first.
  2. Then execution-based training: run the query and reward correct
     answers. Many different queries are correct, so exact query match is
     the wrong target at this stage.

**Curriculum.** Each stage adds one difficulty, so a failure can be traced
to a specific step.

| Stage | Sources | What it tests |
|---|---|---|
| 1 | WordNet's Prolog distribution (`wn_s.pl`, `wn_hyp.pl`, …), ProofWriter, CLUTRR | Text → query → WAM works exactly. Small, logical, with answers (and proofs) to check against |
| 2 | Cyc-style rule macros and defaults | Higher-order expansion, default reasoning |
| 3 | Wikidata / YAGO, with KQA Pro and LC-QuAD 2.0 question sets | Scale and retrieval |

**Notes on Cyc.**

- OpenCyc was discontinued in 2017. Its public release was mostly taxonomic
  (`isa`/`genls`). Most inference rules were in ResearchCyc and commercial
  Cyc, so check which version is available before building around it.
- CycL is higher-order and organizes knowledge into microtheories
  (contexts). A Prolog encoding needs reification such as
  `holds(Pred, Args, Mt)`.
- **Rule macro predicates are second-order templates.** For example,
  `relationAllExists(hasPart, car, engine)` means "every car has some engine
  as a part". Others include `relationExistsAll`, `relationAllInstance` and
  `genlPreds`. A compiler can expand them into first-order clauses, with
  Skolem terms for the existential witnesses. Higher-order logic goes in and
  first-order clauses come out, so neither the WAM nor the circuit ever sees
  higher-order logic.
- Cyc distinguishes monotonic from default assertions, supports exceptions,
  and weighs pro and con arguments. Section A7 maps these onto circuit
  weights.

**Knowledge-base size.** A large knowledge base cannot sit in the circuit's
fixed tables. It stays external, and a retrieval step loads relevant facts
into the bounded symbolic working memory. This is the latent/symbolic split
from Theory item 4, and retrieval is a natural place for a learned
component.

## A7. Quantifiers and truth values

**Starting point.** The author's earlier prototype, PyroLogi, has:

- `forall_kb` and `exists_kb`: domain-restricted quantifiers that enumerate
  the domain's members;
- Kleene's strong three-valued logic (K3) via a `maybe` type;
- Cyc-style defaults via `typically`, `exception` and `presumed`.

This lowers exactly onto the circuit primitives.

**K3 encoding.** Encode false, unknown and true as 0, ½ and 1. Then:

- ∧ is min, ∨ is max, and ¬ is 1 − x;
- ∀ over a bounded table of N entries is a tree of N − 1 min operations,
  ⌈log₂ N⌉ layers deep, and ∃ is the same with max;
- `max(a, b) = a + relu(b − a)` and `min(a, b) = a − relu(a − b)`, so both
  are affine-plus-ReLU and exact in FP32.

The exact evaluator takes integers only (A4/A13), so the implementation
scales K3 by 2: false, unknown and true are 0, 1 and 2, and ¬ is 2 − x.
Scaling keeps min and max, and 2 − x fixes unknown and swaps true and
false, so the exact contract needs no half-integer mode.

**The existing UnifyWeaver fuzzy DSL** (`docs/proposals/FUZZY_LOGIC_DSL.md`)
uses the product t-norm and the probabilistic sum. Both also lower exactly:

- For a, b in [0, 1], the product a·b is one `reglu(a, b)`, because
  relu(a) = a.
- The probabilistic sum a + b − ab is one `affine` plus one `reglu`.

**Relaxation for training.** Allow any value in [0, 1] and replace min/max
with softmin and log-sum-exp at temperature τ. As τ → 0, this recovers K3 on
inputs in {0, ½, 1}. It is the same dial as σ in A3, applied to quantifiers.

Implemented for both encodings (`wam_circuit_py/relaxed_logic.py`, which runs
the circuits of `wam_circuit_relaxed.pl` on JAX):

- ∃ is log-mean-exp over the members (log-sum-exp less τ log N) and ∀ its
  dual, ∧ and ∨ the two-argument versions, and ¬ stays exact. These stay
  inside the input range and are monotone in each input. Over N members
  of a body with c binary connectives on its deepest path, the result is
  within τ (log N + c log 2) of the exact value.
- Counting quantifiers keep the exact counts and soften only the
  threshold: L and U come from the same split as the circuit (in K3,
  relu(2x − 1) and relu(1 − 2x)), and L ≥ K becomes
  σ((L − K + ½) / τ_c), so a count one step from K sits ½ / τ_c out on
  the sigmoid (τ_c is in member units).
- The staged gate (below) keeps P Boolean, so the defaults get exactly
  zero gradient where hard evidence is present. When the hard scores are
  themselves relaxed, the hard path passes its own Boolean bit, since no
  threshold on a relaxed score separates a relaxed zero from weak genuine
  evidence; hard scores count only where that bit is set. Default weights
  w are learnable, and the hard-ish veto σ((h − θ) / τ) is an option.
- Masks let one batch hold domains of different sizes.

On CPU, every input of the exact circuits' parity dumps (214 ∀/∃
circuits, 375 counting circuits, the connectives, the staged gate and the
keep mask) decodes to the reference answer at τ = 10⁻², 10⁻³ and 10⁻⁴
wherever the bound leaves the decision unambiguous, and stays within that
bound of the exact output wires (`tests/test_wam_circuit_relaxed_logic.py`).

**Recommended encoding: two channels (Belnap's four-valued logic).** Give
each statement two wires, evidence *for* and evidence *against*:

| Value | (for, against) |
|---|---|
| true | (1, 0) |
| false | (0, 1) |
| unknown | (0, 0) |
| contradiction | (1, 1) |

The operations:

- ∧: for = min of the fors, against = max of the againsts.
- ∨: the dual (max of the fors, min of the againsts).
- ¬: swap the two channels.
- ∀ over a domain: min of the fors, max of the againsts.

This gives real open-world unknowns, a representation for Cyc's pro/con
conflicts, and two continuous signals for training to adjust.

**Counting quantifiers.** Enumeration already produces the member list, so
counting is cheap:

- sum the *for* channel to get a count C;
- `thereExistAtLeast(N)` is `boolean(ge(C, N))`, and Cyc's `AtMost` and
  `Exactly` variants are similar;
- "most" and "few" are thresholds on C / N.

Implemented (K3 and two-channel): `at_least(K)`, `at_most(K)`,
`exactly(K)` and `most` (more than half). Three-valued counting needs two
sums, not one: L, the members told true (the *for* channel), and U, the
members not told false (D minus the *against* channel). `at_least(K)` is
true when L ≥ K, false when U < K, and unknown otherwise; `at_most` and
`exactly` follow the same way. In K3, [L, U] is the completion interval
(every way of settling the open members gives a count in it), and the
answer matches a supervaluation over the open members. In two-channel
form L and U are independent evidence bounds: a conflicting member counts
on both sides, so L can exceed U and the result can be *both*.
`at_least(D)` equals ∀ and `at_least(1)` equals ∃ in both encodings. A K
beyond the domain is decided at compile time, so every comparison stays
on the exact FP32 grid.

**Defaults.**

- `typically(C) ∧ ¬exception(x)` becomes a gate.
- A specific fact overriding an inherited one (specificity) becomes a
  `select`.
- Default strengths start as fixed weights that training can adjust.

**Defaults as soft implications under hard ones.** A default can be read as
a soft implication, such as "bird → flies with weight w". On its own a soft
implication only adds evidence, so it can't retract anything: a penguin
would end up with weighted evidence on both channels instead of "doesn't
fly". The rule is therefore that hard knowledge decides first and the soft
implication applies only in its complement, where the hard layer leaves
the statement open.

Hard and default evidence stay on separate wires, so downstream code can
tell a proof from a default even when both read as 1. They are combined
only at the readout:

| Wires | Meaning |
|---|---|
| H_for, H_against | hard evidence: facts and hard implications |
| P = has_hard(H_for, H_against) | Boolean: some hard evidence bears on the conclusion |
| S_for = (1 − P) · w_for · premise_for | positive defaults, gated by P |
| S_against = (1 − P) · w_against · premise_against | negative defaults, gated by P |
| readout | for = max(H_for, S_for), against = max(H_against, S_against) |

- A penguin: "penguins don't fly" is hard evidence, so P = 1, both soft
  wires are 0 and the answer is false, with no conflict.
- An ordinary bird: P = 0, so the default holds with strength w. A bird
  already known to fly gets nothing extra.
- No exception known is not the same as true: without the default the
  statement stays unknown, and with it the soft *for* wire carries w, not
  a proof.
- P is a presence bit, not the evidence value, and it stays Boolean in the
  relaxed mode too. A gate of 1 − H_against with H_against = 0.2 would let
  0.8 · w through, so it would attenuate the default rather than veto it.
- A rule-specific exception gate is separate from P. `exception(x)` blocks
  one default without proving its conclusion false: it sets no *against*
  wire. Negative defaults can still set S_against, and only hard negative
  evidence sets H_against.

Consequences:

1. **Stratified.** The hard layer must not depend on soft conclusions, or
   the two loop. In the circuit, the hard layer is a fixed stage that runs
   before the soft one.
2. **Hard conflicts stay visible.** Two hard rules that disagree still give
   *both*; the soft layer covers only what the hard layer leaves open.
3. **Soft against soft is kept, not hidden.** In the Nixon diamond
   (Quakers are pacifists, Republicans are not), both defaults apply, so
   S_for and S_against are both on. A declared priority, such as
   specificity, can settle it; that is the `select` above. With no
   priority, or on a tie, the result stays a soft conflict, tagged as soft
   so it is not mistaken for a hard *both*. Priority is separate from the
   weights, because in exact mode every weight is 1.
4. **Exact and relaxed modes.** In exact mode the wires are 0/1 integers
   and w = 1, so each soft wire is the gate `(1 − P) · premise`, one
   `reglu`. A fractional w belongs to the relaxed mode used for training,
   where w is a weight to learn, and a default is trained only on rows
   where it can apply.
5. **Hard-ish rules for training.** A rule can be declared nearly hard
   when its veto should give way only in the far tail. Such a rule is a
   separate, learned class, not a hard rule: its veto L is a second gate,
   and defaults are gated by (1 − P) · (1 − L). P stays Boolean, so no
   learned score can reopen a conclusion that hard evidence has decided.
   In training, L is a steep gate on the rule's evidence h, such as
   σ((h − θ)/τ), so gradients reach the rule. A steep sigmoid gives useful
   gradients mostly near θ; whether only the far tail flips the rule
   depends on what h measures and where θ is set. At inference the
   threshold is written out, L = 1 if h > θ and 0 otherwise, since the
   sigmoid stays at ½ at h = θ however small τ gets. It is opt-in, not the
   default for hard rules.

Comparison with probabilistic soft logic and Markov logic networks: both
can express hard constraints, so the difference is not hard against soft.
What is particular here is the staged default rule: any hard evidence on a
conclusion blocks soft additions to it, a hard contradiction stays visible
as *both*, and weights rank defaults only after that gate.

**Contexts gate which hard rules apply.** In a larger system the inputs
arrive as text, read by a tokenizer and one or more transformer layers.
One attention layer can identify the entities a statement is about;
several layers make a proper classifier, which can also say what kind of
context the text is: a factual report, a story, a hypothetical, or a
claim that may be a lie. "Penguins don't fly" is a hard rule in the
real-world context, but a story may have a penguin that flies.

The override is learned at the level of the context, not the rule. Each
context c has its own rule tables, a microtheory in Cyc's sense, and runs
the staged rule above on them, giving (for^c, against^c). The classifier
gives context weights π = softmax(logits / τ). Each context keeps its own
two channels and its weight; they are not merged into one answer.

This is close to a mixture of experts, but at a lower level: the gate acts
on individual rule rows rather than on whole networks, so it works like a
switched activation. The selected context switches which rule rows are
active. During training, the context weight multiplies only the completed
readout of each context, never the evidence inside it, so a hard fact
stays 1 within its context.

- **Within a context nothing changes.** Hard rules stay hard, the presence
  bit P stays Boolean, and no learned score reopens a hard decision. In a
  story context the real-world rule does not apply, so the flying penguin
  needs no override.
- **Mix for training, pick for inference.** The weighted sum
  Σ_c π_c · (for^c, against^c) is a differentiable readout for the
  training loss only; it is never fed back into the logic as evidence. A
  blend of (½, ½) could be an even split between a true and a false
  context, or between a context with a hard contradiction and one with no
  evidence, and the logic can't tell those apart. At inference, pick the
  top context when its margin clears a threshold; otherwise report the
  answer per context. The margin is set separately and calibrated on
  held-out context labels. Temperature changes how concentrated the
  weights are, not which context wins at fixed logits.
- **The classifier suggests scope, not truth.** It says which context a
  statement belongs to; it does not decide whether a claim is true.
- **Saying isn't believing.** "X says P" is recorded as `said(X, P)` with
  its provenance, and P goes into a reported-claim context attributed to
  X, not into X's belief context unless there is evidence of belief. A
  false report can be an honest mistake, as with a sincerely mistaken
  witness. Calling it a lie needs separate evidence that X believed
  otherwise or meant to mislead.
- **Resolve inheritance before the hard layer.** A story usually keeps
  ordinary physics except where it says otherwise, so a context's table is
  its parent's with overrides, a `select` by specificity. The override
  must be declared, putting the parent rule out of scope, before the hard
  layer runs. Adding the child fact after inheriting the hard rule would
  give *both*, not a clean fictional exception. *Both* stays reserved for
  hard evidence that really conflicts within one effective context.
- **Hard-ish rules still have a place** inside a context, for real-world
  rules with rare exceptions; the learned veto L above is unchanged.
- **Circuit form.** In exact mode the context is an integer id, and the
  rule tables are stacked so that member i of context c is read with
  `index_read(T, c·N + i)`. Every context is computed during training. At
  inference, when the top context's margin clears the threshold, only that
  one is needed, which is top-1 routing at the level of rules; otherwise
  every context is run and reported. PyroLogi already has contexts and microtheories, so its
  examples can serve as fixtures.

Implemented (exact mode, `wam_circuit_contexts.pl`): a conclusion has N
rule rows, each four bits (hard for/against, soft for/against), stacked
for C contexts. Per context the rows are ORed on each channel (pooled
evidence, Belnap's knowledge join) and run through the staged gate, so
two hard rows that disagree give *both*. Three forms: every context with
constant indices (the report, and what training reads); one context
routed by an integer id wire, reading row i at `ctx·N + i`, where an id
out of range is `incomplete` and its rows are read at a masked, safe id;
and the inference pick, which takes context c when its integer score
beats every other by at least a margin θ ≥ 1 (a tie never picks). The
fused pick-and-route circuit still reads context 0 when nothing is
picked and masks that answer; the runner then runs the per-context
report. Inheritance is resolved when the tables are
built: a child's rule replaces the parent's by id, and `off(Id)` puts a
parent rule out of scope. The softmax training readout is not lowered
here; it belongs to the relaxed mode.

The two examples to keep side by side are the flying penguin (a story
context, picked by the classifier) and a sincerely mistaken witness (a
reported claim that is false but not a lie). They show that picking a
context and judging a claim are different operations.

A third example puts a trained classifier in front: word senses as
contexts ([`examples/wam_circuit_word_senses`](../../examples/wam_circuit_word_senses/README.md)).
"normal" is a context per field (geometry, statistics, everyday use), a
frozen encoder of the surrounding words feeds a linear classifier trained
only through the softmax readout (`relaxed_logic.context_mix`), and
inference runs the exact pick and route. **What the gate passes** is a
sense id: the rules stay exact and the sense is kept. A single Boolean
loses which sense was meant (one Boolean per context is the id in unary),
and an embedding passed into the logic needs a dot product and a
threshold to become a bit, which is then derived from a classifier rather
than stated as a rule. A chain of id lookups (field to sense, sense to
rule rows) carries validity separately from the id: each read is guarded
and the answer is masked by the conjunction, since an out-of-range first
read returns 0, which is a valid id for the next.

A fourth puts the grammar in the context's place: grammar as soft
context for filling in a missing word
([`examples/wam_circuit_grammar_register`](../../examples/wam_circuit_grammar_register/README.md)).
The parse state left of the blank picks the rule rows the way the field
did, the toy grammar answers `fits(State, Class)` with soft rules (the
default layer, with a learned weight per register and row) and a hard
false only where a word is truly forbidden, and a register (formal, or
casual inheriting formal with four overrides) is a context over the
grammar, picked from the words of the text, never from who wrote it. They nest: the register picks
the grammar row, the parse state picks the word's role, and role and
register pick its sense, one guarded read each. The register needs its
own training signal to be picked when contexts differ in only a few
rows: with the fill loss alone the margin picks it far less often.

**Bounded vs unbounded domains.** Domains can be classified as bounded or
unbounded and as discrete or fuzzy. In circuit terms:

- a bounded domain becomes one wide reduction within a single tick;
- an unbounded domain becomes a running accumulator in `state` cells,
  carried across ticks;
- whether the domain is discrete or fuzzy decides between an exact and a
  soft reduction.

**Generic proofs stay on the exact side.** λProlog's `pi x\ G` proves G for
a fresh constant instead of enumerating values. These proofs stay in the
exact WAM loop and are not made learnable, for four reasons:

1. **It is a search, not a calculation.** A bounded reduction has a fixed
   cost. A proof has an unbounded number of steps.
2. **It manipulates terms.** Rewriting variable-size terms means writes to
   computed addresses, which are the expensive part of the circuit.
3. **There is little gradient.** A proof succeeds or fails at the end of a
   long chain of discrete choices, so smoothing it gives an almost flat
   signal.
4. **A proof is valuable because it is exact.** It is the certificate from
   A5. Running it inside weights that training can change would stop it
   being a proof.

A multi-tick WAM in the circuit *can* run such proofs, since λProlog
compiles to a WAM-like machine (Teyjus). "Exact side" means kept out of
training, not kept out of the circuit. Learning helps here as search
guidance (Experiment 1).

**Comparison.**

| Approach | ∀ means | Domain | Unknown / defaults | Circuit fit |
|---|---|---|---|---|
| PyroLogi `forall_kb` | min over listed members, K3 | finite, named | `nothing`; `typically`/`exception` | exact min/max trees |
| Prolog `forall/2` | no counterexample can be found | finite, closed world | none | good, but two-valued |
| Cyc | typed rules, rule macros, counting quantifiers | open | defaults, exceptions, pro/con arguments | macros compile to clauses |
| λProlog `pi`/`sigma` | proof for a fresh constant | infinite is fine | none | exact WAM loop only |
| HiLog | higher-order syntax, first-order semantics | any | none | compiles to ordinary WAM code |
| Description logic (OWL) | ∀R.C, ∃R.C restrictions | open world | open world, no defaults | medium |
| Fuzzy (Gödel / product / Łukasiewicz) | min or product over [0, 1] | finite | degrees of truth | exact; existing DSL |
| Generalized quantifiers / OWA | function of the true proportion | finite | graded | count-based |
| Logic Tensor Networks | smooth (p-mean) aggregation | sampled | degrees of truth | natively differentiable |
| ProbLog | ∃ as noisy-or over proofs | finite | probabilities | good |

**Choice: PyroLogi's approach as the baseline.** Domain-restricted,
enumerated quantifiers in K3 are enough for the bounded core and lower
exactly. The alternatives are not replacements. Each contributes one
specific thing:

- **Over plain Prolog `forall/2`, PyroLogi already adds:**
  - three values instead of negation as failure, so "can't prove" is not
    automatically "false";
  - quantifiers restricted to a named domain, which is how Cyc rules are
    usually written;
  - defaults with exceptions and specificity overrides.
- **What to borrow from Cyc:**
  - **Rule macros**, expanded to clauses with Skolem witnesses. Enumeration
    cannot produce a witness that is not already in the knowledge base.
  - **Counting quantifiers.** These are cheap on top of PyroLogi's member
    lists.
  - **Explicit negation and pro/con arguments.** These map onto the
    two-channel encoding.
- **Open-world reasoning in PyroLogi (updated Dec 2026).** PyroLogi's
  `maybe/2` is now open-world. A goal is `just(true)` when it is provable,
  `just(false)` only when a `known_false/1` fact or rule proves it false,
  `nothing` when neither holds, and a conflict when both do. That is the
  two-channel encoding: provable is the *for* channel and `known_false` is
  the *against* channel. Its `forall_kb`/`exists_kb` still evaluate the
  body with the older closed-world evaluator, which reads a failed `call`
  as false. Inside those quantifiers, *unknown* still comes only from an
  undefined 0-arity atom, not from the knowledge base lacking a fact.
  In the open-world reading, unknown means neither side is proven, and a
  statement is false only when a negative fact proves it, as in Cyc's
  negated assertions and description logic's open-world reading. The
  *against* channel is where those negative facts go.
- **What to borrow from λProlog: generic proofs.** Use them for statements
  over unbounded or unseen members, on the exact side as discussed above.
  PyroLogi can approximate this without enumeration:
  1. substitute a fresh symbol for the quantified variable;
  2. evaluate the body symbolically, keeping undecided facts as symbols
     (its `symbolic_evaluate_kb`);
  3. simplify the residual; if it becomes `true`, the ∀ holds for every
     member;
  4. otherwise, fall back to enumeration.

  This is sound as far as the rewrite rules are sound, but it won't find
  every proof.
- **What to borrow from HiLog: a cleaner basis for predicates passed as
  data.** PyroLogi's `presumed` builds the category-level goal with `=..`.
  HiLog gives that pattern a principled higher-order syntax that still
  compiles to ordinary WAM code.
- **What to borrow from fuzzy logic, generalized quantifiers, OWA, Logic
  Tensor Networks and ProbLog: the training-time relaxations.**
  - Smooth min and max, or p-means, for ∀ and ∃.
  - Proportion-based quantifiers ("most", "few").
  - Noisy-or over proofs.

  These are used during training. At inference, the exact K3/Belnap
  versions are restored.
- **Description logic.** Mainly useful as an interchange format: OpenCyc
  and YAGO are distributed as OWL/RDF. It is not proposed as the reasoning
  core.

## A8. Chunked execution: proofs as sequences of partial computations

**The problem.** Looped transformers typically run 3–5 iterations, but a
proof can need thousands of WAM steps.

**The answer.** The WAM state (registers, heap, stack, trail and choice
points) is a continuation. If you stop after k steps and resume, the result
is identical to running straight through. A proof is therefore a sequence of
fixed-size chunks, and termination is the chunk in which it finishes.

**Two loops.**

- **Inner loop.** One pass of the circuit runs k steps (for example 5) of
  the transition. It is fixed-depth and differentiable.
- **Outer loop.** The state is checkpointed between passes and fed back in.
  The JSON-diff memory stream (Theory item 4) is a natural checkpoint
  format.

These two loops are the vector/text feedback split of Theory item 5: vector
feedback inside a chunk, checkpointed state between chunks.

**Consequences.**

- **`incomplete` (A4) becomes `suspended`.** It no longer means an error. It
  means "not finished; here is the continuation".
- **K3 is the logic of partial computation.** Kleene introduced strong
  three-valued logic for partial recursive functions, where "undefined"
  means "has not terminated".
  - A suspended proof has the value *unknown*.
  - Later chunks can only move that value to true or false, never back, so
    the value is monotone.
  - Results can be read after any chunk, which gives anytime answers.
- **Interleaving.** Resumable states let several alternatives share the
  budget, each getting a chunk in turn. This is breadth over choice points,
  like SWI-Prolog engines or coroutines.
- **Short training.** Gradients flow only within a chunk, and the
  checkpointed state is detached between chunks (truncated backpropagation
  through time).
- **Halting.** Start with a fixed chunk budget per query. Learned halting
  (Adaptive Computation Time, PonderNet) comes later.

## A9. Snap, then teach: the WAM as teacher

**Snapping.** After each chunk, the state is decoded or sampled back to
discrete tokens: tags, integer addresses, truth values and counters. Within
a chunk the network may be soft. Across chunks it is forced back onto valid
WAM states, so the run never drifts away from a real computation. Snapping
acts as error correction.

**Teacher.** The real WAM can resume from any valid state, so:

- **Per-chunk targets.** Each chunk is trained to match the state the WAM
  reaches from the same starting state. This is ordinary supervised learning
  with cross-entropy on the state tokens. The chunk boundary detaches the
  gradient, so nothing has to flow back through the sampler, and no
  straight-through or Gumbel tricks are needed there.
- **DAgger, not only teacher forcing.** If training always starts chunks
  from the teacher's states, the student never practices recovering from its
  own errors, and at inference those errors build up chunk after chunk.
  Instead, roll out the student, snap its state, and ask the WAM what the
  correct continuation is from *that* state. Aggregate those examples into
  training. Most teachers can't answer from arbitrary states; a WAM can.
- **Invalid states.** A snapped state that does not decode to a valid WAM
  state is penalized and resampled. That is itself a training signal.
- **Compare up to equivalence.** Many WAM states mean the same thing:
  renamed variables, a different heap layout, leftover garbage cells.
  Compare canonical forms of what matters:
  - the dereferenced bindings of the query variables;
  - the remaining goals;
  - the choice points (the alternatives still to try);
  - the trail (the bindings that backtracking must undo, matching A10's
    continuation check).

  Raw heap contents are the wrong thing to compare.

**Relaxing the anchor.** The teacher holds the student to the WAM's
*meaning*, not to its exact route. The anchor can be relaxed in stages:

1. match every step;
2. match only chunk boundaries;
3. match only every m-th chunk (macro-steps);
4. match only the final answer, still checked by the WAM.

Each stage gives the network more freedom while keeping a teacher that can
check it. This is how "drift away from the WAM" (Theory item 1) stays
measurable.

## A10. Two clocks: effective steps and loop iterations

Once macro-steps exist, there are two notions of iteration:

- **`t_eff`, effective steps:** how many WAM steps the current state is
  equivalent to. SWI-Prolog already counts something similar, inferences,
  and limits them with `call_with_inference_limit/3`.
- **`t_loop`, loop iterations:** how many times the circuit has actually
  been run.

The **compression** achieved by macro-steps is `t_eff / t_loop`. Measure
wall-clock **speed** separately, including the overhead of snapping and replay
verification.

**Inputs.**

- `t_eff` tells the network where it is in the computation, like the
  timestep input in diffusion models. It also selects the teacher's target.
- `t_loop` tells the network how much of the budget is used. Near the end it
  can favor finishing, or reporting "unknown so far", over exploring.
- Each clock has a budget: an effective-step budget (the WAM's logical
  resource limit) and a loop budget (the compute limit). Exhausting either
  gives the `suspended` / unknown result from A8.

**Output: the claimed advance `Δ_eff`.** Each chunk reports how many WAM
steps it believes it covered. The teacher checks that
`WAM(state, Δ_eff) ≡ next_state` (equivalence as in A9). The counter then
updates as `t_eff ← t_eff + Δ_eff`, and it is snapped along with the rest of
the state.

**Two training modes.**

- **Requested advance (input):** "advance exactly Δ WAM steps". This trains
  specific compression levels in a controlled way, starting at Δ = 1 and
  raising it.
- **Claimed advance (output):** "advance as far as you reliably can, and say
  how far". This is the inference mode. Overclaiming is caught by the
  teacher, and underclaiming wastes loops, so both carry a training signal.

**Changed search order and continuation replay.** Snapping produces a
syntactically valid WAM state, not a proof: a valid snapped state can still
invent a binding or drop a pending alternative. With learned search guidance,
the student's states may not lie on the WAM's default path, so "equivalent to
step t" is undefined. In that case `t_eff` counts resolution steps actually
performed (inferences), and the teacher check replays the proposed legal
choices (trace) from the last verified checkpoint (A5) to verify the full
resumable **continuation**—bindings, remaining goals, pending choice points,
and trail entries (what backtracking would undo)—not just a proof of one
answer.

**Encoding.** Both counters are exact integers on the FP32 integer grid,
like the other registers. The network also gets a smooth encoding of each
(sinusoidal features), so it can generalize to counts it has not seen.

**Chunk interface.**

```
inputs:  state, t_eff, t_loop, budget_eff, budget_loop, [requested Δ]
outputs: next_state, Δ_eff (claimed), [choice_trace], status ∈ {done, failed, suspended}
check:   same-path macro-step:  WAM(state, Δ_eff) ≡ next_state
         changed search order:  replay(last_verified_state, choice_trace) ≡ next_state
                                (verifying full continuation: bindings, goals, choice points, trail)
```

## A11. Additional milestones

These slot into the milestone list above; the original milestones stay as
they are. Recommended first-experiment order: (1) exact `deref` parity with
centered-bin `index_read` and invalid-address checks, (2) temperature sweep on
one gate and a short chunk against the frozen-WAM noise baseline, (3) learned
search with continuation replay—before mixing in query generation or
quantifiers.

- **After 2:** status flags (A4), with parity on the four-instruction
  fragment including correct `incomplete` reporting and out-of-range
  addresses.
- **After 3:** chunked execution with exact state carry (A8). Show parity
  for several chunk sizes, k ∈ {1, 5, 20}.
- **Before 4:** the one-gate describing-function test against
  straight-through (A3).
- **With 4:** the WAM-teacher harness. It needs a state canonicalizer for
  equivalence, DAgger rollouts and invalid-state handling (A9).
- **With 4:** the two-clock interface and the requested-Δ curriculum (A10).
- **New (done):** lower K3 and two-channel quantifiers as min/max trees (A7).
  Check parity against PyroLogi's `forall_kb`/`exists_kb` on small domains.
  See [Quantifier parity with PyroLogi](#quantifier-parity-with-pyrologi).
- **Before 5:** query generation on WordNet / ProofWriter, run Experiment 1,
  then Experiment 2 (A1, A6). Qwen, JSON diffs and masking come after that.

## A12. Additional open questions

- **State canonicalization.** What canonical form is cheap enough to compute
  for every chunk?
- **Snapping.** How often does snapping correct an error, and how often does
  it turn a near-miss into a wrong but valid state?
- **Defining `t_eff`.** What is the right definition when the search order
  differs from the WAM's?
- **Chunk size and budgets.** How should k and the budget policy be chosen?
  Should halting be learned?
- **Truth values for training.** Which works best: K3, the Belnap two-channel
  encoding, or the product t-norm?
- **Skolem witnesses.** How should witnesses from Cyc rule macros be
  allocated in a fixed-size heap?
- **Microtheories.** How should Cyc microtheories be represented: as an
  extra argument, or as separate tables? Proposed in A7 (contexts gate
  which hard rules apply): stacked tables indexed by an integer context
  id, which is the extra argument and the separate tables at once, with
  a learned classifier suggesting the context. Open: how many contexts,
  how overrides are declared, and how the inference margin is
  calibrated.

## A13. Numeric backends

The Circuit IR is meant to be emitted to several array libraries. This
section records which ones, in what order, and the decisions made about
TensorFlow.

**One shared lowering.** All backends start from one shared lowering of
the Circuit IR to array code. That lowering has explicit operations for
table updates and bounds checks, instead of assuming the libraries are
interchangeable behind a common array API. They differ exactly where the
circuit is delicate:

- **Table updates.** NumPy and PyTorch update arrays in place. JAX updates
  them functionally (`x.at[i].set(v)` returns a new array). TensorFlow uses
  `tf.tensor_scatter_nd_update`.
- **Out-of-range indices.** Libraries clamp, wrap, return a fill value or
  raise. A4 requires an explicit `incomplete` instead, so bounds checks
  must be operations of the lowering, not left to the library.

**Exact-mode contract (shared with A4).** Exact NumPy (and the Prolog
reference) enforce the ±2^24 integer contract on every wire, index, term
product, ReGLU product, and LTR affine partial. Checks run in exact
integer arithmetic before float32 rounding, so Case B (`2^24 + 1`) is
rejected rather than silently rounded. Fractional `index_read` is out of
scope for exact parity (smoothed mode / A3). Boolean comparisons and grid
checks also require exact-int operands so Prolog and NumPy cannot diverge
on relational ops.

**Gradients.** Automatic differentiation (`jax.grad`, PyTorch autograd)
does not make a hard comparison or an integer table read differentiable on
its own: the gradient is zero or undefined there. The smoothed operations
of A3 supply the gradients; the backend only differentiates them.

**Order.**

1. **NumPy:** exact parity with the Prolog reference evaluator under the
   exact-mode contract above.
2. **JAX:** one smoothed gate and the temperature sweep (A3, A11).
   `jax.vmap` runs a sweep over σ values and problems in one call, and
   `jax.jit` compiles it.
3. **Later:** PyTorch, ONNX, and the Handwired (JavaScript) emitter.

**Why TensorFlow was considered.** Of these backends, the Circuit IR is
structurally closest to TensorFlow's static graphs (see "Relation to
TensorFlow/XLA" above):

| Circuit IR | TensorFlow |
|---|---|
| `affine` | `tf.add` / `tf.multiply` (or `tf.tensordot`) |
| `reglu` | `tf.nn.relu(g) * v` |
| `boolean` | comparison + `tf.where` / `tf.cast` |
| `index_read` | `tf.gather` |
| `table_write` | `tf.tensor_scatter_nd_update` |
| `param(..., frozen \| learnable)` | `tf.Variable(..., trainable=False \| True)` |

JAX shares most of that closeness. JAX traces a function into a static
graph (a jaxpr) and compiles it with XLA, the same compiler TensorFlow
uses, and its `.at[].set` is the same scatter update. So the resemblance
points to the XLA family as a whole. Within that family, JAX goes first
because of `vmap` and `grad` and its smaller API.

**Decisions on TensorFlow.**

- **No TensorFlow via ONNX.** The usual ONNX-to-TensorFlow converter,
  onnx-tf, is unmaintained.
- **Do not fork onnx-tf.** Maintaining a converter for another project
  would cost far more than this project would use it for.
- **No promise of a direct TensorFlow emitter.** If one is needed, there
  are two routes, both smaller than a fork:
  1. **A direct emitter from the shared lowering.** This is mostly the
     operation mapping in the table above, similar in size to the NumPy or
     JAX emitter.
  2. **Conversion from the JAX emitter** with JAX's own export to
     TensorFlow (`jax2tf`). Check its maintenance status at the time,
     before relying on it.

  Revisit only when there is a concrete need, such as deployment to a
  TensorFlow-only system (for example TensorFlow Lite on a device), or a
  TensorFlow-based library the experiments must use.

## A14. Number representation

Exact mode keeps every number as one FP32 scalar on the integer grid; that
stays the default and the reference. For smoothed, learned and
low-precision modes, numbers can instead be encoded as phases (cos/sin
pairs), in one of two layouts chosen per value class by the compiler:

- **coprime residue phases** (x mod each modulus; every pair cleaned up
  independently; a check modulus detects one bad residue): proposed as the
  first default to test for internal values such as addresses and `P`;
- **digit phases** (periods that are powers of the base, read like clock
  hands, slower hands' cleanup conditioned on the decoded lower digits):
  proposed for text-facing values, readable as text with one lookup per
  digit.

Increment is a rotation (one `affine`) in both layouts. Bounded values
trap on overflow rather than wrap. Sizes come from the declared range and
a measured number of levels L that one phase pair can distinguish.

Details, alternatives considered, and the evaluation plan:
[WAM_CIRCUIT_NUMBERS_PROPOSAL.md](WAM_CIRCUIT_NUMBERS_PROPOSAL.md).

## A15. Composable multi-step execution (guarded bundles, fusion, and learned shortcuts)

Single-step execution (`S_t -> S_{t+1}`) limits both compiled circuits and
looped neural models to one WAM reference tick per pass. Because exact WAM
transitions are data-dependent through `index_read`, multi-step composition
splits into two stages:

- **Stage 1 (Compiler stage, exact):** start with one fixed-width guarded
  `k`-slot window (`k = 2` first) shared by static and dynamic code, using
  static upper bounds `bundle_len[P]` where available, opcode-specific guards,
  reference-machine tick budgets (including pending PDL ticks and exact `P`
  rules), and clean 1-step exact fallback before committing. Deeper static
  basic-block fusion is benchmark-gated on Slice 1 results.
- **Stage 2 (Trainer stage, learned):** start with exact-guarded learned
  block/schedule proposals before full-state shortcut jumps
  (`f_theta(S, Delta_t)`, with verification/fallback latency measured and A10
  continuation replay when search order changes); test Parallel Newton / DEER
  (`O(log L)` scan per refinement) last on small smoothed states with
  structured Jacobians.

Both the compiler and trainer select the strategy explicitly per program or
training phase, preserving exact full-state parity with `ref_wam_step/3` on
all Stage 1 bundles. Details and references:
[WAM_CIRCUIT_COMPOSITION_PROPOSAL.md](WAM_CIRCUIT_COMPOSITION_PROPOSAL.md).

## References (addendum)

- chenglou/handwired, [`docs/execution-model.md`](https://github.com/chenglou/handwired/blob/main/docs/execution-model.md) (index reads).
- M. Bošnjak, T. Rocktäschel, J. Naradowsky, S. Riedel, "Programming with a Differentiable Forth Interpreter", ICML 2017, PMLR 70:547–556 ([PMLR](https://proceedings.mlr.press/v70/bosnjak17a.html)).
- R. Evans, E. Grefenstette, "Learning Explanatory Rules from Noisy Data" (∂ILP), *Journal of Artificial Intelligence Research* 61:1–64, 2018 ([JAIR](https://jair.org/index.php/jair/article/view/11172)).
- A. Graves, G. Wayne, I. Danihelka, "Neural Turing Machines", arXiv:1410.5401, 2014 ([arXiv](https://arxiv.org/abs/1410.5401)).
- S. Ross, G. J. Gordon, J. A. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (DAgger), AISTATS 2011, PMLR 15:627–635 ([PMLR](https://proceedings.mlr.press/v15/ross11a.html)).
- A. Graves, "Adaptive Computation Time for Recurrent Neural Networks", arXiv:1603.08983, 2016 ([arXiv](https://arxiv.org/abs/1603.08983)); A. Banino, J. Balaguer, C. Blundell, "PonderNet: Learning to Ponder", ICML 2021 AutoML Workshop / arXiv:2107.05407 ([arXiv](https://arxiv.org/abs/2107.05407)).
- S. C. Kleene, *Introduction to Metamathematics*, North-Holland, 1952 (§64, strong three-valued logic).
- N. D. Belnap, "A Useful Four-Valued Logic", in J. M. Dunn & G. Epstein (eds.), *Modern Uses of Multiple-Valued Logic*, D. Reidel, 1977, pp. 8–37 ([Springer](https://link.springer.com/chapter/10.1007/978-94-010-1161-7_2)).
- S. Badreddine, A. d'Avila Garcez, L. Serafini, M. Spranger, "Logic Tensor Networks", *Artificial Intelligence* 303:103649, 2022 ([ACM/DOI](https://dl.acm.org/doi/abs/10.1016/j.artint.2021.103649)).
- D. Miller, G. Nadathur, *Programming with Higher-Order Logic*, Cambridge University Press, 2012 (λProlog; Teyjus) ([CUP](https://www.cambridge.org/core/books/programming-with-higher-order-logic/90460BBDEF7ADE2B2B738DD05A39ECC5)).
- W. Chen, M. Kifer, D. S. Warren, "HiLog: A Foundation for Higher-Order Logic Programming", *Journal of Logic Programming* 15(3):187–230, 1993 ([DBLP](https://dblp.org/rec/journals/jlp/ChenKW93.html)).
- R. R. Yager, "On Ordered Weighted Averaging Aggregation Operators in Multicriteria Decisionmaking", *IEEE Transactions on Systems, Man, and Cybernetics* 18(1):183–190, 1988 ([IEEE](https://ieeexplore.ieee.org/document/87068/)); L. A. Zadeh, "A Computational Approach to Fuzzy Quantifiers in Natural Languages", *Computers & Mathematics with Applications* 9(1):149–184, 1983 ([OpenAlex](https://openalex.org/works/W1980080444)).
- Y. Futamura, "Partial Evaluation of Computation Process—An Approach to a Compiler-Compiler", *Systems, Computers, Controls* 2(5):45–50, 1971 (reprinted in *Higher-Order and Symbolic Computation* 12:381–391, 1999).
- Datasets:
  - ProofWriter: O. Tafjord, B. Dalvi, P. Clark, Findings of ACL-IJCNLP 2021, pp. 3621–3634 ([ACL Anthology](https://aclanthology.org/2021.findings-acl.317/)).
  - CLUTRR: K. Sinha, S. Sodhani, J. Dong, J. Pineau, W. L. Hamilton, EMNLP-IJCNLP 2019, pp. 4505–4514 ([DBLP](https://dblp.org/rec/conf/emnlp/SinhaSDPH19.html)).
  - KQA Pro: S. Cao et al., ACL 2022, pp. 6101–6119 ([ACL Anthology](https://aclanthology.org/2022.acl-long.422/)).
  - LC-QuAD 2.0: M. Dubey, D. Banerjee, A. Abdelkawi, J. Lehmann, ISWC 2019, LNCS 11779, pp. 69–78 ([Springer](https://link.springer.com/chapter/10.1007/978-3-030-30796-7_5)).
  - WordNet Prolog distribution: Princeton WordNet `prologdb(5WN)` ([Princeton](https://wordnet.princeton.edu/documentation/prologdb5wn)).

---

# Implementation status

> **Current status and feature checklist:** see [docs/WAM_CIRCUIT_STATUS.md](../WAM_CIRCUIT_STATUS.md), which tracks all merged milestones (including M2b, M2c, NumPy step parity, and the rotating-counter benchmark), WAM instruction coverage, and the progress flow diagram. The notes below record the initial M1–M2a snapshot.

- **Target name:** `wam_circuit` (registry family `circuit`), following the
  `wam_<output>` convention of the other WAM targets. "Circuit IR" remains
  the name of the IR; its predicates keep the `cir_` prefix. "CIR" is not
  used as a target name because LLVM's ClangIR already uses it.
- **Milestone 1 (done):** `src/unifyweaver/targets/wam_circuit_ir.pl`.
  Circuit IR declarations, macro expansion, exact reference evaluator with
  sticky `ok`/`fail`/`incomplete` status (A4), the ±2^24 exact-mode
  integer contract (A4/A13; non-integer `index_read` and out-of-range
  affine partials raise), lowerings for `deref`, `put_variable`,
  `get_constant` and `unify_value`, and a reference WAM for parity.
  A3 `floor(i+0.5)` remains as the smoothed-mode index helper. Tests:
  `tests/test_wam_circuit_ir.pl`.
- **Registration (done):** `src/unifyweaver/targets/wam_circuit_target.pl`.
  Takes the WAM compiler's items for a predicate and lowers the supported
  instructions through the Circuit IR; `wam_circuit_run/4` runs the result
  on a query with the exact evaluator (a variable repeated in the query
  shares one heap cell). `compile_to_target(wam_circuit, ...)` loads the
  target module itself. Tests, including answer parity with Prolog itself:
  `tests/test_wam_circuit_target.pl`.
- **Milestone 2a (done):** step circuit with code tables (`code_op` /
  `code_a1` / `code_a2`), `P` and `done` wires, and Active-gated opcode
  branches for `get_constant`, `get_variable`, `get_value`, `put_variable`,
  `unify_value`, and `proceed`. Inactive branches mask every read address
  with `select(Active_k, Index, 0)` so `index_read`'s OOR→incomplete
  cannot fire on a foreign operand. The target defaults to step mode
  (option `circuit_mode(straight_line)` keeps M1); answer read-back
  preserves heap aliasing (`X == Y`). Tests: `tests/test_wam_circuit_step.pl`.
- **Next: milestone 2b+.** Control flow (`call`/`execute`/`allocate`),
  compound terms (replacing the current `incomplete` for structure
  comparison), the trail and choice points. Then join the cross-target
  conformance harness (`tests/test_wam_cross_target_conformance.pl`).
- **Quantifiers (A7, done):** `src/unifyweaver/targets/wam_circuit_quantifiers.pl`
  lowers ∀ and ∃ over a bounded table into balanced min/max trees, in
  both K3 and the two-channel encoding; the body (¬, ∧, ∨, →) is
  evaluated per member first. Tests: `tests/test_wam_circuit_quantifiers.pl`.
  The same circuits match the Prolog evaluator exactly on NumPy and
  whole-circuit `jax.jit` for every dumped input, and on JAX eager for a
  subset (CPU): `tests/test_wam_circuit_quantifier_parity.py`.
  See [Quantifier parity with PyroLogi](#quantifier-parity-with-pyrologi).
  Counting quantifiers (`at_least`, `at_most`, `exactly`, `most`) sum the
  same per-member wires with balanced add trees and compare the sums with
  boolean ops; Prolog tests in the same file, backend parity in
  `tests/test_wam_circuit_counting_parity.py`.
- **Gates (A7 staged defaults, three-valued gating).**
  `src/unifyweaver/targets/wam_circuit_gates.pl` lowers the two-channel
  Kleene and/or/not as `boolean` ops on bits, the staged hard-then-soft
  gate of A7 (P = H_for ∨ H_against; S_for and S_against are
  `reglu((1 − P), soft)`; readout by `or`), its show bit, the keep mask
  that prunes only on *against only*, and hard/soft conflict flags. Over a
  table of N candidates it writes each keep bit, gates each score with
  `reglu(Out, Keep, Score)` and sums kept, shown and conflict counts with
  balanced add trees; rank on the keep bit first, since a pruned score is 0.
  Soft verdicts arrive as precomputed bits (calibration runs outside the
  circuit). Tests, exact evaluator on CPU, including agreement with the
  two-member A7 quantifier trees: `tests/test_wam_circuit_gates.pl`; NumPy,
  JAX eager and whole-circuit JIT parity: `tests/test_wam_circuit_gates_parity.py`.
  The verdict semantics are PyroLogi's; no PyroLogi code is used here.
- **Context gating (A7, contexts gate which hard rules apply).**
  `src/unifyweaver/targets/wam_circuit_contexts.pl` stacks each context's
  rule rows into tables of C·N entries and lowers the per-context report
  (OR trees over the rows, then the staged gate), the route by a context-id
  wire (`index_read` at `ctx·N + i`, guarded so an out-of-range id is
  `incomplete`), the margin pick over integer context scores and the
  pick-then-route inference circuit. `cir_context_tables/2` resolves
  inheritance (child rules replace parent rules by id; `off(Id)` removes
  one) before the hard layer. Fixtures: the flying penguin and the
  mistaken witness. Tests, exact evaluator on CPU:
  `tests/test_wam_circuit_contexts.pl`; NumPy, JAX eager and whole-circuit
  JIT parity: `tests/test_wam_circuit_contexts_parity.py`.
- **Table gate (calibrated counts to soft verdicts).**
  `src/unifyweaver/targets/wam_circuit_count_gate.pl` turns held-out counts
  `hits(K, N)` into the soft for/against bits of the staged gate: two
  integer thresholds per N, generated by exact integer arithmetic, two
  `index_read`s and two comparisons. Malformed counts set a `bad` wire,
  counts above the table's cap are `incomplete`, and neither gives a
  verdict. Step 1 of
  [WAM_CIRCUIT_EXP_LOG_PROPOSAL.md](WAM_CIRCUIT_EXP_LOG_PROPOSAL.md).
  Tests: `tests/test_wam_circuit_count_gate.pl`; NumPy, JAX and
  PTX-simulator parity: `tests/test_wam_circuit_count_gate_parity.py`.
- **Real circuits (exp, log and functions of them).**
  `src/unifyweaver/targets/wam_circuit_real.pl` defines a separate circuit
  term with float32 wires for relaxed and soft computations, with an
  `eval_error` status and error limits fixed before testing. Exact circuits
  don't change. Design and measured errors: section 2.6 of
  [WAM_CIRCUIT_EXP_LOG_PROPOSAL.md](WAM_CIRCUIT_EXP_LOG_PROPOSAL.md).
  Tests: `tests/test_wam_circuit_real.pl`; NumPy and JAX parity:
  `tests/test_wam_circuit_real_parity.py`.
- **Number representation.** Proposed, not implemented: digit-phase codes
  with a compiler-selected number of components per digit (A14,
  [WAM_CIRCUIT_NUMBERS_PROPOSAL.md](WAM_CIRCUIT_NUMBERS_PROPOSAL.md)).
- **Encoder.** The text encoder (Theory item 3) runs inside the loop, once
  per outer iteration, so its embeddings cannot be cached at run time. The
  plan is ModernBERT-base with added layers distilled from
  Qwen2.5-Coder-0.5B, in JAX: see
  [WAM_CIRCUIT_ENCODER_PROPOSAL.md](WAM_CIRCUIT_ENCODER_PROPOSAL.md).
- **In parallel: numeric backends.** NumPy first (exact parity under the
  A4/A13 contract), then JAX (one smoothed gate and the temperature
  sweep); PyTorch, ONNX and Handwired later. Decisions about TensorFlow,
  including not forking onnx-tf and not promising a direct TensorFlow
  emitter, are in A13.
  - **NumPy slice (exact parity):** JSON export of decls/state/prepared
    ops via `wam_circuit_json.pl` / `cir_compile_ops/3`; Python package
    `src/unifyweaver/targets/wam_circuit_py/` with a shared backend
    interface and float32 NumPy evaluator that enforces the exact-mode
    contract in integer arithmetic before float32 casts; M1 + seed-4411
    randomized parity plus native Case A/B contract tests in
    `tests/test_wam_circuit_numpy_parity.py` (wired into the Circuit IR
    CI step). Out of scope here: JAX, smoothing, training.

## Quantifier parity with PyroLogi

Checked Dec 19, 2026 against PyroLogi `main` (`db58bab`), with SWI-Prolog
9.0.4. PyroLogi is private, so the comparison harness lives outside this
repository; the tests here state expected answers directly.

- **The circuit itself.** K3 and two-channel trees agree with a reference
  Kleene/Belnap fold on every input tried: domains of 0 to 3 members over
  seven bodies (0 to 6 members for a single atom), and conflicts (Belnap
  *both*) on 0 to 2 members. On K3 inputs the two-channel result never
  reaches *both*, so the two encodings give the same answer.
- **PyroLogi's open-world leaves.** With each member's value from `maybe/2`
  (true, `known_false`, or neither) and folded with PyroLogi's
  `and_kb_maybe`/`or_kb_maybe`, all 700 cases match the circuit, and
  `maybe_evidence/2`'s positive, negative, none and conflict map to the
  four two-channel values.
- **PyroLogi's `forall_kb`/`exists_kb`.** 842 of 984 cases match. The 142
  that don't are all one pattern: on a non-empty domain, `forall_kb` gives
  `nothing` where every member is true, and `exists_kb` gives `nothing`
  where every member is false. In those two clauses the per-member result
  is never bound (SWI-Prolog reports `Result` as a singleton), so the
  all-members check fails. With the result bound, all 984 cases match.
  Running the quantifiers also needs a `multi_subst/3`, which PyroLogi's
  core doesn't define; the harness supplies one. This is parity with the
  repaired closed-world predicates, not evidence that they are
  open-world.

