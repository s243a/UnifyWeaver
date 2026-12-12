# Proposal: Declarative Trained Models in Prolog

**Status:** the first demo of §8 is implemented in
`examples/declarative_model_demo/` (see its README for results). The rest
of this document is still a proposal. The Prolog below was checked by
hand on a three-folder toy example (see "Check of the example"). The
PyTorch code in §5 is an illustration; the demo's generated code has the
same shape.

**Builds on:**
- `docs/proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md` (#4448): who knows
  what (teacher and students), the expected-distance loss, and §8,
  combining experts with fuzzy logic;
- count-to-dot (#4449): an exact Prolog counting spec, lowered by hand to
  depth-aligned table reads and checked against the spec on every pair
  (`src/unifyweaver/targets/wam_circuit_ancestry.pl`,
  `benchmarks/wam_circuit_ancestry_kernel.md`);
- `docs/proposals/FUZZY_LOGIC_DSL.md`, `src/unifyweaver/targets/python_fuzzy_target.pl`
  and `src/unifyweaver/targets/python_runtime/fuzzy_logic.py` (`f_and` as a
  product, `f_or` as noisy-or).

**Question:** can a trained model be *specified* in Prolog (what it
computes, what it learns from, and what error it minimizes) and compiled
by UnifyWeaver to a training backend such as PyTorch, the way UnifyWeaver
already compiles Prolog to other targets?

## 1. The idea

A specification has three parts. The error is defined relative to the
teacher.

| Part | What it is | When it runs | What it may see |
|---|---|---|---|
| **Student** | Rules, plus `param/2` facts for the values that training may change | Training and query time | Only what is available at query time: the query's embedding, the candidate folders, their stored features |
| **Teacher** | A predicate over the same (query, candidate) pairs | Training only | Anything, including the true folder |
| **Objective** | A declared loss between student and teacher, plus regularizers | Training only | Student and teacher outputs |

- Training only changes parameter values. It never changes the shape of a
  rule. A trained model is therefore still a readable Prolog program: the
  same rules, with fitted values (§4, "Loading parameter values").
- The teacher can use the known true folder, and that never leaks into
  inference. This is the "who knows what" split from the expected-distance
  proposal: only the teacher side ever sees the true folder.

## 2. The candidate contract

A tensor row has one slot per candidate. Prolog's `findall` does not give
that for free:
- it collects every successful proof, so a predicate that succeeds twice
  for one candidate gives two entries;
- it silently omits goals that fail, so a candidate with no score just
  disappears.

So the first version does not compile arbitrary `findall`. It compiles
**one candidate list per query and one score per candidate**, under this
contract:

1. `candidates(Q, Cs)` has **exactly one answer** for each query. A second
   answer would be a second set of columns, and no answer would drop the
   query from the batch.
2. That answer is a **nonempty, ordered list of unique candidate IDs**. The
   order fixes the tensor columns.
3. For every `C` in `Cs`, `student_logit(Ps, Q, C, S)` and
   `teacher_logit(Q, C, T)` each succeed **exactly once**. `Ps` holds the
   loaded parameter values (§4).
4. Anything else is rejected with an error, not repaired: no candidate
   list, two candidate lists, an empty list, a duplicate ID, a missing
   score, or more than one score for a candidate.

```prolog
% candidate_list(Q, Cs): candidates/2 has exactly one answer for Q, and
% that answer passes check_candidates/2.
candidate_list(Q, Cs) :-
    findall(Cs0, candidates(Q, Cs0), All),
    (   All = [Cs] -> true
    ;   All = []   -> existence_error(candidate_list, Q)
    ;   domain_error(one_candidate_list(Q), All)
    ),
    check_candidates(Q, Cs).

% check_candidates(Q, Cs): Cs is nonempty and has no duplicate IDs.
check_candidates(Q, Cs) :-
    (   Cs == [] -> domain_error(nonempty_candidates, Q) ; true ),
    sort(Cs, Unique),                  % sort/2 also removes duplicates
    length(Unique, NU),
    length(Cs, N),
    (   NU =:= N -> true ; domain_error(unique_candidates(Q), Cs) ).

% scores(Logit, Q, Cs, Ss): one score per candidate, in the order of Cs.
scores(Logit, Q, Cs, Ss) :-
    maplist(one_score(Logit, Q), Cs, Ss).

% one_score(Logit, Q, C, S): the logit predicate must have exactly one
% answer for this candidate. No answer, or several, is an error.
one_score(Logit, Q, C, S) :-
    findall(S0, call(Logit, Q, C, S0), All),
    (   All = [S] -> true
    ;   All = []  -> domain_error(score_for(Logit, Q), C)
    ;   domain_error(one_score_per_candidate(Logit, Q, C), All)
    ).
```

**Tests the first implementation must include:**
- a query with no candidate list is rejected;
- a query with two candidate lists is rejected;
- a duplicate candidate ID is rejected;
- an empty candidate list is rejected;
- a candidate with no student score is rejected, and likewise for the
  teacher;
- a candidate with two student scores is rejected, and likewise for the
  teacher;
- a one-candidate query is accepted. Both softmaxes are then 1, so its KL
  term and gradient are 0.

**Restricting to a branch is a separate Boolean mask, not a score.** A
literal restriction such as "only folders under Physics" is
`allowed(Q, C)`, a yes/no fact applied as a mask (or, in the first
version, by building `Cs` from the allowed folders only). It is never
folded into a fuzzy score, where a learned weight could soften it.

## 3. Running example: filing a bookmark

The query `Q` is a bookmark. A candidate `C` is a folder it could be filed
in. Below, `C` always means **the candidate folder**. It is never a cost.

### Student: two distinct frozen experts, two learned strengths

Each expert is a fuzzy predicate: it gives the pair `(Q, C)` a score in
`(0, 1]`, used here in log space. The two experts read different evidence:
the folder's title, and the folder's contents. Both are frozen: they are
features, not trained.

```prolog
% --- Learnable values -------------------------------------------------
% param(Name, Constraint): Name is a value training may change.
% nonneg: it must stay >= 0 (see "Strengths must not reverse the rule").
param(w_title,   nonneg).      % strength of the title expert
param(w_content, nonneg).      % strength of the contents expert

% init(Name, Value): the starting value. Never overwritten by training.
init(w_title,   1.0).
init(w_content, 1.0).

% --- Candidates -------------------------------------------------------
% One answer per query (query/1 lists every query): all folders, in ID
% order.
candidates(Q, Cs) :- query(Q), findall(C, folder(C), Cs).

% --- Expert 1: query vs. the folder's title embedding -----------------
% Cosine mapped into (0, 1] and logged, so a product of experts becomes
% a sum.
log_title(Q, C, L) :-
    embedding(Q, EQ),
    title_embedding(C, ET),
    cosine(EQ, ET, S),
    clip_log(S, L).            % L = log(max(eps, (1 + S) / 2))

% --- Expert 2: query vs. the centroid of the folder's contents --------
log_content(Q, C, L) :-
    embedding(Q, EQ),
    content_centroid(C, EC),
    cosine(EQ, EC, S),
    clip_log(S, L).

% --- The student's score: a weighted AND of the two experts -----------
% A weighted AND is a product of experts, a^w1 · b^w2.
% In log space that is  S = w1 · log a + w2 · log b.
% Ps is the list of loaded parameter values, Name-Value (§4).
student_logit(Ps, Q, C, S) :-
    log_title(Q, C, La),
    log_content(Q, C, Lb),
    memberchk(w_title-W1, Ps),
    memberchk(w_content-W2, Ps),
    S is W1 * La + W2 * Lb.
```

The student uses no tree distance. It sees only embeddings and stored
folder features, which are available at query time.

**Strengths must not reverse the rule.** With a negative exponent, the
expert's ordering flips: at `w = −1`, a score of 0.2 becomes 5 and beats
0.8, which becomes 1.25. A fuzzy AND whose strength went negative would
reward a candidate for matching *badly*. So:
- strengths in a fuzzy AND are declared `nonneg` and kept `≥ 0` in
  training (§5);
- a model that needs signs should declare them as **signed log-linear
  coefficients**, `param(Name, signed)`, and not call the combination a
  fuzzy AND.

**Why two distinct experts.** A learned projection of the query
(`cosine(W · q, title)`) is a natural third expert. But at identity
initialisation it equals the raw cosine. A demo with only the raw cosine
and an identity-initialised projection would train just their combined
weight. The first demo therefore uses two different, frozen experts. A
learned projection is a later extension (§8).

### Teacher: exact tree distance from the true folder

```prolog
% Training only: it needs the true folder G of a training query Q.
% A candidate C close to G in the folder tree gets a high logit.
% Finite for every candidate: with NONE as a virtual super-root, folders
% in different trees are depth(C) + depth(G) + 2 apart.
teacher_logit(Q, C, T) :-
    true_folder(Q, G),
    tree_dist(C, G, D),        % exact: the count-to-dot spec (#4449)
    T is -D.
```

Other teachers have the same interface, `teacher_logit(Q, C, T)`:
- an LLM's choices, as facts;
- the user's own placements;
- a larger trained model, as in the existing distillation work
  (`docs/proposals/TRANSFORMER_DISTILLATION.md`).

The first two are usually **one-hot**: only the chosen folder is known.
They need cross-entropy rather than the KL form below (§4, "One-hot
targets").

## 4. The objective

### Short form

```prolog
% Match the student's distribution over the candidates to the teacher's,
% with both logits divided by the same temperature; average the
% per-query KL over training queries; add an L2 penalty on the strengths.
objective(
    kl(teacher_logit, student_logit,
       temperature(1.0),
       reduction(mean_over_queries))
  + l2(0.01, [w_title, w_content])
).
```

### Explicit form, the reference

It reads the temperature, reduction and regularizer **from the declared
`objective/1` term** rather than restating them, so the two forms can't
drift apart. It uses the candidate contract of §2.

```prolog
% log_softmax(Ss, Tau, LogPs): log p over one query's candidates, with
% logits divided by the temperature Tau, computed stably with logsumexp.
log_softmax(Ss, Tau, LogPs) :-
    maplist([S, X]>>(X is S / Tau), Ss, Xs),
    logsumexp(Xs, Z),                         % log Σ exp(X)
    maplist([X, LP]>>(LP is X - Z), Xs, LogPs).

% query_kl(Ps, Q, Tau, KL): KL(teacher || student) for one query, summed
% over its candidates:  Σ_C p_T(C) · (log p_T(C) − log p_S(C)).
query_kl(Ps, Q, Tau, KL) :-
    candidate_list(Q, Cs),                    % the §2 contract
    scores(teacher_logit, Q, Cs, Ts),
    scores(student_logit(Ps), Q, Cs, Ss),
    log_softmax(Ts, Tau, LT),
    log_softmax(Ss, Tau, LS),
    foldl([A, B, K0, K]>>(K is K0 + exp(A) * (A - B)), LT, LS, 0, KL).

% loss(Ps, L): the per-query KL averaged over the training queries, plus
% lambda times the sum of squared strengths. Tau, Lambda and the
% penalised names all come from the declared objective.
loss(Ps, L) :-
    objective( kl(teacher_logit, student_logit,
                  temperature(Tau),
                  reduction(mean_over_queries))
             + l2(Lambda, Names) ),
    findall(K, ( train_query(Q), query_kl(Ps, Q, Tau, K) ), Ks),
    length(Ks, NQ),
    sum_list(Ks, Sum),
    Data is Sum / NQ,
    foldl([N, A0, A]>>( memberchk(N-V, Ps), A is A0 + V * V ),
          Names, 0, Penalty),
    L is Data + Lambda * Penalty.
```

Read as Prolog, this is a slow but exact reference. Compiled, the
candidate list becomes the tensor's candidate dimension and the
training queries its batch dimension (§5).

### Scope of the first slice

- **Fixed candidate count:** every query has the same `K` candidates (for
  example all folders, in ID order). No padding and no masks.
- **Finite teacher logits:** distance logits, finite for every candidate.
- **No partial labels.** Every training query has a known true folder.

### One-hot targets (later)

When only the chosen folder `g` is known, use cross-entropy on that class,
`−log p_S(g)`. That equals the KL to a one-hot target and has the same
gradient. Do not feed a one-hot target into the handwritten KL formula as
logits of `−∞`. Its `0 · (−∞ − −∞)` terms are `NaN`. The same applies to
padded or masked candidates: drop them from the sum, never carry `−∞`
into `p · (log p − log q)`.

### Two objectives that are easy to confuse

- **Matching a distance-softened teacher** (KL to `softmax(−dist / τ)`):
  the target puts mass on the true folder *and* its near neighbours. It
  rewards a student that spreads probability over nearby folders.
- **Minimizing expected hops**, `Σ_C p_S(C) · dist(C, G)` (the
  expected-distance proposal's loss): it is linear in `p_S`, so it is
  minimized by putting all mass on the true folder. It rewards confidence,
  and on its own it doesn't calibrate (expected-distance proposal, §1).

They are different objectives, not two forms of one. The spec should say
which one it means. Squared error between logits and ranking losses are
further alternatives, with the same interface.

### Loading parameter values

`init/2` holds the starting values and is never overwritten. Training
writes **fitted values** as separate facts, tagged with the run that
produced them:

```prolog
% fitted(Name, Value, Run): the value training produced in run Run.
fitted(w_title,   1.37, run(demo_001)).
fitted(w_content, 0.62, run(demo_001)).
```

(The numbers are placeholders, not results.)

Which values a model uses is an **explicit mode**, never a fallback:
- `init` loads the starting values;
- `run(R)` loads the values fitted in run `R`.

A named run must supply **exactly one finite, constraint-valid value for
every declared parameter**, or the load fails. It never fills a gap from
`init/2`: a model with a fitted title weight and a starting contents
weight would be one that no training run produced.

```prolog
% load_params(Mode, Ps): Ps is Name-Value for every declared parameter,
% all from the one source Mode names. There is no default mode.
load_params(Mode, Ps) :-
    findall(N, param(N, _), Names),
    maplist(load_param(Mode), Names, Ps).

load_param(Mode, N, N-V) :-
    param(N, Constraint),
    source_values(Mode, N, Vs),
    (   Vs = [V] -> true
    ;   Vs = []  -> existence_error(param_value(Mode), N)
    ;   domain_error(one_value_per_param(Mode, N), Vs)
    ),
    check_value(Constraint, N, V).

source_values(init,   N, Vs) :- !, findall(V, init(N, V), Vs).
source_values(run(R), N, Vs) :- !, findall(V, fitted(N, V, run(R)), Vs).
source_values(Mode,   _, _)  :- domain_error(param_mode, Mode).

% check_value(Constraint, N, V): V is a finite number that meets the
% declared constraint.
check_value(Constraint, N, V) :-
    (   number(V),
        \+ ( float(V), float_class(V, C), memberchk(C, [nan, infinite]) )
    ->  true
    ;   domain_error(finite_value(N), V)
    ),
    (   Constraint == nonneg, V < 0
    ->  domain_error(nonneg(N), V)
    ;   true
    ).
```

The loaded list `Ps` is passed explicitly to `student_logit/4` and
`loss/2`, so no global state decides which values are in use.

**Tests the first implementation must include:**
- deleting one fitted fact of a run makes loading that run fail;
- two fitted values for one parameter in one run make loading fail;
- a non-finite fitted value (NaN or infinity) makes loading fail;
- a negative fitted value for a `nonneg` parameter makes loading fail;
- an unknown run, or a mode other than `init` and `run(R)`, makes loading
  fail;
- loading `init` gives the same values whatever fitted facts exist.

## 5. Mapping to PyTorch

| Prolog | PyTorch |
|---|---|
| `param(N, nonneg)` with `init(N, V)` | an `nn.Parameter` initialised from `V`, clamped to `≥ 0` after each optimizer step (or a softplus reparameterization; open question 1) |
| `param(N, signed)` | an unconstrained `nn.Parameter` |
| frozen experts (`log_title/3`, `log_content/3`) | precomputed input tensors `[B, K]` |
| student rules (`student_logit/4`) | `forward()`, returning logits `[B, K]` |
| `candidate_list(Q, Cs)` under the §2 contract | the candidate dimension `K`, with column order taken from `Cs` |
| `train_query(Q)` with the mean over queries | the batch dimension `B`, then `.mean()` |
| `logsumexp/2` | `torch.logsumexp(…, dim=-1)` |
| `teacher_logit/3` | a target tensor `[B, K]`, computed before training and never inside `forward()` |
| `allowed(Q, C)` (later) | a Boolean mask `[B, K]` applied before the softmax, with masked terms dropped from the loss |
| `objective(…)` | the loss function and the training loop, generated from the term: `temperature(τ)` and `l2(λ, Names)` become the generated constants |
| `l2(λ, Ps)` | `λ · Σ p²`, added explicitly so it matches the reference exactly |
| `load_params(init, Ps)` | the starting values of the `nn.Parameter`s |
| `fitted/3` | written back after training, tagged with the run, then loaded with `load_params(run(R), Ps)` |

An illustration of the code the example could compile to (not
implemented). In the demo this code is **generated from the declared
spec**, not written by hand: the constants `0.01` and `1.0` below come from
the `objective/1` term, and the parameters and their starting values from
`param/2` and `init/2`.

```python
class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_title = nn.Parameter(torch.tensor(1.0))     # init(w_title, 1.0)
        self.w_content = nn.Parameter(torch.tensor(1.0))   # init(w_content, 1.0)

    def forward(self, log_title, log_content):     # each [B, K], frozen
        return self.w_title * log_title + self.w_content * log_content

def loss_fn(student_logits, teacher_logits, params):
    tau, lam = 1.0, 0.01          # from temperature(1.0), l2(0.01, …)
    log_ps = F.log_softmax(student_logits / tau, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau, dim=-1)  # finite in slice 1
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1)       # Σ over candidates
    return kl.mean() + lam * sum(p ** 2 for p in params)  # mean over queries

# after optimizer.step():
with torch.no_grad():
    for p in (student.w_title, student.w_content):   # param(_, nonneg)
        p.clamp_(min=0.0)
```

**What does not compile in the first slice:**
- recursion over data whose size isn't known in advance;
- cuts and side effects;
- aggregates other than the declared candidate list and training queries;
- learned projections, masks, padding and one-hot targets.

A teacher may use any of these, since it runs offline and only its
output tensor is needed. The student and objective may not.

## 6. Semantics: experts as fuzzy predicates

- **Expert:** a predicate scoring `(Q, C)` in `(0, 1]`. It can be exact
  (tree distance, branch membership) or learned (a softmax, a projected
  cosine).
- **AND:** a weighted product `a^w1 · b^w2` with `w ≥ 0`. In log space it
  is a weighted sum, which compiles to a linear layer over the experts'
  log scores.
- **OR:** `max(a, b)` or noisy-or `1 − (1 − a)(1 − b)`. Both are cheap
  reductions.
- **Weights:** clause strengths. They are exponents, not factors.
  Multiplying a score by a constant inside a product doesn't change the
  ranking; raising it to a nonnegative power changes how much it counts.
- **Hard restrictions** (branch membership): Boolean masks, never fuzzy
  scores (§2).
- **Training:** changes parameter values only, never the rule's shape.

The caveats of §8 in the expected-distance proposal apply unchanged:
- put the experts' scores on a comparable footing before combining them;
- experts that read the same evidence double-count it in a product;
- clip zeros before taking logs;
- a fuzzy score is not automatically a probability.

## 7. Relation to existing work

- **Count-to-dot (#4449) is the exact, hand-lowered case.** It is a rule
  plus precomputed tables, with no parameters and no training, and its
  lowering was checked against the Prolog spec on every pair. Here:
  - When the teacher is an exact rule, such as `tree_dist/3`, the teacher
    tensor is built by that kind of lowering and is checked against the
    Prolog teacher on every (query, candidate) pair.
  - The compiled student is checked the same way at fixed parameter
    values: every logit of `forward()` against Prolog's `student_logit/4`,
    both before and after training.
- **Where the existing follow-ups fit:**
  - *Fuzzy experts* (expected-distance proposal, §8): they are the student
    rules of §3 and §6.
  - *The readable rule* (expected-distance proposal, §6 step 2): its
    branch gate is a Boolean mask (§2). Its two thresholds, `δ` and `θ`,
    are fitted on validation by search, not by gradient (open question 6).
  - *The expected-distance experiment* (step 3): the same student and
    teacher, with expected hops as the objective. It is a different
    objective from the KL here (§4).
  - *The title-to-key student* (step 4): a different student predicate,
    `key(Folder, Vector)`. Its teacher is `tree_dist` on folder pairs, and
    its objective is the squared error between `|key(A) − key(B)|²` and
    `dist(A, B)`.
- **Fuzzy logic DSL:** `f_and` and `f_or` already evaluate products and
  noisy-or over weighted terms. Its weights are factors (`w · t`). A
  trainable clause strength should be a nonnegative exponent.
- **Circuit IR:** exact-mode Circuit IR is integer-only. This proposal
  targets real-valued, differentiable backends at the model level, not
  the WAM level. It doesn't unpause the paused PyTorch backend for Circuit
  IR (`docs/WAM_CIRCUIT_STATUS.md`), which lowers WAM steps rather than
  model specifications.
- **Existing hand-written models:**
  `src/unifyweaver/targets/python_runtime/projection_transformer.py` and
  `rotation_transformer.py` are the kind of code this would eventually
  generate from a spec.

## 8. First demo (implemented: `examples/declarative_model_demo/`)

The demo proves the part that matters before anything larger: that a
declared spec compiles to a model whose numbers, gradient and trained
values agree with Prolog.

The PyTorch side must be **lowered from the declared Prolog spec**: the
student rules, the `param/2` and `init/2` facts, and the `objective/1`
term. A hand-written PyTorch version of the same equation would agree
with SWI just as well, and would prove nothing about the compiler. The
temperature check in step 3 is there to tell the two apart.

1. **Data:** a seeded synthetic forest (#4446's generator). Each folder
   gets two distinct, frozen feature vectors: a "title" view and a
   "contents" view, from the same latent position plus independent noise.
   Each query is near its true folder's latent. All folders are candidates
   for every query: fixed `K`, ID order.
2. **Spec:** the §3 student with two frozen experts and two trainable
   `nonneg` strengths, the tree-distance teacher, and the §4 objective.
3. **Checks before training:**
   - every student logit and every teacher logit, compiled vs. SWI, on
     every (query, candidate) pair;
   - the scalar loss, compiled vs. SWI;
   - one gradient component, autograd vs. a central finite difference of
     the SWI loss;
   - **temperature:** change `temperature(1.0)` to `temperature(0.5)` in
     the declared objective and regenerate. The generated loss must change,
     and must still match SWI at the new temperature. Nothing outside the
     spec is edited;
   - the §2 contract tests and the §4 loading tests, including deleting
     one fitted fact and confirming that loading that run fails.
4. **One training step** that lowers the declared loss, as computed by
   SWI.
5. **Round trip:** write the fitted strengths as `fitted/3` facts, load
   them in SWI with `load_params(run(R), Ps)`, and recheck logit and loss
   parity. The `init/2` facts stay unchanged, and `load_params(init, Ps)`
   still reproduces the starting loss.

The demo stays this small: two frozen experts, two trainable strengths,
one optimizer step, and the round trip. No learned projection, new CI job
or private data.

Only after that: a learned projection, masks and padding, one-hot
targets, private data, or a second backend. No new CI jobs, and no change
to `category_ancestor/4`.

## Check of the example

The §2–4 clauses were run in SWI-Prolog 9 with small helper definitions
(`cosine/3`, `clip_log/2`, `logsumexp/2`, and `tree_dist/3` written as the
counting spec). The toy data had three folders (a root and two children),
each with distinct 2-d title and contents vectors, and two training
queries.

- The contract rejected a duplicate ID, an empty list, a missing score,
  a double score, a query with no candidate list and a query with two.
- Loading rejected a run with one fitted fact deleted, a doubled value, a
  NaN, a negative `nonneg` value, an unknown run and an unknown mode.
  Loading `init` still worked.
- The loss at the starting values was 0.130 at `temperature(1.0)`.
  Changing only the declared term to `temperature(0.5)` gave 0.286.
- The central-difference derivative with respect to `w_title` was −0.041.
  One small step against it lowered the loss to 0.129.

That only shows that the clauses are well-formed and behave as described.
It is not a training result, and the check code isn't part of this
proposal.

## 9. Open questions for review

1. **Constraints:** clamp after each step, or reparameterize (softplus or
   exp) so the optimizer never leaves the constraint? With a
   reparameterization, how does `init(w, 0)` map?
2. **Supplying teacher data:** a Prolog predicate evaluated offline into a
   tensor, a file of facts (LLM choices, the user's placements), or both?
   How are partial labels handled once one-hot targets are in scope?
3. **The first compilable subset:** is the §5 list right? It allows
   non-recursive student rules over facts, a fixed set of differentiable
   built-ins (`log`, `exp`, `cosine`), the candidate list, and the KL
   objective.
4. **Candidate sets beyond slice 1:** padding plus masks, or a
   variable-length representation? Where does the shortlist come from, and
   is it part of the spec?
5. **Splits:** where are the training, validation and held-out queries
   declared? Values fitted on validation (temperature, thresholds) need to
   stay apart from gradient training.
6. **Parts that aren't differentiable:** max-OR and thresholds. Replace
   them with smooth versions during training, fit them by search, or
   reject them in the first slice?
7. **Where it lives:** a new target module, or an extension of the
   existing Python target?
8. **Run identity:** what names a run (seed, data hash, spec hash), so
   that `fitted/3` facts can be traced back to what produced them?

## Out of scope

- Any implementation, including a compiler, a PyTorch target or generated
  code.
- Choosing between objectives; the objective is declared, so it can be
  swapped.
- Backends other than PyTorch, though JAX would follow the same mapping.
- Private bookmark data.
