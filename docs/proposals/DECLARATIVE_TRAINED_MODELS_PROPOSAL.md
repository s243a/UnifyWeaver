# Proposal: Declarative Trained Models in Prolog

**Status:** proposal only. Nothing here is implemented. The Prolog below
was checked by hand on a three-folder toy example (see "Check of the
example"). The PyTorch code is an illustration of what generated code
could look like, not an implementation.

**Builds on:**
- `docs/proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md` (#4448): who knows
  what (teacher and students), the expected-distance loss, and §8,
  combining experts with fuzzy logic;
- count-to-dot (#4449): an exact Prolog counting spec, lowered by hand to
  depth-aligned table reads and checked against the spec on every pair
  (`src/unifyweaver/targets/wam_circuit_ancestry.pl`,
  `benchmarks/wam_circuit_ancestry_kernel.md`);
- `docs/proposals/FUZZY_LOGIC_DSL.md` and `src/unifyweaver/fuzzy/`
  (`f_and` as a product, `f_or` as noisy-or).

**Question:** can a trained model be *specified* in Prolog (what it
computes, what it learns from, and what error it minimizes) and compiled
by UnifyWeaver to a training backend such as PyTorch, the way UnifyWeaver
already compiles Prolog to other targets?

## 1. The idea

A specification has three parts. The error is defined relative to the
teacher.

| Part | What it is | When it runs | What it may see |
|---|---|---|---|
| **Student** | Rules, plus `param/1` facts for the values that training may change | Training and query time | Only what is available at query time: the query's embedding, the candidate folders, their stored features |
| **Teacher** | A predicate over the same (query, candidate) pairs | Training only | Anything, including the true folder |
| **Objective** | A declared loss between student and teacher, plus regularizers | Training only | Student and teacher outputs |

- Training only rewrites the values behind `param/1` facts. It never
  changes the shape of a rule. A trained model is therefore still a
  readable Prolog program: the same rules, with new parameter values.
- The teacher never runs at query time. That is the same split as "Who
  knows what" in the expected-distance proposal: only the teacher side
  ever sees the true folder.

## 2. Running example: filing a bookmark

The query `Q` is a bookmark. A candidate `C` is a folder it could be filed
in. Below, `C` always means **the candidate folder**. It is never a cost.

### Student: two experts combined by a weighted AND

Each expert is a fuzzy predicate: it gives the pair `(Q, C)` a score in
`(0, 1]`, used here in log space.

```prolog
% --- Learnable values -------------------------------------------------
% param(Name): Name is a value training may change.
% init(Name, Value): its starting value. Training rewrites only these.
param(w_cos).                  % strength of the raw-cosine expert
param(w_proj).                 % strength of the projected-cosine expert
param(proj).                   % a learned projection matrix for the query
init(w_cos, 1.0).
init(w_proj, 1.0).
init(proj, identity(384)).     % start as "no projection"

% --- Candidates -------------------------------------------------------
% Every folder is a candidate for every query. (A real model would use a
% shortlist; see the open questions.)
candidate(_Q, C) :- folder(C).

% --- Expert 1: raw cosine, in log space -------------------------------
% How close the query's embedding is to the folder's, mapped into (0, 1]
% and then logged, so that a product of experts becomes a sum.
log_cos(Q, C, L) :-
    embedding(Q, EQ),
    embedding(C, EC),
    cosine(EQ, EC, S),
    clip_log(S, L).            % L = log(max(eps, (1 + S) / 2))

% --- Expert 2: cosine after a learned projection of the query ---------
log_proj(Q, C, L) :-
    embedding(Q, EQ),
    embedding(C, EC),
    value(proj, W),            % current value of the param
    matvec(W, EQ, PQ),         % PQ = W · EQ
    cosine(PQ, EC, S),
    clip_log(S, L).

% --- The student's score: a weighted AND of the two experts -----------
% A weighted AND is a product of experts, a^w1 · b^w2.
% In log space that is  S = w1 · log a + w2 · log b.
student_logit(Q, C, S) :-
    log_cos(Q, C, La),
    log_proj(Q, C, Lb),
    value(w_cos, W1),
    value(w_proj, W2),
    S is W1 * La + W2 * Lb.
```

The student uses no tree distance. It sees only embeddings, which are
available at query time.

### Teacher: exact tree distance from the true folder

```prolog
% Training only: it needs the true folder G of a training query Q.
% A candidate C close to G in the folder tree gets a high logit.
teacher_logit(Q, C, T) :-
    true_folder(Q, G),
    tree_dist(C, G, D),        % exact: the count-to-dot spec (#4449)
    T is -D.
```

Other teachers have the same interface, `teacher_logit(Q, C, T)`:
- an LLM's choices, as facts: `T` is high for the folder it picked;
- the user's own placements: one-hot on the folder they chose, optionally
  smoothed toward its neighbours;
- a larger trained model, as in the existing distillation work
  (`docs/proposals/TRANSFORMER_DISTILLATION.md`).

### Objective, short form

```prolog
% Match the student's distribution over candidates to the teacher's,
% plus a small L2 penalty on the learnable values.
objective(
    kl(teacher_logit, student_logit, temperature(1.0))
  + l2(0.01, [w_cos, w_proj, proj])
).
```

The short form hides two variables. The softmax ranges over all
candidates `C` of one query, and the loss sums over all training queries
`Q`. The explicit form shows both.

### Objective, explicit form

```prolog
% log p(C | Q) under a logit predicate: a softmax over the query's
% candidates, computed stably with logsumexp.
log_softmax(Logit, Q, C, LogP) :-
    findall(S, ( candidate(Q, C2), call(Logit, Q, C2, S) ), Ss),
    logsumexp(Ss, Z),                  % log Σ_C2 exp(S)
    call(Logit, Q, C, S),
    LogP is S - Z.

% KL(teacher || student) for one query, summed over its candidates:
%   Σ_C  p_T(C) · (log p_T(C) − log p_S(C))
query_kl(Q, KL) :-
    aggregate_all(sum(Term),
        (   candidate(Q, C),
            log_softmax(teacher_logit, Q, C, LT),
            log_softmax(student_logit, Q, C, LS),
            Term is exp(LT) * (LT - LS)
        ),
        KL).

% The total loss: KL summed over the training queries, plus the penalty.
loss(L) :-
    aggregate_all(sum(K), ( train_query(Q), query_kl(Q, K) ), Data),
    l2_penalty(0.01, [w_cos, w_proj, proj], P),
    L is Data + P.
```

Read as Prolog, this is a slow but exact reference: it recomputes the
softmax for every candidate. Compiled, each `findall` and `aggregate_all`
becomes a tensor dimension (§4).

**Alternative objectives,** same interface:
- squared error between logits, `mse(teacher_logit, student_logit)`;
- a ranking loss: the teacher's best candidate should outscore the others
  by a margin;
- the expected-distance loss from the expected-distance proposal,
  `expected_cost(student_logit, tree_dist)`, which is
  `Σ_C p_S(C) · dist(C, G)`. It penalizes far mistakes more than near ones.
  Unlike the KL form, it does not by itself calibrate the probabilities
  (expected-distance proposal, §1).

### Check of the example

The clauses above, with small helper definitions (`cosine/3`,
`matvec/3`, `clip_log/2`, `logsumexp/2`, `l2_penalty/3`, and `tree_dist/3`
written as the counting spec) and `value/2` reading `init/2`, were run in
SWI-Prolog. The toy data was three folders (a root with `physics` and
`chemistry`) and two training queries with 2-d embeddings.

- The student ranked the true folder first for both queries, and the
  sibling last.
- The loss came out at 0.217.

That only shows the clauses are well-formed and mean what they say. It
says nothing about training.

## 3. Semantics: experts as fuzzy predicates

- **Expert:** a predicate scoring `(Q, C)` in `(0, 1]`. It can be exact
  (tree distance, branch membership) or learned (a projected cosine, a
  softmax).
- **AND:** a weighted product `a^w1 · b^w2`. In log space, a weighted sum.
  That compiles to a linear layer over the experts' log scores.
- **OR:** `max(a, b)` or noisy-or `1 − (1 − a)(1 − b)`. Both are cheap
  reductions.
- **Weights:** clause strengths. They are exponents, not factors.
  Multiplying a score by a constant inside a product doesn't change the
  ranking; raising it to a power does (expected-distance proposal, §8).
- **Training:** changes `param` values only, never the rule's shape.

The caveats of §8 in the expected-distance proposal apply unchanged:
- put the experts' scores on a comparable footing before combining them;
- experts that read the same evidence double-count it in a product;
- clip zeros before taking logs;
- a fuzzy score is not automatically a probability.

## 4. Mapping to PyTorch

| Prolog | PyTorch |
|---|---|
| `param(N)` with `init(N, V)` | an `nn.Parameter` initialised from `V` (shape from `V`) |
| query-time facts (`embedding/2`, folder features) | input tensors, or frozen buffers |
| student rules (`student_logit/3` and the experts) | `forward()`, returning logits of shape `[B, K]` |
| `candidate(Q, C)` with `findall` over `C` | the candidate dimension `K` (padded and masked if candidate sets differ) |
| `train_query(Q)` with `aggregate_all(sum)` over `Q` | the batch dimension `B`, then `.sum()` |
| `logsumexp/2` over candidates | `torch.logsumexp(…, dim=-1)` |
| `teacher_logit/3` | a target tensor `[B, K]`, computed before training and never inside `forward()` |
| `objective(…)` | the loss function and the training loop |
| `l2(λ, Ps)` | an explicit penalty, or weight decay on those parameters |

The key rule: **every `findall` or aggregate over a finite, declared
domain becomes a tensor dimension, not a loop.**

An illustration of the code the example could compile to (not
implemented):

```python
class Student(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w_cos = nn.Parameter(torch.tensor(1.0))    # param(w_cos)
        self.w_proj = nn.Parameter(torch.tensor(1.0))   # param(w_proj)
        self.proj = nn.Parameter(torch.eye(d))          # param(proj)

    def forward(self, q, c):            # q: [B, d], c: [K, d]
        log_cos = clip_log(cosine(q, c))                # [B, K]
        log_proj = clip_log(cosine(q @ self.proj.T, c)) # [B, K]
        return self.w_cos * log_cos + self.w_proj * log_proj

def loss_fn(student_logits, teacher_logits, params, lam=0.01, tau=1.0):
    log_ps = F.log_softmax(student_logits / tau, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau, dim=-1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).sum()   # Σ_Q Σ_C
    return kl + lam * sum((p ** 2).sum() for p in params)
```

After training, the parameter values are written back as `init/2` facts.
The trained model is again the original rules with new values, so it can
be read, diffed and evaluated in Prolog.

**What does not compile in the first subset:** recursion over data whose
size isn't known in advance, cuts, side effects, and aggregates over
undeclared domains. A teacher may use any of them, since it runs offline
and only its output tensor is needed. The student and objective may not.

## 5. Relation to existing work

- **Count-to-dot (#4449) is the exact, hand-lowered case.** It is a rule
  plus precomputed tables, with no parameters and no training, and the
  lowering was checked against the Prolog spec on every pair. Here:
  - When the teacher is an exact rule, such as `tree_dist/3`, the teacher
    tensor is built by that kind of lowering (the count-to-dot circuit, or
    the host version) and can be checked against the Prolog teacher on
    every (query, candidate) pair, just as count-to-dot was.
  - The compiled student can be checked the same way at fixed parameter
    values: its `forward()` against Prolog's `student_logit/3` on every
    pair, at initialisation and again after loading trained values. That
    needs no gradients.
- **Where the existing follow-ups fit:**
  - *Fuzzy experts* (expected-distance proposal, §8): they are the student
    rules of §2–3.
  - *The readable rule* (expected-distance proposal, §6 step 2): a student
    with a hard branch gate and two thresholds, `δ` and `θ`. The thresholds
    are fitted on validation by search, not by gradient, so the first
    compiler would treat them as `param`s with a different fitting method,
    or leave them out (open question 6).
  - *The expected-distance experiment* (step 3): the same student and
    teacher as here, with `expected_cost` as the objective.
  - *The title-to-key student* (step 4): a different student predicate,
    `key(Folder, Vector)`. Its teacher is `tree_dist` on folder pairs, and
    its objective is the squared error between `|key(A) − key(B)|²` and
    `dist(A, B)`.
- **Fuzzy logic DSL:** `f_and` and `f_or` already evaluate products and
  noisy-or over weighted terms. Its weights are factors (`w · t`); a
  trainable clause strength should be an exponent.
- **Circuit IR:** exact-mode Circuit IR is integer-only. This proposal
  targets real-valued, differentiable backends at the model level, not
  the WAM level. It doesn't unpause the paused PyTorch backend for Circuit
  IR (`docs/WAM_CIRCUIT_STATUS.md`), which lowers WAM steps rather than
  model specifications.
- **Existing hand-written models:**
  `src/unifyweaver/targets/python_runtime/projection_transformer.py` and
  `rotation_transformer.py` are the kind of code this would generate from
  a spec.

## 6. Open questions for review

1. **Declaring parameters:** `param/1` plus `init/2`, as above, or a single
   `param(Name, Init)`? How are shapes declared for matrices? Which
   initialisations are built in: constants, identity, random, from a
   closed-form fit such as Procrustes, or from compiled keys?
2. **Supplying teacher data:** a Prolog predicate evaluated offline into a
   tensor, a file of facts (LLM choices, the user's placements), or both?
   How are partial labels handled, where only the chosen folder is known?
3. **Which subset compiles first?** A proposal: non-recursive student
   rules over facts; arithmetic with a fixed set of differentiable
   built-ins (`log`, `exp`, `cosine`, `matvec`, `max`); `findall` and
   aggregates over declared, finite domains; KL and squared-error
   objectives.
4. **Candidate sets:** a fixed K per query, or padding plus masks? Where
   does the shortlist come from, and is it part of the spec?
5. **Splits:** where are the training, validation and held-out queries
   declared? Validation-only fitting (temperature, thresholds) needs to be
   kept apart from gradient training.
6. **Parts that aren't differentiable:** max-OR, hard gates and thresholds.
   Replace them with smooth versions during training, fit them by search,
   or reject them in the first subset?
7. **Where it lives:** a new target module, or an extension of the
   existing Python target?
8. **Round trip:** should writing the trained values back as `init/2` facts
   be required, so that every trained model is again a readable Prolog
   program?

## 7. Smallest first step (proposed, not started)

1. Compile the example student, at fixed parameter values, to a PyTorch
   `forward()`, and check it against Prolog's `student_logit/3` on every
   pair of a small synthetic forest.
2. Build the teacher tensor from the count-to-dot `tree_dist`, and check it
   against the Prolog teacher on every pair.
3. Only then generate the loss and training loop, and train on synthetic
   data. Report the loss curve and whether the trained values round-trip
   as `init/2` facts.

No private bookmarks, no new CI jobs, and no change to
`category_ancestor/4`.

## Out of scope

- Any implementation, including a compiler, a PyTorch target or generated
  code.
- Choosing between objectives; the objective is declared, so it can be
  swapped.
- Backends other than PyTorch, though JAX would follow the same mapping.
- Private bookmark data.
