# Predicates for an Embedding-Model Student

**Draft** · 2026-12-13 · Design only. Nothing here is implemented.

**Builds on:** the [model spec](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md)
(#4451), its first demo (#4452, on `main`), the
[placement note](PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md) (#4467) and
the resident training loop proposed in draft
[#4474](https://github.com/s243a/UnifyWeaver/pull/4474). That loop
leaves the student's inputs undefined. This note proposes them. It
changes no code and nothing in the GPU stack (#4466 → #4470).

## Summary

The student should grow in four steps: frozen vectors from an embedding
model; those vectors plus learned per-node vectors, mixed over the
nearest nodes; a tokenizer with a learned embedding table; and later a
small language model with QLoRA as a comparison.

Today's Prolog covers the first step only if SWI computes every cosine.
Four things are missing for the rest:

1. **Nothing names the embedding model.** `embedding/2` is a bare data
   fact. The model, revision, pooling, prefix and normalization that
   produced a vector are recorded nowhere.
2. **A parameter is one scalar.** `param/2`, `init/2` and `fitted/3` have
   no shape, no initializer other than a number, and no way to store a
   table of fitted values.
3. **The student rule can only combine scalars.** It may call frozen
   experts, read scalar parameters and end in `S is Expr`. It cannot
   gather a vector, add two vectors or take a cosine.
4. **There is no tokenizer.**

The proposal adds eleven declarations, extends `init/2` and `fitted/3`,
and adds a small set of vector goals.
A model is treated as **architecture plus values**, the way a parameter
is already `param/2` plus `init/2` or `fitted/3`. Loading an existing
model and specifying one in Prolog are then the same three facts with
different right-hand sides.

## What the Prolog has today

Read from `main` (`filing_spec.pl`, `declarative_model_spec.pl`,
`declarative_model_torch.pl`, `demo_data.pl`).

| Predicate | What it gives the student today | What an embedding student needs beyond it |
| --- | --- | --- |
| `param(Name, nonneg \| signed)` | One learnable scalar | A shape, so a table `[folders, D]` or `[tokens, D]` can be learned |
| `init(Name, Number)` | A starting number, never overwritten | Initializers: zeros, random, copied from a model or a frozen table |
| `fitted(Name, Number, run(R))` | One fitted number as a Prolog fact | A reference to a stored tensor, with shape, row order and hash |
| `frozen_expert(Name)` | `Name(Q, C, X)`: one scalar per query and candidate, computed in SWI and exported as `[Q, K]` | One vector per ID, so the cosine can run on the device and a new query needs no export |
| `candidates(Q, Cs)` | One ordered list of unique IDs per query | Unchanged. The same contract is reused for nearest nodes |
| `student_logit(Ps, Q, C, S)` | Frozen experts, `memberchk(Name-W, Ps)`, then `S is Expr` | Vector goals between the lookups and the final `is` |
| `train_query/1`, `query/1` | The training set and all queries | Unchanged |
| `embedding/2`, `title_embedding/2` | Demo data: a list of floats per ID | A declared source: which encoder, which text, which role |

Two points follow from this table.

- **Step A needs no new student predicate.** Load real MiniLM vectors
  as `embedding/2` facts and the current demo runs unchanged. The cost
  is that SWI computes `Q × K` cosines over 384 numbers each, which
  will not scale to real data. So step A's real additions are a
  declared source for the vectors and one lowering: gather, cosine and
  `clip_log/2` on the device. The
  [status page](../DECLARATIVE_MODEL_STATUS.md) already describes that
  lowering for `content_centroid/2`.
- **The current tools reject a tensor parameter rather than ignore it.**
  `dm_load_params(M, init, Ps)` on the step B sketch below raises
  `domain_error(finite_value(node_vec), zeros)`. That is the behaviour
  to keep until tensors are supported.

## Proposed declarations

Every clause in this section is part of the spec and is covered by
`dm_spec_hash/2`, because changing it changes the fitted values.

### An encoder is a contract, an architecture and weights

```prolog
% encoder(Name, Contract): what the text-to-vector function promises.
encoder(minilm, [dim(384), pooling(mean), normalize(l2), max_tokens(256),
                 prefix(query, ''), prefix(document, '')]).

% weights(Name, Source): where the values come from.
weights(minilm, checkpoint(hf('sentence-transformers/all-MiniLM-L6-v2'),
                           [revision(Commit), sha256(Hash)])).

% arch(Name, Architecture): optional when the weights are a checkpoint.
arch(minilm, bert([layers(6), hidden(384), heads(12), intermediate(1536),
                   vocab(30522), max_positions(512)])).
```

The three facts give both ways of getting a model:

| `arch/2` | `weights/2` | Meaning |
| --- | --- | --- |
| absent | `checkpoint(...)` | **Load an existing model.** The architecture is read from the checkpoint's own configuration. |
| present | `checkpoint(...)` | Load it and **verify** it. Any difference between the declared architecture and the checkpoint fails the load. |
| present | `init(Initializer)` | **A model specified in Prolog**, with new weights. |
| absent | `init(...)` | An error: there is nothing to initialize. |

- The contract is always declared and always checked. If the checkpoint
  reports 768 dimensions and the contract says 384, the load fails.
- Loading with a declared architecture is strict in the way `fitted/3`
  is: every tensor the architecture names must be present exactly once
  with the declared shape, and the checkpoint may hold no others.
- A helper, `dm_describe_checkpoint(+Ref, -Clauses)`, should print the
  `encoder/2` and `arch/2` facts for a checkpoint. A loaded model can
  then be pasted into a spec and edited, which is the path from
  "loaded" to "specified in Prolog".
- `revision/1` and `sha256/1` are required. A model name alone can
  point at different weights next month.
- **Where the files are is not in the spec.** A cache directory or
  local path is a runner option, like the device.

`arch/2` takes a closed set of families (`bert/1` first, which covers
MiniLM, e5 and classic BERT). It is for models too large for SWI to
evaluate. Small encoders are better written as rules (step C below),
because SWI can then check them exactly.

**The planned models differ in their contracts, not only in size.**
Dimensions and prefixes below are the ones this repository already
uses in `skills/skill_embedding_models.md` and `modernbert_embedding.py`.

| Model | `dim` | Prefixes | Note |
| --- | --- | --- | --- |
| `all-MiniLM-L6-v2` | 384 | none | Mean pooling and L2 normalization are part of the released model. |
| `intfloat/e5-small-v2`, `e5-base-v2` | 384, 768 | `query: `, `passage: ` | Vectors made without the prefixes are different vectors. |
| `nomic-embed-text-v1.5` | 768 | `search_query: `, `search_document: ` | Needs custom model code to load. Shorter output sizes are a further contract option. |
| `ModernBERT-base`, `bert-base-uncased` | 768 | none | Not trained as sentence encoders. Pooling is our choice, so it must be declared, and the raw cosines may be weak until something is trained. |

### Frozen vectors: one per ID

```prolog
% frozen_vector(Name, Source): Name(Id, Vec) is fixed before training.
frozen_vector(q_vec,     encode(minilm, query,    bookmark_text)).
frozen_vector(title_vec, encode(minilm, document, folder_title)).
frozen_vector(content_centroid, rule).   % computed by its own Prolog rule
```

`q_vec(Q, V)` holds when `bookmark_text(Q, Text)` holds and `V` is
`minilm` applied to `Text` with the `query` prefix. This is
`frozen_expert/1` one level earlier: a vector per ID where today there
is a score per pair.

- In SWI the vectors are facts read from a stored table. In a build the
  table is a resident array `[IDs, D]` with an explicit ID-to-row index,
  as the placement note describes for `tree_rows`.
- The table carries a manifest: encoder name, checkpoint hash, role,
  a hash of the ordered IDs and texts, dtype, and its own hash. Reading
  a table whose manifest disagrees with the spec fails.
- Whether a build uploads the table or runs the encoder on the device
  does not change the values beyond float tolerance. It is a build
  choice made through the existing component and binding registries.
  **No new placement syntax is proposed.**

### Tensor parameters

```prolog
axis(folder, folder).                       % rows in the order folder/1 gives
param(node_vec, signed).                    % param/2 is unchanged
shape(node_vec, [folder, dim(minilm)]).     % no shape/2 fact means a scalar
init(node_vec, zeros).
```

- `param/2` stays the single list of everything training may change.
  `shape/2` is a separate fact so that older tools see the parameter
  and fail on it, as shown above, instead of skipping it.
- `axis/2` names a set of IDs and fixes its order. A folder ID is not a
  row number, so every table keyed by folders must use the same axis.
- **Initializers.** `init/2` accepts `zeros`, `constant(X)`,
  `identity`, `normal(Mean, Std)`, `from(frozen_vector(Name))` and
  `from(weights(Encoder), TensorName)`. It is still never overwritten.
- **Random initializers need a seed, and the seed belongs to the run.**
  This follows #4474's rule: the distribution says what the model is,
  the seed picks which run. The mode `init` becomes `init(seed(S))`
  when any initializer is random.
- **Fitted tensors are stored outside Prolog and referenced:**

  ```prolog
  fitted(node_vec,
         tensor('runs/demo_s7/node_vec.safetensors',
                [shape([15, 384]), dtype(f32),
                 axis_sha256(folder, IdsHash), sha256(FileHash)]),
         run(demo_s7)).
  ```

  The loader checks the file hash, the shape against `shape/2`, that
  every value is finite and meets the constraint, and that the axis
  hash equals the hash of the current ordered IDs. Without the last
  check, adding one folder would silently shift every row. The format
  should be one that cannot run code when read.

### Nearest nodes: the candidate contract again

```prolog
% neighbors(Q, Ns): one ordered list of exactly k unique node IDs.
neighbors(Q, Ns) :-
    q_vec(Q, V),
    findall(S-C, ( title_vec(C, T), cosine(V, T, S) ), SCs),
    top_k(SCs, 8, Ns).          % highest score first, ties by ID
```

- `neighbors/2` has the same contract as `candidates/2`: exactly one
  answer per query, a fixed length, unique IDs.
- **While the keys are frozen, the neighbors of a query never change.**
  They can be computed once on the host and uploaded as an integer
  table `[Q, k]`, like the candidates. Top-k on the device is only
  needed if the keys become learned.
- The tie rule is part of the definition, so SWI and the device select
  the same nodes.
- `neighbors/2` may use only what the student may see. It must not read
  `true_folder/2`. If queries are themselves nodes of the tree, a query
  must be excluded from its own neighbors.

### Tokens

```prolog
% Load an existing tokenizer ...
tokenizer(wp, checkpoint(hf('sentence-transformers/all-MiniLM-L6-v2'),
                         [revision(Commit), sha256(Hash)])).
% ... or specify one.
tokenizer(wp, wordpiece([vocab('vocab.txt', sha256(Hash)),
                         lowercase(true), unk('[UNK]')])).

% frozen_tokens(Name, Source): Name(Id, TokenIds), fixed before training.
frozen_tokens(q_tok,     tokenize(wp, bookmark_text, [max_tokens(32), truncate(right)])).
frozen_tokens(title_tok, tokenize(wp, folder_title,  [max_tokens(32), truncate(right)])).

axis(token, vocab(wp)).
param(tok_emb, signed).
shape(tok_emb, [token, 64]).
init(tok_emb, normal(0.0, 0.02)).
```

Tokenizing happens once, before training. Token IDs are integers, so
they are data that SWI and the device must agree on exactly. SWI does
not need a tokenizer of its own for this; it reads the stored lists.

### Training part of a loaded model (later)

```prolog
tune(minilm, frozen).                 % frozen | full | lora(Options)
quantize(qwen, nf4).
tune(qwen, lora([rank(8), alpha(16), dropout(0.0), targets([q_proj, v_proj])])).
```

`tune/2` is required for any encoder the student calls during
training. There is no default, in keeping with the spec's rule that
modes are explicit. Quantization is in the spec and not a runner option
because it changes the scores. This is the step D comparison with
`Qwen/Qwen2.5-Coder-0.5B`.

## Proposed goals in the student rule

Each goal gets a SWI definition in `declarative_model_builtins.pl` and
one tensor lowering. `cosine/3` and `clip_log/2` already exist.

| Goal | Meaning | Shape on the device |
| --- | --- | --- |
| `Name(Id, V)` for a declared `frozen_vector` | Look up one vector | gather `[B, D]` or `[B, K, D]` |
| `maplist(Name, Ids, Vs)` for a declared `frozen_vector` | Look up a list | gather `[B, k, D]` |
| `Name(Id, Ts)` for a declared `frozen_tokens` | Look up a token list | padded `[B, L]` plus a mask |
| `param_row(Ps, Name, Id, V)`, `param_rows(Ps, Name, Ids, Vs)` | Rows of a learned table | gather |
| `vec_add/3`, `vec_scale/3`, `dot/3`, `l2_normalize/2`, `matvec/3` | Vector arithmetic | elementwise or matmul |
| `attend(V, Keys, Tau, Ws)` | `softmax(cosine(V, Key) / Tau)` over the keys | `[B, k]` |
| `weighted_sum(Ws, Vs, V)` | `Σ w · v` | `[B, D]` |
| `mean_rows(Rows, V)` | Mean of the rows | masked mean |

A loaded tensor parameter appears in `Ps` as `Name-rows(Pairs)` with
`Pairs` a list of `Id-Vector`. `Ps` is still passed explicitly, so no
global state decides which values are in use.

The generator must also inline a non-recursive helper rule that takes
`Ps`, such as `text_vec/3` below. Today it accepts exactly one
`student_logit/4` clause and no helpers.

## The four steps

### A. Frozen vectors

The existing two-expert student, with `embedding/2` and
`title_embedding/2` declared as `frozen_vector/2` and the expert bodies
lowered. The two strengths are still the only parameters. Check that
the device's cosine and logit match SWI on the same candidates.

### B. Frozen vectors plus learned per-node vectors

This is the simplest form of "a layer that mixes the top-k nearest
nodes". It is one option, not a decision:
[Options for the mixing layer](#options-for-the-mixing-layer) lists the
others. Each folder has a frozen vector and a learned one. A
new bookmark has no learned vector, so it borrows one: a weighted mean
of the learned vectors of the `k` folders nearest to it.

```prolog
student_logit(Ps, Q, C, S) :-
    q_vec(Q, Fq),
    neighbors(Q, Ns),
    maplist(title_vec, Ns, Keys),
    attend(Fq, Keys, 0.1, Ws),               % weights over the neighbors
    param_rows(Ps, node_vec, Ns, Us),
    weighted_sum(Ws, Us, Uq),                % the query's borrowed vector
    vec_add(Fq, Uq, Vq),
    title_vec(C, Fc),
    param_row(Ps, node_vec, C, Uc),
    vec_add(Fc, Uc, Vc),                     % frozen plus learned
    cosine(Vq, Vc, Cos),
    clip_log(Cos, L),
    memberchk(w_embed-W, Ps),
    S is W * L.
```

- **The learned vectors are added, not blended by a learned weight.**
  With `init(node_vec, zeros)` the model starts exactly at step A, which
  gives a check: scores at step 0 equal the frozen baseline.
- A blend `(1 − a) · frozen + a · learned` with `a` and the table both
  starting at zero has a zero gradient for both and would never move.

### C. A tokenizer with learned embeddings

A bag of learned token vectors, written as an ordinary rule:

```prolog
text_vec(Ps, Toks, V) :-
    param_rows(Ps, tok_emb, Toks, Rows),
    mean_rows(Rows, M),
    l2_normalize(M, V).

student_logit(Ps, Q, C, S) :-
    q_tok(Q, Tq),      text_vec(Ps, Tq, Vq),
    title_tok(C, Tc),  text_vec(Ps, Tc, Vc),
    cosine(Vq, Vc, Cos),
    clip_log(Cos, L),
    memberchk(w_embed-W, Ps),
    S is W * L.
```

- SWI averages over the real tokens. The device pads to a fixed length,
  so its mean must use the mask. That is a named check.
- `init(tok_emb, from(weights(minilm), 'embeddings.word_embeddings.weight'))`
  starts from MiniLM's own token table when the tokenizer is MiniLM's.
- Moving from this to transformer layers means `arch/2` with
  `weights(Name, init(...))` and `tune(Name, full)`.

### D. A small language model with QLoRA

`encoder/2` with `pooling(last_token)`, `weights/2` from the
checkpoint, `quantize/2` and `tune(_, lora(...))`. The adapter weights
are fitted tensors like any other. Dropout starts at zero so that the
step-for-step CPU baseline in #4474 still applies.

## Options for the mixing layer

Step B above is already attention in a narrow sense: the weights are a
softmax over cosines, the keys are the folders' frozen title vectors,
and the values are learned corrections that start at zero. The options
below widen it. None is chosen yet.

### A top-k attention layer with its own keys and values

The layer gets its own table of slots. Each slot has a learned key and
a learned value, and the value is expected to stay close to its key. A
query's frozen vector selects the `k` best-matching keys, and the
output mixes that frozen vector with the attended values. **The frozen
vector in the mix is what lets the layer handle an item it has never
seen.**

```prolog
axis(slot, range(256)).                 % new: an axis that is not an ID set
param(attn_key, signed).     shape(attn_key, [slot, dim(minilm)]).
param(attn_val, unit_rows).  shape(attn_val, [slot, dim(minilm)]).

query_vec(Ps, Q, Vq, Ws, Vals) :-
    q_vec(Q, Fq),
    param_top_k(Ps, attn_key, Fq, 8, Slots),   % new goal; ties by slot
    param_rows(Ps, attn_key, Slots, Keys),
    attend(Fq, Keys, 0.1, Ws),
    param_rows(Ps, attn_val, Slots, Vals),
    weighted_sum(Ws, Vals, Uq),
    weighted_sum([0.5, 0.5], [Fq, Uq], Vq).    % frozen mixed with attended

student_logit(Ps, Q, C, S) :-
    query_vec(Ps, Q, Vq, _, _),
    title_vec(C, Fc),
    cosine(Vq, Fc, Cos),
    clip_log(Cos, L),
    memberchk(w_embed-W, Ps),
    S is W * L.
```

Decided for this layer. A slot is what the discussion calls an
attention head; it is one key and one value, not a head in the
transformer sense.

- **Routing.** The input embedding is routed by a softmax over the keys
  of its top-k heads. That is `param_top_k/5` followed by `attend/4` in
  the rule above.
- **One head per cluster.** The number of heads is the number of
  clusters, which can be larger than `k`. Each query uses `k` of them.
- **Keys start at the cluster centroids and are then learned.** The
  frozen centroids are not kept as keys after initialization:
  `init(attn_key, from(frozen_vector(slot_centroid)))`.
- **Selection therefore runs on the device**, at every step.
- **Starting configuration: 64 heads, k = 12.** Chosen after two sweeps
  on public data, reported in
  [`prototypes/embedding_student_sweep/`](../../prototypes/embedding_student_sweep/README.md).
  The 256 and 8 in the rule above are illustrative.
- **Heads work on the whole embedding vector**, not on a section of it.
  Every key and value has the encoder's full dimension, as the shapes
  above say.
- **Dimension reduction is optional and separate.** If used, it is a
  fixed projection applied to the frozen vectors before the layer,
  declared as its own `frozen_vector/2` with the smaller dimension. A
  64-dimension MiniLM projection was named in discussion as the one to
  try. I did not find it in this repository, so it is not linked here.

What this changes relative to step B:

- **New predicates:** `axis(Name, range(N))` and the goal
  `param_top_k/5`.
- **The selected slots change during training**, because the keys are
  learned. `neighbors/2` can no longer be computed once on the host.
  Top-k runs on the device at every step, and the checks must compare
  the selected slots as integers, step for step.
- **Selection gives no gradient to a key that was not selected.** A
  slot that never enters any query's top-k never trains. This is one
  reason the initialization below matters.
- **Values are full vectors, not corrections**, so the model no longer
  starts exactly at step A. The step-0 check against the frozen
  baseline is lost unless the mixing weight starts at zero, and a
  learned mixing weight starting at zero needs nonzero values to have a
  gradient. The 0.5 above is a placeholder for that choice.
- The number of slots is a new setting. One slot per folder reduces to
  a variant of step B.

### A soft constraint for diversity

The aim is that the values a query attends to are not near-copies of
each other. **Decision: try the off-diagonal Gram penalty first.** The
condition number is the documented alternative. The three candidates,
most expensive first:

| Penalty | On what | Cost per query | SWI reference |
| --- | --- | --- | --- |
| Condition number of the chosen values `[k, D]` | values | an SVD of a `k × D` matrix | No simple exact one. Replay, or a small SVD written for the fixture. |
| Sum of squared off-diagonal Gram terms of the chosen, normalized values | values | `k²` dot products | Exact |
| Entropy bonus on the attention weights | weights | `k` terms | Exact |

- **The entropy bonus is a different constraint from the other two.**
  It spreads the weights across the chosen slots. It does not make the
  chosen values differ. Equal weights over eight identical values
  maximize it.
- The condition number has an unstable gradient when the smallest
  singular value approaches zero or two singular values coincide. The
  log of the condition number, or a floor on the smallest singular
  value, would be needed.
- The Gram penalty is zero exactly when the chosen values are mutually
  orthogonal, which is the well-conditioned case with equal norms. It
  is the one to try first: it is cheap, and SWI can check it exactly.
- The condition number stays available as `cond_number/2` behind the
  same `student_term/4` interface, so switching is a change to one rule
  and one objective term.

The objective can only see logits today. A penalty on the values or
weights needs a second kind of student output:

```prolog
% student_term(Ps, Q, Name, X): one extra scalar per query.
student_term(Ps, Q, value_overlap, X) :-
    query_vec(Ps, Q, _, _, Vals),
    gram_offdiag(Vals, X).
student_term(Ps, Q, attention_entropy, H) :-
    query_vec(Ps, Q, _, Ws, _),
    entropy(Ws, H).

objective(
    kl(teacher_logit, student_logit,
       temperature(1.0), reduction(mean_over_queries))
  + l2(0.01, [w_embed])
  + mean_over_queries(0.1,  value_overlap)       % penalty
  - mean_over_queries(0.01, attention_entropy)   % bonus
).
```

`student_term/4` keeps the penalty a Prolog rule that SWI evaluates,
and the coefficients stay in the hashed `objective/1` term.
`cond_number/2` would be a further goal alongside `gram_offdiag/2` and
`entropy/2`.

### Initialization: centroids, then free training

**Decided.** The cluster centroids are only the starting point. Keys
and values both start there and then train freely. The soft diversity
penalty, not a fixed anchor, is what keeps the heads apart.

```prolog
% The starting point: one unit-length centroid per head.
frozen_vector(slot_centroid, rule).            % or a stored table

init(attn_key, from(frozen_vector(slot_centroid))).
init(attn_val, from(frozen_vector(slot_centroid))).

% The alternative: random, with the run's seed.
init(attn_key, normal(0.0, 0.02)).
init(attn_val, unit(normal(0.0, 0.02))).
```

- **Each value is its own unit-length vector.** `unit_rows` is a new
  constraint for `param/2`, next to `nonneg` and `signed`. It is
  enforced by rescaling each row to length one after every update, as
  `nonneg` is enforced by a clamp. A row of zeros is an error.
- **The centroid table must itself be unit length**, or loading `init`
  fails the constraint. The mean of unit vectors is shorter than one,
  so the centroids are rescaled when the table is built. The length a
  loose cluster's centroid had is given up.
- **The centroid table is used for initialization only.** No rule reads
  it during training, so it does not need to be resident on the device.
- **Same frame.** Values start as centroids of frozen embeddings and
  are mixed with a frozen query vector, so everything stays in the
  encoder's space.
- **A defined starting point.** At step 0 the scores are a function of
  frozen data only.
  - This is not yet identical to step A: the query vector is already
    mixed with nearby centroids.
  - To start exactly at step A, make the mixing weight a parameter that
    starts at zero. The values are nonzero, so that weight has a
    gradient and moves first.
- **Keys and values start equal and then separate.** Nothing ties a
  head's value to its key after step 0.
- **Key length does not matter**, because `attend/4` uses the cosine.
  Keys are declared `signed`. Declaring them `unit_rows` too would stop
  their lengths drifting and costs nothing in scores.
- **Centroids need no new initializer.** Clustering is done before
  training and its result is a frozen table with a manifest. The
  clustering method, its seed and which vectors it clusters (folder
  titles, folder contents or training queries) belong in that
  manifest. With one head per folder, the demo's `content_centroid/2`,
  rescaled, already is this table.
- **Centroid keys mean every head starts near some data**, which
  addresses the untrained-head problem above. Random keys in 384
  dimensions start nearly orthogonal to every query, so which heads get
  selected first is close to arbitrary.

**Rejected: a fixed anchor.** An earlier draft kept each centroid
frozen and defined the value as that centroid turned by a learned
rotation in one plane (`rotate_toward/4`, one direction and one angle
per head). It was dropped in favour of free training. It remains the
form to return to if values drift too far, because the angle measures
the drift directly.

### The Gram penalty on keys: margin form

**Decided.** The keys get a Gram penalty too, in a margin form: a pair
of keys is penalized only where its cosine exceeds a threshold of about
0.9.

- **Why it is needed.** This is a shallow top-k attention network that
  extends frozen embeddings. The keys train freely, and with so few
  layers nothing later in the model can separate two heads that have
  drifted onto the same cluster.
- **Why a margin.** Centroids of real clusters are not orthogonal, and
  should not be: neighbouring clusters have similar centroids. A
  penalty on every squared cosine pushes all heads toward right angles.
  At most `D` vectors can be mutually orthogonal, so with more heads
  than dimensions it cannot reach zero, and it works against the layout
  of the data. The margin form says only "no two heads on the same
  cluster".

```prolog
% gram_margin(Vectors, Threshold, X): sum over pairs of
% max(0, cosine - Threshold)^2.
student_term(Ps, Q, key_overlap, X) :-
    q_vec(Q, Fq),
    param_top_k(Ps, attn_key, Fq, 8, Slots),
    param_rows(Ps, attn_key, Slots, Keys),
    gram_margin(Keys, 0.9, X).
```

The threshold is a constant in the rule, so it is covered by the spec
hash. `gram_margin/3` is a new goal next to `gram_offdiag/2`. Whether
the penalty on the values also takes the margin form is not decided.

**Still open: which pairs.** The rule above covers the `k` keys chosen
for each query. The other choice is all heads.

| Where | Pairs per step | How it is declared |
| --- | --- | --- |
| The `k` keys chosen for each query | `k²` per query | a `student_term/4` rule, as above |
| All heads | `M²` for `M` heads, once per step | a table-level term in `objective/1`, like `l2/2` |

- **Chosen keys only** is cheap and targets the pairs that matter:
  heads selected together are the ones closest to the same query.
- **All heads** also separates heads that are never selected together,
  but it is the only place `M²` appears.

## After the mixing layer: the training objective

The steps after the mixing layer (C and D) change what the student
reads. None of them changes what it is trained toward. This section
lists the options for that. **They are options, not decisions.**

### What every step uses today

From `filing_spec.pl` and the
[model spec](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md), section 4:

- The teacher's score for a candidate folder is minus its tree distance
  in hops to the true folder.
- The loss is the KL between the softmax of the teacher's scores and
  the softmax of the student's, over all candidate folders, plus L2 on
  the scalar weights.
- **The LCA is already in this target.** On a tree,
  `hops(a, b) = depth(a) + depth(b) − 2 · depth(LCA(a, b))`. Training on
  hops is training on the LCA distance.

### Options

| Option | What changes in the Prolog | Source |
| --- | --- | --- |
| Another graph distance as the teacher | Only the body of `teacher_logit/3`. No new predicate: the teacher runs offline and may call anything. | [Expected-distance proposal](EXPECTED_TREE_DISTANCE_PROPOSAL.md), "3. The distance is pluggable" |
| Expected hops as the loss | A second form of `objective/1`, and a cost predicate such as `teacher_cost(Q, C, D)`. `dm_objective/4` accepts exactly one form today. | Expected-distance proposal, "Training signal"; model spec, "Two objectives that are easy to confuse" |
| A second output for an auxiliary target | A second student output and its target, for example `student_output(Ps, Q, C, Name, X)` and `teacher_target(Q, C, Name, Y)`, with a term in `objective/1`. | Not in an existing doc |
| Distances as inputs to the score | A goal that reads the student's own first-pass probabilities over the whole candidate list. `student_logit/4` scores one candidate at a time and cannot express that today. | Expected-distance proposal, "8. Combining experts with fuzzy logic" (marked there as an idea) |

Notes on each:

- **Another distance.** Effective (Laplacian) resistance is the one
  discussed. On a tree it equals the hop distance, so it gives the same
  teacher. It differs only once folders have more than one parent,
  where it is lower than the up-then-down distance. That is worked out
  in `TREE_DISTANCE_POTENTIALS.md` on draft
  [#4471](https://github.com/s243a/UnifyWeaver/pull/4471), which is not
  on `main`.
- **Expected hops**, `Σ p(C) · hops(C, G)`. It is linear in the
  student's probabilities, so it is smallest when all mass is on one
  folder. Both source docs warn that it rewards confidence and does not
  calibrate, and suggest mixing it with cross-entropy and keeping a
  cross-entropy-only arm as the baseline.
- **An auxiliary target such as LCA depth.** Hops add together two
  things: how deep the shared ancestor is, and how deep the true folder
  is. Predicting the LCA depth for each candidate asks for the first
  one separately. It needs a second set of weights reading the same
  query vector, and a loss for a number (squared error) alongside the
  KL.
- **Distances as inputs.** The student cannot see the true folder, so a
  distance to it can never be an input. A distance feature must be
  measured to folders the student can see. The source's `near_tree`
  does this: the expected distance from a candidate to the folders the
  student already rates highly, `E(C) = Σ_j p_j · hops(C, j)`. Next to
  it the source lists `near_embed`, "a fitted logistic of the cosine",
  and `likely`, "the softmax or a per-folder logistic model".
  - It makes scoring two passes: scores, then probabilities, then the
    feature, then the final score.
  - It needs a distance between every pair of candidates. With all
    folders as candidates that is an `N × N` table, which ties it to
    the open question about shortlists.
  - Whether the gradient flows back through the first-pass
    probabilities has to be stated in the spec.

## Layer vocabulary: what can be written today

A check of which building blocks for a stacked routing network the
spec can express. "Expressible" here means: it can be written as rules
in a spec, `declarative_model_spec.pl` evaluates it in SWI, and a
hand-written JAX version agrees with SWI on values and gradients. It
does not mean generated code.
[`prototypes/embedding_student_sweep/`](../../prototypes/embedding_student_sweep/)
holds the goals (`proposed_builtins.pl`), a two-block spec that uses
all of them (`layers_spec.pl`) and the check.

| Building block | Status | Goals |
| --- | --- | --- |
| Top-k routing with softmax weights | Already expressible | `param_top_k/5`, `attend/4` |
| Top-k routing with per-head sigmoid gates | **Added** | `route_logits/4`, `sigmoid/2`, and a per-head bias table read with `param_rows/4` |
| Margin penalty on keys | Already expressible | `gram_margin/3` in a `student_term/4` rule |
| Margin penalty on gate pre-activations | **Added** | `abs_hinge_sq/3` in a `student_term/4` rule |
| Two-layer MLP with GELU | **Added** | `param_matrix/3`, `param_vec/3`, `matvec/3`, `gelu/2` |
| SwiGLU feed-forward | **Added** | `silu/2`, `vec_mul/3`, three matrices |
| Residual connection | Already expressible | `vec_add/3` |
| RMSNorm | **Added** | `rms_norm/4` |
| LayerNorm | **Added** | `layer_norm/5` |
| Renormalising after the mix | Already expressible | `l2_normalize/2` |
| Mixing weight that starts at zero | Already expressible | a scalar `param/2` with `init(Name, 0.0)`, one per block |
| Two stacked blocks | Already expressible | each block is a rule; the second takes the first's output |

Details of what was added:

- **Softmax and sigmoid differ in one line.** `route_logits/4` gives
  `cosine / temperature` for the chosen keys. `softmax/2` turns those
  into weights that sum to one. `sigmoid/2`, after adding a learned
  bias per head, gives independent gates that need not sum to one.
  `attend/4` is `route_logits/4` followed by `softmax/2`.
- **`gelu/2` is the exact form**, `x · (1 + erf(x / √2)) / 2`, not the
  tanh approximation. A generated target must use the same one.
- **SwiGLU** is `Wo · (silu(Wg · x) ⊙ (Wl · x))`, with no biases.
- **The epsilon of each norm is an argument**, so it is in the spec.
- **The penalty on gate pre-activations is my reading of the request:**
  `Σ max(0, |z| − margin)²`, which keeps gates out of the flat ends of
  the sigmoid. If a different form was meant, only that one rule
  changes.

What cannot be expressed yet, and why:

- **N identical layers written once.** A parameter name must be an
  atom, so each block's parameters are separate names (`key1`, `key2`)
  and each block is its own rule. A stack of N needs either compound
  names such as `key(L)` or a layer axis on the shape.
- **Any of this as generated code.** `declarative_model_torch.pl`
  accepts scalar parameters, frozen experts and one arithmetic
  expression. The blocks run in the SWI reference and in hand-written
  JAX only.
- **Loading tensor parameters.** `dm_load_params/3` accepts numbers
  only, so the check builds the parameter list itself.
- **The new constraint and the extra terms.** `check_declarations`
  rejects `unit_rows`, and `dm_loss/3` does not read `student_term/4`.
  The check adds the penalty terms to the loss itself.
- **Dropout**, or anything else random inside the forward pass.
- **Attention between tokens.** The routing here sends one vector to a
  few heads. Tokens attending to each other is a different operation
  and is not covered.

Result of the check (`check_layers.pl`, `check_layers.py`), on the
synthetic 15-folder, 24-item demo fixture with synthetic parameters:
logits, per-item KL, both penalty terms and the total agree with SWI to
1e-13 or better, and JAX gradients agree with SWI central differences
to 4e-10 at 17 points, at least one in every parameter of both blocks.
The key penalty is nonzero for 8 items and the gate penalty for all 24.
Nothing was trained with these blocks.

## What SWI can still check

The spec's rule is that SWI evaluates the model exactly. That holds for
steps A to C and stops at step D and at any `arch/2` encoder.

| Part | SWI's role |
| --- | --- |
| Cosine, mixing, bag of tokens, the loss | **Exact reference**, as today, on a small fixture |
| Frozen vectors and token lists | SWI reads the stored table. It does not run the encoder. The manifest ties the table to the declared encoder. |
| Random initial values | SWI reads the values the run reports. It does not reproduce the device's random numbers. Same answer as #4474's open question. |
| An `arch/2` encoder or a language model | **Replay.** The framework on CPU is the reference for the encoder. SWI takes its output vectors and checks everything after them: candidates, scores, loss. |
| Gradients of a tensor parameter | Central difference on a sample of entries, not on all of them |

## Where each setting belongs

Using #4474's question: does changing it change the fitted values?

| Setting | Belongs in |
| --- | --- |
| Model, revision, pooling, prefixes, normalization, token limit, quantization, adapter rank, `k`, the tie rule, shapes, initializer distribution | The spec |
| Seed for random initial values, which run to start from | The run request |
| Cache directory, encode batch size, table uploaded or encoder on device, device | Runner and build options |

The resident arrays in #4474 change accordingly: the `[Q, K]` expert
arrays are replaced by vector tables `[queries, D]` and `[folders, D]`,
the neighbor table `[Q, k]`, and the learned tables.

## Verified in this session

With SWI-Prolog 9.0.4, using `declarative_model_spec.pl` from `main`
and the demo's synthetic 8-dimensional vectors in place of an encoder:

- The declarations and rules shown above were read by `dm_read_spec/2`,
  with placeholder atoms for revisions and hashes.
- Step B and step C were instantiated with `dm_instantiate/3`, and
  `dm_loss/3` evaluated both, with the goals they call defined in
  ordinary Prolog. `dot/3` and `matvec/3` were not exercised.
- Step B with `node_vec` at zero gave the same logits as the frozen
  cosine alone (maximum difference 0) on 24 queries and 15 folders.
- A central difference on 30 entries of `node_vec` at zero was nonzero
  for every entry, so the additive form does start to learn.
- `neighbors/2`, with `k = 4`, gave one list of four unique folders for
  every query.

- The attention-layer option, with keys and values both set to the
  demo's `content_centroid/2` (the identity rotation) and `k = 4`, was
  read and evaluated the same way, as were the `value_overlap` and
  `attention_entropy` terms. On that fixture the mean Gram penalty was
  3.41 of a possible 6, so values that start as copies of nearby
  centroids do start out overlapping. `dm_loss/3` does not read
  `student_term/4`, so the extended objective was parsed but not
  evaluated as a whole. The condition number was not computed.
- Keys and values both set to the demo's centroids rescaled to unit
  length, `k = 4`: the loss evaluated, and the Gram penalty on the
  chosen keys equalled that on the chosen values (3.41 of 6), as it
  must while the two tables are equal. Over all 105 pairs of the 15
  heads the mean squared cosine was 0.35, and 13 pairs had a cosine
  above 0.8. So on this synthetic 8-dimensional fixture the centroids
  start far from orthogonal. Whether real MiniLM centroids do is not
  known.
- The margin penalty at threshold 0.9 on the same starting point: 4 of
  the 105 pairs were above the threshold, and the chosen-keys form was
  nonzero for 12 of the 24 queries. So on this fixture the penalty is
  small but active from step 0.
- The rejected fixed-anchor form was evaluated with keys at the centroids, which is
  the learned keys' starting point, `k = 4` and a fixed non-random
  direction per slot. Nothing was trained, so keys that have moved away
  from the centroids were not exercised. At angle zero every value
  equalled its centroid and the loss equalled that of the previous
  item. At angle 0.7 every value kept its length and made that angle
  with its centroid, to rounding. A central difference in the angle at
  zero was nonzero for all 15 slots.

Not verified: no embedding model was loaded, no tokenizer was run, no
code was generated and nothing ran on a GPU. None of the objective
options in "After the mixing layer" was parsed or run. The harness is
not part of this PR.

## Order of work

1. `frozen_vector/2`, the table manifest and a reader. Export real
   MiniLM vectors and run the existing demo on them.
2. Lower the expert bodies (gather, cosine, `clip_log/2`). Step A.
3. `shape/2`, `axis/2`, initializers and tensor `fitted/3`, in the SWI
   reference first. Both of the next two items need this.
4. **Either** the mixing layer (step B): `neighbors/2` or
   `param_top_k/5`, `attend/4`, `weighted_sum/3`, and whichever options
   above are chosen.
5. **Or** the tokenizer first (step C): `tokenizer/2`,
   `frozen_tokens/2`, `mean_rows/2` and helper-rule inlining.
6. `arch/2`, `tune/2`, `quantize/2`. Step D.

**Steps B and C do not depend on each other.** After step A, step C can
be done first and step B skipped or left for later. C needs the tensor
parameters of item 3, row lookup and the masked mean. It needs no
neighbors, no top-k and no attention. Trying the other encoders (e5,
nomic, ModernBERT, BERT) is a contract change at step A and does not
wait for either.

Items 2 onward depend on the loop in #4474 and on the GPU stack landing.

## Open questions

- **Gram penalty on the keys.** Margin form is decided. Still open: the
  chosen keys or all heads, the exact threshold, and whether the
  penalty on values takes the margin form too.
- **The training objective after the mixing layer.** Which, if any, of
  the four options above to try, and in what order.
- **How the clusters are made.** The number of heads is the number of
  clusters, so the clustering method, its seed and which vectors it
  clusters now set the size of the layer.
- **Smaller details.** Are keys `unit_rows` as well? Does
  the mixing weight start at zero, so the model starts exactly at step
  A? Is step B as first written still wanted as a simpler baseline?
- **B or C first** after step A.
- **Which nodes have learned vectors?** Folders only, or bookmarks that
  are already filed as well?
- **Mixing temperature.** A constant in the rule (0.1 above) or a
  `nonneg` parameter?
- **Which e5.** The repository uses both `e5-small-v2` and
  `e5-base-v2`. The small one matches MiniLM's 384 dimensions.
- **Regularizing a table.** `l2(Lambda, Names)` over a tensor would sum
  every entry. Is that the wanted penalty for `node_vec`?
- **Candidates on real data.** All folders as candidates will not
  scale. The shortlist is the spec's open question 4 and is not
  addressed here.
- **Fitted tensor format.** `safetensors` is assumed. `.npy` would also
  do.
