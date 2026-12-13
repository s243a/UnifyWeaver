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

This is my reading of "a layer that mixes the top-k nearest nodes",
to be confirmed. Each folder has a frozen vector and a learned one. A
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

Not verified: no embedding model was loaded, no tokenizer was run, no
code was generated and nothing ran on a GPU. The harness is not part of
this PR.

## Order of work

1. `frozen_vector/2`, the table manifest and a reader. Export real
   MiniLM vectors and run the existing demo on them.
2. Lower the expert bodies (gather, cosine, `clip_log/2`). Step A.
3. `shape/2`, `axis/2`, initializers and tensor `fitted/3`, in the SWI
   reference first.
4. The vector goals and `neighbors/2`. Step B, then the other encoders
   as contract changes only.
5. `tokenizer/2`, `frozen_tokens/2` and helper-rule inlining. Step C.
6. `arch/2`, `tune/2`, `quantize/2`. Step D.

Steps 2 onward depend on the loop in #4474 and on the GPU stack landing.

## Open questions

- **Is step B the layer you meant?** The alternative reading is that
  the learned vector of a *folder* is also smoothed over its neighbors.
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
