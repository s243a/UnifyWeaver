# A Qwen Coder Encoder for the Filing Student: Local First, Colab Deferred

**Draft** · 2026-12-14 · Design only. Nothing here is implemented.

**Builds on:** the [model spec](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md)
(#4451), the resident training loop in draft
[#4474](https://github.com/s243a/UnifyWeaver/pull/4474)
(`RESIDENT_TRAINING_LOOP_PROPOSAL.md`), the embedding-student
predicates in draft [#4478](https://github.com/s243a/UnifyWeaver/pull/4478)
(`EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md`), and the Colab notes in
[WAM_CIRCUIT_ENCODER_PROPOSAL.md](WAM_CIRCUIT_ENCODER_PROPOSAL.md).

It changes no code and nothing in the GPU stack (#4466 → #4470). It
proposes these extensions to #4474 and #4478:

- `encoder/2` options: `layer/1`, `final_norm/1`, `padding/1`, an
  end-of-text rule, `normalize(center_then_l2)` with a fixed centering
  vector per role;
- a `roles/1` option inside `tune(_, lora(...))`, and a quantization
  field in the frozen-table manifest;
- an AdamW term for `optimizer/2`, with separate learning rates for the
  adapter and the student parameters;
- a third disjoint query set, `validation_query/1`, made by the data
  provider beside `train_query/1` and `heldout_query/1`;
- a **sampler-only export**: the `[steps, B]` int32 row sequence for a
  seed, hashed, without a training run. #4474's trace mode is an oracle
  for a small fixture; this is a separate, full-length output.

## Summary

#4478 grows the student in four steps: **A** frozen vectors, **B**
frozen vectors plus learned per-node vectors mixed over the top-k
nearest nodes (or the attention-slot layer with centroid-initialized
keys and values), **C** a tokenizer with a learned embedding table, and
**D** `Qwen/Qwen2.5-Coder-0.5B` with QLoRA. This note works out step D:
how the model plugs in, what runs where, what it costs, and how its
result is compared with the MiniLM and embedding-sweep baselines.

Decisions proposed here:

1. **The initial plan is local only, on the 6 GB GTX 1660 SUPER.** It
   starts with frozen Qwen against frozen MiniLM and the fp16 check.
   Colab work and the full fine-tune are **deferred**. They wait on the
   private-data question and a later decision, and are not part of the
   initial plan. Every T4, L4 or A100 figure below is an estimate only.
2. **Qwen enters first as a frozen encoder.** Its vectors are a
   `frozen_vector/2` table like MiniLM's and run through #4474's loop
   as extended by #4478 step A (the lowered gather and cosine). Pooling
   defaults to #4478's `last_token`; mean pooling, layer and centering
   are ablated on the validation set, never on held-out.
3. **One change at a time.**
   - **Quantization, frozen, before any tuning.** A 2 × 2 grid scores
     the fp16 and NF4 query encoders against the fp16 and NF4 folder
     tables. It locates any NF4 loss on the query side, the candidate
     side, or in the mismatch between them.
   - **Then tuning**, query side only: LoRA on an fp16 base, then QLoRA
     at the same rank and targets. This puts LoRA before QLoRA, which
     departs from #4478's step D (QLoRA only).
   - **Then rank**, rank 8 against rank 64 on the same query and value
     projections. Only after that, widen to all seven projections at
     rank 64.
4. **"QLoRA is good enough" is a non-inferiority rule, fixed up front.**
   A margin `δ` on the increase in held-out KL is declared before any
   QLoRA run. QLoRA passes if the upper bound of the paired-bootstrap
   95 % interval on its KL increase over LoRA-fp16 is below `δ`.
   Held-out KL (teacher match) is the primary metric. Filing accuracy
   and hop cost are secondary metrics, reported alongside it and never
   folded into it.
5. **The first tuned slice adapts the query side only**, declared in the
   spec as `roles([query])`. Candidate folders keep frozen-Qwen vectors.
   Two cheap candidate-side variants come next; the full shared tower
   is gated on them.
6. **Teacher, held-out split and readback rules from #4474 carry over
   unchanged.** The run record gains the fields listed below.
7. **No new placement syntax.** Local versus Colab is which machine runs
   the runner; the device is the existing `--device` runner option.

At 0.5 B parameters QLoRA saves memory at inference, not usefully in
training (about 0.5 GB of weights out of a 1.1–1.9 GB step). Full AdamW
fine-tuning (about 7–8.6 GB of state) does not fit the local GPU.

All memory and time figures are **estimates from arithmetic, to be
replaced by measurements.** The model's shape is taken from its
published configuration and must be checked against the pinned
checkpoint's `config.json` before any number here is used.

## What was checked, and what was assumed

Read for this note:

- #4474: the loop is JAX (`jax.lax.scan` over `--report-every` steps),
  plain SGD first, `batch(sample(train_query, size(8),
  with_replacement))`, teacher `log_softmax(−d/τ)` over int32 distances,
  a disjoint `heldout_query/1` set evaluated at `eval_at` step counts,
  a run record, and "no new placement syntax": device and dtype are
  runner options written to the record. Adam is named as a later
  optimizer term. Resume is excluded from the first slice.
- #4478: `encoder/2`, `weights/2`, `arch/2`, `frozen_vector/2`,
  `neighbors/2`, `tokenizer/2`, `frozen_tokens/2`, `tune/2`,
  `quantize/2`; step D is "`encoder/2` with `pooling(last_token)`,
  `weights/2` from the checkpoint, `quantize/2` and `tune(_, lora(...))`",
  with dropout at zero so #4474's CPU baseline applies. Its sketch:
  `quantize(qwen, nf4)`, `tune(qwen, lora([rank(8), alpha(16),
  dropout(0.0), targets([q_proj, v_proj])]))`. SWI's role at step D is
  replay: it checks everything after the encoder's output vectors.
- The GPU stack: `resident_jax.py` in #4469/#4470 takes `--device
  gpu|cpu` and nothing else about placement. The PyTorch demo on `main`
  (`examples/declarative_model_demo/run_demo.py`, from #4452) takes no
  device option and runs one SGD step.
- `GPU_TREE_DISTANCE_COST_MODEL.md` records the local machine as a GTX
  1660 SUPER (i7-10700KF, WSL), and that the GPU also drives the
  desktop.
- `WAM_CIRCUIT_ENCODER_PROPOSAL.md` already plans a frozen
  Qwen2.5-Coder-0.5B probe on the Colab/Kaggle free tier (T4, 16 GB),
  the last-token versus mean pooling ablation, KerasHub on JAX as one
  way to run Qwen, and "code lives in the repository, not the notebook".
- bitsandbytes 0.51.0 source (`autograd/_functions.py`, `MatMul4Bit`):
  the forward saves only the packed 4-bit weight, and the backward
  dequantizes it again. No dequantized copy is kept for the backward
  pass.

Assumed, not checked here:

- **Model shape** (published configuration): 24 layers, hidden size 896,
  14 query heads and 2 key/value heads of size 64, MLP size 4,864
  (SwiGLU), vocabulary 151,936, input and output embeddings tied, about
  0.49 B parameters.
- **GPU figures** are vendor peak numbers: GTX 1660 SUPER about 5 TFLOPS
  fp32 and nominally 10 TFLOPS fp16 (Turing TU116, no tensor cores;
  whether fp16 matrix multiplies actually run faster than fp32 on it is
  unmeasured); T4 about 8 TFLOPS fp32 and 65 TFLOPS fp16 on tensor
  cores, 70 W; L4 about 121 TFLOPS dense fp16/bf16; A100 about 312
  TFLOPS bf16.
- **Colab tiers**: free tier gives a T4 with 16 GB when available, with
  session limits; paid tiers add L4 (24 GB) and A100 (40 GB). Check the
  current offering before planning a run; it changes.
- **Library support**: bitsandbytes NF4 kernels on compute capability
  7.5 (both the 1660 SUPER and the T4); PyTorch running bf16 on 7.5 by
  emulation, slowly, usable only as a reference. To be confirmed on the
  actual machines.
- **Frameworks**: to our knowledge `transformers` has no Flax
  implementation of the Qwen2 architecture, so a JAX encoder means
  KerasHub on JAX or a hand port.

## How Qwen plugs in

### The contract

Qwen is a causal decoder, not a sentence encoder. Nothing in the
checkpoint says how to turn hidden states into one vector, so every
choice is declared in `encoder/2` and covered by `dm_spec_hash/2`, as
#4478 requires:

```prolog
% Sketch. pooling(last_token) is #4478's step D default; the rest are
% proposed starting points, not settled.
encoder(qwen, [dim(896), layer(last), final_norm(true),
               pooling(last_token), eos(append), padding(right),
               normalize(center_then_l2), max_tokens(64), truncate(right),
               prefix(query, ''), prefix(document, '')]).
weights(qwen, checkpoint(hf('Qwen/Qwen2.5-Coder-0.5B'),
                         [revision(Commit), sha256(Hash)])).
tokenizer(qwen_bpe, checkpoint(hf('Qwen/Qwen2.5-Coder-0.5B'),
                               [revision(Commit), sha256(Hash)])).
```

What the options mean:

- **Pooling.** `last_token` (the declared default) or `mean` over
  non-padding tokens. In a causal model the early tokens have not seen
  the rest of the text, so mean pooling mixes partial views; the last
  token has seen everything but also carries its prediction of the next
  token. Untuned, mean pooling often does better; once tuned, last-token
  with an appended end-of-text token often does. So the choice is made
  separately for frozen and tuned runs, or both are carried. A
  position-weighted mean is a third candidate. Pooling, centering and
  normalization run in fp32 whatever the model's dtype.
- **Layer and final norm.** `layer(last)` or a middle layer; the WAM
  encoder proposal notes middle layers are often better features. The
  library's per-layer hidden states are taken **before** the final
  RMSNorm, while its last hidden state is **after** it, so
  `final_norm/1` says which is meant.
- **`last_token` needs the padding side and the end-of-text rule.**
  With right padding the last real token is at `length − 1`. Whether the
  tokenizer appends an end-of-text token by default is to be checked;
  `eos(append)` makes it explicit.
- **Centering.** Hidden states of decoder language models are often
  anisotropic: cosines between unrelated texts are high and close
  together. `clip_log(cos)` and `attend(V, Keys, 0.1, Ws)` both assume
  cosines spread out. `center_then_l2` subtracts a mean vector computed
  on training texts only, stored with a hash in the table manifest, then
  normalizes. The proposal is one mean per role (query, document). The
  means stay fixed at the base model's values during tuning. Whether
  centering is needed is a measurement: the spread of frozen-Qwen
  cosines on real titles, against MiniLM's.
- **Prompt template.** e5 and nomic get their trained prefixes. Without
  any template, frozen Qwen is handicapped. One fixed template, such as
  an instruction before the text that asks for a summary in the last
  token, is a candidate in the ablation. It goes in `prefix/2`, so it is
  a contract change like e5's `query: `.
- **No language-model head.** The encoder loads the base model without
  the output projection. The `[tokens, 151936]` logits are never
  computed; at 64 tokens they alone would be about 39 MB per sequence in
  fp32.

### The four modes

| Mode | `tune/2` / `quantize/2` | Where the encoder runs | Trainable |
| --- | --- | --- | --- |
| Frozen | `tune(qwen, frozen)` | Offline, once: a `frozen_vector/2` table | Only the student above it |
| LoRA | `tune(qwen, lora([..., roles([query])]))` | In the training step | Adapters plus the student |
| QLoRA | as LoRA, plus `quantize(qwen, nf4)` | In the training step | Adapters plus the student |
| Full (**deferred**) | `tune(qwen, full)` | In the training step | Every encoder weight plus the student |

The student rule above the encoder stays the same in all four: the
two-strength step A rule, or whichever step B or slot-layer form was
chosen for MiniLM. Only the source of `q_vec` (and, for the shared
tower, `title_vec`) changes.

`tune(qwen, full)` must say whether the tied token embedding
(136.1 M values) trains. Training it adds a dense gradient and AdamW
state over the whole vocabulary, about 2.2 GB, for tokens that mostly
never occur. **Proposed: frozen embedding**, written as
`full([freeze([embed_tokens])])`. The full fine-tune is deferred; this
is part of open question 15.

### Query side only, and the candidate side

The roles are declared, not a runner choice, because they change the
fitted values (#4474's rule):

```prolog
tune(qwen, lora([rank(8), alpha(16), dropout(0.0),
                 targets([q_proj, v_proj]), roles([query])])).
frozen_vector(title_vec, encode(qwen, document, folder_title)).
```

`encode(qwen, ...)` in `frozen_vector/2` means the **base** weights
under the declared `quantize/2`. Under QLoRA, the candidate table, the
centering vectors and any slot centroids therefore come from NF4 Qwen,
and the table manifest gains a quantization field. LoRA-fp16 and QLoRA
use different candidate tables by default.

**The frozen quantization grid.** Before any tuning, the frozen student
is scored in all four combinations:

| Query encoder \ folder table | fp16 table | NF4 table |
| --- | --- | --- |
| fp16 | baseline | candidate side alone |
| NF4 | query side alone | both (QLoRA's default) |

A loss in only the off-diagonal cells, with "both" close to baseline,
points at the mismatch between the two sides rather than at either
side. The same non-inferiority rule and margin as for tuned QLoRA (see
[comparison](#comparing-against-minilm-and-the-embedding-sweep)) decide
whether each cell's loss counts. The grid's results choose QLoRA's
candidate table: if only the query side loses, QLoRA may keep the fp16
folder table, which is then declared with its own quantization field.
The grid needs a frozen-table source that can name the quantization
independently of `quantize/2`, such as
`encode(qwen, document, folder_title, [quantize(none)])`. That is a
small extension of #4478's `encode/3` form.

Ways to handle the candidate side when the encoder trains:

| Variant | Candidate vectors | Extra cost per step | Exact? |
| --- | --- | --- | --- |
| **Query side only** (first) | frozen table | none | Yes |
| Query side plus #4478 step B on candidates | frozen table plus learned `node_vec` | a table lookup | Yes |
| Shared tower, stop-gradient candidates | adapter applied, no gradient | a no-grad forward over distinct candidates | Yes, no staleness |
| Shared tower, full gradient | adapter applied, with gradient | forward and backward over distinct candidates | Yes |
| Shared tower, cached | re-encoded every `R` steps | amortized | No: stale between refreshes |

- Query-side-only can fail for reasons that have nothing to do with
  Qwen: raw frozen vectors of 16-token folder titles may not separate
  the folders. The two cheap variants address that first. **The full
  shared tower is gated** on either query side plus `node_vec` beating
  frozen, or a frozen-table check showing the candidates are not
  separable.
- The distinct candidates per step are at most `min(B · K, folders)`.
  The cost figures below use the worst case, all distinct.
- A cached tower's refresh must be tied to the step count, not to
  `--report-every`, or #4474's reporting rule breaks.
- The tuned modes need the query texts' token IDs resident: an int32
  `[Q, 64]` table plus lengths, through #4478's `frozen_tokens/2` with
  the Qwen tokenizer.

### Relation to options 1, 2 and 3

The discussion's numbering maps onto #4478's steps: **option 1** is
step A (frozen vectors), **option 2** is step B (frozen plus learned
per-node vectors mixed over the top-k), **option 3** is step C (own
tokenizer and learned token table). Qwen touches each:

- **Option 1.** Frozen Qwen is one more encoder in the sweep, at
  dimension 896, with the contract options above.
- **Option 2 and the slot layer.** Both take frozen vectors at any
  dimension. With Qwen, `node_vec`, `attn_key` and `attn_val` are
  `[_, 896]`. Slot centroids come from clustering frozen-Qwen
  (centered, unit-length) vectors, rescaled to unit length as #4478
  requires. LoRA's second matrix starts at zero, so step 0 is the
  frozen configuration.
  - **Risk.** #4478 argues that everything stays in the encoder's frame
    because keys, values and candidates all come from frozen vectors.
    Once the query adapter moves the query vectors while the candidate
    table stays frozen, that argument no longer holds. The keys and
    values train, but the folder vectors do not. Watch the cosine
    between a query's tuned and frozen vectors during training.
  - The tuned runner must reproduce `param_top_k/5` (ties by slot), the
    `unit_rows` projection and the `student_term/4` Gram penalty
    exactly (see the checks).
- **Option 3.** Qwen's byte-level BPE tokenizer is a candidate
  `tokenizer/2` for step C. It is trained on code and splits URLs and
  identifiers more usefully than WordPiece. Initializing `tok_emb` from
  Qwen's `embed_tokens` is #4478's `from(weights(qwen), TensorName)`,
  but the full table is 151,936 × 896 = 136 M values, against 11.7 M
  for MiniLM's 30,522 × 384. Restricting it to the token IDs that occur
  in the corpus may need a new `axis/2` form; flagged, not designed
  here. Step C in #4478 is a bag of token vectors. Stacking transformer
  layers on it (the nano-GPT direction) is #4478's later `arch/2` with
  `weights(_, init(...))`, out of scope here.

## What runs where

**Initial plan: everything runs locally.** The Colab column records
where deferred work could go if it is approved later. It is not part of
the initial plan, and no private bookmark data moves to Colab.

**A public subset would unblock the Colab work.** Much of the
Pearltrees data is public. A public-only subset, prepared and marked
public by John (it is not built by this work), could go to Colab. It
would unblock real-data Colab runs and the deferred full fine-tune
check there. The full fine-tune itself stays deferred until dot agrees
to it. Only data whose manifest John has marked public goes to Colab;
the runner refuses anything else.

**Rules for Colab data (dot).**

- **By default only the prepared dataset goes in, by explicit path.**
  A Colab run copies or fetches the prepared dataset file or files by
  path. Mounting Google Drive is an option John can turn on
  (`mount_drive`, off by default); John is fine with Colab reading his
  Drive. With a mount, any code in the notebook, including the agent
  that drives it, can read all of Drive. Sharing a notebook can also
  share its saved outputs, so clear outputs before sharing, or do not
  share it.
- **Who decides what is public.** A separate agent on John's PC builds
  the dataset and verifies what is actually public, rather than
  trusting old flags. It writes `visibility: public` or `private` into
  the dataset's manifest. The runner only takes a path and refuses a
  dataset on Colab whose manifest does not say `public`. There is no
  heuristic privacy detection in the runner.
- **Two models from the same code.** One is trained on public data
  only and can be shared; the other is trained on the full data and
  stays private.
- **Public and private runs are separate.** A model that might be
  released is trained on the public subset only, and its folder labels,
  centroids and teacher tables (tree distances) are built from that same
  public subset. Otherwise private structure enters through the training
  targets even when every title is public. A private run uses the same
  code with a separate dataset and a separate checkpoint and output
  directory. The run record stores the dataset's visibility and
  manifest hash, and a public run checks that its vector, centroid and
  teacher tables carry the same dataset hash.
- **The run record is not a release check.** It shows which inputs a
  run used. It does not by itself make a checkpoint safe to publish.

| Work | Local GTX 1660 SUPER, 6 GB (initial plan) | Colab (deferred) |
| --- | --- | --- |
| Export tables, integer teacher distances, sampler export, SWI checks | **Yes** | Not needed; SWI is not on Colab's image by default |
| Frozen encode, fp16 check, frozen Qwen vs MiniLM | **Yes, first** | — |
| Frozen quantization grid (2 × 2) | **Yes** | — |
| #4474 loop on frozen-Qwen tables | **Yes** | — |
| LoRA (fp16 or fp32 base), QLoRA, rank 8 vs 64 on q/v, query side only | **Yes** | — |
| LoRA rank 64, all seven projections | **Yes**, after rank 8 vs 64 on q/v | — |
| Shared tower with full gradient, realistic `K` | Only with checkpointing, slow; gated | Deferred: T4 or better |
| Full fine-tune (AdamW) | **No**: does not fit | **Deferred**: T4 (fp16 mixed) or L4/A100 (bf16) |

Reasons:

- **Memory rules out the full fine-tune locally.** See the tables below.
  It is deferred, not replaced: the rank question is answered locally
  first (rank 8 vs 64, then all seven projections).
- **Local budget.** The card also drives the desktop, so plan on about
  4.5–5 GB usable, not 6. Under WSL the driver can spill into shared
  system memory instead of failing with out-of-memory, which hides an
  overrun as a slowdown: check peak use against dedicated memory, with
  the system-memory fallback disabled. If JAX and PyTorch share the
  card, run them in separate processes, or set
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, since JAX otherwise
  preallocates most of the memory.
- **Dtype.** The 1660 SUPER and the T4 are both Turing (compute
  capability 7.5): neither supports bf16 in hardware, so the free Colab
  tier does **not** remove the dtype limit; only L4 or A100 runs bf16.
  The checkpoint is published in bf16.
  - The 16-series cards have reported fp16 NaN problems unrelated to any
    one model (other projects disable half precision or add an AMP check
    on them). So the fp16 check runs a **control first: MiniLM in fp16
    against fp32 on the 1660**. A failure there is the card or driver,
    not Qwen.
  - Without tensor cores, fp16 on the 1660 may not be faster than fp32;
    the time table gives the fp16 cells as a range up to the fp32
    figure.
  - QLoRA is exposed through its compute dtype, which must be fp16 or
    fp32 on Turing. Published recipes often set bf16.
  - **Default:** fp16 if the health check (below) passes, fp32 locally
    if it does not. If the deferred Colab work is approved later, its
    reference uses the same dtype as the local LoRA run unless the full
    fine-tune needs bf16 to fit or converge.
- **SWI stays local** in any case. A deferred Colab run would consume
  exported tables (token IDs, frozen candidate vectors, integer teacher
  distances, the sampler export) and return adapter tensors, per-step
  losses and a run record, which SWI checks on return.

### Placement: no new syntax

Nothing in the Prolog names a machine, a GPU model or Colab. The runner
takes `--device gpu|cpu`, as `resident_jax.py` already does (#4469) and
#4474 keeps. Colab is another machine running the same runner from the
repository at a pinned commit. "Table uploaded or encoder on the
device" is a runner and build option, as #4478 puts it. The hardware is
written to the run record, not declared.

## Memory estimates

**Assumptions.** Non-embedding parameters `P` = 24 layers × 14.91 M =
**357.9 M** (per layer: attention 1.84 M = 2 × 896² + 2 × 896 × 128 plus
biases; MLP 13.07 M = 3 × 896 × 4,864). Embedding 151,936 × 896 =
**136.1 M**. Total **494.0 M**. Query text `L = 64` tokens, folder
title 16 tokens, batch `B = 8` queries per step (#4474's sketch). GB is
10⁹ bytes; the 6 GB card is 6 GiB = 6.44 GB, and a T4 has about 15 GiB
usable.

**Weights.**

| Form | Arithmetic | Size |
| --- | --- | --- |
| fp32 | 494.0 M × 4 B | 1.98 GB |
| fp16 | 494.0 M × 2 B | 0.99 GB |
| NF4, double quantization, embedding kept fp16 | 357.9 M × 0.5 B + about 6 MB of constants + 136.1 M × 2 B | **0.46 GB** |
| NF4, embedding cast to fp32 (PEFT's k-bit preparation does this) | 0.19 + 136.1 M × 4 B | **0.73 GB** |

**Adapters.** LoRA rank `r` on a `d_in × d_out` layer adds `r(d_in +
d_out)` values.

| Targets | Per layer | 24 layers | With fp32 weight, gradient, AdamW m and v (16 B each) |
| --- | --- | --- | --- |
| `q_proj`, `v_proj`, r = 8 (#4478's sketch) | 8 × (1,792 + 1,024) = 22,528 | 0.54 M | 9 MB |
| `q_proj`, `v_proj`, r = 64 | 8 × 22,528 = 180,224 | 4.33 M | 69 MB |
| all seven projections, r = 16 | 16 × (1,792 + 2 × 1,024 + 1,792 + 3 × 5,760) = 366,592 | 8.80 M | 141 MB |
| all seven projections, r = 64 | 4 × 366,592 = 1,466,368 | 35.2 M | 0.56 GB |

**Full fine-tune (deferred).** AdamW with fp32 master weights, gradients and m, v
is 16 B per parameter; autocast adds an fp16 copy of the **linear**
weights only (2 B × 357.9 M). With the embedding trained: 16 × 494.0 M
+ 2 × 357.9 M = **8.6 GB**. With the embedding frozen (proposed):
16 × 357.9 M + 2 × 357.9 M + the frozen embedding in fp32
(0.54 GB) = **7.0 GB**. Neither fits locally. #4474's plain SGD in fp32
would be 8 B per parameter, about 4 GB, but SGD is not the reference
optimizer for fine-tuning a transformer, so it is not the check.

**Activations, training.** Saved per token per layer with no dropout:
five hidden-size tensors (two norm inputs, two norm outputs, attention
output) 5 × 896, q/k/v 896 + 128 + 128, and four MLP tensors (gate, up,
activation, product) 4 × 4,864: **25,088 values**, 50 KB per layer in
fp16, **1.2 MB per token** over 24 layers (2.4 MB in fp32). Frameworks
save a little more; budget 1.5 MB (3 MB in fp32). At 64 tokens the
attention scores are small (14 × 64 × 64 per sequence per layer), so
this does not depend on a memory-efficient attention kernel. LoRA and
QLoRA store about the same: the base is frozen, but the backward pass
still goes through every layer to reach the adapters below. QLoRA keeps
no dequantized weights between forward and backward (bitsandbytes
dequantizes again in the backward pass); only one layer's weight is
dequantized at a time, under 10 MB. With per-layer gradient
checkpointing only layer inputs are kept, 896 × 2 B × 24 = 43 KB per
token, plus one layer recomputed at a time, for one extra forward pass.

Tokens per step:

- query side only: 8 × 64 = **512 tokens** → 0.6–0.8 GB (fp16);
- shared tower on the 15-folder demo: 512 + 15 × 16 = 752 tokens;
- shared tower at an illustrative `K = 64`, all candidates distinct
  (worst case): 512 + 512 × 16 = **8,704 tokens** → 10–13 GB without
  checkpointing, about 0.4 + 0.4 GB with it.

**Frozen encode.** At 256 texts × 64 tokens per batch, transient
activations are about 0.4 GB in fp16. Asking the library for every
layer's hidden states adds 25 × 16,384 × 896 values, 0.73 GB in fp16 and
1.47 GB in fp32. For the layer ablation, hook only the two or three
chosen layers, or use 64 texts per batch in fp32.

**Totals, query side only, `B = 8`, `L = 64`.** Local budget 4.5–5 GB.
The T4 column is an estimate only; nothing in the initial plan runs on
a T4.

| Mode | Weights | Trainable state | Activations | Total | 1660 SUPER | T4 (estimate) |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen encode, fp16, chosen layers hooked | 0.99 | 0 | ≈ 0.4 | **≈ 1.4 GB** | fits | fits |
| Frozen encode, fp32, chosen layers hooked | 1.98 | 0 | ≈ 0.8 | **≈ 2.8 GB** | fits | fits |
| LoRA, fp16 base | 0.99 | 0.01–0.14 | 0.6–0.8 | **≈ 1.6–1.9 GB** | fits | fits |
| LoRA, fp32 base | 1.98 | 0.01–0.14 | 1.2–1.5 | **≈ 3.2–3.6 GB** | fits | fits |
| LoRA, fp16 base, r = 64, q/v only | 0.99 | 0.07 | 0.6–0.8 | **≈ 1.7–1.9 GB** | fits | fits |
| LoRA, fp16 base, r = 64, seven projections | 0.99 | 0.56 | 0.6–0.8 | **≈ 2.2–2.4 GB** | fits | fits |
| QLoRA, NF4 | 0.46–0.73 | 0.01–0.14 | 0.6–0.8 | **≈ 1.1–1.7 GB** | fits | fits |
| Full, AdamW, embedding frozen (deferred) | (in state) | 7.0 | 0.6–0.8 | **≈ 7.6–7.8 GB** | **no** | fits |
| Full, AdamW, embedding trained (deferred) | (in state) | 8.6 | 0.6–0.8 | **≈ 9.2–9.4 GB** | **no** | fits |
| Full, shared tower, `K = 64`, checkpointed (deferred) | (in state) | 7.0–8.6 | ≈ 0.8 | **≈ 7.8–9.4 GB** | no | fits |

At this size QLoRA saves memory at inference, not usefully in training:
its step is 1.1–1.7 GB against 1.6–1.9 GB for LoRA-fp16, both well
inside the local budget. It is kept because #4478 chose it for step D
and because a later, larger model would need it.

## Time estimates

**Assumptions.** Forward pass `2P` = 0.72 GFLOP per token; training with
weight gradients `6P` = 2.15 GFLOP per token; LoRA/QLoRA (activation
gradients, no base-weight gradients) `4P` = 1.43 GFLOP per token, plus
`2P` when checkpointing. Attention at 64 tokens adds under 1 %.
Sustained throughput at these small batches is **assumed** to be 25 %
of peak: 1.25 TFLOPS fp32 on the 1660 SUPER, and between that and 2.5
TFLOPS for fp16 since its fp16 speed-up is unmeasured; 20 % on the T4
(13 TFLOPS fp16); 30 % on the L4 (36) and A100 (94).

**Per-step overhead.** An eager PyTorch step over 24 layers (forward,
backward, optimizer, Python dispatch) has a fixed cost, **assumed 40–80
ms**, more with bitsandbytes (which dequantizes every layer's weight in
the forward and again in the backward). At `B = 8` it dominates on the
T4 and faster GPUs. Cells marked ≥ are compute-bound lower bounds.

The T4 and A100 columns are estimates only; nothing in the initial plan
runs there.

| Workload | FLOPs | 1660 SUPER | T4 (estimate) | A100 (estimate) |
| --- | --- | --- | --- | --- |
| Frozen encode, 100 k texts × 64 tokens | 6.4 M × 0.72 G = 4.6 PFLOP | ≈ 31–61 min (fp16 to fp32) | ≈ 6 min | ≈ 1 min |
| LoRA, query side, 1,000 steps (512 k tokens) | 512 k × 1.43 G = 0.73 PFLOP | ≈ 6–11 min (5–10 compute + 0.7–1.3 overhead) | ≈ 1.5–2.5 min | ≈ 1 min (overhead-bound) |
| QLoRA, same | same, plus fixed dequantization per step | ≥ the LoRA figure; measure | ≥ the LoRA figure | ≈ 1–1.5 min |
| Full, query side, 1,000 steps (deferred) | 512 k × 2.15 G = 1.1 PFLOP, plus optimizer | does not fit | ≈ 2.5–3.5 min (1.4 compute + 0.5–0.7 optimizer + 0.7–1.3 overhead) | ≈ 1–2 min |
| LoRA, shared tower, `K = 64`, checkpointed, 1,000 steps (gated) | 8.7 M × 2.15 G = 18.7 PFLOP | ≈ 2–4 h | ≈ 25 min | ≈ 4–5 min |

- **The optimizer step in the full fine-tune** reads parameter,
  gradient, m and v and writes parameter, m and v: 28 B per parameter,
  13.8 GB per step for all 494.0 M (10.0 GB with the embedding frozen).
  At the T4's 320 GB/s that is about 30–43 ms per step; at the A100's
  1.5 TB/s about 7–9 ms.
- The 100 k-text figure is a unit, not a dataset size. The size of the
  real bookmark set is not recorded in this repository.
- Every local run in the initial plan is minutes long; the shared
  tower at realistic `K` is the exception and is gated. If Colab is
  approved later, #4474 has no resume, so a run must finish inside one
  session; at these sizes it would.

## Teacher, split and run record

**Unchanged from #4474.**

- **Teacher.** `softmax(−d/τ)` over the same ordered candidates, with
  `d` the exact integer tree distance and `τ` from `objective/1`. The
  true folder of a query and its candidates are fixed, so the int32
  `[Q, K]` distance table is fixed data. For the tuned runner it is
  exported once (from SWI or the #4469 kernel, checked against
  `anc_spec_dist/4` with #4474's super-root mapping). Distances stay
  integers until divided by `τ`.
- **Held-out split.** Same `train_query/1` and `heldout_query/1`, and
  the sampler indexes training rows only. Held-out KL is the declared KL
  without the L2 term, at the `eval_at` step counts.
- **Readback.** `--report-every` must not change the update sequence;
  the tuned runner gets #4474's check 2.

**Validation set (new).** Choosing pooling, layer, template, learning
rates or rank needs data that is neither trained on nor held out.
Carving it from `train_query/1` after upload would break the row
indexing the sampler and the trace rely on. So `validation_query/1` is a
third disjoint set made by the data provider **before** upload. It
changes `Q` and the row order, so it is part of the fixture hash.
Selection runs report validation KL at `eval_at`. The final
configuration is **not** retrained on training plus validation, so its
trace stays identical. Held-out KL is still reported at every `eval_at`
as #4474 does, but the win rule names one step count, declared before
the run.

**Sampling in the tuned runner.** Frozen modes run in #4474's JAX loop.
The tuned modes need the encoder inside the step, and the LoRA and NF4
tooling is PyTorch. Proposed: a PyTorch runner that **reads the sampler
export**, the `[steps, B]` int32 rows #4474's sampler would draw for the
seed. Those rows depend only on the PRNG, seed, `Q`, `B` and the step
count, so they need no training run. The export is hashed and uploaded
as a resident table. Every encoder then sees the same queries in the
same order. The alternative, a JAX Qwen with LoRA in JAX, is open
question 4.

**What the run record adds.** Encoder, pooling, quantization and adapter
settings are in the spec (#4478), so they reach the record through the
spec hash. Listed so the record can be read without re-deriving them:

| Field | Source | Why |
| --- | --- | --- |
| Encoder name, checkpoint revision and sha256, tokenizer revision and sha256 | spec | which weights produced the vectors |
| Contract: layer, final norm, pooling, end-of-text rule, padding side, max tokens, truncation, normalization, centering-vector hash per role, template | spec | a different choice is a different encoder |
| Frozen table manifest hash per table, including its quantization; token-table hash | data | the vectors or token IDs actually used |
| Truncation fraction per role (texts cut at `max_tokens`) | data | Qwen at 64 tokens against MiniLM at 256 is not the same input |
| `tune/2`: mode; LoRA rank, alpha, dropout, targets, roles; full: frozen parts | spec | what was trained |
| `quantize/2`: type, double quantization, block size, compute dtype | spec, runner | NF4 changes scores |
| Optimizer term: AdamW learning rates per group, betas, weight decay | spec | what one step means |
| Comparison declared before the run: reference run, margin `δ`, the evaluated step, bootstrap resamples and seeds | run request | a non-inferiority result means nothing without them |
| Sampler export hash, seed, PRNG implementation | run | which rows, in which order |
| Hardware: GPU name, memory, compute capability, driver, CUDA version; host kind (local, WSL, Colab tier) | runner | float results and speed |
| Dtype and mixed precision: fp32, fp16 with loss scaling, bf16 | runner | float results |
| Attention kernel, gradient checkpointing, deterministic-algorithms flag | runner | float results in the last bits |
| Library versions: torch, transformers, peft, bitsandbytes, jax | runner | as #4474 records the JAX version |
| Peak dedicated device memory, wall time per phase (encode, train, eval), load time | measured | confirms or replaces the estimates |

Fitted adapter and student tensors are written as `fitted/3` with
#4478's `tensor(File, [shape, dtype, axis_sha256, sha256])` reference.

## Checks specific to step D

1. **Runner parity.** The PyTorch runner in frozen mode, with #4474's
   SGD on the same sampler export, matches the JAX loop's per-step loss
   and parameters within a stated tolerance for the whole run. The
   tuned runner is a second implementation of everything above the
   encoder; this is what makes its results comparable.
2. **Step 0 equals frozen.** LoRA's second matrix starts at zero, so at
   step 0 the query vectors, scores and loss equal the frozen-Qwen run
   (exact in fp32; within tolerance in fp16). For QLoRA the reference is
   frozen **NF4** Qwen.
3. **Frozen-table parity.** The query vectors the tuned runner computes
   at step 0 equal the frozen table within tolerance. This catches a
   pooling, padding, final-norm or centering mismatch between the table
   builder and the runner.
4. **Slot layer, if used.** The runner's `param_top_k/5` selections
   (ties by slot) match SWI as integers on the small fixture, step for
   step; the `unit_rows` projection and the `student_term/4` Gram
   penalty match SWI's values.
5. **SWI replay** after the encoder, as #4478 defines: SWI reads the
   pooled vectors the runner reports for a small fixture and checks
   candidates, scores and loss.
6. **Adapter gradients, in the order LoRA produces them.** An adapter
   computes `B · A · x` with `B` (the second matrix) initialized to zero
   and `A` (the first) random. On the first backward pass `B` gets the
   gradient `g · (A x)ᵀ`, which is nonzero, while `A` gets `Bᵀ g · xᵀ`,
   which is exactly zero because `B` is zero. So the check is: after
   step 1, every `B` has a nonzero gradient and has moved, and every `A`
   has a zero gradient and is unchanged; after step 2, every `A` has a
   nonzero gradient. The same check covers gradient checkpointing: with
   a frozen base, a checkpointed segment produces no gradients at all
   unless one of its inputs requires a gradient (PEFT's
   input-gradient hook). A missing hook shows up as a zero gradient on
   `B` at step 1, which this check fails.
7. **fp16 health.** Control first: MiniLM fp16 against fp32 on the same
   card. Then for Qwen: record the largest absolute hidden value per
   layer (fp16 overflows at 65,504), require the cosine between fp16 and
   fp32 pooled vectors to exceed a stated threshold on a sample, and
   fail the table on any inf or NaN. In tuned runs a non-finite loss or
   pooled vector sets #4474's sticky error flag; loss scaling protects
   the gradients only, not the forward values.
8. **CPU baseline.** #4474's check 1 applies to LoRA in fp32 on a tiny
   fixture. If NF4 does not run on CPU in the installed bitsandbytes,
   QLoRA is checked through checks 2 and 3 only.
9. **Determinism.** With deterministic algorithms on, two runs with the
   same export give identical losses on one device; where a kernel
   cannot be made deterministic, the spread is measured and recorded.

## Comparing against MiniLM and the embedding sweep

**Held fixed across every run in a comparison:** fixture and data hash
(including the three-way split), candidate lists, teacher and `τ`,
objective, the student rule above the encoder, optimizer, runner, batch
size, step count, `eval_at` points, the sampler export, and the seeds.
Because the tuned modes use AdamW in the PyTorch runner, **frozen Qwen
and the frozen best sweep encoder are rerun in that runner** too,
rather than compared across runners.

**Metrics.** Teacher match and filing quality are reported separately.

- **Primary: held-out KL** to the teacher at the pre-declared step
  count, because it is what training minimizes. Every decision rule
  below is stated on this metric alone.
- **Secondary: filing accuracy** (top-1: the student's argmax is the
  true folder) and **hop cost** (expected hops under the student
  distribution, `Σ p · d`, and the hops from the argmax folder to the
  true folder). They are reported alongside the primary, each with its
  own bootstrap interval, and are never combined with KL into one
  score. The status page warns that KL and expected hops are different
  objectives; one is not evidence for the other. If a secondary metric
  moves against the primary, that is reported, not averaged away.

**Fairness rules.**

- **Choices are made on validation.** Every encoder gets the same fixed
  trial budget (for example, the same number of contract and
  learning-rate settings). Qwen's result is reported with its fixed
  default contract (`last_token`, last layer, no template) beside the
  selected one.
- **Separate the encoder from the tuning.** Frozen Qwen against the
  frozen sweep is the encoder comparison. Tuned Qwen is compared with
  the same tuning on the best sweep encoder. "Same tuning" across
  architectures means the same rank on the attention query and value
  projections, with trainable parameter counts reported. Otherwise a win
  could be the tuning, not Qwen.
- **One change at a time.** Each comparison changes one thing:
  frozen Qwen against frozen MiniLM; then the 2 × 2 frozen
  quantization grid; then LoRA-fp16 against QLoRA at the same rank and
  targets; then rank 8 against rank 64 on the same `q_proj` and
  `v_proj`; only then rank 64 on q/v against rank 64 on all seven
  projections. Nothing is compared across two changes at once.
- **Same hardware and dtype.** All comparisons in the initial plan run
  on the local card in one dtype. If the deferred full fine-tune is
  approved later, QLoRA is rerun on its machine in the same compute
  dtype.
- **Report truncation and cost.** The truncation fraction per encoder,
  wall time, peak memory, and the encode cost per new query. A 0.5 B
  encoder costs far more per query than MiniLM at inference.

**The interval.** Seed-to-seed spread can be tiny when the encoder is
frozen and only a few strengths train, so a seed-spread rule can call
noise a result. Every rule below uses a **paired bootstrap over
held-out queries** of the per-query KL difference, averaged over at
least three seeds, at the pre-declared step, with a 95 % interval.

**"QLoRA is good enough": non-inferiority, declared up front.**

- Before any NF4 run (the frozen grid included), the run request fixes
  a margin `δ`: the largest increase in mean held-out KL per query, in
  nats, that is acceptable in exchange for NF4. Proposed: `δ` = 2 % of
  frozen fp16 Qwen's mean **validation** KL, measured once frozen Qwen
  has run and then frozen for every later comparison. It is always
  positive and never looks at held-out data. The value is open
  question 2.
- Let `Δ` = KL(QLoRA) − KL(LoRA-fp16), per held-out query. **QLoRA
  passes if the upper bound of the 95 % interval on mean `Δ` is below
  `δ`.** An interval that merely includes zero is not enough: that only
  says the data cannot tell, not that the loss is small.
- The same rule, same `δ`, decides each cell of the frozen quantization
  grid against the fp16/fp16 baseline.
- Secondary metrics for QLoRA are reported with their intervals but do
  not change the verdict.

**A win for Qwen** over the best baseline (frozen MiniLM or the best
sweep encoder, under the same tuning) is a 95 % interval on mean
KL(Qwen) − KL(baseline) that lies entirely below zero.

**Rank.** First rank 8 against rank 64 on the same `q_proj` and
`v_proj`. If rank 64 wins by the rule above, rank matters, and only
then is rank 64 widened to all seven projections and compared with
rank 64 on q/v. If neither step wins, the small adapter stands. The
deferred full fine-tune, if approved, is the last check on this
question.

**Data size.** The demo fixture (15 folders, 24 queries) is for
correctness only. Tuning a 0.5 B encoder on 24 queries measures
memorization. No encoder comparison is meaningful until real data with
held-out and validation sets of reasonable size is available.

## Order of work

After #4474's loop and #4478's step A exist, and the MiniLM step A has
run. **Phases 1–5 are the initial plan and run locally on the GTX 1660
SUPER.** Phase 6 is deferred.

1. **Frozen Qwen against MiniLM, and the fp16 check.** MiniLM fp16
   against fp32 on the card first (the control). Then encode with Qwen:
   last-token and mean pooling, two or three hooked layers, with and
   without one template; fp16 and fp32 on a sample; the fp16 health
   check; cosine spread with and without centering. Pick the contract
   on validation within the trial budget, run #4474's loop, and compare
   frozen Qwen with frozen MiniLM. Fix the margin `δ` from frozen fp16
   Qwen's validation KL. The rest of the embedding sweep (e5, nomic,
   ModernBERT, BERT) joins this comparison as it runs.
2. **The frozen quantization grid.** fp16 and NF4 query encoders
   against fp16 and NF4 folder tables, scored with the frozen student.
   This decides QLoRA's candidate table.
3. **Step B or the slot layer on Qwen vectors**, only if chosen for
   MiniLM.
4. **The sampler export and the PyTorch runner** on the demo fixture:
   runner parity, step-0 and table parity, the adapter-gradient order
   (`B` first, then `A`), slot-layer checks, SWI replay, reporting
   invariance.
5. **Tuning, one change at a time, query side only:**
   1. LoRA-fp16 at rank 8 on q/v; frozen baselines rerun in the runner;
      the matched LoRA on the best sweep encoder.
   2. QLoRA at the same rank and targets: the non-inferiority test.
   3. Rank 8 against rank 64 on q/v.
   4. Only if rank 64 wins: rank 64 on all seven projections.
   5. Query side plus `node_vec`, then the stop-gradient shared tower.
6. **Deferred, not in the initial plan.** Each needs the private-data
   question answered (a public subset supplied by John answers it for
   that subset) and a separate decision to go ahead:
   - Colab runs of any kind with real bookmark data;
   - the full fine-tune (it does not fit locally);
   - the shared tower with full gradient at realistic `K`, if its gate
     is met and the local run is too slow.

   If approved, the notebook clones the repository at a commit,
   installs pinned versions, reads uploaded tables and writes the run
   record and tensors back; no logic lives in the notebook.

## Open questions for dot

1. **Private data on Colab (open; gates only the deferred phase).** May
   the real bookmark tables ever go to Colab and Google Drive? Token IDs
   are the text in another encoding, and frozen vectors can be partly
   inverted back to text, so uploading either is close to uploading the
   bookmarks. Phases 1–5 do not depend on the answer. Partly answered:
   much of the Pearltrees data is public, and a public-only subset that
   John prepares and marks public may go to Colab. That unblocks
   real-data Colab runs and the full fine-tune check on that subset;
   the full fine-tune still waits for dot's agreement. Still open: the
   private remainder. If it may not go, the deferred work on it runs on
   a rented machine or not at all. Colab or Kaggle for the public
   subset?
2. **The non-inferiority margin `δ`.** 2 % of frozen fp16 Qwen's
   validation KL, an absolute value in nats, or another rule? It must
   be fixed before the frozen quantization grid runs.
3. **Real data size.** How many bookmarks and folders, what `K`, and
   what token-length distribution? The estimates here use units, not
   the real set, and the bootstrap needs enough held-out queries to
   give a usable interval.
4. **Framework for the tuned modes.** A PyTorch runner reading the
   sampler export, beside the JAX loop (keeps NF4 and standard tooling;
   costs a second implementation, guarded by runner parity); or Qwen in
   JAX (one loop; no QLoRA; KerasHub on JAX, or a hand port of RMSNorm,
   RoPE, grouped-query attention, SwiGLU and weight loading)?
5. **Asymmetric start.** Is query-side-only acceptable as the first
   tuned slice, and is `roles([query])` inside `lora(...)` the right
   syntax?
6. **Frozen-table quantization.** Is `encode(_, _, _, [quantize(none)])`
   an acceptable way to let the grid, and possibly QLoRA, use an fp16
   folder table under `quantize(qwen, nf4)`?
7. **Cached shared tower.** Allowed at all, given it is stale between
   refreshes, now that the stop-gradient variant has no staleness?
8. **Where AdamW lives.** Only in the PyTorch runner, or also as an
   `optimizer/2` term in #4474's JAX loop, so frozen baselines can use
   it there?
9. **Baselines under AdamW.** Rerun the frozen baselines in the tuned
   runner (proposed), or accept cross-runner comparisons once runner
   parity passes?
10. **Pooling default.** Keep `last_token` as #4478 declared, with mean
    ablated, and allow one fixed template?
11. **Validation set.** Accept `validation_query/1` from the data
    provider ahead of spec open question 5, with no retraining on
    training plus validation?
12. **Dtype default.** fp16 if the health check passes, else fp32
    locally. Agreed?
13. **Why the Coder variant?** Bookmark titles and URLs are only partly
    code. Should a frozen decoder-derived embedding model (for example
    Qwen3-Embedding-0.6B) join the sweep as a control, to separate
    "Qwen-family features" from "trained as an embedder"?
14. **Centering** for every encoder in the sweep, or only for Qwen?
15. **Deferred full fine-tune.** When it is reconsidered: does
    `tune(_, full)` include the token embedding (proposed: no), and is
    it still needed if the local rank steps already settle the rank
    question?

Note, not a question: if Colab is approved later, runs fit one session
at the sizes above. If real data makes them longer, #4474's resume
question comes back.

## Addendum: pooling variants, simplest to most learned

This expands the Pooling bullet under [The contract](#the-contract).
Four candidates, in order. The first three have no trained parameters.

1. **`last_token`.** The declared default: the appended end-of-text
   token's state, at `length − 1` under right padding.
2. **Masked mean** over real tokens.
3. **Position-weighted mean** (SGPT-style). Token `i` of `n` real
   tokens gets weight `i / Σ_{j≤n} j`, so later tokens count more. In a
   causal model they have seen more of the text. This sits between 1
   and 2.
4. **Learned attention pooling.** A later, separate step (see below).

**Not in phase 1.** #4486 already gives each encoder four trials
(`examples/qwen_encoder_student/configs/phase1_colab.yaml` at
29da273), and Qwen's four include a layer change and a template
change. Adding pooling arms to phase 1 would either replace those
trials or give Qwen extra tries at validation. So pooling is measured
on its own, as follows.

**Fixed-pooler comparison (variants 1–3).**
- When: after the local synthetic fp16 check, as a separate run with
  Qwen frozen.
- Fixed: layer, template, token limit and student training.
- Varied: the pooler only. Centering is refit on training data for
  each pooler.
- Selection: by validation KL. Held-out results are kept for the locked
  comparison.
- Variants 1–3 change only the `pooling/1` value in the contract.

**Learned pooling (variant 4), if worth trying after that.**
- Start with a single learned query vector `q` (896 parameters), not a
  latent-attention layer. Real token `i` gets the score
  `log(i) + q · h_i`, padding is masked to `−∞`, and the pooled vector
  is `Σ softmax(score)_i h_i`.
- With `q = 0` at the start, this is exactly the position-weighted
  mean (variant 3). The comparison then shows what learning adds over
  that baseline.
- Toy check at initialization: states `[2, 4, 8]` plus one masked pad
  pool to `(1·2 + 2·4 + 3·8) / 6 = 17/3`.
- An NV-Embed-style latent attention layer with an MLP (roughly 10 M
  parameters at width 896) comes only if the single query helps.
- Contract change: pooling gains trained parameters, so `q` is hashed
  into the contract like the centering vectors. Centering is refit
  after the pooler is trained, because it is a mean of pooled vectors.
- Training: encode once with Qwen frozen, cache the chosen layer's
  per-token states and mask, and train only `q` on the cache. With
  `[N, 64, 896]` fp16 that is about 448 MiB for 4,096 padded texts
  before masks. That is storage, not peak GPU memory.
- Which tokens matter is tested by removing them (for example the
  end-of-text token, the URL host or the first title words) and
  measuring what changes. Plots of the weights against position are
  descriptive only.

**Gradual unfreezing: a separate experiment, not the next stage.**
- Idea (ULMFiT-style): once a frozen-Qwen pooler converges, open Qwen
  from the top block downward, a few blocks per stage. Each stage adds
  LoRA to those blocks or opens them fully, at a lower learning rate
  than the pooler.
- The per-token cache holds only while all of Qwen is frozen. Once a
  block opens, the open blocks run every step. The frozen blocks below
  them give fixed outputs, so their output can be cached at the
  boundary layer and moved down as stages open more blocks.
- Before relying on a boundary cache, check that cached and full
  forward passes give the same logits and the same gradients through
  the open blocks.
- Each stage is a separate run-record entry, with the blocks it opened
  and their learning rates, following the one-change-at-a-time tuning
  steps of phase 5 above.

## Out of scope

- Any implementation.
- The WAM circuit's encoder (distilling Qwen into ModernBERT), which is
  [WAM_CIRCUIT_ENCODER_PROPOSAL.md](WAM_CIRCUIT_ENCODER_PROPOSAL.md).
  This note uses Qwen directly as the filing student's encoder.
- Newer or larger Qwen models. The memory tables are for 0.5 B only.
- Mixing two encoders in one student.
