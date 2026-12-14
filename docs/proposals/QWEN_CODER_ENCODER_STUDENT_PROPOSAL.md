# A Qwen Coder Encoder for the Filing Student, Local and on Colab

**Draft** · 2026-12-14 · Design only. Nothing here is implemented.

**Builds on:** the [model spec](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md)
(#4451), the resident training loop in draft
[#4474](https://github.com/s243a/UnifyWeaver/pull/4474)
(`RESIDENT_TRAINING_LOOP_PROPOSAL.md`), the embedding-student
predicates in draft [#4478](https://github.com/s243a/UnifyWeaver/pull/4478)
(`EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md`), and the Colab notes in
[WAM_CIRCUIT_ENCODER_PROPOSAL.md](WAM_CIRCUIT_ENCODER_PROPOSAL.md). It
changes no code, nothing in the GPU stack (#4466 → #4470), and nothing
in #4474 or #4478.

## Summary

#4478 grows the student in four steps: **A** frozen vectors, **B**
frozen vectors plus learned per-node vectors mixed over the top-k
nearest nodes (or the attention-slot layer with centroid-initialized
keys and values), **C** a tokenizer with a learned embedding table, and
**D** `Qwen/Qwen2.5-Coder-0.5B` with QLoRA. This note works out step D:
how the model plugs in, what runs where, what it costs, and how its
result is compared with the MiniLM and embedding-sweep baselines.

Decisions proposed here:

1. **Qwen enters first as a frozen encoder (step A).** Its vectors are a
   `frozen_vector/2` table like MiniLM's, and they run through #4474's
   loop with no change to the loop. Pooling and layer are part of the
   encoder contract and are chosen on a validation subset of the
   training queries, never on the held-out set.
2. **Tuned modes come after, in this order:** LoRA on an fp16 base,
   QLoRA (NF4), then full fine-tuning on Colab as the check on both.
   LoRA and QLoRA fit the 6 GB local GPU with room to spare; full
   fine-tuning with AdamW does not (about 8–9 GB of weights, gradients
   and optimizer state before activations).
3. **The first tuned slice adapts the query side only.** Candidate
   folders keep their frozen-Qwen vectors from a table. Encoding every
   candidate through the adapter at every step costs about 17× the
   tokens on a realistic candidate count, and is left to Colab once the
   query-only result justifies it.
4. **Teacher, split and run record from #4474 carry over unchanged.**
   The run record gains the encoder, adapter, quantization and hardware
   fields listed below.
5. **No new placement syntax.** Local versus Colab is which machine runs
   the runner; the device is the existing `--device` runner option.

All memory and time figures below are **estimates from arithmetic, to be
replaced by measurements.** The model's shape is taken from its
published configuration and must be checked against the pinned
checkpoint's `config.json` before any number here is used.

## What was checked, and what was assumed

Read for this note:

- #4474: the loop is JAX (`jax.lax.scan` over `--report-every` steps),
  plain SGD first, `batch(sample(train_query, size(8),
  with_replacement))`, teacher `log_softmax(−d/τ)` over int32 distances,
  a disjoint `heldout_query/1` set, a run record, and "no new placement
  syntax": device and dtype are runner options written to the record.
  Adam is named as a later optimizer term. Resume is excluded from the
  first slice.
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
- `docs/proposals/GPU_TREE_DISTANCE_COST_MODEL.md` records the local
  machine as a GTX 1660 SUPER (i7-10700KF, WSL).
- `WAM_CIRCUIT_ENCODER_PROPOSAL.md` already plans a frozen
  Qwen2.5-Coder-0.5B probe on the Colab/Kaggle free tier (T4, 16 GB),
  the last-token versus mean pooling ablation, and "code lives in the
  repository, not the notebook".

Assumed, not checked here:

- **Model shape** (published configuration): 24 layers, hidden size 896,
  14 query heads and 2 key/value heads of size 64, MLP size 4,864
  (SwiGLU), vocabulary 151,936, input and output embeddings tied, about
  0.49 B parameters.
- **GPU figures** are vendor peak numbers: GTX 1660 SUPER about 5 TFLOPS
  fp32 and 10 TFLOPS fp16 (Turing TU116, no tensor cores); T4 about 8
  TFLOPS fp32 and 65 TFLOPS fp16 on tensor cores, 70 W; L4 about 121
  TFLOPS dense fp16/bf16; A100 about 312 TFLOPS bf16.
- **Colab tiers**: free tier gives a T4 with 16 GB when available, with
  session limits; paid tiers add L4 (24 GB) and A100 (40 GB). Check the
  current offering before planning a run; it changes.
- **Library support**: bitsandbytes NF4 kernels on compute capability
  7.5 (both the 1660 SUPER and the T4), and a PyTorch
  memory-efficient attention kernel on 7.5. Both to be confirmed on the
  actual machines.

## How Qwen plugs in

### The contract

Qwen is a causal decoder, not a sentence encoder. Nothing in the
checkpoint says how to turn hidden states into one vector, so every
choice is declared in `encoder/2` and covered by `dm_spec_hash/2`, as
#4478 requires:

```prolog
% Sketch. Values are the proposed starting point, not settled.
encoder(qwen, [dim(896), layer(last), pooling(mean),
               normalize(center_then_l2), max_tokens(64),
               truncate(right), padding(right),
               prefix(query, ''), prefix(document, '')]).
weights(qwen, checkpoint(hf('Qwen/Qwen2.5-Coder-0.5B'),
                         [revision(Commit), sha256(Hash)])).
tokenizer(qwen_bpe, checkpoint(hf('Qwen/Qwen2.5-Coder-0.5B'),
                               [revision(Commit), sha256(Hash)])).
```

`layer/1`, `padding/1` and `center_then_l2` are new contract options,
not new predicates. What they mean:

- **Pooling.** `mean` over non-padding tokens, or `last_token`. In a
  causal model the early tokens have not seen the rest of the text, so
  mean pooling mixes partial views; the last token has seen everything
  but also carries its prediction of the next token. #4478 sketched
  `last_token`; the WAM encoder proposal plans the same ablation. Both
  come from one forward pass, so the frozen table step computes both
  and keeps both tables.
- **Layer.** The last hidden layer, or a middle one. The WAM encoder
  proposal notes middle layers are often better features. Storing two
  or three layers' pooled vectors costs one forward pass.
- **`last_token` needs the padding side.** With right padding the last
  real token is at `length − 1`, not at the last position. Whether an
  end-of-text token is appended is part of the contract; whether the
  tokenizer adds one by default is to be checked, not assumed.
- **Centering.** Hidden states of decoder language models are often
  anisotropic: cosines between unrelated texts are high and close
  together. `clip_log(cos)` and `attend(V, Keys, 0.1, Ws)` both assume
  cosines spread out. `center_then_l2` subtracts a mean vector computed
  **on training texts only**, stored with a hash in the table manifest,
  then normalizes. Whether it is needed is a measurement: the spread of
  frozen-Qwen cosines on real titles, compared with MiniLM's.
- **Prompt template.** A prefix such as an instruction before the text
  is a known way to make a decoder's last token summarize. It goes in
  `prefix/2`, so it is a contract change like e5's `query: `. Not in the
  first slice.
- **No language-model head.** The encoder loads the base model without
  the output projection. The `[tokens, 151936]` logits are never
  computed; at 64 tokens they alone would be about 39 MB per sequence in
  fp32.

### The four modes

| Mode | `tune/2` / `quantize/2` | Where the encoder runs | Trainable |
| --- | --- | --- | --- |
| Frozen | `tune(qwen, frozen)` | Offline, once: a `frozen_vector/2` table | Only the student above it |
| LoRA | `tune(qwen, lora([...]))` | In the training step | Adapters plus the student |
| QLoRA | as LoRA, plus `quantize(qwen, nf4)` | In the training step | Adapters plus the student |
| Full | `tune(qwen, full)` | In the training step | Every encoder weight plus the student |

All four keep the student rule above the encoder the same: the
two-strength step A rule, or whichever step B / slot-layer form was
chosen for MiniLM. Only the source of `q_vec` (and, for the shared-tower
variant, `title_vec`) changes.

### Query side only, or both sides

When the encoder trains, a candidate folder's vector depends on the
adapter too. Three ways to handle that:

| Variant | Candidate vectors | Cost per step | Exact? |
| --- | --- | --- | --- |
| **Query side only** (proposed first) | frozen-Qwen table, never updated | `B` query texts | Yes: the folder table is fixed data |
| Shared tower, re-encoded | encoded through the adapter every step | `B` queries plus every distinct candidate in the batch | Yes |
| Shared tower, cached | table re-encoded every `R` steps | between the two | No: stale between refreshes |

- Query-side-only is an asymmetric dual encoder. The two sides share the
  base weights; only the query side has the adapter. At step 0 it
  equals frozen Qwen (see the checks).
- If the cached variant is ever used, the refresh must be tied to the
  step count, not to `--report-every`, or #4474's rule that reporting
  does not change training breaks.
- The tuned modes need the query texts' token IDs resident: an int32
  `[Q, 64]` table plus lengths, declared through #4478's
  `frozen_tokens/2` with the Qwen tokenizer. The `[Q, D]` query-vector
  table is no longer an input in those modes.

### Relation to options 1, 2 and 3

The discussion's numbering maps onto #4478's steps: **option 1** is
step A (frozen vectors), **option 2** is step B (frozen plus learned
per-node vectors mixed over the top-k), **option 3** is step C (own
tokenizer and learned token table). Qwen touches each:

- **Option 1.** Frozen Qwen is one more encoder in the sweep, at
  dimension 896. It needs no new predicate beyond the contract options
  above.
- **Option 2 and the slot layer.** Both take frozen vectors and work at
  any dimension. With Qwen, `node_vec`, `attn_key` and `attn_val` are
  `[_, 896]`. The slot centroids come from clustering the frozen-Qwen
  (centered, unit-length) vectors and are rescaled to unit length as
  #4478 already requires. In a tuned mode the query vector moves while
  the slot keys start at frozen centroids; since the adapter starts at
  zero (below), step 0 is still the frozen configuration and the keys
  and adapter then train together. Slot selection stays on the device,
  as #4478 decided.
- **Option 3.** Qwen's byte-level BPE tokenizer is a candidate
  `tokenizer/2` for step C: it is trained on code and splits URLs and
  identifiers more usefully than WordPiece. Initializing `tok_emb` from
  Qwen's `embed_tokens` is #4478's `from(weights(qwen), TensorName)`, but
  the full table is 151,936 × 896 = 136 M values, against 11.7 M for
  MiniLM's 30,522 × 384. A useful restriction is an axis of the token
  IDs that occur in the corpus, which may need a new `axis/2` form (an
  observed-token axis); this is flagged, not designed here. Step C in
  #4478 is a bag of token vectors; stacking transformer layers on it
  (the nano-GPT direction) is #4478's later `arch/2` with
  `weights(_, init(...))`, and is out of scope here.

## What runs where

| Work | Local GTX 1660 SUPER, 6 GB | Colab |
| --- | --- | --- |
| Export tables, integer teacher distances, SWI checks | **Yes** | Not needed; SWI is not on Colab's image by default |
| Frozen encode of all texts (pooling and layer ablation) | **Yes** | Optional, faster |
| #4474 loop on frozen-Qwen tables | **Yes** | Optional |
| LoRA, QLoRA, query side only | **Yes** | Rerun on Colab hardware for like-for-like comparison with full |
| Shared tower, re-encoded, realistic `K` | Only with checkpointing, slow | **T4 or better** |
| Full fine-tune (AdamW) | **No**: does not fit | **T4 (fp16 mixed) or L4/A100 (bf16)** |

Reasons:

- **Memory decides the full fine-tune.** See the table below.
- **Dtype.** The 1660 SUPER and the T4 are both Turing (compute
  capability 7.5): fp16 is fast, bf16 is not supported in hardware. The
  free Colab tier therefore does **not** remove the dtype limitation;
  only L4 or A100 runs bf16. The checkpoint is published in bf16.
  Running it in fp16 risks overflow in activations; this must be
  measured (inf/NaN count and the cosine between fp16 and fp32 pooled
  vectors on a sample of real texts). If fp16 fails, the frozen and
  LoRA modes fall back to fp32 locally (2 GB of weights, still fits, at
  about half the fp16 speed).
- **SWI stays local.** The Colab run consumes exported tables (token
  IDs, frozen candidate vectors, integer teacher distances, the
  sampled-row trace) and returns adapter tensors, per-step losses and a
  run record. SWI checks them on return. This keeps Colab free of a
  Prolog install and keeps the private data question (open question 5)
  to the tables that are uploaded.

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
10⁹ bytes.

**Weights.**

| Form | Arithmetic | Size |
| --- | --- | --- |
| fp32 | 494.0 M × 4 B | 1.98 GB |
| fp16 | 494.0 M × 2 B | 0.99 GB |
| NF4, double quantization, embedding kept fp16 | 357.9 M × 0.5 B + about 6 MB of constants + 136.1 M × 2 B | **0.46 GB** |

**Adapters.** LoRA rank `r` on a `d_in × d_out` layer adds `r(d_in +
d_out)` values.

| Targets | Per layer | 24 layers | With fp32 weight, gradient, AdamW m and v (16 B each) |
| --- | --- | --- | --- |
| `q_proj`, `v_proj`, r = 8 (#4478's sketch) | 8 × (1,792 + 1,024) = 22,528 | 0.54 M | 9 MB |
| all seven projections, r = 16 | 16 × (1,792 + 2 × 1,024 + 1,792 + 3 × 5,760) = 366,592 | 8.80 M | 141 MB |

**Full fine-tune.** AdamW with an fp32 master copy and mixed-precision
compute: 4 (master) + 2 (fp16 working copy) + 4 (gradient) + 8 (m, v)
= 18 B per parameter, so 494.0 M × 18 B = **8.9 GB**; pure fp32 AdamW is
16 B, **7.9 GB**. For comparison, #4474's plain SGD in fp32 is 8 B,
3.95 GB, but SGD is not the reference optimizer for fine-tuning a
transformer, so it is not the full-tune check.

**Activations, training.** Saved per token per layer with a
memory-efficient attention kernel and no dropout (attention scores not
stored): five hidden-size tensors (two norm inputs, two norm outputs,
attention output) 5 × 896, q/k/v 896 + 128 + 128, and four MLP tensors
(gate, up, activation, product) 4 × 4,864: **25,088 values**. In fp16
that is 50 KB per layer, **1.2 MB per token** over 24 layers (2.4 MB in
fp32). Frameworks save a little more; budget 1.5 MB. LoRA and QLoRA
store about the same: the base is frozen but the backward pass still
has to go through every layer to reach the adapters below. With
per-layer gradient checkpointing only layer inputs are kept, 896 × 2 B
× 24 = 43 KB per token, plus one layer recomputed at a time, at the
price of one extra forward pass.

Tokens per step:

- query side only: 8 × 64 = **512 tokens** → 0.6–0.8 GB;
- shared tower on the 15-folder demo: 512 + 15 × 16 = 752 tokens;
- shared tower at an illustrative `K = 64` candidates, all distinct:
  512 + 512 × 16 = **8,704 tokens** → 10–13 GB without checkpointing,
  about 0.4 GB + 0.4 GB with it.

**Totals, query side only, `B = 8`, `L = 64`, fp16 compute.** The CUDA
context and allocator reserve are taken as 0.5–0.8 GB, leaving about
5.2 GB usable on the 6 GB card (less if it also drives a display).

| Mode | Weights | Trainable state | Activations | Total | 1660 SUPER 6 GB | T4 16 GB |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen encode (fp16, 256 texts per batch) | 0.99 | 0 | about 0.4 (transient, one layer) | **≈ 1.4 GB** | fits | fits |
| Frozen encode (fp32) | 1.98 | 0 | about 0.8 | **≈ 2.8 GB** | fits | fits |
| LoRA, fp16 base | 0.99 | 0.01–0.14 | 0.6–0.8 | **≈ 1.6–1.9 GB** | fits | fits |
| QLoRA, NF4 | 0.46 | 0.01–0.14 | 0.6–0.8 | **≈ 1.1–1.4 GB** | fits | fits |
| Full, AdamW mixed | (in state) | 7.9–8.9 | 0.6–0.8 | **≈ 8.5–9.7 GB** | **no** | fits |
| Full, shared tower, `K = 64`, checkpointed | (in state) | 7.9–8.9 | ≈ 0.8 | **≈ 8.7–9.7 GB** | no | fits |

At 0.5 B parameters, **QLoRA is not needed for memory**: LoRA on an
fp16 base already fits locally. QLoRA is kept because #4478 chose it for
step D and because LoRA-fp16 versus QLoRA on the same machine isolates
what NF4 costs in held-out KL. That comparison matters for a later,
larger model where QLoRA would be required.

## Time estimates

**Assumptions.** Forward pass `2P` = 0.72 GFLOP per token; training with
weight gradients `6P` = 2.15 GFLOP per token; LoRA/QLoRA (activation
gradients but no base-weight gradients) `4P` = 1.43 GFLOP per token,
plus `2P` when checkpointing. Attention at 64 tokens adds under 1 %.
Sustained throughput at these small batches is **assumed** to be 25 %
of peak on the 1660 SUPER (2.5 TFLOPS fp16, 1.25 fp32), 20 % on the T4
(13 TFLOPS fp16), 30 % on the L4 (36) and A100 (94). These utilization
figures are the weakest numbers in this note; the first measurement
replaces them.

| Workload | FLOPs | 1660 SUPER | T4 | A100 |
| --- | --- | --- | --- | --- |
| Frozen encode, 100 k texts × 64 tokens | 6.4 M × 0.72 G = 4.6 PFLOP | ≈ 31 min fp16, ≈ 61 min fp32 | ≈ 6 min | ≈ 1 min |
| LoRA, query side, 1,000 steps (512 k tokens) | 512 k × 1.43 G = 0.73 PFLOP | ≈ 5 min | ≈ 1 min | seconds |
| QLoRA, same | same, plus dequantization | ≈ 6–10 min (1.3–2× LoRA, assumed) | ≈ 1–2 min | seconds |
| Full, query side, 1,000 steps | 512 k × 2.15 G = 1.1 PFLOP, plus the optimizer | does not fit | ≈ 1.5 min compute + ≈ 1 min optimizer | ≈ 0.5 min |
| LoRA, shared tower, `K = 64`, checkpointed, 1,000 steps | 8.7 M × 2.15 G = 18.7 PFLOP | ≈ 2 h | ≈ 24 min | ≈ 3 min |

- **The optimizer step is not free in the full fine-tune.** AdamW reads
  and writes about 18 B per parameter, so roughly 9–20 GB of memory
  traffic per step; at the T4's 320 GB/s that is 30–60 ms per step,
  comparable to the compute at `B = 8`. The A100 (about 1.5 TB/s) cuts
  it to about 10 ms.
- The 100 k-text figure is a unit, not a dataset size. The size of the
  real bookmark set is not recorded in this repository.
- Every run here is minutes long except the shared tower at realistic
  `K`. #4474 has no resume, so a run must finish inside one Colab
  session; at these sizes it does.

## Teacher, split and run record: what carries over

**Unchanged.**

- **Teacher.** `softmax(−d/τ)` over the same ordered candidates, with
  `d` the exact integer tree distance and `τ` from `objective/1`. The
  true folder of a query and its candidates are fixed, so the int32
  `[Q, K]` distance table is fixed data. For a run outside the JAX
  loop, it is exported once (from SWI or the #4469 kernel, checked
  against `anc_spec_dist/4` on the super-root mapping from #4474) and
  used as is. Distances stay integers until divided by `τ`.
- **Held-out split.** Same `train_query/1` and `heldout_query/1`, same
  rule: the sampler indexes training rows only. Held-out KL is the
  declared KL without the L2 term, at the step counts in `eval_at`.
- **Sampling.** Frozen modes run in #4474's JAX loop, unchanged. The
  tuned modes need the encoder inside the step, and the LoRA and NF4
  tooling is PyTorch. Proposed: a PyTorch runner for the tuned modes
  that **replays the sampled-row sequence from #4474's trace mode**, so
  every encoder sees the same queries in the same order. This replaces
  "same seed, same generator" with "same rows", which is the stronger
  guarantee. The alternative, a JAX port of Qwen with LoRA in JAX, is
  open question 1. No NF4 path in JAX is assumed.
- **Readback and invariance.** `--report-every` must still not change
  the update sequence, and the PyTorch runner gets #4474's check 2.

**What the run record adds.** #4478 already puts encoder, revision,
pooling, prefixes, normalization, token limit, quantization and adapter
rank in the spec, so they reach the record through the spec hash. Listed
here so the record can be read without re-deriving them:

| Field | Source | Why |
| --- | --- | --- |
| Encoder name, checkpoint revision and sha256, tokenizer revision and sha256 | spec | which weights produced the vectors |
| Contract: layer, pooling, padding side, end-of-text rule, max tokens, truncation, normalization, centering-vector hash | spec | a different choice is a different encoder |
| Frozen table manifest hash (per table), or token-table hash | data | the vectors or token IDs actually used |
| `tune/2`: mode; for LoRA rank, alpha, dropout, targets, which side (query only, shared, cached with `R`) | spec | what was trained |
| `quantize/2`: type, double quantization, block size, compute dtype | spec, runner | NF4 changes scores |
| Optimizer term (AdamW: learning rates for adapter and student parameters, betas, weight decay) | spec | see open question 3 |
| Sampled-row trace hash and the run it came from | run | which rows, in which order |
| Hardware: GPU name, memory, compute capability, driver, CUDA version; host kind (local, WSL, Colab tier) | runner | float results and speed depend on it |
| Dtype and mixed precision: fp32, fp16 with loss scaling (scaler settings), bf16 | runner | float results |
| Attention kernel, gradient checkpointing, deterministic-algorithms flag | runner | float results in the last bits |
| Library versions: torch, transformers, peft, bitsandbytes, jax | runner | as #4474 records the JAX version |
| Peak device memory, wall time per phase (encode, train, eval), compile/load time | measured | confirms or replaces the estimates above |

Fitted adapter and student tensors are written as `fitted/3` with
#4478's `tensor(File, [shape, dtype, axis_sha256, sha256])` reference.

## Checks specific to step D

1. **Step 0 equals frozen.** LoRA's second matrix starts at zero, so at
   step 0 the query vectors, scores and loss equal the frozen-Qwen run
   on the same tables (exact in fp32; within tolerance in fp16). For
   QLoRA the reference is frozen **NF4** Qwen, not frozen fp16 Qwen.
2. **SWI replay** after the encoder, as #4478 defines: SWI reads the
   pooled vectors the runner reports for a small fixture and checks
   candidates, scores and loss.
3. **Frozen-table parity.** The vectors the tuned runner computes at
   step 0 for the query side equal the frozen table within tolerance.
   This catches a pooling, padding or centering mismatch between the
   table builder and the runner.
4. **CPU baseline.** #4474's check 1 applies to LoRA in fp32 on a tiny
   fixture. Whether NF4 runs on CPU depends on the bitsandbytes build;
   if it does not, QLoRA is checked against LoRA-fp32 only through the
   step-0 check and the held-out comparison.
5. **fp16 health.** Count inf/NaN in hidden states and pooled vectors
   over the whole frozen encode; fail the table if any.
6. **Determinism.** With deterministic algorithms on, two runs with the
   same trace give identical losses on one device; if a kernel cannot
   be made deterministic, the tolerance is measured and recorded.

## Comparing against MiniLM and the embedding sweep

**Held fixed across every run in a comparison:** fixture and data hash,
query order, the train / validation / held-out split, the candidate
lists, the teacher and `τ`, the objective, the student rule above the
encoder, batch size, step count, `eval_at` points, the sampled-row
trace, and the set of seeds.

**Metrics.** The primary metric is **held-out KL** at the declared step
counts, because it is what training minimizes. Also reported, not used
to claim a win: top-1 accuracy (student argmax is the true folder) and
expected hops under the student distribution, `Σ p · d`. The status
page warns that KL and expected hops are different objectives; one is
not evidence for the other.

**Fairness rules.**

- **Choices are made on validation, not held-out.** Pooling, layer,
  centering, learning rates and LoRA rank are chosen on a validation
  subset carved from `train_query/1`, with the same number of trials
  for every encoder. The held-out set is evaluated once per final
  configuration. Where validation is declared is spec open question 5;
  until then the carve-out is a fixed, hashed list in the run request.
- **Separate the encoder from the tuning.** Frozen Qwen is compared with
  the frozen sweep (this is the encoder comparison). Tuned Qwen is
  compared with the **same tuning applied to the best sweep encoder**
  (LoRA on MiniLM is cheap), not only with frozen MiniLM. Otherwise a
  win could be the tuning, not Qwen.
- **Same seeds.** At least three run seeds per configuration, the same
  seeds for every encoder.
- **Same hardware and dtype for the QLoRA-versus-full check.** QLoRA is
  rerun on the Colab machine that runs the full fine-tune, in the same
  compute dtype, so the gap is not a T4-versus-1660 or fp16-versus-bf16
  difference.
- **Report cost beside quality.** Wall time, peak memory and the
  encode cost per new query. A 0.5 B encoder costs far more per query
  than MiniLM at inference time.

**What counts as a win.** A Qwen configuration beats the best baseline
if its held-out KL is lower **on every seed** and the mean gap is
larger than the larger of the two seed spreads (max − min). Anything
less is reported as "no difference". For the internal checks:

- QLoRA is adequate if it is within the seed spread of LoRA-fp16
  (quantization cost) and of the full fine-tune (rank cost);
- the full fine-tune is only a check. If it beats QLoRA, that says the
  adapter is too small, and the rank or targets are revisited before
  any conclusion about Qwen.

**Data size.** The demo fixture (15 folders, 24 queries) is for
correctness only. A 0.5 B full fine-tune on 24 queries measures
memorization. No encoder comparison is meaningful until real data with
a held-out set of reasonable size is available.

## Order of work

After #4474's loop exists and the MiniLM step A and the sweep have run:

1. **Frozen Qwen tables, locally.** Encode once with mean and last-token
   pooling at two or three layers, fp16 and fp32 on a sample. fp16
   health check. Measure cosine spread with and without centering.
2. **Frozen Qwen in the sweep.** Pick the contract on validation; run
   #4474's loop unchanged; add it to the sweep table.
3. **Step B or the slot layer on Qwen vectors**, only if it was chosen
   for MiniLM, so the comparison stays like for like.
4. **The PyTorch runner for tuned modes** on the demo fixture: replayed
   rows, step-0 check, SWI replay, reporting invariance. Locally.
5. **LoRA-fp16 and QLoRA, query side only, locally.** The matched LoRA
   on the best sweep encoder.
6. **Colab.** Full fine-tune (T4 fp16 mixed, or L4/A100 bf16) and QLoRA
   rerun on the same machine. The notebook clones the repository at a
   commit, installs pinned versions, reads uploaded tables and writes
   the run record and tensors back; no logic lives in the notebook.
7. **Shared tower on Colab**, only if the query-side result is a win.

## Open questions for dot

1. **Framework for the tuned modes.** A PyTorch runner that replays
   #4474's sampled rows, beside the JAX loop; or a JAX port of Qwen
   with LoRA in JAX (no QLoRA)? The first keeps NF4 and standard
   tooling; the second keeps one loop.
2. **Query side only first?** Is the asymmetric start acceptable, and is
   the cached shared tower (stale between refreshes) allowed at all?
3. **Optimizer.** The tuned modes need AdamW. #4474 starts with SGD and
   names Adam as a later `optimizer/2` term, whose moment buffers join
   the resident state. Add it before step D, with separate learning
   rates for adapter and student parameters?
4. **Validation split.** Accept a hashed carve-out of `train_query/1`
   in the run request until spec open question 5 settles where splits
   are declared?
5. **Private data on Colab.** May the real bookmark tables (token IDs,
   frozen vectors, distances) be uploaded to Colab and Google Drive? If
   not, Colab runs are limited to public or synthetic data, and the
   full fine-tune check moves to a rented or local machine.
6. **fp16 fallback.** If Qwen overflows in fp16 on Turing, is fp32
   locally (about half speed) acceptable, with bf16 only on paid Colab?
7. **Which full fine-tune is the reference:** T4 fp16 mixed (free) or
   A100 bf16 (paid, matches the checkpoint's dtype)?
8. **Is the full fine-tune worth running at all?** LoRA-fp16 versus
   QLoRA already isolates quantization locally. The full fine-tune only
   tests the rank restriction.
9. **Centering** as an encoder contract option, applied to every
   encoder in the sweep or only to Qwen?
10. **Win threshold.** Three seeds and "every seed plus gap larger than
    the spread": enough, or a stricter rule?
11. **Resume.** Runs fit one Colab session at the sizes above. If real
    data makes them longer, #4474's resume question comes back.

## Out of scope

- Any implementation.
- The WAM circuit's encoder (distilling Qwen into ModernBERT), which is
  [WAM_CIRCUIT_ENCODER_PROPOSAL.md](WAM_CIRCUIT_ENCODER_PROPOSAL.md).
  This note uses Qwen directly as the filing student's encoder.
- Newer or larger Qwen models. The memory table is for 0.5 B only.
- Mixing two encoders in one student.
