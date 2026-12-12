# Proposal: Text encoder for the WAM circuit (ModernBERT distilled from a Qwen coder model)

Status: Draft / discussion
Implementation checklist: [docs/WAM_CIRCUIT_STATUS.md](../WAM_CIRCUIT_STATUS.md)
Parent: [WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md) (Theory item 3, A6, A8, A13)

## Summary

The WAM circuit reads text (code, JSON, Prolog queries) through a learned
encoder. This proposal uses **ModernBERT-base with one or more added
layers** as that encoder, and trains the added layers to reproduce the
hidden representations of **Qwen2.5-Coder-0.5B**, matched over text
segments the two tokenizers agree on. The encoder is written in **JAX**,
the main research backend (A13), using an existing JAX port of ModernBERT
if one is faithful to the official weights.

The goal is an encoder that:

- is small and fast enough to run on every outer-loop iteration, and on a
  phone;
- attends in both directions, so each token's vector reflects the whole
  input;
- carries the broader code knowledge of a larger code model, through
  distillation.

## Why the encoder runs inside the loop

Embeddings cannot simply be computed once and cached at run time:

- **Outer loop (text or JSON feedback, A8).** Each outer iteration can
  produce text that did not exist before, so the encoder runs once per
  outer iteration.
- **Inner loop (vector feedback).** Within one outer iteration the token
  embeddings are fixed, so they are computed once and reused across inner
  steps.

Caching *is* fine for preparing a fixed distillation dataset (teacher
features for a fixed corpus). It is not fine for the running system.

Text feedback is not differentiable (Theory item 5), so the encoder does
not have to share a framework with the circuit to be *correct*: calling it
once per outer iteration from another framework only costs latency.
Sharing a framework (JAX) matters for speed, and becomes necessary if
gradients must later flow from the circuit back into the encoder.

## Model choice

| | Qwen2.5-Coder-0.5B (teacher) | ModernBERT-base (student backbone) |
|---|---|---|
| Kind | decoder (causal) | encoder (bidirectional) |
| Size | about 0.5B parameters | about 149M parameters |
| Code in training data | yes, a code-specialized model | yes, deliberately included |
| Context length | long | 8,192 tokens |
| Strength for us | broad knowledge of many programming languages | full-context token vectors, smaller and faster |

The working assumption is that the larger, code-specialized Qwen model
knows more about code, and that ModernBERT's bidirectional attention and
smaller size make it the better encoder to run. Distillation is meant to
get both. Phase 0 (below) tests the assumption before training anything.

## Architecture

```
text ──▶ ModernBERT-base (pretrained; frozen, then optionally top layers unfrozen)
            │
            ├──▶ backbone features (bidirectional)            ─┐
            │                                                  ├─▶ encoder output
            └──▶ K added transformer layers ─▶ projection ─▶  ─┘     (concatenated)
                 (trained to match Qwen features over aligned segments)
```

- **Added layers.** K new transformer layers (start with K = 1 or 2) on
  top of ModernBERT, followed by a linear projection to the teacher's
  hidden size.
- **Encoder output.** The backbone features and the distilled features
  are concatenated. The circuit's input projection or attention layer
  (Theory item 3) reads both. The distilled branch brings the teacher's
  knowledge; the backbone branch keeps ModernBERT's right-hand context,
  which a causal teacher cannot supply (see "Alignment" below).

## Alignment: matching segments across two tokenizers

The two models split text into different tokens, so their vectors cannot
be matched token by token. Instead, match **aligned segments**: the
shortest runs of tokens (token n-grams) in each model that cover exactly
the same characters.

1. Tokenize the text with both tokenizers, keeping each token's character
   offsets.
2. Collect the character positions where *both* tokenizations have a
   token boundary.
3. Each stretch between consecutive shared boundaries is one aligned
   segment. It is one or more tokens in each model, covering identical
   text.
4. Average each model's vectors over the segment's tokens, giving one
   teacher vector and one student vector per segment.

**Which teacher vector stands for a segment (Phase 1 ablation).** Because
Qwen reads left to right, the vectors of a segment's early tokens have not
seen the rest of the segment, while the vector of its last token has seen
all of it. Averaging the teacher over the segment therefore mixes in
partial views. Compare two teacher summaries, keeping the student side as
the average of ModernBERT's vectors over the segment:

- the teacher's **mean over the segment**;
- the teacher's **last-token vector** of the segment.

The comparison is cheap, since both come from the same forward pass. One
caution: a decoder's last-token state also carries its prediction of the
*next* token, so it is not a pure summary of the segment either. Measure
rather than assume which works better.

Segments can also be coarsened to units the circuit cares about, such as
one JSON key or value, one Prolog term, or one identifier, by merging
aligned segments within each unit.

**Causal teacher, bidirectional student.** A Qwen vector at a position
reflects only the text before it, while ModernBERT sees both sides.
Matching the teacher exactly would teach the added layers to ignore the
right-hand context. Two measures limit that:

- matching over segments and units, not single tokens;
- keeping the backbone features in the encoder output.

## Training

**Losses** (per aligned segment, after the projection):

- cosine distance between student and teacher vectors;
- mean squared error on normalized vectors;
- optionally, a relational loss that matches the segment-to-segment
  similarity matrices of teacher and student. This is unaffected by a
  rotation of the teacher's space and complements the direct match.

**Teacher layer.** Which Qwen layer to match is an experiment. Middle
layers are often the most useful as features; Phase 0 probes several.

**Phases.**

0. **Probe baseline (decides whether distillation is worth it).** Freeze
   each candidate encoder and train a small probe on its features for
   tasks the circuit needs: the type of a term, which variable a binding
   refers to, the JSON path of a value. Compare:
   - Qwen2.5-Coder-0.5B, frozen;
   - ModernBERT-base, frozen.

   If ModernBERT alone matches Qwen, skip distillation and use ModernBERT
   with a task-trained adapter.
1. **Distill the added layers.** Backbone frozen; train only the added
   layers and the projection on the losses above.
2. **Fine-tune (optional).** Unfreeze the top ModernBERT layers with a
   low learning rate, keeping the distillation loss and the soft
   constraints described below.
3. **Train with the circuit.** Use the circuit's own objectives: the WAM
   teacher with DAgger (A9), and query generation and execution (A6). The
   distillation loss stays as a regularizer.

**Keeping ModernBERT's knowledge when its layers are unfrozen (Phases 2
and 3).** Training the backbone on a small new dataset risks catastrophic
forgetting, or collapsing its representations. Keep a frozen copy of the
original ModernBERT and add two soft constraints, **each with its own
weight**, because they do different jobs:

1. **Representation anchoring (weight λ_anchor).** Penalize the distance
   (cosine or mean squared error) between a fine-tuned layer's output and
   the original model's output at the same layer, on the same input. This
   preserves what that layer already does.
2. **ModernBERT's own masked-language-modeling loss (weight λ_mlm).**
   Computed through its original prediction head on the backbone's top
   layer (the layer the added layers sit on), applied to the new data.
   This teaches the backbone the new domain. It does not, by itself, show
   or prevent what was forgotten.

**Starting configuration.**

- Unfreeze the upper backbone layers first; keep the lower layers frozen.
- Anchor the layers just below the circuit, the backbone's top layers
  that feed the added layers and the circuit.
- Measure forgetting directly: keep a **fixed held-out set of general text
  and code**, and track the fine-tuned backbone on it (its masked-token
  loss, and the distance from the frozen model's representations).

**Relaxing the anchor.** Loosen λ_anchor only when both hold: circuit
performance is improving, and the held-out general set still looks good.
A candidate schedule is λ_anchor = λ₀ / (1 + N / N₀) for N new examples.
It matches a Bayesian reading: a fixed-strength prior toward the original
model, against a task loss averaged over N examples, loses weight like
1 / N. The schedule applies to the anchor only. λ_mlm is not relaxed
automatically, so loosening the pull toward the old representations
does not also switch off useful language training.

**Related methods**, for comparison when evaluating:
- L2-SP, which penalizes weight drift from the pretrained weights;
- Learning without Forgetting, which distills the original model's
  outputs;
- elastic weight consolidation, which weights the drift penalty by each
  weight's importance.

Representation anchoring constrains behavior rather than weights, which
leaves the weights free to move wherever the outputs are unaffected.

**Cost.** Anchoring needs the original model's layer outputs. For a fixed
training corpus they can be computed once and stored, like the teacher's
features, for the few anchored layers. Otherwise it costs one extra
forward pass of the frozen copy.

**Data.**

- Source code in many languages. Use permissively licensed sources and
  check each dataset's license terms.
- JSON: WAM states serialized as JSON, JSON-diff memory streams (Theory
  item 4), knowledge-base facts.
- Prolog: UnifyWeaver's own fixtures and examples.

Teacher features for this fixed corpus can be computed once and stored.

## Framework: JAX

- **Student.** Candidates, to be checked in this order:
  1. the jaxgarden ModernBERT implementation (Flax NNX);
  2. the Keras 3 conversion of ModernBERT-base, run on the JAX backend.

  Before training, check that the port reproduces the official PyTorch
  model's hidden states on sample inputs, within a stated tolerance. A
  port that does not load the official weights, or does not match, is
  not used.
- **Teacher.** The teacher is frozen and never needs gradients, so it can
  run in any framework: KerasHub's Qwen classes on the JAX backend (check
  that the 0.5B coder checkpoint loads), or the standard PyTorch release.
  Its features are passed to JAX as arrays.

## Compute

**Start on free notebook services (Kaggle, Google Colab).** They are much
cheaper than renting hardware, and the early phases fit comfortably:

| Phase | What runs | Fits a free tier? |
|---|---|---|
| 0. Probe baseline | the two frozen models (Qwen 0.5B, ModernBERT-base) over a dataset, plus a tiny probe | yes: one free GPU (typically a T4 with 16 GB) |
| 1. Distill added layers | frozen ModernBERT-base, one or two new layers training | yes: one free GPU, or a Kaggle TPU (suits JAX) |
| 2. Fine-tune backbone | top ModernBERT layers unfrozen | possibly; free limits may start to pinch |
| 3. Train with the circuit | encoder plus circuit, longer runs | likely needs more |

Phase 0 decides whether the later phases are worth paying for.

**Working within free-tier limits.**

- **Session limits.** Sessions time out or disconnect, and Kaggle has
  weekly GPU/TPU quotas; check the current numbers, since they change.
  Save checkpoints often, so a cut-off run resumes instead of restarting.
- **Precompute the teacher.** Compute Qwen's features for the fixed
  training corpus once and save them as a Kaggle dataset or to Google
  Drive. This is allowed for a fixed training set (see "Why the encoder
  runs inside the loop"). Later runs then do not load Qwen at all, which
  saves time and memory.
- **Code lives in the repository, not the notebook.** The notebook only
  installs the code from GitHub and calls it. Runs are reproducible, and
  the same code runs on any machine.
- **Reproducibility.** Fix random seeds, and log the model checkpoints
  and library versions used, so results from different sessions can be
  compared.

**If the free tiers run out:**

- Google's TPU Research Cloud grants TPU time to researchers who apply;
- rented GPUs from a cloud GPU provider.

Managed "upload a dataset and fine-tune" services generally run fixed
recipes for supervised fine-tuning of language models. They do not fit a
custom distillation loss over aligned segments, or a JAX training loop.
Model-monitoring platforms (for example Fiddler AI) watch deployed models
for drift and performance; they do not train models, though one could
matter much later, once a model is deployed.

## Evaluation

- Probe accuracy (Phase 0 tasks) of the distilled encoder, against the
  teacher and against plain ModernBERT.
- Held-out cosine similarity to the teacher over aligned segments.
- Downstream circuit metrics (A1, A6, A9).
- Latency and memory per outer iteration, including on phone-class
  hardware.

## Open questions

- Which teacher layer, or combination of layers, to match.
- How many added layers (K), and whether to fine-tune the backbone.
- Which backbone layers to unfreeze and anchor, the weights λ_anchor and
  λ_mlm, and the schedule for relaxing λ_anchor (N₀), judged against the
  held-out general set.
- Segment granularity: raw aligned segments, or circuit-level units.
- Teacher summary per segment: mean over the segment, or the last
  token's vector (Phase 1 ablation).
- Whether a newer small Qwen model makes a better teacher than
  Qwen2.5-Coder-0.5B.
- How the circuit's interned atoms (integer IDs) relate to the encoder's
  subword tokens, so a constant seen in text maps to the right atom.

## Risks

- **Port fidelity.** A JAX port that differs subtly from the official
  model would quietly corrupt everything downstream. Hence the parity
  check before training.
- **Teacher adds little.** Phase 0 exists to find this out cheaply.
- **Licenses.** Check the licenses of both models and every dataset
  before training or publishing weights.
