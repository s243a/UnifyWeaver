# Word senses as contexts: the word "normal"

A small demo of A7's context gating (#4521, lowered in #4539) with a
trained classifier in front of it. The word "normal" has a different
meaning in each of three fields:

| Field | "normal" means | Example |
|---|---|---|
| geometry | a vector perpendicular to a surface | "compute the normal vector to the plane" |
| statistics | the Gaussian distribution | "the residuals follow a normal distribution" |
| everyday | ordinary, usual, nothing strange | "it was just a normal day at work" |

Each field is a context with its own rule rows (`normal_senses.pl`). The
classifier reads the words around "normal" and scores the fields. The gate
passes the picked field's id, which is the sense id of "normal", to the
rule tables, and the rules stay exact.

## How it works

- **Rule tables.** Six claims about "normal", each asked of every field.
  Geometry and statistics state definitions as hard rules ("the normal is
  at right angles to the surface" is true in geometry; "a normal
  distribution is skewed" is false in statistics). Everyday usage is a
  default (soft). "Normal means close to the usual or average case" is
  answered softly by two fields, everyday use and statistics, which is
  where a sentence like "a normal person is about average height" sits.
  A field with no rule for a claim answers *unknown*.
- **Encoder.** Frozen. The default is a hashed bag of words and character
  trigrams (a fixed random projection, 1024 dimensions, nothing learned),
  standing in for a small embedding model. `run(encode=...)` takes any
  frozen encoder, for example e5 or MiniLM vectors computed on a machine
  that has the model.
- **Training.** A linear classifier on the frozen vectors. Every sentence
  asks all six claims, and the target is the exact answer in the
  sentence's own field. The loss is on the blended readout
  Σ_c π_c · (for^c, against^c), π = softmax(logits)
  (`relaxed_logic.context_mix`). The rule tables are exact constants, so
  the gradient reaches only the classifier. The field labels only select
  each sentence's six target answers; there is no direct
  field-classification loss, so the classifier learns the field from
  which claims hold. "Typical" alone can't tell statistics from everyday
  use, but the two fields' full answer vectors differ.
- **Inference.** The logits become integer scores (round(8 · logit)) and
  go through the exact pick-and-route circuit
  (`cir_run_context_infer/4`): the top field is picked when it leads every
  other by θ = 8 (one logit), and otherwise every field is reported.

## Results

`python3 examples/wam_circuit_word_senses/normal_senses_demo.py` (CPU,
about 4 s; made-up sentences, 71 for training from 18 templates, 40 held
out from 9 other templates):

| | Train | Held out |
|---|---|---|
| Top field right | 100% | 90% |
| Sentences picked (margin cleared) | 100% | 60% (24/40) |
| Field right when picked | 100% | 100% (24/24) |
| Claims right when picked (6 per sentence) | 100% | 100% |
| Claims right when every field is pooled | 38.5% | 37.9% |

The exact Prolog circuit agrees with the Python pick and lookup on all
240 held-out (sentence, claim) cases.

On these sentences the margin kept every wrong top field out: the
held-out sentences it wasn't sure of went to the per-field report. That
is a description of this run, not a calibrated confidence, since θ was
set by hand. Pooling every field (no
context at all) gets most claims wrong, because an everyday sentence then
"says" that the normal is perpendicular to a surface.

Sentences between fields (no labels; weights geometry / statistics /
everyday):

| Sentence | Weights | Inference |
|---|---|---|
| a normal person is about average height | 0.06 / 0.36 / 0.58 | report every field |
| most days at work feel normal and close to average | 0.08 / 0.29 / 0.63 | report every field |
| the normal range of scores for most kids in the family | 0.48 / 0.32 / 0.19 | report every field |
| the normal vector of the face in the photo | 0.91 / 0.06 / 0.03 | geometry |
| the normal vector to the plane | 0.90 / 0.06 / 0.04 | geometry |
| the residuals follow a normal distribution | 0.07 / 0.84 / 0.09 | statistics |
| it was just a normal day | 0.07 / 0.16 / 0.77 | everyday |

"A normal person" leans towards everyday use with a real share for
statistics, as expected. "The normal range of scores" gets the wrong top
field (geometry); the margin catches it and reports every field instead.
The hashed encoder knows only the training vocabulary, so this is the kind
of sentence a real embedding model should fix.

Limits: the sentences are made up and few, the encoder is a stand-in, and
θ = 8 is set by hand. A calibration claim would choose θ on a separate
labelled split, using the integer margins, and then test once on
templates that neither training nor that choice has seen.

## What the gate could pass

The gate sits between the classifier and the rule tables. Three things
could go through it: the embedding, a Boolean, or an id. Each one below is
a small circuit on today's IR ops (`affine`, `boolean`, `reglu`,
`index_read`) in `normal_senses.pl`, and
`tests/test_wam_circuit_word_senses.pl` checks each claim.

### A sense id (what the demo uses)

`gate_pass_id/4`. The gate passes an integer wire. Two exact lookups
follow: the field id picks the sense of "normal" from a sense table
(`index_read(sense, sense_of_normal, cx_ctx)`), and the sense id picks the
rule rows at sense·N + i, which is `cir_lower_context_route/4`. The
answer equals the routed answer for every field and claim. Supported
today.

One thing the test found: an id out of range makes the first read
`incomplete` and return 0, and 0 is a valid sense, so the route alone
would answer for geometry. Validity has to travel separately from the
id: each lookup gets its own guard, and the final answer is masked by
the conjunction of the guards (here the sense read's and the route's
own). A fallback 0 can't stand in for validity, because index 0 is
valid.

With one word, the sense id is the field id. With many words, the sense
table becomes word × field, which is still one `index_read`.

### A Boolean

`gate_pass_bool/4`. The gate passes 0/1 wires. Each field's answer is
masked with `boolean(and(on_c, for_c))` and the masked answers are pooled
with `or`. Supported today.

- **One bit per field (one-hot)** gives the same answer as the id: it is
  the id written in unary, and the pick already computes these bits
  (`picked_c` in `cir_lower_context_pick/4`). It costs C wires and C masked
  copies of every answer instead of one routed read.
- **A single Boolean**, such as "the technical sense", switches geometry
  and statistics on together. Their rows pool, and the answer no longer
  says which sense was meant: in a geometry sentence, "normal means close
  to the average case" comes out true, from the statistics rule.

### An embedding

`gate_pass_embedding/6`. The gate passes the embedding: D integer wires,
each gated by `reglu(g_d, gate, e_d)`, a gated activation. That part is
supported. For a rule to use the vector, the circuit has to turn it into
a bit: a dot product with a prototype (`affine` with integer weights)
and a threshold (`boolean(ge(score, θ))`), ANDed with the gate so that a
closed gate gives 0 even at θ ≤ 0. Every op exists, but the bit is now
derived from a classifier (the prototype and threshold, fixed in the
example) rather than stated as a rule. In the test, one unit on one
dimension flips it. Exact rules were the point of the rule tables.

Not supported yet:

- **Vector wires.** An embedding is D separate scalar wires; there is no
  vector type.
- **Real values in exact mode.** Values must be integers on the FP32 grid
  (±2^24), so an embedding has to be scaled and rounded first, and every
  product and partial sum must stay exact. A fractional value is a
  contract error, not a rounding.
- **Training in the circuit.** Nothing in exact mode trains weights;
  learning happens in the relaxed mode. Weights learned there can still
  be supplied as fixed integer coefficients, as long as every op stays
  exact.
- **Embedding to rule rows.** `wam_circuit_contexts` takes rule rows of
  0/1 bits only. Nothing lowers an embedding into rows automatically.
- **A smoothed read with a fractional index** (A3) is a different thing:
  it blends neighbouring table slots, and it belongs to smoothed mode, not
  exact mode.

### Why the id

- **Rules stay exact.** The id only chooses which rows are read. No
  learned value enters the logic as evidence, so a hard fact stays hard
  inside its field, as A7 requires ("the classifier suggests scope, not
  truth").
- **It keeps which sense was meant.** A single Boolean loses it; one-hot
  Booleans keep it but are the id in a costlier form.
- **It fails loudly.** An id out of range is `incomplete`, never a wrong
  row, once each lookup is guarded.
- **The embedding still does its job**, on the classifier side. It decides
  the scores, which decide the id, and in training the blend over fields
  carries the gradient back to the classifier.

## Files

- `normal_senses.pl`: the fields, claims and rule tables; JSON dump and
  exact inference for the Python side; the three gate circuits.
- `normal_senses_demo.py`: sentences, frozen encoder, training, held-out
  evaluation, and the cross-check against the exact circuit.
- `tests/test_wam_circuit_word_senses.pl`, `tests/test_wam_circuit_context_mixing.py`:
  the tests, run in CI next to the context gating suites.
