# Observed word sense embedding: plan

John's idea (Dec 23), a companion to the *a priori* sense embedding of
[`SENSE_EMBEDDINGS.md`](../wam_circuit_grammar_register/SENSE_EMBEDDINGS.md)
(#4578). There a word's sense vector is declared ahead of time: the
grammar's gate picks a sense id, and the vector is learned per sense or
per concept. Here the sense vector is *observed* from a masked language
model, one per sentence:

- `a` = BERT's embedding of the sentence with the word replaced by `[MASK]`
- `b` = BERT's embedding of the same sentence with the word present
- the observed sense vector is the point halfway along the rotation from
  `â = a/|a|` to `b̂ = b/|b|` on the unit sphere, which is
  `o = (â + b̂) / |â + b̂|` (the geodesic midpoint). It is undefined when
  `â = −b̂`; such sentences are refused and counted, never returned as NaN.

The question is whether these per-sentence vectors cluster, and whether
the clusters' centroids behave like the declared senses and concepts.

Model: classic `bert-base-uncased` (John's hardware, 6 GB GTX 1660
SUPER; it is already in the PC's cache from #4513). The run needs the
real weights, so it goes on John's PC. Everything else is built and
tested on CPU with a tiny random-weight BERT.

## What "the embedding of the sentence" is

Two readouts, both from the last hidden layer (a `--layer` flag, default
the last), both predeclared:

1. **Pooled (John's definition, primary).** Mean of the last hidden
   states over the sentence's non-special tokens, attention-masked so
   padding never counts. In the masked sentence the `[MASK]` token is one
   of those tokens. Risk, stated up front: `a` and `b` share every token
   but one, so `cos(â, b̂)` will be near 1 and `o` near `b̂`, and the rest
   of the sentence (its topic, its template) may dominate. The run
   reports the distribution of `cos(â, b̂)` so this is visible.
2. **Token.** `a` is the hidden state at the `[MASK]` position, `b` the
   hidden state at the word's own position. The masked state is what the
   context expects in the slot; the present state is the word read in
   that context. This isolates the slot, at the cost of not being a
   sentence embedding.

Each target word must be one WordPiece in the model's vocabulary and must
occur exactly once in its sentence, so the mask swaps one token for one
token and positions line up. The code checks both and refuses otherwise.

Baselines for every readout: `â` alone (context only, no word), `b̂`
alone (plain contextual embedding). Exploratory, not predeclared: the
tangent `d = (b̂ − â)/|b̂ − â|`, "what the word adds", which is orthogonal
to `o` and may carry more of the word; and mean-centred versions (subtract
the mean vector over all sentences before normalising), since raw BERT
vectors are known to crowd into a narrow cone.

## Words, senses and sentences

The sense inventory is #4578's `grammar_register.pl` (`sense_of/4`,
`sense_concept/2`, `concept_anchor/2`), with the same sense ids:

| Word | Senses (concept) |
|---|---|
| sick | `ill` (illness), `great` (praise) |
| cool | `chilly` (cold_temp), `excellent` (praise) |
| can | `container`, `able` |
| fly | `insect`, `travel_by_air` |
| awesome | `awesome_great` (praise), anchor of praise |
| cold | `cold_chilly` (cold_temp), anchor of cold_temp |

`can` and `fly` change part of speech between senses, so BERT should
separate them easily: they are the positive control. A test checks that
the Python table matches the `.pl` facts.

All sentences are made up, from templates with a few filler slots
(about 10 templates per sense, about 4 fillings each, roughly 40
sentences per sense, 400 in all). No Pearltrees or other private text.
Two confounds are designed in rather than left to chance:

- **Register.** In the a priori demo `sick` is `ill` in formal text and
  `great` in casual text. Here `sick`/`ill` also gets casual templates
  ("ugh i'm so sick today lol, staying in"), so we can see whether the
  clusters follow the sense or the register. Each sentence carries a
  register label and the run reports clustering against it too.
- **Template.** Templates are split into two disjoint halves per sense
  for the held-out test below, so a centroid can't succeed by memorising
  wording.

## Tests of the vectors

For each ambiguous word (sick, cool, can, fly), seeds 0 to 4:

- **Q1, clusters.** Spherical k-means (cosine, k = number of senses, 20
  restarts) on that word's vectors; adjusted Rand index (ARI) and purity
  against the gold sense, and for `sick` against register.
- **Q2, held-out centroids.** Sense centroids from one half of the
  templates (the split re-drawn per seed); nearest-centroid accuracy on
  sentences from the other half.
- **Q3, concepts, the link to the a priori senses.** The anchors
  (awesome for praise, cold for cold_temp) have their own ten templates,
  disjoint from the target words' templates. The main test is the
  *within-word crossed contrast*, where the word's identity cancels:
  - cool: ½·[(cos(c_chilly, c_cold) − cos(c_chilly, c_awesome)) +
    (cos(c_excellent, c_awesome) − cos(c_excellent, c_cold))]
  - sick: cos(c_great, c_awesome) − cos(c_ill, c_awesome) (ill has no
    anchor)

  where c is a centroid. The a priori concept map predicts both are
  positive. Beside them: the per-sense margin
  `cos(c_sense, own anchor) − cos(c_sense, other anchor)` and the
  analogue of the a priori rotation arm, whether the sense offset
  `c(word, sense) − c(word)` points toward `c(anchor) − c(word)`
  (cosine > 0). Intervals come from a template bootstrap (1000 draws,
  templates resampled within each word and sense), paired across arms.
- **Matched substitution (diagnostic, dot).** Eight neutral frames take
  *both* anchors ("the lake was awesome / cold"), so the anchors' masked
  vectors are identical frame by frame and the masked-only `â` has zero
  own-vs-other margin by construction. The contrasts are recomputed with
  these anchor centroids. A different question from the gate, reported
  only.
- **Random-weight nulls.** BERT-base's architecture and tokenizer with
  random weights, init seeds 0, 1 and 2, in the same run as the trained
  model, on the same template splits and the same bootstrap draws. Word
  overlap between templates alone can give small positive contrasts (a
  tiny random BERT does on CPU), so the nulls show how much of a result
  the trained weights are responsible for. M1 and M2 are reported for
  each null too, without extra gates.

Revision before any real run (Dec 23): Q3 first used shared frames for
targets and anchors, with `â` as the control `o` had to beat. In a shared
frame a sense and its anchor have the same masked vector, so that control
won trivially. Replaced by the disjoint anchor templates and crossed
contrast above, with matched substitution kept as a diagnostic (agreed
with dot before the PC run).

## What counts as a match (fixed before the PC run)

- **M1 (senses cluster).** Pooled `o`: ARI ≥ 0.5, averaged over sick,
  cool, can and fly and over seeds.
- **M2 (centroids carry over).** Pooled `o`: held-out nearest-centroid
  accuracy ≥ 0.8, same average.
- **M3-alignment (concepts line up with the a priori map).** Pooled
  `o`: both crossed contrasts (cool, sick) > 0 with the 95% template
  bootstrap interval above 0.
- **M3-trained-weight increment (gate, dot).** For both crossed
  contrasts, pooled `o` of the trained model minus the mean of the three
  nulls' pooled `o`, > 0, with the 95% interval of the per-draw paired
  differences (the same template draws for every model) above 0. This is
  evidence on this corpus and this null ensemble, not proof that
  pretrained semantics caused the difference.
- **M3-increment (diagnostic, not a gate).** `contrast(o) − contrast(â)`
  and `contrast(o) − contrast(b̂)` with paired bootstrap intervals:
  passing alignment alone doesn't show that adding the word, or taking
  the midpoint, helped.
- **Refusals.** Any refused row in a predeclared arm (`o`, `â`, `b̂`) of
  the trained model, or a refused row in a null's pooled `o`, fails the
  gates it feeds, with the count reported. Exploratory arms count their
  refusals separately.

M1 and M2 are also reported for sick and cool alone: can and fly are
part-of-speech controls and carry no claim about senses within one part
of speech. Within-register clustering is reported for sick and cool
wherever both senses have at least 8 sentences in that register.

No metric is swapped after the run.

The token readout and every baseline are reported beside these with the
same metrics. If the pooled `o` fails and the token `o` passes, that is
reported as such, not substituted. The register ARI for `sick` is
reported; if it beats the sense ARI, M1 is noted as register-driven.

## Outputs

One JSON of counts and figures (no sentences beyond the templates, which
are in the repo anyway), and, if matplotlib is present, a 2-D PCA plot of
each word's `o` coloured by sense. The JSON's receipt holds the corpus
SHA-256, the model and tokenizer revision (Hugging Face commit hash),
the null init seeds, the split template ids per seed, the bootstrap seed
and the per-draw `o` contrasts of every model. Beside the gates it
reports the Q2 majority baseline, template counts, and the distribution
of `cos(â, b̂)` and of the angle from `o` to `b̂` (half the `â`–`b̂`
angle). Template splits are drawn once per seed and shared by every
readout, arm and model; the run checks that no sentence, plain or
masked, is on both sides. The centred arm's Q2 centre is fitted on each
split's fitting templates only. Results go in a draft PR; nothing
merges until John says so.

## Files

- `corpus.py`: the templates, sense inventory and matched frames.
- `observed_sense.py`: encoder wrapper, midpoint, clustering, metrics,
  plots, CLI (`--tiny` for a CPU smoke run, `--null-seeds` for the random-init nulls).
- `tests/test_observed_word_sense.py`: midpoint math (unit norm, equal
  angles, `a = b` gives `â`, antipodal refused, scale invariance), the
  one-WordPiece and exactly-once checks, mask position, pooling ignores
  specials and padding (a sentence alone and in a padded batch give the
  same vector), template split disjointness, inventory matches the `.pl`,
  k-means and ARI on known cases, and an end-to-end run on a tiny random
  BERT (finite outputs, expected keys, same JSON for the same seed).
