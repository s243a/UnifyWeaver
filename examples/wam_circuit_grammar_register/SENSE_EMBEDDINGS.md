# A priori sense embeddings: a second layer over raw-word embeddings

John calls these the *a priori* word sense embeddings: the senses and
concepts are declared before training, and the gate picks one. (An
*observed* sense embedding, read off a masked language model sentence by
sentence, is a separate idea, not built here.)

A follow-up to the [grammar fill demo](README.md). There, the gate gives
every candidate word a sense id: the register and parse state pick the
word's role, and role and register pick its sense ("sick" is `ill` in
formal text and `great` in casual text). Here that sense id picks the
candidate's embedding, as a second layer on top of a raw-word layer:

| Arm | A word's vector in sense s | Second-layer parameters, effective (stored), D = 16 |
|---|---|---|
| W | `E[w]` (no second layer) | 0 (0) |
| S | `E[w] + Δ[s]`, a stored delta per word sense | 160 (176) |
| C | `E[w] + Δ[concept(s)]`, a delta per concept, shared by senses of different words that mean the same thing | 112 (128) |
| Cshuf | as C, with a shuffled sense-to-concept map of the same group sizes (a control) | 112 (128) |
| Flr | `E[w] + U_c V_cᵀ E[w]`, a rank-2 function of the base vector per concept | 448 (512) |
| Frot | `E[w]` turned by a learned signed angle θ_c in the plane of `E[w]` and the concept's anchor word vector (praise: "awesome", cold_temp: "cold") | 2 (8) |
| I | an independent vector per non-plain sense, no `E[w]` | 160 (176) |

Effective parameters are the rows of non-plain senses or concepts (for
Frot, the angles of the two anchored concepts); stored counts the tensors
as allocated, plain's and unanchored rows included. Each arm also keeps
integer maps (sense ids, sense to concept, concept to anchor), not
counted. `plain` (a word's only sense) is the identity in every arm, and
every second layer but I starts at the identity (Δ = 0, U = 0, θ = 0);
I's sense vectors start at random. Frot is
John's suggestion: the two vectors give the plane, the sign of the angle
gives the way round, so only one number per concept is learned, at O(D)
cost per word. It keeps each word's norm. If a word is its concept's
anchor, or the base and anchor are parallel or antiparallel, the plane is
undefined and the word is left as it is, with finite gradients (tested).
Concepts are declared in `grammar_register.pl` (`sense_concept/2`,
`concept_anchor/2`), next to the word-specific senses.

The scorer is `q(ctx) · e(w, sense) + b_w` plus the fill demo's grammar
evidence and register, unchanged. Training blends the registers' vectors
by the register softmax; inference takes the picked register's vector,
or the blend when no register is picked (20.6% of held-out sentences;
results with the oracle register and with the raw `E[w]` as the no-pick
fallback are in the JSON). This scores candidate *output* words only; it
does not yet give the input tokens of the context sense vectors.

## The question: transfer to a rare sense

Each of "sick" and "cool" has a frequent and a rare sense, and each rare
sense shares a concept with a frequent sense of another word:

| Word | Frequent sense (20 training targets) | Rare sense (k training targets) |
|---|---|---|
| sick | `ill`, "she was _ and stayed in bed" (formal) | `great` → praise, "the game was _ lol" (casual) |
| cool | `excellent` → praise (casual) | `chilly` → cold_temp, "the room was _ at night" (formal) |
| awesome | `awesome_great` → praise (casual) | |
| cold | `cold_chilly` → cold_temp (formal) | |

k is 0, 2 or 6. At k = 0 the rare sense is never a positive target, but
it is still a candidate in every softmax, so its scores still get
gradients (pushed down as a negative, and through shared parameters).
The fill demo's two templates whose blank draws sick or cool are left
out of training here, and `check_sense_counts` asserts the design for
every seed and k by the *routed* sense of every training target
(register, parse state, word), not by template: each rare sense exactly
k times, each frequent sense 20 times, nothing else for these four
words. These are oracle-routed counts: training blends the registers'
routes, so a sense also gets gradient through the other register's
route and as a negative candidate. Direct positives for a rotation angle
(anchored concepts, words other than the anchor): praise 20 + k (cool's,
and sick's from k = 2), cold_temp k (cool's only, so 0 at k = 0);
illness has no anchor, so its 20 positives aren't rotation targets. The held-out sentences use other
wording, are disjoint from training, and are the same for every k and
arm within a seed. All sentences are made up. Seeds 0 to 4, paired.

**Metrics.** On held-out rare-sense sentences, the share of distractors
the target outscores (ties ½), macro-averaged over the two rare senses:

- *Predeclared:* distractors are same-class adjectives with no sense for
  the context (old, new, big, quick).
- *Exploratory, added after the first run:* those adjectives are rarer
  training targets than sick and cool, so a word's bias alone can beat
  them (frozen W scores 1.0 on it, and trained W is near the ceiling at
  k = 0). The approximately frequency-matched distractor is the frequent
  word of the *other* concept ("cold" against sick in a praise context,
  "awesome" against cool in a temperature context): 20 training targets,
  against 20 + k for the rare word.
- Secondary: against same-concept competitors (cool and awesome for sick
  in praise), which a shared delta can't separate; and frequent senses'
  top-1, to show what a gain costs.

## Results

`python3 examples/wam_circuit_grammar_register/sense_demo.py --sweep`
(CPU, about 10 minutes; mean of 5 seeds; in brackets, paired seeds
better/worse than W, ties left out). A first run had rare-sense targets
leaking in from the fill demo's templates at k = 0 (found in review); it
was discarded, and these are the numbers on the corrected split.

**Predeclared metric, trained E:**

| Arm | k = 0 | k = 2 | k = 6 | Frequent top-1, k = 0 |
|---|---|---|---|---|
| W | 0.977 | 0.823 | 0.848 | 0.500 |
| S | 0.650 (0/5) | 0.592 (0/5) | 0.769 (0/4) | 0.588 |
| C | 0.985 (1/0) | 0.900 (3/1) | 0.921 (3/0) | 0.525 |
| Cshuf | 0.494 (0/5) | 0.567 (0/5) | 0.775 (0/4) | 0.512 |
| Flr | 0.283 (0/5) | 0.375 (0/5) | 0.650 (1/4) | 0.463 |
| Frot | 0.535 (0/5) | 0.756 (1/3) | 0.842 (0/2) | 0.558 |
| I | 0.654 (0/5) | 0.658 (0/5) | 0.821 (1/3) | 0.654 |

- **The predeclared claim is not met.** C is above W on average at every
  k, but at k = 0 it differs from W on only one seed (W is near the
  ceiling there), and at k = 2 it is better on 3 seeds and worse on 1.
- Every other second layer is below W at k = 0 and 2.

**Exploratory, approximately frequency-matched distractor, trained E:**

| Arm | k = 0 | k = 2 | k = 6 |
|---|---|---|---|
| W | 0.367 | 0.658 | 0.742 |
| C | 0.658 (4/1) | 0.833 (4/1) | 0.883 (5/0) |
| Cshuf | 0.142 (0/5) | 0.425 (0/5) | 0.717 (3/1) |
| Frot | 0.158 (0/5) | 0.475 (0/5) | 0.733 (1/2) |

Here C is above W at every k on 4 or 5 of 5 seeds: a concept delta that
the frequent "cool" trains carries to the rare "sick" in praise, which
the word layer alone can't do. This test was chosen after the first run,
so it is a lead, not a result.

What the arms show:

- **The shuffled map is below W** at k = 0 and 2 on both metrics, so the
  gain isn't regularization from sharing as such. That supports, but
  doesn't prove, that the sharing has to follow meaning.
- **Per-sense parameters (S, I) do worse than the word layer.** At k = 0
  the rare sense's own row is trained only as a negative candidate, so it
  learns to lose; at k = 2 it has two positives, not enough to recover. C
  shares the row with the other word's frequent sense, which keeps it up.
- **Both function arms lose and stay exploratory.** For Frot, the anchor
  "cold" is its own anchor and isn't rotated, so cold_temp's angle has no
  direct positive target at k = 0 (only the rare "cool", as a negative;
  it can still move through other softmax terms), and it turns "cool"
  away from "cold" (cool in temperature: 0.071 at k = 0). Praise has a
  frequent non-anchor member (cool), and sick in praise is at 1.000 there.
  The anchors were declared before training and are not changed after
  these scores. With E trained, the anchor direction can also move
  through "awesome" and "cold" themselves; with E frozen, only θ learns.
  Frot has 2 effective numbers (8 stored) against C's 112 (128), and
  takes about twice C's time
  per training step here (6 against 3 s for 400 steps).
- C costs nothing visible on frequent senses (top-1 0.525 against 0.500).
- The register choice doesn't drive this: predicted and oracle registers
  give nearly the same numbers; no register is picked on 20.7% of
  held-out sentences (embeddings blended there, grammar as in the fill
  demo).

With E frozen at its random start (a stand-in for a frozen embedding
model, not pretrained semantics), the predeclared metric is uninformative
(W scores 1.0 through its biases). On the exploratory one, C beats W at
k = 0 on 5 of 5 seeds (0.783 against 0.408) and so does Flr (0.742), but
neither holds at k = 6.

Limits: a tiny made-up lexicon with two rare senses and 12 held-out
sentences per sense and seed; the distractors are not shown to be wrong
in real language; no compression claim (in this lexicon C's 112
effective parameters are not fewer than the word senses they replace,
and Frot's 2 rest on two hand-chosen anchors).

## The exact lookup (S and C)

`sense_vector/6` in `grammar_register.pl` reads the sense id as
`fill_lookup/6` does (register and parse state → sense, and in concept
mode sense → concept), then for each dimension reads `word_emb[w·D + d]`
and `delta[row·D + d]` with `index_read` and adds them. E and Δ are
quantized separately at one scale (1024 here); the sum is an integer sum,
and a sum past ±2^24 is refused by the evaluator, never saturated. Every
input and chained read is guarded before address arithmetic; a bad id is
`incomplete` with no vector, never a zero vector. Delta row 0 (plain)
must be zero. On the trained S and C tables, the circuit equals the
Python integer sums for all 752 (register, state, word) cases. The dot
product, the register blend and the Flr and Frot functions stay on the
real-valued soft side.

## Files

- `sense_demo.py`: data, arms, training, evaluation, sweep, exact check.
- `grammar_register.pl`: `all_words/1` (the fill demo's words plus
  "cold" and "awesome", kept out of the fill demo's candidates),
  concepts, anchors, `dump_tables_all`, `sense_vector/6`, `vector_file`.
- `tests/test_wam_circuit_sense_embeddings.py`, and the `sense_vector`
  block of `tests/test_wam_circuit_grammar_register.pl`.
