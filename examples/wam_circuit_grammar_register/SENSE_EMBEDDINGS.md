# Sense embeddings: a second layer over raw-word embeddings

A follow-up to the [grammar fill demo](README.md). There, the gate gives
every candidate word a sense id: the register and parse state pick the
word's role, and role and register pick its sense ("sick" is `ill` in
formal text and `great` in casual text). Here that sense id picks the
candidate's embedding, as a second layer on top of a raw-word layer:

| Arm | A word's vector in sense s | Second-layer parameters (D = 16) |
|---|---|---|
| W | `E[w]` (no second layer) | 0 |
| S | `E[w] + Δ[s]`, a stored delta per word sense | 160 |
| C | `E[w] + Δ[concept(s)]`, a delta per concept, shared by senses of different words that mean the same thing | 112 |
| Cshuf | as C, with a shuffled sense-to-concept map of the same group sizes (a control) | 112 |
| Flr | `E[w] + U_c V_cᵀ E[w]`, a rank-2 function of the base vector per concept | 448 |
| Frot | `E[w]` turned by a learned signed angle θ_c in the plane of `E[w]` and the concept's anchor word vector (praise: "awesome", cold_temp: "cold") | 2 |
| I | an independent vector per non-plain sense, no `E[w]` | 160 |

`plain` (a word's only sense) is the identity in every arm, and every
second layer starts at the identity (Δ = 0, U = 0, θ = 0). Frot is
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
it is still a candidate in every softmax, so it gets pushed down. The
held-out sentences use other wording, are disjoint from training, and
are the same for every k and arm within a seed. All sentences are made
up. Seeds 0 to 4, paired.

**Metrics.** On held-out rare-sense sentences, the share of distractors
the target outscores (ties ½), macro-averaged over the two rare senses:

- *Predeclared:* distractors are same-class adjectives with no sense for
  the context (old, new, big, quick).
- *Added after the first run, not predeclared:* those adjectives are
  rarer training targets than sick and cool, so a word's bias alone can
  beat them (frozen W scores 1.0 on it). The frequency-matched
  distractor is the frequent word of the *other* concept ("cold" against
  sick in a praise context, "awesome" against cool in a temperature
  context), as often a training target as the rare word.
- Secondary: against same-concept competitors (cool and awesome for sick
  in praise), which a shared delta can't separate; and frequent senses'
  top-1, to show what a gain costs.

## Results

`python3 examples/wam_circuit_grammar_register/sense_demo.py --sweep`
(CPU, about 9 minutes; mean of 5 seeds; "better/worse" counts paired
seeds against W):

| Trained E | Predeclared, k = 0 | k = 2 | Frequency-matched, k = 0 | k = 2 | Frequent top-1, k = 0 |
|---|---|---|---|---|---|
| W | 0.856 | 0.794 | 0.525 | 0.775 | 0.583 |
| S | 0.508 (0/5) | 0.615 (0/5) | 0.333 (0/5) | 0.500 (0/5) | 0.608 |
| **C** | **0.890 (3/2)** | **0.871 (5/0)** | **0.800 (5/0)** | **0.850 (3/1)** | 0.546 |
| Cshuf | 0.521 (0/5) | 0.633 (0/5) | 0.367 (1/4) | 0.508 (0/5) | 0.583 |
| Flr | 0.485 (1/3) | 0.690 (3/2) | 0.542 (2/3) | 0.833 (3/1) | 0.512 |
| Frot | 0.637 (0/4) | 0.690 (0/5) | 0.400 (0/5) | 0.608 (0/5) | 0.600 |
| I | 0.560 (0/5) | 0.648 (0/5) | 0.275 (0/5) | 0.475 (0/5) | 0.642 |

At k = 6 every arm but Flr is close to W on the predeclared metric
(0.86 to 0.94; W 0.910, C 0.944, Flr 0.746).

- **The predeclared claim is not met.** C beats W at k = 2 on all five
  seeds (+0.077), but at k = 0 only on three of five (+0.033).
- On the frequency-matched distractor C beats W at k = 0 on all five
  seeds (+0.275), and on three of four that differ at k = 2 (+0.075). This
  test was chosen after seeing the first run.
- **Correct sharing matters.** The shuffled map (same group sizes) is
  well below W at every k, so the gain isn't regularization from sharing
  as such.
- **A rare sense with its own parameters gets worse.** S and I are below
  W at k = 0 and 2: the rare sense's own row is trained only as a
  negative candidate, so it learns to lose. C escapes this because the
  same row is a positive for the other word in the concept.
- **Both function arms lose the predeclared test** and stay exploratory.
  Frot's angle for cold_temp is trained only by the rare "cool" (as a
  negative at k = 0), because the anchor "cold" is not itself rotated, so
  the angle learns to turn "cool" away from "cold". Frot needs a concept
  with a non-anchor member that is frequent; here only praise has one.
  It stores 2 numbers against C's 112, and costs about twice C's
  training time per step here (6.3 against 2.9 s for 400 steps).
- C costs a little on frequent senses (top-1 0.546 against 0.583 at
  k = 0).
- The register choice doesn't drive any of this: predicted and oracle
  registers give nearly the same numbers.

With E frozen at its random start (a stand-in for a frozen embedding
model, not pretrained semantics), the predeclared metric is uninformative
(W scores 1.0 through its biases), and on the frequency-matched one no
arm beats W on all seeds (C +0.092 at k = 0, 2/2 seeds better/worse).

Limits: a tiny made-up lexicon with two rare senses and 12 held-out
sentences per sense and seed; the distractors are not shown to be wrong
in real language; no compression claim (in this lexicon C's 112
parameters are not fewer than the word senses they replace, and Frot's 2
rest on two hand-chosen anchors).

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
