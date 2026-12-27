# Layer-wise word–sense projections (steps 2 to 5c)

Code for [the layer-wise projection design](https://github.com/s243a/UnifyWeaver/pull/4605)
(`docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md`, draft #4605): read which word, which
sense, and both together from every BERT layer, through one projection per layer into one
shared dictionary.

**Status.** Step 2, the dictionary check, has run on the pinned `bert-base-uncased` input
table. Step 3, the code, is tested on made-up data and a tiny random BERT. Step 4, the repeat of
locked run v1 on its stored last-layer states, **reproduced the whole receipt**. A development
pilot has read all 13 layers on the finished sentences. Step 5, the development pool of new sentences,
is written, frozen after two blind reviews and run once. It sizes the locked test. The locked
test's 48 families are written, reviewed and picked by a fixed order, and its rules and code are pinned and rehearsed on made-up data. **It hasn't run**, so nothing here tests a hypothesis yet.

## Files

| File | What it does |
|---|---|
| `words.py` | The dictionary's other words, and candidate words per concept, written by hand before any vector was looked at |
| `dictionary.py` | Entries, the eight constructions with their gradients, the temperature rule |
| `dictionary_check.py` | Step 2: tokenizer and input table only |
| `masking.py` | The six input conditions, the evidence rule, fixed schedules and test masks |
| `lens.py` | One projection per layer, the word and sense losses, training |
| `metrics.py` | Word, sense given the word, joint, angles; the primary rule; the simple baseline for control rows |
| `export_layers.py` | States at the target for every layer and every distinct encoded input, bound to the pinned model and to the inputs |
| `replicate_v1.py` | Step 4: the new code on locked run v1's own features, compared with its whole receipt |
| `layer_pilot.py` | A development pilot: all 13 layers on the finished sentences, not evidence for any hypothesis |
| `plot_pilot.py` | The pilot's figure |
| `dev_pool.py`, `dev_pool_v1.txt` | Step 5a: 384 new sentences in 128 families, every writing rule checked, masks counted |
| `dev_review.py`, `dev_review_v1_*` | The blind reading sheets, the answers and the gate |
| `pool_plan.py`, `results/dev_run_plan_v1.json` | Step 5b, everything fixed before a state exists: folds, masks, words, fits, inputs, pinned by two digests |
| `pool_run.py` | Step 5b, the run: export, fits that can be resumed, the report and the sample size |
| `pool_report.py` | Step 5b, the report from the finished fits, without touching the code that the receipt names |
| `plot_dev_run.py`, `plot_locked_run.py` | The figures of the development run and the locked run |
| `locked_pool.py`, `locked_pool_v1.txt` | Step 5c: 336 new sentences in 112 candidate families for the locked test, and the fixed rule that picks 80 |
| `locked_review.py`, `locked_review_v1_*` | Their two blind reviews and the gate |
| `locked_set.py` | The 48 families of the locked test, three per word, and the awkward ones kept apart |
| `locked_plan.py`, `results/locked_run_plan_v1.json`, `results/locked_h1_manifest_v1.json` | The locked test, everything fixed before a state exists: roles, masks, seeds, fits, every rule, and H1's own list of sentences and masks |
| `locked_run.py` | The locked test's run: receipt, export, 11 fits, the main report and the side look in a file of its own |
| `synthetic.py` | A made-up world with known answers, for the tests |

With one layer, only the target masked, no word loss and only the inventory's senses in the
dictionary, `lens.py` gives the same loss, gradients and training run as the finished
experiments' `masked_sense_mapping/head.py`. The tests check this.

## Dictionary check (Dec 24, `results/dictionary_check_v1.json`)

- **Entries:** 435 for 427 words. All 415 other words are one WordPiece. No two halfway entries
  coincide. The closest pair is *icy*/cold and *chilly*/cold, 27.3° apart.
- **Temperature: 0.025.** At 0.1 no entry reaches 0.9 for a query sitting exactly on it. At 0.05
  nine entries fall short, the lowest at 0.69. At 0.025 the lowest is 0.96. This is the
  smallest value on the grid. This probability is a check on the scale of the scores. It is not
  the highest probability a query can reach.
- **Halfway sense vectors sit next to their anchor.** For every anchored sense but *chilly*/cold
  and *icy*/cold, the nearest entry of another word is the anchor word itself, 28.9° to 38.9° away.
- **Addition against rotation is still hard to tell apart.** One shared weight (λ = 1) and the
  best single angle differ by at most 2.4° for praise, 0.6° for cold temperature and 4.4° for
  illness with the present words. With all candidates it is 4.7°, 4.2° and 4.8°. The senses of one
  word are 28° to 40° apart.
- **Token and whole-word masking are nearly the same on the finished corpora.** 325 of 9,918
  context words (3.3%) split into several WordPieces, in 279 of 927 sentences. The most common are
  *lol*, *ugh*, *omg* and *ngl*. Fifteen percent of the context is one WordPiece in 273 sentences,
  two in 619 and three in 35.

## A warning from the made-up world

Naming a word that was never trained needs enough trained words to pin the projection down. In 24
dimensions, 10 trained words give 5% on unseen words, 50 give 88% and 100 give 95%. BERT has 768 dimensions, so
the design's 200 to 1,000 other words may be too few for the unseen-word score. The made-up world
is random and BERT's space is not, so this is a question to settle, not a prediction. The 415 words
here are for a pilot, which reports this curve for BERT beside a low-rank projection (`rank=`).

## Rules fixed in the code

- **Masks belong to the sentence.** Each mask is drawn from the seed, the epoch and the row's id.
  Moving or adding rows changes no other mask. Every mask is checked again, piece by piece, against
  the marked clues.
- **One epoch for all layers.** It is picked on a score that is half intact sentences and half
  partly masked ones with a clue still visible, the same in every training arm. Target-masked and
  context-masked sentences are reported but never used to pick.
- **The primary test is locked first.** A manifest lists every sentence, mask, family, layer, weight
  and δ before any score exists. Its digest is kept apart from it and asked for again at scoring. A missing, extra or repeated score stops the analysis.
- **C3 and C4 can share one weight.** `inventory` counts, from the tokenizer and the clue marks
  alone, how often a whole-word mask is one that single-token masking could also have made. If nearly all are,
  `pool_c3_c4` gives the pair half the weight instead of two thirds. This is decided before locking.
- **Exports are bound.** The model's resolved commit, vocabulary and input table must match the
  dictionary check. At load, the inputs are rebuilt and compared, and states must be finite,
  nonzero and of the expected shape. One encoded sentence may not appear in two parts, such as training and test.
  Inputs with no context left (C6) are the exception: they repeat across sentences by nature, and are counted.
- **Phrase masks count once.** Two marked phrases that hide the same pieces are one mask. The
  inventory counts these repeats, and the phrases that surround the target.
- **Free keys move even without examples.** Every word loss pushes them away through the softmax.
  `key_exposure` counts, per sense, the rows with a term that pulls toward it and the rows with
  only terms that push. It does not measure the gradient's sign.

## Repeating locked run v1 (`replicate_v1.py`)

Before any new experiment, the new code must give the finished result again. All 36 fits of locked
run v1 are repeated on its own stored states, with the same split, seed, τ = 0.1, optimizer, epoch
rule and threshold rule. The projection, the dictionary, the loss and the training are the new
code's. The old threshold and scoring rules stay, because they belong to the receipt.

The whole receipt is compared: every epoch, threshold, angle, prediction and triplet. Names, whole
numbers and outcomes must be equal, and other numbers may differ by at most 10⁻⁶. That limit was set on
made-up states before the real ones were read: there, all 23,512 values agreed and the largest
difference was 4 × 10⁻¹³. The features must have the hashes in the receipt. If anything differs, we stop.

**Result (Dec 25, `results/replication_v1.json`): reproduced.** On the original features file, all
23,500 values agree and the largest difference is 1.4 × 10⁻¹³. The old code, run again on the same
machine, gives the receipt exactly. The finished decision is unchanged: learned − halfway is
+0.045 [0.00, 0.15], not supported. This shows that the new code computes the same thing at the last
layer with the target masked. It says nothing new about BERT.

## Development pilot (`layer_pilot.py`)

A first look at all 13 layers with the finished sentences: whole (C1), target hidden (C2) and all
context hidden (C6). C3 to C5 need clue marks that these sentences don't have. **It can't count for
H1 or any other hypothesis**, and nothing in it may change δ, the layer weights or the locked rule.

Fixed before any state was computed: Part A's train, validation and test parts, with the crossed
sentences as a second test set; the 435 entries plus every other single-WordPiece word of the
finished sentences, one in five of them never trained on; τ = 0.025; 200 epochs; one epoch for all
layers, picked on whole validation sentences; and four arms: halfway on whole sentences only, halfway
on the mixture (the shares of C1, C2 and C6 scaled up to 100%), free rotation on the mixture, and
halfway with a rank-64 projection. Beside them stand each layer's raw state against training centroids, and a
baseline that sees only position, length and mask.

### What it showed (Dec 25, `results/layer_pilot_v1.json`)

![Sense accuracy and unseen-word naming by layer](results/layer_pilot_v1.png)

Shares are means over families, at layers 0 / 1 / 6 / 9 / 12. "Crossed" is the second test set, which no arm
trained on. The arm is halfway on the mixture unless named.

| | 0 | 1 | 6 | 9 | 12 |
|---|---|---|---|---|---|
| Sense, crossed, whole sentence | 0.52 | 0.75 | 0.95 | 0.95 | 0.92 |
| Sense, crossed, target hidden | 0.60 | 0.80 | 0.93 | 0.96 | 0.93 |
| The same, trained on whole sentences only | 0.56 | 0.71 | 0.80 | 0.77 | 0.73 |
| The same, raw state and no projection | 0.70 | 0.80 | 0.83 | 0.95 | 0.97 |
| Sense, crossed, all context hidden | 0.52 | 0.53 | 0.46 | 0.51 | 0.43 |
| Naming a trained word (not a sense word), whole sentence | 1.00 | 1.00 | 0.97 | 0.86 | 0.89 |
| Naming a word never trained on, whole sentence | 0.09 | 0.12 | 0.10 | 0.06 | 0.11 |
| The same, rank 64 | 0.48 | 0.39 | 0.13 | 0.07 | 0.06 |

- **The export is right.** At the last layer with the target hidden, 513 states match Part A's
  features file to within 1.4 × 10⁻⁶.
- **Sense appears early and levels off.** It is at chance at layer 0 on whole sentences, and near its
  best from about layer 6. The last layer is slightly below that.
- **The eight words with declared senses are always named when visible**, at every layer. So joint accuracy equals sense
  accuracy here, and the joint score says nothing extra until the test holds harder words.
- **Training with masks helps when the target is hidden** (0.73 to 0.93 at layer 12) and changes
  little on whole sentences. This is C2 training helping C2, not H1.
- **The projection adds little for sense in the upper layers.** From layer 9 on, raw states against
  training centroids do about as well. In the middle layers the projection is ahead.
- **Words never trained on are mostly not named.** Fewer parameters help at the lowest layers only. 471
  training words are too few for a full projection.
- **The shared rotation angles stayed 17° to 35° short of the anchors.** In Part A they went past them.
  Here the word loss was on and the anchors were possible answers, but temperature, inputs and data
  differ too, so the cause isn't settled.

**Cautions.** Every arm's best epoch was the last one allowed, 200, so the fits had not finished. One seed.
The old sentences also carry a cue without words: with all context hidden, raw-state centroids still
reach 0.58 to 0.73 on the crossed set, from position and length alone. The new corpus has to balance
both within each word. The spread of the differences here must not size H1, because these scores sit near 1.

## Development pool (`dev_pool.py`, step 5a)

128 families, 8 for each of 16 words: two sense sentences and one neighbour sentence, with the same
number of WordPieces and the target at the same place. **For development only.** No sentence may enter
the locked test, and none has been run through BERT.

**First blind review (Claude, several separate readers, after two repair rounds):**

- **122 of 128 families pass**, 7 or 8 for every word. The other 6 stay in the file and are dropped by
  the gate: two sentences that read oddly, two weak clue sets, two families whose senses differ in register.
- All 256 sense sentences are read with the intended sense.
- The 8 new words mean roughly what their anchors mean: *bitter*, *crisp* and *raw* as cold, *neat*,
  *solid* and *brilliant* as awesome, *faint* and *funny* as ill. No other-sense phrase was read that way.
- **Actual masked sentences:** 96 of 96 were read correctly where a marked clue was left, and 22 of 24
  where none was. So the marks say when a clue is certainly there. They don't say when it's gone.
- One reader reported that its start-up context mentioned the project, without labels. The readers are one
  model family, so a second family reviewed everything again. A family is kept only if both pass it.

**Mask count (`results/dev_pool_count_v1.json`), tokenizer and marks only:**

- All 128 families keep a clue in C3, C4 and C5 at 15%.
- At 15%, 55% of C3 masks leave a word partly hidden, above the 50% limit set beforehand, so **C3 and C4 stay separate**.
- With all context hidden, the two sense sentences of every family are the same input. So are they at layer 0.
- **No random mask makes a pair indistinguishable.** Of 6,144 C3 and C4 masks, 1,329 hide every marked clue, but
  each still shows a WordPiece that differs between the two senses. `evidence()` calls these *unknown*.
- **Indistinguishable inputs are made on purpose** (`designed_pairs()`): hide every WordPiece at which the two
  sense sentences differ, 58% of the context at the median (32% to 84%), or hide all context. The ids, attention mask,
  segments, positions and target place must then be equal, or the script stops. The shared words may still
  favour one sense (35 families, for the reader), so this is a controlled test and says nothing about naturally unclear text.

**Second blind review (Gemini) and freeze (`results/dev_pool_freeze_v1.json`):**

- **108 of 128 families pass both reviews**, 4 to 8 for every word. The limits set beforehand were 96 and 4.
  *cool* is left with exactly 4. All 16 words stay, and both reviewers agree on the 8 new ones.
- Gemini read all 256 sense sentences with the intended sense. The two agree on 600 of 638 clue items and,
  for casual or not, on 239 of 256 sentences.
- Twenty families are dropped. Six fail Claude's review and two of those fail Gemini's too. Register is the most common
  reason: one sense sentence reads casual and the other doesn't. No sentence was changed after this review.
- Masked sentences: 95 of 96 right with a marked clue left and 23 of 24 without. The other two were "cannot tell".
- **On the 108 families:** all keep a clue in C3, C4 and C5 at 15%, and 55% of C3 masks cut a word, so C3 and C4 stay separate.
- Gemini reported one fresh session per file and no scripts, and gave no version number.

`dev_review.py freeze claude gemini` rebuilds this from the saved answers. It needs both reviews and records a hash of the test masks.

## Development run (`pool_run.py`, step 5b, done, not evidence)

The pool went through BERT once, on John's PC, on his word, with δ = 0.05.

### What it showed (Dec 26, `results/dev_run_v1.json`, receipt `results/dev_run_receipt_v1.json`)

![Partly masked accuracy by layer, and overconfidence on identical inputs](results/dev_run_v1.png)

**The gate.** All 35 fits settled and none ran past 1,000 epochs. Neither arm is at the ceiling. The mixed minus intact difference has
an SD over families of 0.043 on whole sentences and 0.053 on partly masked ones. Both are below the floor of 0.1, so the floor decides: **42 families**.

**42 is sized for a true gain of 0.05.** The gain here was smaller. With this SD, 42 families would show a gain of 0.02 only about 65% to 70% of the time.
The rule keeps the development means out of the size, and it hasn't been changed. The suggestion for the locked test is 80 eligible families, 5 per word, chosen before any test sentence is written.
The small gain is one reason for it. 80 isn't a promise of 90% power (design, D6).

Shares are means over the 108 families, at layers 0 / 1 / 4 / 7 / 10 / 12. "Partly masked" is C3, C4 and C5 at 15% with a marked clue left, weighed as in H1.

| | 0 | 1 | 4 | 7 | 10 | 12 |
|---|---|---|---|---|---|---|
| Sense, whole sentence, trained on whole sentences | 0.50 | 0.86 | 0.94 | 0.96 | 0.95 | 0.96 |
| Sense, whole sentence, trained on the mixture | 0.50 | 0.89 | 0.93 | 0.96 | 0.96 | 0.97 |
| The same, raw state and no projection | 0.50 | 0.86 | 0.92 | 0.96 | 0.96 | 0.97 |
| Word and sense, partly masked, trained on whole sentences | 0.50 | 0.81 | 0.88 | 0.90 | 0.90 | 0.89 |
| Word and sense, partly masked, trained on the mixture | 0.50 | 0.84 | 0.90 | 0.92 | 0.92 | 0.91 |
| Sense, partly masked, raw state and no projection | 0.50 | 0.84 | 0.90 | 0.92 | 0.91 | 0.92 |
| Sense, target hidden, trained on whole sentences | 0.50 | 0.57 | 0.52 | 0.55 | 0.69 | 0.73 |
| Sense, target hidden, trained on the mixture | 0.50 | 0.79 | 0.88 | 0.91 | 0.95 | 0.93 |

- **Training on the mixture helped a little on partly masked sentences and cost nothing on whole ones.** Averaged over layers 1 to 12: 0.900 against 0.880 partly masked, and 0.939
  against 0.936 whole. The gain of 0.021 is between 0.016 and 0.024 in every fold and between 0.020 and 0.021 for every seed. This is the direction H1 predicts, on sentences that can't test it.
- **Sense appears early.** It is at chance at layer 0, 0.89 one layer up, and near its best from layer 7. On whole sentences the last layer is not worse. On partly masked ones it is slightly below layer 7.
- **The old cue is gone.** Position, length and mask alone give 0.50 to 0.53. In the pilot's old sentences raw states still reached 0.58 to 0.73 with all context hidden. Here each pair has one length and one target place, so they give exactly 0.50.
- **The projection isn't needed to read the sense.** Raw states against training centroids do as well at most layers. They are told the word and are fitted for each condition apart, so the race isn't
  like for like, but nothing here shows that the projection reads more sense than this simpler baseline. Its own job is to place word and sense in one dictionary.
- **The joint score is again nearly the sense score.** The sense words are named in about 99% of these cases or more, so the two differ by at most 0.008 at any layer.
  With the target visible, H1 is in effect a test of sense on these words. Its rule stays as it is, and both scores are printed.
- **Doubt has to be taught, and it hardly carries over.** With all context hidden, the mixed arm's log loss is 0.7 to 1.4 above even odds from layer 2 up. Teaching even odds on such inputs brings that to 0.04 or less.
  On pairs where only the differing WordPieces are hidden, which it never trained on, the excess falls by 0.11 to 0.20 at layers 1 to 4, by about 0.03 from layer 9 up, and stays at 0.4 to 0.6. Training on empty contexts doesn't reliably carry over to other inputs that are the same for both senses.
- **Naming words never trained on needs many trained words.** At layer 12 it is 0.20 to 0.31 with all other words and 0 to 0.01 with 50 to 200. Rank 64 helps at layer 1 (0.59 against 0.27) and not at layer 12.
- **Hidden target, layer 12:** the original word is on top in 38% of cases with the mixture, 24% without and 6% for BERT's own masked-word head. Any admissible word: 84%, 62% and 16%.
  This is no comparison with masked language modelling in general. The arms were trained on this task and these few words, and all three choose among the dictionary's 427 words only.
- **Weakest words** (whole sentence, mixed, layers 1 to 12): *sick* 0.81, *green* 0.84, *wicked* 0.85, *neat* 0.86, *chilly* 0.87. The other eleven are at 0.95 or above. *cool* has four families only.

**What is fixed in `pool_plan.py`**, built from the frozen pool, the two reviews and the word list alone:

- **Folds:** four, over whole families. A word with 8 families gives 5 to train, 1 to pick the epoch and 2 to score. *cool*, with 4, gives 2, 1 and 1.
- **Fits:** 35. The main contrast is 24 (intact against mixed, 4 folds, 3 seeds). Four more teach even odds on identical pairs.
  Seven show what 50, 100, 200 or all other words, and rank 64, change.
- **Masks:** three separate sets. Training draws from 8 C3 and 8 C4 masks per sentence, and 2 and 2 for the rows that train other words.
  No row is short. 13 of 1,506 picking masks and 38 of 2,592 scoring masks also occur in their own sentence's training set, which is harmless,
  because one fold never trains on a family it picks with or scores.
- **C2 word loss** is on for a sentence only if both reviewers list the original word, their lists share at least half of all
  words named, and the shared set has at most 8 of the 33 words. That holds for 157 of 216 sense sentences.
- **Inputs:** 23,886 variants, about 1 GB of states. The real tokenizer must give the pinned inputs.

**One receipt, before any state.** `--start --delta D` writes down John's accepted loss on whole sentences, the model as it was loaded, its input
table, the dictionary's vectors, the plan, the code (the exporter and the shared geometry too) and the library versions. It is written once and never over.
The states carry its digest, and every shard and restart must find the same facts. δ can't be changed after that.

**What stops the run:** a weight of the encoder or the masked-word head that was not in the checkpoint; any fact that differs from the receipt; states made under another receipt; a changed sentence, label, mask, fold or rule; a
dictionary entry below 0.9 at temperature 0.025; a pair that should be one input and isn't; layer 0 differing for one token at one position; sense given the word not exactly one half where
the inputs are the same; a missing, repeated or non-finite score. Equal inputs and
layer 0 are checked in the states themselves, also when a file is reused. The report gives the largest layer-0 difference before equal cases are given one state.

**Stopping rule:** 100 epochs without improvement, 2,000 at most. This is the planned rule of 1,000, raised once to 2,000 for both arms, because a fit still
running at 1,000 always had its best epoch in the last 100. If a fit still hasn't settled at 2,000, the report says that the sample size isn't usable.

**Uncertainty arm:** even odds are taught only on inputs that are identical for both senses. Rows with no *marked* clue get no sense
loss in any arm. It is compared with the mixed arm, by how far a pair's mean log loss exceeds log 2.

**What a word was exposed to.** One other word in five is held out, but a held-out word can still get a positive word loss, as a neighbour sentence's target or
inside the admissible set of a hidden target. The report therefore sorts scored words into five groups: trained, neighbour target, only in a C2 set, seen but
never a target, never seen. In each fold, two held-out words are in a C2 set. Over the four folds, one scored word is a neighbour target and one is only in a C2 set.

**The mixture that is really used** differs by kind of sentence, because other words have no C2. The report gives drawn and used shares for each kind.

**Hidden target (C2), two scores:** the original word on top, over all 216 sentences, and any admissible word on top, over the 157 with an accepted set, where a
word that fits is no mistake. BERT's own masked-word head stands beside them, on the same stored states and over the same dictionary words.

**Sample size:** the whole-sentence half uses δ and assumes no true loss. The partly masked half uses an *assumed* true gain of 0.05, whatever δ is.
Folds share training sentences, so the result is a planning estimate and promises no power.

**The report step.** On Dec 26 all 35 fits finished on the PC with δ = 0.05, and then `pool_run.py` stopped before it wrote a report. The stored states come
back as float64, and BERT's masked-word head holds float32. The receipt names the digest of `pool_run.py`, so editing it would cut the fits off from their receipt.
`pool_report.py` leaves it alone, hands the head the same numbers as float32 after checking that none changes, refuses to fit anything, and names itself in the result.
`pool_run.py` keeps this fault until that run is done with. The rehearsals had missed it because the head was added after the last full one with a tiny BERT.

**Rehearsals.** On made-up states with known answers, all 35 fits and the report ran. Sense is exactly one half at layer 0 and on identical pairs, and rises
with the strength built into the made-up layers. The full run also went through the real exporter with a random tiny BERT. Neither says anything about BERT.
At real size (13 × 768) one epoch takes about 1 second here, so 35 fits take about 10 hours at 1,000 epochs each. Finished fits are kept, so the run can be interrupted.

## Candidates for the locked test (`locked_pool.py`, `locked_set.py`, step 5c)

John chose 80 families, 5 for each word. 112 were written, 7 per word, under the pool's rules, plus one: no sentence or
scene of the pool, of Part A or of the visible-word test comes back. **No BERT model under test has seen them.** Before any review, `locked_pool.py` fixed how the
80 are picked: the first five eligible families of each word in a SHA-256 order, and **no set at all if a word has fewer than five**.

**Result (Dec 27, `results/locked_pool_freeze_v1.json`): 95 pass, and three words are short.**

- **95 of 112 families pass both blind reviews.** Claude's passes 110 after two repair rounds, Gemini's passes 97. No family fails both.
- **Three words are short:** *chilly* has 3, *icy* 4 and *green* 3. The other 13 words have 5 to 7.
- **Why:** Gemini reads the intended sense in all 224 sense sentences, as Claude does, but finds 14 of them awkward. Seven use *chilly* or *icy* for an
  unfriendly place ("the hall was icy"), and three use "was green" for nauseous, where it expects "looked" or "turned".
- The two agree on 517 of 552 clue items. On 112 masked sentences both get 88 of 88 right with a marked clue left. Without one, Claude gets 20 of 24 and Gemini 20 of 24, with one wrong answer in all.
- **Masks:** all 112 keep a clue in C3, C4 and C5 at 15%. 61% of C3 masks cut a word, so C3 and C4 stay separate.
- The dropped families and the reasons stay in the file. None is repaired or comes back.

**The set (`locked_set.py`, `results/locked_set_v1.json`).** A top-up round of 30 new candidates was proposed, and dot agreed with it. John chose the
other way on Dec 27: **48 families, three per word**, from the ones that already pass. This amends the rule of five after a failed first round. It was made after both reviews and before any BERT model under test had seen a sentence.

- **Main set, 48:** the first three eligible families of each word, in the order fixed before the reviews. Nobody picked one by hand. All keep a clue under the H1 masks.
- **Held, 47:** the other eligible families. No BERT model reads them in any part of this test, and `manifest()` refuses their names. They stay fresh for a later test with its own approval.
- **Awkward, 14:** families that failed for reading awkwardly and for nothing else. John's idea is to see how BERT does on such sentences. This is a side look, never part of H1,
  and 14 families that are uneven over the words (four of them *chilly*, three *icy*) can't carry a claim.
  It will show counts for word, sense and both, by word and mask condition, beside the main families of the same seven words, and the flagged sentences apart from their partners. No interval, no test and no tuning, in a file of its own.
  Nobody assigned awkwardness at random, so a difference wouldn't show that awkwardness caused it.
- **The cost:** at the pool's spread, 48 families would show a gain of 0.02 about 70% to 74% of the time, against 89% to 92% for 80 (normal approximation, SD 0.053 to 0.056). A miss would not show that there is no small gain. For a gain of 0.05 it stays above 90%, also at the planning floor of 0.1. These are for the partly masked half of H1 only.
- 15 rough drafts made for the top-up in the minutes before its rule was agreed are discarded.

The choice so far rests on the reviews and the clue marks alone, never on BERT or on H1's scores. It does narrow what the test speaks for: sentences that two readers find natural, with clues that survive the masks.

## The locked test's result (Dec 27, `results/locked_run_v1.json`, receipt `results/locked_run_receipt_v1.json`)

![Share with the right word and sense by layer, partly hidden and whole sentences](results/locked_run_v1.png)

It ran once on John's PC, on his word, at `7a2aa745c`, the version that dot had cleared. All 11 fits settled, the longest at epoch 804 of 2,000. The receipt's pins and all its code digests match that commit.

**H1 is supported. Both halves hold.** Word and sense both right, mean over layers 1 to 12, 48 families, three seeds averaged:

| | Whole only | Mixture | Difference (95%) | Had to be above |
|---|---|---|---|---|
| Partly hidden sentences | 0.903 | 0.938 | +0.035 (0.021 to 0.050) | 0 |
| Whole sentences | 0.934 | 0.958 | +0.024 (0.007 to 0.044) | -0.05 |

Each seed shows the same direction: +0.034 to +0.037 partly hidden and +0.019 to +0.028 whole. On whole sentences H1 asked only for no loss beyond 0.05. That the interval is also above 0 is a description, not something H1 tested.

**What this doesn't say.**

- It holds for these 16 words, in short made-up sentences of matched length. The test families are new, but the words are the ones trained on.
- The interval is over families. It treats the trained projections as fixed.
- With the word visible, the word was named right in practically every case (0.999 or more), so H1 is in effect a result about sense.
- The gain is small: about 3 or 4 more right in 100.

**Secondary tests, exploratory, uncorrected.**

| | Result | |
|---|---|---|
| H2, depth | Not supported | Layers 7 to 12 beat layers 1 to 6 by 0.011 (-0.016 to 0.042). Sense is already 0.94 at layer 1 |
| H3, word identity | Holds | 1.00 at every layer, on whole sentences with the word visible. That isn't recovery of a hidden word |
| H4, one shared dictionary | Criterion met | No clear advantage for either free dictionary at any layer. Some upper bounds reach 0.10, so this is no evidence that they are equal |
| H5, angles | Not supported | No entry reached its anchor, with or without the word loss, so the predicted overshoot didn't happen. Word identity is 0.76 higher with the word loss (0.72 to 0.81) |
| H6 | Not tested | |
| H7, doubt | Holds | In log loss above log 2 (nats, not probabilities), the even-odds arm is 0.19 lower (0.13 to 0.26). It still has 0.29 to 0.61 left at layers 1 to 12, so it isn't calibrated to even odds |
| Projection against raw states | Holds | +0.027 whole (0.001 to 0.054) and +0.042 partly hidden (0.023 to 0.064). In the development run the two were about level, so it needs its own confirmation with matched training and selection. It is no claim that the projection is better in general |

**The side look at the 14 awkward families** (counts, no test, sense on whole sentences, mean over layers 1 to 12): with the mixture, 12.3 of the 14 flagged sentences and all 14 partners were right, and 39.6 of 42 for the main families of the same seven words. Trained on whole sentences only: 11.6, 13.8 and 38.9.

dot checked the result: the pins, code digests, layer means, thresholds and verdict agree. The bootstrap over families wasn't recomputed, because the states and scores are on the PC only.

The next section has the rules as they stood before the run.

## The locked test's rules (`locked_plan.py`, `locked_run.py`)

Written on John's word on Dec 27, after the set of 48 was fixed. When these rules were fixed, no BERT model under test had read a test sentence.

**Who does what.** There are no folds. The 108 development families train (92) and pick the epoch (16, one per word, the first by hash). The 48 main families are scored. The 14 awkward ones are counted apart.
The other 50 candidates, 47 held and 3 that failed for another reason, are **excluded**. Their names are refused in training, epoch picking, export and reports, and their sentences are looked for among
the encoded inputs, also under another name and behind masks. One visible piece of context is enough for a match. The only exception is an input that shows no context at all (C6), because it is the same for every sentence of that length.

**Pins.** Three digests stand in the code: the complete file of the set, the plan, and H1's manifest with its 96 sentences, every mask, family, layer, weight and δ. The set is also rebuilt from the pool and both reviews each time.
A file with a main and a held family swapped is refused, also if its own digest had been pinned. A list in another order gives the same order, masks and states.

**The 11 fits:** whole sentences only and the mixture, 3 seeds each, for H1. One seed each for even odds (H7), free keys shared and per layer (H4), and the free rotation with and without the word loss (H5).

**H1 is the only confirmatory test.** 48 families, δ = 0.05, the mean over layers 1 to 12, decided by `metrics.h1_decision` alone. Seeds are averaged within a sentence and are never counted as families. It is supported only if both halves hold.
A miss is no evidence that there is no smaller effect.

**No score before the gate.** All 11 fits are trained first, and only their projections are saved. Test sentences are scored after that, and only if H1's six fits have settled. If one is still improving at 2,000 epochs, H1 isn't decided and the run ends there:
no test score of any fit is computed, saved or looked at, BERT's own head included. That doesn't allow another try with other settings. A secondary fit that didn't settle isn't scored either, and its test stays undecided.
Before a report is written, every planned score array must be there with its full shape, also those that no table reads.

**Secondary tests, which can't rescue H1.** The hypotheses are older than the development run. Their exact rules and numbers were written after it and before BERT read any test sentence. There is no correction for their number.
They are exploratory: comparisons with one seed and unadjusted intervals can't show that one method is better in general.

| | Holds if |
|---|---|
| H2, depth | Layers 7 to 12 beat layers 1 to 6 on sense (95% interval), and the last layer isn't the best. In the development run it was the best, so this may well fail |
| H3, word identity | At least 0.90 at every layer, and never a fall of more than 0.05 from one layer to the next |
| H4, one shared dictionary | Neither free-key dictionary is clearly better at 7 or more of 12 layers, in either half of H1. That means they missed this criterion, not that the dictionaries are equivalent |
| H5, angles | Fewer than half of the anchored entries sit at or past their anchor with the word loss, more than half do without it, and word identity is better with it |
| H6 | Not tested: these words weren't chosen for a wide spread of angles |
| H7, doubt | The even-odds arm is less overconfident on pairs with every differing WordPiece hidden, which it was never taught. C6, which it was taught, stands beside it and decides nothing |
| Projection against raw states | The projection reads more sense than one training centroid per sense, made from the same masks with the same expected weights, in both halves |

**The side look** goes to a file of its own: counts for word, sense and both, per layer, by word and mask condition, for the flagged sentence, its partner, and the main families of the same seven words. Sums are given raw and with every word equal. No interval, no test.
Its scores are kept in separate files too, and the main report never reads them.

**What stops the run:** before the receipt, another model, tokenizer, set, plan or H1 manifest, or a dictionary entry below 0.9 under the temperature rule. After it, any changed fact, a missing or non-finite score, two answers to one input, or sense not at exactly one half where the inputs are the same.
A stop comes back to John, and nothing is changed to get past it. No report is written over. The real run needs a clean checkout of one commit. The receipt names that commit, and the report lists every command.

**Size.** 16,991 inputs (16,651 distinct) and about 0.7 GB of states, plus about 0.35 GB of projections. The fits can be split over two processes and resumed. At real size an epoch should take 2 to 3 seconds, so about 7 hours of CPU in all if fits settle where the development run's did.

**Rehearsals.** All 11 fits and both reports ran on made-up states with 13 layers: sense is exactly one half at layer 0 and on identical pairs, and rises with the strength built into the layers. A second full run went from the receipt through the real exporter,
tokenizer and masked-word head with a random tiny BERT. Its fits were cut at 60 epochs and hadn't settled, so both reports rightly held no score. The same path with a decided H1 is a test, on known scores. The rules themselves are tested on scores with known answers: a gain, a loss, each half failing alone, a missing score, an unsettled fit that leaves no score file. None of this says anything about BERT.

## Running

```bash
python3 -m unittest tests.test_layerwise_dictionary tests.test_layerwise_projections tests.test_layerwise_dev_pool tests.test_layerwise_pool_run tests.test_layerwise_locked_pool tests.test_layerwise_locked_set tests.test_layerwise_locked_run -v
python3 examples/layerwise_word_sense/dev_pool.py            # rules and mask count
python3 examples/layerwise_word_sense/dev_review.py gate     # who passes, from the saved answers
python3 examples/layerwise_word_sense/pool_plan.py           # is the plan the pinned one?
python3 examples/layerwise_word_sense/locked_pool.py         # the locked test's candidates: rules and mask count
python3 examples/layerwise_word_sense/locked_review.py gate  # what both reviews leave, against the rule of five
python3 examples/layerwise_word_sense/locked_set.py          # is the set of 48 what the reviews and the order give?
# the real run, only on John's word: first the receipt with his delta, then the run
#   pool_run.py --start --delta D --receipt R.json --states S.npz
#   pool_run.py --receipt R.json --states S.npz --work DIR --export-only     # once, before any --shard i/n
#   pool_report.py --receipt R.json --states S.npz --work DIR --out examples/layerwise_word_sense/results/dev_run_v1.json
# the locked test, run once on Dec 27; not to be run again
#   locked_run.py --start --receipt R.json --states S.npz
#   locked_run.py --receipt R.json --states S.npz --work DIR --export-only     # once, before any --shard i/n
#   locked_run.py --receipt R.json --states S.npz --work DIR --out results/locked_run_v1.json --side-out results/locked_side_v1.json
python3 examples/layerwise_word_sense/locked_plan.py         # are the set, the plan and H1's manifest the pinned ones?
python3 examples/layerwise_word_sense/locked_run.py --made-up --limit 400 --work /tmp/lw --out /tmp/main.json --side-out /tmp/side.json   # rehearsal
python3 examples/layerwise_word_sense/pool_run.py --made-up --limit 60 --work /tmp/w --out /tmp/r.json   # rehearsal, about 10 minutes
python3 examples/layerwise_word_sense/dictionary_check.py --tiny --out /tmp/check.json   # smoke test
python3 examples/layerwise_word_sense/replicate_v1.py --rehearse --out /tmp/rehearsal.json   # made-up states, about 10 minutes
```

## Next

The locked test is done and spent: its 48 families can't be fresh again. The 47 held families are still unread by any BERT model under test. A new question needs its own plan and John's word.

Two ideas of John's from the result, neither planned nor run:

- **Several words together.** One word's sense needs few layers, but higher layers may say more about n-tuples. A descriptive hint: with the word hidden, sense given the word goes from 0.84 at layer 1 to 0.96 at layer 12 (mixture), against 0.94 to 0.96 with it visible.
  dot suggests starting with pairs: fresh families with two target words whose identities and senses stay the same while their relation is reversed, early layers (1 to 6) against late ones (7 to 12), and one test of whether depth helps the relation more than it helps a single word's sense.
- **Where to freeze.** If only the top layers are trained, freeze where sense stops improving. Here that is about layer 6, but the curve is flat, and it shows where sense can be read and not which layers a task has to change. A test would compare a few depths on new sentences.
