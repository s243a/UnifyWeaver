# Layer-wise word–sense projections (steps 2 to 4)

Code for [the layer-wise projection design](https://github.com/s243a/UnifyWeaver/pull/4605)
(`docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md`, draft #4605): read which word, which
sense, and both together from every BERT layer, through one projection per layer into one
shared dictionary.

**Status.** Step 2, the dictionary check, has run on the pinned `bert-base-uncased` input
table. Step 3, the code, is tested on made-up data and a tiny random BERT. Step 4, the repeat of
locked run v1 on its stored last-layer states, **reproduced the whole receipt**. No new sentence has
been run through BERT for this experiment. There is no corpus, no locked rule and no result about
BERT's other layers yet.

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

## Running

```bash
python3 -m unittest tests.test_layerwise_dictionary tests.test_layerwise_projections -v
python3 examples/layerwise_word_sense/dictionary_check.py --tiny --out /tmp/check.json   # smoke test
python3 examples/layerwise_word_sense/replicate_v1.py --rehearse --out /tmp/rehearsal.json   # made-up states, about 10 minutes
```

## Next

The new corpus with its reviews and marks, the mask inventory, the frozen rules, and then one export and the locked test. None of these has started.
