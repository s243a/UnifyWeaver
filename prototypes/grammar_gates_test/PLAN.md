# Plan: do the grammar's rule gates help on real sentences?

**Status:** plan only. Nothing is drawn for the test, judged or scored. Follows the [rule gates](../../src/unifyweaver/grammar/README.md#how-far-to-trust-a-rule-gates) (#4760) and their demo with a made-up judge (#4761).

## The question

A gate says how far to trust a rule. John's idea is that a gate adds up the rule's own importance and that of every microtheory it is in, with logical types and a learned link from a language model as further inputs. So far only made-up judges have taught the gates. **Does the sum help on verbs that the gates have never seen?**

The judges say what the sentence **means**, not whether it is true in the world. "The dog went to the store to buy milk" is a fine reading of a story. How likely that is gets its own question and its own number, and no gate is trained on it here.

## What real text allows

Counted in the 15.3 million sentences of the Wikipedia corpus that the earlier tests used, with a tagger's word kinds and no judge. The numbers are rough, since the grammar itself hasn't read them yet.

| Shape | Whole sentences | Clauses cut from longer sentences |
|---|---:|---:|
| someone did something to something | 2,624 | not counted |
| ... was done by someone | 2,195 | not counted |
| someone went to a place | 153 | not counted |
| ... to do something | 18 | 274 |
| with a sentence inside ("that ...") | 18 | about 400 |

- **There is enough to ask whether a lone reading is right.** Mistakes there are real: "the decision led to protests" is no journey, "teachers were paid by results" has no doer, and "she became a judge" does nothing to a judge.
- **There is almost nothing to ask which of two readings is right.** The only real choice in this grammar is who a purpose belongs to, as in "the cat went to the dog that went to the store to buy milk". A search of half the corpus for that shape found none. Those sentences must be written.

So there are two parts. They answer different questions and are never pooled.

## Part A: can a lone reading be trusted?

**Microtheories.** The grammar's nine rules are too few to group well: with plenty of sentences for each rule, a group only moves the same number around. So the microtheories here are the kinds of verb. WordNet sorts verbs into 15 (communication, motion, creation, stative and so on), and I didn't make that list. A use of a rule then gets:

> the rule's own importance + the importance of the verb's microtheory + a smaller part for that rule in that microtheory

The last part inherits softly from the first two, as in John's implication: with few examples it stays near its parents. A verb that was never seen still has a microtheory. That is the whole reason to expect something. The first meaning that WordNet lists for a verb decides, without looking at the sentence. Verbs that WordNet lacks get a kind of their own.

**Sentences.** About 2,700 with about 700 verbs: at most 6 for each verb and shape (16 for the rare ones), drawn by a hash and never by a score. Each must have exactly one complete reading by SWI-Prolog, with the words' kinds given by the tagger. Clauses are cut at punctuation, *and*, *but* and *or*, by a rule fixed beforehand, and the judges see the whole sentence. This isn't the everyday mix, so results are also given reweighted to it.

**What the judges answer.** Each reading becomes plain statements, such as "The decision went somewhere, and the place was multiple protests". For each: *right*, *wrong*, or *can't tell*. Right means that the sentence says so: the first party did the deed, and the second is what it was done to, or where it went. A verb that only says what something is, has or contains is *wrong*. A sentence that the tagger or the cut has broken is marked *broken* and is counted, but not scored.

**The arms.** One weight for each reading, the product of its gates, trained by log loss:

| Arm | What sets a gate |
|---|---|
| `constant` | one number for everything |
| `rule` | one number for each rule |
| `microtheory` | John's sum, above |
| `shuffled` | the same, with the verbs dealt out to microtheories of the same sizes by chance |
| `types` | `microtheory`, and what kind of thing each party is (WordNet's noun kinds, and person, place or organization for names) |
| `link` | `types`, and the learned link from a sentence's embedding to the basis of singular vectors |
| `embedding` | the same embedding alone, with no rules, as the rival |

**What is counted**, all on verbs that the arm wasn't trained on, with 95% intervals from drawing whole verbs again:

1. **FIRST, the one main question: `microtheory` over `rule`.** *Helps* if the interval is above 0, *hurts* if below, otherwise *inconclusive*.
2. SECOND: `microtheory` over `shuffled`. Without this, FIRST would only say that more numbers help.
3. THIRD: `types` over `microtheory`. FOURTH: `link` over `types`. FIFTH: `link` over `embedding`, so whether the rules are worth having at all. These are planned and not corrected.
4. For description: each rule and each kind of verb, how many wrong readings get through when 80%, 90% or 95% of the right ones are kept, soft implication with a learned strength against the fixed one, and the everyday mix.

**I'd say that the gates help only if FIRST and SECOND are both above 0.**

**What it could find.** I planted answers on the real verbs and counts, and ran the comparison 24 times for each row:

| How much kinds of verb differ (standard deviation, log-odds) | Gain of FIRST | Interval above 0 |
|---|---:|---:|
| not at all | -0.006 ± 0.005 | never |
| 0.5 | +0.005 ± 0.009 | 1 in 4 |
| 1.0 | +0.024 ± 0.014 | 9 in 10 |
| 1.5 | +0.082 ± 0.023 | always |

So a clear difference between kinds of verb would show, and a small one probably wouldn't. If there's none, the extra numbers cost a little.

## Part B: which reading is meant?

**Sentences.** About 240, written for this in 60 sets of 4. In each set the words that could go either way change places, so that position alone can't be the answer: who goes, whom they go to, and what for. Some are meant to be open, like the cat and the dog. A script checks that each has exactly the two readings. Nobody who writes them judges them.

**What the judges answer.**

1. Who was going to do it: a split of 100 points, like John's 75 for the cat and 25 for the dog.
2. Apart from that, does this happen in the real world: *common*, *odd* or *impossible*?

**The arms:** always the nearer one; the gates with the kind of clause; with logical types; and with how well a word fits its blank. For that last one a ready-made BERT fills "the ___ went to the store to buy milk", corrected for how common the word is. Nothing in BERT is trained. One number says how much to trust it.

**What is counted:** how close an arm's split comes to the judges' average (cross-entropy), with whole sets left out in turn. Main question here: does BERT's fit help, over the gates with types? 60 sets can show only a large effect.

**A side experiment, on practice only (John's idea): a small reasoning loop.** Prolog makes the question that would settle the reading, such as "Cats ___ milk", and BERT says how much better *like* fits the blank than *hate*. The answer comes back as a soft fact with its own gate, and Prolog weighs the readings again. BERT fills one blank and writes nothing, since it isn't made for writing. No question holds a *not*, which such models are known to overlook. If this does better than the plain fit on practice, it becomes an arm of a later test, not of this one.

Question 2 is only described: where the judges say *impossible*, what would a rule have to know? John's hidden assumptions ("cats want milk", "a dog can be a person") would be written from that list, as soft rules with their own gates, in a later test on fresh sentences.

## Judging

- Two blind readers of different families, Claude and Gemini, each in fresh sessions on John's PC that hold only their packet, as in [the last reading](https://github.com/s243a/UnifyWeaver/pull/4753). No reader sees a score, an arm or this plan.
- **Kimi or Grok settles what they differ on**, as John suggested, if one can be run cleanly. If not, a fresh Claude does, and the result says so.
- **John, only if they want to:** 20 sentences of Part B, before seeing any answer. No person checked the judges of the last tests, and ten minutes would show whether the judges lean the way a person does.

## Order of work

Each step waits for John's yes, and dot looks at steps 2 to 4 before they run.

1. **Build, in the cloud:** let a use of a rule carry its verb's microtheory, make the word rows, draw the sentences, and write Part B. Verbs are split by a hash: 1 in 5 for practice, the others for the test.
2. **Practice:** judge only the practice verbs, about 500 sentences and 10 sets. Settle the wording, the penalties and the cutoffs. If nearly every reading is right, or the two readers agree too rarely, stop here and say so.
3. **Freeze** code, sentences, settings and packets by hash, before any test sentence is read by a judge.
4. **Read** on the PC, **score once**. The test verbs are split in 8, and each part is scored by gates trained on the rest and on practice, with the settings of step 2. Nothing is changed afterwards.

It all runs on a CPU except BERT and the embedding, which need a few minutes of John's GPU or a slower CPU run. The gates only go to the GPU if they win.

## What it can't show

- Nothing about sentences that the grammar can't read, which is nearly all of Wikipedia.
- Nothing about search. The G2 search tests are spent and stay so.
- Mistakes of the tagger and of the grammar are mixed in Part A, since both make the reading. *Broken* separates only the clear ones.
- Part B's sentences are written by a model, and a person might not write like that.

No Wikipedia sentence will be put in this repository, only their ids, scores and votes.
