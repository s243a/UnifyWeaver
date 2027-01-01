# Plan: do the grammar's rule gates help on real sentences?

**Status:** plan only, changed after dot's review of `4f703f97d`. Nothing is drawn for the test, judged or scored. Follows the [rule gates](../../src/unifyweaver/grammar/README.md#how-far-to-trust-a-rule-gates) (#4760) and their demo with a made-up judge (#4761).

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

**Microtheories.** The grammar's nine rules are too few to group well: with plenty of sentences for each rule, a group only moves the same number around. So the microtheories here are WordNet's 15 kinds of verb (communication, motion, creation, stative and so on), a list that I didn't make. They are a fixed stand-in. A gain would show that such groups help a gate, and not that microtheories inherit logically from each other. A reading's gate is John's sum:

> the rule's own importance + the importance of the verb's microtheory

A verb that was never seen still has a microtheory. That is the whole reason to expect something. WordNet 3.0 decides, by the first meaning that it lists for the verb, without a look at the sentence (the file is pinned by hash). Verbs that it lacks get a kind of their own.

**Sentences.** About 2,700 with about 700 verbs: at most 6 for each verb and shape (16 for the rare ones), one for each article, without near-copies, drawn by a hash and never by a score. Each must have exactly one complete reading by SWI-Prolog, with the words' kinds given by the tagger. Clauses are cut at punctuation, *and*, *but* and *or*, by a rule fixed beforehand, and the judges see the whole sentence. This isn't the everyday mix, so results are also given reweighted to it. The result says how many sentences were left after each step: the tagger, the grammar, the drawing and the judges.

About 2,400 of them have one verb, and the main questions are asked on those. Readings with two verbs (a purpose, or a sentence inside) are a group of their own. They are scored only by gates that saw neither verb.

**What the judges answer.** Each reading is put to them as what the grammar really says about it, in plain words: who did the deed, what it was done to, where it went, what it was for. For each: *right* if the sentence says so, *wrong* if it doesn't, or *can't tell*. How likely it is in the world doesn't matter. The codebook shows examples of both answers for each of these, made up and not from the corpus:

- verbs that say what something is or has: "she became a judge" doesn't say that she did something to a judge, while "the box held the letters" does say what held what;
- figures of speech: "the decision led to protests" is no journey;
- a *by* that names no doer: "paid by results", "finished by noon";
- clauses whose meaning changes with the rest of the sentence, like one inside "it is not true that".

A sentence that the tagger or the cut has broken is marked *broken*. **Broken and can't-tell sentences are left out of every arm.** Two repeats of the main question count each of them as *wrong* instead, to see if that changes the answer.

**The arms.** One weight for each reading, the product of its gates, trained by log loss:

| Arm | What sets a gate |
|---|---|
| `constant` | one number for everything |
| `rule` | one number for each rule |
| `sum` | John's sum, above |
| `shuffled` | the same, with the verbs dealt out to microtheories of the same sizes by chance: 20 fixed deals, and their losses averaged |
| `inherit` | `sum`, and a part for each rule in each microtheory, which inherits softly: with few examples it stays near the sum |
| `types` | `sum`, and what kind of thing each party is (WordNet's noun kinds, and person, place or organization for names) |
| `link` | `types`, and the learned link from a sentence's embedding to the basis of singular vectors |
| `embedding` | the same embedding alone, with no rules, as the rival |

With one verb in a reading, `sum` is the same as a plain logistic regression on the rule and the kind of verb. That's as it should be: what makes it a gate shows only where several rules act together, so the two-verb group also gets that plain regression as a rival.

**What is counted**, on the one-verb readings, for verbs that the arm wasn't trained on, with 95% intervals from drawing whole verbs again:

1. **FIRST: `sum` over `rule`.**
2. **SECOND: `sum` over `shuffled`.** Without this, FIRST would only say that more numbers help.

   **The one main claim, "the microtheories help", needs both intervals above 0.** If FIRST is below 0 they *hurt*. Anything else is *inconclusive*.
3. THIRD: `types` over `sum`. FOURTH: `link` over `types`. FIFTH: `link` over `embedding`, so whether the rules are worth having at all. These are planned and not corrected.
4. For description: `inherit` over `sum`; each rule and each kind of verb; the two-verb group; how many wrong readings get through when 80%, 90% or 95% of the right ones are kept; and the everyday mix.

**What it could find.** I planted answers on the real verbs and counts and ran everything, from drawing the folds to the intervals, 36 times for each row (with 3 shuffled deals instead of 20):

| How much kinds of verb differ (standard deviation, log-odds) | Gain of FIRST | FIRST and SECOND both above 0 |
|---|---:|---:|
| not at all | -0.004 ± 0.005 | never |
| 1.0 | +0.031 ± 0.015 | 9 in 10 |

An earlier set of runs with the `inherit` part found a difference of 0.5 only 1 time in 4. So a clear difference would show, and a small one probably wouldn't. `inherit` cost a little in both rows, because the planted answers were a plain sum. That is why FIRST uses the plain sum.

## Part B: which reading is meant?

**Sentences.** About 240, written for this in 60 sets of 4. In each set the words that could go either way change places, so that position alone can't be the answer: who goes, whom they go to, and what for. Sets that share a template or a pair of fillers form a family. Some are meant to be open, like the cat and the dog. A script checks that each has exactly the two readings. Nobody who writes them judges them.

**What the judges answer.**

1. Who was going to do it: a split of 100 points, like John's 75 for the cat and 25 for the dog.
2. Apart from that, does this happen in the real world: *common*, *odd* or *impossible*?

**The arms:** 50/50; the nearer one, as a fixed 90/10 and as one learned split; the gates with the kind of clause; with logical types; and with how well a word fits its blank. For that last one a ready-made BERT fills "the ___ went to the store to buy milk", corrected for how common the word is. Nothing in BERT is trained. One number says how much to trust it.

**What is counted:** how close an arm's split comes to the judges' average (cross-entropy), with whole families left out in turn. No arm may say less than 2 points for a reading, so that a sure mistake costs the same in all of them. Main question here: does BERT's fit help, over the gates with types? This is a small pilot, never added to Part A: 60 sets can show only a large effect, and only for these judges. Their splits are opinions, not how often it happens, so how far they agree is given beside every number.

**A side experiment, on practice only (John's idea): a small reasoning loop.** Prolog compares the readings, finds what they disagree on, and makes the question that would settle it. A first sketch of about 20 lines already does that for the cat and the dog, and asks nothing where nothing is in doubt. The questions look like "Cats ___ milk", and BERT says how much better *like* fits the blank than *hate*. The answer comes back as a soft fact with its own gate, and Prolog weighs the readings again. BERT fills one blank and writes nothing, since it isn't made for writing. No question holds a *not*, which such models are known to overlook. If this does better than the plain fit on practice, it becomes an arm of a later test, not of this one.

Question 2 is only described: where the judges say *impossible*, what would a rule have to know? John's hidden assumptions ("cats want milk", "a dog can be a person") would be written from that list, as soft rules with their own gates, in a later test on fresh sentences.

## Judging

- Two blind readers of different families, Claude and Gemini, each in fresh sessions on John's PC that hold only their packet, as in [the last reading](https://github.com/s243a/UnifyWeaver/pull/4753). No reader sees a score, an arm or this plan.
- **Kimi or Grok settles what they differ on**, as John suggested, if one can be run cleanly. If not, a fresh Claude does, and the result says so.
- **John, only if they want to:** 20 sentences of Part B, picked beforehand, before seeing any answer. dot would find that especially useful. No person checked the judges of the last tests, and ten minutes would show whether the judges lean the way a person does.

## Order of work

Each step waits for John's yes, and dot looks at steps 2 to 4 before they run.

1. **Build, in the cloud:** let a use of a rule carry its verb's microtheory, make the word rows, draw the sentences, and write Part B. Verbs are split by a hash: 1 in 5 for practice, the others for the test.
2. **Practice:** judge only the practice verbs, about 500 sentences and 10 sets. Settle the wording, the penalties and the cutoffs. If nearly every reading is right, or the two readers agree too rarely, stop here and say so.
3. **Freeze** code, sentences, settings and packets by hash, before any test sentence is read by a judge.
4. **Read** on the PC, **score once**. This is cross-validation by verb, not one untouched test set. The test verbs are split in 8, and each part is scored by gates trained on the rest and on practice, with the settings of step 2. The 8 parts are fixed before any label exists. Everything that is fitted (weights, the basis, the link, scales, cutoffs) is fitted without the part it is scored on. The intervals hold for these parts and don't cover what another split would give, so the wording of the result stays modest. Nothing is changed afterwards.

It all runs on a CPU except BERT and the embedding, which need a few minutes of John's GPU or a slower CPU run. The gates only go to the GPU if they win.

## What it can't show

- Nothing about sentences that the grammar can't read, which is nearly all of Wikipedia.
- Nothing about search. The G2 search tests are spent and stay so.
- Mistakes of the tagger and of the grammar are mixed in Part A, since both make the reading. *Broken* separates only the clear ones.
- Part B's sentences are written by a model, and a person might not write like that.

No Wikipedia sentence will be put in this repository, only their ids, scores and votes.
