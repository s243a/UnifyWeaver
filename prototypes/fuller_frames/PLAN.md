# Plan: frames that keep what the action was done to

Written before any sentence of the new searches was read by a person or a judge. Prototype, opt-in, not wired into anything.

## The mistake to fix

In [../related_words](../related_words) Prolog finds a *bare frame* in a sentence ("X took Y") and a language model says how closely that means the
searched action. A bare frame can lose what the action was done to: "Italy took part in the Six Nations" became "X took Y", which is close to "X seized Y".

A *fuller frame* keeps the words around each party (`fuller.py`): "X took part". Y still stands for the other party when it is a plain name of the right kind.
Any other party keeps its own words, and the model is then asked whether X did it to "at least one of the countries". Prolog still finds the frames, with the
unchanged rules of `../related_words/frames.pl`.

**Closeness of a fuller frame = the mean of the bare frame's score and the own words' score.** Every bare frame stays; where no own words can be put together, the bare score stands for both. Slopes per level, the cap at 6, the gates for the searched word
and the training are those of `../related_words/related.py`.

## What the used sentences say

11,274 sentences of the earlier tests, which are spent. About 11 ways of combining the two scores were tried on them and the mean was kept, so these numbers flatter it.
Trained on some actions, tried on the others (`system.py try`, seeds 0 and 1):

- The evidence of the frames without the model's score of the whole sentence, over the 21,730 directions that the searched word doesn't read: log loss 0.1061 to 0.1042, lower by 0.0019 (0.0008 to 0.0032); seed 1: 0.0018.
- Beside the language model's score of the whole sentence: no gain (-0.0001).
- Order of the search, average precision: fuller over bare +0.004 and -0.000; fuller over the gate +0.018 (-0.003 to +0.038) and +0.011.
- 28 plain sentences (`controls.py`), written before their closeness was looked at: 17 come out right, against 18 with bare frames. The mean weakens wrong evidence more often than it removes it.

So a gain in the order is **not expected to be large**, and the first question is about the evidence of the frames by itself. That evidence is Prolog's frames plus the language
model's score of a frame, not Prolog alone.

## New searches

225 pairs of searches ("countries that Italy visited", "countries that visited Italy"), 53 actions and 147 names, drawn by `seek.py` with a fixed seed from counts of
names around the action words. None of the actions was judged before. 33 of the 53 have an earlier relative that means nearly the same (`families.json`). Each pair gets its
20 closest sentences by the same encoders as before (30 before): on used sentences the first 20 hold 244 of 271 searches with a right one, and more pairs can be
judged for the same work. Texts judged before are taken out, under any id. 4,500 sentences in all.

## Judging

Two Claude readers, blind to each other, to every score and to which system read what, with the unchanged codebook of `../who_did_what`. A third reads what they disagree on or can't tell.
Per direction two of three decide, otherwise it is unsure. The votes are committed before anything is scored. No person checks them, and the write-up will say so.

## What is counted, once

`result.py freeze` pins code, data, models, versions, sentences, readings and scores first. Intervals are 95% bootstraps over whole actions, 10,000 draws.

- **FIRST (the fix):** over every direction that the searched word doesn't read, whether it has a frame or not, how much lower is the log loss of the frames' evidence with fuller frames than with
  bare ones? Each has its own slopes and intercept, trained on the practice sentences. *Fuller frames help* if the interval lies above 0, *harm* if below 0, otherwise inconclusive; also inconclusive with fewer than 30 right directions or 15 actions.
- **SECOND:** average precision, fuller frames over the gate for the searched word alone.
- **THIRD:** average precision, the whole system over the language model alone. A gain here is about everything together, not about Prolog or this fix.
  For both: *gain* if the interval lies above 0 and the mean is at least 0.02, *no useful gain* if the upper end is below 0.02, otherwise inconclusive; also with fewer than 40 searches or 15 actions.

FIRST is the only primary question, and no other result can rescue it. A gain there says nothing about the order of a search. The intervals of the others aren't corrected for being several.

Also printed, for description: FIRST only where at least one of the two reads (fixed before any label), and each kind of frame against no evidence at all; how many directions only one of the two reads;
FIRST by name and by family of actions, with the number of right directions, actions and families behind it; fuller over bare in the order; the same beside the model's score; how many are right at each closeness; by name and by family of actions; actions without an
earlier relative; unsure ones counted as right or wrong; each reader alone.

**The earlier system, unchanged.** The gates of `../related_words/run/trained.json` are also run on the new searches, related words over the gate, beside
their first test (+0.026, -0.005 to +0.053, 30 sentences each) and that test cut to the closest 20. The new searches alone are a fresh test at 20 sentences, not an exact repeat at 30. Both together, at 20, are for
description, because this look was decided after the first result was known. `readings.py old` finds the bare frames once more with the older script itself, and `result.py` stops unless both
give the same frames, closeness and level in every direction.

A miss is no error: a right direction that no frame reads is counted apart from a wrong reading.

## What it can't show

Claude writes the rules, picks the actions and judges the sentences. The sentences are from Wikipedia and are chosen by an encoder, so nothing here says how many right sentences the lists miss.
On used sentences a search's gain has a spread of about 0.16, so an interval of ±0.018 would take about 270 searches with a right sentence; about 120 to 150 are expected here. SECOND may well stay inconclusive.

No Wikipedia text is in this folder. The fuller frames hold words of the sentences, so only their hashes and scores are kept.
