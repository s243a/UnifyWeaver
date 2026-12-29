# Plan: frames for four gaps in the rules

Written before any sentence of the new searches was read by a person or a judge. Prototype, opt-in, not wired into anything.

## The gaps

In the test of [../fuller_frames](../fuller_frames) no rule and no frame read 138 of the right directions. Claude read them all and gave each one main cause (no person checked them).
70 of the 138 came from four gaps:

| Gap | Of 138 | Now |
|---|---|---|
| The action is a noun with both sides around it: "exports to Kenya from Pakistan" | 22 | rules `two_sides`, `nobodys` in `more.pl` |
| An amount stands where the rules want a noun: "has given more than $13.5 billion to Ukraine" | 19 | rule `amount` |
| Only what was moved, and where: "British soldiers were deployed to Rwanda" | 17 | rule `moved` |
| The frame was found, and left out because it holds the searched word, which older rules were to read: "Iran imported nuts from Afghanistan" | 12 | it counts, `searched word` in `more.py` |

The older rules and frames stay as they are; `more.py` adds to them. An added frame counts only where the searched word's own rules read nothing in that direction, like every frame before.
How its closeness is scored, the cap at 6 and the way of training are those of `../fuller_frames`. The weights are not: both arms, without and with the added frames, are fitted anew on the same practice sentences. In each direction only the closest frame counts, old or added,
so nothing is counted twice there. The two directions of a sentence do enter the ranking together, and one can come from the searched word and the other from an added frame. Those are counted apart (below).

**Three rules were taken out again.** On the used sentences they read about 56 directions with a closeness above 0, and none was right: "Swiss exports of machinery to Malaysia" (what goes on after "of"), "in their final defeat to Japan" (a pronoun
as the owner), "sent weapons from Italy to Malta" with the verb. Verbs that move nothing ("located", "used", 13 words) were taken out of `moved`.

## What the used sentences say

14,854 sentences of the earlier tests, which are spent. The rules were written from 138 statements in the last of these tests, and the choice of rules looked at all sentences, so these numbers flatter. **920 sentences are left out of all training:** the 46 pairs of the last test
whose answers of one reader were partly filled in with "none" by a script (`../fuller_frames/sensitivity.py`). Trained on some actions, tried on the others (`arms.py try`, seeds 0 and 1):

| Added frames against fuller frames | All | Without the last test, from which the rules were written |
|---|---|---|
| Log loss of the frames' evidence, lower by | 0.0036 (0.0021 to 0.0053) | 0.0030 (0.0016 to 0.0045) |
| Average precision | +0.002 (-0.006 to +0.009); seed 1: -0.002 | -0.001 (-0.011 to +0.009); seed 1: -0.002 |

With the 920 sentences the added frames change 315 directions, 69 of them right. With a closeness of 3 or more it is 49 of 129. So Prolog should read more, most of what is added is wrong, and the closeness has to tell them apart. **No gain in the order of a search is expected.**
24 plain sentences (`controls.py`): 20 come out right, against 7 with the older frames. They were written for these rules, so that shows only that the rules do what they are meant to.
15 traps, written at dot's request before their closeness was looked at: 6 come out right, against 10 with the older frames. "Italian soldiers were killed in Spain" comes close to "Spain killed people from Italy", which it doesn't say, and "with a win over Spain in sight" counts as a win.
So **an added frame is evidence and not a conclusion**. No rule was changed after the traps.

## New searches

225 pairs of searches ("countries that toured Italy", "countries that Italy toured"), 55 actions and 141 names, drawn by `seek.py` with a fixed seed from counts of names around the action words. None of the actions was judged before; 38 have an
earlier relative that means nearly the same (`families.json`). They were listed without regard to the gaps. Each pair gets its 20 closest sentences by the same encoders. Texts judged before are taken out, under any id. 4,500 sentences in all.

## Judging

Two Claude readers, blind to each other, to every score and to which system read what, with the unchanged codebook of `../who_did_what`. A third reads what they disagree on or can't tell. Per direction two of three decide, otherwise it is unsure.
Every reader is told to write each line itself, also for "none", because in the last test two answer files were filled in by a script. The votes are committed before anything is scored. No person checks them, and the write-up will say so.

## What is counted, once

`result.py freeze` pins code, data, models, versions, sentences, readings and scores first. Intervals are 95% bootstraps over whole actions, 10,000 draws.

Before that, `../fuller_frames` is run once more by its own scripts on the new sentences, from the text to the scores. `result.py` stops unless its frames, sides, levels and closeness are those of the arm without the added frames, in every sentence and also where nothing is read.
It also stops when a pair of texts was scored that no frame needs, or one is missing.

- **FIRST (the added frames):** over every direction that the searched word doesn't read, whether it has a frame or not, how much lower is the log loss of the frames' evidence with the added frames than with fuller frames alone? Each has its own
  slopes and intercept, trained on the practice sentences. *The added frames help* if the interval lies above 0, *harm* if below 0, otherwise inconclusive; also inconclusive with fewer than 30 right directions or 15 actions.
- **SECOND:** average precision, with the added frames over fuller frames alone.
- **THIRD:** average precision, the whole system over the language model alone. A gain here is about everything together, not about Prolog or these frames.
  For both: *gain* if the interval lies above 0 and the mean is at least 0.02, *no useful gain* if the upper end is below 0.02, otherwise inconclusive; also with fewer than 40 searches or 15 actions.

FIRST is the only primary question, and no other result can rescue it. A gain there says nothing about the order of a search. The intervals of the others aren't corrected for being several.

Also printed, for description: what each rule reads, right and wrong, and how close; how often an added frame reads one direction while the searched word, a fuller frame or another added frame reads the other, and which of the two is right; FIRST with only the searched word's frames or only the new rules added, by the same weights; FIRST where either reads, against no evidence, beside the model's score,
by name and by family; how many are right at each closeness; SECOND and THIRD by name, by family and without the action that gains most; the added frames over the gate; actions without an earlier relative; unsure ones counted as right or wrong; each reader alone.

**The earlier system, unchanged.** The weights of `../fuller_frames/run/trained.json` are also run on the new searches, over its gate and over the model alone, beside its own test (+0.039 and +0.036) and both together. Its lead over the model was thin
(+0.002 to +0.079) and hung on one action. The new searches are a fresh test of it.

A miss is no error: a right direction that no frame reads is counted apart from a wrong reading.

## What it can't show

Claude writes the rules, picks the actions and judges the sentences. The sentences are from Wikipedia and are chosen by an encoder, so nothing here says how many right sentences the lists miss.
The four gaps are what one test missed. Other actions can have other gaps, and each rule fires rarely (284 new frames in 15,774 sentences), so a single rule can't be judged by itself here.

No Wikipedia text is in this folder. The frames with their own words hold words of the sentences, so only their hashes and scores are kept.
