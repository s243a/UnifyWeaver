# Plan: does converting units help a filter, and do Prolog's rules add to that?

**Status:** a plan. Nothing is built, drawn, scored or judged for the test. Each next step waits for John, as the end of this page says.

## Why

John suggests filtering on what Prolog can work out, with little stored. For amounts the only stored facts are a small table of units and the words for what is measured. Made-up example:

> The Ardle, a river of 250 miles, passes a 40-foot statue.

| Statement | Right answer |
|---|---|
| The Ardle is more than 300 kilometres long. | yes |
| The Ardle is more than 500 kilometres long. | no |
| The statue is more than 300 kilometres long. | unknown |

In practice a language model often got "more" and "less" wrong when the statement used another unit than the sentence. It rarely did once the statement was converted.

**This is not a claim that Prolog is needed for converting.** Any table of units does that. Prolog's own part is *whose* size it is, and which size. So there are two questions.

## What is judged

One statement a sentence, one sentence an article (`statements.py`): height, length, width, depth, height above sea level, area or weight. The thing is drawn among the sentence's noun phrases, and the number near any amount of the right kind, always in a unit that the sentence doesn't use. Area is asked as "has an area of". Readers follow [CODEBOOK.md](CODEBOOK.md). *Right* means yes. *No* and *unknown* are both "not supported" for a filter, and are also reported apart.

- **Who gets in.** A sentence counts if `amounts.pl` finds an amount of the right kind in it, whoever it belongs to. Whether its rules can answer plays no part, so statements that they can't answer stay in.
- **Clear numbers.** After both are turned into the base unit, the number is at least a tenth of the bound away from **every** finite bound of **every** amount of that kind, not only from the one it was drawn near. So it never hangs on whether a limit is included, on rounding or on which ton is meant. It may lie inside a range or beyond an open limit, and the answer is then often *unknown*.
- **Bounds.** "Over", "more than" and "above" leave the number out, "at least" and "no less than" keep it in. "Under", "less than" and "below" leave it out, "at most", "up to" and "no more than" keep it in. None of these gives the other bound. "Nearly" is from a tenth below, "about" a tenth either way, and a bare number 3% either way.
- **Units.** 1 mile = 1609.344 m, 1 foot = 0.3048 m, 1 yard = 0.9144 m, 1 inch = 0.0254 m, 1 acre = 4046.8564224 m², 1 pound = 0.45359237 kg, and a square mile or foot is the square of the length. A "tonne" or "metric ton" is 1,000 kg, a "short ton" 907.18474 kg and a "long ton" 1016.0469088 kg. **A plain "ton" is anything from 907.18474 to 1016.0469088 kg, for every arm.** Nautical miles, cubic units and products such as tonne-kilometres are no amounts here.

## The arms

Logistic fits with a ridge of 1, trained on practice. The weights, the ridge, how a missing answer is written and the clipping of probabilities to 0.001–0.999 are frozen before the draw. All arms are compared on exactly the same statements.

| Arm | Sees |
|---|---|
| `model` | RoBERTa large (MNLI), untrained here, on the statement and on the one with "more" and "less" swapped |
| `converted` | the same model on the same two, in the unit of the amount of that kind **nearest to the thing** |
| `sums` | no model: does every amount of that kind fit; does the nearest one, also fading with the distance; how far it is; how many there are |
| `cheap` | `converted` and `sums` |
| `both` | `cheap`, and the answer of `amounts.pl`: 1 for yes, -1 for no, 0 for unknown, and a mark for unknown |

- **What the converter knows** is the sentence and the statement, as it would in use. The nearest amount is the one whose first word is the fewest words from the head of the thing, and of two equally near ones the earlier. It isn't told which amount the number was drawn from, whose size it is or what the readers say. Without an amount that it can convert, it would leave the statement as it is, but no such sentence gets in.
- Statements are only ever made in units with one size, so never in plain tons. Where the nearest amount is in plain tons, the converted statement says "tons" and counts one as 1,000 kg. All comparisons still use the whole span.
- The converted number has three figures. A statement whose number then lies on another side of any bound, for any ton that could be meant, stops the build.
- The swapped statement is only a second look for the model. Nobody judges it. It isn't the exact opposite, since "not more than" includes equal, but no number here is near equal.

## The sentences

- The same slice as the test of how long things lasted: articles 58,000 to 481,417 of `../missing_rules/sample.py`, one sentence each. A script has gone through these sentences for lengths of time.
- **Left out:** every article with a sentence that anyone has judged for an earlier test or practice, every text of those, and every near copy. Two sentences are near copies if they are the same after lower case, without digits and punctuation, or if the three-word runs that both have are at least nine tenths of all that either has. That also holds among the 600.
- **600 at random**, from about 1,600 if the slice is like practice (220 from 58,000 articles). One draw, and nothing is put back. Who gets in, and the list of what is left out, are fixed by hash before the draw.
- **The answer is *inconclusive* without scoring** if fewer than 450 are usable, or fewer than 60 of them are right, or fewer than 60 are false. In practice 16% were right and 17% false, so about 95 and 100 are expected.
- The result holds for statements made this way, where the unit always differs, in sentences whose amounts `amounts.pl` can find. It says nothing of all Wikipedia or of what people search for.

## The questions

Log loss, with intervals from 10,000 redraws of articles. Both are primary, so each gets a 97.5% interval. *Helps* if it lies above 0, *hurts* if below, otherwise *inconclusive*.

1. **CONVERTING: `converted` over `model`.**
2. **WHOSE: `both` over `cheap`.** This is what Prolog's answer adds to these cheap signals. That answer also picks which size is meant, so it isn't a clean test of whose size alone.

For description: `cheap` over `converted` and over `sums`; "more" against "less" among those that the readers can decide; sentences with one amount and with several; each size and each rule; without *unknown*; what `amounts.pl` says alone; and the share of the others shown, both at the cutoff fixed in practice and when each arm keeps 80%, 90% and 95% of the right ones in the test.

## Practice so far

203 judged statements, all from used sentences. One reader (Claude, who wrote the rules) judged them, and the rules were mended after reading the misses. **It confirms nothing.**

| Five folds, 20 times | Log loss | Others shown with 90% of the right ones |
|---|---|---|
| `model` | 0.382 | 65% |
| `converted` | 0.257 | 14% |
| `sums` | 0.307 | 29% |
| `cheap` | 0.244 | 24% |
| `both` | 0.219 | 19% |

- CONVERTING: +0.125, standard error 0.031. WHOSE: +0.025, standard error 0.015. With 600 statements the standard errors should be near 0.018 and 0.009, so the second one could still come out *inconclusive*.
- Only 33 of the 203 were right ones, so the shares are rough.
- A first version took the unit of the very amount that the statement was drawn from, which an honest filter can't know. The numbers here are after that was fixed.

## What it can't show

- Nothing about a search list.
- Only amounts that `amounts.pl` can read. About 1 sentence in 70 has one.
- spaCy makes the noun phrases, and Prolog uses its links. Poor ones can be answered *broken* and are left out.
- No person checks the readers unless John wants to.

## Steps, if John says yes

1. **Bring the code in line with this plan:** the ton, nautical miles, open limits and ranges, three figures and "has an area of". The practice numbers above are from before that.
2. **A second practice set**, with the rules as they then stand: another sentence from each practice article, so that the rules haven't been mended on it. One reader, as before. It shows how the rules do on sentences they haven't met. The weights are then trained on both sets, with folds by article. Rules may still change after that, and nowhere later. These sentences never go into the test.
3. Draw, score and pack the 600, then lock code, inputs, scores, packets, models and versions by hash, in one commit. Most of the scripts come from `../how_long`. **dot clears the scripts before the draw and the freeze before anybody reads.** The checks include a run with the amount it was drawn from, and its owner, changed: no arm may notice.
4. **The readers are fresh sessions on John's PC that hold only their packet**, as in `../how_long/READING.md`: A is Claude and B is Gemini. Where they differ, C settles it, without their answers. C is of another family, Kimi or Grok, because last time a second Claude sided with the first in 45 of 54 cases. The exact program, model and settings are fixed before the freeze. **If neither can be reached cleanly, the work stops and John decides**, before anything is sent.
5. **Settling:** what A and B agree on stands. Otherwise C's answer stands if it is the same as one of theirs. If all three differ, the statement is unsettled. *Broken* and unsettled ones are left out of both questions alike. All counts and the agreement are reported, and both questions again with the unsettled ones all counted as right and all as not.
6. It is scored once, and a repeat must give the same. No rule, weight or label changes afterwards.

**John is asked twice:** first for steps 1 and 2 only, and then, with the scripts and the second practice in hand, for the test itself.
