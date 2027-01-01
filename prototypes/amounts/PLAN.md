# Plan: does converting units help a filter, and do Prolog's rules add to that?

**Status:** a plan. Nothing is built, drawn, scored or judged for the test. Building it, running it and merging it each wait for John.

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

One statement a sentence, one sentence an article (`statements.py`): height, length, width, depth, height above sea level, area or weight. The thing is drawn among the sentence's noun phrases, and the number near any amount of the right kind, always in a unit that the sentence doesn't use. The number is at least a tenth clear of every amount of that kind. No draw looks at whose size Prolog thinks it is. Readers follow [CODEBOOK.md](CODEBOOK.md). *Right* means yes. *No* and *unknown* are both "not supported" for a filter, and are also reported apart.

## The arms

Logistic fits with a ridge of 1, trained on practice and frozen before the test.

| Arm | Sees |
|---|---|
| `model` | RoBERTa large (MNLI), untrained here, on the statement and on its opposite |
| `converted` | the same model on the same two, in the unit of the amount **nearest to the thing**. It isn't told which amount the statement was drawn from |
| `sums` | no model: does every amount of that kind fit; does the nearest one, also fading with the distance; how far it is; how many there are |
| `cheap` | `converted` and `sums` |
| `both` | `cheap`, and the answer of `amounts.pl` |

## The sentences

- The same slice as the test of how long things lasted: articles 58,000 to 481,417 of `../missing_rules/sample.py`, one sentence each. A script has gone through these sentences for lengths of time, and the 700 that were read then are left out, as are all texts of earlier tests and practice, by hash. Nobody has read the others.
- **600 at random**, from about 1,600 if the slice is like practice (220 from 58,000 articles). With fewer than 450 usable ones the answer is *inconclusive*. One draw, and nothing is put back.
- The result is about statements made this way, where the unit always differs. It isn't about all of Wikipedia or what people search for.

## The questions

Log loss, with intervals from 10,000 redraws of articles. Both are primary, so each gets a 97.5% interval. *Helps* if it lies above 0, *hurts* if below, otherwise *inconclusive*.

1. **CONVERTING: `converted` over `model`.**
2. **WHOSE: `both` over `cheap`.**

For description: `cheap` over `converted` and over `sums`; "more" against "less" among those that the readers can decide; sentences with one amount and with several; each size and each rule; without *unknown*; what `amounts.pl` says alone; and the share of the others shown when each arm keeps 80%, 90% and 95% of the right ones.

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

1. **A second practice set**, with the rules as they stand: another statement for each used sentence. The weights are trained on both sets. Rules may still change here, and nowhere later.
2. Draw, score and pack the 600, then lock code, inputs, scores, packets, models and versions by hash, in one commit. Most of the scripts come from `../how_long`. **dot clears the scripts before the draw and the freeze before anybody reads.**
3. **The readers are fresh sessions on John's PC that hold only their packet**, as in `../how_long/READING.md`: A is Claude and B is Gemini. Where they differ, C settles it. C is of another family, Kimi or Grok as John prefers, because last time a second Claude sided with the first in 45 of 54 cases. Which one, and how it is reached, is settled before the freeze. If neither can be reached, those statements are left out and counted, and the result is also given with them counted each way.
4. It is scored once, and a repeat must give the same. No rule, weight or label changes afterwards.
