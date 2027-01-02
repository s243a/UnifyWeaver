# Plan: does converting units help a filter, and do Prolog's rules add to that?

**Status:** John said yes to the test on Jan 1, 2027. `frozen.json`, once it is here, locks it.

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

One statement a sentence, one sentence an article (`statements.py`): height, length, width, depth, height above sea level, area or weight. The thing is drawn among the sentence's noun phrases, and the number near any amount of the right kind, always in a unit that the sentence doesn't use. Area is asked as "has an area of". Readers follow [CODEBOOK.md](CODEBOOK.md). *Right* means yes: the sentence gives such a size **for the thing itself**. What only follows from a part or from the whole counts as *unknown*, so this is not about everything that a sentence implies. *No* and *unknown* are both "not supported" for a filter, and are also reported apart.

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
| `both` | `cheap`, and the answer of `amounts.pl` as two signs, one for yes and one for no. *Unknown* is neither |

- **What the converter knows** is the sentence and the statement, as it would in use. The nearest amount is the one whose first word is the fewest words from the head of the thing, and of two equally near ones the earlier. It isn't told which amount the number was drawn from, whose size it is or what the readers say. Without an amount that it can convert, it would leave the statement as it is, but no such sentence gets in.
- Statements are only ever made in units with one size, so never in plain tons. Where the nearest amount is in plain tons, the converted statement says "tons" and counts one as 1,000 kg. All comparisons still use the whole span.
- **One table of units** goes from finding to saying: the converter names the unit by the size that `amounts.pl` gives it. Yards, square yards, square inches, and short and long tons are named as such, though no statement is asked in them. A unit without a name stops the build, so a nearer amount is never passed over.
- The converted number has three figures. It must lie strictly on the same side of every bound as the asked one, for every ton that could be meant. Otherwise the statement is dropped and counted, before the 600 are picked.
- The swapped statement is only a second look for the model. Nobody judges it. It isn't the exact opposite, since "not more than" includes equal, but no number here is near equal.

## The sentences

- The same slice as the test of how long things lasted: articles 58,000 to 481,417 of `../missing_rules/sample.py`, one sentence each. A script has gone through these sentences for lengths of time.
- **Left out** (`exclude.py`): every article with a sentence that an earlier test or practice of this kind held, every text of those, and every near copy. That is more than it must be, because most of those texts were only in a list that a program looked through. It found 40,455 such articles again. It stops if an earlier text can't be found, and the freeze takes only its own output, by hash and from the same corpus files. Two sentences are near copies if they are the same after lower case, without digits and punctuation, or if the three-word runs that both have are at least nine tenths of all that either has. Among the new sentences the first of two near copies stays.
- Sentences with a mark that Slack could take for a type mark or a link, such as `*`, `_` or `|`, are left out and counted, because the third reader gets its items there.
- **600 at random**, from about 1,300 if the slice is like practice (184 from 58,000 articles, and about a tenth of the articles left out). One draw, and nothing is put back. Who gets in, and the list of what is left out, are fixed by hash before the draw.
- **The answer is *inconclusive* without scoring** if fewer than 450 are usable, or fewer than 60 of them are right, or fewer than 60 are false. In practice 14% were right and 17% false, so about 80 and 100 are expected.
- The result holds for statements made this way, where the unit always differs, in sentences whose amounts `amounts.pl` can find. It says nothing of all Wikipedia or of what people search for.

## The questions

Log loss, with intervals from 10,000 redraws of articles. Both are primary, so each gets a 97.5% interval. *Helps* if it lies above 0, *hurts* if below, otherwise *inconclusive*.

1. **CONVERTING: `converted` over `model`.**
2. **WHOSE: `both` over `cheap`.** This is what Prolog's answer adds to these cheap signals. That answer also picks which size is meant, so it isn't a clean test of whose size alone.

For description: `cheap` over `converted` and over `sums`; "more" against "less" among those that the readers can decide; sentences with one amount and with several; each size and each rule; without *unknown*; what `amounts.pl` says alone; and the share of the others shown, both at the cutoff fixed in practice and when each arm keeps 80%, 90% and 95% of the right ones in the test.

## Practice so far

One reader, Claude, who also wrote the rules. **It confirms nothing.**

- **Set 1:** 201 usable statements from used sentences. The rules were mended after reading its misses.
- **Set 2:** 176 usable statements from another sentence of each of the same articles, judged before looking at any answer. **With the rules as they then stood**, `amounts.pl` was right on 25, wrong on 1 and had no answer for 25 of the 51 that can be told, and it answered 1 of the 125 that can't. Only then were the rules mended again.

`python practice.py` gives all numbers, and [run/practice.txt](run/practice.txt) has them. The first look is the one that counts: rules and weights from set 1, tried on set 2, before any rule was mended on it.

| | Log loss | Others shown with 90% of the right ones |
|---|---|---|
| `model` | 0.364 | 83% |
| `converted` | 0.221 | 23% |
| `sums` | 0.254 | 36% |
| `cheap` | 0.215 | 32% |
| `both` | 0.194 | 32% |

- **CONVERTING:** +0.142, standard error 0.031. With 600 statements it should be near 0.017, so a gain like this would show clearly.
- **WHOSE:** +0.021, standard error 0.012. With 600 statements it should be near 0.007 to 0.010, so a gain like this could still come out *inconclusive*.
- With the rules as they are now, WHOSE gives +0.041 on set 2 and +0.043 in folds over both sets. That is **resubstitution**: the rules were mended on those sentences, so it isn't an unbiased estimate.
- "More" from "less": in another unit than the sentence, the model got 25 of 51 on set 2, no better than a coin. In the sentence's own unit it got 49.
- Only 19 of the 176 were right ones, so the shares are rough.
- **Seven labels were changed afterwards.** Kimi's practice answers showed that the codebook didn't say what to do with a part and the whole, and that the first labels had gone both ways. The codebook now has a rule for it, and the seven labels that broke it became *unknown*. Before that, CONVERTING was +0.152 and WHOSE +0.017.

The weights for the test come from both sets (`run/trained.json`).

## What it can't show

- Nothing about a search list.
- Only amounts that `amounts.pl` can read. About 1 sentence in 70 has one.
- spaCy makes the noun phrases, and Prolog uses its links. Poor ones can be answered *broken* and are left out.
- No person checks the readers unless John wants to.

## Steps

1. **Done:** the code follows this plan, and there was a second practice. The rules are as they will be.
2. **dot clears the scripts.** Then John is asked for the test itself.
3. **If he says yes:** draw, score and pack the 600, then lock code, inputs, scores, packets, models and versions by hash, in one commit. dot clears that before anybody reads. The freeze asks the arms and Prolog again with nothing but the sentence and the statement, so nothing of the draw can have reached them.
4. **The readers** ([READING.md](READING.md)): A is Claude and B is Gemini, in fresh sessions on John's PC that hold only their packet. Where they differ, C settles it, without their answers. C is of another family, because last time a second Claude sided with the first in 45 of 54 cases. John suggested Kimi, which he can ask in Slack. What it was given can't be shown there as it can for A and B, and its reply comes from John's own account. The result will say so. In a practice thread of 12 items it answered in the asked form.
5. **Settling:** what A and B agree on stands. Otherwise C's answer stands if it is the same as one of theirs. If all three differ, the statement is unsettled. *Broken* and unsettled ones are left out of both questions alike. All counts and the agreement are reported, and both questions again with the unsettled ones all counted as right and all as not. Those two are only scenarios.
   **How much hangs on C** is shown too, before anything else: both questions with A alone, with B alone and only where A and B agree, and the mean with every disagreement settled at worst and at best. If these don't say the same as the primary answer, the result says that it depends on a reader whose session nobody could check. The primary rule stays as it is.
6. It is scored once, and a repeat must give the same. No rule, weight or label changes after the freeze.
