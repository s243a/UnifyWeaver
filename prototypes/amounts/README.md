# Amounts and units: a look, not a test

A search for "rivers longer than 300 km" should find "the river is 250 miles long". `amounts.pl` reads the amounts of a sentence,
turns them into metres, square metres, kilograms or metres a second, and compares. Its stored facts are the units and the words for what is measured.
Saying nothing is `unknown` and never `no`.

**Practice only.** 233 statements were drawn from sentences that earlier practice had already used, in a unit that the sentence doesn't
use. One reader (Claude, who also wrote the rules) judged them, and the rules were mended after looking at the misses. 19 were
dropped as unclear. Of the other 214, 33 follow from their sentence, 35 are false and 146 can't be told. So these numbers are only a
guide to what is worth testing.

| On the 68 that can be told | |
|---|---|
| The model alone tells "more" from "less", in another unit than the sentence | 51 of 68 |
| The same model, after the statement is converted to the sentence's unit | 65 of 67 |
| `amounts.pl` alone | 35 right, 0 wrong, 33 without an answer |

| Keeping 90% of the right statements (five folds, 20 times) | Others let through | Log loss |
|---|---|---|
| Model alone | 65% | 0.366 |
| Arithmetic on any amount of the sentence, no model | 37% | 0.313 |
| Model, statement in the sentence's unit | 18% | 0.252 |
| The same, with the arithmetic | 24% | 0.246 |
| The same, with the rules for whose amount it is | 20% | 0.213 |

On the 146 that can't be told, `amounts.pl` still answered 5.

What it suggests: converting the unit does most of the work, and a table of units is enough for that. What the rules for whose
amount it is add is unclear. About 1 Wikipedia sentence in 70 gives a size, weight or speed with its unit (797 of 58,000).

`statements.py` draws the statements, `read.py` runs the rules. The sentences are not in this folder.
