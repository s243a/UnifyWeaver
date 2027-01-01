# Amounts and units: a look, not a test

A search for "rivers longer than 300 km" should find "the river is 250 miles long". `amounts.pl` reads the amounts of a sentence,
turns them into metres, square metres, kilograms or metres a second, and compares. Its stored facts are the units and the words for what is measured.
Saying nothing is `unknown` and never `no`.

**Practice only.** 220 statements were drawn from sentences that earlier practice had already used, in a unit that the sentence doesn't
use. One reader (Claude, who also wrote the rules) judged them, and the rules were mended after looking at the misses. 17 were
dropped as unclear. Of the other 203, 33 follow from their sentence, 34 are false and 136 can't be told. So these numbers are only a
guide to what is worth testing. [PLAN.md](PLAN.md) has the plan for a test, which waits for John.

| On the 67 that can be told | |
|---|---|
| The model alone tells "more" from "less", in another unit than the sentence | 51 |
| The same model, after the statement is converted to the unit of the nearest amount | 65 |
| `amounts.pl` alone | 35 right, 0 wrong, 32 without an answer |

On the 136 that can't be told, `amounts.pl` still answered 5. How well each way sorts right statements from the others is in the plan.

What it suggests: converting the unit does most of the work, and a table of units is enough for that. What the rules for whose
amount it is add is unclear. About 1 Wikipedia sentence in 70 gives a size, weight or speed with its unit (797 of 58,000).

`statements.py` draws the statements, `read.py` runs the rules, and [CODEBOOK.md](CODEBOOK.md) is what the readers would be told. The sentences are not in this folder.
