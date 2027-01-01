# Amounts and units

A search for "rivers longer than 300 km" should find "the river is 250 miles long". `amounts.pl` reads the amounts of a sentence,
turns them into metres, square metres, kilograms or metres a second, and compares. Its stored facts are the units and the words for what is measured.
Saying nothing is `unknown` and never `no`.

**Practice only so far.** Statements were drawn from Wikipedia sentences, in a unit that the sentence doesn't use. One reader (Claude, who
also wrote the rules) judged them. The second set is from sentences that the rules had not met. These numbers are only a guide to what is
worth testing. [PLAN.md](PLAN.md) has the test, which waits for John.

| On the statements that can be told | Set 1 | Set 2 |
|---|---|---|
| The model alone tells "more" from "less", in another unit than the sentence | 52 of 67 | 27 of 56 |
| The same model, after the statement is converted to the unit of the nearest amount | 66 of 67 | 54 of 56 |
| `amounts.pl` alone, before its rules were mended on that set | | 25 right, 1 wrong, 30 without an answer |
| `amounts.pl` alone, now (not a fair look, since it was mended on both sets) | 38 right, 0 wrong, 29 without an answer | 33 right, 0 wrong, 23 without an answer |

What it suggests: converting the unit does most of the work, and a table of units is enough for that. The rules for whose
amount it is may add a little: +0.017 in log loss on sentences they had not met, with a standard error of 0.012. That is what the test would check. About 1 Wikipedia sentence in 70 gives a size, weight or speed with its unit.

| File | |
|---|---|
| `amounts.pl`, `read.py` | the rules, and spaCy's links for them |
| `statements.py` | draws a statement, and converts one |
| `arms.py`, `practice.py` | what is compared, and the practice numbers from `run/practice.jsonl`, which has no sentences |
| `exclude.py`, `gather.py`, `score_model.py` | which sentences are left out, the one draw, and the language model's scores |
| [CODEBOOK.md](CODEBOOK.md), [READING.md](READING.md), `packets.py`, `reading.py` | what the readers are told, and how they are run |
| `result.py` | the freeze, the votes and the one count |

The sentences are not in this folder.
