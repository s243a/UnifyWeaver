# Amounts and units

A search for "rivers longer than 300 km" should find "the river is 250 miles long". `amounts.pl` reads the amounts of a sentence,
turns them into metres, square metres, kilograms or metres a second, and compares. Its stored facts are the units and the words for what is measured.
Saying nothing is `unknown` and never `no`.

**Tested once, without an answer: too few statements could be used.** The plan asked for 450 of the 600, and 416 were left. So nothing was
compared, by its own rule, and nobody has seen how any of the ways did on these sentences. This run stays *inconclusive without scoring*, whatever is done later.

| 600 new statements, as the readers judged them | |
|---|---|
| Right | 85 |
| False | 96 |
| Left open by the sentence | 235 |
| Broken, left out | 181 |
| Unsettled, left out | 3 |

- **Why so many are broken:** the drawing takes any noun near an amount for the thing, so it also makes statements like "Attention is more than 8 feet tall". In practice one reader (Claude, who also wrote the rules) judged, and called only 13 of 390 statements *broken*, all in the second set. The codebook has *broken* for a thing that can't have such a size, and the readers used it for 30%. So the practice made us expect too few of them.
- **The readers:** Claude and Gemini agreed on 525 of 600. Of the other 75, Kimi sided with Claude on 54 and with Gemini on 18.
- **Kimi's session can't be checked.** John gave it a fixed prompt and the thread, and it answered from his Slack account. By its own words to him it read nothing but the thread. It called itself Kimi K3.1 there, and Kimi K3.2 Flash in the practice thread, so the practice was with another version.
- **One note was corrected:** the PC's first note about the log of Gemini's first packet didn't have the sentence that the check asks for. With John's yes that sentence was put in. The only difference that was allowed in the log is the missing U+FEFF, which the audit counted. Both notes, the raw log and the answer are kept.
- **One change after the freeze**, before anybody looked at an answer, is in [../amounts_mended](../amounts_mended/README.md). The whole printout is `run/result.txt`.

**From practice**, and only a guide to what is worth testing. One reader judged statements in a unit that the sentence doesn't use. The second
set is from sentences that the rules had not met. [PLAN.md](PLAN.md) has the test.

| On the statements that can be told | Set 1 | Set 2 |
|---|---|---|
| The model alone tells "more" from "less", in another unit than the sentence | 51 of 65 | 25 of 51 |
| The same model, after the statement is converted to the unit of the nearest amount | 64 of 65 | 49 of 51 |
| `amounts.pl` alone, before its rules were mended on that set | | 25 right, 1 wrong, 25 without an answer |
| `amounts.pl` alone, now (not a fair look, since it was mended on both sets) | 38 right, 0 wrong, 27 without an answer | 33 right, 0 wrong, 18 without an answer |

What it suggests: converting the unit does most of the work, and a table of units is enough for that. The rules for whose
amount it is may add a little: +0.021 in log loss on sentences they had not met, with a standard error of 0.012. The test was to check that, and it is still open. About 1 Wikipedia sentence in 70 gives a size, weight or speed with its unit.

| File | |
|---|---|
| `amounts.pl`, `read.py` | the rules, and spaCy's links for them |
| `statements.py` | draws a statement, and converts one |
| `arms.py`, `practice.py` | what is compared, and the practice numbers from `run/practice.jsonl`, which has no sentences |
| `exclude.py`, `gather.py`, `score_model.py` | which sentences are left out, the one draw, and the language model's scores |
| [CODEBOOK.md](CODEBOOK.md), [READING.md](READING.md), `packets.py`, `reading.py` | what the readers are told, and how they are run |
| `result.py` | the freeze, the votes and the one count |

The sentences are not in this folder.
