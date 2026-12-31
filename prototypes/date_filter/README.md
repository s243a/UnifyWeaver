# Dates as a filter

Prolog reads when something happened and compares periods, with nothing stored. A prototype, opt-in, not wired into anything.

**Tested once, on 600 new Wikipedia sentences: Prolog's reading of times helps where the dates in a sentence disagree. On the everyday mix, plain date comparing does nearly all of the work.** [PLAN.md](PLAN.md) is the plan as it was frozen, and `run/result.txt` has all numbers. The test is spent: don't score it again or fit a rule to it.

## Result

Is a statement like *Lee was mayor before 1966* supported by its sentence? The arms are a language model alone, `cheap` (the model and the same periods that Prolog gets, without its rules) and `both` (with Prolog's answer).

| | Model | `cheap` | `both` |
|---|---|---|---|
| **Dates disagree** (393 statements): log loss | 0.611 | 0.459 | **0.368** |
| others shown, at about 90% of the right ones | 71% | 38% | **27%** |
| **Everyday mix** (593, weighed): log loss | 0.488 | 0.204 | 0.190 |
| others shown, at about 90% of the right ones | 53% | 6.5% | 6.9% |

*Right* means that the readers said yes. *Others* are statements that the sentence doesn't support: no and unknown together.

- **FIRST, the one primary question, helps:** `both` over `cheap` where dates disagree, log loss lower by 0.091 (0.050 to 0.132). The second practice set gave 0.069 before its mistakes were used to change rules. That was the guess beforehand, not a separate confirmation.
- **SECOND, planned but not corrected for asking more than one question, helps:** Prolog's rules over spaCy's links alone, by 0.052 (0.014 to 0.090).
- **THIRD and FOURTH, planned and not corrected either, help:** on the everyday mix, plain date comparing over the model by 0.284 (0.209 to 0.357), and all of it by 0.298 (0.225 to 0.367). `both` over `cheap` there was not a planned question. The difference is small, and at about 90% of the right ones (90.2% and 90.9%) Prolog brought no further reduction. About 1 in 12 of these sentences has dates that disagree.
- FIRST measures the whole bundle: which date belongs to which event, how long things lasted, relative dates and life dates. An arm with only the rules that link a date to the verb was 0.068 better than `cheap`. It was fitted apart, so that isn't a share of the 0.091.
- **Prolog alone:** it answered 384 of the 593, and 360 of those (94%) agree with the readers. It had no answer for the rest, mostly because no date belongs to the verb by its rules.

**Where it was wrong (24):** 9 are lists with several dates, like "in 1974 and 1977" or "in 2019 at A and in 2021 at B", where one date is missed or put on the wrong part. 2 took another number for a year, like the 1500 meters. The others are mixed: things that last after they begin, "until" on the wrong verb, and events that spaCy misread. Nothing was changed after reading these.

## What to keep in mind

- All readers are Claude. A and B agreed on 390 of 400 and 196 of 200; a third settled the other 10 and 4. That shows that readers of one family are consistent, not that the answers are right.
- 7 statements were broken, all where dates disagree, and are left out.
- `statements.py` skips verbs with a direct "not" and with some modals. So the plan's example with "didn't return" shows how a denial would be judged, but such verbs weren't drawn.
- Every statement is about an event that the sentence mentions. This doesn't show a gain on a search list. It says that a date filter is worth trying on searches that name a period.
- One language model, not trained for this.

The draw: 40,000 articles, 11,822 sentences with a year, 616 found whose years disagree and 6,803 others. Frozen in `64d5e3a4`, votes in `02a7e519`, scored after that, and the repeat gave the same text.

## Files

| File | What it is |
|---|---|
| `times.pl` | Dates, date phrases, which verb they belong to, and yes, no or unknown |
| `read.py` | Hands spaCy's links to Prolog |
| `statements.py` | One statement about a time for each sentence, and the signs without Prolog's rules |
| `arms.py`, `practice.py` | The arms, and the practice numbers (`run/practice.txt`) |
| `source.py`, `gather.py`, `packets.py`, `score_model.py` | Draw new sentences, make the readers' packets, and get the model's scores |
| `result.py`, `test_result.py` | Freeze, collect, score once, and repeat; and a rehearsal of all that |
| `CODEBOOK.md` | What the readers are told |
| `frozen.json`, `run/items.jsonl` | What was frozen before anybody read: hashes, signs and scores, no text |
| `run/votes.json`, `run/attested.json`, `run/result.txt` | The readers' answers, how they were made, and the one score |
| `run/practice.jsonl`, `run/practice.txt` | 561 used statements: hashes, signs and readers' answers, no text |
| `run/second_untouched.txt` | The second practice set before any rule was changed for it |
| `run/source.json` | The corpus files by hash, and the slice of articles |
| `run/earlier_texts.json` | Hashes of the texts of `../search_lists`, to leave them out |

```bash
pip install spacy==3.8.21 numpy && python3 -m spacy download en_core_web_md   # and SWI-Prolog
python3 -m pytest -q && python3 practice.py
```
