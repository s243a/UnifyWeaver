# Fallback rules: learning from where one rule fails

The [sentence structure test](../sentence_structure_test) used one fixed rule. John's point: with Cyc's "a million rules" in mind, one rule will fail on real sentences, so the useful thing is to see where and why, and in Prolog a failed rule can fall back to the next one. An answer can also be a matter of degree, and how good it is depends on the other candidates.

**This is learning, not a test.** The rules were written after reading the 95 mistakes on the 40 searches, so their counts there flatter them.

## Why the one rule failed

Sorted by hand, by one agent, one main cause each (`run/causes.jsonl`). Labels are mostly from Claude readers.

| 69 good sentences missed or pushed down | | 26 wrong sentences matched | |
|---|---|---|---|
| Said in another wording ("holds sponsorship agreements with") | 30 | The wrong kind of thing (teams, not athletes) | 15 |
| The name is elsewhere in the sentence | 15 | Nobody is named ("the firm") | 8 |
| The other side is missing or a pronoun | 8 | Only planned, a headline, a gap in the code | 1 each |
| A gap in the code (a date read as a place) | 6 | | |
| spaCy's link is wrong | 5 | | |
| A headline, not a sentence | 5 | | |

## The rules

`rules.pl` has two parts that meet at `role(Sentence, Event, Role, Word)`, the facts that [`src/unifyweaver/grammar`](../../src/unifyweaver/grammar) writes.

1. **Filling roles.** `clause`, then `two_objects`, `is_a`, `noun_action`, `helper_verb`, `name_inside`. A later rule only fills a role that the earlier ones left empty.
2. **Answering.** `match`; `partial`, with what is missing (`who_is(he)`, `other_kind(teams)`, `other_side_not_stated`); `mismatch`, only when the relation is the other way round or did not happen; `unknown`. Every answer names its rule or its reason.

Part 2 does not know which parser made the facts. `grammar_demo.pl` runs it on the bounded grammar:

```
The dog was chased by the cat.          match  [bounded_grammar]
The dog chased the cat.                 mismatch  other_way_round(agent)
The giant chased the dog.               partial  other_kind(giant)
The dog was chased.                     not_read  unsupported(agentless_passive)
```

## What happened (`run/result.txt`)

Right / wrong among the sentences that were labelled:

| | One rule, 40 searches | Fallback, 40 searches | One rule, 12 practice | Fallback, 12 practice |
|---|---|---|---|---|
| Match | 26 / 26 | 30 / 10 | 6 / 8 | 6 / 6 |
| Partial | | 16 / 26 | | 8 / 19 |
| Unknown | 55 / 131 | 47 / 129 | 19 / 67 | 12 / 53 |
| Mismatch | 14 / 21 | 2 / 13 | 1 / 7 | 0 / 4 |

- **Most good sentences still get no answer.** Of the 69, 10 now match, 10 are partial, 47 are unknown and 2 are still a mismatch.
- **The gain in matches mostly stayed behind.** 75% of matches are right where the rules were written, and 6 of 12 on the practice searches, which the rules were not written from. The one rule and its word lists were built on those practice searches, which helps it there.
- **The order of the answers did carry over**: match, partial, unknown, mismatch.

## Strengths and shares

`shares.py` gives each answer a strength, how often it was right on the 40 searches, and a softmax inside each search turns strengths into shares. The only strengths are four numbers, so sentences with the same answer tie.

- A right sentence scores above a wrong one of the same search 66% of the time on the 40, against 58% for the one rule and 56% for cosine. On the practice searches: 65%, 59% and 52%, from 5 searches that have both kinds. Resampling whole searches, the gain over the one rule runs from about −0.02 to +0.18 and −0.03 to +0.15, so it could be nothing.
- Sentences labelled *can't tell* never get a match on the 40 searches, and 14 of 19 are *unknown*. Their share is below that of the wrong ones there (0.69 against 0.89 of an even split), and between right and wrong on the practice searches (1.14, with 1.53 and 0.94).

## Run it

```bash
swipl -q -g demo -t halt grammar_demo.pl
python -m pytest test_fallback_rules.py
S=../sentence_structure_test
python from_spacy.py $S/words_test.json CAND_DIR JUDGE_KEY.json LABELS.jsonl OUT.jsonl
python shares.py run/searches_40.jsonl run/practice_12.jsonl
```

The candidate sentences are RELEVER text and are not stored here; `../sentence_structure_test` rebuilds them.
