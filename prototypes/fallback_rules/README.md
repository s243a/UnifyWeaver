# Fallback rules: learning from where one rule fails

The [sentence structure test](../sentence_structure_test) used one fixed rule. John's point: with Cyc's "a million rules" in mind, one rule will fail on real sentences, so the useful thing is to see where and why, and in Prolog a failed rule can fall back to the next one. An answer can also be a matter of degree, and how good it is depends on the other candidates.

**This is learning, not a test.** The rules were written after reading the 95 mistakes on the 40 searches, so their counts there flatter them. The 12 practice searches had been used before, to build the one rule. Both sets are exploratory, and neither confirms anything. 36 of the 40 searches and 11 of the 12 have a sentence with the search's words.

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
2. **Answering.** `match`; `partial`, with what is missing (`who_is(he)`, `other_kind(teams)`, `other_side_not_stated`, `only_planned`); `mismatch`, when the relation is the other way round or denied; `unknown`. Every answer names its rule or its reason.

These are kinds of evidence for ranking, not proved facts. No sign of *not* or *will* doesn't make a sentence a fact, both directions of a relation can be true, and a name on the other side is taken on trust (`name_on_trust`, 25 of 41 matches).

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
| Partial | | 16 / 30 | | 8 / 19 |
| Unknown | 55 / 131 | 47 / 129 | 19 / 67 | 12 / 53 |
| Mismatch | 14 / 21 | 2 / 9 | 1 / 7 | 0 / 4 |

- **Most good sentences still get no answer.** Of the 69, 10 now match, 10 are partial, 47 are unknown and 2 are still a mismatch.
- **The gain in matches mostly stayed behind.** 75% of matches are right where the rules were written, and 6 of 12 on the practice searches, which the rules were not written from. The one rule and its word lists were built on those practice searches, which helps it there.
- **The order of the answers did carry over**: match, partial, unknown, mismatch.

## Default rules

`defaults.pl` holds John's idea from Cyc: when a sentence says that cars are sold and not by whom, assume an automaker. The answer stays `partial`, with `assumed(automaker)` as its reason. A named seller beats the default, and so does *used*. Dealers and former owners are why it stays an assumption. The two examples there change reasons only, not the counts above.

Taking every unnamed other side as the kind asked for would be too generous: of the 45 judged sentences where only that was missing, 14 were right, by labels that ask for somebody to be named.

## Strengths and shares

`shares.py` gives each answer a strength, how often it was right on the 40 searches, and a softmax inside each search turns strengths into shares, over the sentences with the search's words and not all 50 candidates. The only strengths are four numbers, so sentences with the same answer tie. They are fractions of selected, judged sentences, not calibrated probabilities.

- **Keep both numbers.** Shares always add up to one, so a search with nothing good still has a biggest share. The strength shows that. The rules found a match in 21 of 36 searches and 6 of 11 practice searches; in the others the honest output is that nothing matched.
- **The softmax changes no order.** What follows measures the four strengths, not the softmax.

- A right sentence scores above a wrong one of the same search 65% of the time on the 40, against 58% for the one rule and 56% for cosine. On the practice searches: 65%, 59% and 52%, from 5 searches that have both kinds. Resampling whole searches, the gain over the one rule includes zero in both, so it could be nothing. The pairs are not independent.
- Sentences labelled *can't tell* never get a match on the 40 searches, and 14 of 19 are *unknown*. Their share is below that of the wrong ones there (0.68 against 0.90 of an even split), and between right and wrong on the practice searches (1.14, with 1.52 and 0.93).

## When every rule fails: attention as a pointer (`run/suggestions.txt`)

John's idea: let attention suggest a pair of words, and let Prolog check it. For each action word, `suggest.py` takes the five content words with the strongest attention (BERT base, layer 5, mean over heads, fixed before looking) and, to compare with, the five nearest. Prolog keeps a suggestion when the name's place in the sentence allows the role, nothing denies the action, and the other side is suggested too and is a name or the kind asked for.

Right / wrong among the judged sentences that no rule answered:

| | 40 searches | 12 practice searches |
|---|---|---|
| All of them | 47 / 129 (27% right) | 12 / 53 (18%) |
| Attention | 14 / 53 (21%) | 6 / 19 (24%) |
| Attention, checked | 6 / 15 (29%) | 2 / 4 (33%) |
| Nearest words | 24 / 76 (24%) | 3 / 30 (9%) |
| Nearest words, checked | 8 / 20 (29%) | 1 / 9 (10%) |

**It did not help here.** On the 40 searches a suggested sentence is no more likely to be right than any other, and the numbers on the practice searches are too small to say otherwise. Within a search, the right sentence has the stronger attention link in 0.36 and 0.35 of pairs, below a coin toss.

A likely reason, not tested: attention shows that two words belong together, not who does what. "Marina Picasso To Auction Two Picasso Masterpieces" links the right words and is wrong. In the good sentences left over, the name is often far from the action, or the action has another wording that a link inside the sentence can't recognise. Only one layer and one way of scoring were tried.

## Limits

- **Each role is filled on its own**, by the first rule that can, so an answer may join roles that no single reading supports. A later rule can't yet correct an earlier wrong one.
- **One reading per sentence.** The demo accepts only sentences with a single parse.
- A next version should keep every alternative with its parse, its words and the rule that made it, and let the conflicts show.

## Run it

```bash
swipl -q -g demo -t halt grammar_demo.pl
python -m pytest test_fallback_rules.py
export BERT_DIR=...      # see ../attention_links
S=../sentence_structure_test
python from_spacy.py $S/words_test.json CAND_DIR JUDGE_KEY.json LABELS.jsonl OUT.jsonl
python shares.py run/searches_40.jsonl run/practice_12.jsonl
python suggestions.py run/searches_40.jsonl
```

The candidate sentences are RELEVER text and are not stored here; `../sentence_structure_test` rebuilds them.
