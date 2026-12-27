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

1. **Filling roles.** `clause`, then `two_objects`, `is_a`, `noun_action`, `helper_verb`, `name_inside`, `place_of_action`, and five for actions that are nouns ([noun_rules](../noun_rules/README.md)). The results below were made before those five. Prolog backtracks through every word that a rule offers and then through the later rules, so a phrase that doesn't fit the search is passed over and does not block the next one (John's fallback within a sentence).
2. **Answering.** `match`; `partial`, with what is missing (`who_is(he)`, `other_kind(teams)`, `other_side_not_stated`, `only_planned`); `mismatch`, when the relation is the other way round or denied; `unknown`. Every answer names its rule or its reason.

These are kinds of evidence for ranking, not proved facts. No sign of *not* or *will* doesn't make a sentence a fact, both directions of a relation can be true, and a name on the other side is taken on trust (`name_on_trust`, 29 of 46 matches).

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
| Match | 26 / 26 | 33 / 12 | 6 / 8 | 6 / 6 |
| Partial | | 15 / 30 | | 8 / 19 |
| Unknown | 55 / 131 | 45 / 127 | 19 / 67 | 12 / 53 |
| Mismatch | 14 / 21 | 2 / 9 | 1 / 7 | 0 / 4 |

- **Most good sentences still get no answer.** Of the 69, 11 now match, 11 are partial, 45 are unknown and 2 are still a mismatch.
- **The gain in matches mostly stayed behind.** 73% of matches are right where the rules were written, and 6 of 12 on the practice searches, which the rules were not written from. The one rule and its word lists were built on those practice searches, which helps it there.
- **The order of the answers did carry over**: match, partial, unknown, mismatch.

## Prepositions with typed arguments

John's idea: *across* has an action on its left and a place on its right. `takes(Word, Left, Right, Role)` in `rules.pl` says so for each preposition, and the type on the right settles the role: *in Brazil* is a place and *in 2010* a time. *In* tries place first and time last, because time has *during* as a word of its own. Types come from spaCy's names. A common noun (*across the region*) has no type here, so it is let through; word senses could type it.

This proposes readings and does not settle them. A preposition can also belong to a noun: *sold cars to a dealer in Australia* doesn't say where the sale was.

The left side gives a second reading. In *sold cars under its own marque in Australia* the parser hangs *in Australia* on *marque*, but the word also takes an action, so `place_of_action` offers *sold … in Australia*. On the 40 searches that changed three sentences, two right and one wrong, and none on the practice searches.

## Pronouns (`run/pronouns.txt`, `run/fresh_pronouns.txt`)

John's ideas, in order: when a subject is a pronoun, look at the subject of the sentence before; then let the type choose. `pronouns.pl` holds the rules. They were written against 60 pronouns that Claude had labelled for an earlier look, then frozen (`d0078ef84`) and run on 39 fresh ones, labelled by Claude before any method was run on them (`fresh_pronouns.json`).

| Right / wrong / no answer | 60 seen | 39 fresh |
|---|---|---|
| Subject of the sentence before, whatever it is | 16 / 27 / 17 | 14 / 19 / 6 |
| Subject, then object, then further back, if it fits | 26 / 8 / 26 | 20 / 13 / 6 |
| The type chooses, position breaks ties | 35 / 13 / 12 | 21 / 17 / 1 |
| BERT head 5-4 (from Clark et al.) | 35 / 25 / 0 | 21 / 18 / 0 |
| **BERT head 10-2** | 52 / 8 / 0 | **36 / 3 / 0** |
| Hide the pronoun, BERT picks the noun (`pronoun_fill.py`) | 33 / 27 / 0 | 20 / 19 / 0 |
| Nearest noun | 12 / 48 / 0 | 9 / 30 / 0 |

- **Head 10-2 held up.** It was the best of 144 on the first 60, so that score proved nothing. On the fresh ones it was right 36 times of 39.
- **Type first did not hold up** as well as it looked. It helps with *he* and *she*. But 28 of the 39 fresh pronouns are *it* or *its*, and nearly every noun in a paragraph is a thing, a place or an organisation.
- **Rule and head 5-4 agreeing** on the same noun was right 21 of 22 times on the seen and 8 of 9 on the fresh, for the type rule.
- One of 40 labels was dropped before any rule ran (*resident activities ... their*: the noun is a modifier, which no method offers), and one spelling was added (*dc-10s*).
- The labels are Claude's and the paragraphs are all Wikipedia. The rules aren't joined to the search answers yet.

### Attention and type together (`pronoun_both.py`)

John: combine the two. Attention (head 10-2) picks the noun and the type checks it.

| Right | 60 seen | 39 fresh |
|---|---|---|
| Attention alone | 52 | 36 |
| The type may overrule it always | 49 | 33 |
| The type may overrule it when no noun gets half of the attention | 53 | 36 |

- **The type was wrong more often than attention.** It rejected attention's pick 13 times, and attention was right in 12 of them: spaCy called *Winsor* a place and *Eron* a company. The one real catch was *he* for *Austria*, where the skier was next.
- So John asked to let the pronoun correct the type, and to learn when the link is strong enough.

### When attention may overrule the type (`name_types.pl`, `type_gate.py`)

*He* pointing at *Winsor* says that Winsor is a person. For names whose type spoke against the pronoun, Claude read the sentence without seeing the attention and marked whether the link was right (`run/type_conflicts.jsonl`). 82 conflicts from 700 new paragraphs fitted a gate with one input, and 98 from 750 others tested it.

`trust = sigmoid(4.42 + 1.49 * logit(attention))`, where attention is the pronoun's share of ALL of head 10-2's attention that lands on the name.

| On the 98 test conflicts | Right |
|---|---|
| Always believe the type | 24 |
| Always believe attention | 74 |
| The gate | **91** |

- **Trust is honest:** at 0.95 or more the link was right 46 of 46 times, from 0.5 to 0.95 it was 25 of 29, and below 0.5 it was 3 of 23.
- **5% of the attention is break-even** and 27% gives a trust of 0.95.
- **The measure matters.** Attention on nouns alone, scaled to 100%, was the first try and is poor: a right link beat a wrong one in 57% of pairs, against 97% for the share of all attention. In *In October 2009, he was appointed* the month is the only noun, so it got 100% of that and 0.4% of the whole.
- **What it still gets wrong:** ships that are called *she*, and people who are only named outside the text.
- The two numbers can start a trainable gate (John). More inputs could be added, such as how sure the parser's type is.

## Kinds of common nouns (`word_types.py`, `context_types.py`)

- **The word itself often says it** (John). WordNet files each meaning under person, place, time, group or thing. Of 1,777 common nouns in those paragraphs, 55% have one kind only, 15% have one for over 90% of uses, 26% are mixed and 4% aren't in WordNet.
- **For the mixed ones the sentence can say it** (John: *Star went to the store* is a person). BERT hides the word and its guesses vote on the kind. All 7 made-up examples in `context_types.py` come out right. They were also used to settle the method: starting from WordNet's use counts instead of level got three wrong, because it counts *chair* as a person 2% of the time.

## Default rules

`defaults.pl` holds John's idea from Cyc: when a sentence says that cars are sold and not by whom, assume an automaker. The answer stays `partial`, with `assumed(automaker)` as its reason. A named seller beats the default, and so does *used*. Dealers and former owners are why it stays an assumption. The two examples there change reasons only, not the counts above.

Taking every unnamed other side as the kind asked for would be too generous: of the 45 judged sentences where only that was missing, 14 were right, by labels that ask for somebody to be named.

## Strengths and shares

`shares.py` gives each answer a strength, how often it was right on the 40 searches, and a softmax inside each search turns strengths into shares, over the sentences with the search's words and not all 50 candidates. The only strengths are four numbers, so sentences with the same answer tie. They are fractions of selected, judged sentences, not calibrated probabilities.

- **Keep both numbers.** Shares always add up to one, so a search with nothing good still has a biggest share. The strength shows that. The rules found a match in 24 of 36 searches and 6 of 11 practice searches; in the others the honest output is that nothing matched.
- **The softmax changes no order.** What follows measures the four strengths, not the softmax.

- A right sentence scores above a wrong one of the same search 66% of the time on the 40, against 58% for the one rule and 56% for cosine. On the practice searches: 65%, 59% and 52%, from 5 searches that have both kinds. Resampling whole searches, the gain over the one rule includes zero in both, so it could be nothing. The pairs are not independent.
- Sentences labelled *can't tell* never get a match on the 40 searches, and 14 of 19 are *unknown*. Their share is below that of the wrong ones there (0.68 against 0.89 of an even split), and between right and wrong on the practice searches (1.14, with 1.51 and 0.93).

## When every rule fails: attention as a pointer (`run/suggestions.txt`)

John's idea: let attention suggest a pair of words, and let Prolog check it. For each action word, `suggest.py` takes the five content words with the strongest attention (BERT base, layer 5, mean over heads, fixed before looking) and, to compare with, the five nearest. Prolog keeps a suggestion when the name's place in the sentence allows the role, nothing denies the action, and the other side is suggested too and is a name or the kind asked for.

Right / wrong among the judged sentences that no rule answered:

| | 40 searches | 12 practice searches |
|---|---|---|
| All of them | 45 / 127 (26% right) | 12 / 53 (18%) |
| Attention | 14 / 52 (21%) | 6 / 19 (24%) |
| Attention, checked | 6 / 15 (29%) | 2 / 4 (33%) |
| Nearest words | 24 / 74 (24%) | 3 / 30 (9%) |
| Nearest words, checked | 8 / 20 (29%) | 1 / 9 (10%) |

**It did not help here.** On the 40 searches a suggested sentence is no more likely to be right than any other, and the numbers on the practice searches are too small to say otherwise. Within a search, the right sentence has the stronger attention link in 0.36 and 0.35 of pairs, below a coin toss.

A likely reason, not tested: attention shows that two words belong together, not who does what. "Marina Picasso To Auction Two Picasso Masterpieces" links the right words and is wrong. In the good sentences left over, the name is often far from the action, or the action has another wording that a link inside the sentence can't recognise. Only one layer and one way of scoring were tried.

## A model that reads the search and the sentence together (`run/qa.txt`)

`qa.py` asks each search as a question (`questions.json`, written from the searches alone) of each sentence. The model is BERT large trained on SQuAD 1.1 by its publishers, and nothing was trained or tuned here. It points at the words that answer, with a raw score. It never says that there is no answer.

How often a right sentence scores above a wrong one of the same search, over all such pairs:

| | 40 searches (576 pairs, 21 searches) | 12 practice searches (210 pairs, 5 searches) |
|---|---|---|
| Cosine | 0.56 | 0.52 |
| Rules | 0.64 | 0.65 |
| The model | 0.76 | 0.63 |
| Rules and model | 0.79 | 0.71 |

On the 40, each search is scored with strengths and weights fitted without it. On the practice searches they come from the 40. `run/qa.txt` also counts every search equally.

- **The model beats cosine on the 40 searches:** +0.20 (+0.07 to +0.31 when whole searches are resampled), and the rules by +0.12 (+0.01 to +0.20). On the practice searches nothing is settled.
- **The rules add little to the model:** +0.03 by pairs, and +0.02 (−0.02 to +0.05) when every search counts the same.
- **Where no rule answers** it reaches 0.72 on the 40 searches. On the 4 practice searches with such pairs it reaches 0.57, and cosine does better there (0.76).
- It points at *Kevin Durant* in "Apparel companies also sponsor professional athletes such as Kevin Durant who receives $30 million per year from Nike".
- **Checking its answer with Prolog didn't help** as written: 24 right and 63 wrong pass the check, 28% against 26% for all. The check only asks for a name or the right kind. It does not compare roles, because in these sentences no rule filled them.
- **Its mistakes are the ones roles are for.** For countries importing gas from Qatar, it gives its highest score to "with the exception of Qatar, Persian Gulf countries are short of natural gas".
- The raw score orders sentences. It is not a confidence.
- These are the sentences with the search's words, mostly labelled by Claude readers, and exploratory. A fair confirmation would need new searches, about 50 with both right and wrong sentences (dot's estimate, for a gain of 0.15), with questions, candidates and measures fixed first and blind labels.

## Our own reader in place of spaCy (`from_reader.py`, `run/reader.txt`)

[The one model](../one_model) reads joined clauses and picks subjects with BERT's attention. Here its actions and nouns are written in the form of spaCy's links, so the same rules answer from either. Fixed rules add what the model doesn't say: which words belong to a noun, which nouns "and" joins ("or" joins none), and what a preposition goes with. Where that could be the verb or the noun before it, both links are written, and the rules try both. A word that rests on such a link, or on what a pronoun stands for, can help a match but can't make a mismatch.

Both sets had been looked at before, so this is for learning. `rules.pl` was written from spaCy's mistakes on the 40 searches, which favours spaCy there. What joins the model to the rules was corrected while looking at the results. The table compares two whole ways of feeding the rules and not only two parsers: spaCy also says which names are places, people or dates, and ours knows only years and months but offers more than one link for a preposition. 36 of the 40 searches and 11 of the 12 have a sentence with the search's words.

| Right / wrong | spaCy, 40 searches | Our reader, 40 | spaCy, 12 practice | Our reader, 12 |
|---|---|---|---|---|
| Match | 33 / 12 | 25 / 14 | 6 / 6 | 7 / 9 |
| Partial | 15 / 30 | 11 / 35 | 8 / 19 | 6 / 13 |
| Unknown | 45 / 127 | 55 / 117 | 12 / 53 | 13 / 56 |
| Mismatch | 2 / 9 | 4 / 12 | 0 / 4 | 0 / 4 |

- **One rule changed since (Dec 27).** A word that is part of the searched name no longer counts as the one acting: "invaded the Gaza Strip" isn't Gaza acting. With spaCy, one right match on the 40 searches is now partial, so 32 / 12 and 16 / 30. Our reader's answers are the same. The saved runs are from before.
- **What came next:** a model that judges other wordings, tested on 100 new searches, in [`../other_wordings`](../other_wordings).
- **It isn't better.** Of the 45 good sentences that spaCy left unknown, our reader leaves 42 unknown and calls 3 a mismatch.
- **Other wordings, and the search's word used elsewhere in the sentence, account for most of these 42.** By the causes that one agent gave them earlier, 21 say it in another wording ("They were the first high school athletes to sign an NIL deal with Nike"), 9 name the search's word elsewhere, 5 are headlines, 2 lack the other side or have a pronoun there, and 5 are slips in a parse or in the code. That is a look back at the misses. It doesn't show how many a fix would win.
- **Where both readers say match,** 23 of 31 judged sentences are right. Where only spaCy does, 10 of 14 are. Where only ours does, 2 of 8 are.
- **It found a gap in our own rules.** "Germany exports cars" was not read, because a name counted as neither one nor many and so fitted no present-tense verb. That is fixed in `../clause_rules/clauses.pl`, with two smaller ones: "most of the coal" and "80% of the coffee" as subjects, and "$259M" as an object. On new Wikipedia texts (2,000 drawn, 1,418 of them sentences, 3,246 actions by spaCy) the actions read the same as spaCy went from 64.0% to 66.5% (`../clause_rules/run/test_names.txt`).
- **With the text before each sentence,** a pronoun stands for the noun that the model links it to, if that noun's share is above a half. The share is a softmax, not a checked probability. That made 1 more right match and 4 more wrong ones. These labels can't settle whether it helps, because they judge each sentence alone: "Over the years, it has trained officers from Kenya ..." is labelled wrong without knowing that "it" is a military academy.

`up/3` and `clause_head/3` in `rules.pl` are now tabled and have no cuts, because a word can have two heads. All 351 and 152 answers from spaCy, with their reasons, are the same as before.

## Limits

- **Each role is filled on its own**, so an answer may join roles that no single reading supports. Trying every candidate makes that easier: it added two right matches and two wrong ones on the 40 searches, and nothing on the practice searches.
- **One reading per sentence.** The demo accepts only sentences with a single parse.
- A next version should keep every alternative with its parse, its words and the rule that made it, and let the conflicts show.

## Run it

```bash
swipl -q -g demo -t halt grammar_demo.pl
python -m pytest test_fallback_rules.py test_from_reader.py
export BERT_DIR=...      # see ../attention_links
export WNDB=...          # WordNet 3.0, the dict files
python pronoun_look.py RELEVER_DIR ATTENTION_PICKS [LABELS]
python pronoun_fill.py RELEVER_DIR [LABELS]
python context_types.py
python pronoun_both.py RELEVER_DIR [LABELS]
python name_types.py PARAGRAPHS.json
python type_gate.py run/type_conflicts.jsonl
S=../sentence_structure_test
python from_spacy.py $S/words_test.json CAND_DIR JUDGE_KEY.json LABELS.jsonl OUT.jsonl run/qa_40.jsonl
python from_reader.py $S/words_test.json CAND_DIR JUDGE_KEY.json LABELS.jsonl run/reader_40.jsonl [CONTEXT.json]
python shares.py run/searches_40.jsonl run/practice_12.jsonl
python suggestions.py run/searches_40.jsonl
QA_DIR=... python qa.py $S/words_test.json CAND_DIR run/qa_40.jsonl
python qa_look.py run/searches_40.jsonl run/qa_40.jsonl run/practice_12.jsonl run/qa_12.jsonl
```

The candidate sentences are RELEVER text and are not stored here; `../sentence_structure_test` rebuilds them.
