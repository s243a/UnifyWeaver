# Plan: does reasoning about dates make a better filter?

**Status:** a plan. Only sentences that earlier work had used have been read. No new sentence has been drawn, read, scored or judged.

## Why

[`G2_SEARCH_TESTS_SUMMARY.md`](../../docs/proposals/G2_SEARCH_TESTS_SUMMARY.md) found no general gain from Prolog as a filter. John suggests filtering on what Prolog understands. A list of fast cars needs a large database, and a rule about speed only moves the storage to the speeds. A date in the sentence needs no storage at all: Prolog compares two periods. When the sentence has the fact it is used, and a stored fact would only be needed when it has none, or to check the sentence. This test is about the sentence's own dates only.

**The risk to test for:** comparing years is easy without a grammar. So the main question is not whether dates help, but whether Prolog's reading of *which date belongs to which event* adds anything to plain arithmetic on the years.

## What is judged

One statement a sentence, one sentence an article (`statements.py`): a clause of the sentence without its time, and a period near one of the sentence's years.

> Lee studied law in Rome and was mayor from 1969 to 1974. → *Lee was mayor before 1966.*

The verb is drawn at random among clauses with a subject and a past form, **whether or not a date belongs to it**, and the period from any year in the sentence. Neither looks at what `times.pl` can read. The clause does come from spaCy, which `times.pl` also uses, so a sentence that spaCy misreads can give a poor statement. Readers can answer *broken*, and those are counted and left out.

Readers follow [CODEBOOK.md](CODEBOOK.md): yes, no, unknown or broken, from the sentence alone. *Right* means yes. No and unknown are both "not supported".

## The arms

Each is a logistic fit with a ridge of 1 (`arms.py`), trained on the 336 practice statements and then frozen.

| Arm | Sees |
|---|---|
| `model` | RoBERTa large (MNLI), untrained here, on the statement, on "It was not *when* that *clause*", and on the clause alone |
| `cheap` | and: do all years of the sentence fit the period, none, or some; does the year nearest to the verb fit |
| `both` | and Prolog's answer: yes, no or unknown, with one weight for the rules that link a date to the verb directly and one for the rest |
| `prolog` | the model and Prolog, without the cheap signs. For description |

No answer from Prolog is *unknown* and counts neither for nor against by itself. It has its own weight.

**Prolog's rules** (`times.pl`), in order: a date phrase on the verb; *as of*; "ten years later", counted from the verb before; a phrase on a noun of the verb; a year in the name of an event; a date in front of joined verbs; the life dates after a name; and last, if every date of the sentence gives the same answer, that answer.

## The sentences

- From articles after the first 18,000 of `../missing_rules/sample.py`, which earlier work used. No text of an earlier test (`../search_lists/run/seen_texts.json`) or of practice.
- **600 whose years disagree** (some fit the period and some don't) and **300 others**, drawn at random from about 40,000 articles. In practice 9% were of the first kind, so numbers for "the natural mix" are weighed back to the shares found.
- If fewer than 600 are found, all are used. No second draw.

## The questions

Log loss, 95% intervals from 10,000 redraws of sentences, one a time per article.

1. **FIRST, the one primary question. On the sentences whose years disagree: `both` over `cheap`.** Does Prolog's reading help beyond arithmetic on the years? *Helps* if the interval lies above 0, *hurts* if below, otherwise *inconclusive*.
2. **SECOND, planned, not corrected. Natural mix: `cheap` over `model`.** Does plain date arithmetic help the model?
3. **THIRD, planned, not corrected. Natural mix: `both` over `model`.** What does all of it give?

As a filter, for description: at one cutoff per arm, fixed in practice to keep 90% of the right ones, how many right and wrong statements are shown; and wrong ones shown when each arm keeps the same 80%, 90% and 95% of the right ones. Also: how often Prolog has no answer, how often each rule is right, *no* and *unknown* apart, and FIRST with unknown left out.

## Practice, which flatters Prolog

336 used statements. The rules were changed after reading Prolog's mistakes on these very sentences.

| `practice.py` | Log loss, years disagree | Log loss, natural mix |
|---|---|---|
| `model` | 0.544 | 0.423 |
| `cheap` | 0.521 | 0.205 |
| `both` | 0.337 | 0.148 |

- FIRST was +0.184 there (standard error 0.047, 98 statements). With 600 the standard error should be near 0.02, so a third of that gain would still show.
- Two readers agreed on 168 of 170. Both are Claude.
- Prolog answered 308 of the 336. Of those that readers called yes or no, 274 of 281 were right. Of the 27 that readers called unknown, Prolog gave an answer for 16, nearly all by the last rule.

## What it can't show

- Nothing about a search list. Every statement here is about an event that the sentence mentions, and only the time can be wrong. A gain would say that a date filter is worth trying on searches that name a period.
- Only sentences with a year. In 6,000 used sentences 1,744 held one, and 1,083 of those gave a statement.
- One language model, not trained for this. A stronger one may need no help.
- Claude writes the rules and judges the sentences. No person checks them unless John wants to.

## Steps

1. dot reviews this plan and the code. 2. John says whether to run it. 3. `result.py` is written and rehearsed on made-up answers, the sentences are drawn, and all inputs, weights, cutoffs and answers of the arms are frozen by hash. 4. Two blind readers judge every statement and a third settles the differences. They see only the sentence, the event and the period. 5. Scored once. No rule, weight or label changes afterwards.
