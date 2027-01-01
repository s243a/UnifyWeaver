# Plan: can Prolog tell how long something lasted?

**Status:** a plan and its practice. No new sentence has been drawn, read, scored or judged for it.

## Why

John suggests filtering on what Prolog can work out, with little stored. The practice in [#4750](https://github.com/s243a/UnifyWeaver/pull/4750) found that searches that only name a period don't need it: comparing plain years does the work. How long something lasted needs a subtraction, and somebody has to know which two dates start and end *this* event. Made-up example:

> Ann taught in Paris from 1982 to 1992 and was mayor from 1995 to 1999.

| Statement | Plain years (1982 to 1999) | Right answer |
|---|---|---|
| Ann was mayor for more than 7 years. | yes | no |
| Ann taught in Paris for more than 7 years. | yes | yes |
| Ann was mayor for less than 8 years. | no | yes |

**The question:** working out the lengths and taking the nearest one needs no grammar beyond reading dates. Does Prolog's reading of *whose* length it is add to that?

## What is judged

One statement a sentence, one sentence an article (`statements.py`). The event is a clause of the sentence without its time, drawn among all clauses with a subject and a past form, whether or not a length belongs to it. The number of years is drawn near any length in the sentence, clearly above or below it: at least a quarter and at least one year away. Neither draw looks at what Prolog ties together. Readers follow [CODEBOOK.md](CODEBOOK.md). *Right* means yes. *No* and *unknown* are both "not supported" for a filter, and are also reported apart.

Only how long events lasted. Ages come later, since a birthday leaves a year open. Spans right after the name of whoever the sentence is about, like "Lee (1878–1913)", are lives. Prolog drops them for every arm.

## The arms

Logistic fits with a ridge of 1 (`arms.py`), trained on practice and frozen before the test.

| Arm | Sees |
|---|---|
| `model` | RoBERTa large (MNLI), untrained here, on the statement, on its opposite, and on the clause alone |
| `apart` | the model, and the largest year less the smallest |
| `cheap` | `apart`, and **every length that Prolog can work out from the sentence**, without whose it is: do they all fit, does the nearest one to the verb fit, and the nearest one when a comma, "and" and the like count as five words, both also fading with the distance |
| `both` | `cheap`, and Prolog's answer |
| `tree`, `logic` | the same two, and the nearest length along spaCy's links |

Lengths are bounds, the same for all arms: "from 1995 to 1999" is more than 3 and less than 5 years, "for over ten years" is 10 or more, "for ten years" is 9 to 11. Two years that the sentence doesn't join as a start and an end give no length.

**Prolog's rules** (`lengths.pl`), in order: a length on the verb; on a noun of the verb; in brackets after a noun, if the verb is one that lasts; inside what somebody or something was ("a truck produced from 1953 to 1973"); in front of joined verbs. If lengths of one rule disagree, the answer is unknown.

## The sentences

- Articles 58,000 to 481,417 of `../missing_rules/sample.py`, one sentence each, which no earlier work drew. Texts of earlier tests and practice are left out by hash. About 5,000 should give a statement.
- **500 at random.** With fewer than 400 usable ones the answer is *inconclusive*.
- **Up to 100 more** whose lengths disagree about the statement. They are rare: 13 of 741 in practice. This is known before anybody judges, and doesn't depend on Prolog's answer.

## The questions

Log loss, with 95% intervals from 10,000 redraws of articles.

1. **FIRST, the one primary question, on the 500: `both` over `cheap`.** *Helps* if the interval lies above 0, *hurts* if below, otherwise *inconclusive*.
2. SECOND, planned, not corrected: `logic` over `tree`, on the 500.
3. THIRD, planned, not corrected: `both` over `model`, on the 500.
4. For description: the other group; `cheap` over `apart`; sentences with one length and with several; where the event has its own length and where it has none; each rule against the readers; without *unknown*; and the share of the others shown when each arm keeps at least 80%, 90% and 95% of the right ones, and at the cutoff from practice.

## Practice

Sentences that earlier work drew, 741 statements, 480 of them judged. The rules were changed after reading the mistakes of set 1. Set 2 changed nothing, so it is the fairer one. Numbers are in `run/practice.txt`.

| Set 2, 215 statements | Log loss | Others shown with 90% of the right ones |
|---|---|---|
| `model` | 0.581 | 57% |
| `apart` | 0.426 | 24% |
| `cheap` | 0.227 | 8% |
| `both` | 0.162 | 2% |

- **FIRST there: +0.064, standard error 0.018.** With 500 statements the standard error should be near 0.012.
- Working out the lengths gives most of the gain. Whose they are gives the rest.
- When Prolog said yes, 70 of 74 were right. When the nearest length said yes, 77 of 103 were. Prolog had no answer for 21 of the 161 that the readers could decide.
- Before set 1 changed the rules, FIRST on set 2 was +0.022, standard error 0.014. So the brackets and the lives mattered, and a new sample may show others like them.
- Set 1 had one reader. On set 2 two readers agreed on 232 of 240. Broken ones and those that they differed on are left out here. In the test a third reader settles those.

## What it can't show

- Nothing about a search list. Every statement is about an event that the sentence mentions, and only the length can be wrong.
- Only sentences that give a length in a form that Prolog can read. That is about 1 in 40 of the sentences, and a length in another form is missing for every arm.
- spaCy makes the clause, and Prolog uses its links. A sentence that it misreads can give a poor statement. Readers can answer *broken*.
- Claude writes the rules and judges the sentences, and the same kind of model may share its mistakes. **The readers aren't blind to the project:** their context holds the project's notes, which name this question. They don't see any arm's answer, and are told to go by the codebook alone. No person checks them unless John wants to.

## Steps

1. dot reviews this plan and the practice code. 2. John says whether to run it.
3. The draw and the scoring scripts are written, after the ones of [`../date_filter`](../date_filter), and rehearsed on made-up answers. Then the sentences are drawn and scored by the model, and code, inputs, scores and packets are frozen by hash. dot looks at the freeze before anybody reads.
4. Two readers judge every statement, and a third gets the ones they differ on, without their answers. The votes are committed once.
5. It is scored once, and a repeat must give the same. No rule, weight or label changes afterwards.
