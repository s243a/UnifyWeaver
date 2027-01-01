# Plan: can Prolog tell how long something lasted?

**Status:** dot cleared building it, and John said yes to one run. No new sentence has been drawn, read, scored or judged yet.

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

One statement a sentence, one sentence an article (`statements.py`). The event is a clause of the sentence without its time, drawn among all clauses with a subject and a past form, whether or not a length belongs to it. The number of years is a quarter or more, and a year or more, away from a length drawn from the sentence, and at least half a year clear of the bounds of **every** length in it. A length without an end, such as "over ten years", has one bound only, so a number above it can be drawn and the answer is then *unknown*. Neither draw looks at what Prolog ties together. Readers follow [CODEBOOK.md](CODEBOOK.md). *Right* means yes. *No* and *unknown* are both "not supported" for a filter, and are also reported apart.

- **Only how long events lasted.** Ages come later, since a birthday leaves a year open. A bracket such as "Lee (1878–1913)" is left out for every arm only when it is clearly a life: right after the name of a person who is a subject, and 15 to 110 years long. Every other bracket stays a length for every arm. The language model still sees the whole sentence. The number left out is reported; in practice 185 in 5,256 sentences.
- **A span in which something happened isn't how long it lasted.** "She won five titles from 1990 to 2000" is *unknown*.

## The arms

Logistic fits with a ridge of 1 (`arms.py`), trained on practice and frozen before the test.

| Arm | Sees |
|---|---|
| `model` | RoBERTa large (MNLI), untrained here, on the statement, on its opposite, and on the clause alone |
| `apart` | the model, and the largest year less the smallest |
| `cheap` | `apart`, and **every length that Prolog can work out from the sentence**, without whose it is: do they all fit; does the nearest one to the verb fit, by words and when a comma, "and" and the like count as five, both also fading with the distance; the nearest one between the same commas and "and"s as the verb, whether there is none, and how far it is; how many lengths and how many clauses the sentence has |
| `both` | `cheap`, and Prolog's answer |
| `tree`, `logic` | the same two, and the nearest length along spaCy's links |

Lengths are bounds in days of the calendar, the same for all arms, and a year is always 365.2425 days. So they are no exact anniversaries. A bare year may begin on its first day and end on its last, so "from 1995 to 1999" is between 3 and 5 years. "Over ten years" leaves ten out, "at least ten" and "no less than ten" keep it in. "Under ten" leaves it out at the other end, "at most ten", "up to ten" and "no more than ten" keep it in, and none of these says how short it was. By convention "nearly" is at least four fifths, "about" a fifth either way, and a bare number a tenth. Two years that the sentence doesn't join as a start and an end give no length. A season or a school year is a name.

**Prolog's rules** (`lengths.pl`), in order: a length on the verb; on a noun of the verb; in brackets after a noun, if the verb is one that lasts; inside what somebody or something was ("a truck produced from 1953 to 1973"); in front of joined verbs. If lengths of one rule disagree, the answer is unknown.

## The sentences

- Articles 58,000 to 481,417 of `../missing_rules/sample.py`, one sentence each, which no earlier work drew. Texts of earlier tests and practice are left out by hash. `gather.py` counts how many are left after each step: articles, new texts, those that may give a length, those that do, with a clause, with a clear number, and those whose lengths disagree. Nothing is put back. In practice 953 of about 60,000 articles gave a statement.
- **600 at random.** With fewer than 450 usable ones the answer is *inconclusive*. The result is about statements made this way, and not about all of Wikipedia or what people search for.
- **Up to 100 more** whose lengths disagree about the statement, as many as this one draw has. They are rare, 12 of 953 in practice. No second draw. The group for description is all of these, those among the 600 too.

## The questions

Log loss, with 95% intervals from 10,000 redraws of articles.

1. **FIRST, the one primary question, on the 600: `both` over `cheap`.** *Helps* if the interval lies above 0, *hurts* if below, otherwise *inconclusive*.
2. SECOND, planned, not corrected: `logic` over `tree`, on the 600.
3. THIRD, planned, not corrected: `both` over `model`, on the 600.
4. For description: the other group; `cheap` over `apart`; sentences with one length and with several, with one clause and with several; each rule against the readers; without *unknown*; and the share of the others shown when each arm keeps at least 80%, 90% and 95% of the right ones, and at the cutoff from practice.

## Practice

Sentences that earlier work drew: 953 statements, and 460 judged ones. **All of this is development and confirms nothing.** dot's review of the first version found lengths that got lost, lengths that weren't those of a calendar, and a rival that was too weak. So everything was drawn, scored and read again. Numbers are in `run/practice.txt`.

| Weights from set 1, tried on the 225 of set 2 | Log loss | Others shown with 90% of the right ones |
|---|---|---|
| `model` | 0.588 | 63% |
| `apart` | 0.472 | 32% |
| `cheap` | 0.289 | 16% |
| `both` | 0.233 | 7% |

- **FIRST there: +0.055, standard error 0.022.** SECOND: +0.036, standard error 0.019. With 600 statements the standard error should be near 0.014.
- Working out the lengths gives most of the gain. Whose they are gives the rest.
- When Prolog said yes, 71 of 80 were right. When the nearest length said yes, 80 of 123 were. Prolog had no answer for 16 of the 152 that the readers could decide.
- The rules were changed after reading the mistakes of set 1. One change, "who was bishop from 2000 to 2009", was taken back: set 1 gave it 2 right and 1 wrong, and I had also seen that FIRST on set 2 was only +0.041 without it. So set 2 isn't untouched.
- Set 1 had one reader. On set 2 two readers agreed on 231 of 240. Broken ones and those that they differed on are left out here. In the test a third reader settles those.

## What it can't show

- Nothing about a search list. Every statement is about an event that the sentence mentions, and only the length can be wrong.
- Only sentences that give a length in a form that Prolog can read, about 1 in 40. A length in another form is missing for every arm.
- spaCy makes the clause, and Prolog uses its links. A sentence that it misreads can give a poor statement. Readers can answer *broken*.
- No person checks the readers unless John wants to. Two readers of one family that agree are consistent, which isn't the same as right.

## Steps

1. `gather.py` draws the sentences and the statements, `../date_filter/score_model.py` scores them, and `packets.py` writes the packets.
2. `result.py freeze` checks all of it against a second draw and locks code, inputs, scores, packets, models and versions by hash, in one commit. **dot looks at the freeze before anybody reads.**
3. **The readers are fresh sessions that hold only their packet:** the codebook, the items and how to answer. No project notes, no tools, no predictions and no word on what is hoped for. Sessions started inside this project get its notes, so they can't be used; practice was read by such sessions. [READING.md](READING.md) says how: A is Claude, B is Gemini, and C, a new Claude, settles what they differ on, without their answers. Every try is written down before it is sent, and every reply has a receipt of its session. The votes and the receipts are committed once, together.
4. It is scored once, and a repeat must give the same. No rule, weight or label changes afterwards.

**dot clears these scripts before any sentence is drawn.** `test_result.py` rehearses all steps in a copy, with made-up sentences and replies.

After the practice was read, two things changed, and no practice number did: "at most", "up to" and "no more than" are upper limits, and "no less than" is a lower one, as dot asked; and the codebook no longer tells readers to leave items out, because a reply must be whole.
