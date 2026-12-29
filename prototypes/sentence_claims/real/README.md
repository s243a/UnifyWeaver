# The claims rules on real sentences

**Scored once, on Dec 28, 2026. As a whole it fails: the frozen rules stay careful on real sentences, but they miss too many answers.** They gave 3 wrong yes or no answers on the harder sentences, against 84 for events. But they found only 27 of the 84 yes and no answers there, against 46.

The question was whether the result on [short made-up pairs](../README.md) holds on news, interviews, articles and textbooks. The plan, with the pass marks, is in [`PLAN.md`](PLAN.md).

## Result

420 short statements about 140 real sentences, 408 counted. *Scope* is 80 sentences where the picked verb is reported, wanted, negated or conditional. *Ordinary* is 60 others.

| Mark | Scope | Ordinary |
|---|---|---|
| Safer than events: wrong yes or no | **3 against 84**, pass | (4 against 12) |
| Reliable: its yes and no that are right, 90% needed | 27 of 30, 90% (74 to 100), **just passes** | 70 of 74, 95% (87 to 100), pass |
| Not just silent: right yes and no found, 90% of events needed | 27 against 46, 59% (40 to 80), **fail** | 70 against 84, 83% (71 to 93), **fail** |

| Right out of | Always open | Words | Roles | Events | Claims | Trained model |
|---|---|---|---|---|---|---|
| Scope (229) | 145 | 63 | 76 | 110 | **169** | 97 |
| Ordinary (179) | 35 | 132 | 110 | 108 | 102 | **142** |
| Says yes or no, wrongly, scope | 0 | 126 | 107 | 84 | **3** | 132 |
| Says yes or no, wrongly, ordinary | 0 | 30 | 19 | 12 | **4** | 37 |

- **On the scope sample claims has the most right**, 59 more than events (34 to 85). Most of that is knowing when a sentence doesn't settle something: 142 of 145.
- **On ordinary sentences the word rule and the trained model do better.** Claims is right on 102, words on 132.
- **How the answers were settled doesn't change the verdict.** With only the unanimous answers, Gemini's alone, John's context reading or his first answers, the same marks pass and fail. One thing moves: without the 17 statements that repeat their sentence, the scope sample's reliability is 25 of 28, which is 89% and a fail.

The full counts are in [`run/result.txt`](run/result.txt).

## Why it misses

It said `open` on 130 questions that had a yes or no. A script sorted them after the run by where the comparison stopped ([`misses.tsv`](misses.tsv)). That describes them, and one miss can have more than one cause.

| Misses | Where it stopped | Example, made up |
|---|---|---|
| 43 | **The same person or thing is named at a different length.** The names have to match word for word | "Former members of the club, including two singers, helped him" doesn't settle "Former members of the club helped him" |
| 38 | It takes the event as only mentioned. Some are outer words that aren't in the table, some are parses that go wrong | "That is what keeps the shop open" |
| 14 | The inner clause was left out or shortened | "They said that it rained and that it was cold" against "They said that it rained" |
| 13 | A denied event with extra words around it, against the plain one | "The gate did not rust, like the old one" against "The gate did not rust" |
| 12 | A detail is worded or attached differently | "on display in the hall" against "on display" |
| 10 | The event wasn't found, or a joining word like *when* was in the way | |

**The marks are not the largest problem.** On the 43 with names and the 12 with details, events misses the answer too, because it compares names the same way. The made-up pairs reused short names, so they couldn't show this. The marks do cost something: events got 35 of the 130 right, mostly where claims takes the event as only mentioned.

Of the 7 wrong answers, 6 are on questions the sentence leaves open. The other says yes where the answer is no.

## Next

Nothing was repaired. A first repair would be to let a shorter name match a longer one when it has the same main noun, and to leave the marks alone. It needs new sentences, since these have now been read.

John's notes while answering point at three more: keep a rule ("for many goods, if ... then ...") as a rule instead of a fact, mark whose reasoning a claim belongs to, and make context an optional set of rules on top of the strict ones.

## How far to trust it

- The sentences are real. The statements were written by a Claude session, and most answers come from two Claude sessions and Gemini, who agreed on 381 of 420. John settled 27 of the other 39, and 12 are left out, 11 of them in scope.
- Counting the strict reading was decided after John's first 18 answers and before the run. It could have favoured the claims rules. His context answers give the same verdict.
- It covers edited text, one event at a time, with statements that reuse the sentence's words. Not chat, fiction or paraphrases.
