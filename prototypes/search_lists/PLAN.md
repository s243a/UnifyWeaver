# Do direction, kind and related words put a search list in a better order?

Written before any sentence of the new lists was read by a person or a judge. Prototype, opt-in, not wired into anything.

[The last test](../kind_check/README.md) showed that two checks help a language model judge one statement: Prolog's direction, and whether the other party is of the right kind. John asked to try both on the search list itself. That was the first question of this work: does sentence structure improve a search list?

## What the used lists say

794 pairs of searches from the seven earlier list tests, 19,354 sentences, 505 searches with a right one, 277 actions. The labels are used up. Trained on some actions, tried on the others (`list_arms.py try`, seeds 1 and 2):

| | Average precision | Over the model |
|---|---|---|
| `model`: the model's score both ways round, and the cosine | 0.699 | |
| `checks`: and Prolog's direction, how well the party that it reads fits, and whether anything of the right kind stands in the sentence | 0.708 | +0.009 (-0.003 to +0.021) and +0.010 (-0.002 to +0.021) |
| `whole`: and related words, as in [../more_frames](../more_frames) | **0.731** | **+0.032 (0.014 to 0.050)** and +0.033 (0.015 to 0.050) |

- **The two checks alone do little for the order.** Prolog reads the searched word itself in few sentences of a list, because lists are full of other wordings.
- **With related words the order gets better here.** This flatters: the frames and their rules were written from some of these lists. On the last list, which no rule was written from, the gain is only about +0.012.
- No single earlier test was large enough to settle this. The last one gave +0.019 (-0.009 to +0.048) for a system like this one. So this test is larger and asks only that.
- Other forms that I tried here: related words split by how well the party fits, and the kind in two levels. They were within 0.004 of `whole`, and I kept the plainest.

## The arms

`list_arms.py`. One item is a sentence in one of the two searches of its pair. Each arm is a weighted sum of its signs. The weights come from a softmax over each used search, they start at the model's score alone, and they are pulled back to it. They are in `run/trained.json` and don't change after this. A second set of weights and a cutoff, from the same signs, give the chance that a statement is right, over all searches together.

Whether anything of the right kind stands in the sentence is asked of every sentence by the same function, in practice (yes in 54%) and in the new lists (50%). The older script wrote it down only where the searched word stands, which would have given the test another sign than the practice. I found that by comparing how often each sign is there, before any sentence was read, and the freeze now writes that comparison down.

Nothing in the older folders is changed. The rules, the frames and the scoring of their closeness are those of ../more_frames, and the kinds are those of ../other_party.

## The new lists

- **Actions:** the ones that ../topic_gates and ../kind_check wrote, without those that a list used before under any kind of party: 331. No weight, rule or frame was made with them, though sentences of them were judged for other questions. Those sentences are out, by id and by text.
- **Pairs:** 636, drawn by `seek.py` with a fixed seed from counts of names near the action words: 160 actions and 200 names. A name has at most 10,000 sentences, which leaves out the largest ones, such as the United States, India, China, Germany and the European Union, and stands in at most 5 pairs. The older draw allowed 35,000 and 2. This is only to save computing.
- **Sentences:** the 20 closest to either statement, by the same encoders as before.
- **Kept: 330 pairs,** a fixed number, the ones in which the language model likes some sentence best. On the used lists the same share of the pairs gives 0.91 searches with a right sentence for each pair, against 0.64 over all. The model never saw a label, and Prolog has no say in this. Lists where only Prolog would find something are missing. That doesn't make it a test in the model's favour: a high score can also be the model's mistake, which another sign can then repair. On the used lists the gain of `whole` is the same in the pairs that this rule keeps (+0.032) and in the others (+0.031 and +0.035, but with an interval of about ±0.04). That is a description and doesn't prove that the choice is neutral. So **the result is about pairs that look promising to the model**. It says nothing about the 306 others, or about searching Wikipedia at large. The report gives the score of the last kept pair, and the actions and names before and after.

## Judging

As before: two Claude readers, blind to each other, to Prolog and to every score, with the unchanged codebook of [../who_did_what](../who_did_what) and the frozen `HOW.md`. A third reads what they disagree on or can't tell. Per direction, two of three decide. Every sentence of a kept pair is read. Each reader ends with a line on whether every answer was written by hand (`run/attested.json`). The votes are committed before the score.

## What is counted, once

95% intervals from drawing whole actions again 10,000 times.

1. **FIRST, the one main question:** average precision of `whole` over `model`, in the searches with at least one sentence judged right. All arms order the same twenty sentences with weights fixed before, and share what is right. An unsure sentence counts as not right here and is left out of THIRD. *A gain* if the interval is above 0 and the mean is at least 0.02, *no useful gain* if its upper end is below 0.02, otherwise *inconclusive*. These are the words of the earlier list tests.
2. **SECOND, planned but not corrected:** the same for `checks` over `model`, which is what John asked for by name. The used lists say that this is likely to be too small to see. If it is inconclusive, a gain in FIRST doesn't make it one.
3. **THIRD, planned but not corrected:** over all statements, also those of searches with nothing right, is the log loss of `whole` lower than that of `model`? It helps when the interval is above 0. A caution, which I saw in a rehearsal with made-up answers: log loss also rewards an arm for being less sure of itself when few statements are right. So the report also says how often a right statement is above a wrong one, where that doesn't count.

With fewer than 100 searches with a right sentence, or 40 actions, everything is inconclusive.

**What it can show.** These are guesses from the used lists, not evidence. There the interval is about ±0.40 divided by the square root of the number of searches. With about 300 searches that have a right sentence it is ±0.023. A gain as large as on the used lists would then show in about three of four such tests, and one of 0.012 mostly wouldn't.

For description only: `whole` over `checks`, which is what related words add and not what the grammar alone is worth, the log loss of `checks`, FIRST drawn by name, with an interval that allows for both a shared action and a shared name, by kind of party and without the action that gains most, how many searches get better or worse, how often a right sentence is on top, and what a cutoff would show, also in searches with nothing right.

## Locks

`list_result.py freeze` draws and keeps the pairs again from the counts and the model's raw scores and must get the same, trains again and must get the same, and checks that every sentence, also of the pairs that are left out, has two finite scores and a cosine, and that every kept one has one reading and its frames. `list_earlier.py` compares the sentences of the earlier tests with the hashes that those tests froze, where they did, and no new sentence may share an id or a text with them. Five older sets have no frozen hashes: they are left out in the same way, but nothing shows that their texts are still the same. Then it pins the code, the readings, the scores, the weights, each text, the candidates and raw scores of all 636 pairs, the other folders, the packages and the models. It is committed before a reader starts. The votes are committed together with what the readers said about how they wrote them. It is scored once, and a repeat must give the same text.

## What it can't show

- Whether a person would agree. Claude writes the rules and the actions and judges the sentences, and no person checks them.
- How many right sentences the lists miss. They come from an encoder.
- How much the same sentences in several lists matter. The 6,600 places hold 5,903 different sentences, because pairs of the same name share some.
- What the grammar alone is worth. `whole` holds related words, kinds and direction together.

No Wikipedia sentence is in this folder. The readings hold single words of them, and `run/bare.json` short frames such as "A lost to B".
