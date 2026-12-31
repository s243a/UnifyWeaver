# Direction, kind and related words on the search list

Does sentence structure put a search list in a better order? A language model scores 20 sentences for a search such as "countries that X sheltered". Prolog can add who did it to whom, whether the other party is of the right kind, and other action words that mean the same. Prototype, opt-in, not wired into anything. [PLAN.md](PLAN.md) was written before any new sentence was judged.

## The answer

**No gain in the order was shown.** Tested once, on 330 new pairs of searches with 118 actions that no list test had used, 6,600 sentences. 164 of the 660 searches have a right sentence.

| | Average precision, where 1 is perfect | A right sentence on top | Log loss, over all statements |
|---|---|---|---|
| The model alone (`model`) | 0.726 | 62.8% | 0.0819 |
| and Prolog's direction and the kind (`checks`) | 0.735 | 64.6% | 0.0794 |
| and related words (`whole`) | 0.726 | 61.6% | 0.0777 |

1. **FIRST, the one main question: inconclusive.** `whole` over `model` is -0.0004 (-0.0378 to +0.0360). The best guess is no gain at all. The interval is too wide to rule out a useful one of 0.02, or a loss of the same size.
2. **SECOND, planned, not corrected: inconclusive.** The two checks alone over the model are +0.0087 (-0.0048 to +0.0246). That is the size that the used lists gave (+0.009), and too small for this test to settle.
3. **THIRD, planned, not corrected: it helps.** Over all 13,131 statements, also those of searches with nothing right, `whole` lowers the log loss by 0.0042 (0.0017 to 0.0068). Log loss also rewards being less sure. A measure that doesn't, how often a right statement is above a wrong one, goes from 91.5% to 92.3%. No interval was planned for that.

At the cutoffs from practice, `model` shows 2,146 wrong statements with 263 of the 317 right ones (83.0%), and `whole` 1,743 with 259 (81.7%).

## What it means

- **The gain with related words on the used lists didn't carry over.** It was +0.032 there, on lists that some of the frames and rules were written from. The plan warned of that. After two tests with a gain or a hint of one ([../related_words](../related_words), [../fuller_frames](../fuller_frames)), this is the second in which it isn't seen, after [../more_frames](../more_frames).
- **The signs look more promising here for filtering than for ordering.** All together they lower the planned, secondary log loss and let fewer wrong statements through at the practice cutoffs, at the price of 4 right ones. That isn't a general advantage: at a stricter cutoff, with 60% of the right ones shown, they let more wrong ones through. The earlier tests, [../direction_check](../direction_check) and [../kind_check](../kind_check), asked about one statement at a time and also found a gain.
- **Prolog reads the searched word itself in few of the right statements:** in 40 of the 317, in the direction that they state. Over all candidate sentences, right or not, it reads it in 173 of 6,600.

## Where it went wrong

Counted after the score by `after/look.py`, so this describes and proves nothing.

- 47 searches got a better order, 38 a worse one, and 79 stayed the same.
- **In 26 of the 38 worse ones, a wrong sentence with some closeness of a related word overtook a right one with none.** In one of the 26 Prolog did read the searched word in the right one, which has no closeness by design. For example, a sentence about a company that *sold* a business passed the right one about a company that *terminated* orders. The same happened the other way round, to the good, in 30 of the 47 better ones.
- **A guess at the reason, not shown:** a bonus for a loosely related word acts as if silence were evidence against the other sentence. An error is different from not parsing, and here not parsing may cost a place. All weights differ between the two arms, so the count doesn't single out this cause.
- **The closer the related word, the more often the statement is right:** 40 of 85 at 4 or more (47%), 35 of 277 at 3 to 4 (13%), and 71 of 2,156 below 3 (3%). So the lower steps still hold many of the right ones. On all used lists the step from 3 to 4 was right in 20%.
- When each arm shows 80% of the right statements, `whole` shows 1,625 wrong ones and `model` 1,797. At 60% `whole` shows more, 613 against 557.

One thing to try is a threshold, so that a related word counts only when it is close enough. These counts don't show that it would work. That needs new sentences, because these labels are now used up.

## Its limits

- **Only pairs that look promising to the model:** of 636 pairs drawn (160 actions, 200 names), the 330 (118 actions, 156 names) in which the model likes some sentence best, with a best score of 3.362 or more. It says nothing about the others, or about searching Wikipedia at large.
- **Fewer searches than hoped have a right sentence,** 164 and not about 300. The used lists had suggested more, and so the test is less sharp than planned.
- The 6,600 places hold 5,903 different sentences. Allowing for a shared action and a shared name together, FIRST is -0.0004 (-0.0396 to +0.0388).
- `whole` holds direction, kind and related words together, so it doesn't say what grammar alone is worth.
- The rules and actions were written, and the sentences judged, by Claude, and no person has checked them. The two readers agreed on 98.9% (kappa 0.89), and a third read the other 91. All 21 readers said that they wrote every line by hand (`run/attested.json`).
- Five older sets of sentences have no frozen hashes. They are left out of the new lists like the others, but nothing shows that their texts are still the same.
- The test is used up. A changed rule, weight or threshold needs new sentences.

## Files

| File | What it does |
|---|---|
| `seek.py` | the new pairs, their sentences, the model's scores, and which pairs are kept |
| `list_earlier.py` | the sentences of every earlier test, so that none comes back |
| `list_read.py` | what Prolog reads, by the unchanged scripts of ../more_frames |
| `list_arms.py` | the signs, the weights and the practice on the used lists |
| `list_readers.py`, `HOW.md` | the packets for the readers, what they were told, and their votes |
| `list_result.py` | the freeze, the locks and the one score |
| `run/result.txt` | the result as it was printed |
| `after/look.py`, `after/look.txt` | where it went wrong |

No Wikipedia sentence is in this folder. The readings hold single words of them, and `run/bare.json` short frames such as "A lost to B".
