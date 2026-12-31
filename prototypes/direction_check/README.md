# Prolog as a check on who did it to whom

A language model says that a sentence supports a statement. Can Prolog's grammar tell when the statement is turned round? Prototype, opt-in, not wired into anything. [PLAN.md](PLAN.md) was written before any new sentence was judged.

## The answer

**Yes, in this sample: new sentences that Prolog reads, with actions that earlier tests had used.** Tested once, on 3,009 sentences of 398 actions. Each gives two statements, "X beat at least one of the countries" and the reverse, so 6,018. The readers were unsure of 46, which are left out. Of the 5,972 scored, 473 are right and 468 are the wrong way round.

| | Reversed statements accepted | Right ones accepted | Log loss |
|---|---|---|---|
| The model, asked about one statement | 26.1% | 91.1% | 0.1916 |
| The model, comparing both ways | 12.0% | 92.4% | 0.1797 |
| and plain word order | 9.2% | 92.4% | 0.1755 |
| **and Prolog's direction** (`prolog`) | **6.0%** | 91.8% | 0.1739 |
| and both (`all`) | 5.8% | 91.8% | 0.1736 |
| `prolog`, and the kind of the other party | 6.0% | 92.0% | 0.1645 |

The cutoffs were fixed in practice, before the test. "Order" is who stands before the verb, turned round by "by" or "was".

1. **FIRST, the main question: it helps.** Prolog's direction over the model that compares both ways lowers the log loss by 0.0058 (0.0028 to 0.0088).
2. **SECOND: inconclusive.** Over the model with plain word order, the grammar lowers it by 0.0019 (-0.0001 to 0.0039). So much of what Prolog adds here, a one-line rule about word order adds too.
3. **THIRD, an estimate with no verdict:** reversed statements accepted fall by 6.0 points (3.6 to 8.6), and right ones by 0.6 (2.6 fewer to 1.4 more).

## What else it shows

For description only.

- **Asking the model both ways is the largest gain seen without any grammar,** 0.0119 (0.0078 to 0.0162), and it needs no Prolog.
- **Where the model goes wrong, Prolog mostly doesn't.** In 468 sentences exactly one way round is right. The model didn't score the right one higher in 23, and Prolog read only the right one in 18 of them, only the wrong one in 4, and both in 1.
- **Prolog alone is no better at direction than the model:** it read only the right one in 431 of the 468, only the wrong one in 23 and both in 14. The model got 445, word order 429. They help because they fail on different sentences.
- **The kind of the other party helps with another mistake.** Knowing that the other party is, say, no country lowers the log loss by a further 0.0094 (0.0052 to 0.0135). It doesn't lower the reversed ones further.
- FIRST is +0.0053 with each sentence weighed by how many it was drawn from, +0.0055 without the action that gains most, and +0.0051 (-0.0007 to 0.0107) in the actions that only the last test had judged.

## Its limits

- **Only sentences that Prolog reads,** 13,652 of the 58,510 found (23%). That is a share of the candidates that were harvested, not of Wikipedia. For the rest nothing was tested.
- **Known actions.** Each of the 398 has sentences in practice. No sign knows a word, but this doesn't show how the check does on new actions.
- **Most wrong statements aren't reversed ones.** They are wrong both ways round, and there the check does little: 25.9% are accepted, against 26.6%.
- It says nothing about search order. Earlier tests found no clear gain there.
- The rules were written and the sentences judged by Claude, and no person has checked them. The two readers agreed on 96.7% (kappa 0.89), and a third read the other 110. The first readers were cut off by a usage limit after they had answered every sentence but before their closing reports, so they never confirmed that they had written each line by hand.
- The test is used up. A changed rule or cutoff needs new sentences.

## Files

| File | What it does |
|---|---|
| `direction_draw.py` | draws the new sentences, and works out the word order |
| `direction_arms.py` | the signs, the training and the practice table |
| `direction_readers.py` | the packets for the readers, and their votes |
| `direction_result.py` | the freeze, the locks and the one score |
| `run/result.txt` | the result as it was printed |

No Wikipedia sentence is in this folder.
