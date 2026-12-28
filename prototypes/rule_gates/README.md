# Gates that learn how far to trust each Prolog rule

[`../noun_rules`](../noun_rules/README.md) and [`../other_party`](../other_party/README.md) say who did what to whom, and what kind of thing the other party is. They are often wrong. Here each rule gets a **gate**, a number for how far to trust it. [PLAN.md](PLAN.md) was fixed before any new sentence was read, and the test was run once.

**Result.**

1. **Ordering a search list: inconclusive.** The gate changed average precision by +0.004 (−0.028 to +0.034).
2. **Foreseeing which readings are wrong: the gate helps.** It adds to what the model's score already says.

It is John's design: how optional a rule is sets where its gate starts, the surest rules stay fixed, a rule's error is predicted from the rules that are there, and a wrong answer is kept apart from no answer.

## The gate

When Prolog reads a direction in a sentence, the evidence for it is the sum of these gates. No reading gives no evidence, and nothing is held against the sentence.

| Gate | Start | After training |
|---|---|---|
| other party *right* | 4.29 | fixed |
| *likely* | 2.69 | 2.42 |
| *open* | 2.70 | fixed |
| *doubt* | 2.13 | fixed |
| *wrong* | 1.65 | fixed |
| `clause`, `noun_action`, `carried_out` | −0.11, 0.14, 0.33 | fixed |
| the nine other rules | −0.85 to 0.22 | moved by up to 0.51 |
| read by many pairs of rules (log) | 0 | −0.81 |
| the other direction is read too | 0 | −1.06 |

A level starts at its log odds of being right in practice against sentences with no reading, and a rule at half its log odds against the average reading. A gate judged on 60 readings or more stays fixed. The half and the 60 are chosen policy and not proven. `evidence.pl` has the same sum as Prolog clauses, with the learned numbers in `gates.pl`, and a test holds the two together.

## The test

120 new pairs of searches, 48 new actions, the 30 closest sentences for each. Two blind readers agreed on 98.9% of the 3,600 (kappa 0.91), and a third judged the other 43. All are Claude, so they can share the same mistakes, and no person has checked them.

| 78 searches with a right sentence | Average precision | First one right |
|---|---|---|
| Model alone, trained the same way | 0.703 | 64% |
| Gates at their start | 0.707 | 65% |
| **Trained gates** | 0.707 | 65% |

- **PRIMARY:** trained gates over model +0.004 (−0.028 to +0.034): better on 17, worse on 12, the same on 49. Drawn by name −0.032 to +0.040. With unsure ones counted as right or with reader B alone it stays inconclusive. With reader A alone it is −0.006 (−0.035 to +0.020), *no useful gain*.
- **Training past the starts** showed no further gain in the order here: +0.000 (−0.009 to +0.009).

| Was this reading right? 49 right, 98 wrong | Log loss, lower is better |
|---|---|
| One rate for all | 0.643 |
| Gate | 0.428 |
| Model | 0.367 |
| **Model and gate** | **0.286** |

- **SECOND:** model and gate over model 0.081 lower (0.019 to 0.134). With the cosine on both sides 0.087 (0.023 to 0.142).
- **Stress set**, the spent lifts of `../other_party`, drawn by chance, for description only: 0.026 lower (−0.007 to +0.059). There the gain isn't clear.

## Looking back, not a test

- **Why the list hardly moves:** Prolog read 49 of the 224 right directions. In 120 of the 175 others the sentence lacks the action word and uses another one, such as "defeated" in a search for *beat*. A gate can only weigh an answer that is there. How many of them other words would bring back is not known.
- **What went wrong in the list:** a reading with the wrong kind of other party still gets some lift. "Apple rejected the *approach*" went above the right sentence in a search for companies that Apple rejected.
- **How sure:** of the readings that model and gate together put at 80% or more, 26 of 28 were right, against 8 of 9 for the model alone. Below 20%, 0 of 66 were right.
- **Sets of rules:** for sets of rules drawn by chance, the gate foresees the share of wrong answers from the rules in the set. In practice it was off by 2.0 points on average (correlation 0.93), on the new sentences by 4.3 (0.79). One rate for every set was off by 5.7 and 6.5. A set here keeps recorded readings and isn't a rerun with rules deleted.

## Files

| File | What it does |
|---|---|
| `gate.py` | the gates, their starts and training, and the model alone beside them |
| `evidence.pl`, `gates.pl` | the same evidence in Prolog, with the learned numbers |
| `rule_sets.py` | the error of a set of rules, foreseen from its rules |
| `practice.py` | puts the practice sentences together from the earlier tests |
| `searches.py`, `readings.py` | the new searches, their sentences, the model's scores and Prolog's readings |
| `result.py` | the freeze, the readers' packets, the count and a repeat |
| `frozen.json`, `run/` | hashes, votes and results. No Wikipedia text |

## Repeating it

```
NAMES=... WNDB=... MNLI_DIR=... ENCODER_DIR=... QUICK_DIR=... python3 result.py again CAND_DIR
```

It stops if the code, data, models, sentences or votes differ. The freeze is commit `4e35304b3`, and the votes were committed in `d51a8b63c` before the count. These sentences are now used up as a test.
