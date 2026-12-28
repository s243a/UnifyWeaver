# Related words, each with its own gate

[`../rule_gates`](../rule_gates/README.md) showed that Prolog missed most right sentences because they use another word: "defeated" in a search for *beat*. Here Prolog can also read such a sentence, and each related word gets a **gate** that starts from how closely it is related. The start is John's design. [PLAN.md](PLAN.md) was fixed before any new sentence was read, and the test was run once.

**Result.**

1. **Do related words improve the order of a search list, on top of the gates for the searched word? Inconclusive.** Average precision +0.026 (−0.005 to +0.053).
2. **Do their gates foresee which new readings are right, beyond the model's score? Inconclusive.** Log loss 0.012 lower (−0.001 to +0.025).
3. **Does Prolog as a whole, with related words, improve the order over the model alone? Gain.** +0.034 (+0.007 to +0.059). It is the third of three planned questions, so it can't stand in for the first. It is the first gain in the order in this line of tests.

## How a related word is read

1. **Prolog cuts the sentence to bare frames** (`frames.pl`): "Italy, which had won its group, lost to the United States in the final" gives *A lost to B*. Denied, failed and planned actions are left out where the grammar sees them.
2. **The language model says how closely the frame means the action** (`closeness.py`), from the frame alone, both ways round: *A lost to B* means *B beat A*.
3. **The gate** (`related.py`, and `related.pl` in Prolog): a slope for how well the other party fits, times the closeness. No evidence for a closeness of 0 or less. It speaks only where the searched word gives no reading.

## The test

150 new pairs of searches, 46 new actions, the 30 closest sentences for each. Two blind readers agreed on 98.8% of the 4,500 (kappa 0.87), and a third judged the other 59. All are Claude, so they can share the same mistakes, and no person has checked them.

| 81 searches with a right sentence, 31 actions | Average precision | First one right | Reversed ones in the top 5 |
|---|---|---|---|
| Model alone | 0.637 | 52% | 0.17 |
| Gates for the searched word | 0.644 | 52% | 0.16 |
| **And related words** | 0.671 | 59% | 0.12 |

- **PRIMARY**, related words over the searched word's gates: better on 32, worse on 17, the same on 32. Drawn by name −0.002 to +0.054, by family of actions −0.005 to +0.053. **How unsure sentences are treated decides it:** counted as right, +0.032 (+0.004 to +0.056), a gain. Reader A alone gives a gain, reader B alone doesn't.
- **THIRD**, over the model alone: better on 34, worse on 19, the same on 28. Drawn by name +0.003 to +0.065, by family +0.008 to +0.060.
- **Searches that also have a reversed sentence** (29): +0.075 (+0.040 to +0.127) over the searched word's gates. This is one of several subsets, reported as planned but not a decision.
- **Actions from new families** (16 searches, 8 actions): −0.003 (−0.017 to +0.007). So the gain comes from actions with an earlier relative, and nothing here shows that it carries to quite new meanings.

| 1,133 new readings, 83 right | Log loss, lower is better |
|---|---|
| One rate for all | 0.270 |
| Related word's gate | 0.219 |
| Model | 0.184 |
| **Model and related** | **0.172** |

- **SECOND:** with the cosine on both sides 0.014 lower (+0.001 to +0.028). With reader B alone the gates help, with reader A alone it is inconclusive.
- **Closeness orders the readings as it should:** 2% right at 0 to 1, 4%, 6%, 14%, and 29% above 4.

| Of 207 right directions | |
|---|---|
| read by the searched word | 25 |
| read by a related word | 83 |
| not read, which is no error | 99 |

## Looking back, not a test

- **Wrong answers are the price.** The searched word gave 129 wrong readings, the related words 1,050. Most get little weight, but 198 of them have a closeness above 3.
- **What the other party is matters most:** 17% of the new readings are right when it surely fits (47 of 273), 6% when its kind is open (23 of 357) and 2% when it is doubtful (11 of 441).
- **A frame forgets what the action was done to.** "Italy took part in the Six Nations" became *A took B* for *seize*, and "take Syria to top UN court" too. "Greeks defeated the Macedonians" is close to *destroy* as a frame, and so is a basketball final.
- **A name in a longer phrase counts as the party.** "The company is a business unit of Siemens, operates under the legal name of..." went above the right sentence for companies that Siemens operated.

## Files

| File | What it does |
|---|---|
| `frames.pl`, `frames.py` | the bare frames |
| `closeness.py`, `anchors.json` | how closely a frame means an action, and the stand-in names |
| `related.py`, `related.pl`, `related_gates.pl` | the gates, their training, and the same sum in Prolog |
| `known.py`, `run/practice*.json` | the practice sentences from the earlier tests |
| `controls.py` | bare frames and whole sentences with a known answer |
| `seek.py`, `pairs.json`, `families.json` | the new searches, and which actions have an earlier relative |
| `readings.py`, `result.py` | the readings, the freeze, the packets, the count and a repeat |
| `frozen.json`, `run/` | hashes, votes and results. No Wikipedia text |

## Repeating it

```
NAMES=... WNDB=... MNLI_DIR=... ENCODER_DIR=... QUICK_DIR=... python3 result.py again CAND_DIR
```

It stops if the code, data, models, sentences or votes differ. The freeze is commit `248121292`, and the votes were committed in `9d3058bdf` before the count. These sentences are now used up as a test.
