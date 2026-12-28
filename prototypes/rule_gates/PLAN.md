# A trained gate on Prolog's rules: does it help a search list?

**Status:** plan, changed after dot's review of `16f83b06e`. No new sentence has been read, judged or scored. Follows [other_party](../other_party/README.md) (#4686), where the check on the other party alone showed no gain, and [who_did_what](../who_did_what/README.md) (#4678), where a flat bonus for Prolog's answer made the order slightly worse.

**John's design.** How optional a rule is sets where its gate starts, and the surest rules stay fixed. The error of a rule may depend on which other rules are there, so it is predicted from them. A wrong answer isn't the same as no answer. It follows *Rule gates* in the [grammar proposal](../../docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md) with one difference: these are the rules that read spaCy's parse, not the grammar's, so a gate weighs an answer and touches no count or status.

**Questions.** (1) Does the gate improve the model's order of a search list? (2) Does it foresee which of Prolog's readings are wrong, beyond what the model's score already says?

## The gate

`gate.py`, and the same in Prolog in `evidence.pl`. When Prolog reads a direction in a sentence, its **evidence** is a sum:

- **the other party's level**: *right*, *likely*, *open*, *doubt* or *wrong*. The careful check of `../other_party` decides first, then the guess;
- **each rule** that takes part in a reading of the best level;
- **how many pairs of rules** read it (log), and whether the **other direction** is read too.

A level **starts** at the log odds of being right among the practice sentences where it occurs, against sentences with no reading. A rule starts at half its log odds against the average reading, smoothed with 10 average readings. A gate judged on **60 readings or more is fixed** at its start: four levels and `clause`, `noun_action` and `carried_out`. Both the half strength and the 60 are chosen policy. The rules occur together, and readings of one action aren't independent, so neither certifies a gate. The others are **trained** from their start and pulled back to it (penalty 1.5 × change²), to tell right readings from wrong ones beside the model's score. No reading gives no evidence, and nothing is held against the sentence.

A sentence's score for a search is `model + reversed model + cosine + evidence for this direction + evidence for the other one`, with five weights from a softmax over each practice search.

## Arms

| Arm | What it has |
|---|---|
| **model** | the model's score both ways round and the cosine, three weights trained in the same way on the same searches |
| starts | that, and the evidence with every gate at its start |
| **gate** | that, and the evidence with the trained gates |

The model is RoBERTa large MNLI, untouched. `run/trained.json` holds everything that the test uses.

## Practice

3,174 sentences under 120 pairs of searches with 82 actions, from the three earlier tests that took the closest sentences. 112 searches have a right one. Tried on actions that weren't trained on (8 parts):

| | Average precision | Over the model (95%) |
|---|---|---|
| model | 0.742 | |
| starts | 0.766 | +0.024 (−0.013 to +0.062) |
| gate | 0.763 | +0.022 (−0.011 to +0.055) |

| Foresees whether a reading is right | Log loss |
|---|---|
| one rate for all | 0.681 |
| gate | 0.552 |
| model | 0.477 |
| model and gate | 0.440 |

- **These flatter the gate.** The rules and the check were written from two of the three sets. On the third (`n`) the gate gains +0.003.
- **About 15 forms were compared**: with and without the model's score beside the starts, by pairs of rules, with the word check, three penalties, and training on the order instead. All lay between +0.01 and +0.03 on the three sets, and I took the one closest to John's design.
- **Training past the starts shows no gain here.**
- **48 sentences stand under more than one action** (3,124 different ones). With every sentence kept once, the gain of the gate is +0.015 (−0.016 to +0.045) and that of the starts +0.018 (−0.017 to +0.051).
- **Sets of rules** (`rule_sets.py`): for 50 sets drawn by chance that read enough, 41% to 67% of the answers are wrong. The gate foresees that share within 2.0 points on average (correlation 0.93), on actions it never saw. One rate for every set is off by 5.7. A set here keeps the recorded readings whose rules are all in it. It isn't a rerun with rules deleted, and it isn't the error of a rule by itself.

## The test

120 new pairs, 48 actions and 86 names (`searches.py`). No action and no sentence was judged before. Names may repeat; the gate never sees a name. Each pair gets the 30 sentences closest in meaning to either statement, out of all that name X, as in #4678. All 3,600 are judged, not only those that Prolog reads. Two blind readers and a third for the rest, all Claude, with the same codebook.

**PRIMARY:** average precision, *gate* − *model*, over the searches with a right sentence. 95% bootstrap over actions, 10,000 draws; drawn by name beside it. **Gain:** the lower end is above 0 and the mean is at least 0.02. **No useful gain:** the upper end is below 0.02. Otherwise, or with fewer than 40 searches or 15 actions, inconclusive.

**SECOND:** log loss on *was this reading right?*, *model and gate* against *model*, on every direction that Prolog reads. Both have the model's two scores, and the same pair with the cosine added is reported beside it. **The gate helps** when the interval lies above 0, with at least 30 right and 30 wrong readings and 15 actions. It can't rescue the first.

Also reported: *starts* − *model*, *gate* − *starts*, the searches that also have a reversed sentence, unsure counted as right, each reader alone, the first sentence, reversed ones in the top 5, and right directions that weren't read.

**What it can show.** Practice puts the half-width near 0.035. A true gain of 0.02 would most likely come out inconclusive, and one of 0.05 should show. Settling 0.02 would take several times as many actions, not more sentences for each. The second question has more data.

**Stress set.** The 392 lifts of `../other_party` were drawn by chance and are a spent test. The frozen gate foresees their errors once, after this test is scored, as a description. Only the lifts in the lifted direction count, without its decoys, and without the arms that need a cosine, which it hasn't kept. Nothing is decided on it.

**Locks.** `result.py freeze` hashes the code, the gates, the practice sentences and the earlier files they come from, the models and encoders, the versions, and every text and cosine. It stops if an action or a sentence was judged before or is in the practice set, or if the shape isn't 120 × 30. Locks, votes and the result are never overwritten, and the votes are committed before the score. Packets show no rank, score or reading.

**Not claimed:** anything about searches in general, about people as searchers, or that other gates would do the same. Run once. Nothing is tuned on these pairs afterwards.
