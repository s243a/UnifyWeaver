# Related words, each with its own gate: do they help a search list?

**Status:** plan. No new sentence has been read, judged or scored. Follows [rule_gates](../rule_gates/README.md) (#4691). There the gates told Prolog's right readings from its wrong ones, but the order of the list hardly moved: Prolog read 49 of 224 right directions, and in 120 of the others the sentence uses another word.

**John's design.** A related word gets a gate that starts from how closely it is related. A wrong answer isn't the same as no answer.

**Questions.** (1) Do related words improve the order of a search list, on top of the gates for the searched word? (2) Do their gates foresee which of the new readings are right, beyond what the model's score already says?

## How a related word is read

1. **Prolog cuts the sentence to bare frames** (`frames.pl`): the two parties and the words that join them. "Italy, which had won its group, lost to the United States in the final" gives *A lost to B*. Seven shapes: *A did B*, *A did P B*, *A did N P B*, *A gave B N*, *A's N P B*, *A was N P B* and *A was B's N*. It uses the grammar of `../noun_rules` and decides no meaning. A frame that is denied or only planned is left out where the grammar sees it.
2. **The language model says how closely a frame means the action** (`closeness.py`). It reads the frame alone, with two pairs of stand-in names of the right kind, and never the sentence. Asked both ways round: *A lost to B* means *B beat A* (closeness above 0) and not *A beat B*. So it has a direction and is no likeness of words.
3. **The gate** (`related.py`, the same in `related.pl`): `slope of the other party's level × closeness`, up to 6, nothing for a closeness of 0 or less. The slopes are learned from practice: *right* 0.60, *likely* 0.48, *open* 0.25, *doubt* 0.29. A party surely of the wrong kind gives nothing. Every frame's gate stands at its start here, because no frame of a new action was judged before.

The searched word and the related words have separate gates. A related word speaks only where the searched word gives no reading in that direction, and a frame that holds the searched word doesn't count as related.

**Controls** (`controls.py`), written before their closeness was looked at: 43 of 44 come out as they should. All 20 for *neither* do, among them other actions (*A sued B* for buy), opposites (*A opposed B* for support), and wishes (*A wanted to defeat B*). Missed: *A imported goods from B* for export.

## Arms

| Arm | What it has |
|---|---|
| model | RoBERTa large MNLI on the whole sentence, both ways round, and the cosine |
| gate | that, and the gates for the searched word, trained as in `../rule_gates` |
| **related** | that, and the gates for related words |

Three, five and seven weights, from the same softmax over the same practice searches.

## Practice

6,774 sentences under 265 pairs with 130 actions: the practice sentences of `../rule_gates` and its own test, now used up. 190 searches have a right one. Tried on actions that weren't trained on, for two splits:

| | Average precision | Over the gate (95%) | Over the model (95%) |
|---|---|---|---|
| model | 0.722, 0.727 | | |
| gate | 0.733, 0.741 | | +0.011, +0.015 |
| **related** | 0.753, 0.758 | +0.020 (−0.003 to +0.044), +0.017 (−0.006 to +0.041) | +0.031 (−0.001 to +0.063), +0.031 (0.000 to +0.063) |

| 1,428 new readings, 162 right | Log loss |
|---|---|
| one rate for all | 0.365 |
| related | 0.270 |
| model | 0.245 |
| model and related | 0.213 |

**These flatter the related words.** I read about 200 of the missed sentences before I wrote the frames, and compared about 13 forms: with and without the level, a contrast of the two directions, other thresholds, frames with the searched word too. They lay between +0.006 and +0.027 over the gate.

## The test

150 new pairs, 46 actions and 109 names (`seek.py`). No action and no sentence was judged before. Each pair gets the 30 sentences closest in meaning to either statement, as in #4678 and #4691, and all 4,500 are judged. Two blind readers and a third for the rest, all Claude, with the same codebook.

**PRIMARY:** average precision, *related* − *gate*, over the searches with a right sentence. 95% bootstrap over actions, 10,000 draws; drawn by name beside it. **Gain:** the lower end is above 0 and the mean is at least 0.02. **No useful gain:** the upper end is below 0.02. Otherwise, or with fewer than 40 searches or 15 actions, inconclusive.

**SECOND:** log loss on *was this new reading right?*, *model and related* against *model*, on every direction that only a related word reads. The same pair with the cosine is reported beside it. **The gates help** when the interval lies above 0, with at least 30 right and 30 wrong readings and 15 actions. It can't rescue the first.

**THIRD:** *related* − *model*, with the rule of the first. It asks whether Prolog as a whole adds to the model.

Also reported: newly right and newly wrong readings apart, by closeness; how many each predictor says yes to; *gate* − *model*; the searches that also have a reversed sentence; unsure counted as right; each reader alone.

**What it can show.** Practice puts the half-width of the first near 0.03 for about 100 searches, so a true gain of 0.02 would most likely come out inconclusive. The second has more data and should be settled.

**Locks.** As in `../rule_gates`: `result.py freeze` hashes the code, the gates, the practice sentences and the earlier files they come from, the frames and their closeness, the models and encoders, the versions, and every text and cosine. It stops if an action or a sentence was judged before. Locks, votes and the result are never overwritten, and the votes are committed before the score. Packets show no rank, score or reading.

**Not claimed:** anything about searches in general, about people as searchers, or that closeness means the same for every kind of word. A close frame is a hint and no proof: *defeated* means *beat* in a contest, and may not elsewhere. Run once. Nothing is tuned on these pairs afterwards.
