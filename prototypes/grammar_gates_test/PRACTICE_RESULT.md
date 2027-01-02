# What the practice reading gave

The practice reading ran once, on January 1, 2027 (Edmonton time), at commit `ff213bfe`. The votes and receipts were committed before anybody counted them. **Every limit in `settings.json` is met, so the test may go on.** This says that the readers agree and that there are enough mistakes to learn from. It says nothing yet about whether gates help.

Gemini and Claude read 11 packets each, and Kimi got the 2 packets with what they differed on. There were 24 receipts, no second try and no tool call (pi doesn't show whether Kimi was offered any). The PC read all 35 logs again and accepted them.

## Part A: can a reading be trusted?

On the 481 readings that use one rule once:

| | Found | Needed |
|---|---|---|
| Usable (right or wrong) | 466 | 300 |
| Wrong | 97 | 45 |
| Claude and Gemini give the same answer | 98.5% | 80% |
| Kappa | 0.96 | 0.4 |

Over all 498, the two differed on 9. Kimi settled 8 of those, and 1 stays unsure. In total 379 are right, 103 wrong, 15 have a broken sentence and 1 is unsure.

**Nearly all mistakes come from one rule** (looked at after the fact, practice only):

| Rule | Right | Wrong | Broken or unsure |
|---|---|---|---|
| motion | 75 | 84 | 8 |
| transitive | 173 | 11 | 7 |
| passive | 121 | 2 | 0 |

So one gate for each rule already separates a lot. What the microtheories can add lies mostly inside the motion rule, in telling the verbs that work from those that don't. The main question of the plan compares with arms that have each rule's own gate, so this doesn't change it.

## Part B: which reading is meant?

On the 40 written sentences, Claude and Gemini were 11.4 points apart on average, and the limit is 25. On 4 they were more than 30 apart, so Kimi read those and the middle answer counts. The settled shares run from 4% to 84%, with both clear and open cases.

## The penalties

They were picked once, on January 2, 2027, by `vectors.py` at `59cce48b`, and are in `run/settled.json`. `run/practice_vectors.json` has what went in, by hash. The link and the embedding need numbers for the meaning of each sentence, so this ran on John's PC, which has the model. The numbers themselves stay there. Kind, cross and type need none, and working them out again in the cloud gave the same values.

| Penalty | For | Picked | Could be |
|---|---|---|---|
| kind | kinds of verb, the microtheories | 12 | 1, 2, 5, 12 |
| cross | inheritance | 6 | 6, 15 |
| type | kinds of noun | 2 | 2, 5, 12 |
| strength | the learned link | 5 | 0.3, 1, 5 |
| embedding | the rival without rules | 10 | 10, 30, 100 |

A higher penalty holds a part closer to doing nothing. **The microtheories and the link got the strongest hold that was on offer**, so on practice they were only trusted a little. That says what practice preferred among these values. It isn't evidence that there is no effect, since practice has few verbs of each kind. Nothing was changed because of it.

## What comes next

The calibration was repeated with these penalties, and passed both of its gates ([CALIBRATION.md](CALIBRATION.md)). Next everything is frozen, and then the test verbs are judged, once. Neither has been done.

A correction to `READING.md`, which is pinned and so stays as it was: the earlier logs that the new checks had to pass were 37, not 35. On the day of the reading there were 40, and all passed.
