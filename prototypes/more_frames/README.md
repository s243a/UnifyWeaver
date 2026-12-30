# More frames: rules for four gaps

Prototype, opt-in, not wired into anything. Scored **once**, on Dec 29, 2026; the searches are spent. The plan was written first: [PLAN.md](PLAN.md).

In the test of [../fuller_frames](../fuller_frames) nothing read 138 of the right directions, and 70 of them came from four gaps. `more.pl` adds rules for three: an amount in between ("has given $3 billion to Ukraine"), a noun with both sides
("exports to Kenya from Pakistan"), and what was moved and where ("British soldiers were deployed to Rwanda"). For the fourth, frames that hold the searched word count too, where that word's own rules read nothing. The older rules and the way of fitting stay as they are. Both arms, with and without the added frames, are **fitted anew** on the same practice sentences, so their weights differ from those of `../fuller_frames`. Only the lines that say "unchanged" use its old weights.

## Result

225 new pairs of searches with 55 new actions, 4,500 sentences; 139 searches have a right sentence. 95% intervals over whole actions.

| Question | Result | Says |
|---|---|---|
| **FIRST** Do the added frames make the frames' evidence better? Log loss, lower by | 0.0027 (0.0004 to 0.0054) | they help |
| **SECOND** Average precision, with the added frames over fuller frames alone | +0.012 (-0.001 to +0.029) | inconclusive |
| **THIRD** Average precision, whole system over the language model alone | +0.019 (-0.009 to +0.048) | inconclusive |
| The system of `../fuller_frames`, unchanged, over its gate | +0.003 (-0.016 to +0.023) | its own test had +0.039 (+0.013 to +0.073) |
| The same over the model alone | +0.009 (-0.018 to +0.038) | its own test had +0.036 (+0.002 to +0.079) |

| Average precision | model | + gates | + fuller frames | + added frames |
|---|---|---|---|---|
| 139 searches | 0.684 | 0.691 | 0.691 | 0.703 |

- **The added frames help the evidence, by a little.** They read 112 more directions, 12 of them right, and come closer in 20 more, 5 of them right. So most of what they add is wrong, and the closeness has to tell. Beside the model's score of the whole sentence they
  add nothing that shows (+0.0006, -0.0005 to +0.0018).
- **The gain in the order of a search from the last test did not come back.** There the frames gained +0.039 over the gate for the searched word. With unchanged weights they gain +0.003 here. That is the independent repeat, and it is the one to go by. Both tests together give +0.020 (+0.004 to +0.038) over the gate and
  +0.022 (-0.000 to +0.046) over the model. That is a description and doesn't rescue the repeat: it holds the earlier test's own votes, with the 46 pairs whose answers were partly filled in by a script. A lead of the whole system over the language model alone is **not established**.
- **The four gaps are not equally common.** `moved` read 33, 8 of them right; the searched word 91, 9 right; `two_sides` and `nobodys` 8 each, 1 right each. `amount` read 3, none right: these new actions hardly speak of money. One rule by itself can't be judged from this.
- **An added frame that contradicts is seldom the right one.** In 15 sentences the searched word reads the other direction. The added frame was right in none of them, the searched word in 3, neither in 12. In 57 sentences the added frames read both directions, and 49 times neither was right.
- **141 of the 237 right directions that the searched word misses are read by no frame**, old or added. A miss is counted apart from an error.

FIRST was the only primary question. SECOND and THIRD weren't corrected for being several. The rest is description. For the 17 actions with no earlier relative, the whole system against the model alone is inconclusive too (-0.017, -0.029 to +0.002), so nothing here says that it carries over to new kinds of action. One action, "accept", gives most of SECOND: without it +0.005 (-0.002 to +0.018).

## What was taken out

On used sentences three more rules read about 56 directions with a closeness above 0, and none was right: what goes on after "of" ("Swiss exports of machinery to Malaysia"), a pronoun as the owner ("in their final defeat to Japan"), and "from A to B" on a verb. They aren't in `more.pl`.
15 traps in `controls.py`, written before their closeness was looked at, still fool the rules: 6 come out right, against 10 with the older frames. "Italian soldiers were killed in Spain" comes close to "Spain killed people from Italy". A frame is evidence and not a conclusion.

## How far to trust it

- Claude wrote the rules, picked the actions and judged the sentences; **no person checked them**. Two readers agreed on 98.5% (kappa 0.88), a third read the other 84. They are the same model, so they can share a mistake. All 21 answer files were reported as written line by line.
- The codebook leaves some actions open, and the readers said so: whether tourists count as travellers that a country sent, whether a bombing is shooting, or whether a win without a score counts for "scored against". The third reader and the majority settle single sentences, not the question.
- Nothing was trained on the 920 sentences (46 pairs) of the last test whose answers were partly filled in by a script (`used.py`). They are left out of the fitting only, not of the line that joins both tests.
- The arm without the added frames was run once more by its own scripts, from the sentences to the scores: no difference in any sentence.
- Each search has only the 20 sentences that an encoder ranked closest, so nothing here says how many right ones it misses.

## Files

| File | What it does |
|---|---|
| `more.pl`, `more.py` | the added frames, in rules and in words |
| `closer.py` | how closely a frame means the action, by the scores of `../fuller_frames/meaning.py` |
| `arms.py`, `used.py` | the arms and their training, and the practice sentences from the earlier tests |
| `seek.py`, `readings.py` | the new searches, their sentences, and what Prolog reads in them |
| `controls.py` | 24 plain sentences (20 come out right, 7 with the older frames) and 15 traps |
| `result.py` | freeze, judge, score once (`run/result.txt`), repeat |

No Wikipedia text is kept here: the frames hold words of the sentences, so only hashes and scores are in `run/`.

    python -m pytest -q test_more_frames.py
