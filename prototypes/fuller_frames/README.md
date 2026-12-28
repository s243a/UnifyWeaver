# Fuller frames: keep what the action was done to

Prototype, opt-in, not wired into anything. Scored **once**, on Dec 28, 2026; the searches are spent. The plan was written first: [PLAN.md](PLAN.md).

"Italy took part in the Six Nations" gave the bare frame "X took Y" in [../related_words](../related_words), which is close to "X seized Y". Here it gives "X took part".
Prolog finds the frames with unchanged rules. How closely a frame means the searched action is the mean of the language model's score for the bare frame and for its own words.

## Result

225 new pairs of searches with 53 new actions, 4,500 sentences; 125 searches have a right sentence. 95% intervals over whole actions.

| Question | Result | Says |
|---|---|---|
| **FIRST** Do the own words make the frames' evidence better? Log loss, lower by | 0.0027 (0.0006 to 0.0060) | they help |
| **SECOND** Average precision, fuller frames over the gate for the searched word | +0.039 (+0.013 to +0.073) | gain |
| **THIRD** Average precision, whole system over the language model alone | +0.036 (+0.002 to +0.079) | gain |
| Also: average precision, fuller over bare frames | +0.003 (-0.011 to +0.020) | no difference shown |
| Also: the system of `../related_words`, unchanged, over its gate | +0.040 (+0.009 to +0.073) | its first test had +0.026 (-0.005 to +0.053) |

| Average precision | model | + gates | + bare frames | + fuller frames |
|---|---|---|---|---|
| 125 searches | 0.734 | 0.730 | 0.766 | 0.770 |

- **The fix does what it was made for.** Of the frames that come very close to the action (above 4), 33 of 57 are right, against 40 of 152 bare ones. 14 right directions are read only by the fuller frames, 2 only by the bare ones.
- **It hardly changes the order of a search.** Beside the model's score of the whole sentence it adds about nothing (log loss +0.0006, -0.0001 to +0.0017).
- **Related words improve the order of these shortlists.** The frozen gates of the first test, on new searches with new actions and new sentences (83 of the 147 names were in the first test too), gain again, now with an
  interval above 0. That is about related words, not about the fuller text: FIRST shows better evidence from the frames, and better ranking from the fuller text is not shown. SECOND keeps an interval above 0 without the three
  actions that gain most (+0.024, +0.001 to +0.051; looked at afterwards).
- **The whole system's lead over the model alone is thin.** Without one action it is +0.030 (-0.005 to +0.069), also looked at afterwards. It is about everything together, not about Prolog alone or this fix.
- **Not shown for new kinds of action.** For the 20 actions without an earlier relative the gain is +0.022 (-0.026 to +0.096), from 28 pairs with a right sentence.

FIRST was the only primary question. SECOND and THIRD weren't corrected for being several. The rest is description.

## How far to trust it

- Claude wrote the rules, picked the actions and judged the sentences; **no person checked them**. Two readers agreed on 98.9% (kappa 0.91), a third read the other 67. They are the same model, so they can share a mistake.
- **Two of the 21 answer files broke the protocol.** Reader B's packets B_69 (pairs f069 to f091) and B_138 (f138 to f160), 460 sentences each, were written by a script that filled in "none" for 407 and 436 sentences that the
  reader hadn't marked. Both readers say that they had judged every sentence, but they weren't told beforehand that an unmarked one means "none", so a skipped sentence would look the same. The other 19 reported nothing of the kind.
  The votes and the result stay as locked. `sensitivity.py`, afterwards and for description: without these 46 pairs FIRST is 0.0021 (0.0004 to 0.0041), SECOND +0.042 (+0.009 to +0.081) and THIRD +0.056 (+0.017 to +0.102), from 95 searches
  with a right sentence. With reader A alone deciding there, they are 0.0027 (0.0005 to 0.0059), +0.040 (+0.013 to +0.073) and +0.037 (+0.002 to +0.079). None of the three answers changes.
- Each search has only the 20 sentences that an encoder ranked closest, so nothing here says how many right ones it misses. The first test had 30; this is a fresh test at 20, not an exact repeat.
- The bare frames are the older script's, checked in every direction by `result.py`. Their scores were computed anew with the same formula, not by the older job.
- 138 of the 254 right directions that the searched word misses are read by no frame either. A miss is counted apart from an error.

## Files

| File | What it does |
|---|---|
| `fuller.py` | puts the own words of the parties into the frames of `../related_words/frames.pl` |
| `meaning.py` | how closely a frame means the action |
| `system.py` | the arms and their training |
| `spent.py` | the practice sentences, from the earlier tests |
| `seek.py`, `readings.py` | the new searches, their sentences, and what Prolog reads in them |
| `controls.py` | 28 plain sentences: 17 come out right, 18 with bare frames |
| `result.py` | freeze, judge, score once (`run/result.txt`), repeat |
| `sensitivity.py` | the result without the two answer files that a script filled in (`run/sensitivity.txt`) |

No Wikipedia text is kept here: the fuller frames hold words of the sentences, so only hashes and scores are in `run/`.

    python -m pytest -q test_fuller_frames.py
