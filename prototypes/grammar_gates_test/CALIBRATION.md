# The calibration before the test is read

Written before it runs. It asks one thing: with the penalties as practice settled them, would the test find microtheories that matter, and stay quiet about ones that don't? All answers in it are planted. No reader is called and nothing judged is scored.

**Fixed, in `calibrate_settled.py`:**

- **The procedure is the test's own:** `score.main_question`, with the settled penalties of `run/settled.json`, all 20 fixed deals, 10,000 draws for each interval and the same `claim`. No penalty is picked again.
- **800 runs:** 200 for each row, where kinds of verb differ with a standard deviation of 0, 0.25, 0.5 or 1 (log-odds). Each verb also has an effect of its own, with standard deviation 1. The seeds are fixed.
- **How often a rule is right:** the share that practice gave, of the readings that were right or wrong: motion 75 of 159, transitive 173 of 184, passive 121 of 123. The effects of kinds and verbs pull such a share towards a half, so each rule's starting point is worked out once for each row, over all possible draws, so that the share comes out as in practice. That holds on average. A single run has few kinds, so its own share lies elsewhere, and the table says how far.
- **Broken and unsure:** 14 and 1 of 481, as in practice.
- **Too few answers:** a run with fewer than 1,300 usable, 180 wrong or 350 verbs is one that the test's own limits would have stopped. It is counted among the 200 and shown, and never counts as *help*. Agreement isn't looked at, since planted answers have no second reader.

- **Once:** before the first run, the commit, the hashes of what goes in and the runs of each part are written down in one fixed place, and with that mark nothing begins again. At the end the claim and the limits are worked out again from each run's own numbers. One run with another seed was done before, only to see how long it takes (1.5 seconds). It counts for nothing.

**What stops us.** The test is read as planned only if both hold:

1. Where kinds don't differ (0), *the microtheories help* comes up in at most 10 of 200 runs.
2. Where they clearly differ (1), it comes up in at least 160 of 200.

If either fails, the test isn't read as planned and a new plan is written. No setting is changed after this, and the penalties stay whatever comes out. Each share is shown with its 95% interval.

**What it can't say.** It holds for answers planted in this one way, with practice's shares, which come from few verbs. It doesn't show that real kinds of verb differ, or by how much.

## What came out

Ran once, on January 2, 2027, at `f9a9b2469`, in about five minutes in the cloud. The table with all hashes is `run/calibration_settled.json`. **Both gates are passed, so the test may be read as planned.**

| How much kinds differ | "They help" | 95% | "They hurt" | Inconclusive | Mean gain over the rules |
|---|---:|---:|---:|---:|---:|
| 0 | 2 of 200 | 0 to 4% | 32 | 166 | -0.0012 |
| 0.25 | 17 of 200 | 5 to 13% | 8 | 175 | +0.0007 |
| 0.5 | 77 of 200 | 32 to 45% | 5 | 118 | +0.0046 |
| 1 | 176 of 200 | 83 to 92% | 0 | 24 | +0.0185 |

- No run fell below a limit.
- **The test sees a large difference between kinds of verb, and mostly misses a small one.** At 0.5 it says "help" in about 4 of 10 runs. So an inconclusive test wouldn't show that microtheories don't matter.
- It finds a little less than the first calibration did (88% instead of 96% in the last row). Two things changed at once, the settled penalty and practice's shares, so this doesn't say which of them did it.
