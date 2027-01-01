# Sentences for the shape-transfer test

Plan: `docs/proposals/SENTENCE_SHAPE_TRANSFER_TEST.md` (draft #4605). **No BERT model has read any of these sentences.** There is no code for the run yet.

| File | What it holds |
|---|---|
| `shape_pool.py` | The 12 kinds of sentence, the writing rules, the balance check and the copies with one name hidden |
| `shape_sets_v1.txt` | 80 sets of four people and a verb: 32 to train, 8 to pick the epoch, 16 for development, 24 held out |
| `shape_review.py` | The six reader files, and the rules for which kinds and sets stay (fixed before any reading) |
| `shape_packets_v1.json` | Hashes of the sets, the 2,688 sentences and the six files |
| `shape_review_v1_development.jsonl` | Claude's development readings of the final sentences |
| `shape_review_v1_gemini.jsonl`, `shape_review_v1_claude.jsonl` | The two clean readings |
| `results/readings_v1.json` | Their setups, tries, receipts, replies and manifest, as they came back. The logs stay on John's PC |
| `shape_read.py`, `READING.md` | How the two clean readings are run: every try recorded, every packet checked by hash |
| `interval.py`, `results/interval_v1.json` | The test's interval and rule, and how often they are right on made-up numbers |

```
python3 examples/sentence_shape_transfer/shape_pool.py          # every rule, and exactly one half from names and places
python3 examples/sentence_shape_transfer/shape_pool.py show     # one set in all 24 shapes
python3 examples/sentence_shape_transfer/shape_review.py gate
python3 examples/sentence_shape_transfer/interval.py
```

## The readings

**Done on Jan 1, 2027: one clean reading each by Gemini and Claude**, as in [READING.md](READING.md). Twelve sessions, each packet right on the first try, no tool call. Only these two decide which kinds and sets stay.

| | Who with whom | Not called natural |
|---|---|---|
| Claude | 512 of 512 right | 0 |
| Gemini | 512 of 512 right | 26 |

**By the rule fixed beforehand, two of the six held-out kinds leave:** *the one who … was* (Gemini found 12 of 24 awkward in the nested shape) and *with* (4 of 24 side by side and 6 of 24 nested, where 3 are allowed). Gemini says that the inner clause splits subject and verb, and that *busy hiring* one person sounds odd. Every set of people stays. Four held-out kinds are left, fewer than the six planned, so nothing goes on before John decides. Nothing about these sentences was hard to understand; the objection is to style.

The two readers disagree about that: Claude called all 26 natural.

**Done: development readings by Claude.** They served to repair the wording and count for nothing else. 512 of the 2,688 sentences are read: every new shape once per set of people, and the training shapes 20 times each. Each reader was a separate session that got one file and no answers. But sessions started here are also given the project's notes, and those say that this test is planned and that one name is hidden in a side check.

No who-with-whom answer was wrong in any round. The repairs were all about wording:

| Round | Read | Not natural | Changed afterwards |
|---|---|---|---|
| 1 | 512 | 65 | *with* (both shapes), *the news that*, three adverbs or verbs |
| 2 | 512 | 55 | *with* again, *the one who* (side by side), *the news that*; *tricked* became *served* |
| 3 | 512 | 14 | *the one who* (one inside the other) |
| 4 | 48 of *the one who*, 48 others | 24 | the same shape once more |
| 5 | 4 candidate wordings of it, 24 sentences each, and 48 others | 2 | a wording that no reader objected to |
| 6 | 48 of *the one who*, 32 others | 0 | nothing |

The kept file holds round 6 for *the one who* and round 3 for everything else. In round 2 one answer file had five broken quote marks. The rows were split again by hand, and no answer was changed.

Readers differ in strictness: *though … had already* passed 48 of 48 in rounds 1 and 2, and a close variant failed 12 of 24 in round 3.

## The interval and the rule

The test holds if both do, over the held-out kinds:

1. the high layers beat the low ones: the mean gain is at least 0.10, and its t interval lies above 0;
2. the t interval of the high layers' share right lies above one half.

**This is a rule for these six kinds, not a 95% test for all kinds of sentence.** On made-up numbers (`results/interval_v1.json`), how often it says yes when it shouldn't:

| What is true | Part 1 | Both |
|---|---|---|
| No gain, and the kinds differ about as much at low and high layers | 0.2 to 2.2% | 0.2 to 2.1% |
| No gain at 0.90, high layers much more uneven | 0.8 to 4% | 0.8 to 4% |
| No gain at 0.75, high layers much more uneven | **13%** | **13%** |
| A real gain, but only up to one half | 31 to 97% | 2 to 3.4% |

The weak spot is a few kinds that do far worse than the rest at the high layers: six kinds often miss them. Without the 0.10 the interval alone was wrong up to 52% of the time in the worst case tried (one kind in ten fails badly); with it, 5.5%. Where a few kinds lie far below the rest, it is still wrong in up to 10%. The interval covers the truth at least 95% of the time when the kinds differ evenly, and 89% when a few lie far to one side.
