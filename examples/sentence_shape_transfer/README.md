# Sentences for the shape-transfer test

Plan: `docs/proposals/SENTENCE_SHAPE_TRANSFER_TEST.md` (draft #4605). **No BERT model has read any of these sentences.** There is no code for the run yet.

| File | What it holds |
|---|---|
| `shape_pool.py` | The 12 kinds of sentence, the writing rules, the balance check and the copies with one name hidden |
| `shape_sets_v1.txt` | 80 sets of four people and a verb: 32 to train, 8 to pick the epoch, 16 for development, 24 held out |
| `shape_review.py` | The six reader files, and the rules for which kinds and sets stay (fixed before any reading) |
| `shape_packets_v1.json` | Hashes of the sets, the 2,688 sentences and the six files |
| `shape_review_v1_claude.jsonl` | The Claude readers' answers to the final sentences |
| `interval.py`, `results/interval_v1.json` | The test's interval and rule, and how often they are right on made-up numbers |

```
python3 examples/sentence_shape_transfer/shape_pool.py          # every rule, and exactly one half from names and places
python3 examples/sentence_shape_transfer/shape_pool.py show     # one set in all 24 shapes
python3 examples/sentence_shape_transfer/shape_review.py gate claude
python3 examples/sentence_shape_transfer/interval.py
```

## The Claude readings

512 of the 2,688 sentences are read: every new shape once per set of people, and the training shapes 20 times each.

**The readers were not blind.** Each was a separate session that got one file and no answers. But sessions started here are also given the project's notes, and those say that a test on unseen sentence shapes is planned and that one name is hidden in a side check. They hold no answers. A clean second reading is still needed.

**No who-with-whom answer was wrong in any round.** The repairs were all about wording:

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

## The interval

It covers the truth at least 95% of the time on made-up numbers with normal or two-sorted differences between the kinds, and 90% in the worst case tried (a strongly skewed spread). With no true gain it calls one in 0.2 to 2% of runs. The crossed bootstrap covers 82 to 98% and is only reported beside it.
