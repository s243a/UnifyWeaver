# Late-doer sentences

Sentences for a practice test of where a fixed readout loses *who did it with whom*. Plan: `docs/proposals/LATE_DOER_TEST.md`. **No BERT model has read them, and nothing is trained.**

| List | Use | Wordings | Sets of people | Sentences |
|---|---|---:|---:|---:|
| `one` | Part 1: cells A to G, four families each | 28 | 8 | 1,792 |
| `two` | The fixed test of part 2: new wordings of E and F | 8 | 8 | 512 |

```bash
python3 examples/late_doer/late_pool.py          # check every rule
python3 examples/late_doer/late_pool.py show     # every wording once
python3 -m unittest tests.test_late_doer_pool
```

**What the script checks:** the twins have the same people, places, doers and length; every word is one piece for BERT; names and places alone give exactly one half in every wording; no two people meet twice, here or in the shapes test; each of the eight verbs is used by one set in each list; no wording is in both lists; a family has the same inner event in A and B, and in C to F.

**The lists are frozen** in `late_lists_v1.json`. Part 1 neither reads nor scores list `two`.

**In G only the first person is asked about.** The last person belongs to the asked verb in one twin and to the other verb in the other, so their place would give the answer away. A test shows it.

**Readings.** `late_review.py` makes one file per list. Claude readers started inside the project read three drafts. They named the right partner every time. Each draft had a few wordings to change; the last three changes (A2 and B2 side by side, and F7) haven't been read again. They know the project's notes, so a fresh reading is still due before any run.
