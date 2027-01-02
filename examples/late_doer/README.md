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

**Readings so far.** Claude readers started inside the project read three drafts. They named the right partner every time, and each draft had a few wordings to change; the last three changes (A2 and B2 side by side, and F7) haven't been read again. Those readers know the project's notes, so none of this counts as fresh.

**The fresh reading, done once on Jan 2, 2027: the gate fails, and no BERT model reads these lists.** Gemini and Claude each read two packets in new sessions on John's PC, 104 and 32 questions, one for each pair in every passage. Every packet took one try, and the audit passed with the raw logs. `late_readings_v1.json` has what came back.

| | Gemini, `one` | Claude, `one` | Gemini, `two` | Claude, `two` |
|---|---:|---:|---:|---:|
| Questions | 104 | 104 | 32 | 32 |
| Wrong or unclear partner | 0 | 0 | 0 | 0 |
| Marked awkward | 18 | 0 | 18 | 16 |

- **Cell E** (*the person by whom ...*) is awkward in all eight families: to Gemini in both lists, to Claude in list `two` only.
- **Two F passages** put a small word in an odd place, to Gemini: F4 side by side (*probably the shepherd did*) and F6 nested (*had twice that week served*).
- **Cells A, B, C, D and G** have no mark from either reader. F4's inner event is fine; only its side-by-side half was marked.

So E needs another wording and the two F passages a small change, in a version 2 of the lists and packets, and the changed wordings need a fresh reading of their own. That waits for John's word.

The packets and their answers are pinned in `late_packets_v1.json`. Steps are those of `../sentence_shape_transfer/READING.md`, with `late_read.py` in place of `shape_read.py`:

```bash
python3 examples/late_doer/late_review.py make WORK/packets
python3 examples/late_doer/late_read.py check WORK        # then setup, send, file, claude and finish
python3 examples/late_doer/late_review.py import WORK
python3 examples/late_doer/late_review.py gate            # fails on any wrong, unclear or unnatural row
```

A wording that has to change makes a new version of the lists and the packets. Nothing pinned is ever written over.
