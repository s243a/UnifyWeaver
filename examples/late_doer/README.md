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

**The lists are frozen** in `late_lists_v2.json`. Part 1 neither reads nor scores list `two`.

**In G only the first person is asked about.** The last person belongs to the asked verb in one twin and to the other verb in the other, so their place would give the answer away. A test shows it.

## Version 2

Version 1 was read once by Gemini and Claude in new sessions on John's PC on Jan 2, 2027, and its gate failed, so no BERT model reads it.

| Version 1 | Gemini, `one` | Claude, `one` | Gemini, `two` | Claude, `two` |
|---|---:|---:|---:|---:|
| Questions | 104 | 104 | 32 | 32 |
| Wrong or unclear partner | 0 | 0 | 0 | 0 |
| Marked awkward | 18 | 0 | 18 | 16 |

All but four marks are on cell E (*the person by whom ...*). The rest are on two F passages, and only from Gemini. On John's word, ten of the 36 wordings were changed before any BERT model read a sentence, and nothing else moved:

- **Cell E, all eight families.** Now: *If the musician was paid at some point soon after the magician had at long last paid the ambassador, then it was surely by the referee.* As before, the doer is named last and apart from the verb, and the person asked about stands before the verb.
- **F4 side by side:** *obviously* in place of *probably*.
- **F6 nested:** *from the big city* in place of *had twice that week*. E6 has the same inner event.

What the new frame changes in the plan (`docs/proposals/LATE_DOER_TEST.md`, which still shows the old E):

- **In part 1, E and F are now a closer pair.** Both are conditionals, E passive with *it was by*, F active with *did*.
- **In part 2, both test frames are conditionals.** A good score there says nothing about other kinds of sentence.
- **The question is about the event the sentence describes,** whether or not it happened. The readers' prompt says so.

Version 1 is kept: `late_lists_v1.json`, `late_packets_v1.json` and `late_readings_v1.json`. Its gate can be run again at commit `a4b2c1d72`.

**Before the fresh reading.** Claude readers started inside the project tried the drafts. They named the right partner every time, and several phrases were smoothed after that; the last of these (in E5, E6 and E7) haven't been read again. They know the project's notes, so this doesn't count as fresh.

**The fresh reading of version 2, done once on Jan 2: the gate fails again, by less.** Gemini and Claude each read both whole lists in new sessions on John's PC, 104 and 32 questions, one for each pair in every passage. Nothing was carried over from version 1. `late_readings_v2.json` has what came back.

| Version 2 | Gemini, `one` | Claude, `one` | Gemini, `two` | Claude, `two` |
|---|---:|---:|---:|---:|
| Wrong or unclear partner | 0 | 0 | 0 | 0 |
| Marked awkward | 0 | 4 | 0 | 6 |

Claude marks five of the 72 passages, two questions each, and Gemini none:

- **A4 and B4 side by side** (*on that very same evening*). These two are word for word as in version 1, where neither reader marked them.
- **E6 nested** (*was first defended some time after*), **E6 side by side** (*and equally, if*) and **E8 side by side** (*and if in turn*). These are new in version 2.

So no BERT model reads version 2. What comes next waits for John's word.

The packets and their answers are pinned in `late_packets_v2.json`. Steps are those of `../sentence_shape_transfer/READING.md`, with `late_read.py` in place of `shape_read.py`:

```bash
python3 examples/late_doer/late_review.py make WORK/packets
python3 examples/late_doer/late_read.py check WORK        # then setup, send, file, claude and finish
python3 examples/late_doer/late_review.py import WORK
python3 examples/late_doer/late_review.py gate            # fails on any wrong, unclear or unnatural row
```

A wording that has to change makes a new version of the lists and the packets. Nothing pinned is ever written over.
