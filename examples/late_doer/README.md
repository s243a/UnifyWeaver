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

**The lists are frozen** in `late_lists_v3.json`. Part 1 neither reads nor scores list `two`.

**In G only the first person is asked about.** The last person belongs to the asked verb in one twin and to the other verb in the other, so their place would give the answer away. A test shows it.

## Versions 1 and 2 both failed their reading

**Version 1** was read once by Gemini and Claude in new sessions on John's PC on Jan 2, 2027, and its gate failed, so no BERT model reads it.

| Version 1 | Gemini, `one` | Claude, `one` | Gemini, `two` | Claude, `two` |
|---|---:|---:|---:|---:|
| Questions | 104 | 104 | 32 | 32 |
| Wrong or unclear partner | 0 | 0 | 0 | 0 |
| Marked awkward | 18 | 0 | 18 | 16 |

All but four marks are on cell E (*the person by whom ...*). The rest are on two F passages, and only from Gemini. **Version 2**, on John's word: ten of the 36 wordings were changed before any BERT model read a sentence, and nothing else moved:

- **Cell E, all eight families.** Now: *If the musician was paid at some point soon after the magician had at long last paid the ambassador, then it was surely by the referee.* As before, the doer is named last and apart from the verb, and the person asked about stands before the verb.
- **F4 side by side:** *obviously* in place of *probably*.
- **F6 nested:** *from the big city* in place of *had twice that week*. E6 has the same inner event.

What the new frame changes in the plan (`docs/proposals/LATE_DOER_TEST.md`, which still shows the old E):

- **In part 1, E and F are now a closer pair.** Both are conditionals, E passive with *it was by*, F active with *did*.
- **In part 2, both test frames are conditionals.** A good score there says nothing about other kinds of sentence.
- **The question is about the event the sentence describes,** whether or not it happened. The readers' prompt says so.

**Version 2 was read once too, and its gate failed by less.** Gemini and Claude each read both whole lists in new sessions on John's PC, 104 and 32 questions, one for each pair in every passage. Nothing was carried over from version 1. `late_readings_v2.json` has what came back.

| Version 2 | Gemini, `one` | Claude, `one` | Gemini, `two` | Claude, `two` |
|---|---:|---:|---:|---:|
| Wrong or unclear partner | 0 | 0 | 0 | 0 |
| Marked awkward | 0 | 4 | 0 | 6 |

Claude marks five of the 72 passages, two questions each, and Gemini none:

- **A4 and B4 side by side** (*on that very same evening*). These two are word for word as in version 1, where neither reader marked them.
- **E6 nested** (*was first defended some time after*), **E6 side by side** (*and equally, if*) and **E8 side by side** (*and if in turn*). These are new in version 2.

No BERT model reads version 1 or 2. Both are kept with their packets and readings (`late_*_v1.json`, `late_*_v2.json`), and their gates can be run again at commits `a4b2c1d72` and `632b88682`.

## Version 3, the last

On John's word, after two failures and before any BERT model read a sentence. **If its reading had failed too, we would have stopped.**

**The sentences:** those five passages got another phrase, and nothing else moved.

| Passage | Version 2 | Version 3 |
|---|---|---|
| A4, B4 side by side | on that very same evening | just a few minutes later |
| E6 nested | was first defended some time after | was defended quite some time after |
| E6 side by side | and equally, if | if, however, |
| E8 side by side | and if in turn | and similarly, if |

**The rule is looser than the one that failed twice,** because one reader's taste changed between two readings of the same words. It was written down before version 3 was read:

- **Any reader can stop a list** with one wrong or unclear partner, or one passage called ungrammatical.
- **Awkward stops a list only when both readers mark the same passage.**
- **A note that gives a passage another meaning** counts as unclear. That is read by hand, and quoted here.
- **Each list has its own verdict.**
- **Every mark counts later on.** Each result is shown twice: with all families, and without the whole family, in every cell, of any passage that even one reader marked. If the two disagree, we say that the result hangs on the wording. If no family is left, we say that the second count can't be made.

Passing means that two readers understood the sentences. It doesn't show that they are natural.

**The one reading, Jan 2: both lists pass.** Gemini and Claude each read both whole lists in new sessions on John's PC, 104 and 32 questions, one for each pair in every passage. Nothing was carried over from before. Every packet took one try, and the audit passed with the raw logs. `late_readings_v3.json` has what came back.

| Version 3 | Gemini, `one` | Claude, `one` | Gemini, `two` | Claude, `two` |
|---|---:|---:|---:|---:|
| Wrong or unclear partner | 0 | 0 | 0 | 0 |
| Marked awkward or ungrammatical | 0 | 0 | 0 | 0 |
| Notes of any kind | 0 | 0 | 0 | 0 |

- **Read by hand:** there is no note to read, in A4 and B4 or anywhere else, so nothing was vetoed.
- **The looser rule made no difference.** With no mark at all, the old one would have passed too. But this was the third reading, and two failed before it.
- **No family is left out,** so the second count is the same as the first.

The packets and their answers are pinned in `late_packets_v3.json`. Steps are those of `../sentence_shape_transfer/READING.md`, with `late_read.py` in place of `shape_read.py`:

```bash
python3 examples/late_doer/late_review.py make WORK/packets
python3 examples/late_doer/late_read.py check WORK        # then setup, send, file, claude and finish
python3 examples/late_doer/late_review.py import WORK
python3 examples/late_doer/late_review.py gate            # each list's verdict, and the families for the second count
```

Nothing pinned is ever written over.
