# Role and voice pairs: what the readers disputed

Audit trail for [`role_voice_pairs.pl`](role_voice_pairs.pl). The author and all the readers were Claude sessions. **No person and no other model family has checked the set yet, so don't call it frozen or human-labelled.**

| Reader | Read | Saw |
|---|---|---|
| 1, 2 | All 117 pairs of the first version | Sentences and rules, shuffled, each in its own order |
| 3 | The 2 replaced pairs, and who did what in the 113 sentences then in the file | Sentences only |
| 4, 5 | The 13 pairs added or changed after dot's review, among 20 others | Sentences and the rules as they are now |

[`role_voice_pairs_readings.tsv`](role_voice_pairs_readings.tsv) has one row per pair, with answers as forward/backward. An empty cell means that the reader didn't read that version of the pair. Readers 1 and 2 used rules 1 to 4 in an earlier, shorter wording.

## Two pairs, both replaced

| First version | Author | Reader 1 | Reader 2 | Why it was disputed | Now |
|---|---|---|---|---|---|
| "If the dog chased the cat, the cat ran home." / "The cat ran home." | open/open | open/yes | open/yes | Backward is `yes` if "if" claims no link between the two, and `open` if it does | Sentence 2 is "The cat did not run home.": open/open either way |
| "The dog managed to catch the cat." / "The dog caught the cat." | yes/open | yes/open | yes/yes | Does "managed" claim effort, or only hint at it? | Sentence 2 is "The dog did not catch the cat.": no/no either way |

## Four sentences where reader 3 saw other events

| Sentence | The file | Reader 3 | Decision |
|---|---|---|---|
| The dog did not chase the cat because the guard shouted. (second reading) | The shout is not claimed | The shout is claimed | **Kept.** "Not because he shouted" fits a guard who never shouted |
| The nurse did not help the baker because the guard shouted. (second reading) | The shout is not claimed | The shout is claimed | **Kept**, for the same reason |
| The dog chased the cat before the rain started. | Rain is the `theme` of *start* | Rain is the one who starts | **Kept.** Rain isn't acting on purpose, and nothing here compares it |
| The rain started after the dog chased the cat. | Rain is the `theme` of *start* | Rain is the one who starts | **Kept**, for the same reason |

The author made these decisions, so a person or another model should look at them.

## Notes on pairs where everyone agreed

- **`before_and_after`:** two readers note that "before the rain started" can be said even if it never rained. The file takes both halves as claimed.
- **`undated_not_and_monday`, `undated_not_and_not_monday`, `never_and_undated_not`:** in everyday talk "did not chase" can mean "never chased". Rule 2 settles it here.
- **`did_not_know_...`:** `yes` rests on rule 4, that "know" takes what is known as fact even when negated.
- **`meet_swap`:** "met" can also mean collecting someone on arrival, which goes one way.
- **Not read for events:** the three sentences added later ("never chased", and the two with "but not because").
