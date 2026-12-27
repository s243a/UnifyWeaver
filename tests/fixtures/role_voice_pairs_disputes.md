# Role and voice pairs: what the readers disputed

Audit trail for [`role_voice_pairs.pl`](role_voice_pairs.pl). The author and readers 1 to 5 were Claude sessions. Gemini read the whole set on Dec 26, 2026. **No person has checked it, so don't call it human-labelled.**

| Reader | Read | Saw |
|---|---|---|
| 1, 2 | All 117 pairs of the first version | Sentences and rules, shuffled, each in its own order |
| 3 | The 2 replaced pairs, and who did what in the 113 sentences then in the file | Sentences only |
| 4, 5 | The 13 pairs added or changed after dot's review, among 20 others | Sentences and the rules as they are now |
| Gemini | All 127 pairs, and questions on the 4 event disputes and the 3 sentences added later | Sentences and the rules as they are now, shuffled. John ran it; it named itself only "Gemini" |

[`role_voice_pairs_readings.tsv`](role_voice_pairs_readings.tsv) has one row per pair, with answers as forward/backward. An empty cell means that the reader didn't read that version of the pair. Readers 1 and 2 used rules 1 to 4 in an earlier, shorter wording.

## One pair where Gemini disagrees

Gemini gave the same answers on 126 of 127 pairs.

| Pair | The file | Gemini | Decision |
|---|---|---|---|
| `unclear_it_dog`: "The dog chased the cat because it was hungry." / "The dog was hungry." | depends/open | yes/open, "assuming it refers to the dog" | **Kept.** "It" can be the cat. Gemini says so itself on the sister pair, "The cat was hungry.", which it answers depends/open like the file |

## When something is scored on the set

dot set these rules on Dec 26, 2026, before anything was scored:

- Fix the set's digest, the scoring rules and the denominators first.
- Keep all 127 pairs in the record. That is 254 directions: 244 with one answer, and 10 `depends`. Report the two kinds apart.
- Also report the `depends` score without `unclear_it_dog`. Its backward answer, `open`, stays in the 244.
- Report by group and by scene. Repeated pairs aren't independent samples.
- First scored on Dec 26, 2026, after the digest was fixed: [role and voice scoring](../../prototypes/role_voice_scoring/README.md).
- The answers are public. Something built by looking at them gets a regression check here, not a test on unseen sentences.

## Two pairs, both replaced

| First version | Author | Reader 1 | Reader 2 | Why it was disputed | Now |
|---|---|---|---|---|---|
| "If the dog chased the cat, the cat ran home." / "The cat ran home." | open/open | open/yes | open/yes | Backward is `yes` if "if" claims no link between the two, and `open` if it does | Sentence 2 is "The cat did not run home.": open/open either way |
| "The dog managed to catch the cat." / "The dog caught the cat." | yes/open | yes/open | yes/yes | Does "managed" claim effort, or only hint at it? | Sentence 2 is "The dog did not catch the cat.": no/no either way |

## Four sentences where reader 3 saw other events

Gemini was asked about each one and sided with the file on all four.

| Sentence | The file | Reader 3 | Decision |
|---|---|---|---|
| The dog did not chase the cat because the guard shouted. (second reading) | The shout is not claimed | The shout is claimed | **Kept.** "Not because he shouted" fits a guard who never shouted |
| The nurse did not help the baker because the guard shouted. (second reading) | The shout is not claimed | The shout is claimed | **Kept**, for the same reason |
| The dog chased the cat before the rain started. | Rain is the `theme` of *start* | Rain is the one who starts | **Kept.** Rain isn't acting on purpose, and nothing here compares it |
| The rain started after the dog chased the cat. | Rain is the `theme` of *start* | Rain is the one who starts | **Kept**, for the same reason |

The author made these decisions before Gemini was asked.

## Notes on pairs where everyone agreed

- **`before_and_after`:** two readers note that "before the rain started" can be said even if it never rained. The file takes both halves as claimed.
- **`undated_not_and_monday`, `undated_not_and_not_monday`, `never_and_undated_not`:** in everyday talk "did not chase" can mean "never chased". Rule 2 settles it here.
- **`did_not_know_...`:** `yes` rests on rule 4, that "know" takes what is known as fact even when negated.
- **`meet_swap`:** "met" can also mean collecting someone on arrival, which goes one way.
- **The three sentences added later** ("never chased", and the two with "but not because"): only Gemini has read them for events, and it matches the file.
- **`said_voice`:** Gemini notes that it's arguable if reported speech has to keep the exact wording. The file takes it as the content of what was said.
