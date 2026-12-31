# Word-pair depth: the pilot's sentences

Step 3 of [WORD_PAIR_DEPTH_TEST.md](https://github.com/s243a/UnifyWeaver/blob/docs/layerwise-word-sense-projections/docs/proposals/WORD_PAIR_DEPTH_TEST.md):
do BERT's higher layers say more about *who did something with whom* than about one word's sense?
**No BERT has run on these sentences.** They are for the pilot only and may not enter the real test.

> In the old lighthouse on sunday we kept shivering because it was so COOL, and the nurse, after the baker was thanked by the coach, thanked the pilot.

| | Families | Sentences |
|---|---|---|
| Train | 40 | 3,840 |
| Pick the epoch | 8 | 768 |
| Score | 16 | 3,840 |

A family is one line of `pair_pool_v1.txt`: a word with two senses, a verb, four people and four clues.
`pair_pool.py` fills in the rest: 2 senses, 3 settings of the clue, 4 frames (10 in a scored family) and
4 ways for the people to trade places. Scored families share no person, verb or place text with the others. Kinds of scene (a game, a camp) and
plain reasons (*because it was so*) do recur. No opening clause comes from the earlier word-sense pools.

**The three clue settings use one shared scene.** Near and far hold the same words, and only the place phrase
moves between the clue and its reason. The third setting puts a clue that says less in the far place.
All six openings of a family have the same number of WordPieces, so nothing after them moves.

## Checks

    python3 examples/word_pair_depth/pair_pool.py             # rules, counts and balance
    python3 examples/word_pair_depth/pair_review.py gate claude

The balance check takes the actual ordered input of layer 0 (names and places of the asker and of both
candidates, in both orders) for all four askers, in every split and every clue setting. The best possible rule on it is right
exactly half the time, for the partner and for the sense. Frame plus places gives the partner every time, which
is why the pilot also needs the surface-only baseline and the two new shapes.

Who did it and whom it was done to is *not* balanced against the places: in the active frames places 1 and 3 do it,
in the passive ones 2 and 4. Role is a secondary result and needs its own position baseline.

## Blind reading

Readers see 448 sentences, 6 or 10 of each family, and answer who the partner is, what the word means and whether
the wording is natural. A family stays only if every answer is right and nothing is called awkward.

- **Claude:** every partner question was answered correctly in every round. The first round found 32 families with an
  awkward opening, often a pronoun ahead of its noun, or an unclear sense. After rewording and reading the new sentences again,
  63 of 64 pass. `hard/camp` doesn't. The readers were separate sessions given only their sheet, but at least one also had
  general project notes that mention word-sense tests. It had no answers.
- **Gemini** (Dec 30): every partner answer right, one "cannot tell" on a sense, in `wicked/costumes`. It called all
  448 sentences natural, so the check for awkward wording rests on Claude's readers. It didn't name its version.
  `pair_packets_v1.json` pins the pool, the six files as posted and the answer key, and
  `pair_packets.py` refuses an import when any of them has changed.

Only these 448 sentences are read, not all 8,448. They cover every opening clause and every frame.

**The set, fixed on Dec 30 before any BERT run** (`pair_set.py`, `pair_set_v1.json`): 62 families and 8,112 sentences.
`hard/camp` (scored) and `wicked/costumes` (trained) are out, both for an opening clause.

| | Train | Pick the epoch | Score |
|---|---|---|---|
| Families | 39 | 8 | 15 |
| Fewest allowed | 34 | 6 | 13 |

The 15 scored families hold 15 different sense words, each also trained. The balance check still gives exactly one half.

**Fixed before Gemini's answers:** a family that fails either reader leaves as a whole, and nothing is repaired or
replaced after that. The pilot goes on with at least 34 families to train, 6 to pick the epoch and 13 to score,
every scored word also trained, and the balance check repeated on what stays. Otherwise John decides.

Changed from the plan: the opening clauses share a scene (above), *funny* (unwell) was dropped because readers
found it odd and *hard* (difficult or firm) takes its place, and the second new shape says *standing near* and not *beside*.
