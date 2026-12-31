# Word-pair depth: the pilot's sentences and code

Steps 3 and 4 of [WORD_PAIR_DEPTH_TEST.md](https://github.com/s243a/UnifyWeaver/blob/docs/layerwise-word-sense-projections/docs/proposals/WORD_PAIR_DEPTH_TEST.md):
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

## The pilot's run

`pair_plan.py` holds every rule and `results/pair_plan_v1.json` fixes them, with the digest of the 62 families and of
every encoded sentence. `pair_run.py` does the run. **It has only seen made-up numbers and BERTs
with random weights.** The run on the real BERT needs John's own yes.

    python3 examples/word_pair_depth/pair_plan.py                                                # check the plan
    python3 examples/word_pair_depth/pair_run.py --made-up --work DIR --out DIR/made_up.json     # known answers
    python3 examples/word_pair_depth/pair_run.py --tiny --work DIR --out DIR/tiny.json           # a random tiny BERT
    python3 examples/word_pair_depth/pair_run.py --full-size --limit 8 --work DIR --states DIR.npy --out OUT.json   # time and memory

- **The question:** the two candidates are handed to the readout. They are the two people with the other role, and it doesn't
  have to find them.
- **States:** BERT reads each sentence once. The target's state and the four people's are kept at all 13 layers.
- **Readouts:** partner, role and sense, each with the same number of projection weights, for three clue settings and three
  seeds. Rank 64 per side, and one of the two words read at layer 0, stand beside the partner readout. That is 54 fits.
- **Splits:** 39 families to fit, 8 to stop, 15 to score. Whole families only, and no score before all 54 fits are there.
- **Scores:** known wordings, new wordings and new shapes apart. Intervals come from families, never from sentences.
- **Order:** receipt, states, all 54 fits, a roster with the digest of each, then scores. Nothing is fitted after the roster.
- **Stops:** a changed plan, set, code file, input, state or fit; partner or sense away from exactly one half at layer 0; a
  report that is already there.
- **What it decides:** the clue setting, whether the comparison with sense stays confirmatory, and the size of the real test.

**Known before any BERT run: the surface gives the partner away.** A linear readout of places, small words, marks and
their order, trained on the four known frames without BERT, gets all ten frames right (ten abstract frames, not 8,112 separate
observations). That includes both new shapes, and it still does without commas and full stops. So a high partner score will say that BERT's
layers make *these sentence structures* readable, and nothing beyond syntax. The plan expected this for the known frames only.

### The real run, bounded

One process on the processor, two commands, from a clean checkout of one commit. States, work and receipt go outside it.

    python3 examples/word_pair_depth/pair_run.py --start --receipt RUN/receipt.json --states RUN/states.npy
    python3 examples/word_pair_depth/pair_run.py --receipt RUN/receipt.json --states RUN/states.npy --work RUN/work --out RUN/pair_pilot_v1.json

| | Bound | At BERT's real size, random weights, 4 cloud threads |
|---|---|---|
| Threads | 4 | 4 |
| Load before the start | at most 2.0 | |
| Free memory before the start | at least 8 GB | |
| Free disk before the start | at least 4 GB | 1.6 GB of states, under 1 GB of fits |
| Memory, at any time | 6 GB | 4.3 GB at the peak |
| Time | 180 minutes | 2.7 minutes with 8 epochs per fit; about 45 if all 54 fits took all 600 |

It downloads and installs nothing. When a bound is reached it stops, writes `incomplete.json` (why, where, what is there) and
gives no result. Going on from there needs `--resume`, which is John's to say. With random weights at the real size, partner
and sense stay at one half in every layer, as they should.

Choices made while writing the code, before any real state:

- Each layer stops at its own best epoch, because a layer at chance would otherwise stop the others early. One shared epoch
  is reported as a sensitivity check.
- One readout per clue setting, since the real test will use one setting.
- Sense has one projection for all words and a two-way choice for each word.
- If no setting meets the rule, the near clue is used and the comparison with sense is exploratory.
