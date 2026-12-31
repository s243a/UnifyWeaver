# Direction and the kind of the other party, on new actions

A language model says that a sentence supports a statement such as "X kidnapped people from at least one of the countries". Prolog's grammar can add two things: who did it to whom, and whether the other party is a country at all. Do both help, on actions that no test has used? Prototype, opt-in, not wired into anything. [PLAN.md](PLAN.md) was written before any new sentence was judged.

## The answer

**Yes, in this sample: new sentences that Prolog reads.** Tested once, on 2,132 sentences of 182 new actions. Each gives two statements, one for each way round, so 4,264. The readers were unsure of 34, which are left out. Of the 4,230 scored, 189 are right, 187 are the wrong way round, and 3,854 are other wrong statements ("the others"). Nearly all of those sentences support neither way round. For 18 the readers were unsure of the reverse.

| | Right accepted | Reversed accepted | Others accepted | Log loss |
|---|---|---|---|---|
| The model, comparing both ways (`model`) | 85.2% | 12.8% | 23.5% | 0.1313 |
| and Prolog's direction (`direction`) | 84.7% | 3.7% | 21.7% | 0.1261 |
| **and how well the party that Prolog reads fits** (`kind`) | 84.7% | 3.7% | **18.8%** | 0.1210 |
| direction, and the right kind anywhere in the sentence (`anywhere`) | 86.2% | 4.8% | 19.6% | 0.1203 |
| direction, and both of these (`both`) | 84.7% | 4.8% | 18.3% | 0.1183 |

The cutoffs were fixed in practice, before the test.

1. **FIRST, the one main question: it helps.** How well the party fits, over direction, lowers the log loss by 0.0051 (0.0012 to 0.0089).
2. **SECOND, planned, not corrected: inconclusive.** Over direction and the cheap rival, it lowers the log loss by 0.0020 (-0.0013 to 0.0051). The rival also has Prolog's direction. Its extra sign only asks whether anything of the right kind stands in the sentence, and needs no grammar for that.
3. **THIRD, planned, not corrected: it helps.** Prolog's direction, over the model that compares both ways, lowers the log loss by 0.0052 (0.0024 to 0.0079). [The last test](../direction_check/README.md) found this on known actions. Here the actions are new, and the numbers were trained again.

## What it means

- **Evidence about the kind helps, also the coarse sign for anywhere in the sentence.** That it helps more to let the grammar pick the party isn't established. Over direction the coarse sign gains 0.0058 (0.0030 to 0.0086), for description only. That is a similar number, not a proof that the two are equal, and `kind` also marks a self-match or an unresolved party.
- **Direction holds on new actions, but this test can't say that it takes a grammar.** It had no arm with plain word order. The last one did, and there the grammar's own gain over it was inconclusive.
- **The two fix different mistakes.** Direction takes away reversed statements, 12.8% to 3.7%. The kind takes away others, 21.7% to 18.8%, and leaves the rates for the reversed and the right ones unchanged, though not always the same statements.
- **A yes is still mostly wrong here.** 18.8% of the 3,854 others is about 725 statements, against 160 right ones accepted. The check helps the model and doesn't make its yes safe.

For description only: 38.6% of statements are right where the party read is surely of the right kind, 22.4% where it is likely, 7.8% where Prolog leaves it open, 7.3% where it is doubtful and 4.4% where it is wrong. FIRST is +0.0053 (0.0013 to 0.0092) without the three actions that share a word with an earlier one, +0.0047 without the action that gains most, and +0.0036 with each sentence weighed by how many it was drawn from. It is clear among countries, and too close to call among companies and organizations.

## Its limits

- **Only sentences that Prolog reads,** 3,404 of the 16,210 found (21%). That is a share of the candidates that were harvested, not of Wikipedia.
- **Only statements that name a kind.** The statement says "one of the countries", so a sentence about something else can't support it. A gain here isn't a better understanding of the sentence in general.
- The kinds come from lists and Wikipedia's first sentences, and an unknown name counts as doubtful or open.
- It says nothing about search order. Earlier tests found no clear gain there.
- The rules and the list of actions were written, and the sentences judged, by Claude, and no person has checked them. The two readers agreed on 97.0% (kappa 0.83), and a third read the other 71. All 11 readers said that they wrote every line by hand (`run/attested.json`).
- The test is used up. A changed rule or cutoff needs new sentences.

## Files

| File | What it does |
|---|---|
| `kind_actions.py` | the new actions, and the check that they don't meet the earlier ones |
| `kind_harvest.py` | finds, reads, draws and scores the new sentences |
| `kind_arms.py` | the signs, the training and the practice table |
| `kind_readers.py` | the packets for the readers, and their votes |
| `HOW.md` | what the readers were told, beside `../who_did_what/codebook.md` |
| `kind_result.py` | the freeze, the locks and the one score |
| `run/result.txt` | the result as it was printed |

No Wikipedia sentence is in this folder. The readings hold single words of them.
