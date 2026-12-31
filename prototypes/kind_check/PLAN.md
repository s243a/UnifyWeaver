# Plan: who did it to whom, and is the other party the right kind?

Written before any sentence of the test was read by a person or a judge, and before anything was scored. Prototype, opt-in, not wired into anything.

## The question

The last test ([../direction_check](../direction_check)) showed that Prolog's direction helps a language model to judge a statement such as "Rome beat at least one of the countries". It halved the reversed statements that got through. But most wrong statements aren't reversed. They are wrong both ways round, often because the other party is no country at all: "Rome beat the plague".

Prolog says which word is the other party, and [../other_party](../other_party) says what kind of thing it is. In the last test that lowered the log loss by a further 0.0094, but it was printed for description only. **This test makes it the main question, on actions that no test has used.**

## The arms

One item is a sentence with one of its two statements. Every arm is a sum of a few signs (`kind_arms.py`):

| Arm | Signs |
|---|---|
| `model` | the model's score of the statement and of the reverse, and how far ahead the statement is |
| `direction` | and whether Prolog reads this direction, the reverse, or both |
| `anywhere` | `direction`, and whether any phrase but X in the sentence is of the right kind |
| `kind` | `direction`, and what is known of the party that Prolog reads in this direction: right, likely, doubtful or wrong |
| `both` | `anywhere` and `kind` |

`anywhere` is the cheap rival. It uses the same list of kinds, but no grammar to say which phrase is the other party. The rules, the kinds, the codebook and the model are the ones of the earlier tests, unchanged.

## Practice

The 9,002 sentences of ../topic_gates and ../direction_check, with labels that are used up. Trained on some actions, tried on the others (`python3 kind_arms.py try`), 17,886 statements: 1,440 right, 1,411 the wrong way round and 15,035 others.

| Arm | Log loss | Reversed ones accepted when 90% of the right are kept | Others accepted |
|---|---|---|---|
| `model` | 0.1862 | 11.3% | 26.3% |
| `direction` | 0.1791 | 6.0% | 24.9% |
| `anywhere` | 0.1733 | 6.8% | 23.2% |
| `kind` | 0.1679 | 5.2% | 21.8% |
| `both` | 0.1662 | 6.2% | 21.9% |

- `kind` over `direction`: 0.0112 lower (0.0082 to 0.0144).
- `both` over `anywhere`: 0.0071 lower (0.0047 to 0.0096).
- `direction` over `model`: 0.0070 lower (0.0052 to 0.0089).

These are exploratory: I looked at several ways to write the signs on the same sentences and kept a simple one.

| What is known of the party that Prolog reads | Statements | Right |
|---|---|---|
| right kind | 669 | 55% |
| likely the right kind | 391 | 31% |
| open | 2,779 | 13% |
| doubtful | 2,598 | 9% |
| wrong kind | 3,500 | 8% |

The numbers of every arm and its cutoff are fixed in `run/trained.json`, from practice alone. The cutoff keeps 90% of the right statements of practice.

## New actions, new sentences

**192 actions** (`kind_actions.py`), written before any sentence with them was looked at: 72 between countries, 57 between companies and 63 between organizations. I wrote 229 and took out 37 before the search: 28 that share a word with one of the 552 earlier actions, and the rest because they read the same both ways round ("clashed with"). The list is fixed. Ten actions had no reading left and dropped out. No word of the new actions' patterns that occurs in these sentences belongs to an earlier action (`run/flow.json`).

| | Sentences, counted once for each action they were found for |
|---|---|
| Found by ../topic_gates' steps with a new seed (`kind_harvest.py`) | 16,210 |
| Prolog reads something in them | 3,404 (21%) |
| and nobody judged them | 3,374 |
| left once paragraphs and texts of practice, or of another action, are out (222) | 3,152 |
| up to 18 of each action, drawn by a hash | **2,132, of 182 actions** |

- **Every sentence has a reading by Prolog.** For the others nothing is tested.
- Sentences that an earlier test judged are out, by id and by text, and so are the paragraphs and texts of practice. Each paragraph and each text counts once.
- No score and no label chose a sentence.

## Judging

As before: two Claude readers, blind to each other, to Prolog's readings, to the kinds and to every score, with the unchanged codebook of [../who_did_what](../who_did_what). A third reads what they disagree on or can't tell. Per direction, two of three decide. Unsure statements are left out of every arm.

The codebook asks for the kind of the other party too, since the statement names it ("at least one of the countries"). So `kind` measures something that the readers were asked for, and the model was as well.

## What is counted

All by log loss, 95% intervals from drawing whole actions again 10,000 times.

1. **FIRST, the one main question:** `kind` over `direction`. It helps when the interval is above 0, harms when below, and is inconclusive otherwise.
2. **SECOND, planned but not corrected:** `both` over `anywhere`, read the same way. Is it worth knowing which phrase is the other party, or is it enough that something of the right kind stands in the sentence?
3. **THIRD, planned but not corrected:** `direction` over `model`. The last test found this on actions seen in practice. Does it hold on new ones?
4. **At the cutoffs from practice, estimates with no verdict:** the share accepted of the others, of those the wrong way round and of the right ones, `kind` against `direction` and against `model`. All three are always given together.

**What it can show.** Actions that differ as much as in practice would leave an interval of about ±0.006 around FIRST, so a gain as large as in practice should show. With fewer than 100 right statements or 40 actions, everything is inconclusive.

For description only: `anywhere` over `direction`, `kind` over `model`, FIRST in each of the three groups of actions, where Prolog reads the statement, with each sentence weighed by how many it was drawn from, and without the action that gains most, and how often a party of each kind is right.

## Locks

Those of ../direction_check (`kind_result.py`): the code, the readings, the scores, the trained numbers, each sentence's text, the other folders, the packages and the models are frozen and committed before a reader starts. Before that, the texts of practice must be exactly the ones that the last two tests froze, and the training must come out the same from them. Packets are only made with the readers' instructions and the unchanged codebook beside them. The votes are committed before the score. It is scored once, and a repeat must give the same text.

## What it can't show

- Anything about sentences that Prolog doesn't read, or about search order.
- Whether a person would agree. Claude writes the rules and the actions and judges the sentences, and no person checks them.
- Whether a larger model would know the kinds by itself.

No Wikipedia sentence is in this folder. The readings hold single words of them.
