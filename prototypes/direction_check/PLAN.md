# Plan: Prolog as a check on who did it to whom

Written before any sentence of the test was read by a person or a judge, and before anything was scored. Prototype, opt-in, not wired into anything.

## The question

A language model is good at saying whether a sentence supports a statement, but it often also accepts the statement turned round: "Rome beat at least one of the countries" for a sentence in which Rome was beaten. An earlier test ([../other_wordings](../other_wordings)) found that the model accepted 47 of 69 reversed statements and Prolog none.

That test was too easy on Prolog in two ways. Its sentences were picked for having a name on each side of one verb, and the model was asked about one statement at a time. **A model can check itself: ask it about both statements and compare.** So the fair question is whether Prolog still adds something after that.

## The arms

One item is a sentence with one of its two statements, "X beat at least one of the countries" or the reverse. Every arm is a sum of a few signs (`direction_arms.py`):

| Arm | Signs |
|---|---|
| `one` | the model's score of the statement |
| `model` | and its score of the reverse, and how far ahead the statement is |
| `order` | and plain word order: who stands before the verb, turned round by "by" or "was" |
| `prolog` | `model`, and whether Prolog reads this direction, the reverse, or both |
| `all` | `order` and `prolog` |
| `kinds` | `prolog`, and whether the other party is of the right kind |

`order` is there because a rule about word order is far cheaper than a grammar. The rules, the codebook and the model are the ones of the earlier tests, unchanged.

## Practice

The 5,993 sentences of [../topic_gates](../topic_gates), with labels that are used up. Trained on some actions, tried on the others (`python3 direction_arms.py try`), 11,914 statements, 967 right and 943 the wrong way round:

| Arm | Log loss | Of those the wrong way round, accepted when 90% of the right are kept |
|---|---|---|
| `one` | 0.1993 | 25.6% |
| `model` | 0.1894 | 12.5% |
| `order` | 0.1866 | 10.4% |
| `prolog` | 0.1817 | 6.8% |
| `all` | 0.1818 | 6.7% |
| `kinds` | 0.1713 | 6.6% |

`prolog` over `model`: 0.0077 lower (0.0055 to 0.0100). `all` over `order`: 0.0048 lower (0.0028 to 0.0067). These are exploratory.

The numbers of every arm and its cutoff are fixed in `run/trained.json`, from practice alone. The cutoff keeps 90% of the right statements of practice.

## New sentences

**3,009 sentences of 398 actions**, which ../topic_gates found and Prolog read but nobody judged. No label and no score chose them (`direction_draw.py`, counts in `run/flow.json`):

| | Sentences, counted once for each action they were found for |
|---|---|
| Found for ../topic_gates, for its practice and its test | 58,510 |
| Prolog reads something in them | 13,652 (23%) |
| and nobody judged them | 7,572 |
| left once paragraphs and texts of practice, or of another action, are out (488) | 7,084 |
| up to 9 of each action, drawn by a hash | 3,009 |

- **Every sentence has a reading by Prolog.** The 77% without one aren't tested at all, so nothing here holds for them, or for Wikipedia as a whole.
- **The sentences are new, but the actions aren't.** Each of them has sentences in practice. No sign knows a word, which leaves little to leak, but it doesn't prove that the check works for new actions, and no such claim will be made. The list of 398 is fixed.
- The rarer rules were drawn first for ../topic_gates, so what is left holds more plain clauses than a fresh draw. FIRST is also printed with each sentence weighed by how many it was drawn from, which speaks for those 7,084 only.

## Judging

As in ../topic_gates: two Claude readers, blind to each other, to Prolog's readings, to the word order and to every score, with the unchanged codebook of [../who_did_what](../who_did_what). A third reads what they disagree on or can't tell. Per direction, two of three decide. Unsure statements are left out of every arm.

## What is counted

All by log loss, 95% intervals from drawing whole actions again 10,000 times.

1. **FIRST, the one main question:** `prolog` over `model`. It helps when the interval is above 0, harms when below, and is inconclusive otherwise.
2. **SECOND, planned but not corrected for being another one:** `all` over `order`, read the same way: does the grammar add to plain word order?
3. **THIRD**, an estimate with no verdict: at the fixed cutoffs, the share of statements the wrong way round that are accepted, with Prolog less without, and the same for the right ones. Both are always given together, since the cutoffs of two arms won't keep exactly the same share of right ones. FIRST also counts statements that are wrong both ways round, so a gain there needn't mean fewer reversals; THIRD and the sentences with exactly one right way say that.

With fewer than 100 right statements, 100 the wrong way round or 40 actions, everything is inconclusive.

For description only: the other arms, the kind of the other party, the actions that only the test of ../topic_gates had (from its two committed lists), the weighed gain, the sentences where exactly one way round is right (how often the model, word order and Prolog get it, with a wrong reading, a double reading and no reading kept apart), and FIRST without the action that gains most.

## Locks

Those of ../topic_gates (`direction_result.py`): the code, the readings, the scores, the trained numbers, each sentence's text, the other folders, the packages and the models are frozen and committed before a reader starts. Before that, the texts of ../topic_gates must be exactly the ones it froze, and the word order of practice and the trained numbers must come out the same from them. Packets are only made with the readers' instructions and the unchanged codebook beside them. The votes are committed before the score. It is scored once, and a repeat must give the same text.

## What it can't show

- Anything about search order. Earlier tests found no clear gain there.
- Whether a person would agree. Claude writes the rules and judges the sentences, and no person checks them.
- Whether a larger model would need Prolog at all.

No Wikipedia sentence is in this folder. The readings hold single words of them.
