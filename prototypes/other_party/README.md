# Checking the other party before Prolog lifts a sentence

A search for *companies that Boeing inspected* has a name, Boeing, and an **other party**, a company. The rules in [`../noun_rules`](../noun_rules/README.md) often find who acts on whom but take anything as the other party: "Boeing inspected the **aircraft**". This prototype checks the other party's kind first. It loads those rules and doesn't change them, and nothing uses it by default. [PLAN.md](PLAN.md) was fixed before any new sentence was read.

**Result: no gain shown.** On 387 lifts of new sentences the careful check kept 38 of 45 right ones, and still 239 of 342 false ones. The language model alone did better.

| Keeps, of the sentences that the rules lift | Right, of 45 | False, of 342 | Gain (95% interval) |
|---|---|---|---|
| **The check** (PRIMARY) | 38 (84%) | 239 (70%) | **+0.15** (−0.02 to +0.29) |
| The guess, which also believes Wikipedia's first sentence | 34 (76%) | 148 (43%) | +0.32 (+0.15 to +0.51) |
| Kind without grammar: a right kind anywhere in the sentence | 35 (78%) | 158 (46%) | +0.32 (+0.14 to +0.46) |
| Model alone (RoBERTa, trained on MNLI) | 38 (84%) | 137 (40%) | +0.44 (+0.29 to +0.55) |
| Model and the check | 32 (71%) | 100 (29%) | +0.42 (+0.25 to +0.58) |

*Gain* is the share of false lifts dropped, less the share of right lifts dropped. Dropping by chance gives 0. The interval draws whole actions.

- The check is worse than the model alone by 0.30 (0.06 to 0.51), and adds nothing shown to it: −0.03 (−0.18 to +0.11).
- The answer stays the same with the 5 unsettled lifts counted either way, and with either reader alone.
- This is about removing false lifts, given a lift. It says nothing about what the rules miss, about a ranking, or about the whole search.

**How it was tried.** 90 pairs of 34 new actions and 65 names. 3,554 sentences with the action's words were drawn by chance, the rules lifted 550 one way, and 392 of these were read, with 60 others mixed in. Two blind readers agreed on 98.7% (kappa 0.94), and a third judged the other 8. All are Claude, so they can share the same mistakes, and no person has checked them.

## What it shows

Looking back, not a test:

- **Most lifts of ordinary sentences are false.** Only 12% were right here, against 47% in the earlier sets. Those took the sentences closest in meaning to the search, and these were drawn by chance. The actions and names differ too, so this doesn't measure what the draw alone does.
- **Knowing the kind matters, and not knowing it is nearly as bad as a wrong kind:**

  | The other party | Right |
  |---|---|
  | predicted to be the right kind | 19 of 45 (42%) |
  | unknown | 19 of 232 (8%) |
  | wrong, the same name, or only a pronoun | 7 of 110 (6%) |

  So "unknown" shouldn't be trusted like "right". These shares are possible starting values for trained gates.
- **Many of the unknown ones are products and works:** "To promote the HomePod, Apple released …", "a system of dynamic metadata developed by Samsung". The direction is right, and no other party is there.
- **What it dropped wrongly:** 4 of the 7 are pledges, such as "Taiwan pledged $56 million donation to support Ukraine". The rules took the money as the other party and never reached the country.

## A rule's error depends on the other rules

John's idea, for the gates: predict the error of a *set* of rules, and keep a wrong answer apart from no answer. `sets.py` counts both on the 3,141 sentences that the earlier tests used up (all of `run/sets.txt`):

| Rules, in the order they are tried | Right | Wrong | Error | No answer |
|---|---|---|---|---|
| clause ("Nike sponsors athletes") | 95 | 134 | 59% | 279 |
| the first 7 | 105 | 144 | 58% | 269 |
| and `carried_out` ("imposed sanctions on") | 136 | 163 | 55% | 238 |
| all 12 | 152 | 174 | 53% | 222 |
| all 12, without `clause` | 59 | 49 | 45% | 316 |

These are not reruns with a rule deleted. Each row keeps the readings, found with all 12 rules, whose two rules are both in the set. *No answer* counts misses among the 375 sentences that state something.

- **Errors come mostly from one rule,** the plain clause, which also gives most right answers.
- **Some rules do nothing alone.** `name_before` ("the Iraqi invasion") reads no sentence by itself, because it finds only one side. With the others it adds 9 right and 7 wrong answers. So its gate can't be set from the rule alone.

These are sentences that the rules were partly written from, so the errors flatter them.

## Files

| File | What it does |
|---|---|
| `kinds.py` | the kind of the other party: the careful check, and the guess |
| `names.py` | what a name is, from the first sentence of its Wikipedia article |
| `party.pl` | every reading of a sentence, with the rules that gave it and the other party's kind |
| `look.py` | runs both on a set of sentences |
| `fresh.py` | the new actions, and the draw |
| `result.py` | the freeze, the readers' packets, and the count |
| `sets.py` | right, wrong and no answers for each set of rules |
| `frozen.json`, `selection.json`, `run/` | hashes, drawn ids, raw votes and results. No Wikipedia text |

## Repeating it

```
NAMES=... WNDB=... BERT_DIR=... MNLI_DIR=... python3 result.py score CAND_DIR | diff - run/result.txt
```

It stops if the code, data, models, sentences or votes differ from the frozen ones. The freeze is commit `c25f3eded`, and the votes were committed in `9f5527e02` before the count. The packets were made with `python3 -c "import result, fresh; result.packets(...)"`, because `result.py` alone doesn't know the new actions. These sentences are now used up as a test.
