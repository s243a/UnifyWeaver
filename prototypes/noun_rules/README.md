# Rules for actions that are nouns

"The US **imposed sanctions on** Iran", "Goldman filed a **lawsuit against** Disney", "the **Iraqi invasion** of Kuwait". [who_did_what](../who_did_what/README.md) showed that Prolog leaves most right sentences unanswered. Often the action word is there as a noun, and no rule finds both sides. Five new rules in [`fallback_rules/rules.pl`](../fallback_rules/rules.pl) were written from 108 such misses.

| Rule | Reads | Must not read |
|---|---|---|
| 8 `carried_out` | France **imposed** sanctions on Iran; sanctions **imposed by** France | France **condemned** the sanctions on Iran |
| 9 `name_before` | the **Iraqi** invasion of Kuwait; the **Saudi-led** blockade | the **brutal** invasion of Kuwait; the **Iran** sanctions |
| 10 `received` | Kenya **received** loans from Japan: Japan lends | Kenya **described** loans from Japan |
| 11 `its_own` | Oman ended **its** blockade of Qatar | Oman ended **my** blockade |
| 12 `unit_of` | Mint is an owned **subsidiary of** Acme | an owned **friend of** Acme |

An action that wasn't carried out ("would not impose", "neither joined") no longer counts. Writing the rules also showed an old mistake: "the US" was read as the pronoun "us".

## Tried on new sentences

30 new actions, such as *embargo*, *tariff* and *siege*, with 40 names and 774 Wikipedia sentences. The rules, the sentences and what is counted were fixed at commit `3abf39f5f` before anyone read a sentence (`frozen.json`). Two blind readers agreed on 98.1% (kappa 0.92), and a third settled 22. All are Claude, and no person has checked them.

| | Old rules | New rules |
|---|---|---|
| **The action is a noun:** 57 statements in one direction | | |
| read right | 4 | **12** |
| read the wrong way round | 0 | 0 |
| unread | 53 | 45 |
| matched in 410 sentences that state neither | 8 | **27** |
| **All 96 statements,** nouns and verbs | | |
| read right | 23 | 33 |
| read the wrong way round | 1 | 1 |
| matched in 664 sentences that state neither | 82 | 102 |

The share of noun statements read right grew by 14 points (95% interval 6 to 21, drawn by action).

**So the rules generalize, but they are far from enough.** Four in five noun statements stay unread, and the new matches bring more false ones (19) than right ones (8). On the sentences the rules came from, the answers went from 77 to 116 of 273, which flatters them.

**What the 20 new false matches are,** looking back:

- **The other party is of another kind (7).** "NASA awarded the launch contract to SpaceX" for *companies* that did. The direction is right.
- **No other party is named (5).** "The first Italian customs tariff": "customs" was taken for one.
- **Misread or not carried out (8).** "A former Tesla employee filed a complaint" was read as Tesla complaining. "Came under pressure to place an embargo" doesn't say that anyone did.

**What stays unread:** a side named in another part of the sentence ("strikes inside Russia" after "Ukraine"), verbs not on the list ("declared", "approved" an embargo), and lands given only by a city ("besieged Mariupol").

## What follows

- In 12 of the 20 new false matches the other party is missing or of the wrong kind. Checking the kind of a name (company, country, person) is the clearest next repair.
- A trained gate could weigh an answer by the rule that gave it and by the kind of the other side. That is an idea and hasn't been tried.
- These sentences are used up as a test. Repairs need new ones.
- The scores of `who_did_what` and `other_wordings` were made with the rules before this change. Their `freeze.py` stops on the new `rules.pl`, so repeat them at their own commits.

## Files

| File | What it does |
|---|---|
| `pairs.py`, `pairs.json`, `counts.json` | the new actions and names, and their 20 closest sentences with the action's words |
| `check.py` | the freeze, the readers' packets, and the count |
| `run/` | ids, raw votes, both answers for every sentence, and the result. No Wikipedia text |

`check.py` got one import line after the freeze, because it couldn't find a neighbouring module. The readers had answered by then, and nothing had been counted. Rules, sentences and counting are unchanged.
