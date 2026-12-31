# Rules for actions that are nouns

"The US **imposed sanctions on** Iran", "Goldman filed a **lawsuit against** Disney", "the **Iraqi invasion** of Kuwait". [who_did_what](../who_did_what/README.md) showed that Prolog leaves most right sentences unanswered. Often the action word is there as a noun, and no rule finds both sides. Five new rules were written from 108 such misses.

**They are an experiment, and nothing uses them by default.** [`rules.pl`](rules.pl) here is a copy of [`fallback_rules/rules.pl`](../fallback_rules/rules.pl) with rules 8 to 12 added. The original is unchanged. What the new rules find are candidates for a ranking and not facts that the sentence asserts.

| Rule | Reads | Must not read |
|---|---|---|
| 8 `carried_out` | France **imposed** sanctions on Iran; sanctions **imposed by** France | France **condemned** the sanctions on Iran |
| 9 `name_before` | the **Iraqi** invasion of Kuwait; the **Saudi-led** blockade | the **brutal** invasion of Kuwait; the **Iran** sanctions |
| 10 `received` | Kenya **received** loans from Japan: Japan lends | Kenya **described** loans from Japan |
| 11 `its_own` | Oman ended **its** blockade of Qatar | Oman ended **my** blockade |
| 12 `unit_of` | Mint is an owned **subsidiary of** Acme | an owned **friend of** Acme |

An action that wasn't carried out ("would not impose", "neither joined") no longer counts. Writing the rules also showed a mistake in the original: "the US" is read as the pronoun "us". Only this copy has the fix.

## Tried on new sentences

30 new actions, such as *embargo*, *tariff* and *siege*, in 40 pairs with 32 names, and 774 Wikipedia sentences. The rules, the sentences and what is counted were fixed at commit `3abf39f5f` before anyone read a sentence (`frozen.json`). Two blind readers agreed on 98.1% (kappa 0.92), and a third settled 22. All are Claude, and no person has checked them.

| *match*, or *partial* when only the kind of the other side differs | Old rules | New rules |
|---|---|---|
| **The action is a noun:** 57 statements in one direction | | |
| read right | 4 | **12** |
| of those, a full *match* | 2 | 9 |
| read the wrong way round | 0 | 0 |
| unread | 53 | 45 |
| matched in 410 sentences that state neither | 8 | **27** |
| of those, a full *match* | 5 | 17 |
| **All 96 statements,** nouns and verbs | | |
| read right | 23 | 33 |
| read the wrong way round | 1 | 1 |
| matched in 664 sentences that state neither | 82 | 102 |

The share of noun statements read right grew by 14 points (95% interval 6 to 21, drawn by action).

**So the new rules read more of the statements about new actions, under these labels, at a larger cost in false matches.** Four in five noun statements stay unread, and the new matches bring more false ones (19) than right ones (8). This is about how much Prolog reads, and it shows no gain in a ranking. On the sentences the rules came from, the answers went from 77 to 116 of 273, which flatters them.

**What the 20 new false matches are,** looking back:

- **The other party is of another kind (7).** "NASA awarded the launch contract to SpaceX" for *companies* that did. The direction is right.
- **No other party is named (5).** "The first Italian customs tariff": "customs" was taken for one.
- **Misread or not carried out (8).** "A former Tesla employee filed a complaint" was read as Tesla complaining. "Came under pressure to place an embargo" doesn't say that anyone did.

**What stays unread:** a side named in another part of the sentence ("strikes inside Russia" after "Ukraine"), verbs not on the list ("declared", "approved" an embargo), and lands given only by a city ("besieged Mariupol").

## Where the rules overreach

dot found these by reading the rules, not the test. None is repaired yet, so that the copy stays the measured one.

| Rule | Reads too much |
|---|---|
| 8 `carried_out` | "France **offered** loans", "**ordered** sanctions": nobody has lent or imposed anything yet |
| 9 `name_before` | "the **Ukrainian** evacuation by Russia": the adjective names whom it happened to, and Russia acts |
| 10 `received` | "received **news** of the invasion from France": the sender didn't invade |
| 11 `its_own` | "France described **its** blockade": "its" can mean somebody else |
| 12 `unit_of` | "a **sanctioned** subsidiary of Acme": Acme didn't sanction it. Only owning and controlling should count |

## What follows

- **First, check the other party** (tried since, with no gain shown: [other_party](../other_party/README.md)). In 12 of the 20 new false matches it is missing or of the wrong kind. A known wrong kind, or no named party, should keep a sentence from being lifted. An unknown kind should stay unknown: spaCy's ORG alone doesn't say that something is a company.
- **Repair the table above,** with an example for each that must not match.
- **Then train a gate,** if these simple checks leave something to learn.
- These sentences are used up as a test. Repairs need new ones.

## Files

| File | What it does |
|---|---|
| `pairs.py`, `pairs.json`, `counts.json` | the new actions and names, and their 20 closest sentences with the action's words |
| `rules.pl` | the measured rules, byte for byte |
| `check.py` | the freeze, the readers' packets, and the count |
| `frozen.json`, `receipt.json` | hashes of the inputs before the readers started, and of the recorded run |
| `run/` | ids, raw votes, both answers for every sentence, and the result. No Wikipedia text |

## Repeating it

```
BERT_DIR=... python3 check.py score CAND_DIR run/votes.json answers.json | diff - run/result.txt
```

`frozen.json` holds the hashes of both rule files, the pairs, the codebook and all 774 texts, and `check.py` stops on anything else. `receipt.json` holds the hashes of the raw votes, the answers, the result, the freeze itself and the two files that changed after it. A repeat needs those to match too: other votes are refused before they are read, and other answers before they are written. The run itself was made at `a6db61c72`.

The two files:

- `check.py` got an import line at `a6db61c72`, because it couldn't find a neighbouring module. The readers had answered by then, and nothing had been counted. Later changes made it use the copy of the rules and check the receipt.
- `from_spacy.py` is the original again. The one line it had gained, which marks words such as "Iraqi", is now in `check.py`.

After both, the answers and the result are the same byte for byte. The versions of spaCy and its English model weren't recorded in the freeze. They were the ones in `../who_did_what/frozen.json`, read from the same environment.
