# Plan: check the other party before Prolog lifts a sentence

Written before any new sentence was read, and changed twice after dot's reviews, also before. The question: when a rule in [`../noun_rules/rules.pl`](../noun_rules/rules.pl) says who did what, does checking the **other** party keep the right answers and drop the false ones?

## The check

For "companies that Boeing inspected", Boeing is the searched name and a company is the other party. Prolog gives every reading of the sentence, and the check looks at the other party of each:

| The other party | What happens |
|---|---|
| is the kind that was asked for | the sentence can be lifted |
| can hardly be that kind: "inspected the **aircraft**" | Prolog goes on to its next reading |
| is the searched name again | Prolog goes on to its next reading |
| is only a pronoun: "inspected **it**" | nobody knows yet whom it means, so Prolog goes on to its next reading |
| can't be told | the sentence can still be lifted, marked **unknown** |

It only withholds a lift. It never adds one, never turns one round, and never counts against a sentence.

`kinds.py` has two versions, both fixed now:

- **The check (PRIMARY)** is a careful heuristic, not an infallible one: WordNet can miss what a word means in its sentence. *Wrong* is only an amount or a date, a common noun that WordNet gives no meaning that could fit, or a country where a company or a body is asked for. Names are hardly ever wrong. "Georgia", "Jordan", a bank, an agency, a hospital, an army and a nation's adjective before a firm are unknown wherever they could be either.
- **The guess** also believes the noun that a name's Wikipedia article opens with (`names.py`, 270,000 names), a name's last word ("Ford **Foundation**"), and the usual meaning of a noun. It is a prediction, reported beside the check.

Both were written while looking at the 3,174 sentences that the earlier tests used up. There the check keeps 140 of 152 right lifts and 125 of 172 false ones, and the guess 123 and 78. That flatters them. At the same loss of right lifts, the model alone keeps 78 and 54 false ones, so it is the one to beat.

## The test

- **New sentences.** 90 pairs of an action and a name, with 34 actions that no earlier test used (`fresh.py`). For each pair, up to 60 sentences with the action's words are drawn by chance.
- **Only lifts are judged.** The check can only take away what the rules lift. The readers get up to 8 lifted sentences of a pair, by chance, mixed with 60 that no rule lifts, so that a packet doesn't show what the rules said. `selection.json` has the seed, every drawn id with its direction, the counts for each pair, and hashes of the whole pool and of the rules' answer to every sentence in it.
- **Readers.** Two blind readers with the codebook of `../who_did_what`, and a third where they differ or can't tell. All are Claude, so the labels aren't a person's.
- **Right or false.** A lift is right when the readers say that the sentence states that direction, and false when they say it doesn't. The ones they can't settle are left out and counted.

**So this says how good the check is at removing false lifts, given a lift.** It says nothing about what the rules miss, about a ranking, or about the whole search.

**What is counted:** the share of false lifts that a check drops, less the share of right lifts that it drops. Dropping by chance gives 0. The 95% interval comes from 10,000 draws of whole actions. Both shares are always shown too, because the difference can hide a loss of right answers.

- **PRIMARY.** The check helps if the interval is above 0 **and** it keeps at least 80% of the right lifts.
- **Inconclusive** with fewer than 40 right lifts, 40 false lifts or 15 actions, or when more than 1% of the draws lack one of the two classes.
- **Compared on the same lifts:** the guess; *kind without grammar* (some phrase of the right kind stands anywhere in the sentence); *model alone* (RoBERTa's entailment score is at least 2.691, the limit that loses as many right lifts as the check on the used sentences, though not necessarily here); and *model and the check*. The check earns its place beside the model only if *model and the check* less *model alone* is above 0.
- **Also shown:** the primary with unsettled lifts counted as right or as false, and with each reader alone; and how often a lift is right for each trust (right kind, unknown), as starting values for trained gates.

**Locked before a reader starts,** in `frozen.json`: hashes of the code, both rule files, the names, WordNet, the model, the drawn ids with their directions, the readings, the model's scores and every text, and the library versions. The votes are locked in a commit before the first count. `result.py` stops, without printing a result, on a missing, doubled or changed row. One run. No rule, list or limit changes afterwards, and these sentences are then used up too.

## For the gates, on the used sentences only

John's idea: a rule's error depends on which other rules are there, and a wrong answer isn't the same as no answer. `sets.py` counts right, wrong and no answers for each set of rules, with and without the check. It describes the used sentences and tests nothing.
