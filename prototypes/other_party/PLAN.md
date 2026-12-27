# Plan: check the other party before Prolog lifts a sentence

Written before any new sentence was read. The question: when a rule in [`../noun_rules/rules.pl`](../noun_rules/rules.pl) says who did what, does checking the **other** party keep the right answers and drop the false ones?

## The check

For "companies that Boeing inspected", Boeing is the searched name and a company is the other party. Prolog gives every reading of the sentence, and the check looks at the other party of each:

| The other party | What happens |
|---|---|
| is the kind that was asked for | the sentence can be lifted |
| is surely another kind: "inspected the **aircraft**" | Prolog goes on to its next reading |
| is nobody (only "it" or "who"), or the searched name again | Prolog goes on to its next reading |
| can't be told | the sentence can still be lifted, marked **unknown** |

It never counts against a sentence. It only withholds a lift.

`kinds.py` says what a name is, from the first of these that knows: what the sentence calls it ("the retailer Target"), a list of countries, an "Inc.", the noun that Wikipedia's article on it opens with ("Goldman Sachs is an American investment **bank**"; `names.py`, 270,000 names), and its own last word ("Ford **Foundation**"). spaCy's ORG label alone never makes something a company. Common nouns go through short lists and WordNet.

It was written while looking at the 3,174 sentences that the earlier tests used up. Of the lifts there, it keeps 123 of 152 right ones and 78 of 172 false ones. That flatters it. At the same loss of right ones, the model alone keeps 54 false ones, so the check may turn out to be the weaker of the two.

## The test

- **New sentences.** 90 pairs of an action and a name, with 34 actions that no earlier test used (`fresh.py`). For each pair, up to 60 sentences with the action's words are drawn by chance.
- **Only lifts are judged.** The check can only take away what the rules lift. So the readers get up to 8 lifted sentences of a pair, mixed with 60 that no rule lifts, so that a packet doesn't show what the rules said.
- **Readers.** Two blind readers with the codebook of `../who_did_what`, and a third where they differ or can't tell. All are Claude, so the labels aren't a person's.
- **Right or false.** A lift is right when the readers say that the sentence states that direction, and false when they say it doesn't. Unsure ones are left out and counted.

**What is counted:** the share of false lifts that a check drops, less the share of right lifts that it drops. Dropping lifts by chance gives 0. The 95% interval comes from 10,000 draws of whole actions.

- **PRIMARY.** The check helps if the interval is above 0.
- **Compared with simpler checks,** on the same sentences:
  - *kind without grammar:* some phrase of the right kind stands anywhere in the sentence;
  - *model alone:* RoBERTa's entailment score is above a limit, set on the used sentences so that it loses as many right lifts there as the check does;
  - *model and the check:* both.
  The check earns its place beside the model only if *model and the check* less *model alone* is above 0.
- **Also shown:** how many lifts of each trust (right kind, unknown) are right. These would be the starting values of trained gates.

`frozen.json` holds the hashes of the code, the rules, the names, the pairs, the codebook and every text, before a reader starts. One run. No rule, list or limit changes afterwards, and these sentences are then used up too.

## For the gates, on the used sentences only

John's idea: a rule's error depends on which other rules are there, and a wrong answer isn't the same as no answer. `sets.py` counts right, wrong and no answers for each set of rules, with and without the check. It describes the used sentences and tests nothing.
