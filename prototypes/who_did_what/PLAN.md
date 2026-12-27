# Do the model and Prolog work better together where direction decides?

**Status:** plan, changed after dot's review of `316b23565`. No test sentence has been read, judged or scored. Follows [#4667](https://github.com/s243a/UnifyWeaver/pull/4667): a ready-made model that judges other wordings improved a search list, Prolog's roles added nothing on searches that mostly have no natural reverse, and on simple sentences the model accepted reversed statements that Prolog caught.

**Questions.** (1) On searches whose reverse also makes sense, does Prolog's reading of who did it to whom improve the model's order? (2) Is it better than asking the model both ways round, and does it still add something to that?

## Searches in pairs

A pair is an action and a name X, asked both ways: "countries that occupied Afghanistan" and "countries that Afghanistan occupied". Both searches get the **same 30 sentences**, so only direction tells them apart: a method that ignores direction gives both the same order.

- **Actions** (`relations.py`): 42 for the test, between countries, companies or organizations. None was used in the earlier tests or practice. 12 others, studied before, are for practice.
- **Names** (`pick_pairs.py`): picked from counts only. X stands shortly before the action word in at least 5 articles and shortly after it in at least 5, and in at most 35,000 sentences. Fixed seed, a name at most twice, an action at most twice. That gave **60 test pairs** (40 actions, 51 names) and 20 practice pairs, with no action and no name in common.
- **Sentences** (`gather.py`): out of all sentences in RELEVER's 1.1 million Wikipedia paragraphs that name X, the 30 with the highest cosine to either statement of the pair. An 8-bit copy of the encoder first picks 1,000. No kept sentence stood below place 373 of those. No parse, word list or label is used, so the 30 hold what search would bring up: right ones, reversed ones and many others.

## Labels

Two Claude readers read each sentence once per pair, blind to rank, score and each other, and answer *by* (X did it), *to* (it was done to X), *both*, *none* or *unsure* ([codebook.md](codebook.md)). A third settles the rest. Each direction is settled by itself, two of three. As before, the readers are one model family and no human has checked them. Each reader is also scored alone, and *unsure* is counted both ways. The codebook was made clearer from the practice sentences only.

`judge.py audit` draws one random sentence of every pair, before any vote or score, for someone outside this model family to judge blind. Their answers would stand beside the result and change no label.

## Arms

| Arm | Score of a sentence for one search |
|---|---|
| words | 1 if the action's words and X are there |
| words + Prolog | that, plus Prolog's direction (+1, 0, −1) |
| model | RoBERTa large MNLI, log odds that the sentence implies "At least one of the countries occupied Afghanistan" |
| model asked both ways | that, minus 0.25 × the score of the reversed statement |
| model + Prolog, only lifting | model, +1.75 when Prolog reads it this way round |
| **model + Prolog** | model, +1.75 when Prolog reads it this way round only, −1.75 when the other way round only |
| model asked both ways + Prolog | both changes together, with the same 0.25 and 1.75 |

Prolog is `fallback_rules/rules.pl` on spaCy's parse, asked both searches. A way round holds when its answer is *match*, or *partial* only because the open side is another kind of noun ("German troops"): the kind is left to the model. Ties go to the higher cosine. Nothing is trained.

## Chosen on the practice pairs

600 sentences, 28 of the 40 searches with a right one. Readers A and B agreed on 97.2% (kappa 0.93).

| | Average precision | First is right | Reversed in the top 5 | Right above reversed |
|---|---|---|---|---|
| words | 0.376 | 0.286 | 0.893 | 0.497 |
| words + Prolog | 0.570 | 0.750 | 0.393 | 0.784 |
| model | 0.727 | 0.643 | 0.143 | 0.959 |
| model asked both ways | 0.774 | 0.714 | 0.143 | 0.979 |
| model + Prolog, only lifting | 0.814 | 0.893 | 0.143 | 0.968 |
| **model + Prolog** | **0.818** | **0.893** | **0.107** | **0.981** |
| model asked both ways + Prolog | 0.789 | 0.750 | 0.143 | 0.984 |

- **The measure:** a search has about 3 right sentences among its 30, so ten places hold the right and the reversed ones together. Precision at 10 was nearly full for the model (2.5 of at most 2.9) and can't show direction. Average precision can.
- **What was tried:** 1.75 was carried over from #4667. Three readings of Prolog's answer (*match* alone, with other nouns, with every *partial*) and four weights for the reversed statement were compared, and the best taken. So the practice gains flatter the arms.
- **A surprise to test:** the model accepts 69 of 127 reversed sentences, as in #4667, yet ranks nearly all of them below the right ones. Prolog's gain came from lifting right sentences, hardly from pushing reversed ones down. Of 53 reversed ones it read, it called none the right way round.

## Measure and decision

Average precision, averaged over all searches with at least one right sentence. Where there is none, every arm scores alike. 95% bootstrap over **actions**, each with all its pairs and both directions, 10,000 draws, seed 20261228.

| Planned comparison | What it asks |
|---|---|
| **Primary:** *model + Prolog* − *model* | does Prolog help the model as it was used in #4667 |
| Second: *model + Prolog* − *model asked both ways* | which of the two ways to add direction is better |
| Third: *model asked both ways + Prolog* − *model asked both ways* | does Prolog add anything once the model has seen both directions |

Each has its own 95% interval, not a joint one, and all are reported whatever the first one says. The third doesn't rescue the first. δ = 0.02.

- **Gain:** the lower end is above 0 and the estimate is at least δ. It shows some gain, not that the true gain is at least δ.
- **No useful gain:** the upper end is below δ.
- **Otherwise:** inconclusive.

On practice the first difference had a spread of 0.115 between pairs. With about 50 useful pairs that gives a half-width near 0.03, so a gain of 0.05 should show. The second varies twice as much and may well stay open. On practice the third was +0.016 (−0.049 to +0.066).

A gain speaks for these fixed methods. It wouldn't show that an entailment model can't learn direction.

Also reported, not decided on: how many of the 120 searches have a right sentence, how many pairs have one both ways and the result on those alone, the intervals when names are drawn instead of actions, sentences that state both directions, how often Prolog turns the way a sentence leans (to the right side or to the wrong one), the other arms and measures, and a table of what the model and Prolog say for right, reversed and other sentences. Those counts describe a built shortlist and are not an accuracy. Run once. Nothing is tuned afterwards on these pairs.

## Limits known now

One encoder, one model, one parser, one corpus. The actions, word lists and statements were written by an AI model. X has to stand on both sides of the action word somewhere, so these are searches where direction matters, and not a sample of what people search for. Prolog reads only sentences with the action's own words. The kinds are countries, companies and organizations, not people.

## Order of work

`frozen.json` records the code, rules, models, packages, settings, statements and the 1,800 sentence ids with hashes of their texts before the first packet is made. Every step of `judge.py` checks the pairs, the codebook and all texts against it, and `read.py` checks everything. `result.py` settles the raw votes itself, stops unless rows and votes are exactly those sentences and the third reader has exactly the open ones, and writes the hashes of its inputs, which a repeat has to match. The scores are read only after all votes are in.
