# Does a model that judges other wordings improve a search list?

**Status:** written before any new sentence was judged or scored. Follows [#4663](https://github.com/s243a/UnifyWeaver/pull/4663), where about half of the right sentences our rules still missed said the same thing in other words, such as "sign an NIL deal with Nike" for "sponsored by Nike".

**Questions.** (1) Does a ready-made model that judges whether a sentence implies the search put more right sentences in the top 10 than a check that the search's words are there? (2) Does Prolog's check of who did what add anything to that model?

## Chosen on the old searches only

The 40 searches and 12 practice searches of the [first test](../../docs/proposals/G2_SENTENCE_STRUCTURE_TEST_PLAN.md), all studied before, 791 judged sentences.

| How often a right sentence stands above a wrong one, averaged over searches | 40 searches (25 with both) | 12 practice (6 with both) |
|---|---|---|
| Word check, then cosine | 0.75 | 0.60 |
| BERT large, SQuAD question answering | 0.78 | 0.81 |
| RoBERTa large, MNLI: "Automakers sell …" | 0.86 | 0.87 |
| "Some automakers sell …" | 0.87 | 0.82 |
| **"At least one of the automakers sell …"** | **0.91** | **0.90** |

- **Model:** RoBERTa large, trained by its publishers on MNLI, nothing trained here (`wording.py`, pinned by SHA-256). Score: log odds that the sentence implies the statement.
- **Prolog:** a *match* from `fallback_rules/rules.pl` on spaCy's parse adds 1.75 to that score, the ratio of the two weights in a logistic regression on the 40 searches. It only lifts. On the old searches it changed nothing worth having (0.914 to 0.912), so a gain is not expected.
- These rows were picked by the arms of the first test, so they show which model is better and not how much a new list would gain.

**The model hardly notices direction.** For 57 right sentences of 13 searches I also asked for the statement the other way round, such as "Germany exports coffee to at least one of the countries". The model still called 46 of them implied, and 53 the right way round. Some of these reversals are loosely worded. If a search list held many reversed sentences, this is where Prolog would be needed.

## New searches

- **100 searches, 100 relation families,** none opened before. `pick_searches.py` picks them from RELEVER's relation names and query texts with a fixed seed. No passage and no label is read.
- **Questions and word lists** (`questions.json`, `words.json`) were written from the query texts alone, and committed before the model was chosen.
- **Candidates:** the 30 closest sentences by cosine, with the first test's encoder and sentence splitting, out of the paragraphs RELEVER judged for that search. Every arm reorders the same 30, with or without the search's words. An 8-bit copy of the encoder first picks 1,000 sentences, and the real one ranks those (`candidates.py`). On the four searches run both ways, the lists and cosines were identical, and no top-30 sentence was below place 161 of the 1,000.
- Every sentence is judged on its own, without its title.

## Labels

Two Claude readers judge all 3,000 pairs with the first test's [codebook](../sentence_structure_test/JUDGE_CODEBOOK.md), blind to rank, arm, score and each other. A third blind reader settles the pairs where they differ or can't tell. A pair is right when two of the three say so. If no two agree it is *unsure*, which counts as wrong, and the result is repeated with it counted as right. No label is opened by the scoring code until all are in.

## Arms

*encoder* (cosine order), *words* (word check first), *words + Prolog* (matches first, then words), *model*, *model + Prolog*. Ties go to the higher cosine.

## Measure and decision

Right sentences in the top 10, divided by 10, averaged over all 100 searches, including those without a right sentence. 95% bootstrap over searches, 10,000 draws, seed 20261227.

**Planned comparisons:** *model* − *words*, which answers question 1, and *model + Prolog* − *model*, which answers question 2. The useful size is δ = 0.02 for both, as in the first test: one more right sentence in every five top 10s.

- **Gain:** the lower end is above 0 and the estimate is at least δ.
- **No useful gain:** the upper end is below δ.
- **Otherwise:** inconclusive.

**What 100 searches can show.** On the judged sentences of the 40 old searches, *model* − *words* was +0.048 with a spread of 0.095 between searches. With that spread, 100 searches give a half-width of 0.02 and see a gain of 0.03 four times out of five. *Model + Prolog* − *model* was +0.003 there and changed one search.

Also reported, not decided on: recall in the top 10 out of the right ones among the 30, how often a right sentence stands above a wrong one, and wrong sentences brought into the top 10 that the word check left out. Run once. Nothing is tuned afterwards on these searches.

## Limits known now

One encoder, one model, Wikipedia sentences, searches written by an AI model, and labels from one model family that could share the scoring model's idea of "implies". The searches ask for a kind of thing on the open side, and few of them have a natural reverse, so this says little about searches where direction decides.
