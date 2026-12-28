# Does a model that judges other wordings improve a search list?

**Status:** scored once on 2026-12-27, see [README.md](README.md). Written before any new sentence was judged or scored, and changed after dot's review of `c076b668e`. Follows [#4663](https://github.com/s243a/UnifyWeaver/pull/4663), where about half of the right sentences our rules still missed said the same thing in other words, such as "sign an NIL deal with Nike" for "sponsored by Nike".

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
- **Candidates:** an approximate shortlist of 30 sentences by cosine, with the first test's encoder and sentence splitting, out of the paragraphs RELEVER judged for that search. The test is about reordering that shortlist, not about searching Wikipedia. Every arm reorders the same 30, with or without the search's words. An 8-bit copy of the encoder first picks 1,000 sentences, and the real one ranks those (`candidates.py`). On the five searches run both ways, the lists and cosines were identical. Over all 100, no kept sentence was below place 328 of the 1,000.
- Every sentence is judged on its own, without its title.

- **Frozen:** `frozen.json` records the statements, the ids, cosines and text hashes of the 3,000 candidates, the code, the rules, the models, the package versions and the settings. `orders.py` stops if anything differs, and `result.py` stops unless the rows and votes are exactly those 3,000 pairs.

## Labels

Two Claude readers judge all 3,000 pairs with the first test's [codebook](../sentence_structure_test/JUDGE_CODEBOOK.md), blind to rank, arm, score and each other. A third blind reader settles the pairs where they differ or can't tell. A pair is right when two of the three say so. If no two agree it is *unsure*, which counts as wrong, and the result is repeated with it counted as right. No label is opened by the scoring code until all are in.

The three readers are one model family, so their agreement is not human ground truth. Each reader's votes are kept, and the result is also given for A alone and for B alone. `judge.py audit` draws 60 settled pairs, 30 right and 30 not, each from another search, with a fixed seed and before any scoring, for someone outside this family to judge blind. Their answers would be reported beside the result and would not replace a label.

## Arms

*encoder* (cosine order), *words* (word check first), *words + Prolog* (matches first, then words), *model*, *model + Prolog*. Ties go to the higher cosine.

## Measure and decision

Right sentences in the top 10, divided by 10, averaged over all 100 searches, including those without a right sentence. 95% bootstrap over searches, 10,000 draws, seed 20261227.

**Primary comparison:** *model* − *words*, question 1. **Second, planned:** *model + Prolog* − *model*, question 2. Each has its own 95% interval; the two together are not a joint 95% statement, and both are reported whatever the first one says. δ = 0.02 for both, as in the first test: one more right sentence in every five top 10s.

- **Gain:** the lower end is above 0 and the estimate is at least δ. This shows some gain, with a best guess of at least δ. It doesn't show that the true gain is at least δ, which would need a lower end above δ.
- **No useful gain:** the upper end is below δ.
- **Otherwise:** inconclusive.

**What 100 searches can show.** On the judged sentences of the 40 old searches, *model* − *words* was +0.048 with a spread of 0.095 between searches. With that spread, 100 searches give a half-width of 0.02 and see a gain of 0.03 four times out of five. That is for planning only, because those sentences were picked by the first test's arms. *Model + Prolog* − *model* was +0.003 there and changed one search.

Also reported, not decided on: recall in the top 10 out of the right ones among the 30, how often a right sentence stands above a wrong one, wrong sentences brought into the top 10 that the word check left out, and what Prolog said for each kind of candidate. Prolog's rules only look at sentences with the search's words, so *Prolog can't lift a sentence that uses other words*, whatever it says. Run once. Nothing is tuned afterwards on these searches.

## A separate test: who did it to whom

`direction.py` takes 74 Wikipedia sentences where one name acts on another, active or passive, with verbs that don't hold both ways by themselves (*acquired*, *sued*, *invaded* and twelve more). Four statements go with each: the names the right way round and the wrong way round, and the same two with one side left open, as in a search. Two blind readers say which statements the sentence implies, and only sentences where both say yes to the right way and no to the wrong way count. Reported: how often the model accepts each, and what Prolog says. It is not part of the decision above.

The first run, before the shortlists were complete, showed a gap in one of Prolog's rules: in "invaded the Gaza Strip" it took *Gaza* as the one acting, because a name in front of a thing often says whose it is ("NSF fellowships"). The rule now leaves out a word that is part of the searched name. That changes 1 of the 503 old answers, a right *match* that becomes *partial*. `direction_2.json` holds 78 fresh sentences drawn after that change, for Prolog's part of the result.

## Limits known now

One encoder, one model, Wikipedia sentences, searches written by an AI model, and labels from one model family that could share the scoring model's idea of "implies". The searches ask for a kind of thing on the open side, and few of them have a natural reverse, so this says little about searches where direction decides.

## Added after the first two readers and before any scoring

Reader B said that most right answers in searches 1040 and 1048 are bare names, such as "Permanent Mission of Austria to the United Nations in Geneva", and that the codebook doesn't settle those. Both readers counted them as right. The labels stay, and the primary comparison is also given without these two searches.
