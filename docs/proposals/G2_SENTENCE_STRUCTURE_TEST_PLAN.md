# G2 test plan: does sentence structure improve a search list?

**Status:** Draft, 2026-12-25, revised after dot's review. Not locked, and nothing in the test half has been scored. This fills in section 6.4 of the [bounded grammar proposal](BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md). Scripts and trial counts are in [`prototypes/sentence_structure_test/`](../../prototypes/sentence_structure_test/README.md).

**Question.** Take a list of sentences ranked by an embedding. Some mention the right things and the right action but tie them together wrongly. Does knowing *who does it to whom* put more right sentences in the top 10?

**What the answer will cover.** Single sentences, and relations where the two sides could plausibly swap, such as *export*, *sell* or *train*. It says nothing about paragraphs, other relations or bookmark titles.

## 1. The text

[RELEVER](https://github.com/airbagdeer/Relever) has 1,100 queries such as *"Countries export coffee to Germany"* over 1.08 million Wikipedia paragraphs. A paragraph counts only if it asserts the relation. The queries and labels were made by an AI model, so they are independent of us but not human.

### Why not all of RELEVER

I screened 40 development queries, using a published dense system's own top 10. Two blind Claude readers judged 160 passages.

- Structure was the reason for about 5% of the wrong results (both readers) to 13% (either).
- About 13% of the results marked wrong looked right to both readers.
- About 40% of the true statements needed two sentences, the title or a pronoun.

The labels are noisier than the effect, so whole paragraphs fail as a test bed.

### The narrower part

[`select_queries.py`](../../prototypes/sentence_structure_test/select_queries.py) keeps a query when its relation is on a fixed list of one-way actions and its anchor is an organisation, place, group or person. It reads no passage and no label.

| Half | Queries | Relation families |
|---|---|---|
| Development | 62 | export, provide, source, supply, support |
| **Test** | **40** | sell 8, monitor 7, train 4, host 4, fund 4, represent 2, advise 2, lend 2, and seven with 1 |

No passage of a test query has been read. I did use RELEVER's published totals over all its queries. While choosing a text I printed 60 random query sentences, and one of them (id 3) is in the test half. It stays in, and the result is also reported without it.

### Trial on 15 development queries

Shortlist: sentences holding the anchor, the action and any product word, top 10 by BM25.

| 148 sentences, two blind Claude readers | Count |
|---|---|
| Same answer on right or not right | 147 |
| Same detailed code | 122 |
| Both say it states the query | 26 |
| Both say the structure is wrong | 27 |
| of which cleanly reversed | 14 |

Five of the 26 right ones needed the page title to name the subject, which the trial allowed. The test does not (section 2).

So a words-only filter lets through about as many wrong structures as right answers. That is enough to test. It is uneven, though: one query holds 7 of the 14 reversals, and 4 queries had no structure mistake. Sentences from one query are not independent evidence.

## 2. The candidates

1. Split every judged paragraph of a query into sentences of 8 to 70 words. Drop exact repeats.
2. Rank them by cosine with a frozen encoder. Keep the top 50. **Every arm reorders these same 50.**
3. Choose the encoder and check the depth of 50 on development queries only. `intfloat/e5-base-v2` is the first candidate, since it is already this repository's default for the WordNet experiment.

**One sentence is all anyone gets.** The encoder, every arm and every judge see the same sentence and no title. If the sentence needs the title or an earlier sentence to say who acts, its roles are *unknown* and it does not count as right.

**Frozen before retrieval:** ties in cosine go to the lower sentence id. A list shorter than 10 still divides by 10. A sentence the judge can't decide counts as not right, and the result is repeated with it counted as right. Sentences that appear for both development and test queries are listed.

## 3. The arms

An arm sorts by tier first and by cosine inside a tier, so there is no weight to tune.

| Arm | Tier | Question |
|---|---|---|
| Encoder | none | Baseline |
| **Words** | 1 if anchor, action and product word are all present, else 0 | What do the words give without structure? |
| Word order | 1 if the words are present and the anchor is on the side of the verb the query has it on, else 0 | Could something simpler do it? |
| **Gold roles** | 2 *for*, 1 *unknown* with the words present, 0 *against* or words missing | What could structure give at best? |
| Parsed roles | Same, with roles from spaCy on the CPU | How much of that is reachable today? |
| Shuffled roles | Gold roles with the two sides swapped at random | Does the structure carry the gain? |
| Cross-encoder | none, a small public re-ranker | Would an ordinary cheap model do as well? |

- **Unknown falls back to words.** A sentence the parser can't read is never dropped, and no query is left out.
- **Only a clear mismatch is *against*.** Every occurrence of the action must have its roles filled in and undisputed, and none may state the query. Anything missing or disputed is *unknown*.
- **Promotion and demotion are also shown apart:** once with only *for* moving sentences, once with both. This is descriptive.
- **The G1 grammar is reported apart.** Its toy word list reads few of these sentences, if any. That is a coverage number, not an arm.
- The action and product words of each test query are written from the query sentence alone and committed before any sentence is retrieved.

## 4. Two kinds of label, kept apart

If a labeller marks "this sentence states the query", that already is the right answer. An arm built on it would win by definition. So:

**Roles, for the arms.** The annotator sees one sentence with the action word marked, and no query. They write who does it, to whom, with what, and whether it is a fact, planned, negated or unclear. If the action occurs more than once, each occurrence gets its own set, kept together. Sentences from all queries are mixed. A fixed rule then compares these with the query and returns *for*, *against* or *unknown*. Only sentences that pass the word check need roles.

**Right or not, for the score.** The judge sees the query and one sentence from the union of all arms' top 10s. Order is shuffled, and neither arm nor rank is shown. No role annotator judges the same sentence.

### Who judges

This is open, and it decides what the result may claim.

| Route | Work for a person | The result may be called |
|---|---|---|
| **Full** | All of the union, about 800 sentences, roughly 3 hours | Checked by a person |
| **Audit** | 200 sentences drawn evenly by query and label, plus every place where two model readers differ. Under an hour if they differ rarely | Model-labelled with a human audit |
| **None** | Nothing | Model-labelled only |

The times use the trial readers' guess of 11 to 13 seconds a sentence. No person has been timed. An audit must also report the error rate it finds, and whether plausible corrections in the places where the arms differ could change the decision. The route is picked before any test sentence is retrieved. dot favours the full check if John has the time.

## 5. The measure and the decision

**Primary:** the mean over the 40 queries of precision@10, *gold roles* minus *words*. RELEVER queries have many right answers, 43 at the median, and hit@10 only sees whether one of them made the list. This replaces hit@10 in section 6.4 of the proposal.

**Interval:** 95% percentile bootstrap that resamples whole relation families, 10,000 draws, seed 20261225. Each draw is the sum of the per-query differences divided by the number of queries drawn, not a mean of family means.

With only 15 families that interval is rough. Two checks go beside it: the estimate with each family left out, and a family jackknife interval with 14 degrees of freedom. **If they lead to a different decision, the result is reported as fragile.**

**δ = 0.02,** as in the proposal, one more right sentence in every five top 10s:

| Interval for the gain | Decision |
|---|---|
| Upper end below δ | No useful gain here. Stop expanding the grammar for retrieval |
| Lower end above 0, and estimate at least δ | Structure helps this task. This shows a gain above 0, not that the true gain is at least δ. Then *parsed roles* says how much is reachable |
| Anything else | Inconclusive, reported as that |

**What 40 queries can settle.** If the gain varies between queries with a standard deviation near 0.2, the half-width is about 1.96 × 0.2 / √40 = 0.06. That spread is a guess, and families make it wider. Only a large gain would be settled. New queries written for the purpose would not fix this, because they are not independent. They could be a separate diagnostic.

**Also reported:** precision@10 for every arm, lower and upper bounds for recall and for the best possible top 10 (only the pooled sentences are judged, so neither is exact), coverage of the parser and of G1, queries with no right sentence, changes that hurt, and CPU time per query.

## 6. Order of work

1. John picks the judging route in section 4.
2. On development queries: fix the encoder, the parser, the word lists' format and the matching rule. Run every arm once to find bugs. These numbers are not a result.
3. Commit the test word lists, the code and the hashes of its inputs. That commit is the lock.
4. Retrieve, annotate roles, judge, then score once.
5. Publish the outcome whatever it is.

The encoder's files can't be downloaded in the cloud workspace, because its network settings block Hugging Face. Step 2 needs either that host allowed or an export from John's PC. Everything else runs on a CPU in the cloud.

A gain here would not by itself justify a bigger GPU grammar (G3). It would show that roles are worth having, and the parser arm would show who can supply them.
