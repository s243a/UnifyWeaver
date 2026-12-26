# G2: does sentence structure improve a search list?

**Status:** Scored once on 2026-12-26. **Inconclusive**, see [Result](#result). The plan was locked at commit `820496389` before any test sentence was retrieved, and its judging route was amended before scoring (section 7). This fills in section 6.4 of the [bounded grammar proposal](BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md). Scripts and trial counts are in [`prototypes/sentence_structure_test/`](../../prototypes/sentence_structure_test/README.md).

**Question.** Take a list of sentences ranked by an embedding. Some mention the right things and the right action but tie them together wrongly. Does knowing *who does it to whom* put more right sentences in the top 10?

**What the answer will cover.** Single sentences, and relations where the two sides could plausibly swap, such as *export*, *sell* or *train*. It says nothing about paragraphs, other relations or bookmark titles.

## Result

**Inconclusive.** Ranking by matched roles did not show an improvement over checking that the right words are there. The test is too small to rule out a useful gain. *Gold roles* here are roles written by two Claude readers, not a perfect reading.

| Arm | Right in the top 10 (precision@10) | Against *words*, 95% interval |
|---|---|---|
| Encoder alone | 0.118 | −0.080 (−0.132 to −0.025) |
| **Words** | 0.198 | |
| Word order | 0.173 | −0.025 (−0.072 to +0.016) |
| **Gold roles** | 0.185 | **−0.0125 (−0.052 to +0.024)** |
| Parsed roles (spaCy) | 0.185 | −0.013 (−0.038 to +0.016) |
| Shuffled roles | 0.175 | −0.023 (−0.056 to +0.016) |

- **The planned decision:** inconclusive. The interval holds both 0 and δ = 0.02. The jackknife (−0.063 to +0.038), leaving out query 3 and counting *can't tell* as right all give the same decision. Gold roles did better on 4 queries, worse on 7 and the same on 29.
- **Grounded in John's answers alone: unresolved.** He settled 19 of the 80 pairs that can move the result and said *can't tell* on 10 more. Setting the other 61 all against or all for the gain moves it from −0.080 to +0.073, and the decision flips between those two scenarios.
- **The decision is unchanged when his 29 answers are replaced by the readers' labels.** John isn't sure of his answers. He found the sentences dense and hard to judge without context, and thinks he leaned towards *yes*. He gave 14 *yes*, 5 *no* and 10 *can't tell*; the readers gave 14, 13 and 2 on the same pairs. With their labels the result is −0.0075 (−0.051 to +0.032), also inconclusive. That is a sensitivity check, not a second result.

### What else it shows

These were not the planned measure, so they are leads and not findings.

- **A plain word check did most of the work.** It put 79 right sentences in the top 10s and the encoder alone 47. The word lists were written by hand from each query, so this is what a good word list buys, not what a system gets for free.
- **Lifting matches looked better than pushing down mismatches.** Roles that only promote gave +0.015 (0.000 to +0.032), better on 5 queries and worse on none. That is below δ, and the jackknife spans zero. Roles that only demote gave −0.020 (−0.055 to +0.007).
- **Some demotions missed another way of saying it.** Among the sentences judged, a selected part of all candidates, 19 of the 54 that the rule called *against* were right, and 41 of the 181 *unknown* ones. The relation was often stated by other words in the sentence than the marked action, as in "nine journalists were killed in Mexico for reporting on violence and drug traffic, according to Press freedom group Reporters Without Borders". A clause that doesn't match is not proof that the sentence is wrong. In Prolog terms, failing to prove the relation is not proving its negation.
- **Where promoting fails.** 19 of the 57 judged sentences called *for* were wrong. Mostly the kind of thing didn't fit, such as Nike sponsoring teams and not athletes. That is a job for word senses or types.
- **15 of the 40 queries** had no sentence labelled right in the judged pool.

### What follows

- **Pause the bigger grammar and the GPU version (G3) for search.** This says nothing against the grammar's other uses, and it doesn't show that structure is useless.
- **The next hypothesis is roles that promote only,** with a mismatch treated as unknown. It came from looking at this test, so it needs new sentences.
- **Judge a next test by comparison.** This follows from John's point that in a search it also matters what the alternatives were. A person would see what one arm put in the top 10 beside what it pushed out, with the neighbouring sentences, and say which is better.

**Limits.** One small encoder, 40 queries, 15 relation families, single sentences, and labels mostly from one model family. Within the frozen 50 and these labels, the best possible top 10 lies between 0.26 and 1. The pool holds 107 sentences labelled right and 1,410 were never judged, so recall in the top 10 is between 5% and 74% for *words* and between 5% and 69% for *gold roles*. Ranking took 55 seconds a query on 4 CPU cores, for about 16,000 sentences. The full output is in [`run/result.txt`](../../prototypes/sentence_structure_test/run/result.txt).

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

No passage of a test query had been read when the plan was locked. I did use RELEVER's published totals over all its queries. While choosing a text I printed 60 random query sentences, and one of them (id 3) is in the test half. It stays in, and the result is also reported without it.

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
3. The encoder is `all-MiniLM-L6-v2`, 22 million parameters and 384 dimensions, mean-pooled, on a CPU (ONNX build served by Chroma, SHA-256 `913d7300…6a16ec3`). It replaces `e5-base-v2`, my first candidate, whose host the cloud workspace can't reach. A stronger encoder could leave less for structure to fix, so the result holds for this one only.

**One sentence is all anyone gets.** The encoder, every arm and every judge see the same sentence and no title. If the sentence needs the title or an earlier sentence to say who acts, its roles are *unknown* and it does not count as right.

**Frozen before retrieval:** ties in cosine go to the lower sentence id. A list shorter than 10 still divides by 10. A sentence the judge can't decide counts as not right, and the result is repeated with it counted as right. Sentences that appear for both development and test queries are listed. Cosines are rounded to 5 decimals before ranking, so that another CPU gives the same order.

**Locked inputs.** [`inputs.json`](../../prototypes/sentence_structure_test/inputs.json) holds the settings, package versions and hashes of the model, tokenizer, RELEVER files and word lists. The run stops if one differs, or if a query, paragraph, role or label is missing or repeated.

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

- **Unknown falls back to words.** A sentence the parser can't read is never dropped, and no query is left out.
- **Only a clear mismatch is *against*.** In every occurrence of the action, each role the query needs must be filled in, and at least one must not fit. Anything missing, unclear or disputed is *unknown*. "India exports tea to Kenya" is against *exports to India*; "India exports tea" is unknown.
- **What the gold arm checks.** Roles, words and status, not the kind of thing: it can't tell a development fund from a climate fund. It is not a perfect reader.
- **Promotion and demotion are also shown apart:** once with only *for* moving sentences, once with both. This is descriptive.
- **No cross-encoder arm.** An earlier draft had one. Its files are on the same blocked host, so whether an ordinary cheap re-ranker does as well stays open.
- **The G1 grammar is reported apart.** Its toy word list reads few of these sentences, if any. That is a coverage number, not an arm.
- The action and product words of each query are written from the query sentence alone. [`words_test.json`](../../prototypes/sentence_structure_test/words_test.json) holds them for the 40 test queries and was written before any of their sentences was retrieved. Each entry also says which role the named side, the product and the open side must fill.
- **The open side has to be stated too.** "It exports coal to China" doesn't say who, so it is *unknown*.

## 4. Two kinds of label, kept apart

If a labeller marks "this sentence states the query", that already is the right answer. An arm built on it would win by definition. So:

**Roles, for the arms.** The annotator sees one sentence with the action word marked, and no query. They write who does it, to whom, with what, and whether it is a fact, planned, negated or unclear. If the action occurs more than once, each occurrence gets its own set, kept together. Sentences from all queries are mixed. A fixed rule then compares these with the query and returns *for*, *against* or *unknown*. Only sentences that pass the word check need roles.

**Right or not, for the score.** The judge sees the query and one sentence from the union of all arms' top 10s. Order is shuffled, and neither arm nor rank is shown. No role annotator judges the same sentence.

### Who judges

**Superseded before scoring by section 7.** John chose the audit on 2026-12-25, before any test sentence was retrieved. The result may be called *model-labelled with a human audit*, not *checked by a person*.

1. Two Claude readers judge every pair in the pool, blind to arm and rank and to each other.
2. John judges about 200 pairs without seeing the readers' answers, in one shuffled list: **every pair where they differ**, then **every pair in the top 10 of only one of the two main arms**, then others at random up to 200. Pairs in both top 10s cancel, so if he judges all of the second group, no model label is left in the main result. The other scores still rest on the models. If the first two groups pass 230, the second is drawn at random, spread over the readers' *yes* and *no* and over the two arms.
3. John's answer replaces the readers' wherever he gave one.
4. Where he can't tell, the pair is scored both ways, like the readers' own.
5. The report says how often he differs from the readers, with the counts seen and eligible, for *yes* and *no* and for the two groups apart.
6. **If some moving pairs stay unseen,** the report gives the result with all their labels as bad and as good as possible. It also flips them at random at the rates seen on moving pairs, 1,000 times. That is an assumption, not an error bar. One label moves the result by 0.0025.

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

**Also reported:** precision@10 for every arm, lower and upper bounds for recall and for the best possible top 10, within the frozen 50 only. Those come from the paragraphs RELEVER judged, so this is not recall over Wikipedia. Also: coverage of the parser and of G1, queries with no right sentence, changes that hurt, and CPU time per query.

## 6. Practice run

Twelve development queries went through every step once, to find bugs. **These numbers are not a result.** The queries were partly picked by hand, the rules were changed after looking, and nobody checked the labels.

| | Count |
|---|---|
| Sentences in the top 50 that pass the word check | 152 of 600 |
| Two role readers lead to the same verdict | 144 of 152 |
| Two judges give the same answer, before the last rule change | 199 of 204 |
| Pairs in the pool, of which right | 201, 27 |
| Pairs that can move the main result | 44 |
| Queries with no right sentence in the pool | 6 of 12 |

- At this rate the test has about 150 pairs that can move the result, so they and the readers' differences should fit in John's 200.
- Changed after dot's review: a missing role no longer counts as a mismatch, and the audit covers every pair that can move the result.
- Changed after looking: *import* no longer matches *important*. "Imported into Germany" now counts for Germany. The larger spaCy model replaced the small one, on single made-up sentences, though both agree with the readers about equally often on these 152.
- When the rule said *for* and the judges said no, the roles were right but the **kind of thing** was wrong: a development fund for a climate fund, or merchants for a cooperative. Word senses, not structure, would have to catch those.
- Gold roles beat words by 0.058 in precision@10, all of it from 3 of the 12 queries. That is too few to mean anything, and it changed nothing in the plan.
- Half of the queries can't show any gain, because no right sentence was found for them. If the test half is like this, an inconclusive answer is likely.

## 7. After the lock

All of this happened before anything was scored.

- **Counts.** 351 sentences pass the word check. The pool has 590 pairs, and the two judges agree on 574. Only 80 pairs, in 22 of the 40 queries, can move the main result. John's 200 hold all of them, and all 30 where the judges differ or can't tell.
- **Scripts.** `score.py` and `audit.py` now also check the run against the frozen shortlists and John's answers against the exact list he was given. dot asked for both. The matching, ranking, picking and decision rules are unchanged.
- **Two lines on John's page aren't in the locked codebook.** A well-known name shows its kind, and a headline counts if it names who acts and what they do. Both model readers had judged that way.
- **G1's toy grammar reads none of the 351 sentences.** 240 are over its 16-word limit and 111 have a word it doesn't know.

### John judges only the hard pairs (2026-12-26)

This replaces the 200-pair audit in section 4. John hadn't answered any pair. He said each one takes thought, and asked to see only the harder ones. No score existed when the rule was written ([`panel.py`](../../prototypes/sentence_structure_test/panel.py), committed before the new readers answered).

1. Two more blind Claude readers judged the 107 pairs that the first two didn't settle or that can move the main result. They also marked the close ones.
2. **A pair that can move the main result goes to John** unless all four readers agree and neither new reader calls it close. That is 29 of the 80.
3. **Any other pair goes to John** only if neither *yes* nor *no* has three of the four readers. That is 20. They can't change the main result, so they are optional. One he skips counts as *can't tell* and is scored both ways.
4. The rest take the readers' answer.

**What it costs.** The other 51 moving pairs rest on four Claude readers who agree, and one model family can share a mistake. So the result may be called *model-labelled, with the hard pairs judged by a person*.

**Two conclusions, as dot asked.** The first uses all the labels. The second is grounded in the person alone: it sets every moving pair John didn't settle, his *can't tell* included, against the gain and then for it, with the same bootstrap and jackknife. If the decision changes anywhere, it is reported as *unresolved*. The 51 alone allow a range of 12.75 points, so *unresolved* is likely. The random flips of section 4 are dropped, because errors on hard pairs say nothing about the easy ones.

**A limit John pointed out.** The missing fact is often in the sentence before. This test takes one sentence at a time, so it counts such a sentence as *no* and its roles as *unknown*, in every arm. A system that reads the neighbours would find more right answers. This test can't say how many.

## 8. Order of work

1. Done: John picked the audit.
2. Done: the practice run in section 6.
3. Done: the lock, commit `820496389`.
4. Retrieved, roles annotated and pairs judged. [`run/hashes.json`](../../prototypes/sentence_structure_test/run/hashes.json) fixes those files. John judged the hard pairs, and it was scored once.
5. Published above.

Everything runs on a CPU in the cloud. John's PC is not needed.

A gain here would not by itself justify a bigger GPU grammar (G3). It would show that roles are worth having, and the parser arm would show who can supply them.
