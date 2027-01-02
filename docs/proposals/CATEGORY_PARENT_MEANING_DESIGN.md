# Choosing Wikipedia category parents by meaning and entropy

**Status:** for review. Step 3, the gate for entropy, has been run once: topics did not pass, so they leave the cost of a cut ([result](../../examples/ptx_category_neighbours/MEANING.md)). Step 5, counting the cycles in the full graph, has been run once too: 248 groups are usable, 132 of them pairs. Counts and file order cut different links in 96 of them, so A3 can be tested against A2, by [this plan](CATEGORY_LOOP_CUTS_TEST_PLAN.md). The plan stopped itself before any judging, because the 96 groups overlap too much. Next is step 1, test 2a, by [its own plan](CATEGORY_PARENT_TEST_PLAN.md). Nothing has been judged. The rules below are as they were before those runs. It follows the graph-only baseline ([DESCENDANTS.md](../../examples/ptx_category_neighbours/DESCENDANTS.md), #4655 and #4662) and turns phases B and C of dot's Notion outline, "Wikipedia category specificity: descendant counting, semantic cycle breaking and entropy", into fixed rules. Counts marked † are new here and come from the links alone. They are printed by [`cut_choices.py`](../../examples/ptx_category_neighbours/cut_choices.py), and [`direction_counts.py`](../../examples/ptx_category_neighbours/direction_counts.py), with the output in [`results/`](../../examples/ptx_category_neighbours/results/). Test 2a, the blind comparison of the two counts, has been read and scored once: [it can't be judged this way](../../examples/ptx_category_neighbours/PARENT_BALLOT_RESULT.md), so the fewest children stay the default. **For the short version, read sections 1 and 9.**

## 1. In short

**The idea.** Remove exactly as many links as the baseline does, but choose *which* ones by meaning. Two signals decide: how far apart the parent and child are in meaning, and which of the two is broader. Entropy comes in with the second.

**Why both.** In 6 of the 13 groups of categories that form a cycle, the cycle is just two categories filed under each other, like `Sound` and `Acoustics`. The distance from one to the other is the same both ways, so distance alone can't say which link to remove. Breadth can: the broader category should be the parent. How many categories lie below says most of that. Entropy adds how many *topics* they cover.

**The catch.** On our two graphs, the choice of links hardly touches the parents picked. Out of 20,667 categories with an eligible parent, only 68 have a pick that depends on which of the smallest cuts is used†. So these graphs can't show that parents got better. The design therefore has two parts, each with its own test:

| | what meaning decides | what it is compared with | where it is tested |
|---|---|---|---|
| **Part 1** | which links to cut, the number held fixed | the baseline's cuts, then cuts chosen by counting | fresh cycles from the full English category graph |
| **Part 2** | which eligible parent a category gets, the cuts held fixed | the parent with the fewest descendants | the English graph already in the repo |

Part 1 is what John's spec for the baseline said comes next. Part 2 is an addition, and needs his yes.

## 2. What the baseline leaves open

| | English | Simple English |
|---|---:|---:|
| links cut, the fewest possible | 8 | 8 |
| groups with a cycle | 8 | 5 |
| .. of just two categories | 5 | 1 |
| .. with only one smallest cut, so no choice | 0 | 1 |
| ways to choose a smallest cut in every group† | 960 | 480 |
| categories with an eligible parent | 11,562 | 9,105 |
| .. whose pick can depend on the cuts chosen† | 28 | 40 |
| most picks that move at once, against the baseline's cuts† | 23 | 28 |

- The baseline takes the smallest cut that comes first in the file. That is a convention, not a judgment.
- That leaves 12 groups with a real choice. For an exact two-sided sign test at 5%, one method would have to win at least 10 of the 12.
- DESCENDANTS.md says that whether picks by descendants are better than picks by children isn't measured. That is still so, and Part 2 can answer it on the way.

## 3. Definitions

Links run from parent *u* to child *v*. A *group* is a strongly connected component with a cycle. An *ordinary link* is one that is not inside a group; none of these is ever cut.

### Distance

Each title, with underscores as spaces, gets one unit vector *h* from a frozen encoder. The raw distance is `1 − cos(h_u, h_v)`.

The raw number isn't used as it is, because e5 packs everything close together: category links one step apart averaged a cosine of 0.90, and five steps apart still 0.78 ([REPORT_multihop_direction.md](../../prototypes/mu_cosine/REPORT_multihop_direction.md), on another category graph). Instead, **`d(u,v)` is the share of ordinary links in the same graph that are closer than this one**, ties counted half. It runs from 0 to 1. A link at 0.95 joins two titles further apart than 95% of ordinary links do.

### Entropy

Sort all category titles into *K* = 64 topics, once, before any cut is computed. For a category *u*, look at the distinct categories below it and let `p_u(k)` be the share of them in topic *k*:

```
H(u) = − Σ_k p_u(k) · log p_u(k)        and H(u) = 0 if nothing is below u
T(u) = exp(H(u))                        "how many topics u covers"
```

100 categories below, all in one topic, give T = 1. Spread evenly over four topics, they give T = 4. The baseline's span counts *categories* below; T counts *topics* below. That is John's idea that breadth should follow diversity of meaning and not the number of near-identical children.

For Part 1, "below" is worked out with **every link inside the group taken out**. So the members of a group get different values, and no candidate cut can change the numbers that judge it. The outline warned that an objective which rewards entropy *after* cutting can gain by throwing links away. This one can't.

### Should counts be in the cost?

John's question, and the links can answer it before any embedding exists. Every link outside a cycle is a free example, because we know which end is the parent. Take the link out, count again, and see which end has more†:

| fitted on one graph, scored on the other | English, 23,749 links | Simple English, 22,785 links |
|---|---:|---:|
| more **descendants** is the parent | 85.3% right | 79.0% right |
| more **children** is the parent | 81.8% | 71.0% |
| both, weighted | 85.4% | 77.9% |
| what children add to descendants, 95% interval | 0.0 to +0.2 points | −1.3 to −0.9 points |

A tie counts as half right. Links whose child can still be reached another way (4,087 and 6,961) are left out, because there the parent has more by construction.

- **Descendants: yes.** They are the best single sign of direction, so they go into the cost, on the log scale.
- **Children: no.** Next to descendants they add nothing. They also already do two jobs: the limit of 2 to 32 children, and each neighbour's weight of `5040 // children`. This is about direction; the parent with the fewest children stays a rival for the pick, as P0.

This was looked at before the rules were frozen, on both graphs, so it is a design choice and not a test result. It shows which category belongs on top, not which of two parents is better.

### Breadth and direction

```
b(u) = w_n · log(1 + n(u)) + w_H · H(u)        n(u) = distinct categories below u
```

- The two weights are fitted once, by logistic regression without a constant, on Simple English links outside cycles whose child has no other way down, and then frozen. They answer: given both counts and topics, how much does each say about which end is the parent?
- The fit is refused if a number isn't finite, if the two columns can't be told apart, if it doesn't settle, or if `w_n` isn't above 0.
- These weights are for Part 1 only. Which end of a link is the parent, and which of several parents says most, are different questions.
- If `w_H` comes out near zero, topics say nothing that counts don't, and the gate in section 7 takes them out of the cost.
- H can't exceed log n or log K, so the two are related. Entropy measures *diversity*; that it also shows direction is the hypothesis, not a fact.

**`g(u,v)` is the percentile of `b(u) − b(v)` among links outside cycles whose child has no other way down.** Each such link is first taken out, as above. Near 1, the parent is much broader than the child, as it should be. Near 0, the link points the wrong way.

### Not to be confused with

The repo already has a hierarchy score, `J = D / (1 + H)`, in `scripts/mindmap/hierarchy_objective.py`. Its default H is a ratio of variances, not this entropy. It is not used here.

## 4. Part 1: which links to cut

1. Find each group's smallest cuts with the baseline's own exact search, `cycle_cuts.smallest_sets`. Every candidate removes the same, smallest number of links, so the **budget is fixed by construction**: 8 and 8 here.
2. Give each link a score for how much it deserves to stay: `keep(u,v) = ½ · (1 − d(u,v)) + ½ · g(u,v)`.
3. In each group, cut the candidate set whose links have the **lowest total**. On a tie, take the one that comes first in the file, as the baseline does, and count it as undecided.
4. Check that no cycle is left (Kahn's check), then count descendants on what remains. A category's parent is still the eligible one (2 to 32 original children) with the fewest descendants, and the first link wins a tie.

The original links, child lists, weights (`5040 // children`), status codes and coverage stay as they are.

**What the fixed budget simplifies.** The outline's cost was `λ + α·exp(−d/τ) + β·q`. With the number of cuts fixed, λ adds the same to every candidate and drops out. Percentiles replace τ, which could only have mattered in the two groups that need more than one cut. One weight is left, distance against direction, set to ½. It can't matter in a two-category group, where the distances are equal.

### Arms

| arm | cuts chosen by | role | in the outline |
|---|---|---|---|
| **A2** | file order | the baseline | A2 |
| **A3** | direction from counts alone: `w_H = 0` and no distance | does it take meaning at all? | new |
| **B** | distance and breadth, as above | the hypothesis | B2 |
| B without topics | distance, and direction from counts | what topics add (descriptive) | new |
| B without counts | distance, and direction from topics | what counts add (descriptive) | new |
| distance alone | distance; no decision in a two-category group | descriptive | B1 |

**A3 matters most.** Counts alone already get the direction right on about four links in five, as section 3 shows. A3 differs from the baseline in 5 and 3 groups and moves 14 and 20 picks†. For example, 41 categories lie below `Sound` and 18 below `Acoustics`, so A3 files Acoustics under Sound, where the baseline does the reverse. If B can't beat A3, the embeddings aren't earning their place. If it does, that supports distance and topics *together*; only "B without topics" shows what entropy did.

**Left out for now, with reasons:**

- **A trained direction model.** `prototypes/mu_cosine` has one that orders held-out links right 99.1% of the time on Simple English, but it learned from category links, so it may have seen both sides of a cycle. It would have to be retrained without any link inside a group.
- **e5's own query/passage asymmetry.** It put the parent above the child on 48.7% of direct links, which is chance (same report as above).
- **The outline's two entropy regularizers (C1, C2).** With one link cut in most groups, preserving a parent's topic mix has almost nothing to act on, and 8 cuts are too few to fit a branching rule.

## 5. Part 2: which parent to pick

The eligible parents are the baseline's, and so are the cuts (A2's), so the number of deleted links is again fixed and equal. Only the ranking changes:

```
cost(x, p) = ½ · percentile of distance(x, p)
           + ¼ · percentile of n(p)
           + ¼ · percentile of H(p)              lowest wins, first link on a tie
```

Percentiles are taken over all links from a category to an eligible parent. In words: prefer a parent that is close in meaning and narrow, in categories and in topics. The shares are fixed and not fitted, because no label says which of several parents is the better one.

| arm | parent with the .. |
|---|---|
| **P0** | fewest children (the original control) |
| **P1** | fewest descendants, on the baseline's cuts |
| **P2** | lowest cost above |
| P2 without entropy | ½ distance and ½ count: shows what entropy adds (descriptive) |

Coverage can't change, because eligibility doesn't. Rounded to a whole number from 0 to 10,000, the cost can go in the fourth column of `spans/4`, which already has one row per link. `closest_span/3`, `near_span/4` and `near3_span/8` only compare that column, so they should run as they are. That has to be checked, not assumed.

## 6. Values fixed before anything is scored

All of these are proposals made here. None comes from an earlier result on this question.

| choice | value | why |
|---|---|---|
| encoder | `intfloat/e5-small-v2` at `ffb93f3bd4047442299a41ebb6fa998a38507c52`, `query: ` prefix on every title | already pinned in the repo; small enough for a CPU; one prefix keeps distance symmetric |
| text | the title only | descriptions would be new data with their own errors; a later arm |
| topics | spherical k-means, K = 64, fitted on titles outside every test group: titles sorted, k-means++ start with seed 0, 100 rounds at most, a tie to the lower topic, an empty topic refilled with the title furthest from its centre | the same input always gives the same topics. Fine enough to tell subjects apart, coarse enough to fill. K = 32 and 128 are run on development data only, to see if the answer hangs on it |
| Part 1, distance against direction | ½ and ½ | nothing here can be fitted on 12 groups; equal is the plainest choice |
| Part 1, counts against topics | `w_n`, `w_H` fitted on Simple English links outside cycles, once | thousands of links with a known parent, none of them a judgment |
| size limits, full graph only | percentiles from 20,000 links drawn with seed 0. Where more than 10,000 categories lie below, H comes from 10,000 of them, drawn uniformly without repeats from *all* distinct ones below, not the first ones visited. n is always the full count | encoding everything below 20,000 links isn't practical |
| Part 2, distance, count, entropy | ½, ¼, ¼ of their percentiles | half for closeness, half for breadth, and breadth split evenly |
| rounding | values are ranked, and totals compared, at 9 decimals; the pick's cost is a whole number from 0 to 10,000, a half going to the even one. The gate is decided on unrounded numbers | a tie is then the same tie everywhere |
| ties in rank | two breadth differences with no free link between them tie, and stay tied; file order decides, and the group is reported | no tiebreak is added after seeing results |
| the full graph | one Wikipedia dump, named by date and file hashes | a rebuilt graph must be the same graph |
| groups used | every smallest cut listed within the baseline's 200,000 steps, and at most 10,000 of them | otherwise "fixed budget" isn't proven; the rest are counted and reported |

## 7. The comparison

### Data

- **Development:** both graphs, for Part 1. Their cycles have been looked at closely, here and in #4655, so they can't be the test. For Part 2, Simple English only. The two graphs share 5,206 titles, so a result on both is not a repeat of it.
- **Test, Part 1:** groups from the full English category graph that share no category with any `wide_*` slice.
- **Test, Part 2:** the English graph, leaving out titles that are also in Simple English (5,206), the 8 examples in DESCENDANTS.md and categories in a cycle. For P0 against P1 that leaves about 840 of the roughly 1,200 changed picks†.

### Who judges, and what they see

Two model families, Claude and Gemini, each alone and blind: no arm names, no counts, no distances, order shuffled. Neither is the encoder.

- **Part 1.** One link at a time: "Is *Acoustics* a part, a kind or a subtopic of *Sound*?" Yes (1), partly (½), no or housekeeping (0), can't tell. The better arm in a group is the one whose removed links average *lower*. Groups where the arms cut the same links aren't judged.
- **Part 2.** "Which of these two parents tells you more about what *Computer vision* is about?" First, second, no difference, can't tell. At most one category for each pair of parents.
- **Splits.** The two judges' answers are averaged in Part 1; in Part 2 a split counts as no difference. 20 repeated items check that each judge agrees with itself.

In the sentence-structure test ([G2](G2_SENTENCE_STRUCTURE_TEST_PLAN.md)) John found the items dense and hard to judge, and the readers' labels and his differed. So these items are titles only, and he isn't asked to label them by default.

### What counts as better

Exact two-sided sign tests at 5%, over groups or categories where one side won.

| test | needs | passes if | chance of passing if the true win rate is .. |
|---|---|---|---|
| **1a.** B against A2 | about 70 decided groups | B wins at least 44 of 70 | 79% at two in three |
| **1b.** B against A3, only if 1a passes | about 70 decided groups | B wins at least 44 of 70 | 79% at two in three |
| **2a.** P1 against P0 | about 200 decided categories | P1 wins at least 115 of 200 | 79% at 60% |
| **2b.** P2 against P1 | about 200 decided categories | P2 wins at least 115 of 200 | 79% at 60% |

- **The sample is fixed before any label:** 100 groups for 1a and 1b, and 250 categories for 2a and 2b, all judged. No stopping early when enough wins are in.
- With another number decided, the same test sets the bar. **Under 40 decided groups, or 100 categories, the result is "inconclusive" whatever the score.** At those floors the chance of passing is only 53% and 46%, so the power at the number reached is reported with every result.
- Decisions that share a parent or lie close together aren't independent, and the sign test assumes they are. A second analysis resamples whole clusters (groups that share a category above or below; categories that share a parent). If it disagrees with the sign test, the result is "inconclusive".
- If the two judges give the same answer on under 70% of items, the result is "can't be judged this way", not a win or a loss.
- 2a and 2b are separate questions and each is reported as such. Ties, can't-tells and undecided groups are always shown beside the wins.

| result | what we do |
|---|---|
| 1a and 1b pass | offer meaning-based cuts as an opt-in, beside the baseline |
| 1a passes, 1b doesn't | use counts for direction (A3). No embeddings |
| 1a fails | keep the baseline. If tying the group's members is good enough, keep that and cut nothing |
| 2b passes | offer P2 as an opt-in selector, then ask separately about a GPU run |
| 2b fails | keep P1, or P0 if 2a went against P1 |

Also reported, but deciding nothing: picks and rankings that change, the top three neighbours that change, coverage, time, peak memory and file hashes.

### Order of work, and where it stops

1. **2a first.** `compare.py` in main already works out both picks, and it needs no embeddings. It also shows whether the judging works.
2. **A small look at the cuts, also without embeddings.** Over all the smallest cuts, only 46 links on the two graphs can go either way†, 45 of them different. The judges label all 45, blind. That gives the score of file order, of A3, and of a cut picked at random, which can be worked out exactly. Two-category groups count as undecided for distance alone. This is development, not the test.
3. **Development gate for entropy.** Fit counts alone, then counts and topics, on Simple English links outside cycles. Score both on the English ones, leaving out links whose child has another way down and links with both titles in Simple English. Topics pass if `w_H` is above 0 and they raise the share right, with the 95% interval, resampled by parent, above 0. If not, topics leave the cost, and B goes on only as "B without topics", with counts and distance. The accepted weights are written to the gate's file, and later steps read them from there and never fit again. Part 2 has fixed shares and doesn't depend on this gate.
   - Shown beside it: H against log n; ties and categories with nothing below; the same gate without any English link that has *either* title in Simple English; and the same fit with H *at equal size*, the expected entropy when both ends are cut down at random to the smaller one's number of categories, 100 at most. If topics help only without that correction, they are mostly repeating the count.
   - It is a cheap stand-in for direction. Wikipedia's own links have mistakes.
4. **2b**, if John wants Part 2.
5. **Count the cycles in the full graph** and see whether 1a and 1b can reach 40 decided groups. If not, Part 1 is reported as untestable, not run anyway.
6. **1a, then 1b.**

No step here runs without John's word. A run with another encoder only tries the code, and is no result. Before 2a, and again before 1a, one commit freezes the rules, the sampled items, the hidden key's hash and the judges' prompt.

### Checks

Kept from the baseline: no cycle left, coverage and codes unchanged, plain SWI and Python agree on every category, the original exports unchanged. New: the chosen cut equals a brute-force search on small graphs; H by hand on a chain, a diamond, an empty category and one topic; both links of a two-category group have the same distance; cutting a link changes no H used to choose it; shuffled IDs give the same cuts except on ties, which are listed.

## 8. What it needs

| | in the repo? |
|---|---|
| both graphs, the exact cut search, spans and selectors | yes, in main |
| encoder | pinned in `prototypes/gating_topk_coverage`, but the weights aren't in the repo |
| title vectors, about 19,600 distinct titles | none found. CPU work |
| topics | no |
| full English category graph, 9.9 million links | no. `scripts/ingest_enwiki_categories.py` builds it from Wikipedia's dumps, and git ignores the result. A build may still be on John's PC; not checked. **How many cycles it has isn't known** |
| judgments | no |

No GPU in any step. Nothing is trained on judgments: k-means only sorts titles, and two weights are fitted to the links.

## 9. Undecided, for John

1. **Is Part 2 in?** *Suggested: yes.* Part 1 alone can change at most 68 of 20,667 picks on the graphs we have, so it can't show better parents. Part 2 goes beyond the spec, which spoke of cycle breaking only.
2. **Who judges?** *Suggested: Claude and Gemini, blind.* The other way is that John settles their splits, which is slower but rests on his own reading.
3. **Later: the full graph.** Step 5 would need a CPU run on his PC, or a fresh build in the cloud. That is asked for separately if the work gets that far.

## 10. Limits

- A judge's yes to "is A part of B" is an opinion about titles, not a fact about Wikipedia. A removed link may be a perfectly good association.
- Titles are short, and e5 may read `Mechanisms (engineering)` poorly.
- Categories with nothing below them have H = 0, so neither counts nor entropy can separate two such categories. A category with one topic below it also has H = 0; there the count still tells them apart. `Regression_analysis` and `Curve_fitting` are an example.
- H tends to rise with the number of categories below, so it isn't independent of the count. That is why A3 and P1 are the rivals, and why the gate also looks at H at equal size.
- The two graphs overlap, and nearby categories resemble each other, so a sign test is somewhat optimistic. One category per pair of parents reduces that and doesn't remove it.

**Related work.** Sun, Ajwani, Nicholson, Sala and Parthasarathy, "Breaking Cycles in Noisy Hierarchies" (WebSci 2017, doi 10.1145/3091478.3091495), infer a hierarchy from features such as skill ratings and then remove links that go against it. That is a possible extra rival to A3, not used here.
