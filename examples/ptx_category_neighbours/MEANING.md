# Cuts and parents by meaning: the code

The rules, the test and its order are in
[CATEGORY_PARENT_MEANING_DESIGN.md](../../docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md).
This page says what is built and what the four runs showed. **No cut has been judged, and a blind test of
the picks [couldn't tell](PARENT_BALLOT_RESULT.md), so nothing here says that a parent got better.** It is opt-in: [DESCENDANTS.md](DESCENDANTS.md) and its
predicates are as they were, and so is the compiler.

| file | does |
|---|---|
| [`encode_titles.py`](encode_titles.py) | a vector for each category title |
| [`meaning.py`](meaning.py) | topics, entropy, direction, the links to cut and the cost of each parent |
| [`meaning_run.py`](meaning_run.py) | the steps that need no judge: `gate`, `changes`, `check` |
| [`full_graph_loops.py`](full_graph_loops.py) | step 5 of the design: how many cycles the full English graph has that could be tested. Links and titles only |
| [`full_graph_cuts.py`](full_graph_cuts.py) | in how many of those cycles counts cut other links than file order does, which decides whether counts against file order can be tested |
| [`full_graph_entropy.py`](full_graph_entropy.py) | in how many cycles of two categories topic entropy keeps the other link than counts do, and the list of groups for the judges |
| [`loop_ballot.py`](loop_ballot.py) | the blind ballot and its score, by the [test plan](../../docs/proposals/CATEGORY_LOOP_CUTS_TEST_PLAN.md). Not used yet |
| [`parent_ballot.py`](parent_ballot.py) | the blind ballot of test 2a, fewest descendants against fewest children, and its score, by [its plan](../../docs/proposals/CATEGORY_PARENT_TEST_PLAN.md). Used once: [result](PARENT_BALLOT_RESULT.md) |
| [`run_bounded.py`](run_bounded.py) | runs one command under a limit on memory and time |

**Cuts.** The number stays the smallest possible. `Meaning.cut` chooses among the smallest
sets of `cycle_cuts.py`; without weights it returns the baseline's own.

**The pick.** `Meaning.costs` gives every link a whole number from 0 to 10,000. It goes where
the span was in `spans/4`, and `closest_span/3` and `near_span/4` run unchanged. The two
kernels have the same number of IR ops as with spans.

**The gate** decides on unrounded numbers and writes the weights it accepts to its file: counts
alone if topics didn't pass. `changes` reads them from there and never fits.

**Refusals.** Vectors are checked before use: hashes, titles, shape, finite numbers, the graphs
they were made for and, without `--exploratory`, the pinned encoder on the CPU, 64 topics and the
same clean commit. The weights are not given if a value isn't finite, if counts and topics can't be
told apart, if there are no links, if the fit doesn't settle, or if the count weight isn't above 0. A cut that leaves a
cycle, or a group whose smallest cuts were not all found, is an error.

## Result: topics did not pass the gate

One run with the pinned e5 on the CPU, at `1dd7a531a`, on 27 December 2026. Fitted on 22,785
Simple English links, scored on 15,508 English ones under 3,986 parents:

| which end is the parent, from .. | right | against counts, in points (95% interval) |
|---|---:|---:|
| descendant counts | 88.79% | |
| counts and topic entropy | 88.86% | +0.07 (-0.05 to +0.19) |
| the same, entropy at equal size | 88.87% | +0.08 (-0.10 to +0.24) |
| topic entropy alone | 81.73% | -7.06 (-8.00 to -6.24) |

Without any title that is also in Simple English (10,984 links) the gain is +0.02 (-0.11 to +0.16).

- **Entropy showed no gain in direction here.** It is strongly correlated with the counts
  (r = 0.80), and the interval includes 0. That isn't proof that the two say the same. The log
  loss was slightly worse with topics (0.2875 against 0.2829). By the rule set beforehand,
  topics leave the cost of a cut, and arm B goes on with distance and counts.
- **The gate looks only at links outside cycles.** Inside them the two can part: of the 6 cycles of
  just two categories, counts and entropy keep opposite links in 3 (`Sound` and `Acoustics`,
  `Kinematics` and `Mechanisms_(engineering)`, `New_media_art` and `Interactive_art`), the same one in 2,
  and neither decides 1. Which is right hasn't been judged. This was noticed after the run and
  changes no rule.
- **The code took out more than the design says.** For what lies below a category, `meaning.py`
  takes out the links inside *every* group, where the design's text takes out those inside the
  *own* group. The gate ran with the code as it was, and its result and weights stand for that
  code only. For the full graph the design's text is the rule, so these weights don't carry over.
- **What is left of meaning in the cuts is distance, and it changes little.** Against counts alone
  it moves the cut in 1 English and 2 Simple English groups, of the 12 that have a choice. (With
  topics out, `meaning` and `without topics` in the output are the same rule.)
- **The pick of a parent is a different question, and is still open.** There entropy has a fixed
  quarter of the cost, whatever the gate says. The table is about which end of a link is the parent,
  not about which of several parents is better.

How many picks differ from the parent with the fewest descendants. These only describe:

| ranked by .. | English, of 11,562 | Simple English, of 9,105 |
|---|---:|---:|
| distance, count and entropy | 1,473 | 1,602 |
| distance and count | 1,251 | 1,332 |
| distance alone | 2,569 | 2,443 |

The whole output is in [`results/meaning_gate.json`](results/meaning_gate.json) and
[`results/meaning_changes.jsonl`](results/meaning_changes.jsonl). The title vectors (28 MB,
SHA-256 `a648013224806a6ba1899850b770e4e948255758c07df3c3a96a21736707b98e`) are not kept in the repo.
The three commands took 1 minute 38 seconds and each ended with exit code 0. K = 32 and K = 128,
which the design lists for development, were not run and are left out: they can't rescue this gate.
The gate also ran before steps 1 and 2 of the design's order, which need a judge.

## How many cycles the full English graph has

One run of `full_graph_loops.py` at `54d1ed92f`, on 28 December 2026: 48 seconds on the CPU,
1,398 MB at most, exit code 0. It answers step 5 of the design as far as links alone can.

| | |
|---|---:|
| categories, links between them | 2,624,238 and 9,914,840 |
| groups with a cycle | 328 |
| categories in them | 2,908 (0.11%) |
| the largest groups | 1,622, 95, 66, 34 |
| groups that share no category with a slice already looked at | 272 |
| .. with only one smallest cut, so no choice | 24 |
| .. **usable: with a choice** | **248** |
| of the usable, just two categories | 132 |
| .. where descendant counts differ, or tie | 112, or 20 |
| .. where nothing lies below one side or both | 49 |

No group in the 272 ran into a limit. The 3 that were too large to try all share a category with a slice.

- **Counts against file order (A3 against A2)** needs no embeddings. The two cut different links in 96 of the
  248 groups ([below](#where-counts-and-file-order-cut-different-links)), but those
  [overlap too much](#the-loops-overlap-too-much-for-the-test) for the test as planned.
- **Distance and counts against counts alone (B against A3, test 1b)** can differ in the 116 larger
  groups at most. In a group of two the distances tie, so both make the same cut. On the two
  development graphs they differed in 3 of 12 groups.
- **Entropy against counts inside a pair** can go opposite ways in at most 72 of the 132: counts have
  to differ, and the side with fewer categories below needs at least two of them. That is a limit and
  not a forecast, since those two also have to be in different topics. It turned out to be 16
  ([below](#the-loops-overlap-too-much-for-the-test)). With 40 decided pairs an exact two-sided sign test needs 27 wins, and has about
  79% power if the true rate is 72%. So it could show a large effect, not a small one. It would be
  exploratory, and wouldn't reopen the gate above.
- **Few categories are touched directly.** At most 2,264 have two or more eligible parents inside one
  group, where tying the group could leave the pick to file order. That is no limit on everything a
  cut can change: it also changes counts and paths outside the group.

The two ways of counting what lies below (own group's links out, or every group's) reverse 3 of the 132 pairs.
Leaving out titles that look like housekeeping leaves 220 usable groups, 123 of them pairs.

**What was counted** is one joined snapshot, not all of Wikipedia's categories: those without any link are
not in it, and 17,404 links whose child page wasn't found were left out when it was built. By file date the
links are from 2 April 2026 and the pages and titles from 29 May 2026. That will do to compare cuts on this
graph. A claim about Wikipedia itself needs a graph from one date.

| file | SHA-256 |
|---|---|
| the graph, `enwiki_named/category_parent.tsv`, not in the repo | `ccb45f37bb4f09c42dd6c80e3d94995fc8d85f829dd2ee20c778fe0d229fbd6a` |
| [`results/full_graph_loops.json`](results/full_graph_loops.json), checked again on another machine | `c6baa999868e5592f0e8e6d7ed72efdc589efc2a45bbb3ebfa5800d7a7ac3a6e` |
| `loops.jsonl`, one line for each usable group, not in the repo | `2eab6e9bbdf7cf1e068a2edae3564e6e43f36407aed496a2589fb5c99c9fc86b` |

## Where counts and file order cut different links

One run of `full_graph_cuts.py` at `901978bb0`, on 31 December 2026: 4 minutes 53 seconds on the CPU,
1,392 MB at most, exit code 0. It takes the graph and the 248 usable groups of the count above.

| | groups | the two cuts differ | counts tie |
|---|---:|---:|---:|
| **all usable groups** | **248** | **96** | 24 |
| just two categories | 132 | 36 | 20 |
| larger | 116 | 60 | 4 |
| all, without titles that look like housekeeping (only describes) | 220 | 83 | 21 |

- **There are enough groups for a test.** The rule set before the run: a group where counts tie can't be decided, and
  with fewer than 40 left that differ there is no test. None of the 96 is a tie, and 70 were planned for.
  How many the judges can decide isn't known. If all 96 were decided, 59 wins would pass, with a power
  of 88% if counts are right in two groups of three and the groups are independent. The design's floor of 40 decided groups stays.
- **It says nothing yet about which cut is right.** Nobody has judged one.
- **On the 13,968 links used for the percentiles, the parent has more below it in 90.2% and as many in 4.6%.**
  This describes those links, all outside the groups. It is no test of cuts inside a cycle.
- **How the percentiles were made:** 20,000 links drawn evenly from all those outside every group, with
  seed 0. Of these, 13,968 were used; in 6,032 the child has another way down from the parent. No tie
  came from the percentiles alone.

| file | SHA-256 |
|---|---|
| [`results/full_graph_cuts.json`](results/full_graph_cuts.json), checked again on another machine | `b98ecd2c46787606474d63ca21cfb6e930e6595bbfa61f02c89e5fa4c864f81e` |
| `cuts.jsonl`, both cuts of each of the 248 groups, not in the repo | `3fd9887eca6ffe06df6667cb1dc3cc643be722152e6165d494d256b554b35d76` |
| the places of the links drawn | `0e0316518d49ff7f114294d85b341ee1eec710a1cb13e1d76c59b59b521978df` |

## The loops overlap too much for the test

One run of `full_graph_entropy.py` at `56bd6f4b2`, on 31 December 2026: 12 minutes 18 seconds on the CPU, 2,830 MB
at most, exit code 0. It encoded 271,996 titles and followed the [test plan](../../docs/proposals/CATEGORY_LOOP_CUTS_TEST_PLAN.md).

| of the 96 groups where counts and file order cut different links | |
|---|---:|
| clusters, when a shared category one link away joins two groups | 66 |
| the largest | 23, 4, then five of 2 |
| **they weigh as much as so many equal clusters (at least 20 needed)** | **14.8** |
| the same when categories with over 500 children join groups too | 1.3 |

- **So no ballot was made.** Nothing has been judged, and it isn't known which way of cutting is better.
- **The 23 are a chain,** mostly of political and regional history, where each group shares a neighbour with another.
- **The big shared categories are mostly upkeep.** `Commons_category_link_is_on_Wikidata` alone touches 59 of the 96.

| what entropy says of the 72 pairs where it could differ from counts | |
|---|---:|
| keep the same link | 54 |
| keep the other link | 16 |
| a tie, or a draw too small to tell | 1 and 1 |

- **In pairs, entropy seldom changes the cut:** it agrees with counts in 54 of the 70 it decides (77%). Whether it is right
  in the other 16 isn't known. The plan asked for 20 before judging them, so they are only counted.

| file | SHA-256 |
|---|---|
| [`results/full_graph_entropy.json`](results/full_graph_entropy.json), checked again on another machine | `3743063b7f1b6f6daa9dc4ed3110a9ce21b1c3f3d12f132f1e91e0a64f953625` |
| `roster.jsonl`, the groups with each rule's cut, kept out of the repo while someone may still judge them | `18f74e1a65ba9beef764042444dea17803389152b544d2adffbbaaa36c57c7b7` |

## Running it

```bash
X=examples/ptx_category_neighbours
python3 $X/encode_titles.py --fake --out fake.npz      # made-up vectors, to try the code
python3 $X/meaning_run.py check fake.npz --exploratory # needs swipl, about a minute
python3 $X/meaning_run.py gate fake.npz --exploratory --out gate.json
python3 $X/meaning_run.py changes fake.npz --exploratory --gate gate.json
python3 -m unittest tests/test_ptx_category_meaning.py
```

`exploratory` is then true in the output, which only shows that the code runs. No such output is kept here.

The planned run left out `--fake` and `--exploratory`. It needs the pinned e5 in the local
Hugging Face cache, and uses the CPU only.

## Checked so far (CPU)

- `check` on both graphs, with made-up vectors and with all-MiniLM-L6-v2: every category in plain
  SWI-Prolog equals Python, 0 wrong, and so do the rows simulated on the GPU kernel.
- Every arm cuts 8 links on each graph and leaves no cycle.
- Tests: entropy at equal size against every possible draw; the cut against trying every set of
  links on small graphs; topics and cuts that don't depend on the order or the numbering; a file of
  vectors changed in each way it is checked for.
