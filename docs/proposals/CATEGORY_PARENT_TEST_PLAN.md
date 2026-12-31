# Fewest descendants or fewest children: which parent tells more? A blind test

**Status:** plan, for review. Nothing has been judged, and judging needs John's word. This is test 2a of the
[design](CATEGORY_PARENT_MEANING_DESIGN.md). It needs no embeddings, no entropy, no GPU and no run on a PC.

## 1. In short

A Wikipedia category often has several parents, and we pick one as the closest. The first version takes the parent with the
**fewest children**. [The later one](../../examples/ptx_category_neighbours/DESCENDANTS.md) takes the parent with the
**fewest descendants**, counting everything below it. They pick different parents for 1,203 of 11,562 categories.
Which picks are better has never been measured.

Two judges get 300 of those categories. For each they see its title and the two parents' titles, in random order, and
say which parent tells them more about the category. They don't know what is being tested.

## 2. Which categories

From the English graph in the repo (`wide_enwiki`), at the cap of 32 children:

| | categories |
|---|---:|
| the two rules pick different parents | 1,203 |
| left out: the title is also in the Simple English graph, where rules were developed | 350 |
| left out: shown as an example in DESCENDANTS.md | 6 |
| left out: on a cycle | 6 |
| left out: the pick depends on how cycles are handled | 4 |
| **left to draw from** | **837** |
| **drawn, with seed 0** | **300** |

**No category is in two items,** as the one filed or as either parent. So no parent is judged twice, which the design
left to a second analysis. At most 386 could be drawn that way with this seed.

## 3. The ballot

- **The question** is in [`parent_ballot_prompt.txt`](../../examples/ptx_category_neighbours/parent_ballot_prompt.txt):
  knowing only one parent's title, which one gives the better idea of what the category holds? Answers: a, b, same, unsure.
  A title about running Wikipedia tells nothing. The two examples aren't in the graph, and in one the more
  specific title is the wrong answer.
- **Two judges**, suggested: Claude and Gemini. Each gets 8 packets of 40, in an order of its own. Every packet
  goes to a fresh session that sees nothing else.
- **A and B:** each rule is A for half the categories, drawn anew for each judge.
- **20 categories come twice**, in different packets and with A and B the other way round. Only the first answer counts.
- **A packet with a missing or unreadable answer** goes back once, whole, to a fresh session. If that fails too, the
  test stops and John hears why. Both tries are kept. No single line is asked again, and nothing is filled in or replaced.

The draw comes from public code and data, so "blind" means that no judge is shown or told the rules, and none may
look anything up.

## 4. The score

A category is **decided** if both judges name the same parent. Opposite answers, same and unsure decide nothing. The
test ends at the first line that fits:

| if .. | the result is |
|---|---|
| the judges give the same answer on under 70% of the categories, or one repeats itself on fewer than 14 of 20 | can't be judged this way |
| under 100 categories are decided | inconclusive |
| the exact two-sided sign test at 5% and the check on near categories disagree | inconclusive |
| both favour one rule | that rule's parent tells more |
| neither does | no difference shown |

**The check on near categories.** Two items are near if a link joins a category of one to a category of the other, or if two
of their categories share a parent with at most 32 children. Each item has 10 near ones on average, and 35 at most. Near items may be answered alike,
so one rule needs a larger lead: 1.96 times the spread that the answers show when near items are added up together.
It is never less than for independent items. Nothing is passed on from neighbour to neighbour. Joined up that way, 293 of
the 300 fall into one cluster, which is what stopped the
[loop test](CATEGORY_LOOP_CUTS_TEST_PLAN.md).

**What this can show.** With 200 decided, 115 wins pass. In a simulation with two thirds decided, both checks together do this:

| made-up truth | no real difference, but one is found | found, if right in 60% | found, if right in 65% |
|---|---:|---:|---:|
| all answers independent | 3% | 76% | 98% |
| linked items share 30% of what decides an answer | 6% | 67% | 95% |
| all near items share 30% | 12% | 57% | 87% |

So a result near the line is weaker than its 5% says. With the sign test alone, the last row's 12% would be 21%.

Always shown beside it, deciding nothing: every count, kappa, how often each judge said a and b, the
items with a housekeeping title (43) and without, those where one parent lies below the other (54) and the rest, and each
judge's own votes.

## 5. What follows from it

| result | what we do |
|---|---|
| fewest descendants tells more | recommend `closest_span/3`. Making it the default is a separate question for John |
| fewest children tells more | keep `closest/3` |
| no difference shown, inconclusive or can't be judged | keep `closest/3`, the simpler one, and say that nothing was shown |

Test 2b, picking the parent by distance, count and entropy together, stays a question of its own.

## 6. Order, and where it stops

1. dot reviews this plan and the code.
2. **Freeze:** `parent_ballot.py make` writes the packets, the key and `frozen.json`, which holds the hashes of the packets, key,
   prompt, scripts and both graphs. The hash of `frozen.json` is committed.
3. **Judging**, once, after John's yes.
4. **Pin:** `pin` checks that every packet is answered, and hashes the answers, any failed try and a note on who the
   judges were. It shows no answer. That hash is committed.
5. **Score**, once. It asks for both hashes and refuses if anything differs. Then answers and key are published.

## 7. What differs from the design

| the design said | here | why |
|---|---|---|
| 250 categories | 300 | both judges must agree on a pick, so fewer get decided |
| one category for each pair of parents | no category in two items at all | nearly as many are left, and they depend less on each other |
| resample clusters that share a parent | the check on near categories | with no shared parent there are no such clusters, but links still tie items together |
| 2a before 1a | after it | John asked for the loops first |

All of this was set before anything was judged.

## 8. Limits

- The judges rate titles, not the articles or what a neighbour search returns.
- "Tells more" is not all that "closest" could mean. A narrow parent may tell more and still not be the best place to look for
  neighbours.
- It covers the one category in ten where the rules differ, in one slice of English Wikipedia.
- The judges are language models that know Wikipedia. They may share a taste, which their agreement can't show.
