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
| left out: the pick depends on how cycles are handled | 12 |
| **left to draw from** | **829** |
| **drawn, with seed 0** | **300** |

**No category is in two items,** as the one filed or as either parent. So no parent is judged twice, which the design
left to a second analysis. This seed could give 383 that way. The draw takes categories in random order and skips
those that clash with an earlier one, so it leans a little away from busy parents. The result holds for these 300 and is not
an estimate for all 829.

- **Cycles.** The pick has to be the same with a cycle's categories tied, with the links cut that the baseline cuts, and with
  every other set as small, one group at a time.
- **Ties.** The first link in the file wins a tie, in either rule. That settled at least one of the two picks in 81 of the
  300, which are also shown apart.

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
| one rule wins **at least two in three** of the decided | the two judges **clearly prefer** that rule's parent |
| neither does | no clear difference |

**Why two in three, and not a 5% sign test.** The categories come from one slice, so answers can hang together: by topic, by
neighbour, or by the packet they came in. A sign test takes them as independent. Two in three is a practical bar, fixed before anyone
answers, and not a test of significance.
[`parent_ballot_calibration.py`](../../examples/ptx_category_neighbours/parent_ballot_calibration.py) tries both on made-up answers to
the real draw, 4,000 times each:

| made-up answers hang together .. | the sign test finds a difference that isn't there | two in three does | two in three finds one, if a rule is right in 65% | 70% | 75% |
|---|---:|---:|---:|---:|---:|
| not at all | 4% | 0% | 33% | 84% | 99% |
| linked items, 60% shared | 19% | 0% | 39% | 74% | 95% |
| near items, 30% shared | 26% | 1% | 41% | 72% | 93% |
| near items, 60% shared | 37% | 5% | 44% | 68% | 88% |
| by 10 broad topics, 20% shared | 34% | 3% | 43% | 68% | 88% |
| by packet, 30% shared | 20% | 1% | 39% | 74% | 95% |

- *Near* means joined by a link, or by a common parent with at most 32 children: 10 others for each item on average.
- **In these made-up cases the fixed bar was fooled less often, and it misses a small advantage.** If one rule is right in 60%, two in three
  finds it in 3% to 21% of tries. "No clear difference" doesn't mean that the rules are equal.
- **They are made up.** The topics are artificial groups, each kind of hanging together is tried alone, and the limits on
  agreement and repeats aren't applied. So the 5% isn't an error rate for real judges, and nothing here is a
  guarantee, for these 300 or for others.
- About 173 to 184 of the 300 are decided in this table. If the judges say "same" far more often, about 90 are, and
  the test mostly ends as inconclusive. The whole output is in [`results/`](../../examples/ptx_category_neighbours/results/parent_ballot_calibration.json).

**Always shown beside it, deciding nothing:** the share won, and the share of all 300 if every undecided one had gone one
way or the other; the sign test; the lead that near items added up together would ask for; every count, kappa and each
judge's own votes; how often each said a and b; and four splits: housekeeping titles (45), ties (81), one parent below the
other (46), and the rest of each.

## 5. What follows from it

| result | what we do |
|---|---|
| fewest descendants clearly preferred | recommend `closest_span/3`. Making it the default is a separate question for John |
| fewest children clearly preferred | keep `closest/3` |
| anything else | keep `closest/3`, the simpler one, and report the numbers as they are |

Test 2b, picking the parent by distance, count and entropy together, stays a question of its own.

## 6. Order, and where it stops

1. dot reviews this plan and the code.
2. **Freeze:** `parent_ballot.py make` writes the packets, the key and `frozen.json`. That file holds the commit, the NumPy
   version, and the hashes of the packets, the key, this plan, the prompt, both graphs, the calibration and every script the picks go
   through. `check` makes it all again in a fresh checkout and compares. Then the hash of `frozen.json` is committed.
3. **Judging**, once, after John's yes.
4. **Pin:** `pin` checks that every packet is answered, and hashes the answers, any failed try and `judges.json`. That file
   has the model of each judge, as exact as its provider tells, how it was asked, and for each packet the session that answered and what
   shows that it was blind. No session may answer twice, a second try included. `pin` refuses any other file and shows no answer. Its
   hash is committed.
5. **Score**, once. It asks for both hashes and refuses if anything differs. Then answers and key are published.

## 7. What differs from the design

| the design said | here | why |
|---|---|---|
| 250 categories | 300 | both judges must agree on a pick, so fewer get decided |
| a sign test at 5%, 115 of 200 | two in three of the decided | the sign test alone is fooled too often when answers hang together |
| one category for each pair of parents | no category in two items at all | nearly as many are left, and they depend less on each other |
| resample clusters that share a parent | none | no two items share a parent. Joined up through links and common parents, nearly all fall into one cluster, which is what stopped the [loop test](CATEGORY_LOOP_CUTS_TEST_PLAN.md) |
| 2a before 1a | after it | John asked for the loops first |

All of this was set before anything was judged.

## 8. Limits

- The question is about what a title tells. It isn't which parent is the best place to look for neighbours.
- The judges rate titles, not the articles or what a neighbour search returns.
- A clear result means that these two judges prefer that parent among the decided items. It doesn't show that it is objectively better.
- It covers the one category in ten where the rules differ, in one slice of English Wikipedia.
- The judges are language models that know Wikipedia. They may share a taste, which their agreement can't show.
