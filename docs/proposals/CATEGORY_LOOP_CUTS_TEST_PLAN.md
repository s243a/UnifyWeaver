# Which link of a loop should go? A blind test of counts and entropy

**Status:** plan, for review. Nothing has been judged. It carries out Part 1 of the
[design](CATEGORY_PARENT_MEANING_DESIGN.md) for the arms that are left, on the loops
[found in the full English graph](../../examples/ptx_category_neighbours/MEANING.md). Each step that runs or
judges anything needs John's word.

## 1. In short

A loop has to lose a link. Which one? Two judges see one link at a time, only the two titles, and say
whether the first is a part, a kind or a subtopic of the second. The better rule is the one that removes the
links they rate lower.

| | main test | second question |
|---|---|---|
| asks | do counts choose better than file order? | in a loop of two, does entropy choose better than counts? |
| groups | the 96 where the two cut different links | the pairs where the two keep opposite links, at most 72 |
| can end as | a pass, a fail or inconclusive | numbers that only describe |

The second is John's question: entropy might earn its place by breaking loops well. It can't undo
the gate that entropy failed, and it can't change the main result.

## 2. The rules compared

- **File order (A2):** the smallest cut that comes first in the file.
- **Counts (A3):** the smallest cut with the lowest total of `g`, as in the design. Worked out already.
- **Entropy (E), only in loops of two:** keep the link whose parent covers more topics below it, by the entropy
  H, with the pair's own two links out. No percentile, no weight, no count. It is asked only where the counts
  differ and both categories have at least two below them.
  - 64 topics by the design's k-means, and the design's e5 on titles.
  - Where more than 10,000 categories lie below, H comes from 10,000 of them. Then a difference of up to twice
    the standard error of that draw is no decision.
  - Equal H is a tie. Ties go to nobody, and never to file order.

**In every group both rules remove the same number of links**, the fewest possible. The code checks that each cut has
that size and leaves no loop.

## 3. What differs from the design

| the design said | here | why |
|---|---|---|
| first test distance and topics against file order (1a) | counts against file order | topics failed their gate, and in a pair distance always ties |
| 100 groups | all 96 | there are no more |
| topics fitted on all titles outside the test groups | on 50,000 of them, drawn with seed 0 from the categories in no loop | 2.6 million titles take too long on a CPU |
| nothing about a draw that is too small to tell | no decision | a draw of 10,000 has an error of its own |
| one Wikipedia dump | links from April, titles from May 2026 | fine for comparing cuts on this graph. No claim about Wikipedia as a whole |
| clusters: groups that share a category above or below | counted one link away, joined through others, but not through a category with over 500 children | those are lists and tracking categories; through them nearly everything could join |

All of this was set before any link was judged. The 96 were known.

## 4. The ballot

- **What is asked.** Every link that one rule of a comparison removes and the other keeps. A link that both
  remove says nothing about them and isn't asked. A link needed for both comparisons is asked once.
- **The words** are in [`loop_ballot_prompt.txt`](../../examples/ptx_category_neighbours/loop_ballot_prompt.txt): yes (1),
  partly (½), no (0), unsure. A title about running Wikipedia gets no.
- **Two judges**, suggested: Claude and Gemini. Each gets packets of about 50 links in an order of its own, and
  each packet goes to a fresh session that sees nothing else. No rule, count or group is named.
- **The two links of a pair** ("A in B" and "B in A") are never in one packet. The judge isn't told that both are asked.
- **20 links of the main test come twice**, in different packets. The first answer counts.
- **A packet with a missing or unreadable answer** goes back once, whole, to a fresh session. If that fails too, the
  test stops, and John hears why. No answer is filled in and no link is replaced.
- **Entropy joins** if it goes against counts in at least 20 pairs. With 20 decided it would need 15 wins, which
  is likely (80%) only if it is right in four of five. Under 20 they are only counted, and the ballot goes on without them.

## 5. The score

A link's score is the mean of the two judges. In a group, the rule whose removed links score lower wins.
Equal is even. If either judge is unsure about any link asked there, the group is unresolved.
Even and unresolved groups aren't decided.

The main test ends at the first line that fits:

| if .. | the result is |
|---|---|
| the judges give the same answer on under 70% of the main test's links, or one repeats itself on fewer than 14 of 20 | can't be judged this way |
| under 40 groups are decided | inconclusive |
| the decided groups weigh as much as fewer than 20 equal clusters | inconclusive |
| the exact two-sided sign test at 5% and the 95% interval from resampling whole clusters disagree | inconclusive |
| both favour one rule | that rule chooses better links |
| neither does | no difference shown |

With 70 decided, 44 wins pass; with 96, 59. Counts would reach that with a chance of 79% and 88% if they are
right in two groups of three, and if the groups were independent.

Always shown beside it, deciding nothing: even and unresolved groups, the result if every unresolved group had
gone one way or the other, pairs and larger groups apart, groups without housekeeping titles, each judge's
answers, kappa. The entropy comparison gets the same table, with its own agreement, and no verdict.

## 6. Order, and where it stops

1. This plan and the code are reviewed by dot.
2. **One CPU run on John's PC**, `full_graph_entropy.py`: encodes at most about 350,000 titles with the e5 already
   there, and writes the roster: every group, its links, the cuts of each rule and its cluster.
   If the 96 weigh as much as fewer than 20 equal clusters, it stops here, before any judging.
3. **Freeze:** `loop_ballot.py make` writes the packets, the hidden key and `frozen.json`. One commit holds the
   hashes of the roster, the prompt, the packets, the key and the script. The key and roster stay out of the repo until the answers are in.
4. **Judging**, once.
5. **Score**, once, with `loop_ballot.py score`, which refuses if any hash differs. Then the answers, key and roster are published.

| result | what we do |
|---|---|
| counts win | offer counts as an opt-in way to cut loops. It needs no embeddings |
| file order wins, or no difference is shown | keep file order, the simplest |
| entropy looks better than counts | only a reason to plan a fresh test on other loops |

## 7. Limits

- The judges rate titles. A link they rate low may still be useful, and Wikipedia may mean something else by it.
- It says which link should go, and not that the parents picked afterwards are better. That is Part 2.
- The other way with a loop, treating its members as one, isn't compared here.
- File order is not random, so "better than file order" is not "better than chance".
- Five groups with their cuts were shown in the output of the earlier run, and read by the Claude that wrote this
  plan. No judge gets them.
