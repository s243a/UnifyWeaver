# The loop test: direction isn't shown to beat counts

Scored once on January 2, 2027, by [the plan](../../docs/proposals/PARENT_LOOP_TEST_PLAN.md) that was fixed before any name was encoded.
Direction beats closeness, and there's **no demonstrated improvement over counts of descendants**. Both had to be beaten, so it doesn't
go on to real loops.

We added one wrong link to each of 330 public loops, and each rule cut one link. The right answer is the link that we added.

| Rule | Right | Direction is ahead by (95% interval) |
|---|---|---|
| Direction | 76.7% | |
| Counts of descendants | 72.6% | 4.0 points (-2.2 to 10.2) |
| Closeness of the names | 63.9% | 12.7 points (5.4 to 19.7) |
| Chance | 32.5% | |

The third condition holds: 267 groups, an effective 208. The lead over counts may be real and too small for this test to show, which was
sized for about eleven points. It doesn't prove that counts are as good.

## Shown beside it

None of this decides anything.

| | Loops | Direction | Counts | Closeness |
|---|---|---|---|---|
| Names held back for the layer's test | 106 | 79.2% | 71.4% | 56.6% |
| Names from the public examples | 62 | 75.8% | 72.0% | 66.1% |
| Loops that mix the two | 162 | 75.3% | 73.7% | 67.9% |
| Two steps up | 279 | 77.4% | 73.2% | 61.6% |
| Three steps or more | 51 | 72.5% | 69.6% | 76.5% |
| Loops of two categories, a second set that isn't independent | 1,058 | 81.5% | 75.5% | 46.2% |

**The harm of a wrong cut is uneven.** It's worked out for each loop, as the expected harm where a tie leaves more than one cut.
Direction may cut a good link in 77 loops and counts in 101. Over those loops, the median is 31 categories with a wrong number of
descendants for direction and 24 for counts. The largest expected harm is 161 and 168. By the mean over all loops, direction loses
fewer true pairs of a category and one above it (89 against 165), and it **adds far more false ones** (698 against 121). Five loops
make up more than 63% of each of those means.

**The other way to cut,** with the strongest links first, finds the added link about as often: 76.4% and 72.4%. Direction then loses 82
good links in all, and counts 91.

## Looked at after the result

This wasn't planned, so it's only an idea for a later test. It uses the same scores, with nothing fitted.

The two rules go wrong on different loops. In 300 loops counts don't tie:

| | Loops | Right |
|---|---|---|
| Both cut the same link | 202 | 93.1% |
| They cut different links | 98 | direction 42 times, counts 41 times, neither 15 times |

So where they agree, the cut was mostly right, in 202 of all 330 loops (61%). Where they differ, they were right about equally often.

Each rule can also be asked where it's surest, by the gap between its lowest link and the next. On its 202 surest loops, counts alone
are right in 84.2% and direction alone in 89.1%, so agreement did better at the same coverage.

That could tell which loops to cut by rule and which to ask a person or a larger model about. It's a new question and doesn't reopen
this one. It has to be tested on other loops before anyone relies on it.

## What this doesn't show

- **Nothing about real loops.** An added link always runs from far up to far down. An editor's wrong link may join two topics where
  neither is clearly broader.
- **It's development evidence.** Totals on these families of names were known before, though nothing was fitted to them.
- **Counts come from this slice.** On the full graph they may do better.

`loop_result.json` has all numbers and the hashes of everything that was read.
