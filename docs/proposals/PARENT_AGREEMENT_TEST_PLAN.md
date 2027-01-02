# Can a loop be cut by rule where direction and counts agree?

**Status: a plan, on hold.** Nothing is written or run. John chose to [read the real loops](REAL_LOOPS_READING_PLAN.md) first.

## Why

The [loop test](../../prototypes/parent_softmax/LOOP_RESULT.md) is over: the direction layer isn't shown to beat counts of
descendants at finding a wrong link, and this page doesn't reopen that. But afterwards we saw that the two go wrong on different
loops. Where both cut the same link, it was the right one in 93.1% of 202 loops. Where they differed, each was right about equally
often.

So there may be a use for both together: **cut by rule where they agree, and leave the rest to a person or a larger model.** That
was seen after the result, on loops that are now used up. It needs new loops and a rule that's fixed beforehand.

## The rule

- **Direction** gives each link the layer's f for child and parent. **Counts** gives it log(1 + descendants of the parent) - log(1
  + descendants of the child), with every link inside the loop taken out. Both are as they were in the loop test, and nothing is
  fitted again.
- Each rule names the lowest of the links that would each break the loop.
- **The loop is cut only if each rule names exactly one link and it's the same one.** A tie in either rule, or two different
  links, means that the loop is left alone. There's no threshold.

## The loops

As before, one wrong link is added: a lower category becomes a parent of one that lies above it. The right answer is the added
link. The loops are new, and they come from the full English graph, 2.6 million categories, which is on John's PC.

- **No name from before.** Left out are all 31,218 names in the repository's slices, which include everything that the layer
  learned from, and every name of the same family as one of those. Labels for editors are left out too.
- **No real loop is touched.** The graph has 328 knots, sets of categories that lie above and below each other. Most are one small
  loop, but the largest has 1,622 categories and many loops. Each knot becomes one node that weighs as many categories as it
  holds, so the graph that links are added to has no loop, which is checked, and counts are still counts of categories. No knot
  may lie anywhere in an added loop, on none of the ways up and at no link that could be cut.
- **Two sets, each with 1,500 loops,** in an order set by a hash:

| Set | Loops | Why |
|---|---|---|
| Larger | 900 with two steps up, 300 with three, 300 with four or five | about the mix of the real knots of three and more |
| Pairs | 1,500 loops of two categories | 146 of the 328 knots in the real graph are pairs |

- **No two loops share** a category, a family of names or the chosen parent of their top category, across both sets. For each
  lower category, the upper one is picked by a hash too. Loops where only the added link would do are left out, because there
  every rule is right.
- **No pattern takes over.** At most three loops in a set share a group of either kind below.
- If the graph doesn't give 1,500 for a set under these limits, the test doesn't start, and nothing is encoded.

**Groups.** Loops can be alike in two ways, and each has its own grouping:

- **By place in the graph:** the category two steps above the top of the loop. If there are several, it's the one with the most
  categories below it, so that related loops end up together and no hash splits them.
- **By the pattern of the name** of the top category. Numbers, months, and names of places, people and peoples become a blank, so
  "Sports in Ohio" and "Sports in Iowa" are one. No list of places is needed: a word becomes a blank if it's written with a
  capital in at least nine of ten of its uses inside names of the graph, not counting first words. A name that is nothing but
  blanks goes by its place in the graph. This is fixed before the list is made.

## What decides

There are two rules to decide on, and two sets, so there are four answers. **All intervals are at 98.75%.** That's the planned
adjustment for four answers, and no promise that the draws catch every way in which loops are alike. They come from 10,000 draws
of whole groups, once for each grouping, and **the worse of the two counts.** In each draw everything is worked out anew, also
which loops counts are surest of.

**Cutting where both agree goes on** for a set if all four hold:

1. **Right:** where it cuts, the lower end of the interval is at least 85%.
2. **Enough:** it cuts at least half of all loops in the set. Loops that it leaves alone count as not cut.
3. **Worth the model:** it's right more often than counts alone on as many loops, those where counts are surest, and the interval
   of the difference lies above zero.
4. **Enough groups:** the loops that it cuts, and those that counts cut in the comparison, each make up at least 150 effective
   groups in both groupings.

Counts are surest where their lowest link and the next are furthest apart, and only loops where they name one link are in that
order. There are always as many of those as the rule cuts, since it needs one link from counts too. Loops tied at the last place
are left out and not split, and how many fewer that makes is reported. If it's more than two in a hundred, the comparison can't be
made and the third doesn't hold.

**Counts alone are a rule of their own,** the cheaper one: take all loops of a set together, cut the 60% where counts are surest,
and leave the rest alone. The 60% is fixed here, and doesn't come from how often the two rules agree. Ties at the last place are
left alone. This goes on if the first, second and fourth hold for it.

If both pass, agreement is used, as it's then better on as many loops. If only counts pass, no model is needed. If neither does,
neither goes on.

**How sure we can be.** On the used-up loops, the rule cut 61% and was right in 93%, against 84% for counts alone. This table is
only an illustration. It takes the two rules as if they cut unrelated loops, and it doesn't know how alike the new loops will be,
so the last column shows what happens if 1,500 are only worth 750.

| If it cuts 60% and is right in | and counts alone in | The first and third hold | If 1,500 are worth 750 |
|---|---|---|---|
| 93% | 84% | over 99% | about 96% |
| 90% | 85% | about 76% | about 40% |
| 90% | 87% | about 31% | about 14% |
| 85% | 84% | under 1% | under 1% |

These are shown and decide nothing:

- What agreement of counts with the closeness of the two names would do. That needs the encoder but no trained layer.
- Direction alone where it's surest, on as many loops.
- How often each rule is right on the loops left alone, since those go to a person or a larger model.
- All of it by steps, by the number of links to choose from, and apart for loops where a name has a number in it.
- **The harm of wrong cuts,** for the categories in the loop, in categories and not in nodes. Shown apart are the descendants that
  are wrongly lost, those wrongly gained, and how far the number ends up off, where the two can cancel. Each has the median, the
  95th percentile, the largest and the share of the five worst, for both rules.

Harm further up isn't worked out, because it would take a walk of the full graph for each category there. The number of categories
above the loop is given, but it isn't a measure of their harm.

## What it can't show

- **Real loops are harder.** An added link runs from far up to far down. An editor's wrong link may join two topics where neither
  is broader, or there may be no wrong link at all.
- **The recorded links count as right,** and some won't be.
- **The layer learned from topics in science and technology.** Most of the full graph is about people, places and years. If the
  rule fails there, it may still do for topics like those in the slices, and this test won't tell.

## Steps

| Step | Where | Needs |
|---|---|---|
| This plan | the cloud | dot's check |
| The code, tried on made-up categories, up to a whole rehearsal | the cloud | John's yes |
| Make the list of loops, links only, and freeze it by hash. The output shows how many there are and not how any rule does | John's PC, offline, processor | dot's check, then John's yes |
| Encode about 8,500 names and write f and the cosine for each link | John's PC, offline, processor | dot's check of the list, then John's yes |
| Score once | the cloud | dot's check of the table |

Each run has to be at the approved commit, leaves a mark and refuses a second try, as in the loop test. Nothing of John's folders
is used.

## After that

If a rule goes on, the next step is real loops. English Wikipedia has only 328 knots, so a person or two large models could also
read nearly all of them without any rule. Only the few largest are too big for that. **So this is mainly worth having for graphs
with many more loops, or for one that's rebuilt often.** A study of real loops needs its own plan, with judges who don't see what
a rule cuts, and with room for more than one good cut or for none.
