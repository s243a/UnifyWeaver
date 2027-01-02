# Can a loop be cut by rule where direction and counts agree?

**Status: a plan. Nothing is written or run.** John asked for the plan on January 2.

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
- **No real loop is touched.** The graph has 328. Each counts as one node that stands for all its categories, so the graph that
  links are added to has no loop and its counts stay right. Such a node is never part of an added loop.
- **Two sets, each with 1,500 loops,** in an order set by a hash:

| Set | Loops | Why |
|---|---|---|
| Larger | 900 with two steps up, 300 with three, 300 with four or five | about the mix of the real loops of three and more |
| Pairs | 1,500 loops of two categories | 146 of the 328 real loops are pairs |

- **No two loops share** a category, a family of names or the chosen parent of their top category, across both sets. For each
  lower category, the upper one is picked by a hash too. Loops where only the added link would do are left out, because there
  every rule is right.
- If the graph doesn't give 1,500 for a set, the test doesn't start, and nothing is encoded.

Names like "Sports in Ohio" and "Sports in Iowa" follow one pattern but are two families, so loops may still be alike. So every
interval draws whole groups, and a group is a category two steps above the top of a loop, picked by a hash.

## What decides

The larger loops and the pairs each get their own answer. For each set, **the rule goes on only if all four hold:**

1. **Right:** where it cuts, the lower end of the 95% interval is at least 85%.
2. **Enough:** it cuts at least half of all loops in the set. Loops that it leaves alone count as not cut.
3. **Worth the model:** it's right more often than counts alone on as many loops, those where counts are surest, and the 95%
   interval of the difference lies above zero. Counts are surest where their lowest link and the next are furthest apart. If that
   order is tied at the last place, the tied loops share it.
4. **Enough groups:** the loops that it cuts make up at least 150 effective groups.

The intervals come from 10,000 draws of whole groups. In each draw everything is worked out anew, also which loops counts are
surest of.

**If only the third fails,** the model isn't worth its cost. Then counts alone are held to the first, second and fourth on those
same loops. If they pass, the cheaper rule goes on in its place. If they don't either, neither does.

**How sure we can be.** On the used-up loops, the rule cut 61% and was right in 93%, against 84% for counts alone. In this table
each loop counts as its own group, and the two rules as if they cut unrelated loops.

| If it cuts 60% and is right in | and counts alone in | Chance that the first and third hold, with 1,500 loops |
|---|---|---|
| 93% | 84% | over 99% |
| 90% | 85% | about 90% |
| 90% | 87% | about 52% |
| 85% | 84% | about 2% |

These are shown and decide nothing:

- What agreement of counts with the closeness of the two names would do. That needs the encoder but no trained layer.
- Direction alone where it's surest, on as many loops.
- How often each rule is right on the loops left alone, since those go to a person or a larger model.
- All of it by steps, by the number of links to choose from, and apart for loops where a name has a number in it.
- **The harm of wrong cuts:** for the categories in the loop, how many descendants they wrongly lose or gain. Shown are the
  median, the 95th percentile and the largest, with the share of the five worst, for this rule and for counts alone on as many
  loops. What happens further up isn't worked out, only how many categories lie there.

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
| The code, tried on made-up categories | the cloud | John's yes |
| Make the list of loops, links only, and freeze it by hash. The output shows how many there are and not how any rule does | John's PC, offline, processor | dot's check, then John's yes |
| Encode about 8,000 names and write f and the cosine for each link | John's PC, offline, processor | dot's check of the list, then John's yes |
| Score once | the cloud | dot's check of the table |

Each run has to be at the approved commit, leaves a mark and refuses a second try, as in the loop test. Nothing of John's folders
is used.

## After that

If the rule goes on, the next step is real loops. There are only 328 in all of English Wikipedia, and one has 1,622 categories, so
a person or two large models could also read nearly all of them without any rule. **So this rule is mainly worth having for graphs
with many more loops, or for a graph that's rebuilt often.** A study of real loops needs its own plan, with judges who don't see
what a rule cuts, and with room for more than one good cut or for none.
