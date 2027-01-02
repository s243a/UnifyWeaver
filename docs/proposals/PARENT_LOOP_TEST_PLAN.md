# Can the direction layer tell which link to cut in a loop?

**Status: run and scored once, on January 2.** [Direction isn't shown to beat counts](../../prototypes/parent_softmax/LOOP_RESULT.md), so it
doesn't go on. The rest of this page is the plan as it was fixed beforehand.

## Why

The [direction layer](../../prototypes/parent_softmax/MEANING_RESULT.md) didn't help to choose between a category's recorded
parents. But it does tell which of two categories is broader, and that's what it takes to find a link that points the wrong way.
Loops are where such links do harm: descendants can't be counted until each loop is cut, and a wrong cut loses a good link. This was
John's idea.

UnifyWeaver cuts loops by file order today. [Counts of descendants](CATEGORY_PARENT_MEANING_DESIGN.md) are another rule, and they
need no model. So the layer has to beat counts to be worth its cost.

## The test: planted links

Take a category and one that lies two to five steps above it, and add the link that makes the lower one a parent of the upper one.
That closes a loop, and the added link is the wrong one. Each rule then says which link to cut. **The right answer is the added
link.** It isn't what file order cuts, nor what was cut when the layer was trained.

- **Where:** the English slice in this repository, without labels for editors, and without the 23 categories that are in a real
  loop.
- **Unseen names only:** no category in a loop may have a name from the families that the layer learned from. That leaves two
  pools: the families held back for its test, and those of the public examples. Nothing was fitted to either, but totals on both are
  known and published. So this is evidence for development and no fresh confirmation, and the two pools are also reported apart.
- **Within a set, no two loops share a category or a family of names.** They're taken in an order set by a hash, so nobody picks them.
- **All ways up count.** If there are several ways from the lower category to the upper one, all of them are in the loop.

**The cut** is made as UnifyWeaver does: the fewest links that break the loop, and here one always will. Where several links would
each do, the rule picks one. Where only the added link would do, every rule is right, so those 10 loops are left out.

**Frozen before any name is encoded:** the list of loops, the links as they were with everything above each category, and for each loop
all links that would do. The code checks that each such cut really leaves no loop, also where there are several ways up.

| | Loops |
|---|---|
| Loops with a choice | 330 |
| Steps up: two, three or more | 279, 51 |
| Links to choose from: two, three, four or more | 9, 278, 43 |
| Groups, by a parent of the top category | 267, an effective 208 |
| Names to encode | 1,080 |

## The rules

Each gives every link a number, and the lowest is cut. On a tie each link counts equally, for the share of right answers and for the harm done.

| Rule | Number for a link | Role |
|---|---|---|
| **Direction** | the layer's f for child and parent | what's tested |
| **Counts** | log(1 + descendants of the parent) - log(1 + descendants of the child), both on the same graph, with every link inside the loop taken out, the added one too | the rival |
| **Closeness** | the cosine of the two names in the same vectors | the rival |
| Chance | one over the number of links to choose from | shown |

- **No rule is told which link was added.** All see the same graph, loop included.
- **Counts are strong here.** They find the added link in 72.6% of the 330, and chance in 32.5%. That's known from the design stage:
  it was worked out to size the test, before this plan was fixed. Nothing is known yet of direction or closeness.
- **Closeness is a rival for a reason.** An added link joins categories that are two or more steps apart, so cutting the link
  between the least similar names may do well with no sense of direction at all.
- **File order says nothing about an added link**, because the link isn't in the file. Any place given to it would be made up. So
  chance stands in for it.

## What decides

Direction goes on only if all three hold:

1. It's right more often than counts, and the 95% interval of the difference lies above zero.
2. The same against closeness.
3. There are at least 150 effective groups.

Both rivals have to be beaten, so the intervals need no correction. They come from 10,000 draws of whole groups. If direction and
counts disagree on about a third of the loops, a gap of about eleven points would be found four times in five, and a smaller one may
be missed.

**If it goes on,** the next step is real loops, below. **If it doesn't,** the result is "no demonstrated
improvement" over the rival that it didn't beat. That doesn't prove the rival better. It's written up, and the layer isn't tried on
loops again with these names.

These are shown and decide nothing:

- Loops of two categories: a second set of 1,058, each with two links to choose from. It shares 829 names with the 330, so it's no
  independent evidence. The layer's answer there is also close to what its own test already showed, 86.8% on other pairs. Counts get
  75.5%.
- Right answers by the number of steps and of links, and for the two pools apart.
- The harm done: how many pairs of a category and one above it are lost, and how many categories then have a wrong number of
  descendants. A few loops would lose very much, so the median and the largest are shown beside the mean.
- A second way to cut, which puts the strongest links in first and drops each one that would close a loop. It may drop more than one
  link, so good links lost are counted.

## What it can't show

- **Real loops are harder.** An editor's wrong link often joins two topics where neither is clearly broader. An added link always
  points from far up to far down, and the layer is known to do better with more steps.
- **The recorded links may be wrong themselves.** They count as right here.
- **The slice is small**, so its counts of descendants are smaller than those of all of Wikipedia. Counts may do better on the full
  graph.

## Steps

| Step | Where | Needs |
|---|---|---|
| The code, tried on made-up categories, and the list of loops, frozen by hash | the cloud | John's yes |
| Encode the names and write f and the cosine for each link. First it reproduces the published scores of the 747 parents, so that it's the same layer and encoder | John's PC, offline, processor | dot's check, then John's yes |
| Score once | the cloud | dot's check of the table |

Nothing of John's folders is used. The run on his PC needs a clean checkout of the approved commit, checks the list and its receipt
against the links in this repository, and leaves a mark in one fixed folder, so a second run is refused from any checkout. Each row it
writes carries the hash of its loop's links, so a score can't end up at another loop. The score refuses a second run too.

## Later: real loops

Only if direction goes on. A small sample of real loops from the full graph is read by two models from different companies, blind to
every rule's cut. For each link they say whether it points the right way, the wrong way, could go both ways, or neither. A loop
where no link is clearly wrong is a fair answer. That needs its own plan, dot's check and John's yes.
