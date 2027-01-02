# A feature from what a category holds

Status: plan, with code and tests on made-up graphs in `prototypes/parent_softmax/` (`content.py`, `content_table.py`,
`content_gate.py`). No real name is encoded yet, and nothing is fitted or scored.

## In short

On January 1 John said that descendants, children and distance hold too little independent information, and that content embeddings
would likely help a lot. In the [public trial](../../prototypes/parent_softmax/PUBLIC_RESULT.md) the two counts didn't improve the
observed log loss over the distance between names.

So this adds **one** number for each parent: how close the category is to *the other things that the parent holds*. The first version
uses the names of the parent's other subcategories, because they're already in the category graph. Article titles come next, only if
this isn't enough.

Take *Suspension bridges* with the parents *Bridges by type* and *Tension structures*. The names alone say little about the second one.
Its other subcategories, such as *Tents* and *Cable barriers*, say what kind of thing is filed there.

## The feature

For a category *c* and one of its parents *p*:

```
S(p, c) = p's direct subcategories, without c, without anything that can be reached below c, and without housekeeping
content(p, c) = 1 − mean over s in S(p, c) of cosine(query: c, passage: s)
```

- **The encoder** is the pinned `intfloat/e5-small-v2`, and each name is encoded alone, as before.
- **The mean of the cosines, not the cosine with a mean vector.** The second is the first divided by the length of the mean vector, and
  that is short for a parent that holds many different things. This takes that effect away. It doesn't take away every dependence on
  how large or mixed a parent is.
- **At most 64 of them,** the first by a fixed hash of their names. So a large parent doesn't cost more, and the order of the file
  doesn't matter. Names that read the same count once.
- **Fewer than two left:** the distance between the names stands in. Such parents are counted apart from those with content.

**What may not be in it.** Nothing of the category that's being placed: not its name, nothing below it, and nothing from where John
filed it or from his folders at all. This goes for every parent, not only the right one. "Below" is everything that can be reached in
the full English graph, through loops as well, and every category there whose name reads the same as one of those. Redirects
between categories aren't in the graph, so they aren't followed. It's taken out before any
names are chosen. A test plants a word found nowhere else below the category and under the other parent, and checks that no choice
and no value moves. Links that Simple English keeps aren't used either.

## Which models

| Model | Features |
|---|---|
| Name and content | distance, content |
| All four | descendants, children, distance, content |

*Name and content* is the one that's proposed, because a small set of folders can't carry many weights. *All four* stands beside it and
won't be picked afterwards for doing better. Both are secondary: the three-feature model stays as it is, and so does its main
comparison with the closest name.

## Steps

1. **Code and made-up tests,** in the cloud.
2. **One table for the public examples,** from one run on John's PC on the processor, after his yes. Only the 302 examples of the *fit*
   side are used or encoded. The other 139 were scored once and aren't a test any more.
3. **Does it add anything?** Each group is left out in turn, and scaling and weights come from the others alone. *Name and content* goes
   on only if, against distance alone, its mean log loss is lower, the 95% interval of the difference lies below zero, and it has no
   fewer right picks, where a tie shares its credit. The interval draws whole groups 10,000 times, and one drawn twice counts twice. It
   needs an effective number of ten groups; these have 14.0. This is a screen for development and no independent test.
4. **If it doesn't,** stop here and write it up. Then article titles are the next plan. They need the page rows of Wikipedia's category
   links and its page titles, which this project can already read, but not in the graph file used here.
5. **If it does,** train it on John's 100 folders, after his yes, for a look with branches left out. Nothing is chosen from it.
6. **Then the one test on new folders,** in the same run as the three-feature model, after its own review and his yes.

## The test needs more folders

Too few of John's folders were filed in 2026 before an AI assistant also filed. A claim needs folders from parts of his tree whose
effective number is ten or more, as the [softmax design](PARENT_SOFTMAX_DESIGN.md) says. So the test waits for folders that John files
himself from now on, each with the Wikipedia category page in it and in its parent. They have to be marked in some way as his own
choice, and how is up to him. Until then, every result on his folders is a look.

Before the first of them is collected, these are fixed in writing:

- which folders count, and that none of their categories is among the 100 or the earlier new ones,
- the day on which collecting ends, or the number of branches, whichever rule John picks,
- the one main comparison.

No folder is added after a result is seen. John sees no suggestion from a model while he files them. The few folders from before
October stay a set of their own.

## What could go wrong

- **Small parents.** With two or three other subcategories the mean is noisy. The report splits the result by how many there were.
- **Mixed parents.** A parent can hold several unrelated kinds of things, and then the mean is low although one kind fits well. The
  closest few would catch that, but they get closer with size alone. So that isn't used, and the report says how often a parent with
  a low mean was the right one.
- **Names are still names.** Subcategory names say more than one name does, but less than articles would.

## Privacy

Everything in steps 1 to 4 is public Wikipedia data. From step 5 on, the rules of the softmax design hold: results, sizes and weights
stay private unless John says otherwise, and folder names never leave his PC.
