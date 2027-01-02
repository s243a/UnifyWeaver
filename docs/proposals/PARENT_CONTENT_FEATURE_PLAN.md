# A feature from what a category holds

Status: plan. No code, and nothing is encoded, fitted or scored.

## In short

On January 1 John said that descendants, children and distance hold too little independent information, and that content embeddings
would likely help a lot. The [public trial](../../prototypes/parent_softmax/PUBLIC_RESULT.md) points the same way: the two counts
added nothing to the distance between names there.

So this adds **one** number for each parent: how close the category is to *the other things that the parent holds*. The first version
uses the names of the parent's other subcategories, because they're already in the category graph. Article titles come next, only if
this isn't enough.

Take *Suspension bridges* with the parents *Bridges by type* and *Tension structures*. The names alone say little about the second one.
Its other subcategories, such as *Tents* and *Cable barriers*, say what kind of thing is filed there.

## The feature

For a category *c* and one of its parents *p*:

```
S(p, c) = p's direct subcategories, without c, without anything below c, and without housekeeping categories
content(p, c) = 1 − mean over s in S(p, c) of cosine(query: c, passage: s)
```

- **The encoder** is the pinned `intfloat/e5-small-v2`, and each name is encoded alone, as before.
- **The mean of the cosines, not the cosine with a mean vector.** Averaging many different vectors gives a short one, and its cosine
  comes out larger for a parent that holds many different things. Then the feature would measure size again.
- **At most 64 of them,** the first by a hash of their names, so that a large parent doesn't cost more and the choice has no order in it.
- **Fewer than two left:** the distance between the names stands in, and the number of such parents is reported.

**What may not be in it.** Nothing of the category that's being placed: not its name, nothing below it, and nothing from where John
filed it or from his folders at all. This goes for every parent, not only the right one. A test plants the category's own name and a
unique word below it, and checks that no parent's feature moves.

## Which models

| Model | Features |
|---|---|
| Name and content | distance, content |
| All four | descendants, children, distance, content |

*Name and content* is the one that's proposed. The counts didn't lower the log loss on the public examples, and a small set of folders
can't carry many weights. *All four* stands beside it. The three-feature model stays as it is, and so does its main comparison with
the closest name.

## Steps

1. **Code and made-up tests,** in the cloud.
2. **One table for the public examples,** from one run on John's PC on the processor, after his yes. Only the 302 examples of the *fit*
   side are used. The other 139 were scored once and aren't a test any more.
3. **Does it add anything?** Each group is left out in turn. Going on needs both of these for *name and content* against distance alone:
   a lower mean log loss, with the 95% interval over groups below zero, and no fewer right picks. This is development and no proof.
4. **If it doesn't,** stop here and write it up. Then article titles are the next plan. They need the page rows of Wikipedia's category
   links and its page titles, which this project can already read, but not in the graph file used here.
5. **If it does,** train it on John's 100 folders, after his yes, for a look with branches left out. Nothing is chosen from it.
6. **Then the one test on new folders,** in the same run as the three-feature model, after its own review and his yes.

## The test needs more folders

Too few of John's folders were filed in 2026 before an AI assistant also filed. A claim needs folders from parts of his tree whose
effective number is ten or more, as the [softmax design](PARENT_SOFTMAX_DESIGN.md) says. So the test waits for folders that John files
himself from now on, each with the Wikipedia category page in it and in its parent. They have to be marked in some way as his own
choice, and how is up to him. Until then, every result on his folders is a look.

## What could go wrong

- **Small parents.** With two or three other subcategories the mean is noisy. The report splits the result by how many there were.
- **Mixed parents.** A parent can hold several unrelated kinds of things, and then the mean is low although one kind fits well. The
  closest few would catch that, but they get closer with size alone. So that isn't used, and the report says how often a parent with
  a low mean was the right one.
- **Names are still names.** Subcategory names say more than one name does, but less than articles would.

## Privacy

Everything in steps 1 to 4 is public Wikipedia data. From step 5 on, the rules of the softmax design hold: results, sizes and weights
stay private unless John says otherwise, and folder names never leave his PC.
