# A trained softmax that picks a category's parent

Status: design, with code in `prototypes/parent_softmax/`. The public trial ran once and showed
[no clear gain over the closest name](../../prototypes/parent_softmax/PUBLIC_RESULT.md). The model hasn't seen John's folders.

## In short

John asked on January 1 for a softmax model with three features, **descendants, children and distance in meaning**, like the
one in auto-search-grammar. It gives every parent of a category a probability, so it can suggest a home and also say how sure
it is. Each single rule in the [Pearltrees test](PEARLTREES_PARENT_TEST_PLAN.md) uses one number. This model weighs all three.

- **It learns from** the 100 folders that were already scored. They are spent as a test, and that doesn't stop them from being
  examples.
- **It's tested once on** newer folders that John filed himself, which no rule has been scored on. There are few so far, so a clear
  answer needs more of them.
- **Before that,** it's tried on public examples from two Wikipedias, which need none of John's data.

## The model

The one in auto-search-grammar (`src/traversal/trackg_softmax.py`), which was also used for the combined re-ranker in
`prototypes/embedding_student_sweep/`. It's written again here from its definition, for sets of candidates that differ in size.
For category *i* and each parent *j* that Wikipedia gives it:

```
z_ij = x_ij · w                    no intercept, since a shift of all parents cancels
P_ij = softmax over i's parents
loss = mean_i of −Σ_j q_ij log P_ij  +  (λ/2)·‖w‖²         λ = 0.01, the value used in both places
```

| Feature | Value |
|---|---|
| descendants | log(1 + distinct categories below the parent) |
| children | log(1 + distinct direct children) |
| distance | 1 − cosine of the two names, pinned `intfloat/e5-small-v2`, as in the Pearltrees test |

Each feature is centred and scaled by its mean and standard deviation over the rows it's fitted on. The loss is convex, so there
is one answer and no seed. λ isn't searched. Newton's method has to bring the largest gradient below 1e-10 with finite weights. A
feature with the same value everywhere stops the fit. When groups are left out, each fit does its own scaling.

**What it can't learn from**

- **A category with one parent** says nothing, since its probability is 1 whatever the weights. Those are left out.
- **Parents with equal features** get equal probabilities. They are compared after rounding to nine decimals. A tie at the top shares
  the credit, as in the Pearltrees test.
- **Descendants and children rise together.** So the two weights can trade places with little change in the picks. The weights
  are shown with and without each feature, and no single one is read as "what matters".

## Examples to learn from

### A. Public: what Simple English keeps

Simple English Wikipedia files many of the same categories and often keeps only some of the parents. Take a category in both,
and only the English parents that exist as categories in Simple English too. The ones Simple English also files it under are the
answer, in equal shares.

The two slices in this repository give **441** such categories, without housekeeping parents (below). In 294 of them Simple English
keeps exactly one. Most have two or three candidates. Only the links and some parents' names have been looked at, and no feature
or rule.

This is another question than John's. Editors of a smaller wiki choose what to keep, and that isn't one person's best home. It
serves to check that the model and its code work on real names and counts, and to see whether what it learns there carries over.

### Housekeeping parents are left out

With them there would be 844 examples. In 351 of those one candidate is `Categories_requiring_diffusion`, a label for editors that
says nothing about the subject. `Container_categories` is another. Any rule that avoids huge parents gets these right for free.

So a parent is never a candidate if its name is one of these two, starts with the word Template, Templates, Wikipedia, Wikipedians,
Articles, Pages or Commons, or contains "hidden categories" or "tracking categories". Underscores and runs of spaces become one
space first, and capitals don't matter. The list is fixed here, before any score, for the public examples and for John's folders.

If a folder's own main parent is housekeeping, the folder is left out and counted. No other answer is put in its place.

**This also bears on the Pearltrees test.** It kept such parents as candidates, and how common they were in its 100 folders isn't
known. Part of a lead over a blind pick may reflect avoiding them. Its totals stay as they are.

### B. John's folders

| Set | Folders | Use |
|---|---|---|
| Filed before 2026, already scored | 100, fewer without housekeeping parents | learn |
| Filed in 2026, before October | few | **the test** |
| Filed from October 2026 on, when an AI assistant also filed | the rest of 134 at most | a private look, apart from the test |
| The old account, apart from the 100 | 5 | a private look, as before |

The 134 are the 240 in the Pearltrees plan less its 106 older ones. "At most", because folders also need a main parent that is a
direct Wikipedia parent, and two parents that aren't housekeeping. Counting them needs the full graph on John's PC.

A category that's also among the 100 is left out of the test, whatever folder stands for it. The exact list, what was left out and
why, and the answers are frozen by hash before the fit.

**The 100 are not a test again.** Their totals are known, and this design was written by someone who has seen them. So whatever
the model gets on them is a sign for development, also when branches are left out, and no estimate of how it does on new folders.

## The public trial

1. Categories that share a candidate form one group, and a group goes to *fit* or *test* as a whole, by a hash of its first name in
   the alphabet. So no parent stands on both sides. About two thirds go to fit. There are 156 groups, and the largest holds 68 of
   the 441.
2. Counts come from the full English graph, as for John's folders.
3. Fit once, test once. A top pick is right if it's any parent that Simple English keeps. The log loss uses equal shares for all of
   them.
4. The model is set beside the closest name, fewest descendants, fewest children, a blind pick, and fewest descendants among parents
   with 2 to 32 children. That last one is in the style of `closest_span/3`. It counts distinct children without a link to itself
   and shares a tie, so it isn't that rule exactly. A lead gets the same wording limits as below, with "these examples" in it.
5. Every input is held against a fixed hash before a name is encoded. The table has to match the examples exactly, apart from names
   that the full graph lacks, which its receipt lists. The fit starts only with the approved table's hash, and only once.
6. Nothing in the model for John's folders is changed because of it, and it says nothing about what John would choose.

## The test on John's folders

Fit on the 100, freeze the weights, the scaling and everything that's read by hash, and then score the new folders once.

**What it's compared with**, on the same folders: the closest name, `closest_span/3`, fewest descendants, fewest children (the
default), a blind pick, and the model fitted on public examples only.

**The main question:** does the model pick the main parent more often than the *closest name* does, on the folders that John filed
in 2026 before October? That rule was the best single one on the 100. It was chosen after seeing them, so on the 100 it has an
unfair lead, and on new folders it hasn't. All other comparisons are exploratory.

**Measures**

- Right picks, with shared credit for ties.
- Mean log loss, which also rewards being sure only when right. Against a blind pick, and against a softmax on each feature alone.
- **Suggest or ask:** it suggests only when its top probability reaches a limit, and never on a tie. The limit is set beforehand on
  the 100, with branches left out: the lowest at which 70% of its suggestions are right, with at least 20 suggestions from five
  branches or more. If there's none, this part is dropped. The report gives how many it got right, got wrong and would ask about.
  The model's probabilities are scores, and 70% there is no promise for new folders.

**Words the report may use.** The model "picks better on these folders" than another rule only if it leads by at least 10 points
and the 95% interval of the lead is above zero. The interval comes from drawing whole branches, two levels below the folder John
named, 10,000 times. A branch drawn twice counts twice, and the lead is the mean over folders. The lead without the largest branch
stands beside it. Anything else is "no clear difference".

**The size decides first.** If the branches' effective number, (Σn)²/Σn², is below 10, there is no interval and no such wording,
only numbers. That is counted before the freeze and before any score. No later folders are added and no limit is moved to get
there.

**This will most likely happen now.** Few folders were filed in 2026 before October. So a test that can tell needs more folders that
John files himself, each with the Wikipedia category page in it and in its parent. Until then the model can be built, tried on
the public examples and looked at on his, without a claim that it picks better.

## What each outcome changes

- **Too few folders for a claim:** the numbers are written up for John, and the test waits for more folders.
- **The model picks better than the closest name:** a reason to plan it as an opt-in way to pick a parent. The default stays.
- **No clear difference:** the simplest rule that does as well is the better choice, and the numbers are written up.
- **It's often right when it's sure:** John's filing tools could suggest a home then, and ask him otherwise.

If it's ever used in Prolog, a weighted sum of three features can go in the fourth column of `spans/4`, as in the
[meaning design](CATEGORY_PARENT_MEANING_DESIGN.md), and the kernels run unchanged.

## Checks on made-up data

- The fit finds weights that were planted, and equals a plain second solver.
- Its gradient equals finite differences, and its picks don't change with the order or the number of other categories.
- Folders filed at random give a blind score, and folders filed by one feature give that feature the weight.
- The fitted file has no answer of a test folder in it: the code that fits never opens them.
- A single parent, an empty set, a non-finite feature or a repeated candidate stops the run or is left out, as the design says.

## Privacy

As in the Pearltrees test. Folder and category names, numbers and links of John's stay on his PC. The weights come from 100 of his
folders, three numbers and their scaling, and are published only if he says so. The same goes for every result.

## Steps

1. dot checks this design.
2. Code and made-up tests, in the cloud. Done for the model, the public trial and John's folders (`filing.py`).
3. Public trial. The counts from the full graph and the vectors of the public names come from one run on John's PC, on the
   processor, after his yes. Everything else runs in the cloud. Done once, on January 2, 2027.
4. Train on the 100 and count the new folders, on John's PC, after his yes. The 100 have to be the ones of the Pearltrees test, by the
   hashes that it froze. Training doesn't make the sets of new folders. Counting uses their main parents to see which can be tested,
   and gives sizes only.
5. Plan a feature from a category's content. John said on January 1 that the three features hold too little independent information.
   What stands for a parent's content may hold nothing of the folder being tested: not the category itself, nothing below it, and
   nothing that comes from where John filed it. That goes for every candidate, not only the main parent.
6. Freeze the new folders, then one fit and one score, each after his yes. There are few and they count once, so this waits until the
   content model can be scored in the same run. The weights are saved before the new folders' main parents are opened. Publishing
   needs its own yes.
