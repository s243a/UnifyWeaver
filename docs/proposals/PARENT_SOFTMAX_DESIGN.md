# A trained softmax that picks a category's parent

Status: design, for review. Nothing is fitted on John's folders, and no result exists.

## In short

John asked on January 1 for a softmax model with three features, **descendants, children and distance in meaning**, like the
one in auto-search-grammar. It gives every parent of a category a probability, so it can suggest a home and also say how sure
it is. Each single rule in the [Pearltrees test](PEARLTREES_PARENT_TEST_PLAN.md) uses one number. This model weighs all three.

- **It learns from** the 100 folders that were already scored. They are spent as a test, and that doesn't stop them from being
  examples.
- **It's tested once on** folders filed in 2026, which no rule has been scored on.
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
is one answer and no seed. λ isn't searched.

**What it can't learn from**

- **A category with one parent** says nothing, since its probability is 1 whatever the weights. Those are left out.
- **Parents with equal features** get equal probabilities. A tie at the top shares the credit, as in the Pearltrees test.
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

So a parent is never a candidate if its name is one of these two, starts with "Template", "Wikipedia", "Articles", "Pages" or
"Commons", or contains "hidden categories" or "tracking categories". The list is fixed here, before any score, for the public
examples and for John's folders.

**This also bears on the Pearltrees test.** It kept such parents as candidates. How many of its 100 folders had one isn't known. If
many did, part of each rule's lead over a blind pick came from avoiding them. Its totals stay as they are. The count can come from
the same run on John's PC as step 4, and it would stay private unless he says otherwise.

### B. John's folders

| Set | Folders | Use |
|---|---|---|
| Filed before 2026, already scored | 100, fewer without housekeeping parents | learn, and a first look by leaving branches out |
| Filed in 2026 | 134 at most | test |
| The old account, apart from the 100 | 5 | a private look, as before |

The 134 are the 240 in the Pearltrees plan less its 106 older ones. "At most", because folders also need a main parent that is a direct Wikipedia parent, and at least two parents that aren't housekeeping. Of the 106 older
ones 100 passed with housekeeping parents counted. Counting them needs the full graph on John's PC.

**The 100 are not a test again.** Their totals are known, and this design was written by someone who has seen them. So whatever
the model gets on them is a description, also when branches are left out.

## The public trial

1. Categories that share a candidate form one group, and a group goes to *fit* or *test* as a whole, by a hash of its first name in
   the alphabet. So no parent stands on both sides. About two thirds go to fit. There are 156 groups, and the largest holds 68 of
   the 441.
2. Counts come from the full English graph, as for John's folders.
3. Fit once, test once. The measures are those below.

## The test on John's folders

Fit on the 100, freeze the weights, the scaling and everything that's read by hash, and then score the new folders once.

**What it's compared with**, on the same folders: the closest name, `closest_span/3`, fewest descendants, fewest children (the
default), a blind pick, and the model fitted on public examples only.

**The main question:** does the model pick the main parent more often than the *closest name* does, on all new folders together?
That rule was the best single one on the 100. It was chosen after seeing them, so on the 100 it has an unfair lead, and on new
folders it hasn't.

**Measures**

- Right picks, with shared credit for ties.
- Mean log loss, which also rewards being sure only when right. Against a blind pick, and against a softmax on each feature alone.
- **Suggest or ask:** how often it's right when it only speaks above a probability. That probability is set beforehand, on the
  100 with branches left out: the lowest at which 70% of its suggestions are right. If there's none, this part is dropped.

**Words the report may use.** The model "picks better on these folders" than another rule only if it leads by at least 10 points
and the 95% interval of the lead is above zero. The interval comes from drawing whole branches, two levels below the folder John
named, 10,000 times. Anything else is "no clear difference".

**What the size allows.** With about 125 folders, and the two differing in about 3 of 10, the interval is about 9 points to
either side, and wider if the branches are uneven. So only a large gain can show. The branch counts are checked before the
freeze. If their effective number is below 10, there is no interval and no such wording, only numbers. That is decided before any
score.

**The assistant's filing.** Nobody knows which 2026 folders it filed. It may have looked at Wikipedia's parents itself. So the
folders from before it started are looked at by themselves too, for John only, like every breakdown by date.

## What each outcome changes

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
2. Code and made-up tests, in the cloud.
3. Public trial. The counts from the full graph and the vectors of the public names come from one run on John's PC, on the
   processor, after his yes. Everything else runs in the cloud.
4. Count the new folders and freeze, on John's PC, after his yes.
5. One fit and one score, after his yes. Publishing needs its own.
