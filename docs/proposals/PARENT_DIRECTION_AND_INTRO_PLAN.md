# Direction and article intros as features for choosing a parent

**Status: code and made-up tests only.** Nothing has been encoded, fetched or scored. It replaces an earlier plan that compared
subcategory names, which was never run. It builds on [the softmax](PARENT_SOFTMAX_DESIGN.md).

## Why

On public examples the softmax on descendants, children and name distance showed
[no clear gain over the closest name](../../prototypes/parent_softmax/PUBLIC_RESULT.md). All three see little: two counts and two
short names. This adds two things they can't see.

1. **Direction:** is the other category broader, or is it a neighbour?
2. **Content:** what the two categories are about, from the first lines of their Wikipedia articles.

## Direction

The cosine of e5-small-v2 can't tell a parent from a child, also with its `query:` and `passage:` prefixes: 0.515, where 0.5 is
chance. A trained layer on the same vectors reached 0.922
([report](../../prototypes/mu_cosine/REPORT_eval_methodology.md), section 4.6). So e5 stays as it is, and a layer is trained on top.

**The score.** `f(a, b) = -f(b, a)` holds by construction, because every feature changes sign when the two change places. With `q`
and `p` for a name's two unit vectors, the features are `q(a) - q(b)`, `p(b) - p(a)` and `q(a)p(b) - q(b)p(a)`, number by number.

**The answer it learns**, with John's two ideas: meaning drifts with each step, and the distances themselves say how fast.

```
gamma   = 1 - (mean distance to a parent) / (mean distance to an unrelated category)
d(a, b) = gamma^(steps - 1)   b is that many steps above a, up to four
d(a, b) = 0                   siblings and unrelated categories
d(b, a) = -d(a, b)
```

`f` is a logit, and `tanh(f / 2)` is the layer's estimate of `d`. Siblings and unrelated categories are both at zero because this
is a score of direction and not of relatedness. Closeness stays a feature of its own.

Nothing is tuned for the drift. That meaning fades by the same share at each step is an assumption fixed in advance. The result
lists the measured distance at each step beside the one this rule predicts, so it shows how well that holds.

**The pairs** come from the English slice in this repository, by a hash: for each category one parent, one category two, three and
four steps up, one sibling and one unrelated category.

- **Loops and far links.** Links are followed all the way up, however far. Two categories in one loop are never a pair. A sibling or
  an unrelated category lies neither above nor below the child at any distance. "Unrelated" means far off in this graph, and it's
  no proof that the subjects have nothing in common.
- **Families.** A family is the name as the encoder gets it, without numbers, months and capitals, so "1950s in robotics" and
  "1960s in robotics" are one. Three in ten families are for the test, and no pair mixes the sides.
- **Left out:** the families of all 1,083 categories in the public examples.

| | Children | Families | Parents, effective |
|---|---|---|---|
| To learn from | 6,345 | 5,848 | 746 |
| To test | 1,371 | 1,325 | 309 |

The split was fixed before anything was encoded. `direction_pairs.py` prints the counts for each kind of pair.

The penalty is the only setting that's chosen, out of four, on a fifth of the learning families. Pairs with one name in that fifth
are left out of the choice, and `gamma` comes from the other four fifths. Then the layer is fitted on all of them.

**What the test reports**, on categories the layer hasn't seen, with intervals over whole parents:

- how often upwards scores above downwards, for one to four steps, beside plain closeness;
- how often the parent scores above a sibling, by direction alone and by closeness alone. John expects direction to do this too.

**First use: breaking loops.** To count in a graph without loops, the link to cut is the one that runs backwards, and that is easier
than finding the best parent. `acyclic` puts in the links with the strongest direction first and cuts one that would close a loop.
Links outside loops all stay. No run on the full graph is part of this plan.

## Article intros

For each category: the article that its page names as the main one, else the article with the same name. At most two paragraphs and
150 words, put after the name. Without an article the name stands alone. The feature is the distance between the two texts, with
the same encoder and prefixes.

They come before summaries written for John's folders, because every possible parent has a category on Wikipedia, and only some have
a folder. In an earlier test on filing, summaries for some of the folders only made the comparison uneven.

**The text stays out of this repository.** It's under Wikipedia's licence. The receipt names the category page, the article, their
versions, any redirect, the time and a hash of each text. The text is what Wikipedia gave at that time. The version named beside it
is the one current then, and that's no proof that the lines were cut from exactly that version.

Every title has to come back, as a page or as one that doesn't exist. An answer that's cut short or lacks a part stops the step, so
a fault never passes for a missing article. Only the public names are sent, and nothing about John's folders.

## The steps

| Step | Where | How often |
|---|---|---|
| `intros.py` reads about 750 articles, slowly, and keeps the text in a private folder | John's PC, on the internet | again after an error |
| `meaning_table.py` trains and tests the layer and works out both features for the 302 examples | John's PC, processor, offline | once |
| `meaning_gate.py` sets each feature beside name distance | the cloud | once |

The intros are checked by their receipt before the table is made, and each of the two steps on John's PC needs his own yes.

The two that run once write a mark before the first name is encoded or the first fit, and refuse a second try, also after a crash.

**The screen.** Each feature is set beside distance alone on the 302, with whole groups left out. It goes on only with a lower mean
log loss, a 97.5% interval of the change below zero, no fewer right picks, and ten effective groups or more. 97.5% because two
questions are asked. The 302 were used before, so this is a screen and no independent test. If a feature fails, that's written up
and it isn't tried on John's folders.

## What counts as good enough

John asked this, and it changes what comes after the screen.

- **Several parents can be valid.** He may link a folder to more than one. So on his folders an answer is right if he calls it
  valid, and not only if it's his main parent.
- **The measure there** is at least one valid parent among the suggestions. A new feature has to beat two cheap rules used together,
  the closest name and the fewest descendants among parents with 2 to 32 children, with the same number of suggestions.
- **It's another question than before.** The earlier results for the main parent stay as they are. John marks every possible parent
  as valid or not before he sees any suggestion, and how he does that is fixed first.
- It can't be measured on the public examples. Most have two parents to choose from, so two suggestions are nearly always right.

## Later, each with John's own yes

- The features on his 100 folders, as a look. They were scored before and are no test.
- Two large language models from different companies, without his choice, any memory of him or each other's answer. Each splits 100
  points over the possible parents, or says that none fits. The average can be an answer to learn from, or each one's share a
  feature. They'd be asked only where the two cheap rules differ. For all of Wikipedia they'd label a few thousand examples.
- New folders that he files himself, after any model has picked and before he sees its pick. Only these can show that a model files
  as he would.
- Rules in Prolog, if one kind of mistake is still common once content is in. Each costs time and its gain isn't clear yet.
