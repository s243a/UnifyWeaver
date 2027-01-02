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

Nothing is tuned for the drift. The result also lists the measured distance at each step beside the one this rule predicts, so it
shows whether the drift is really exponential.

**The pairs** come from the English slice in this repository, by a hash: for each category one parent, one category two, three and
four steps up, one sibling and one unrelated category. All 1,083 categories in the public examples are left out. So are two
categories that lie above each other, as in a loop. Three in ten categories are kept for the test, and no pair mixes the sides:
6,646 categories to learn from and 1,440 to test. Similar names can still stand on both sides, such as two decades.

The penalty is the only setting that's chosen, out of four, on a fifth of the learning groups.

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

**The text stays out of this repository.** It's under Wikipedia's licence. The receipt names pages and versions.

## The steps

| Step | Where | How often |
|---|---|---|
| `intros.py` reads about 750 articles, slowly, and keeps the text in a private folder | John's PC, on the internet | again after an error |
| `meaning_table.py` trains and tests the layer and works out both features for the 302 examples | John's PC, processor, offline | once |
| `meaning_gate.py` sets each feature beside name distance | the cloud | once |

The two that run once write a mark before the first name is encoded or the first fit, and refuse a second try, also after a crash.

**The screen.** Each feature is set beside distance alone on the 302, with whole groups left out. It goes on only with a lower mean
log loss, a 97.5% interval of the change below zero, no fewer right picks, and ten effective groups or more. 97.5% because two
questions are asked. The 302 were used before, so this is a screen and no independent test. If a feature fails, that's written up
and it isn't tried on John's folders.

## What counts as good enough

John asked this, and it changes what comes after the screen.

- **Several parents can be valid.** He may link a folder to more than one. So on his folders an answer is right if he calls it
  valid, and not only if it's his main parent.
- **The measure there** is at least one valid parent among two suggestions, with the number of suggestions beside it. A new feature
  has to beat two cheap rules used together: the closest name, and the fewest descendants among parents with 2 to 32 children.
- It can't be measured on the public examples. Most have two parents to choose from, so two suggestions are nearly always right.

## Later, each with John's own yes

- The features on his 100 folders, as a look. They were scored before and are no test.
- A large language model that picks without seeing his choice and without any memory of him, asked only where the two cheap rules
  differ. For all of Wikipedia it would label a few thousand examples for the softmax to learn from.
- New folders that he files himself, after any model has picked and before he sees its pick. Only these can show that a model files
  as he would.
- Rules in Prolog, if one kind of mistake is still common once content is in. Each costs time and its gain isn't clear yet.
