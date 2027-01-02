# Direction and content: neither feature passed the development screen

Run once on January 2, 2027, by [the plan](../../docs/proposals/PARENT_DIRECTION_AND_INTRO_PLAN.md) that was fixed before any name was
encoded. Both features fail the screen, so neither is tried on John's folders. The direction layer does tell up from down, which is
another job.

## The screen

302 public examples in 106 groups (an effective 14), each group left out in turn. The question is which English parents Simple English
Wikipedia keeps. Every number is beside the distance between names alone.

| Model | Right | Log loss | Change in log loss (97.5% interval) | Goes on |
|---|---|---|---|---|
| Name distance alone | 71.9% | 0.7986 | | |
| With direction | 68.9% | 0.8081 | +0.0095 (+0.0016 to +0.0230) | no |
| With content and its origin | 70.2% | 0.8093 | +0.0107 (-0.0068 to +0.0258) | no |

Lower is better for log loss. Direction makes it slightly worse, and the interval lies above zero. For content no difference is clear.

These were shown beside them and decide nothing:

| Model | Right | Log loss |
|---|---|---|
| With articles only | 71.9% | 0.8033 |
| With content, without its origin | 70.2% | 0.7974 |
| With origin, without content | 71.9% | 0.8118 |
| With content, origin and both together | 70.5% | 0.8070 |
| Distance, direction, content and origin | 69.2% | 0.8218 |
| Content alone | 66.9% | 0.8693 |
| Origin alone | 59.3% | 0.8803 |
| Descendants, children and distance | 72.2% | 0.7916 |

## What the layer learned

It was tested on families of categories that it hadn't seen. "Right way up" means that the category above is scored above the one below.

| Pairs | Layer | Closeness in the same vectors |
|---|---|---|
| Parent, right way up | 86.8% (84.6 to 88.9) | 43.8% (39.8 to 47.9) |
| Two steps, right way up | 93.7% (91.6 to 95.6) | 30.3% (25.9 to 34.8) |
| Three steps, right way up | 95.5% (93.8 to 97.0) | 21.5% (17.6 to 25.9) |
| Four steps, right way up | 96.3% (94.8 to 97.7) | 26.1% (20.8 to 32.4) |
| Parent scored above a sibling | 88.6% (85.4 to 91.4) | 78.2% (70.2 to 84.6) |

**It didn't learn the decay with distance.** The target was 1 for a parent and less for each step further up, by a factor of 0.429. The
layer gives a parent less than the categories above it:

The scores here are `tanh(f / 2)`, where f is what the layer gives:

| | Parent | Two steps | Three | Four | Sibling | Unrelated |
|---|---|---|---|---|---|---|
| Target | 1.000 | 0.429 | 0.184 | 0.079 | 0 | 0 |
| Mean score | 0.155 | 0.250 | 0.287 | 0.276 | -0.003 | 0.012 |

So it says which of two categories is broader, and not which is the nearest one above.

## Why direction may add little here

Every possible parent in these examples is a link that English Wikipedia records, so it's meant to lie above the category already. The
parents that are kept have a mean f of 0.218, and the others 0.220. Equal means don't prove that the layer can't tell them
apart, but its own question hardly comes up. It would come up where a link may point the wrong way, as in a loop, and [that was
tested next](LOOP_RESULT.md).

It isn't always right either: of these 747 recorded parents, it scores 579 above zero, which is 78%.

## What this doesn't show

- **It's a screen and no independent test.** The 302 examples had been used before.
- **It says nothing about John's filing.** That's another question than which parents Simple English Wikipedia keeps.
- **Content was tested with short texts.** 165 of the 302 categories and 380 of the 747 parents have no fitting article, so a model
  wrote a summary from the name alone: 26 words in the middle one, against 132 for an article. Length goes along with origin, so the
  two can't be told apart, and a summary made from a name may add little to it.
- **Two looks at articles show no gain either**, both without an interval. With articles only, and the name alone for the rest, log loss is
  0.0047 higher on all 302. In the 82 examples where the category and all its possible parents have an article, the model with
  content and origin is 0.0131 higher.

`public_meaning_result.json` has all numbers and the hashes of everything that was read. The texts stay out of this repository.
