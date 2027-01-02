# Result: no clear difference between the rules

Scored once on January 2, 2027 (UTC), on the 100 folders in [the plan](../../docs/proposals/PEARLTREES_PARENT_TEST_PLAN.md).
Those folders are now spent and aren't scored again. UnifyWeaver's rule stays as it is, as the plan said before the score.

**A name was wrong, and it's corrected here.** The plan, the code and `result.json` say `closest/3` for the rule "of the parents
with 2 to 32 children, the fewest descendants". That rule is `closest_span/3`, which is opt-in. `closest/3`, the one UnifyWeaver
uses by default, takes the parent with the fewest children, whatever their number. So the default is the row "fewest children",
apart from ties. The picks and the totals aren't affected. Nothing was scored again.

**No rule may be called a better fit.** The plan allows that wording only if a lead also shows in the second view, and that
view had too few folders (fewer than 20). This was known when the folders were locked, before the score. So no comparison
could have earned the wording, however large its lead. That doesn't show that the rules are equally good either. What follows
describes these folders and nothing more.

## How often each rule picked John's main parent

| Rule | Right, of 100 | Folders with a tie |
|---|---|---|
| Meaning: closest name | 51.0 | 0 |
| `closest_span/3`: of the parents with 2 to 32 children, the fewest descendants | 49.0 | 0 |
| Fewest descendants | 45.8 | 6 |
| Fewest children, the default apart from ties | 36.0 | 7 |
| First link | 31.0 | 0 |
| *A blind pick* | *27.7* | |
| Most descendants | 7.5 | 41 |

A tie shares the credit. Each rule in the table answered all 100. The `closest_span/3` row is that rule with its limit of 32, on
the test's candidates, which leave out a category's link to itself.

`closest/3` gives a tie to the first link, so its own score would differ a little. Fewest children was right on 35 of the 93 folders
without a tie, so with the 7 ties `closest/3` would get between 35 and 42. That is a careful bound and not a measured score. It
holds only if none of the 100 categories and none of their candidates links to itself: the test leaves such links out of the
candidates and the children, and `closest/3` reads them. In the whole graph 8 categories have one. Whether any is among these
wasn't checked.

## The comparisons

| Comparison | Lead, points | Same side without each of the three largest branches | Second view | Wording allowed |
|---|---|---|---|---|
| Descendants against a blind pick | 18.2 | yes | too few folders | no clear difference on this set |
| Children against a blind pick | 8.3 | yes | too few folders | no clear difference on this set |
| Meaning against a blind pick | 23.3 | yes | too few folders | no clear difference on this set |
| Descendants against children | 9.8 | yes | too few folders | no clear difference on this set |
| Meaning against descendants | 5.2 | no | too few folders | no clear difference on this set |
| Meaning against children | 15.0 | yes | too few folders | no clear difference on this set |

Three of these would have missed the wording even with a second view: children against a blind pick and descendants against
children lead by less than 10 points, and so does meaning against descendants, which also changes sides without one of the
large branches.

Folder by folder:

| First and second rule | Both right | Only the first | Only the second | Neither | A tie in either |
|---|---|---|---|---|---|
| Descendants and children | 29 | 14 | 5 | 40 | 12 |
| Meaning and descendants | 32 | 16 | 12 | 34 | 6 |
| Meaning and children | 23 | 26 | 12 | 32 | 7 |

**Descendants and meaning together, or no answer:** out of 100 folders, that gives 32 right suggestions, 22 wrong ones and 46
where it would have to ask John. It's right on 59.3% of those it answers. It answers fewer, so that can't be set against the
percentages above.

## What it changes

Nothing in the rules. By the plan, this outcome means the numbers are written up and no rule moves. A test that could tell
the rules apart needs new folders, and enough of them where John already had folders for two or more of the parents.

**Another limit, noticed after the score.** Housekeeping categories, such as `Container_categories`, were included among the
candidates. So part of a lead over a blind pick may reflect avoiding them. How common they are in this set isn't known, and
nothing was scored again.

The plan's limits still hold. The main parent is the one John chose, not necessarily the best one. Nearly half of the folders lie in
one branch, and how he browsed may have shaped where things went.

## The record

- **Code and plan:** `08fb799ae3a427628786674e5a1045b84bc74b40`. The plan is unchanged since, apart from its status.
- **SHA-256 of the manifest:** `b36d91ea1482724a8bee9bc55c35261b2bfd3e0f8a5cd3f7f00ce92e3bb7647d`
- **Totals:** [`result.json`](result.json), as the run wrote it. SHA-256
  `b218d3f076bed858c37296dbf15fc76f249f95645b41e4f6ffd96a35223382d6`.
- **Run:** once, on John's PC, on the processor and offline, 14 seconds, exit code 0. The encoder's files and the library
  versions are the ones listed in `FREEZE.md`.
- **Kept private:** the second view's totals, the old account's, and everything per folder, branch or year. John allowed the
  totals above to be published.
