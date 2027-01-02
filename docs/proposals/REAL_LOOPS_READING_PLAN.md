# Which links of Wikipedia's real loops point the wrong way? Two models read them

**Status: a plan. Nothing is written or run.** John chose this on January 2, ahead of the [test of cutting where two rules
agree](PARENT_AGREEMENT_TEST_PLAN.md), which waits.

## Why

English Wikipedia has 2.6 million categories, but [only 328 knots](../../examples/ptx_category_neighbours/MEANING.md), sets of
categories that lie above and below each other. Each has to lose a link before descendants can be counted. With so few, no rule is
needed for them: two models can read nearly all.

What comes out is **a list of links to leave out**, each with its reason, for whoever wants it. It isn't a comparison of rules. An
[earlier blind test](CATEGORY_LOOP_CUTS_TEST_PLAN.md) of counts against file order stopped because its loops overlapped too much,
and this doesn't reopen it.

## Which loops

| Knots | How many | What happens |
|---|---|---|
| One category filed under itself | 5 | that link goes, nobody has to read it |
| Two categories | 146 | read |
| Three to fourteen | 171 | read |
| 22 to 1,622 | 6 | not now |

Every link between two categories of the same knot is on some loop, so all of those are read: about 1,000 questions. The exact
number comes with the list. The links are from April 2026.

## The question

A pair of categories is shown once, whichever way it's recorded, and even if both ways are:

> Here are two categories of an encyclopedia, 1 and 2. Which belongs under the other? **1 under 2, 2 under 1, either could,
> neither, or unsure.**

- "Under" means a part, a kind or a reasonable topic of the other, and not just something related.
- **The model isn't told which way the link runs,** nor that it's from a loop, nor what any rule says. Which of the two comes
  first is drawn by a hash.
- **With each name come up to five of its other parents and five of its subcategories,** picked by a hash. This is John's idea,
  since a name alone is often unclear. None of them is from the same knot, so they don't give the loop away. If one of them is the
  other category's parent or subcategory too, it stays, as that's fair to know.
- No model sees two questions from one knot in the same session, so it can't piece a loop together.

## The readers

| | Model | How |
|---|---|---|
| First | Claude Sonnet | `claude -p`, as it wrote the summaries: no tools, notes or settings |
| Second | GPT-6.1 Terra | `codex exec` in an empty folder, if John's PC has the Codex program and is signed in |

Both were John's choice. Each gets all questions in an order of its own, 30 to a session, so about 36 sessions each on his own
plans. Neither may look anything up. Codex has no documented switch for that, so its log has to show that no tool was used. Before
any question is sent, a session of each has to answer one harmless word, and its log has to be clean. **If Terra can't be reached
cleanly, nothing is sent,** and John picks another second reader. Gemini worked that way before.

An answer that can't be read, or a log that shows a tool, sends that one packet to one more fresh session. If that fails as well,
the reading stops. All tries are kept.

## Can the readers be trusted?

Three checks are mixed in and fixed beforehand. **If a reader misses one of the first two, its answers aren't used and there is no
list.**

1. **Plain cases.** 30 pairs written by hand, with a clear answer, such as violins and musical instruments: 12 one way, 12 the
   other, 6 unrelated. At least 27 have to be right.
2. **The same again.** 40 of the questions come twice, in another session and with 1 and 2 swapped. At least 32 have to get the
   same answer. In an [earlier reading](../../examples/ptx_category_neighbours/PARENT_BALLOT_RESULT.md) of a harder question,
   Claude managed only 13 of 20 and Gemini 17, so this can fail.
3. **What editors did since.** Some of these loops will have been broken by Wikipedia's editors since April. Today's parents of
   the 1,000 or so categories are read once from Wikipedia, and kept unopened until the answers are in. Where editors took out a
   link and both categories are still there, that's a judgment that no model and no rule had a part in. If there are 20 or more
   such loops that the models settle, the models' cut has to be one that editors made in at least 12 of 20 or the same share. With
   fewer, the number is shown and decides nothing. An editor may have had another reason, so the bar is low.

How often the two readers agree is shown, and it isn't a bar, because only what both say is used.

## From answers to cuts

For a recorded link, child to parent, each reader says one of four things: it's **right**, **either way is fine**, **the wrong way
round**, or **they don't belong under each other**. An "unsure" settles nothing.

- **A link is called wrong only if both readers say so,** by either of the last two.
- **A knot is settled if leaving out links called wrong is enough to break all its loops.** Then the fewest that do it are left
  out. If several choices are as small, one with more links that both call the wrong way round goes first, and after that the one
  whose links have the lowest counts of descendants, parent against child. The other choices are written down as just as good.
- **Everything else stays open:** the readers differ, or both find every link fine, which is a fair answer for two topics that
  overlap. An open knot isn't forced. Its categories can still be counted as one.

John gets the settled and the open ones in a sheet, with both answers for each link. **The list goes into the repository only on
his word.** It would be a file that a run can be given, and the default stays as it is.

## What else is shown

These only describe, with no test and no verdict:

- How many knots are settled, by size, and apart for titles about running Wikipedia, by-year titles and the rest.
- How often the cut that counts make, or file order, is among those found just as good, in the settled knots. The knots overlap
  and are the easier ones, so this isn't the test that stopped.
- How often the readers say that either way is fine. That's the share of loops that no rule could get right.

## What it can't show

- **Two models can share a mistake.** They're from different companies, but have read much the same.
- **They go by names and a few neighbours,** not by the articles. Wikipedia may mean something else by a name.
- **The links are from April 2026.** A few loops are gone by now, and new ones have come.
- Claude wrote this plan and saw the cuts of some loops in earlier work. The readers are fresh sessions and get none of that.

## Steps

| Step | Where | Needs |
|---|---|---|
| This plan | the cloud | dot's check |
| The code and the 30 plain cases, tried on made-up loops with made-up answers | the cloud | John's yes, then dot's check |
| Make the questions from the full graph and freeze them by hash. Read today's parents from Wikipedia, unopened. See whether Terra answers cleanly | John's PC | John's yes |
| The reading, once | John's PC, on his Claude and ChatGPT plans | dot's check of the questions, then John's yes |
| Work out the cuts, once, and make the sheet | the cloud | dot's check of the receipts |
| Put the list in the repository | the cloud | John's word |

Until the answers are in, the questions, the plain cases' answers and the editors' changes stay out of the repository, and only
their hashes are committed. Nothing of John's folders is used. Nothing is changed on Wikipedia.
