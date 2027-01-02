# Which links of Wikipedia's real loops point the wrong way? Two models read them

**Status: the [code](../../prototypes/loop_reading/README.md) is written and has run on made-up loops only.** John chose this on
January 2, ahead of the [test of cutting where two rules agree](PARENT_AGREEMENT_TEST_PLAN.md), which waits.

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
  since a name alone is often unclear. They come from the same graph of April, each marked as a parent or a subcategory. None of
  them is from the same knot, and how they're picked doesn't depend on which way the link runs. So the answers are judgments
  helped by the graph, and no independent truth.
- No model sees two questions from one knot in the same session, so it can't piece a loop together.

## The readers

| | Model | How |
|---|---|---|
| First | Claude Sonnet | `claude -p`, as it wrote the summaries: no tools, notes or settings |
| Second | GPT-6.1 Terra | `codex exec` in an empty folder, if John's PC has the Codex program and is signed in |

Both were John's choice. Each gets all questions in an order of its own, 30 to a session, so about 36 sessions each on his own
plans. Neither may look anything up. Codex has no documented switch for that, so its log has to show that no tool was used. Before
any question is sent, two sessions of each have to answer one harmless word, and their logs have to be clean and alike. The exact
model, the program's version, its settings and what a clean log looks like are fixed by then. **If Terra can't be reached cleanly,
nothing is sent,** and John picks another second reader. Gemini worked that way before.

**Anything unexpected stops the reading:** a tool, a log that's incomplete, another model, or an error from the provider. There's
one exception. If a session is complete and clean but its answers aren't in the form that was asked, that one packet goes to one
more fresh session. If that fails too, the reading stops. All tries are kept.

## Can the readers be trusted?

Three checks are mixed in and fixed beforehand. **If a reader misses one of the first two, its answers aren't used and there is no
list.** They catch a reader who can't do this, and don't show how often it's right.

1. **Plain cases.** 30 pairs written by hand, with a clear answer, such as violins and musical instruments: 12 one way, 12 the
   other, 6 unrelated. At least 27 have to be right.
2. **The same again.** 40 of the questions come twice, in another session and with 1 and 2 swapped. The swapped answer is turned
   back before the two are compared, and at least 32 have to be the same. Of those with a clear direction both times, the share
   that agrees is given apart, since saying "unsure" twice says nothing about direction. In an [earlier
   reading](../../examples/ptx_category_neighbours/PARENT_BALLOT_RESULT.md) of a harder question, Claude managed only 13 of 20 and
   Gemini 17, so this can fail.
3. **What editors did since.** Some of these loops will have been broken by Wikipedia's editors since April. Today's parents of
   the 1,000 or so categories are read once from Wikipedia, and kept unopened until the answers are in.
   - Categories are matched by their page number. After a renaming an old name can stay behind in a page, so a link can look
     removed when it isn't. So only knots where every category still has April's name count for the bar. Those with a new name, or
     without a number, are shown apart. Knots with a category that's deleted or can't be found are left out and counted. If the
     reading is incomplete, it stops.
   - Editors have settled a knot if the links that it has today, new ones included, leave no loop.
   - The models match if **every** link of the cut that was chosen is among those that editors took out. How often one that's just
     as good fits is shown apart.
   - Shown are all knots that editors settled, how many of those the models settled too, and how many match. With 20 or more
     settled by both, at least 60% have to match, or there is no list. With fewer, the page says that there was no outside check.

An editor may have had another reason, so this isn't the truth either. The 60% is a stop for a list that's clearly off, and
doesn't prove the list right.

How often the two readers agree is shown, and it isn't a bar, because only what both say is used.

## From answers to cuts

For a recorded link, child to parent, each reader says one of four things: it's **right**, **either way is fine**, **the wrong way
round**, or **they don't belong under each other**. **"Either" and "unsure" never allow a cut.**

- **A link is called wrong only if both readers say so,** by either of the last two.
- **A knot is settled if leaving out links called wrong is enough to break all its loops.** Then the fewest that do it are left
  out. The code checks that no loop is left and that fewer of them wouldn't do. A knot that's too tangled to check stays open.
- **All choices that are as small are written down as just as good.** Of those, one with more links that both call the wrong way
  round goes first. Only if that leaves several, counts of descendants pick one for the list, and it's marked that counts picked
  it.
- **Everything else stays open:** the readers differ, or both find every link fine, which is a fair answer for two topics that
  overlap. An open knot isn't forced. Its categories stay counted as one.

John gets the settled and the open ones in a sheet, with both answers for each link. **The list goes into the repository only on
his word.** It would be a file that a run can be given. The default stays as it is, and every answer of both readers is kept
beside it.

## What else is shown

These only describe, with no test and no verdict:

- How many knots are settled, by size, and apart for titles about running Wikipedia, by-year titles and the rest.
- How often the cut that counts make, or file order, is among all those found just as good, in the settled knots, whichever one
  went into the list. The knots overlap and are the easier ones, so this isn't the test that stopped.
- How often the readers say that either way is fine. It means that these two don't tell the directions apart there, and not that
  nobody could.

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
| Make the questions from the full graph and freeze them by hash | John's PC | John's yes |
| Read today's parents from Wikipedia, unopened, and see whether both readers answer one word cleanly | John's PC | dot's check of the questions, then John's yes |
| The reading, once | John's PC, on his Claude and ChatGPT plans | dot's check of both, then John's yes |
| Work out the cuts, once, and make the sheet | the cloud | dot's check of the receipts |
| Put the list in the repository | the cloud | John's word |

Until the answers are in, the questions, the plain cases' answers and the editors' changes stay out of the repository, and only
their hashes are committed. Nothing of John's folders is used. Nothing is changed on Wikipedia.
