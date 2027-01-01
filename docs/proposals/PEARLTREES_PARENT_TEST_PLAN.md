# Comparing parent rules with John's own Pearltrees filing

Status: plan only. No code is in the repository, no rule has been scored, and no model has read a folder
title. Writing the code and running the comparison each wait for John's yes.

## The question

When John has linked a folder to several possible parents, which rule picks the one he chose as its main
parent?

- **Size:** the candidate with the fewest things inside it, a stand-in for the most specific one.
- **Meaning:** the candidate whose title is closest in meaning to the folder's title.
- **Both, or no answer:** the shared pick when size and meaning agree, and no pick when they don't.

The Wikipedia test asked AI judges which parent says more about a category, and it ended with no usable
verdict (draft PR #4676, `PARENT_BALLOT_RESULT.md`). Pearltrees needs no judges: every folder sits in
exactly one parent folder, and John chose it.

## What it can't settle

- **Counting children against counting descendants.** With the folder itself left out of the counts, those
  two rules pick different parents in only 1 of the 158 usable folders. The Wikipedia question stays open.
- **Anything beyond these folders.** They share too many parents to count as independent cases (see "How the
  folders depend on each other"). The results describe John's filing in this export. They carry no p-values
  and no claim about other folders, other people or Wikipedia.
- **Which parent is best.** John's notes call the main parent "the one chosen, not necessarily the best".
- **Finding parents.** The rules only rank homes that John has already linked. They don't search for new ones.

`closest/3` stays as it is whatever comes out here.

## The folders

The source is one export of the group account, dated 2026-12-19, with 2,288 folders. Each folder is filed
in one parent, its main parent. Two kinds of link add another candidate:

1. The folder lists the other one under a "Super Categories" heading.
2. The other folder lists this one as a shortcut, under "Subtopics" or "Subcategories" or above any heading.

"See also", "Navigate up", "Old location" and every other heading don't count. Neither does a link to a
folder inside the tested one, which could never be its parent.

253 folders have such a link. A folder is then dropped **whole** for any of these reasons, each judged on the
set of candidates and never on which one is the main parent:

| Reason (a folder can have more than one) | Folders |
|---|---|
| One candidate sits inside another, so the inner one is always smaller | 79 |
| A linked candidate is outside the export, so its size is unknown | 21 |
| A candidate is private, or the folder is | 0 |
| It is filed directly in the top folder, which holds everything | 1 |

That leaves out 88 folders, and 7 more whose only link is to the main parent itself. **158 remain**: 147 with
two candidates, 8 with three and 3 with four. Picking blindly would be right 48.7% of the time, the average of
one over the number of candidates.

Which candidate is the main parent was used to gather the candidates and was never compared with a rule's pick.

## The rules, fixed in advance

**Size** is the number of things seen inside a candidate: folders at any depth, along main parents only, plus
the distinct bookmark addresses in them. An address filed twice under one candidate counts once. Shortcuts
don't count. The tested folder and everything in it are left out for every candidate, or the main parent would
always look bigger. No private folder sits inside any candidate here; if one did, the code would stop.

It is a stand-in for how specific a folder is, not the thing itself. Bookmarks are included because 42 folders
tie on folders alone and 3 tie with bookmarks. It changes the pick in 10 folders.

**Meaning** is the cosine between two titles from `intfloat/e5-small-v2` at revision
`ffb93f3bd4047442299a41ebb6fa998a38507c52`, not trained on John's folders. The tested folder gets the `query: `
prefix and the candidates `passage: `. It sees the plain title only: no path, number, heading or folder
contents, since those partly follow from the choice being studied.

**Ties** share the credit equally among the tied candidates. Cosines are compared after rounding to six
decimals. In the combined rule a tie in either one is no answer.

Nothing is fitted and no threshold is learned, so no practice set of real folders is needed. All 158 are
scored once.

## How the folders depend on each other

| Grouping | Groups | Largest | Effective number |
|---|---|---|---|
| Branch, two levels down | 40 | 25 | 13.7 |
| Folders that share a candidate parent | 56 | 91 | 3.0 |
| Branches joined by any candidate | 6 | 153 | 1.1 |
| Folders whose candidates overlap or contain each other | 1 | 158 | 1.0 |

The effective number is how many equal-sized groups would be as uneven as these. By the strictest grouping
all 158 belong together, so no grouping here supports a significance test.

## What gets reported

1. For each rule: how many of the 158 it gets right, against 48.7% for a blind pick.
2. Meaning against size on the same folders: both right, only meaning, only size, neither.
3. The combined rule: right, wrong and no answer out of all 158. Then its accuracy on the folders it answers,
   beside each single rule on exactly those folders.
4. Each of these again with the largest branch left out, for the 91 folders that share parents and for the
   other 67, and per branch.
5. Side by side for reference: fewest children, fewest folders, the biggest candidate, the deepest candidate and
   the one linked first. Also the scores by kind of link and by year.
6. One made-up baseline: the spread of scores if the main parent were drawn evenly and independently from each
   folder's candidates. It is labelled as hypothetical, since John's choices aren't independent.

**Words the report may use.** One rule "fits this set better" than another, or than a blind pick, only if it
leads by at least 10 points on all 158, and still leads with the largest branch left out, among the 91 and
among the other 67. Anything else is "no clear difference on this set". The 10 points is a choice made here,
before any score, and isn't a statistical threshold.

## What each outcome would change

- **Size fits better than a blind pick:** worth offering the more specific home first in John's filing tools.
- **Size fits worse:** those tools shouldn't prefer the more specific home.
- **Meaning fits better than size:** meaning goes first in those tools, and there is a reason to plan a test of
  its own for letting meaning pick a parent on Wikipedia.
- **The combined rule is right much more often on the folders it answers:** it could suggest a home when it has
  an answer and ask John when it doesn't.
- **No clear difference:** nothing changes.

## Known weak spots

- Only folders that John gave a second home are included, and nested homes are left out. These may be the
  harder choices.
- 128 of the 158 were filed in 2025 or 2026, so this is mainly his recent habit.
- If a tool that works by meaning suggested some of those homes, meaning would look better than it is. John can
  say whether that happened, and the scores by year help to see it.
- A shortcut above any heading is read as "this belongs here". Some may be there for another reason.

## Checks before any real score

On a made-up export, the tests must show that:

- the candidate set and every rule's pick stay the same when the main parent's label moves to another candidate;
- changing what is inside the tested folder changes no candidate's size;
- a nested, private or missing candidate drops the whole folder, whichever candidate it is;
- repeated addresses, shortcuts, ties, loops and odd headings are handled as written above.

On the real export, a check of structure alone must give the counts in this plan. It prints totals, scores
nothing and reads no title into a model.

Then these are frozen by hash, offline: the list of folders and candidates, the way titles are cleaned, the
encoder and its tokenizer files, the tie rule and the code.

## Privacy

Folder names, numbers and links stay out of the repository, pull requests, Slack and Notion, public folders
included. The export and the per-folder results stay in private storage. The repository gets the code, the
made-up export and totals. A branch with fewer than five folders is reported only as part of "all others", and
examples come from the made-up export.

## Steps

1. Write the code and its tests on a made-up export. Needs John's go.
2. dot checks the code, then the structure check and the freeze, with the hashes pushed.
3. Score all 158 folders once, on a processor, after John's yes to that run. It needs no graphics card, but it
   does need the encoder, which is on his PC.
4. Write up the totals, whatever they are. The folders are then spent and aren't scored again.
