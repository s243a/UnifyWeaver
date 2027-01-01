# Comparing parent rules with John's own Pearltrees filing

Status: the code is in `prototypes/pearltrees_parent_rules/` and has run on made-up exports only. No rule has been
scored on John's folders, and no model has read a folder title. That run waits for John's yes.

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
  two rules pick different parents in only 1 of the 100 usable folders. The Wikipedia question stays open.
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

**The drop zone doesn't count either.** Pearltrees gives the account an inbox where new things land, and 90 of
these links come from it. It holds shortcuts to folders, but it isn't a home John chose for them. Counted as a
parent, it would have been a candidate in 66 of 158 folders and decided much of the result by itself. The code finds it by the one
thing that sets it apart in the export, a folder besides the top one with no main parent, and never by its title.
A second such folder stops the run. A folder filed in the inbox is left out.

194 folders have a link that counts. A folder is then dropped **whole** for any of these reasons, each judged on the
set of candidates and never on which one is the main parent:

| Reason (a folder can have more than one) | Folders |
|---|---|
| One candidate sits inside another, so the inner one is always smaller | 79 |
| A linked candidate is outside the export, so its size is unknown | 21 |
| A candidate is private, or the folder is | 0 |
| A candidate is a top folder, which holds everything | 0 |

That leaves out 87 folders, and 7 more whose only link is to the main parent itself. **100 remain**: 95 with two
candidates, 4 with three and 1 with four. Picking blindly would be right 49.1% of the time, the average of one
over the number of candidates.

Which candidate is the main parent was used to gather the candidates and was never compared with a rule's pick.

## The rules, fixed in advance

**Size** is the number of things seen inside a candidate: folders at any depth, along main parents only, plus the
distinct bookmark addresses in them. An address filed twice under one candidate counts once. Two addresses are the
same only if they match character for character, as exported. Shortcuts don't count. The tested folder and
everything in it are left out for every candidate, or the main parent would always look bigger. No private folder
sits inside any candidate here; if one did, the code would stop.

It is a stand-in for how specific a folder is, not the thing itself. Bookmarks are included because 16 of the 100
tie on folders alone and 3 tie with bookmarks. It changes the pick in 6 folders.

In 27 of the 100, a candidate holds shortcuts and nothing of its own, so its size is zero and it always looks the
most specific. Counting shortcuts as well would change the pick in 6 folders. That version is reported beside
the main one.

**Meaning** is the cosine between two titles from `intfloat/e5-small-v2` at revision
`ffb93f3bd4047442299a41ebb6fa998a38507c52`, not trained on John's folders. The tested folder gets the `query: `
prefix and the candidates `passage: `. It sees the plain title only: no path, number, heading or folder
contents, since those partly follow from the choice being studied.

**Ties** share the credit equally among the tied candidates. Cosines are compared after rounding to six
decimals. In the combined rule a tie in either one is no answer.

Nothing is fitted and no threshold is learned, so no practice set of real folders is needed. All 100 are
scored once.

## How the folders depend on each other

| Grouping | Groups | Largest | Effective number |
|---|---|---|---|
| Branch, the third level of folders below the top | 28 | 17 | 11.6 |
| Folders that share a candidate parent | 63 | 13 | 27.5 |
| Branches joined by any candidate | 6 | 95 | 1.1 |
| Folders whose candidates overlap or contain each other | 4 | 96 | 1.1 |

The effective number is how many equal-sized groups would be as uneven as these. By the stricter
groupings nearly all of them belong together, so this set doesn't support a significance test.

## What gets reported

1. For each rule: how many of the 100 it gets right, against 49.1% for a blind pick. Every smaller group below is
   compared with its own blind-pick rate.
2. Meaning against size on the same folders: both right, only meaning, only size, neither. Folders where either
   rule ties get a row of their own, so no shared credit enters this table.
3. The combined rule: right, wrong and no answer out of all 100. Both single
   rules make the same pick wherever it answers, so the useful comparison is on the folders where the two
   rules differ. That one is in the private breakdowns.
4. Each lead again with each of the three largest branches left out in turn. Only whether it stays on the same side is
   published.
5. Side by side for reference: size with shortcuts counted, fewest children, fewest folders, the biggest candidate,
   the deepest candidate and the one linked first.
6. One made-up baseline: the spread of scores if the main parent were drawn evenly and independently from each
   folder's candidates. It is labelled as hypothetical, since John's choices aren't independent.

**Words the report may use.** One rule "fits this set better" than another, or than a blind pick, only if it leads
by at least 10 points on all 100, and still leads when each of the three largest branches (17, 16 and 11 folders)
is left out in turn. Anything else is "no clear difference on this set". The 10 points is a choice made here,
before any score, and isn't a statistical threshold. The actual differences are reported whatever the wording.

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
- 71 of the 100 were filed in 2025 or 2026, so this is mostly his recent habit.
- If a tool that works by meaning suggested some of those homes, meaning would look better than it is. John can
  say whether that happened, and the private scores by year help to see it.
- A shortcut above any heading is read as "this belongs here". Some may be there for another reason.

## Checks before any real score

On a made-up export, the tests must show that:

- the candidate set and every rule's pick stay the same when the answer is relabelled to another candidate, with
  the folder tree left as it is;
- changing what is inside the tested folder changes no candidate's size;
- an inbox link adds no candidate, and a nested, private or missing candidate drops the whole folder, whichever
  candidate it is;
- repeated addresses, shortcuts, ties, loops and odd headings are handled as written above.

On the real export, a check of structure alone must give the counts in this plan. It prints totals, scores
nothing and reads no title into a model.

Then these are frozen by hash, offline: the list of folders and candidates, the way titles are cleaned, the
encoder and its tokenizer files, the tie rule and the code.

## Privacy

Folder names, numbers and links stay out of the repository, pull requests, Slack and Notion, public folders
included. The export and the per-folder results stay in private storage. The repository gets the code, the
made-up export and totals.

**Only totals for the whole set are published**, small ones included, with the yes or no on the largest branches. The
breakdowns by branch, by year, by kind of link and by whether a candidate is empty but for shortcuts stay in
private storage, where John can read them. Hiding small counts table by table wouldn't be enough, because several tables
can be combined. Examples come from the made-up export.

## Steps

1. Write the code and its tests on a made-up export. Done on John's go, January 1.
2. dot checks the code, then the structure check and the freeze, with the hashes pushed. If only a reason in the table
   above is off, the table is corrected and the difference reported, after a private hash shows that the folders and
   candidates are the same. Nothing about the folders changes after a score.
3. Score all 100 folders once, on a processor, after John's yes to that run. It needs no graphics card, but it
   does need the encoder, which is on his PC.
4. Write up the totals, whatever they are. The folders are then spent and aren't scored again.
