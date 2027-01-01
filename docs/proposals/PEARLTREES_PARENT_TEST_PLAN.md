# Testing parent rules against John's own Pearltrees filing

Status: plan only. No code is written, no rule has been scored, and no model has read a folder title.
Every step below that runs something waits for John's yes.

## The question

When a folder has several possible parents, which rule picks the one John picked as its main parent?

- **Size:** the candidate with the fewest things inside it, the most specific one.
- **Meaning:** the candidate whose title is closest in meaning to the folder's title.
- **Both, or no answer:** the shared pick when size and meaning agree, and no pick when they don't.

The Wikipedia test asked AI judges which parent says more about a category, and it ended with no usable
verdict (draft PR #4676, `PARENT_BALLOT_RESULT.md`). Pearltrees needs no judges: every folder sits in
exactly one parent folder, and John chose it.

## What it can't settle

**It can't choose between counting children and counting descendants.** With the folder itself left out of
the counts, those two rules pick different parents in only 3 of the 197 usable folders. The Wikipedia
question therefore stays open, and `closest/3` keeps the fewest children whatever comes out here.

It also measures one person's habits. John's own notes call the main parent "the one chosen, not
necessarily the best", so a rule that matches it predicts his filing. It isn't shown to be right in general.

## The data

One export of the group account, dated 2026-12-19: 2,288 folders. 2,286 of them have exactly one parent, and
the other two are top folders.

A folder is usable when John linked it to at least one other possible parent. Two kinds of link count:

1. The folder lists the other one under a "Super Categories" heading.
2. The other folder lists this one as a shortcut, under "Subtopics" or "Subcategories" or above any heading.

"See also", "Navigate up", "Old location" and every other heading are left out. So are private folders and
everything inside them, links that leave the export, and links to a folder's own contents.

**Nested candidates are left out too.** If one candidate sits inside the other, the inner one always has
fewer things in it, so size would win or lose by construction. That removes 61 links to a folder above the
main parent and 34 to one below it.

| | Count |
|---|---|
| Usable folders | 197 |
| Links to another candidate | 244 |
| Folders with 2 candidates / 3 or more | 166 / 31 |
| Right by blind chance | 46.8% |
| Separate branches, two levels down | 41, the largest with 43 folders |
| Ties on children / descendants / everything inside | 57 / 56 / 6 |

These are counts of structure. Which candidate is the main parent was used only to find the candidates and
was never compared with any rule's pick.

## The rules, fixed in advance

- **Size** counts every folder and bookmark inside the candidate, at any depth, along main parents only. The
  tested folder and all it holds are left out for every candidate, or the main parent would always look
  bigger. Bookmarks are in the count because without them 56 folders tie; with them, 6 do. Against plain
  descendant counts it changes the pick in 11 folders.
- **Meaning** is the cosine between the two titles alone, from `intfloat/e5-small-v2` at revision
  `ffb93f3bd4047442299a41ebb6fa998a38507c52`, unchanged and not trained on John's folders. The tested
  folder gets the `query: ` prefix and the candidates `passage: `. Folder contents stay out, because what
  John filed in the main parent is partly a result of the choice being tested.
- **Ties** share the credit equally among the tied candidates. In the combined rule a tie in either is no
  answer.

Nothing is fitted, so there are no weights to tune.

## Practice and test branches

Whole branches, two levels below the top, go to one side or the other, so that neighbouring folders never
sit on both. A fixed hash of the branch's number sends about a quarter of the folders to practice. The rest,
about 150, are the test.

Practice is for finding faults in the code and in the reading of headings. Its scores may be looked at, but
they can't change a rule, a threshold or the encoder. If practice shows that a rule was coded wrongly, the
fix is written down before the test branches are scored.

## What gets scored

Each folder counts once. The three main questions, two-sided, corrected together with Holm's method at 5%:

1. Does size match John's choice more, or less, often than chance?
2. Does meaning match it more, or less, often than chance?
3. Does meaning match it more, or less, often than size, on the same folders?

"Less often" matters. John may put the main copy in the bigger, better-known folder, and then the most
specific parent is the wrong guess.

Folders in one branch resemble each other, so the p-values come from flipping whole branches, and the
intervals from redrawing whole branches.

**The combined rule is described, not tested.** The report gives how many folders it answers, how often it is
right on those, and how often meaning alone is right where size agrees and where it doesn't. The two halves
would hold about 75 folders each, too few for anything but a very large difference.

Also described, with no claim: fewest children, fewest descendants, the biggest candidate, the deepest
candidate, the one linked first, and the same scores by kind of link and by year.

## How big a difference it can show

Simulated with the real branch sizes, 150 test folders and mildly similar neighbours, before any correction
for asking three questions:

| True rate | Chance of detecting it |
|---|---|
| 56% right, against 46.8% by chance | about 1 in 2 |
| 60% right | 73% to 87% |
| 65% right | over 90% |
| Meaning wins 60% of the folders where the rules differ (about 75) | about 1 in 2 |
| Meaning wins 68% of them | about 90% |

A modest difference can therefore end as "not shown", and that isn't the same as "no difference".

## What each outcome would change

- **Size beats chance:** specificity is a fair first guess for where John files, and worth offering in his
  filing tools.
- **Size does worse than chance:** the filing tools shouldn't prefer the most specific parent for him.
- **Meaning beats size:** it is the better first choice for his filing, and there is a reason to come back
  to the open question of letting meaning pick a parent on Wikipedia. That would need its own test.
- **Nothing shown:** no rule changes.

No outcome changes `closest/3` by itself.

## Known weak spots

- Only folders that John gave a second home are tested. They may be the harder ones.
- 161 of the 197 were filed in 2025 or 2026, so this is mostly his recent habit.
- If a tool that works by meaning suggested some of those homes, meaning would look better than it is. John
  can say whether that happened. The scores by year help to see it.
- A shortcut above any heading is taken as "this belongs here". Some may be there for another reason.

## Privacy

Folder names, numbers and links stay out of the repository, pull requests, Slack and Notion, public folders
included. The export and the per-folder results stay in private storage. The repository gets the code, a
made-up export for its tests, and totals. A total that describes fewer than five folders is left out of the
results, and examples come from the made-up export.

## Steps

1. Write the code and its tests on a made-up export. Needs John's go.
2. dot checks the code.
3. Freeze the folder list, the split and the code by hash, and push the hashes.
4. Look at practice, and write down any fix.
5. Score the test branches once, on a processor, after John's yes to that run. Encoding a few hundred titles
   needs no graphics card, but it does need the encoder, which is already on his PC.
6. Write up the totals, whatever they are. The test branches are then spent and aren't scored again.
