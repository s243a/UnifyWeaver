# Comparing parent rules with John's own filing of Wikipedia categories

Status: scored once, on January 2, 2027 (UTC), with no clear difference between the rules. See
`prototypes/pearltrees_parent_rules/RESULT.md`. The rest of this page is the plan as it was locked before the score.

Correction, after the score: where this page says `closest/3`, it means `closest_span/3`, which is opt-in. `closest/3`, the
default, takes the parent with the fewest children.

This replaces a first version of the test. It was locked on 100 folders and never scored (`FREEZE.md` there). Read this one
as a new test of a new set, and not as a check on the first.

## The question

Wikipedia gives most categories several parents. John has Pearltrees folders that stand for Wikipedia categories, and he
filed each one in a single main parent. Which rule picks the parent he chose?

- **Descendants:** the parent with the fewest categories below it.
- **Children:** the parent with the fewest direct children.
- **Meaning:** the parent whose name is closest in meaning to the category's name.
- **Both, or no answer:** the shared pick when descendants and meaning agree, and no pick when they don't.

`closest/3`, the rule UnifyWeaver has now, is scored beside them: of the parents with 2 to 32 children, the one with the
fewest categories below it.

A lock of this version was also set aside without a score. It counted parent folders made after the tested one, some of them by
the assistant. The 100 folders, the rules and the limits are the same as in that lock.

## Why the test changed

John suggested this version on January 1, before any score. Each change is his or follows from his words:

- **Older folders only.** An AI assistant helped him file some folders recently. He prefers folders with earlier dates,
  inside one folder that he named.
- **Wikipedia pages on both sides.** A good folder has its Wikipedia page in the section for wiki references, and so
  does its parent. For a test on the category graph, the page has to be a category page.
- **His old account as well.** The assistant never had access to it.

The candidates now come from Wikipedia's graph instead of his shortcuts. So the test can compare counting children with
counting descendants, which the first version couldn't: there, the two rules differed in 1 folder of 100.

## The folders

Two exports: the newer account from 2026-12-19, and the old account from 2026-01-02. The graph is the English category
graph used in draft PR #4676: 2,624,238 categories and 9,914,840 links, with the finished descendant counts.

A folder **stands for a category** when its section for wiki references holds exactly one English category page. A heading
opens such a section if it contains "wiki" or "encyclop", and the next heading closes it. Folder titles aren't used at all.

From the newer account:

| Step | Folders |
|---|---|
| The folder and its main parent each stand for one category, and not the same one | 240 |
| Filed before 2026 | 106 |
| Inside the folder John named | 106 |
| The main parent's category is a direct parent on Wikipedia | 103 |
| Wikipedia gives the category at least two parents | **100** |

Pearltrees gives an entry a new date when it is moved, so an old date also means that it wasn't moved since. All public
folders that pass are used. Nothing is drawn or picked by hand.

**The candidates are all parents that Wikipedia gives the category**, not only those John has folders for. Picking blindly
would be right 27.7% of the time. Fewest descendants and fewest children pick different parents in 34 of the 100, and
fewest descendants and the first link differ in 64. These counts break ties by the first link.

Main parents were used to keep the folders where his choice is one of the candidates. No rule's pick was compared with one.

**The old account** gives 5 more folders by the same steps, without the limit to one folder. Categories already in the 100
are left out, and so are folders whose way up to the top is missing, since its export may be cut short. They are a separate,
small look for John. Their scores stay private.

## The rules, fixed in advance

**Descendants** is the number of distinct categories below a parent, used as it was counted for draft PR #4676. Categories
on one cycle don't count each other. The tested category isn't taken out.

**Children** is a parent's number of distinct direct children. The graph repeats no link, and 8 categories have a link to
themselves, which isn't counted as a child. `closest/3` keeps its own definition, every link down, for its range of 2 to 32.
A repeated link stops the run.

**Meaning** is the cosine between two category names from `intfloat/e5-small-v2` at revision
`ffb93f3bd4047442299a41ebb6fa998a38507c52`, not trained on John's folders. The category gets the prefix `query: ` and
the candidates `passage: `.

**Ties** share the credit equally among the tied candidates. Cosines are compared after rounding to six decimals. In the
combined rule a tie in either one is no answer. `closest/3` keeps its own tie rule, the first link, and has no answer when no
parent has 2 to 32 children. That earns no credit.

Nothing is fitted, so no practice set is needed.

## A second view: parents he had a folder for

John chose among the folders he had, or was about to make. Where he had a folder for only one of the parents, the filing may
say little about the others. So every rule is scored a second time on the folders where he has one for **two or more** of the
parents, with only those as candidates. A folder inside the tested one doesn't count, since it could never have been
its home.

Only folders that were there when he filed the tested one should count. So apart from the main parent, a folder counts only
if its own date is earlier. Pearltrees renews a date when a folder is moved, so a folder moved since is left out as unclear. So
is one whose date isn't in the export's one date format.
Dates still can't prove where a folder was at the time, or that he had it in mind.

This is a check on the first view, which stays the main one. It can't take the effect of browsing away.

The size of this view isn't known yet, because it needs the full graph. It may be too small. The code applies one rule to every comparison: the
wording below stands only if the second view leads in the same direction. A lead of zero, one in the other direction, or
fewer than 20 folders in the second view makes it "no clear difference on this set".

## What it can't settle

- **Which parent is best.** John's notes call the main parent "the one chosen, not necessarily the best".
- **Browsing from the top down.** If he opened a parent first and then made folders for what it held, large parents
  get more of them, whatever their fit. That would count against both smallest-parent rules. The second view lessens this
  and doesn't remove it. The rule "most descendants" is listed to show how strong it may be.
- **Anything beyond these folders.** They describe one person's filing. There are no p-values and no claim about other
  folders, other people or the rest of Wikipedia.

`closest/3` stays as it is whatever comes out here.

## How the folders depend on each other

| Grouping | Groups | Largest | Effective number |
|---|---|---|---|
| Branch, two levels below the folder John named | 18 | 46, 11, 10 | 4.6 |
| Same main parent | 82 | 6, 4, 3 | 61.7 |

These two are for the 106 folders filed before 2026. The lock prints them for the 100. The effective number is how many
equal-sized groups would be as uneven as these. One branch holds nearly half of the folders, so every lead is checked
without it.

## What gets reported

1. For each rule: how many it gets right, against the blind pick, with its ties and missing answers.
2. Descendants against children, meaning against descendants and meaning against children, folder by folder: both right, only
   one, neither. Folders where either rule ties get a row of their own.
3. The combined rule: right, wrong and no answer.
4. Each lead again with each of the three largest branches left out in turn. Only whether it stays on the same side is
   published.
5. Beside them for reference: `closest/3`, the first link and the most descendants.
6. For each comparison, one of three notes on the second view: same direction, not the same direction, or too few folders.

Everything else about the second view and the old account stays private, for John. The views overlap, so exact totals of both
could be subtracted to give away a few folders.

**Words the report may use.** One rule "fits this set better" than another, or than a blind pick, only if it leads by at
least 10 points on the whole set, still leads when each of the three largest branches is left out in turn, and leads in the
second view too. Anything else is "no clear difference on this set". On 100 folders, 10 points is a net 10 folders, with
shared credit for ties. That is a high bar for descendants against children, since they make the same pick in most folders. The
number where they differ under the scoring's own tie rule stays private. The 10 points is a choice made before any score and
isn't a statistical threshold. The actual differences are reported whatever the wording.

## What each outcome would change

- **Descendants fit better than children, or the other way round:** the first evidence from a person's own choices on the
  question that the AI judges couldn't settle (draft PR #4676). It would be a reason to plan a larger test, not to change
  the rule.
- **Meaning fits better than both:** a reason to plan a test for letting meaning pick a parent on Wikipedia.
- **The combined rule is right much more often where it answers:** John's filing tools could suggest a home when it
  has an answer, and ask him when it doesn't.
- **No clear difference, or worse than a blind pick:** nothing changes, and the numbers are written up all the same.

## Checks before any real score

On made-up data, the tests must show that:

- the candidates and every rule's pick stay the same wherever the folder is filed;
- whatever the second view holds, it can move only its note and the wording that depends on it, and the result refuses any
  other total;
- a wrong section, a second category page, a private folder, a loose end of a cut export or a late date keeps a folder out;
- with filing drawn at random, every rule scores about as well as a blind pick.

On the real data, a structure check must give every count this plan states. It scores nothing and loads no model. The counts
that the plan can't state yet go to the private folder, apart from the size of each set. Then everything a score depends on is frozen by hash: the folders, the
candidates, the encoder's files, the code and this plan.

## Privacy

Folder names, numbers and links stay out of the repository, pull requests, Slack and Notion, public folders included.
So do the names of the categories they stand for. The exports and the results per folder stay in a private folder on
John's PC. The repository gets the code, the made-up data and totals for whole sets.

Breakdowns by branch, by year and by number of candidates stay private, because several small tables can be combined. So
do the full counts of the structure check and the manifest of the freeze. Only the manifest's hash is published.

## Steps

1. Write the code and its tests on made-up data. Done January 1.
2. dot checks the plan and the code.
3. Structure check and freeze on John's PC, in one run, after his yes. dot sees the size of each set and the manifest's
   hash. Nothing about the folders changes after that.
4. Score once, on the processor, after John's yes to that run.
5. Write up the totals, whatever they are. The folders are then spent and aren't scored again.
