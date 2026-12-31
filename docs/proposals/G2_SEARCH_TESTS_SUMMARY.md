# Where Prolog helps a search, and where it didn't

**Status:** a summary of the G2 tests up to Dec 31, 2026. It adds no new numbers: each comes from the report of its test. All of them are prototypes, and nothing uses them by default.

**In short:** on selected sentences that Prolog reads, who did it to whom and how well the other party fits help a language model judge a statement. A general benefit for search, in the order or as a filter, is not established.

## Order of the results: no reproducible advantage established

A record of eight tests by date, not a pooled comparison. Each was scored once, on searches it hadn't used. The shortlists, baselines and numbers of searches differ. *P@10* is the share of right sentences in the top 10, *AP* is average precision, and 1 is perfect for both. The planned secondary comparisons are not corrected for being several.

| Test | Measure | Structure added to | Change (95% interval) | Comparison | Says |
|---|---|---|---|---|---|
| [First test](G2_SENTENCE_STRUCTURE_TEST_PLAN.md): word roles marked by Claude readers, not Prolog | P@10 | words | −0.0125 (−0.052 to +0.024) | primary | inconclusive |
| [Other wordings](../../prototypes/other_wordings/README.md) | P@10 | model | +0.006 (−0.001 to +0.014) | secondary | no useful gain |
| [Who did what](../../prototypes/who_did_what/README.md) | AP | model | −0.039 (−0.080 to −0.004) | primary | no useful gain |
| [Gates for each rule](../../prototypes/rule_gates/README.md) | AP | model | +0.004 (−0.028 to +0.034) | primary | inconclusive |
| [Related words](../../prototypes/related_words/README.md) | AP | model | +0.034 (+0.007 to +0.059) | secondary | gain |
| [Fuller frames](../../prototypes/fuller_frames/README.md) | AP | model | +0.036 (+0.002 to +0.079) | secondary | gain |
| [Rules for four gaps](../../prototypes/more_frames/README.md) | AP | model | +0.019 (−0.009 to +0.048) | secondary | inconclusive |
| [Both checks and related words](../../prototypes/search_lists/README.md) | AP | model | −0.0004 (−0.0378 to +0.0360) | primary | inconclusive |

- **The two gains are real evidence in their samples.** Both came with related words, whose closeness the language model scores. The related-words system, unchanged, also gained +0.040 (+0.009 to +0.073) in the fuller-frames test, over the gates for the searched word.
- **The next repeat didn't settle it.** The fuller-frames system, unchanged, gained +0.009 (−0.018 to +0.038) over the model in the test after that, which is inconclusive.
- **What did improve the order** was the language model itself: P@10 +0.060 (+0.037 to +0.083) over checking for the search's words.

## Judging one statement: it helps

Only sentences that Prolog reads, 21% to 23% of the sentences gathered for these two tests. The kind test asks about statements that name a kind, such as "at least one of the countries".

| | Model, asked both ways | With Prolog |
|---|---|---|
| Reversed statements accepted, known actions ([direction](../../prototypes/direction_check/README.md)) | 12.0% | 6.0% |
| Reversed statements accepted, new actions ([kind](../../prototypes/kind_check/README.md)) | 12.8% | 3.7% |
| Other wrong statements accepted, new actions ([kind](../../prototypes/kind_check/README.md)) | 23.5% | 18.8%, with how well the other party fits |
| Right statements accepted, new actions ([kind](../../prototypes/kind_check/README.md)) | 85.2% | 84.7% |

- **Cheap signs do much of the same.** Over plain word order, the grammar's own gain was inconclusive. Looking for the right kind anywhere in the sentence did about as well as letting the grammar pick the party.
- **The gates for each rule** helped tell which of 147 readings were right: log loss lower by 0.081 (0.019 to 0.134) beside the model's score. The order in that test stayed inconclusive.

**As a filter on the last search lists:** at the cutoffs from practice, 1,743 wrong statements got through instead of 2,146, with 259 instead of 263 of the 317 right ones. When both keep 80% of the right ones, Prolog's version lets fewer wrong ones through (1,625 against 1,797), but at 60% it lets more through (613 against 557). So a general gain as a filter isn't shown.

## Why the order may hardly move

These are readings of the results, not demonstrated causes.

- **Coverage.** In the last test Prolog read the searched word directly in 40 of the 317 right statements.
- **The model knows most directions** once the two ways round are compared.
- **A miss may look like a weakness.** In 26 of the 38 searches that got worse, a wrong sentence with a related word passed a right one with none. A sentence that Prolog can't read is unknown. That is not evidence against it.

## How far to trust it

- Claude wrote the rules and judged nearly all of the sentences, with readers from one model family that can share a mistake.
- John answered 29 sentences in the first test. On his answers alone that test is unresolved. No person has checked the later labels.
- In the fuller-frames test, two of 21 answer files were partly filled in by a script. The findings held in its sensitivity checks, but it was a lapse in the protocol.

## Suggested next

- **Pause** adding rules, gates or related words to improve the order in this task. This isn't about grammar development in general.
- **Keep** the model alone for the order, and ask it both ways round when direction matters.
- **Test the filter, if it is wanted,** on new searches. Compare it with a cheap baseline: the model asked both ways, plain word order, and the right kind anywhere. Set the cutoff first, report how often Prolog has no answer, and compare at the same share of right ones kept.
- **Later test, on dates (Dec 31):** a filter on something Prolog can work out from the sentence itself. Prolog's reading of times helped on single statements where the dates in a sentence disagree. On the everyday mix, plain date comparing did nearly all of the work. It isn't tried on a search list. See [`prototypes/date_filter`](../../prototypes/date_filter/README.md).
- **Don't reuse these labels as fresh tests.** Exact replays are fine for an audit.
