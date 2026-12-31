# Where Prolog helps a search, and where it didn't

**Status:** a summary of the G2 tests up to Dec 31, 2026. It adds no new numbers: each comes from the README of its test. All of them are prototypes, and nothing uses them by default.

**In one line:** Prolog's grammar hasn't been shown to put search results in a better order, but it helps catch wrong statements, above all ones that are turned round.

## Order of the results: no lasting gain

Eight tests, each scored once on searches it hadn't used. The last six use average precision, where 1 is perfect.

| Test | Structure added to | Change (95% interval) | Says |
|---|---|---|---|
| [First test](G2_SENTENCE_STRUCTURE_TEST_PLAN.md), word roles marked by Claude readers, not Prolog (top 10) | words | -0.013 (-0.052 to +0.024) | inconclusive |
| [Other wordings](../../prototypes/other_wordings/README.md) (top 10) | model | +0.006 (-0.001 to +0.014) | no useful gain |
| [Who did what](../../prototypes/who_did_what/README.md) | model | -0.039 (-0.080 to -0.004) | no useful gain |
| [Gates for each rule](../../prototypes/rule_gates/README.md) | model | +0.004 (-0.028 to +0.034) | inconclusive |
| [Related words](../../prototypes/related_words/README.md) | model | +0.034 (+0.007 to +0.059) | gain, second-line question |
| [Fuller frames](../../prototypes/fuller_frames/README.md) | model | +0.036 (+0.002 to +0.079) | gain, second-line question |
| [Rules for four gaps](../../prototypes/more_frames/README.md) | model | +0.019 (-0.009 to +0.048) | inconclusive |
| [Both checks and related words](../../prototypes/search_lists/README.md) | model | -0.000 (-0.038 to +0.036) | inconclusive |

The two gains came with related words, whose closeness the language model scores. The fuller-frames system, unchanged, gained only +0.009 (-0.018 to +0.038) in the next test.

**What did improve the order** was the language model itself: +0.060 (+0.037 to +0.083) in the top 10 over checking for the search's words.

## Catching wrong statements: it helps

These tests cover only sentences that Prolog can read.

| | Model, asked both ways | With Prolog |
|---|---|---|
| Reversed statements accepted, known actions ([direction](../../prototypes/direction_check/README.md)) | 12.0% | 6.0% |
| Reversed statements accepted, new actions ([kind](../../prototypes/kind_check/README.md)) | 12.8% | 3.7% |
| Other wrong statements accepted, new actions ([kind](../../prototypes/kind_check/README.md)) | 23.5% | 18.8% with the kind of the other party |
| Right statements accepted, new actions ([kind](../../prototypes/kind_check/README.md)) | 85.2% | 84.7% |

On the search lists of the last test, 1,743 wrong statements got through instead of 2,146, with 259 instead of 263 of the 317 right ones. That holds at the cutoffs from practice. At a stricter cutoff more wrong ones got through.

## Why the order hardly moves

- **Prolog reads too few sentences.** It read the searched word in 40 of the 317 right statements in the last test, and only 21% to 23% of the sentences found for the two statement tests.
- **The model already knows most directions** once it is asked both ways.
- **A miss looks like a weakness.** A wrong sentence with a related word can pass a right one that Prolog couldn't read.

## Suggested: what to stop

- Adding rules, gates or related words to improve the order.
- Topic gates in their present form: [no clear gain](../../prototypes/topic_gates/README.md).
- Scoring any of these tests again. All of them are used up.

## Suggested: what to keep

- Ask the model both ways round. It is the largest gain without grammar in the direction test, and needs no Prolog.
- Prolog's direction and the kind of the other party, as an optional filter.

## Still open

- **Is grammar needed?** Plain word order did much of the same work in the direction test, and looking for the right kind anywhere in the sentence did about as well in the kind test.
- **Does a filter help on whole searches?** That needs one cutoff set in advance and new searches.
- **Are the labels right?** Claude judged nearly all of the sentences. John answered 29 in the first test, and no person has checked the rest.
