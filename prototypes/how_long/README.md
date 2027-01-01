# How long did it last?

A filter for statements such as "Ann was mayor for more than 7 years". [PLAN.md](PLAN.md) says what was asked and what practice found. The test ran once, on January 1, 2027, and is spent: no more rules, weights or labels may be fitted to these sentences and called a test.

## Result

**The primary question is inconclusive. Adding the lengths that Prolog works out, with cheap signs for how near they are and how many clauses there are, improved the filter a lot on this sample. Adding Prolog's answer about whose length it is showed no clear further gain.** Inconclusive doesn't mean that there is no effect.

600 sentences at random, each from another article, each with one statement. They come from the 6,824 eligible ones, which give a length in a form that Prolog can read and a clear number, so they don't stand for all of Wikipedia. Readers called 197 right, 181 wrong, 218 unknown and 4 broken; the broken ones are left out, so 596 count. **"Others" are the wrong and the unknown ones together.** `run/result.txt` has everything.

| Arm | Log loss | Others shown with 80% / 90% / 95% of the right ones |
|---|---|---|
| `model`, RoBERTa alone | 0.548 | 41% / 52% / 62% |
| `apart`, and the years furthest apart | 0.403 | 18% / 28% / 46% |
| `cheap`, and every length that Prolog works out, with signs for nearness and clauses | 0.243 | 7% / 10% / 12% |
| `both`, and Prolog's answer | 0.228 | 4% / 10% / 14% |
| `tree`, `cheap` and the nearest length along spaCy's links | 0.223 | 5% / 8% / 12% |
| `logic`, `tree` and Prolog's answer | 0.222 | 4% / 10% / 14% |

The 80%, 90% and 95% are set on these same sentences afterwards, so they compare the arms and aren't tested cutoffs. At the cutoff that practice gave, `cheap` shows 89.3% of the right ones and 9.3% of the others, and `both` 81.7% and 4.5%: a trade, and no clear gain.

- **FIRST, the one primary question, `both` over `cheap`: +0.015 (-0.012 to +0.042), inconclusive.** Practice had +0.055.
- SECOND, planned, not corrected for several questions, `logic` over `tree`: +0.001 (-0.021 to +0.022), inconclusive.
- THIRD, planned, not corrected either, `both` over `model`: +0.320 (+0.270 to +0.368). About half of it is the step from the years to the lengths and their signs: `cheap` over `apart` is +0.160 (+0.112 to +0.206), for description.
- Without the statements that the readers call unknown, FIRST is -0.015 (-0.045 to +0.014), for description. So what gain there is comes from the unknown ones.
- Where the lengths disagree, 102 statements: +0.075 (-0.066 to +0.220), for description.

**Prolog's own answers are careful and often missing.** Of the 378 that the readers could decide, it was right on 308, wrong on 1, and had no answer for 69.

| Prolog says | Readers: yes | no | unknown |
|---|---|---|---|
| yes, 181 | 157 | 0 | 24 |
| no, 189 | 1 | 151 | 37 |
| unknown, 226 | 39 | 30 | 157 |

Where it fails, from reading some of them afterwards, so these are leads and not findings:

- **A span in which things happened, taken as a length.** "Eight were launched between 1981 and 1987" says when, and the readers call it unknown. Of its 24 yes answers that they call unknown I read ten, and most look like this.
- **Forms without a rule.** "the first curator, 1902–06", "fell from 58% in 2002 to 49.2% in 2017", "the Minister of Education 2015-2019", "where he taught for five years", and "where he studied art" beside a sentence part that has the years.

### The readers

- Claude and Gemini agree on 646 of 700. A new Claude session settled the other 54, as the plan says, and its answers count.
- **An extra check by dot, for description only.** dot judged the same 54 before any score, without seeing an answer, but knew the design. With dot's answers in place of the third reader's, FIRST is +0.012 (-0.016 to +0.039) and SECOND -0.004 (-0.026 to +0.018). So the conclusion is the same under this one other way to settle them.
- The new Claude agrees with the first Claude on 45 of the 54 and with Gemini on 6, and dot with Gemini on 35 and with the first Claude on 16. Mostly Claude reads a length where Gemini and dot say unknown. That suggests that readers of one family judge alike. It doesn't prove a bias, or say who is right. In a later test the third reader should be of another family than the first two.
- No person checked the readers. 21 sessions, all in the right form on the first try, and no log shows a tool call. A script read every log to its end, and required a complete session with no tool asked for or run, before the next packet was sent. For Gemini that was `run_gemini.py`, sha256 `251493a0f18cfd8072cc0961eb80b339176c7f37b8327fbaf7b36ac9f15e8671`.
- **What can be checked here, and what can't:** votes, receipts, hashes and scores are in this folder. The logs, the exact model names and that script are kept privately, so a reader of this page has to take our word for what the logs show. dot's 54 answers were kept before any score, sha256 `619ad76e9053aa4664b69bce88f7ea9983578f194a825aa38cffc55913fe54b2`.
- READING.md says `agy` 1.6.0. It was 1.6.7 for the setup and all ten packets, because it updated itself before the first probe.

It is about sentences that give a length in a form that Prolog can read, 10,304 of 404,041 new ones, and says nothing about a search list.

## Files

- `lengths.pl` works out every length that a sentence gives, and whose it is. `lengths.py` runs it on spaCy's reading.
- `statements.py` draws a statement and gives the signs that need no grammar.
- `arms.py` and `practice.py` compare them: `python3 practice.py` prints `run/practice.txt`.
- `gather.py` draws new sentences, `packets.py` writes what a reader gets, `reading.py` runs one reader's session and files it, and `result.py` locks, collects and scores. `test_result.py` rehearses all that. [READING.md](READING.md) is for whoever runs the readers.
- `run/practice.jsonl` holds signs, scores and the readers' answers, and no sentence text. `run/practice_texts.json` has the hashes of all practice texts, to leave them out.
