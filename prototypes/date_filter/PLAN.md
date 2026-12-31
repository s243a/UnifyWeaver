# Plan: does reasoning about dates make a better filter?

**Status:** a plan. Only sentences that earlier work had used have been read. No new sentence has been drawn, read, scored or judged. The numbers in the first version of this plan came from a rival that was too weak; dot's review found that, and this version replaces them.

## Why

[`G2_SEARCH_TESTS_SUMMARY.md`](../../docs/proposals/G2_SEARCH_TESTS_SUMMARY.md) found no general gain from Prolog as a filter. John suggests filtering on what Prolog understands. A list of fast cars needs a large database, and a rule about speed only moves the storage to the speeds. A date in the sentence needs no storage: Prolog compares two periods. The sentence's own fact is used when it has one. A stored fact would only be needed when it has none, or to check the sentence, and neither is part of this test.

**The question:** comparing years needs no grammar. So the test asks whether Prolog's reading of *which date belongs to which event* adds anything to plain date arithmetic.

## What is judged

One statement a sentence, one sentence an article (`statements.py`): a clause of the sentence without its time, and a period near one of the sentence's years. The verb is drawn at random among clauses with a subject and a past form, whether or not a date belongs to it. Neither draw looks at what `times.pl` can read. Made-up examples of what comes up:

| Sentence | Statement | Answer |
|---|---|---|
| Lee studied law in Rome and was mayor from 1969 to 1974. | Lee was mayor before 1966. | no |
| Lee studied law in Rome and was mayor from 1969 to 1974. | Lee studied law in Rome in the 1970s. | unknown |
| Lee moved in 1960 and wrote *Winter 1984* in 1971. | Lee wrote Winter after 1980. | no: a year in a title dates nothing |
| The mill was built around 1950. | The mill was built in 1952. | unknown |
| Lee didn't return in 1950. | Lee didn't return before 1945. | no |

The clause comes from spaCy, which `times.pl` also uses, so a sentence that spaCy misreads can give a poor statement. Readers can answer *broken*. Those are counted for each group and left out.

Readers follow [CODEBOOK.md](CODEBOOK.md). *Right* means yes. *No* and *unknown* are both "not supported" for a filter, and they are also reported apart.

## The arms

Each is a logistic fit with a ridge of 1 (`arms.py`), trained on practice and frozen in `run/trained.json`. Every arm is told whether the sentence's years disagree.

| Arm | Sees |
|---|---|
| `model` | RoBERTa large (MNLI), untrained here, on the statement, on "It was not *when* that *clause*", and on the clause alone |
| `cheap` | the model, and **the same periods that Prolog gets** (dates, spans, decades, "since", "until", "around"): do they all fit, does the nearest one to the verb fit, and does the nearest one fit when a comma, "and" and the like count as five more words |
| `both` | `cheap`, and Prolog's answer |
| `tree` | `cheap`, and the nearest period along spaCy's links |
| `logic` | `tree`, and Prolog's answer |
| `direct` | `cheap`, and Prolog with only the rules that link a date to the verb. For description |
| `years` | the model and bare years as numbers. For description |

"Nearest" is by words. If two are equally near and differ, the sign is 0. *Unknown* from Prolog is neither yes nor no.

**Prolog's rules** (`times.pl`), in order: a date phrase on the verb; *as of*; "ten years later", counted from the verb before; a phrase on a noun of the verb; a year in the name of an event; a date in front of joined verbs; and the life dates after a name. What somebody *was* belongs to grown years. After "since 1984" and before "until 1968" the answer is unknown.

**What a gain would mean.** The rival knows the periods that the sentence mentions. Prolog also works some out: how long something lasted ("between 1950 and 1960"), "ten years later", and when in a life somebody was something. So FIRST measures that whole bundle of reading times, not only which date belongs to which event. Three of the rules are rules of thumb and not strict logic: "around 1950" is taken as five years either way, nobody is a physicist before 16, and most are something between 25 and 60.

## The sentences

- Articles 18,000 to 58,000 of `../missing_rules/sample.py`, which no earlier work drew. `run/source.json` pins the eight corpus files by hash, and the slice. Each text, article and paragraph id is taken once.
- Left out by a hash that ignores spacing: every text of an earlier test, practice, and all 10,630 candidate texts of [`../search_lists`](../search_lists). Those were made again from the 636 candidate files that its `frozen.json` pinned (330 of the pairs were kept), and are the same.
- Two groups, split by the bare years alone: **400 whose years disagree** (some fit the period and some don't) and **200 others**, drawn at random. If a group has fewer, all are used. No second draw. With under 300 of the first kind, the answer is *inconclusive*.
- In practice 260 of 3,246 were of the first kind. Numbers for the natural mix are weighed back to the shares that the draw finds.

## The questions

Log loss, with 95% intervals from 10,000 redraws of articles within each group.

1. **FIRST, the one primary question. Years disagree: `both` over `cheap`.** *Helps* if the interval lies above 0, *hurts* if below, otherwise *inconclusive*.
2. **SECOND, planned, not corrected. Years disagree: `logic` over `tree`.** Do Prolog's rules add to spaCy's links alone?
3. **THIRD, planned, not corrected. Natural mix: `cheap` over `model`.**
4. **FOURTH, planned, not corrected. Natural mix: `both` over `model`.**

For description: `direct`; the periods over bare years; FIRST without *unknown*, and where Prolog has or hasn't an answer; how often it has one, in each group; each rule against the readers. As a filter: right and wrong ones shown at the cutoff that kept 90% of the right ones in practice, and wrong ones shown when each arm keeps at least 80%, 90% and 95%, with the share that it really kept. On the natural mix both shares are weighed. Statements with the same score are shown together. A group with nothing in it says *n/a*.

## Practice

| Years disagree, log loss | First set, ten-fold | Second set, before its rules were changed | Both sets, ten-fold, final rules |
|---|---|---|---|
| Statements | 98 | 148 | 245 |
| `cheap` | 0.525 | 0.479 | 0.493 |
| `both` | 0.454 | 0.410 | 0.371 |
| **FIRST: gain (standard error)** | +0.071 (0.038) | **+0.069 (0.027)** | +0.123 (0.028) |
| SECOND: gain (standard error) | +0.034 (0.031) | +0.077 (0.026) | +0.110 (0.027) |

- **The middle column is the one to expect.** Its rules and weights came from the first set (`run/second_untouched.txt`). Afterwards two rules were added from its mistakes, on life dates and on "between" for things that last, so the last column flatters Prolog.
- It also leaves out the 10 of 221 on which two readers differed, which are likely the harder ones. In the test a third reader settles those, and they count.
- With 400 statements the standard error should be near 0.017, so a gain of 0.07 would show and one of 0.02 wouldn't.
- On the natural mix nearly all of the gain is plain date arithmetic: 0.431 for `model`, 0.152 for `cheap`, 0.122 for `both`. For a filter in use, dates matter most and Prolog's grammar adds a little.

## What it can't show

- Nothing about a search list. Every statement is about an event that the sentence mentions, and only the time can be wrong. A gain would say that a date filter is worth trying on searches that name a period.
- Only sentences with a year that give a statement. In practice that was 2,163 of 12,000 for the second set.
- One language model, not trained for this. A stronger one may need no help.
- Claude writes the rules and judges the sentences. The readers don't see any answer, but they are the same kind of model. No person checks them unless John wants to.

## Steps

1. dot reviews this plan and the code. 2. John says whether to run it.
3. The sentences are drawn and scored by the model. `result.py freeze` draws them again from the pinned corpus to check, and checks that each part of the scores belongs to these items and these weights. It records hashes of all code, model files, inputs, scores, packets and versions. That is committed before anybody reads, and dot looks at it.
4. Two blind readers judge every statement, and a third gets only the ones they differ on, without their answers. All see only the sentence, the event and the period, and each says how the answers were made. An answer file must hold its own packet's numbers, each once. Votes and hashes of the answer files are committed together, once, after the freeze.
5. `result.py score` reads the votes again from those files, runs once, and `again` must give the same text. No rule, weight or label changes afterwards. If a packet turns out faulty, everything stops and it is reported.

`test_result.py` rehearses steps 3 to 5 on made-up sentences and answers, with faults put in: crossed packets, a missing statement, a changed answer file, scores of other items, and votes that don't come after the freeze.
