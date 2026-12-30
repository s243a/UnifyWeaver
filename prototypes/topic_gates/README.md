# Gates that a topic can move

Prototype, opt-in, not wired into anything. [PLAN.md](PLAN.md) was fixed before the test, [run/result.txt](run/result.txt) is its one run.

John's idea: the model finds the microtheory that a sentence belongs to, and that switches the fitting rules on, with the best rules always on. Here each rule has a gate, a number that says how far its reading is trusted.
A sentence belongs in part to five topics, and each topic can move the gates away from the general ones:

    log odds that a reading is right = start + general gates + sum over topics of (share x (a level for the topic + a correction for each gate))

## Result

**Inconclusive.** 2,833 new sentences, 230 actions that were never judged before, 3,198 readings, 457 of them right. Lower log loss is better; intervals are 95% over actions.

| Question | Log loss lower by | |
|---|---|---|
| FIRST: topics over the general gates | 0.0034 (-0.0026 to 0.0092), of 0.368 | inconclusive |
| SECOND: topics and the kind of the parties, over the kind alone | 0.0031 (0.0003 to 0.0057) | they help |
| THIRD: topics that move single rules, over a level for each topic | 0.0009 (-0.0018 to 0.0034) | inconclusive |
| FOURTH: topics over the general gates, beside the language model's score | 0.0013 (-0.0013 to 0.0037), of 0.287 | inconclusive |

FIRST was the only primary question. SECOND is one of three further ones, its interval only just lies above 0 and isn't corrected for that, and it can't rescue FIRST. The plan gave FIRST about one chance in three of a clear answer.

What it does say:

- **The gain is about what practice showed** (0.0041 there), and small: about 1% of the log loss. If topics help, they help little.
- **Different rules for different topics:** no sign of that yet. Most of the gain is a level for a whole topic: readings about business are right more often, those about sport and politics less.
- **It depends on the draw.** The test holds more of the rare rules and actions than were found. Weighed back to all readings that were found, before the draw, FIRST is -0.0004: no clear gain shown.
- **Without the 52 actions that share a word with one of practice** it is -0.0009 (-0.0081 to 0.0059), also no clear gain.
- **It is uneven:** 0.017 in business and 0.010 in sport, but -0.008 in war and -0.013 in politics. These are 5 looks at one test, for description only.
- **The kind of the parties didn't hold up:** 0.0049 in practice, -0.0002 here.
- **The language model's score adds much more:** put beside the general gates, it lowers the log loss from 0.368 to 0.287. The model alone wasn't measured here.

A topic's gates are for a reading that Prolog has. A right sentence that Prolog doesn't read is a miss and isn't counted here.

## What it can't show

- Nothing here is about the order of a search.
- Only the rules were moved. A microtheory in Cyc also holds assumptions, such as "a car is usually sold by its maker". Those are untested.
- The five topics are Claude's first choice, made after looking at which rules were right in used sentences. Learned topics could do better.
- Claude wrote the rules, picked the actions and topics, and judged the sentences. No person checked them. Two blind readers agreed on 97.6% of the sentences (kappa 0.92) and a third judged the 71 on which they differed or couldn't tell; 17 read directions are still unsure. All three are the same model, so they can share a mistake.
- One step didn't go as planned. The first 14 test readers stopped because their instructions weren't in the folder. Some had seen part or all of a packet, but none recorded an answer. 14 fresh readers got the same frozen packets.

This test is spent. Another version needs new sentences.

## Running it

    python3 harvest.py find RELEVER_DIR WORK_DIR        # then cut, pairs, read and draw, for practice and for test
    python3 topics.py CAND_DIR PAIRS.json OUT.json
    python3 model.py CAND_DIR PAIRS.json OUT.json K N
    python3 gates.py try                                # practice, on actions that weren't trained on
    python3 topic_result.py check WORK_DIR              # stops unless everything is as frozen
    python3 topic_result.py again WORK_DIR              # repeats the result, or stops with an error
    python3 -m pytest test_topic_gates.py

The first five need the model files that the variables `NAMES`, `WNDB`, `BERT_DIR`, `MNLI_DIR` and `ENCODER_DIR` point to, like the folders beside this one. No Wikipedia sentence is in the repository, only ids, scores, votes and single words.
