# Plan: the claims rules on real sentences

Written Dec 27, 2026, before any statement was written or scored. dot checked it and its changes are in. The rules are `claims.pl`, `claim_words.pl` and `read.py` in `prototypes/sentence_claims`, frozen at `0f57ce53c`.

**Question.** On made-up pairs the claims step rarely gave a wrong yes or no (4, against 61 for events). Does that hold on sentences nobody wrote for a test?

## Sentences

- **Source:** the [GUM corpus](https://github.com/amir-zeldes/gum) at `1d999e5a0327`: Wikinews news and interviews, academic articles, and OpenStax textbooks, 73 documents.
- **The sentences stay out of this repository.** Wikinews is CC BY 2.5, but several OpenStax books now say CC BY-NC-SA, and I couldn't confirm the licence of every article. So the files here hold each sentence's GUM id, address and digest, and the scorer reads the text from a copy of GUM. The statements reuse the sentences' words. 17 of the 420 have the same words as their sentence, which is then short and plain. They are written `=` here, and `changes` gives the case or punctuation that differs in 3 of them. (Corrected after the statements were written. The first version of this plan called every source CC BY and kept the text. Which sentences were drawn didn't change.)
- **Drawn by a script, `draw.py`, with a fixed seed.** A sentence can be drawn if GUM's annotators marked it as a statement, it ends in a full stop and it has 6 to 40 words. That leaves 1,881. No one picks by reading.
- **Two samples, reported apart.**
  - *Ordinary:* 60 sentences, one per document. One verb in each is picked at random.
  - *Scope:* 80 sentences, at most 2 per document, 20 each where the picked verb sits in a clause ("said that ..."), is an infinitive ("wanted to ..."), has a "not" or "no", or comes with *if, unless, may, might, could, would, should* or *must*. This goes by GUM's hand-made grammar labels, not by the rules or their word table. A sentence that fits several kinds goes to the first in that order that still needs one, and no sentence is in both samples. I knew the misses on the made-up pairs when I chose these four kinds, so this sample is a test aimed at them, not a picture of ordinary text.

## Statements

Each sentence gets three short statements about its picked verb, so **420 questions: if the sentence is true, is the statement true?** Only that direction is asked. The other way round is nearly always `open`, which would pad the score.

1. The event, said plainly.
2. The same with "not".
3. One of three types, set by the draw: the event reworded, the event with who or what mixed up, or the sentence's main claim cut short with its outer words kept.

Nobody aims for an answer. The mix of yes, no and open is whatever real sentences give.

- **Writer:** a fresh Claude session that sees `WRITER.md` and the sentences. It doesn't see the rules, this plan, or any rule's answer. I have read a summary of the rules and their misses, so I neither write nor choose. I wrote the script and the instructions.
- **Unusable sentences:** the writer may reject one only if it isn't a full sentence, the picked word isn't something that happens or holds, or its subject can't be named from the sentence. The next one drawn takes its place, and the count is reported. "Hard" or "awkward" is not a reason, and nothing is drawn again.

## Answers

- Three readers answer blind, from the same instructions: two fresh Claude sessions and Gemini, which John starts.
- Where all three agree, that is the answer, whatever John says about one of the 10 below. His disagreements there are reported apart.
- John settles the rest, without seeing what any program said or which reader gave which answer, in a shuffled list that also holds 10 agreed ones mixed in as a check. Any he leaves are left out of the main count. Their number is reported, and so is the count with the answer that two of the three readers gave.
- Each statement is judged by itself: the "not" version isn't assumed to be the opposite.
- A question that two readers mark `skip` is dropped before scoring.
- Gemini's list holds the sentences, so it isn't here. Its SHA-256 is `b8ab7852f9c2a97f8a8d80ee72b7cc6762aa214cc98cecc0b541f65bf92a418e`.
- The answers are then frozen by digest. Nothing changes after the run.

### What happened, before the run

- **The three readers agree on 381 of 420.** The other 39 and the 10 agreed ones went to John.
- **He answered the first 34 of the 49 and stopped there.** 27 of the disputed ones are settled, 12 are left out, and he answered 7 of the 10 agreed ones, 6 of them as the readers did. The list was in random order, but that doesn't prove the ones left out are like the rest: 11 of the 12 are in the scope sample.
- **A change to how answers are settled.** He often gave two answers: one from the context, and `open` in a strict sense. `READ.md` told the other readers to use only what the sentence claims, so where one of his two is `open`, `open` counts. His context answers get a count of their own, with the same three marks beside it. That choice was made after his first 18 answers and before any scoring, so it isn't part of the original plan. **It can favour the claims rules, which say `open` often**, so a pass that depends on it will be reported as such.
- **He asked to be told of likely mistakes.** I asked back about three, without saying what anyone else had answered, and all three changed: `open` for one he had called false, `open` and true by context for another, and false for one where he had missed a "not". His first answers are kept and get a count too.

## Scoring, once

The same six arms as before: always open, words, roles, events, claims, and the trained model. `depends` is counted apart, as before. Ranges are 95%, drawing whole documents.

**It passes if all three hold:**

1. **Safer (the main one):** on the scope sample, claims gives fewer wrong yes or no answers per 100 questions than events, with the whole range below 0.
2. **Reliable:** in each sample, when claims says yes or no it is right at least 90% of the time. Saying neither at all is a fail.
3. **Not just silent:** in each sample, claims finds at least 90% as many of the right yes and no answers as events does.

Marks 2 and 3 are about the counts seen, not a guarantee, so their ranges and totals are given too. The two samples answer different questions, so there is no single score for both. A mark whose range can't be worked out, for want of documents or answers, is called inconclusive.

On the made-up pairs the same three numbers were 4 against 61, 97%, and 97% (145 of 149).

Also reported, for each sample and kind: answers right, share of yes and no answers found, how often each arm answers at all, fixed and broken against events, and a hand-sorted list of the misses. As a second look, the same three marks with only the answers all three readers agreed on, with two-of-three answers for the ones left out, with Gemini's answers alone, with John's context answers, with his first answers, and without the 17 statements that have the same words as their sentence.

**Why 140 sentences.** In a rough simulation with events wrong on a fifth of the scope questions, all three marks are met 96 times in 100 if claims' yes and no answers are really right 95% of the time, 70 in 100 at 93%, and 12 in 100 at 89%. So a pass means clearly good, and a narrow fail on mark 2 can be chance. More sentences would mostly add reading for John.

## What it would and wouldn't show

- **A pass** would show that the frozen rules stay careful on edited news, interviews, articles and textbooks, about one event at a time, against statements that reuse the sentence's words.
- **It wouldn't show** that they work on chat, fiction or speech, on paraphrases with new words, across several sentences, or in a search. The sentences are real, but the statements and most answers are written by AI models, and two of the three readers are the same model as the writer.
- **A fail** says what to repair first. Repairs then need another fresh test.

## Run it

```bash
git clone https://github.com/amir-zeldes/gum GUM && git -C GUM checkout 1d999e5a0327
python3 draw.py GUM /tmp/drawn.jsonl      # the same draw, with the sentences
python3 score_real.py check MNLI GUM      # needs answers.tsv, which comes after the readers
```

Setup and `MNLI` are the same as for the [first scoring](../../role_voice_scoring/README.md#run-it).
