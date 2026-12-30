# Plan: gates that a topic can move

Written before any sentence of the test was read by a person or a judge. Prototype, opt-in, not wired into anything.

## The idea

John's idea: the model finds out which small world a sentence belongs to (a microtheory, as in Cyc), and that switches the fitting rules on. The best rules are always on.

Here a rule is never quite on or off. Each has a gate, a number that says how far its reading is trusted ([../rule_gates](../rule_gates)). A topic can move that number:

    log odds that a reading is right = start + sum of the general gates + sum over topics of (share of the topic x (a level for the topic + a correction for each gate))

- **General gates first.** Every number for a topic starts at 0 and is pulled back to 0, so a topic with few examples keeps the general gates.
- **The model says the topic.** A small sentence encoder compares the sentence with one line for each of five topics (`topics.py`). A sentence can belong to several in part.
- **Only the rules are moved.** Cyc's small worlds also hold assumptions about the world ("a car is usually sold by its maker"). Those aren't tested here.

The five topics are war, politics, money between countries, business and sport. **I chose them after looking at which rules were right in used sentences,** where topic shares fitted by hand gained nothing clear (+0.0015 at best). That look is why this needs new sentences.

## Practice

3,160 new Wikipedia sentences for 316 actions that earlier tests used, one of each paragraph and action, all read by Prolog's rules for the searched word. The rarer rules are drawn more often than the plain clause (`harvest.py`).
One blind Claude reader judged them with the unchanged codebook of [../who_did_what](../who_did_what): 453 of 3,618 readings are right. That is few, since the sentences are drawn around an action word and a name, and no search ranked them.

Trained on some actions, tried on the others (`gates.py try`, splits that didn't choose the settings):

| Log loss of a reading | Lower by |
|---|---|
| Topics over the general gates | 0.0041 (-0.0010 to 0.0087), of 0.312 |
| A level for each topic alone, over the general gates | 0.0030 (-0.0009 to 0.0067) |
| Gates that move with the kind of the parties (countries, companies, organizations), over the general gates | 0.0049 (0.0001 to 0.0099) |
| Topics over the kind of the parties | -0.0008 (-0.0051 to 0.0033) |

So a topic may help a little, most of it by a level for the whole topic and not by moving single rules. **And what the search asks for, which needs no model at all, does as well.** That is why it is the second question below.

## New actions

234 actions that were never judged. 56 were defined before and never used. 178 were written for this test, before any sentence with them was looked at (`actions.py`): 60 at first, and 118 more once practice showed that a small test would tell too little.
Some are a word that was practised with parties of another kind ("threatened" for countries, now for companies). No gate knows a word, so nothing about it can be carried over.
The sentences are found, cut, read by Prolog and drawn by the same scripts and seed as in practice, with up to 9 plain and 12 other readings of each action. Sentences judged before are taken out, by id and by text.

**What the test can show.** With gains as in practice and actions that differ as much as there, 234 actions give a clear answer to the first question about one time in three. Going by practice, "inconclusive" is the most likely outcome, and it won't mean that topics do nothing.

## Judging

Two Claude readers, blind to each other, to the rules, the topics and every score, and not told that Prolog read the sentences. A third reads what they disagree on or can't tell. Per direction two of three decide, otherwise it is unsure and left out.
Every reader writes each line itself, also for "none". The votes are committed before anything is scored. No person checks them, and the write-up will say so.

## What is counted, once

`result.py freeze` pins code, practice, the trained numbers, the test sentences, readings, topics and scores first. One item is a read direction with a settled label. Intervals are 95% bootstraps over whole actions, 10,000 draws.
Each arm is trained by itself on all practice readings with the settings that practice chose. The general gates get the same training, so what is compared is only what a topic adds.

- **FIRST (John's idea):** how much lower is the log loss of a reading with topics that move the gates, over the general gates alone? *They help* if the interval lies above 0, *they harm* if below 0, otherwise inconclusive; also inconclusive with fewer than 100 right readings or 40 actions.
- **SECOND (is it the topic?):** the same over gates that move with the kind of the parties, which the search itself states. Without a gain here, a topic adds nothing that the search didn't say.
- **THIRD (is it news to the model?):** FIRST again, with the language model's own score of the statement beside the gates in both arms.

FIRST is the only primary question, and no other result can rescue it. The intervals of the others aren't corrected for being several.

Also printed, for description: a level for each topic alone; topics over a level; the kind of the parties over the general gates; FIRST with every reading weighed by how many it was drawn from; with the topics of other sentences in place of its own; by topic, by rule and without the action that gains most.

## What it can't show

- Whether a search gets a better order. Only the readings are judged, not a ranked list.
- A miss is no error: a right sentence that Prolog doesn't read isn't counted here at all.
- Whether other topics, or topics that are learned, would do better. These five are my first choice.
- Claude writes the rules, picks the actions and the topics, and judges the sentences.

No Wikipedia sentence is in this folder. The readings hold single words of them.
