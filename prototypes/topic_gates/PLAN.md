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
| Topics over the kind of the parties, one in place of the other | -0.0008 (-0.0051 to 0.0033) |
| Topics and kind together over the kind alone | 0.0010 (-0.0020 to 0.0036) |
| Topics that move single rules, over a level for each topic | 0.0011 (-0.0011 to 0.0032) |
| Topics over the general gates, with the language model's score beside both | 0.0014 (-0.0025 to 0.0045), of 0.242 |

These intervals are exploratory: the settings were chosen on the same actions, though in other splits.

So a topic may help a little, most of it by a level for the whole topic and not by moving single rules. **And what the search asks for, which needs no model at all, does as well.** That is why it is the second question below.

## New actions

234 actions that were never judged. 56 were defined before and never used. 178 were written for this test, before any sentence with them was looked at (`actions.py`): 60 at first, and 118 more once practice showed that a small test would tell too little.
Some are a word that was practised with parties of another kind ("threatened" for countries, now for companies). No gate knows a word, but they aren't wholly new either, so FIRST is also printed without every action that shares a word with one of practice (`run/test_shared.json`, made before any label).
**The list is fixed now.** Nothing is added after a label is seen, and an action without a reading simply drops out.

The sentences are found, cut and read by Prolog by the same scripts and seed as in practice. Over all actions, each paragraph and each text counts once, and none that practice has; which reading stays is drawn by a hash. Then up to 9 plain and 12 other readings of each action are drawn.
Sentences judged in earlier tests are taken out, by id and by text.

23,000 sentences of the 234 actions, 4,839 of them read. 252 fell out because their paragraph (234) or text (18) is in practice or belongs to another action already. Drawn: **2,833 sentences of 230 actions**, with 3,215 read directions. 52 actions share a word with one of practice.

**What the test can show.** With gains as in practice and actions that differ as much as there, 234 actions give a clear answer to the first question about one time in three (spread between actions and within them as in practice, about 12 readings each). Going by practice, "inconclusive" is the most likely outcome, and it won't mean that topics do nothing.

## Judging

Two Claude readers, blind to each other, to the rules, the topics and every score, and not told that Prolog read the sentences. A third reads what they disagree on or can't tell. Per direction two of three decide, otherwise it is unsure and left out.
Every reader writes each line itself, also for "none". The votes are committed before anything is scored. No person checks them, and the write-up will say so.

## What is counted, once

`topic_result.py freeze` first pins this folder, the test sentences, readings, topics and scores, the twelve other folders whose code or data made them, the packages and the models. The practice texts are pinned too. No packet is handed out before `frozen.json` is committed, and no packet is made, no answer is collected and nothing is scored unless all of that is unchanged.
The votes count only when they were committed after the freeze and not changed since.
One item is a read direction with a settled label. Intervals are 95% bootstraps over whole actions, 10,000 draws.
Each arm is trained by itself on all practice readings with the settings that practice chose. The general gates get the same training, so what is compared is only what a topic adds.

- **FIRST (John's idea):** how much lower is the log loss of a reading with topics that move the gates, over the general gates alone? *They help* if the interval lies above 0, *they harm* if below 0, otherwise inconclusive; also inconclusive with fewer than 100 right readings or 40 actions.
- **SECOND (does a topic add to what the search says?):** topics and the kind of the parties together, over the kind alone.
- **THIRD (do different rules switch on?):** topics that move single rules, over only a level for each topic. This is the part of John's idea about rules. A gain from the level alone would say that some topics are read better than others, not that they need other rules.
- **FOURTH (is it news to the model?):** FIRST again, with the language model's own score of the statement beside the gates in both arms.

FIRST is the only primary question, and no other result can rescue it. The intervals of the others aren't corrected for being several, and one that crosses 0 doesn't show that topics add nothing.

Also printed, for description: a level for each topic and the kind of the parties, each over the general gates; topics in place of the kind; FIRST without the actions that share a word with practice, for the first 116 actions, with every reading weighed by how many it was drawn from,
with the topics of another sentence in place of its own, by topic, by rule and without the action that gains most; how many are unsure, by action.

## What it can't show

- Whether a search gets a better order. Only the readings are judged, not a ranked list.
- A miss is no error: a right sentence that Prolog doesn't read isn't counted here at all.
- Whether other topics, or topics that are learned, would do better. These five are my first choice.
- Claude writes the rules, picks the actions and the topics, and judges the sentences.

No Wikipedia sentence is in this folder. The readings hold single words of them.
