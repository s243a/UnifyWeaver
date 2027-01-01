# Do BERT's higher layers say more about pairs of words?

**Plan for UnifyWeaver · Written on John's word, Dec 27, 2026 · The pilot ran once on Dec 31 ([#4689](https://github.com/s243a/UnifyWeaver/pull/4689)), and section 10 has what it showed. The real test isn't written**

**John's idea.** One word's sense needs few layers. Higher layers may tell us more about several words together (n-tuples). If so, that also says how much of BERT a task needs: stopping at layer 6 may be fine for single words and too early for relations.

**The test in one sentence.** On the same sentences, does going from layers 1–6 to layers 7–12 help more in telling *who did something with whom* than in telling *which sense a word has*?

**Recommendation.** Start with pairs. Make the main question "who was whose partner", because knowing each word's sense and role doesn't answer it. Keep BERT frozen, read all 13 layers once, and develop on a small pilot before writing the real test.

Tags as in the [layer-wise design](LAYERWISE_WORD_SENSE_PROJECTIONS.md): **[ours]** measured, **[lit]** from a paper, **[math]** follows from the setup, **[hyp]** a prediction.

---

## 1. What we already know

- **Sense is readable early** **[ours]**. In the locked test (D9 of the layer-wise design), sense given the word was 0.94 at layer 1, 0.97 at layer 6 and 0.96 at layer 12 with the word visible. With the word hidden it went from 0.84 to 0.96. So depth seemed to matter more when the answer had to come from the neighbours. That is a hint and tests nothing about pairs.
- **Who does what becomes readable later** **[lit]**. [Papadimitriou, Futrell and Mahowald (2022)](https://arxiv.org/abs/2203.06204) swapped subject and object in real sentences and trained a small classifier on *one noun's* state in `bert-base-uncased`. For unusual roles (*the onion chopped the chef*) it was "accurate only after the middle layers".
- **It isn't easy to find everywhere** **[lit]**. [Denning and co-authors (2025)](https://arxiv.org/abs/2504.16884) compared whole-sentence states ([CLS] for BERT) and found that they follow syntax more than who did what. Little role information was available in them, while some attention heads carried it. So we read at the nouns and not at [CLS].
- **Meaning is spread over many layers** **[lit]**. [Tenney, Das and Pavlick (2019)](https://arxiv.org/abs/1905.05950) found basic syntax earlier and semantic information spread across the network, mostly in BERT-large.
- **Our own role check** ([`role_voice_scoring`](https://github.com/s243a/UnifyWeaver/blob/main/prototypes/role_voice_scoring/README.md)) used another model's sentence vector, which rated the swapped sentence closer than the change of voice in 10 of 12 comparisons **[ours]**. Its pairs are spent and aren't used here.

We didn't find this exact comparison, pairs against single-word sense by layer on the same inputs, in a short search. That is no proof that nobody has done it.

## 2. Why swapping two words isn't enough

The obvious test swaps the roles: *the nurse thanked the pilot* against *the pilot thanked the nurse*. The words and their senses stay the same, so a bag of words can't tell them apart.

But one word can. After BERT has read the sentence, the state of *nurse* may simply say "I'm the one who did it". That is a fact about one word in its context, not about a pair.

So the main question uses **two events with the same verb and four people**, and asks who was whose partner:

> The nurse openly thanked the baker not long before the coach openly thanked the pilot.
> Whom did the nurse thank, the baker or the pilot?

Both candidates were thanked, so knowing each word's role doesn't help **[math]**. Only the link between two particular words does.

| Task | What is asked | Can one word's state answer it? | Place in the test |
|---|---|---|---|
| **Partner** | Which of two candidates was this person's partner? | Not from its sense and role. It would have to hold the partner's name, and that is the link we look for | **Primary** |
| **Role** | Did this person do it, or was it done to them? | In principle yes | Secondary, and the bridge to the papers above |
| **Sense** | Which of its two senses does the marked word have? | Yes | The comparison for depth |

## 3. The sentences

### Four frames

| Frame | Example | Partners by place |
|---|---|---|
| Side by side, active | The nurse openly thanked the baker not long before the coach openly thanked the pilot. | 1–2, 3–4 |
| One inside the other, active | The nurse, after the baker was thanked by the coach, thanked the pilot. | 1–4, 2–3 |
| Side by side, passive | The nurse was thanked by the baker before the coach was openly thanked by the pilot. | 1–2, 3–4 |
| One inside the other, passive | The nurse, just after the baker thanked the coach, was thanked by the pilot. | 1–4, 2–3 |

Within a voice, the four people stand at exactly the same places, the sentence has the same length, and the same places hold doers. Only the partners differ. In each frame both pairs of candidates also trade places, independently, so each pair of names is right half the time.

**Checked with a small script on these eight example sentences,** with BERT's own WordPieces **[ours]**: choosing by the two names, by their places, by their roles, by the frame, or by one word and the whole sentence is right exactly half the time. So is any mix of names, places, roles and voice.

**What does give the answer:** the frame *and* the two places together. A readout could therefore learn the four shapes and look the answer up. New connecting words inside the same shape don't rule that out, so the test also uses new shapes.

### New shapes, for the test only

| Shape | Example | Partners by place |
|---|---|---|
| Side by side, with *who* | The nurse who openly thanked the baker watched the coach who later thanked the pilot. | 1–2, 3–4 |
| One inside the other, with *whom* | The nurse, standing near the baker whom the coach thanked, thanked the pilot. | 1–4, 2–3 |

These two pass the same half-the-time check, with the four people at the same places **[ours]**. Their results are reported on their own.

### The sense word in the same sentence

Each sentence opens with a short clause that holds one ambiguous word and its clue, in one of two senses:

> In the old lighthouse on Sunday we kept cheering because it was so cool, and … / … we kept shivering because it was so cool, and …

The scene and the reason stay the same, and only the clue (*cheering* or *shivering*) changes.

Both versions go with all eight partner sentences, so sense and partner vary independently. One family is then **32 sentences** per clue setting: 2 senses × 4 frames × 4 ways for the people to trade places. The opening clauses of a family have the same number of WordPieces, so nothing after them moves.

### Writing rules

1. Four different everyday people per family, each one WordPiece, and none of them more likely to do the action to any other.
2. Verbs that go one way and that anyone can do to anyone: *thanked, called, followed, warned, paid, helped*. None that go both ways, like *met* or *married*.
3. No name, verb or adverb hints at a partner. The opening clause mentions none of the four.
4. Same length and same places within a voice, and within the pair of new shapes, checked with BERT's own tokenizer.
5. Two blind readers from different model families, Claude and Gemini, answer who did what to whom and which sense is meant. Each family has a fixed, balanced part of its versions read, so that every frame is read equally often. A family stays only if both readers get every version right that they see and find none awkward.

**Kept apart by design:** the test's families share no person, verb or place text with the training families. Broad kinds of scene may recur in the pilot. Half of the frames' wordings (such as *once* and *while* for *after* and *before*) and both new shapes appear only in the families that are scored. This holds in the pilot too. Every new wording and shape has to pass the same half-the-time check.

None of the locked word-sense test's 48 families or the 47 held ones is used. The 108 development families may lend their opening clauses to the pilot only.

## 4. The readout

BERT stays frozen, and every layer from 0 to 12 is exported once.

- **Partner.** Two small projections per layer turn each person's state into 32 numbers, one as "asker" and one as "candidate". The candidate with the larger dot product wins. The two candidates are handed to the readout, the two people with the other role. It doesn't have to find them. All four people take a turn as asker in every sentence.
- **Role and sense.** One projection into 64 numbers and a two-way choice (role isn't balanced against place, so it's shown next to a readout of places alone), so every task's projections have the same number of weights. Rank 64 on each side of the pair is a declared sensitivity check.
- **The same for all tasks:** training families, stopping rule, three seeds, equal weight per layer. Each layer keeps its own best epoch, since a layer at chance would otherwise stop the others early. One shared epoch is a sensitivity check.

**The one check that must give exactly one half** **[math]**: layer 0. No context is mixed in there, so the readout sees only names and places, and every such input comes once with each answer. Any other value on a balanced set stops the run, as the exact halves did before.

**Controls that are reported, with no value they must have:**

- **One word in context, the other without:** asker from layer *l* and candidate from layer 0, and the reverse. After BERT has read the sentence, one word's state may already carry the name or place of its partner. That would be a finding and not a fault. The gap to the readout with both words in context shows how much the second word adds.
- **Surface only:** a readout trained on places, punctuation, connecting words and their order, without BERT, on exactly the same split. We expect it to solve the four known shapes **[hyp]**. If it also solves the new shapes, the finding covers these sentence structures and nothing beyond syntax. **Measured on Dec 31, before any BERT run** **[ours]**: it does. A linear readout of this kind gets all ten frames right, both new shapes included, with or without punctuation. So that limit applies, and the new shapes are no stronger test of meaning. Better shapes belong in a separate study.

**Shown beside them:** a readout from the raw states without a trained projection, and known wordings against new wordings and new shapes.

## 5. The decision rule

Per family, averaged over its sentences, frames with equal weight, seeds averaged first. *Early* is the mean over layers 1–6 and *late* over layers 7–12, both fixed here and not picked from a curve.

- $G_{\text{pair}}$ = late minus early, partner accuracy on new wordings of the four known shapes
- $G_{\text{sense}}$ = late minus early, sense given the word, on the same sentences

**P1, the only confirmatory test, holds if both do** (10,000 bootstrap draws over families):

1. the lower 95% bound of $G_{\text{pair}}$ is above 0, and
2. the lower 95% bound of $G_{\text{pair}}-G_{\text{sense}}$ is above 0.

| Outcome | What we would say |
|---|---|
| Both hold | On these sentences, depth helps the link between two words more than one word's sense. John's idea holds in this narrow form |
| Only the first | Higher layers help with pairs, but not clearly more than with sense |
| Partner accuracy is high from layer 1 | Pairs are readable early too, and the idea isn't supported here |
| Partner accuracy is near one half everywhere | This readout doesn't find it. That doesn't show that BERT lacks it |

**The ceiling problem.** Sense was already at 0.94 at layer 1, so it can hardly grow. Part 2 could then hold only because partner accuracy has more room. So the pilot tries three settings of the sense clause, all written before any result is seen: clue near, clue far (the same words, with the place phrase moved in between), and clue far and weaker. Part 2 stays only if a setting meets this rule:

- early sense accuracy and early partner accuracy are within 0.10 of each other, and
- both lie between 0.65 and 0.90.

If several settings qualify, the one with the smallest gap is used, and a tie goes to the nearer clue. If none does, only part 1 is confirmatory and the comparison with sense is exploratory. That is settled **before** the real test is written. The same comparison in calibrated log loss is a sensitivity check named in advance. If it points the other way, we say that the answer depends on the scale.

**Secondary, exploratory:** the new shapes, role by layer, the one-word controls, active against passive, and side by side against one inside the other.

## 6. What it would tell us about saving work

John's practical question is how much of BERT to run and train on a 6 GB card.

| Option | What is trained | Memory at 32 paragraphs |
|---|---|---|
| Train all 12 layers | Everything | 3,963 MiB allocated, measured on John's GTX 1660 SUPER, with 229 MiB left free ([`one_model`](https://github.com/s243a/UnifyWeaver/blob/main/prototypes/one_model/README.md)) **[ours]** |
| Freeze 6, train the top 6 | Layers 7–12 | Roughly 2,000 MiB. An estimate from that table and the parameter counts, not measured |
| Freeze 12, add an output layer | The output layer | Training needs no GPU. Each sentence goes through BERT once and its states are kept |
| Stop at layer 6, add an output layer | The output layer | The same, with about half of BERT's work per sentence |

The curves by layer show what the last two options lose: if partner accuracy still climbs after layer 6, stopping there costs something for relations even where it is free for single words. A small or unclear gain would not show that layer 6 is as good. That claim needs its own margin, set by John in advance. The curves also can't say how well *training* the top layers would do. That needs its own test, which compares a few freezing depths on new sentences.

## 7. Size

**Pilot: 64 families,** 40 to train, 8 to pick the epoch and 16 to score. The scored ones also carry the new wordings and shapes. With three sense settings that is 8,448 sentences, but all of them are filled in by script from 64 sets of four people, a verb and six opening clauses.

Sixteen families show whether the test is feasible, and 13 are the fewest the pilot goes on with after both blind readings. Nothing is topped up. If fewer stay, John decides. They give only a rough spread, so the real test is sized from the **upper 80% bound** of the pilot's spread, with the multiplier for the number that stays (1.21 times the measured SD at 16 families, 1.24 at 13 **[math]**) and a floor of 0.10. With a true gain of 0.05 assumed and 90% power for each part:

| Spread (SD) used | 0.10 | 0.15 | 0.20 |
|---|---|---|---|
| Families | 43 | 95 | 169 |

The larger need of the two parts counts. Together they then have at least 80% power, not 90%. A difference of differences usually spreads more, so 95 is more likely than 43. If it comes out above 120, that goes back to John before anything is written.

**Work for the PC** is small next to the word-sense run: BERT reads the pilot in minutes on the processor. The readouts can be trained there or in a cloud session.

## 8. What it can't show

- **Only pairs, in made-up sentences of a few shapes.** Triples come later, if pairs work.
- **Syntax is a likely route, not something we rule out.** Knowing the partner may come from knowing the sentence structure.
- **Readable isn't used.** A trained readout shows what can be recovered from a layer, not what BERT does with it.
- **No single layer is named best.** The curves are descriptive.
- **Attention isn't read.** The 2025 paper found role information in some heads, so a weak result here would not be the last word.

## 9. Steps, each with John's word

1. **This plan.** dot checked it, and dot's points are in.
2. Frames, wordings and the script that checks them. No BERT.
3. The pilot's 64 families and both blind reviews. No BERT.
4. Code and a rehearsal on made-up states.
5. The pilot on John's PC. It fixes the size, and whether part 2 of P1 stays.
6. The real test's families, reviewed and locked, then one run.

## 10. What the pilot showed

One run on Dec 31, 2026, 15 scored families, near clue **[ours]**. Chart, tables and files are in [#4689](https://github.com/s243a/UnifyWeaver/pull/4689).

| Share right, in % | Layers 1 to 3 | Layer 4 | Layer 6 | Layer 8 | Layer 12 |
|---|---|---|---|---|---|
| Partner, trained shapes, new wording | 76, 80, 92 | 98 | 100 | 100 | 99 |
| Partner, new shape, side by side | 31, 39, 16 | 26 | 97 | 98 | 90 |
| Partner, new shape, one inside the other | 56, 41, 25 | 22 | 12 | 98 | 93 |
| Sense of one word | 83, 81, 73 | 74 | 71 | 73 | 80 |

**Two different answers to John's idea, by how the question is put:**

1. *Is the pair readable at all?* Yes, by layer 4 or 5, if the readout has trained on that sentence shape. It is then at its ceiling, so this test can't say what higher layers add.
2. *Is it readable in a way that carries over to a sentence shape the readout never saw?* Both shapes do well by layer 8. The side-by-side one already does at layer 6, the nested one not before layer 8. Lower down the readout mostly picks the wrong person.

The second is closer to John's idea, and it wasn't the planned main question. It was named exploratory before the run, rests on two shapes, and is no more than a lead.

**What the rules decided.** Near clue. Part 2, the comparison with sense, is exploratory, because early partner accuracy (0.909) is above 0.90. Part 1 would need 43 families.

**Recommendation: don't run the real test as section 5 has it.** Its main number, late minus early on trained shapes, would very likely come out positive, but only because layers 1 to 3 are low. That says nothing about the higher layers. **[hyp]** A better main question is the second one. dot agrees, and sketched this design:

- **Shapes:** about 6 to 8 truly different ones to train on, 2 to 4 to develop on, and 6 to 8 held out. All are new, because these two have now been seen. None is a rewording of another.
- **Sentences:** 40 to 60 fresh scored families, crossed with every held-out shape. The final size comes from the development shapes, never from the held-out ones.
- **One number, fixed in advance:** mean accuracy on layers 8 to 10 minus layers 4 to 6, every shape and family weighing the same.
- **Uncertainty:** over families and shapes together, with each shape reported and the result repeated with one shape left out at a time. Even eight shapes chosen by hand say little about all of English.
- **Controls:** people trade places so that names, places, marks and small words can't give the answer. Surface-only baselines, a strong one included, are named in advance and reported whether they fail or not. Shapes aren't picked because a baseline fails on them.

It would show that a frozen readout carries over, not that BERT understands who did what. The main question changes because a pilot suggested it, and the pilot's two shapes stay exploratory.

**For saving work.** Read from a frozen BERT, layer 6 was enough here for relations in sentence shapes seen in training, and for one of the two unseen shapes. The other needed layer 8. One word's sense showed no clear climb, with wide bands. None of this shows that freezing at layer 6 is harmless when the layers above it are *trained*. That is a separate test.

**Less memory.** BERT's saved states can stay on disk and go through memory, or a graphics card, in chunks (John's idea; `pair_chunks.py` in #4689): the same results on made-up states, with 0.5 GB instead of 2.6.

**John's answer (Dec 31):** write the plan for unseen shapes. It is [SENTENCE_SHAPE_TRANSFER_TEST.md](SENTENCE_SHAPE_TRANSFER_TEST.md), which replaces the real test of section 5.
