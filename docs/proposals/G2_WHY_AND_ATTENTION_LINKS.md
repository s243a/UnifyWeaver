# After G2: why structure pushed good sentences down, and what attention links

**Status:** Two looks taken on 2026-12-26, after G2 was scored. Neither was planned beforehand, so everything here is a lead for a next test and not a result. All readings and labels in this note are Claude's; no person has checked them.

John asked both questions: why did structure push down sentences that were right, and which words does attention link, and why? The test itself is in [`G2_SENTENCE_STRUCTURE_TEST_PLAN.md`](G2_SENTENCE_STRUCTURE_TEST_PLAN.md).

**In short**

1. **The structure rule was too strict.** None of the 19 good sentences it pushed down was backwards. In 13, the needed name or word stood somewhere else in the sentence.
2. **The right words are strong evidence, and still wrong two times in three** among the sentences judged.
3. **Attention mostly points at markers and punctuation.** What remains favours grammar partners and neighbours far more than chance would.
4. **Attention finds what a pronoun means well above the nearest noun,** on 60 examples. That supports trying it as a ranking hint, with exact constraints beside it.

## 1. The 19 good sentences

G2's rule compares who does what to whom with the query. It says *against* when every needed role is filled and at least one doesn't fit. Of the 54 judged sentences it called *against*, 19 were labelled right, 29 wrong and 6 *can't tell*.

| Main cause | Count | Example |
|---|---|---|
| **The needed name or word stands elsewhere in the sentence** | 13 | "Observers from ECOWAS Observer Mission … also monitored the elections." *The elections* fills the role and doesn't name West Africa |
| **Only the status fails:** a purpose or a plan counted as a mismatch | 3 | "helped run the Uchaguzi partnership to monitor the 2013 Kenyan elections" |
| **The relation is said another way** | 3 | Athletes "sign an NIL deal with Nike", where the rule wants Nike as the sponsor |
| The sentence says the reverse | 0 | |

Three of the 13 also failed on status, so status played a part in 6 of the 19.

**The flaw.** A role filled with words that don't mention the target was read as a contradiction. *The elections* doesn't say "not in West Africa". It says nothing about where. In Prolog terms the rule treated "not proved here" as "disproved".

**Is *against* ever useful?** Three of the 29 wrong sentences are clearly backwards, such as "India exports generic drugs to the United States and the European Union" for *Pharmaceutical companies sell products in India*. In each, the role names a **rival** of the same kind: another country stands where India or Australia should be.

**Rules to try next [conjecture], on new sentences:**

- **Promote only.** Treat every mismatch as unknown. This is the simplest, and it was already G2's leading idea.
- **Rival only.** Say *against* only when a role names a known rival of the same kind, and the target stands in the opposite role. Two different countries clash. *The elections* and *Kenya* don't.
- **Status is a separate answer.** *To monitor* gives a purpose. Whether a plan counts depends on the query, so it shouldn't decide the match.
- **Look past the marked verb.** A name in another clause is a reason to say unknown.

## 2. How far the right words go

John's point: *export* and *India* together are already a strong sign, because few other contexts use both.

| Judged sentences | Right | Wrong | Can't tell | Share right |
|---|---|---|---|---|
| The right words are there | 95 | 178 | 19 | 33% of 292 |
| Some are missing | 12 | 275 | 11 | 4% of 298 |

These are the sentences some arm put near the top, not a random sample, so the shares don't carry over to all text. Within them the words separate right from wrong well, which fits G2: a word check did most of the work.

Most of the 178 are not reversals. The words are present and not tied together as the query asks. A next test could also weigh words by how rare they are, which G2 didn't do.

## 3. What attention links

**Set-up.** BERT base (uncased) on 84 random Wikipedia paragraphs from RELEVER, 6,331 words. For each word in each of the 144 heads, take the one target with the most attention, then name the plainest reason. The scripts are in [`prototypes/attention_links/`](../../prototypes/attention_links/README.md).

**About 70% of the strongest targets are not words:** 56% are BERT's own marker tokens and 14% are punctuation. Another 4% are the word itself. Clark et al. (2019) saw the same pull towards markers and punctuation, and suggest that a head looks at a marker when its job doesn't apply.

The other 26% link two different words:

| Reason, first that applies | Share of links | If targets were picked at random |
|---|---|---|
| **Grammar partner** (one governs the other) | 33% | 2.5% |
| Other word, same sentence | 31% | 30% |
| **Neighbour** | 14% | 1% |
| Other word, another sentence | 11% | 62% |
| Same phrase | 6% | 1.7% |
| **Same word again** | 4% | 1.4% |
| Similar meaning | 1.4% | 1.1% |

So a good share has a plain reason, and roughly 40% has none that these rules can name. Some of that is reference, which no rule here covers. These examples are from head 10-2:

- "**He** retired from teaching" → *Rabi*, from another sentence.
- "damages, for **their** treatment of him" → *government*, and **him** → *Nada*.
- "A **special** chair was named after him" → *Columbia*, from an earlier sentence. Nothing in the grammar says whose chair it was.

The last kind is the most interesting for us. It is a guess that Prolog could test and never derive.

### Who does the pronoun mean?

I took one random pronoun per paragraph and wrote down the right noun before looking at any score. 60 had a noun earlier in the paragraph to point to.

| Way to pick the noun | Right, of 60 |
|---|---|
| By chance | about 10 |
| Nearest noun | 12 |
| Rollout (heads averaged, layers multiplied) | 14 |
| First noun in the paragraph | 16 |
| **Masking** each noun, largest change at the pronoun | 35 |
| **Head 5-4**, the one Clark et al. report | 35 |
| **All heads, plain average** | 38 |

- **A sum over products of heads did poorly here.** Rollout is a rough stand-in for John's sensitivity idea: it ignores the value matrices and mixes in all layers. Masking measures sensitivity more directly, and did as well as the published head.
- **Another head, 10-2, got 52.** I found it by trying all 144 on these same pronouns, so the number is flattering. It needs new text before anyone relies on it.
- **Exact constraints could remove a few misses.** Of the 25 that head 5-4 got wrong, 4 clash on a plain fact: *his* → *workers*, *its* → *companies*, *its* → *cars*, and *her* → *party*. Most of the others name a plausible rival, such as *Canada … it* → *India*. Constraints won't fix those.
- **One miss is arguable.** *His* → *performer* in "He is a regular cabaret performer" points to the same person. I left the labels as written.

This is a different task from Clark et al.'s 65%, with other text and other candidates, so the numbers shouldn't be compared.

## 4. What this suggests

| Lead | Next step, if wanted |
|---|---|
| Promote only, or *against* only for a rival | Lock both rules, then score them once on new sentences |
| Averaged heads, head 10-2 and masking as link scores | The planned mechanism test, on text with human-made labels, with the choice made on development text |
| Links that no grammar rule explains | Read a sample by hand and see which could be written as Prolog conditions |

Nothing here supports a GPU version yet.

**Limits.** One model, encyclopedia text, 60 pronouns, and one model family doing all the reading. The strongest target is a crude summary of a head, and a large attention weight doesn't prove that the model used the word.

**Sources.** Clark, Khandelwal, Levy, Manning, 2019, [What does BERT look at?](https://arxiv.org/abs/1906.04341) · Abnar, Zuidema, 2020, [Quantifying attention flow in transformers](https://arxiv.org/abs/2005.00928).
