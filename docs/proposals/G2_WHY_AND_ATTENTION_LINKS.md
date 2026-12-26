# After G2: why structure pushed good sentences down, and what attention links

**Status:** Two looks taken on 2026-12-26, after G2 was scored. Neither was planned beforehand, so everything here is a lead for a next test and not a result. All readings and labels in this note are Claude's; no person has checked them.

John asked both questions: why did structure push down sentences that were right, and which words does attention link, and why? The test itself is in [`G2_SENTENCE_STRUCTURE_TEST_PLAN.md`](G2_SENTENCE_STRUCTURE_TEST_PLAN.md).

**In short**

1. **The structure rule was too strict.** None of the 19 good sentences it pushed down was backwards. In 13, the needed name or word stood somewhere else in the sentence.
2. **The right words are strong evidence, and still wrong two times in three** among the sentences judged.
3. **Attention mostly points at markers and punctuation.** What remains favours grammar partners and neighbours far more than an even pick would.
4. **For 60 pronouns, attention picks the right noun three times as often as "take the nearest noun".** That makes it worth testing as a ranking hint, with exact constraints beside it, on fresh text that people have labelled.

## 1. The 19 good sentences

G2's rule compares who does what to whom with the query. It says *against* when every needed role is filled and at least one doesn't fit. Of the 54 judged sentences it called *against*, 19 were labelled right, 29 wrong and 6 *can't tell*.

| Main cause | Count | Example |
|---|---|---|
| **The needed name or word stands elsewhere in the sentence** | 13 | "Observers from ECOWAS Observer Mission … also monitored the elections." *The elections* fills the role and doesn't name West Africa |
| **Only the status fails:** a purpose or a plan counted as a mismatch | 3 | "helped run the Uchaguzi partnership to monitor the 2013 Kenyan elections" |
| **The relation is said another way** | 3 | Athletes "sign an NIL deal with Nike", where the rule wants Nike as the sponsor |
| The sentence says the reverse | 0 | |

Each pair's cause and reason are in [`run/why_demoted.jsonl`](../../prototypes/sentence_structure_test/run/why_demoted.jsonl). This is my diagnosis, not a set of checked labels.

Three of the 13 also failed on status, so status played a part in 6 of the 19.

**The flaw.** A role filled with words that don't mention the target was read as a contradiction. *The elections* doesn't say "not in West Africa". It says nothing about where. In Prolog terms the rule treated "not proved here" as "disproved".

**Is *against* ever useful?** Three of the 29 wrong sentences are clearly backwards, such as "India exports generic drugs to the United States and the European Union" for *Pharmaceutical companies sell products in India*. In each, the role names a **rival** of the same kind: another country stands where India or Australia should be.

**Rules to try next [conjecture], on new sentences:**

- **Promote only.** Treat every mismatch as unknown. This is the simplest, and it was already G2's leading idea.
- **Lower for a rival.** Lower a sentence only when a role names a known rival of the same kind and the target stands in the opposite role. This is a hint for ranking and never an exact *against*. "India exports to the US" doesn't contradict "companies sell in India": both can be true, two countries can share a role, and one place can contain another. An exact *against* needs an explicit contradiction about the same event.
- **Status is a separate answer.** *To monitor* gives a purpose. Whether a plan counts depends on the query, so report it beside the match. A plan is still not a fact.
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

**Set-up.** BERT base (uncased) on 84 random Wikipedia paragraphs from RELEVER, 6,331 words. For each word in each of the 144 heads, take the one target with the most attention, then name the plainest reason. The rules are tried in a fixed order, and the first that fits wins: marker, itself, punctuation, grammar partner, same word, neighbour, same phrase, similar meaning, other. Both marker tokens count as one target. The scripts are in [`prototypes/attention_links/`](../../prototypes/attention_links/README.md).

**About 70% of the strongest targets are not words:** 56% are BERT's own marker tokens and 14% are punctuation. Another 4% are the word itself. Clark et al. (2019) saw the same pull towards markers and punctuation, and suggest that a head looks at a marker when its job doesn't apply.

The other 26% link two different words:

| Reason, first that fits | Share of links | An even pick |
|---|---|---|
| **Grammar partner** (one governs the other) | 33% | 2.5% |
| Other word, same sentence | 31% | 32% |
| **Neighbour** | 14% | 1.1% |
| Other word, another sentence | 11% | 60% |
| Same phrase | 6% | 1.8% |
| **Same word again** | 4% | 1.8% |
| Similar meaning | 1.4% | 0.9% |

*An even pick* chooses evenly among the other words, for exactly the word and head pairs that made a link. Heads and words are not independent of each other, so there is no significance claim here.

So a good share has a plain reason, and roughly 40% is unexplained by these rules. That doesn't make it reference. Some of it is, as in these examples from head 10-2:

- "**He** retired from teaching" → *Rabi*, from another sentence.
- "damages, for **their** treatment of him" → *government*, and **him** → *Nada*.
- "A **special** chair was named after him" → *Columbia*, from an earlier sentence. Nothing in the grammar says whose chair it was.

The last kind is the most interesting for us. It is a guess that Prolog could test but not derive from grammar.

### Letting attention tell Prolog where to look

John's idea: a rule for every grammar partner is hard to write, but attention could tell Prolog where to search for one **[proposed]**. It suits these sentences, because no template has to cover the whole sentence. G1's four templates read none of the 351 test sentences that had the right words.

```prolog
explained(S, A, B, Rule) :-
    suggested(S, A, B, _Score),        % from attention, a hint only
    small_rule(Rule, S, A, B).         % subject-verb, verb-object, owner-owned, same name, ...
unexplained(S, A, B) :-
    suggested(S, A, B, _),
    \+ explained(S, A, B, _).
```

Each small rule reads a pair of words and exact facts about them, so the search is short. *Unexplained* means only that none of these rules matched. It is never evidence against a sentence. A pair that no rule explains is kept, and patterns that keep returning show which rule to write next. An explained pair says that a rule fits, not that attention was right about why. The facts themselves still need a parser or a tagger.

### Verbs of more than one word

John's next point: attention may suggest verbs of several words, such as *spin off* or *apply to*. A parser can mark them too, but a list of every such pair or triple grows fast, and we may not have one up front.

A first look at a verb and the word right after it, as the share of the 144 heads in which the second word's strongest other word is the verb:

| Second word | Pairs | Share of heads |
|---|---|---|
| Particle, as in *spin off* | 6 | 24% |
| Preposition, as in *applies to* | 186 | 23% |
| Other word governed by the verb | 89 | 19% |
| No grammar link | 239 | 18% |

- **The averages hardly differ.** Being next to each other may explain most of it, though this comparison can't isolate that. These are adjacent pairs as the parser labels them, not checked multi-word verbs. Six particles are far too few to judge, and split ones, as in *spin it off*, are left out.
- **The order is more promising.** *Succumbs to* (43%), *applies to* (38%) and *retired from* (33%) are near the top of the prepositions. *Dug by*, *given by* and *used by* (13%), where *by* only marks who did it, are near the bottom. Those are examples I picked from the list, not a score.
- **No list up front [proposed].** Score only pairs that occur, and keep a pair once it has scored above an unrelated neighbour in several different documents. Chaining pairs can suggest longer verbs: *put up* and *up with* in the same span suggest *put up with*. That is a proposal to check, not proof of an idiom. Memory then grows with what the text holds, not with every possible combination.

### Which noun does the pronoun mean?

I took one random pronoun per paragraph, from after its 15th word, and wrote down the right nouns before looking at any score. While labelling I saw the 45 words before the pronoun and 8 after, not the whole paragraph. 60 of the 84 had a labelled noun earlier in the paragraph. The other 24 and their reasons are in [`sample.json`](../../prototypes/attention_links/sample.json): mostly the person is named only in the title. One was my miss, and I left it out rather than add it after seeing scores.

This picks one noun by its spelling. It is not full pronoun resolution: it doesn't check whole mentions, a repeated spelling can pass by luck, and an equally good noun that I didn't list counts as wrong.

| Way to pick the noun | Right, of 60 |
|---|---|
| An even pick | about 9 |
| Nearest noun | 12 |
| Rollout (heads averaged, layers multiplied) | 14 |
| First noun in the paragraph | 16 |
| **Masking** one noun at a time, largest change at the pronoun | 35 |
| **Head 5-4**, the one Clark et al. report | 35 |
| **All heads, plain average** | 38 |

- **A sum over products of heads did poorly here.** Rollout is a rough stand-in for John's sensitivity idea: it ignores the value matrices and mixes in all layers. Masking measures sensitivity more directly, and did as well as the published head. It hid one noun here, not the whole phrase, which is what the [grammar proposal](BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md) plans.
- **Another head, 10-2, got 52.** I found it by trying all 144 on these same pronouns, so the number is flattering. It needs new text before anyone relies on it.
- **Constraints could catch a few misses.** Of the 25 that head 5-4 got wrong, 4 are possible clashes of number or type: *his* → *workers*, *its* → *companies*, *its* → *cars*, and *her* → *party*. Most of the others name a plausible rival, such as *Canada … it* → *India*. Constraints won't fix those. Number is a weak test in English, since *the company* can be *they*.
- **One miss is arguable.** *His* → *performer* in "He is a regular cabaret performer" points to the same person. I left the labels as written.

This is a different task from Clark et al.'s 65%, with other text and other candidates, so the numbers shouldn't be compared.

## 4. What this suggests

| Lead | Next step, if wanted |
|---|---|
| Promote only (simplest), or lower for a rival | Lock the rules, then score them once on new sentences |
| Averaged heads, head 10-2 and masking as link scores | The planned mechanism test, on text with human-made labels, with the choice made on development text |
| Attention as a pointer for small Prolog rules | Find rules on development paragraphs. On fresh ones, count what they explain and how often they match wrongly, beside pairs picked at the same distances without attention |

Nothing here supports a GPU version yet, and nothing here shows that attention *explains* a link.

**Limits.** One model, encyclopedia text, 60 pronouns, and one model family doing all the reading. The strongest target is a crude summary of a head, and a large attention weight doesn't prove that the model used the word.

**Sources.** Clark, Khandelwal, Levy, Manning, 2019, [What does BERT look at?](https://arxiv.org/abs/1906.04341) · Abnar, Zuidema, 2020, [Quantifying attention flow in transformers](https://arxiv.org/abs/2005.00928).
