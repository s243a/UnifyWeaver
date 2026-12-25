# Bounded grammar as a shared relation: a small parser, one GPU pass, and a filter beyond cosine

**Status:** Draft, 2026-12-25. Nothing in section 9 is implemented. The numbers come from small CPU probes in [`prototypes/bounded_grammar_probe/`](../../prototypes/bounded_grammar_probe/README.md); no kernel was timed on a GPU and no BERT model was run.

**Starts from:** the Notion proposal *Bounded Prolog grammar: CPU parser, GPU lowering and sense constraints* and its companion *Sense-aware grammar*, by John and dot. Section 10 lists where this document departs from them and why.

**Goal.** Build a small Prolog grammar, run it exactly on the CPU and in one GPU pass, then use sentence structure and word senses to improve a list that embeddings produced. BERT and Prolog both run on modest hardware, so the whole design should fit one 6 GB card, or no card at all.

**Main ideas**

1. **A parser is one case of a bounded relation.** Give each token a row number and a grammar rule becomes fact lookups. Today's row compiler already accepts a toy grammar written that way.
2. **Count parses inside the kernel instead of listing them.** Sharing each phrase cut the toy kernel from 56,474 operations to 465, in one launch.
3. **Only a complete reading may say "no".** A gap in the grammar, the dictionary or the sense list must read as unknown, and unknown keeps the candidate.
4. **Start as a re-ranking bonus, not a delete.** On public WordNet text, a bonus from senses and the folder tree raised top-10 hits from 64.0% to 71.1%. Deleting on the same evidence lowered them to 61.5%.
5. **Test that grammar itself helps.** In that probe an unordered word list did as well as the head noun at top 10. The grammar has to earn its place against that control.

**How to read the claims**

| Tag | Meaning |
|---|---|
| **[probe]** | Measured for this document on CPU, script and output committed |
| **[repo]** | Already on `main`, with its own receipt |
| **[lit]** | From a cited source, not re-tested here |
| **[math]** | Follows from the definitions |
| **[proposed]** | Design to build |
| **[conjecture]** | My expectation, with no evidence yet |

---

## 1. Why sentence structure

An embedding says what a text is about. It is weaker on who did what to whom.

| Sentence | What structure adds | What stays open |
|---|---|---|
| The cat chased the dog. | Agent and theme | Nothing |
| The dog was chased by the cat. | Same roles, different word order | Nothing |
| The cool cat went to the store. | Modifier, destination | Is *cat* an animal or a person? Is *cool* a temperature or praise? |
| The cool cat went to the store to buy some smokes. | Purpose, with the same agent | Does the purchase favour the slang reading? |

Recent work supports a separate structure stage. Training single-vector encoders to notice swapped roles and negation cost them general retrieval quality, and the authors keep cosine for recall with a separate verifier behind it [(Ralev et al., 2026)](https://iclr.cc/virtual/2026/10016058) **[lit]**. Most retrieval models did no better than random at ranking by negation, and single-vector models were among the worst [(NevIR)](https://arxiv.org/abs/2305.07614) **[lit]**.

Two limits hold throughout. A purpose is not an event that happened: *went to buy* does not say *bought*. And a store visit does not rule out an animal; it only makes one reading more likely.

## 2. What the probes found

### 2.1 Kernel size for one toy grammar

The three patterns are transitive, motion with a destination, and motion with a purpose. The five-pattern grammar adds *np verb np with np* under two attachments, so some sentences truly have two parses. All rows ran on the PTX simulator and matched SWI-Prolog's `phrase/2` **[probe]**.

| Way to run it | Launches | Circuit IR ops, 3 patterns | 5 patterns | Returns |
|---|---|---|---|---|
| **A. Clauses as written**, unrolled by today's row compiler | 1 | 23,214 | 56,474 | Every parse, up to a cap |
| **B. Noun phrases first**, then sentences, both by today's compiler | 2, with a host hand-off | 361 + 2,806 | 361 + 5,914 | Every parse, up to a cap |
| **C. Shared chart**, straight-line, hand-built IR | 1 | 395 | 465 | Number of parses |
| **C+. Shared chart with counts per phrase** | 1 | 594 | 781 | Number of parses, and how many use each phrase in each slot |
| **D. Token table read by a loop**, by today's compiler | 1, up to 17 trips | 76 per trip | 76 per trip | Accept or reject only |

What this shows:

- **The grammar needs no new kind of kernel.** A and B use the merged fact lookups and `findall/3` ([#4528](https://github.com/s243a/UnifyWeaver/pull/4528), [#4562](https://github.com/s243a/UnifyWeaver/pull/4562)) with no compiler change.
- **The problem is repeated work.** Way A copies the rest of the sentence into every noun-phrase alternative: 6 × 6 × 6 copies for three phrases.
- **Size matters in practice.** A 53,255-op kernel from the same compiler needed more than 6 GB of host memory in the driver's JIT and was stopped ([§10.2](PTX_PREDICATE_BODIES.md)) **[repo]**. Way A with five patterns is larger.
- **D has the smallest code, and the grammar is data.** Its 32-state table changes with the grammar while the kernel doesn't. It can't yet say which phrase fills which role.

What it does not show: GPU time, JIT time or memory for any of these kernels.

### 2.2 A structure filter also fits one row

A row predicate asks whether document *D* states *type(agent, theme)*, with up to 4 events per document and 3 readings per word. It answers *yes*, *no* or *unknown*. Today's compiler lowers it to 485 ops, and all 320 rows match its SWI oracle **[probe]**. So the filter and the parser can share one compiler path.

### 2.3 Senses and structure against cosine, on public text

**Task.** The WordNet filing task already in [`embedding_student_sweep`](../../prototypes/embedding_student_sweep/README.md): file a noun into its parent among 6,174 folders, from its definition. The ranker here is TF-IDF cosine, top 50.

**Rule.** Take the head noun of the definition, look up all its WordNet senses, and call a folder compatible when a sense is that folder, an ancestor of it or a descendant of it.

I chose the string rules and the bonus on one half of the items and ran the other half once (10,642 items) **[probe]**.

| Arm | Hit@1 | Hit@10 | Right folder removed, of items decided | Mean list |
|---|---|---|---|---|
| Cosine only | 30.1 | 64.0 | – | 50 |
| Delete what no sense allows | 34.8 | 61.5 | 21.3% | 15.5 |
| Same, but give no verdict when nothing survives | 37.0 | 66.0 | 13.4% | 19.6 |
| Same as row 2, using only the most frequent sense | 27.8 | 47.6 | 39.8% | 13.8 |
| **Bonus of 0.2 instead of deleting** | **37.5** | **71.1** | – | 50 |
| Control: bonus from *any* noun in the definition | 34.9 | 71.2 | – | 50 |
| Control: bonus from another item's head noun | 28.6 | 63.4 | – | 50 |

- **Logic over senses does add to cosine here:** +7.1 points at top 10 (95% interval 6.6 to 7.6) and +7.4 at top 1.
- **Picking one sense too early is the worst choice.** Keeping every reading avoids it, at the price of a few more table rows.
- **Wrong "no" answers cost more than they save.** Many came from my string rules naming the wrong head, such as *member* in "a member of the Siouan people".
- **The grammar's own share is small here.** Head noun against any noun: −0.1 at top 10 (−0.6 to 0.3), +2.6 at top 1 (2.1 to 3.1). Most of the gain is the sense list plus the tree.

Limits: TF-IDF is a weak ranker, so a neural encoder may leave less to gain. WordNet definitions name their parent class by design, and the senses and the folders come from the same resource. Intervals resample items, not folders.

## 3. The general problem

Every task below has the same shape: a few candidates per slot, exact rules that link the slots, and a bound on everything.

| Task | Slots | Candidates per slot | Exact rules | Bound |
|---|---|---|---|---|
| Parsing | Token positions | Word classes | Grammar rules, adjacency | Tokens, phrase length |
| Structure filter | Event roles | Entities and readings | Same event, same role | Events per text |
| Filing a bookmark | Folder, topic word | Senses of the topic word | Folder tree | Senses, tree depth |
| Checking generated clauses ([auto-search-grammar](https://github.com/s243a/auto-search-grammar)) | Goals in a body | Allowed predicates | Modes and types | Goals per clause |

**One lowering for all of them [proposed].** Compile the program as a *chart*: one cell per goal and argument value, each computed once. The rules stay the same while the number type in the cells changes. This is semiring parsing [(Goodman, 1999)](https://aclanthology.org/J99-4004/), and treating a parser as deduction over shared items goes back to [Shieber, Schabes and Pereira](https://arxiv.org/abs/cmp-lg/9404008) **[lit]**.

| What a cell holds | Combine with | Gives | Circuit |
|---|---|---|---|
| 0 or 1 | and, or | Is there an answer? | Exact **[repo ops]** |
| Whole number | ×, + | How many? Which facts hold in *every* answer? | Exact **[repo ops]** |
| Log score | +, `logsumexp` or `max` | Which answer is best supported? | Real **[repo ops, #4599]** |

That is where neural and Prolog logic meet on the device:

```mermaid
flowchart LR
    BERT["Frozen BERT<br/>once per text"] --> CAND["Readings per word<br/>IDs + scores"]
    LEX["Lexicon + grammar<br/>Prolog facts and rules"] --> CHART
    CAND --> CHART["Exact chart<br/>which cells exist, how many parses"]
    CHART -->|presence bits| REAL["Real-valued chart<br/>scores existing cells only"]
    CAND -->|scores| REAL
    CHART --> GATE["Verdict per candidate<br/>for / against / unknown"]
    REAL --> RANK["Re-ranked list"]
    GATE --> RANK
    COS["Cosine shortlist"] --> RANK
```

The exact chart decides what exists. The real-valued one scores only those cells. No score ever turns into an exact bit, which is already the rule for [real circuits](WAM_CIRCUIT_EXP_LOG_PROPOSAL.md).

**Limits of the idea.** A chart shares work only when a cell depends on few values. If a rule links three open readings at once, the cell count grows with their product. Such rules should link slots in pairs, through the event **[math]**. Text with no bound on nesting is out of scope.

GPU engines for this family exist: [Lobster](https://arxiv.org/abs/2503.21937) compiles neurosymbolic Datalog to GPUs, and a [GPU constituency parser](https://aclanthology.org/D13-1195/) compiled its grammar rules into kernel code in 2013 **[lit]**. The aim here is narrower: small bounded programs, exact status per row, checked against SWI-Prolog.

## 4. Step G1: the CPU reference parser

This keeps the Notion P1 contract and adds the passive.

### 4.1 Grammar

SWI-Prolog DCG over an explicit lexical table. The table lists surface form, lemma, word class, number, count or mass, and verb frame. It never assigns a sense.

```prolog
sentence(transitive(V, A, P))        --> np(A), verb(trans, V), np(P).
sentence(passive(V, A, P))           --> np(P), [was], participle(V), [by], np(A).
sentence(motion(V, A, D))            --> np(A), verb(motion, V), [to], np(D).
sentence(motion_purpose(V, A, D, G)) --> np(A), verb(motion, V), [to], np(D), purpose(A, G).
purpose(A, intended(V, A, P))        --> [to], verb(base, V), np(P).
```

**Why add the passive.** Without it, the first noun phrase is always the agent, so a word-order rule could replace the parser and no test would notice.

- A noun phrase is an optional determiner, up to 2 adjectives and a noun.
- The two uses of *to* stay distinct: destination, and infinitive of purpose.
- The buyer is the traveller in this construction only. Don't extend that to other infinitives.
- The whole input must be consumed. In the first version of my probe the grammar accepted "the cat chased the dog . dog", so this needs its own fixture.

### 4.2 Output

```prolog
entity(s1, x1, cat).        np(s1, x1, span(0, 3), head(2), det(the, definite)).
modifier(s1, x1, cool, span(1, 2)).
event(s1, e1, go, asserted).  role(s1, e1, agent, x1).  role(s1, e1, destination, x2).
event(s1, e2, buy, intended). role(s1, e2, agent, x1).  role(s1, e2, theme, x3).
purpose(s1, e1, e2).
```

- **Spans** are zero-based and half-open over normalised tokens, with a map back to the text. In "The cool cat went to the store to buy some smokes" the noun phrases are [0,3), [5,7) and [9,11), with heads 2, 6 and 10.
- **IDs** come from spans and roles, never from the order of discovery. Each parse has its own hypothesis ID.
- **Determiners** keep their surface form and a tag: *the* definite, *a* indefinite singular count, *some* indefinite unspecified quantity, none unexpressed. *some smokes* must not become an unmarked noun. A bare singular count noun is rejected.
- **Lexical units** have their own span and kind, so a later *cool cat* idiom can cover [1,3) without erasing the adjective and noun. An absent head is marked absent, never index 0.
- **Words and concepts stay in separate columns.** A sense label then can't overwrite which word was used. That matters because the fitted sense vector for *sick*/great landed almost on *awesome* (draft [#4605](https://github.com/s243a/UnifyWeaver/pull/4605), A5).

### 4.3 Bounds and status

Starting limits, chosen for engineering reasons: 16 tokens after punctuation handling, 2 adjectives per noun phrase, 1 destination, 1 purpose, 4 classes per word.

Statuses in order; the first that applies wins:

| Order | Status | Meaning | May say "no" to a match? |
|---|---|---|---|
| 1 | `malformed` | Wrong type, broken shape, invalid span or record | No |
| 2 | `incomplete(length)` | Over the token limit; the words are not inspected | No |
| 3 | `invalid_candidate` | A bad lexical record inside the limit | No |
| 4 | `oov(Token)` | A word is not in the table | No |
| 5 | `incomplete(cap)` | A parse was really dropped; an exactly full output is fine | No |
| 6 | `no_parse` | Fully evaluated, zero parses in *this* grammar | No |
| 7 | `complete` | All parses found | **Yes** |

- Inside one status, report the first offending token in order.
- `no_parse` is about the toy grammar, not about English.
- `unsupported` is used only when a rule recognises the construction. Otherwise report `no_parse`.

The last column is new, and section 6 depends on it.

### 4.4 Fixtures and exit gate

Freeze a hand-reviewed set before any lowering work:

- Each pattern with varied words; 0, 1 and 2 adjectives; every determiner; number and count errors.
- Active and passive pairs with the same roles, and pairs with roles swapped.
- Words with several classes and sentences with two real parses.
- Prefix followed by junk, missing arguments, empty input, an unknown word after a valid prefix.
- Both sides of every limit, and two faults at once: over-length plus unknown word, invalid record plus unknown word, full output plus late bad data.
- Held-out word families, not just new fillers.

Compare all distinct parses in a canonical order. Report how many derivations gave each tree separately.

**Gate:** every tree, role, span and status matches the reviewed answers. No BERT, no GPU, and no claim about general English.

### 4.5 One grammar, two readings

The grammar text must be written once. A terminal `[W]` means "the next list element" for SWI's `phrase/2`, and "`tok(I, W)`, `next(I, J)`" for the row compiler. The probe generated both forms from one table. G1 should do it by translating the DCG clauses themselves **[proposed]**.

## 5. Step G3: one forward pass

### 5.1 The shared chart

Following dot's guidance, the first candidate is a straight line of operations with every shared phrase computed once, in one launch (way C) **[proposed]**.

- **The compiler runs the chart at compile time.** It walks the positions 0..16 and emits one cell per rule prefix and position. Impossible cells are never emitted.
- **Sentence patterns share prefixes.** Transitive and *with* sentences share their first three parts, so two more patterns cost 70 ops in the probe.
- **Return counts, not a list of parses.** Output the number of parses and, for each slot and span, how many parses use it. The shape is fixed and there is no parse cap to overflow.
- **Certain and possible fall out, one phrase at a time [math].** A phrase fills a slot in *some* parse when its count is above 0, and in *every* parse when its count equals the total. To read this per role, first add the slots that map to that role in each pattern.
- **A whole event needs care [math].** If agent and theme are each certain, both hold together in every parse. If each is only possible, they may come from different parses, so "possible event" needs its own joint count.
- **List parses only when asked,** by walking the chart. That is the debug and parity path.

Counts stay exact below 2^24, and the toy grammar's bound is far below it. A larger grammar must prove its bound or report `check_failed`, as the row compiler does now.

### 5.2 The alternatives, measured on the same rows

| Variant | Choose it when |
|---|---|
| **C. Shared straight-line chart** | Default candidate |
| **D. In-kernel loop over a token table** | Code size or JIT time dominates, or the grammar changes often. A backward loop is needed for roles |
| **B. Two or three launches** | One kernel is too large, and the hand-off stays on the device |
| **A. Clauses as written** | Parity check only |

For each, on a GTX 1660 SUPER, record:

- Circuit IR ops, PTX instructions, registers and binary size;
- cold JIT time at the default level and level 1, and peak host memory;
- device memory, kernel time from device events, and warm end-to-end time with transfers shown apart.

Vary batch size (1, 1,024, 16,384, 262,144), length limit (8, 16), patterns (3, 5, about 20) and ambiguity (none, dense). Report kernels that were stopped as stopped. No host loop may step through grammar rules.

**Rule, fixed before the run:** pick the fastest warm variant among those whose cold compile stays under 5 seconds and 2 GB of host memory. If two are within 10%, pick the smaller kernel.

### 5.3 Gate

CPU reference, simulator and GPU agree on every supported row: counts, slots, status and zeroed padding. Include invalid IDs, reused buffers and dense ambiguity. Distinct statuses need a reason column, because today's row status has only `ok`, `fail`, `incomplete`, `check_failed` and `bad`.

### 5.4 Is a GPU needed for parsing?

Not for speed at this size. SWI-Prolog parsed about 100,000 short sentences per second on one 2.1 GHz cloud core with the five-pattern grammar **[probe]**. The GPU version is worth building for other reasons:

- it is the smallest honest test of the shared lowering in section 3;
- word classes and readings may already be on the device, next to the embeddings;
- the filter in section 6 runs once per query and candidate pair, which is a much larger batch.

## 6. Steps G2 and G4: from structure to a better list

### 6.1 Three answers per candidate

Let *Z(d)* be every interpretation of text *d*: each parse combined with each reading of its words.

| Verdict | Condition | Effect |
|---|---|---|
| **For** | Every interpretation in *Z(d)* states the query | Raise |
| **Against** | *Z(d)* is complete, and no interpretation states it | Lower; delete only after 6.3 |
| **Unknown** | Anything else | Leave to cosine |

- **"Complete" means** all sentences have status `complete` and every word's reading list is the full declared list.
- **A top-k cut of readings is never complete.** "None of the top 3 senses match" is weak evidence, not a contradiction.
- **"Against" means "this text does not state it".** It does not mean the claim is false. *The dog chased the cat* doesn't contradict *the cat chased the dog*.
- **Purpose, negation and quotation are part of the match.** *Went to buy* does not state *bought*.

The merged [keep mask](WAM_CIRCUIT_IR_PROPOSAL.md) already works this way: only against-only evidence prunes, and unknown stays ([#4536](https://github.com/s243a/UnifyWeaver/pull/4536)) **[repo]**.

### 6.2 Where word senses come in

```prolog
reading(Occurrence, Concept, Score, Source).   % candidates, never one winner
readings_complete(Occurrence).                 % the full declared list is present
```

- Begin with hand-labelled readings, so a failure points at the logic and not at BERT.
- Then swap in the masked-context head from draft [#4600](https://github.com/s243a/UnifyWeaver/pull/4600), using the fixed halfway construction. On its crossed test, learned rotation did not beat halfway: −0.159 on the relative margin for *cool*, 95% interval −0.188 to −0.127.
- The layer-wise work ([#4605](https://github.com/s243a/UnifyWeaver/pull/4605), [#4606](https://github.com/s243a/UnifyWeaver/pull/4606)) can replace the source later. This plan doesn't wait for it.
- Align WordPieces to words explicitly.

Role preferences are helpful but weak on their own. Resnik's 1997 study raised verb–object sense choice from 28.5% to 44.3% and concluded that such preferences need other evidence beside them [(W97-0209)](https://aclanthology.org/W97-0209/) **[lit]**.

### 6.3 When deleting is allowed

Let ε be the share of right answers in the shortlist that the filter deletes, and *K* the shortlist length. Then **[math]**

$$
\text{hit@}k\ \text{after deleting}\ \le\ (1-\varepsilon)\cdot \text{hit@}K ,
$$

so deleting can only help if ε is below $1-\text{hit@}k/\text{hit@}K$.

| List | hit@10 | hit@50 | ε must stay below |
|---|---|---|---|
| WordNet probe, TF-IDF | 64.0 | 79.9 | 19.9% |
| Bookmark filing, tuned e5-base ([receipt](../../prototypes/gating_topk_coverage/README.md)) **[repo]** | 64.9 | 84.3 | 23.0% |

That is a ceiling, not a target. **Rule [proposed]:** use the verdict as a bonus first. Allow deletion for a class of verdicts only when held-out counts put its error rate under a limit set beforehand. The exact count gate ([#4594](https://github.com/s243a/UnifyWeaver/pull/4594)) can make that decision. If deleting leaves an empty list, return the original list.

### 6.4 The test that matters (G2)

Run it on the CPU before any GPU or BERT work, with hand-labelled structure and readings.

| Arm | Question it answers |
|---|---|
| Cosine alone, same list length | Baseline |
| Cosine + word overlap, and + word order | Could something simpler do it? |
| Cosine + readings, words unordered | How much is senses alone? |
| **Cosine + readings + structure** | The proposal |
| Same with roles shuffled | Does the structure carry the gain? |
| Small cross-encoder re-ranker | Would an ordinary cheap model do as well? |

**Two sets.** A made-up set with swapped roles, passives and swapped senses shows whether the mechanism works. A win there is expected, so it proves little. The second set is natural text: the WordNet task above, with e5 vectors. The [Princeton gloss corpus](https://wordnetcode.princeton.edu/glosstag.shtml) has about 340,000 hand-made sense tags on those definitions, which would give real sense labels **[lit]**.

**Primary measure:** paired change in hit@10 against *readings, words unordered*, by word family for the made-up set and by parent folder for WordNet. Also report hit@1, coverage, wrong deletions, and the cost per query.

**Stop rule.** If structure adds nothing over unordered readings on natural text, keep the sense and tree filter, publish the result, and don't extend the grammar for retrieval. The shared lowering would still stand on its own.

**Bookmark titles come later.** They are mostly noun phrases, so they need a title grammar built from the noun-phrase rules, not these sentence patterns **[conjecture]**.

### 6.5 Open text without growing the grammar

Adding rules until the toy grammar reads real English is the wrong direction. Keep the role tables as the interface and let another producer fill them, such as an off-the-shelf dependency parser on the CPU. Its output is a guess, so it is never `complete` and can only earn a bonus **[proposed]**.

### 6.6 Learning later (G6)

Because all interpretations are enumerated, a model can train on "this text is the right answer" with no parse labels:

$$
\text{loss}=-\log\frac{\sum_{z\ \text{that state the query}}e^{\,\text{score}(z)}}{\sum_{\text{all } z}e^{\,\text{score}(z)}} .
$$

Both sums are the real-valued chart with `logsumexp`, which already has gradients in JAX. The PTX path has none, so training stays in JAX **[conjecture that it helps]**. BERT scores are not calibrated probabilities, and several scores from one sentence are not independent evidence.

## 7. The budget

Do the costly work once per text, store small integers, and keep the per-query work cheap.

| Work | How often | Where |
|---|---|---|
| Embedding and BERT readings | Once per text | CPU or the 6 GB card, offline |
| Parsing | Once per text | CPU, or one GPU pass |
| Cosine shortlist | Per query | GPU or CPU |
| Verdicts for 50 candidates | Per query | 50 rows of integer lookups |

**Storage [math].** A 768-number float32 vector takes 3,072 bytes. Four events with four integer fields and eight words with three readings take 160 bytes as int32, about 5%. For a million texts that is 0.16 GB of tables beside 3.1 GB of vectors.

Current tables also limit scale: integers must stay within 2^24, and all ID columns share one domain, so a table keyed by two IDs grows with the square of the largest one. In the probe the 32 × 11 automaton table became N × N. **Separate domains per column** would fix that **[proposed, small compiler change]**.

## 8. What the compiler would gain

| Addition | Used by | Size |
|---|---|---|
| Shared chart for bounded, non-recursive rules, with bit and count cells | Parser, filter | Main piece of work |
| ID domains per column | Token table, readings | Small |
| Reason column beside the row status | Parser statuses, findall width | Small, already wanted in [the enumeration note](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md) |
| Real-valued chart masked by the exact one | Re-ranking, training | After G4 |
| One launch's output as the next launch's table, on the device | Way B, longer pipelines | Only if way C proves too large |

The first item is tabling done at compile time over a bounded domain. It complements the [mode-directed tabling proposal](MODE_DIRECTED_TABLING_PROPOSAL.md), which covers recursion at run time.

## 9. Steps and gates

```mermaid
flowchart LR
    G1["G1 Reference parser<br/>CPU, SWI"] --> G2["G2 Does structure<br/>improve a list?<br/>CPU, hand labels"]
    G1 --> G3["G3 Shared chart<br/>one GPU pass"]
    G2 --> G4["G4 BERT readings<br/>and parser output"]
    G3 --> G5["G5 Filter on the device<br/>beside the embeddings"]
    G4 --> G5 --> G6["G6 Learned scores<br/>JAX"]
```

| Step | Delivers | Gate |
|---|---|---|
| **G1** | DCG, lexical table, reviewed fixtures, statuses, translation to indexed clauses | Exact match on all fixtures |
| **G2** | Filter test with hand labels | Beats unordered readings on natural text, or stop (6.4) |
| **G3** | Shared chart lowering and the four-way comparison | Exact parity, then the rule in 5.2 |
| **G4** | BERT readings, then parser output, in place of hand labels | Loss against G2 reported source by source |
| **G5** | Verdicts and re-ranking next to the vectors | Same list as the CPU path, with timings |
| **G6** | Learned compatibility | Beats G5 on held-out word families |

G2 and G3 don't depend on each other. **The first implementation PR should be G1 only.** Suggested files: `src/unifyweaver/grammar/bounded_grammar.pl`, `tests/test_bounded_grammar.pl` and a fixtures file.

## 10. Departures from the Notion proposal

| Notion | Here | Why |
|---|---|---|
| Three active patterns | Adds the passive | Otherwise word order alone gives the roles |
| P2: a restricted grammar-to-relation pass | A shared chart for any bounded relation, with the grammar as first user | The row compiler already takes the grammar; what it lacks is sharing (2.1) |
| Return up to M parse records | Return counts per slot; list parses on request | Fixed size, no cap, and "certain" comes free |
| GPU parity before senses | The CPU filter test runs beside GPU work | It is the cheapest way to learn whether this helps retrieval |
| Exact constraints, then ranking | Bonus first; deletion must be earned | Deleting lowered hit@10 in the WordNet probe |
| Missing readings must not be pruned as false | The same, enforced by a completeness bit | So a sense cut-off can't pose as a contradiction |
| Compare against BERT alone | Also unordered readings, word order and a small cross-encoder | Unordered nouns matched the head noun at top 10 |

Kept: CPU reference first, exact spans and determiners, separate parsing and sense steps, held-out word families, honest status, and no claim of general English parsing.

## 11. Open questions

**For John**

1. **Which list to improve first?** I suggest the made-up role set plus WordNet definitions. Both are public and need no private data.
2. **Is the passive acceptable as a fourth pattern in G1?** I suggest yes.
3. **Should G2 and G3 run side by side, or one first?** If one, I suggest G2, because it decides how much grammar is worth building.

**Technical**

4. How large may a chart get before two launches win?
5. For roles in way D, is a backward loop enough, or are counts needed at each position?
6. What error limit should allow deletion, and per which class of verdict?
7. How should readings that depend on each other, such as *cool* and *cat* as one idiom, enter the chart? As one lexical unit covering both words is the first idea.

## 12. References

**In this repository:** [WAM Circuit status](../WAM_CIRCUIT_STATUS.md) · [Declarative model status](../DECLARATIVE_MODEL_STATUS.md) · [Predicate bodies on the GPU](PTX_PREDICATE_BODIES.md) · [Collecting answers on the GPU](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md) · [Exp/log circuits](WAM_CIRCUIT_EXP_LOG_PROPOSAL.md) · [Masked-context sense mapping](MASKED_CONTEXT_SENSE_MAPPING.md) · [Grammar as soft context](../../examples/wam_circuit_grammar_register/README.md)

**Checked for this document:**

- Biberstein, Li, Devietti, Naik. [Lobster: a GPU-accelerated framework for neurosymbolic programming](https://arxiv.org/abs/2503.21937).
- Canny, Hall, Klein, 2013. [A multi-teraflop constituency parser using GPUs](https://aclanthology.org/D13-1195/).
- Goodman, 1999. [Semiring parsing](https://aclanthology.org/J99-4004/).
- [Princeton WordNet Gloss Corpus](https://wordnetcode.princeton.edu/glosstag.shtml).
- Ralev et al., 2026. [Training for compositional sensitivity reduces dense retrieval generalization](https://iclr.cc/virtual/2026/10016058).
- Resnik, 1997. [Selectional preference and sense disambiguation](https://aclanthology.org/W97-0209/).
- Shieber, Schabes, Pereira, 1994. [Principles and implementation of deductive parsing](https://arxiv.org/abs/cmp-lg/9404008).
- Weller, Lawrie, Van Durme, 2023. [NevIR: negation in neural information retrieval](https://arxiv.org/abs/2305.07614).
- Zhang, Baldridge, He, 2019. [PAWS: paraphrase adversaries from word scrambling](https://arxiv.org/abs/1904.01130), a possible later test set.

**Carried over from the Notion page, not re-read:** Pereira and Warren 1980 (definite clause grammars), PropBank, Universal Dependencies v2, Poelman et al. 2022, XPLAINSIM.
