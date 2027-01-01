# Bounded grammar as a shared relation: a small parser, one GPU pass, and a filter beyond cosine

**Status:** Draft, 2026-12-25, revised after dot's review. Step G1 is built in [`src/unifyweaver/grammar`](../../src/unifyweaver/grammar/README.md), and section 4 describes it as built. A G3 parser demonstration is built in the same folder and has run on a GTX 1660 SUPER; section 5.5 says how it differs from the plan and what was measured. Nothing else in section 9 is implemented here. The numbers come from small CPU probes in [`prototypes/bounded_grammar_probe/`](../../prototypes/bounded_grammar_probe/README.md); apart from section 5.5, no kernel was timed on a GPU, and no BERT model was run.

**Starts from:** the Notion proposal *Bounded Prolog grammar: CPU parser, GPU lowering and sense constraints* and its companion *Sense-aware grammar*, by John and dot. Section 10 lists where this document departs from them and why.

**Goal.** Build a small Prolog grammar, run it exactly on the CPU and in one GPU pass, then use sentence structure and word senses to improve a list that embeddings produced. BERT and Prolog both run on modest hardware, so the whole design should fit one 6 GB card, or no card at all.

**Main ideas**

1. **A parser is one case of a bounded relation.** Give each token a row number and a grammar rule becomes fact lookups. Today's row compiler already accepts a toy grammar written that way.
2. **Compute each phrase once.** Asked only for the number of parses, the toy kernel takes 465 operations with shared phrases and 55,034 without, both in one launch.
3. **Only a complete set of interpretations may say "yes" or "no".** A gap in the grammar, the dictionary or the sense list must read as unknown, and unknown keeps the candidate.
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

The three patterns are transitive, motion with a destination, and motion with a purpose. The five-pattern grammar adds *np verb np with np* under two attachments, so some sentences truly have two parses. Every variant ran the same 104 frozen sentences per grammar on the PTX simulator and matched SWI-Prolog's `phrase/2`; any mismatch stops the script **[probe]**.

**Same question for all: how many parses?**

| Way to run it | Circuit IR ops, 3 patterns | 5 patterns |
|---|---|---|
| **A. Clauses as written**, unrolled by today's row compiler, one kernel | 22,638 | 55,034 |
| **B. Noun phrases first**, then sentences, today's compiler, two kernels | 361 + 2,716 | 361 + 5,716 |
| **C. Shared chart**, straight-line, IR built by hand, one kernel | 395 | 465 |

**Other outputs, which are not like for like:**

| Way | Returns | 3 patterns | 5 patterns |
|---|---|---|---|
| A | Every parse, up to 4 | 23,214 | 56,474 |
| B | Every parse, up to 4 | 361 + 2,806 | 361 + 5,914 |
| C | Number of parses, and number that state one queried event | 466 | 599 |
| C | Number of parses, and per phrase and slot how many use it | 594 | 781 |
| **D. Token table read by an in-kernel loop**, today's compiler | Accept or reject | 76 per trip | 76 per trip |

What this shows:

- **The grammar needs no new kind of kernel.** A, B and D use merged features ([#4528](https://github.com/s243a/UnifyWeaver/pull/4528), [#4551](https://github.com/s243a/UnifyWeaver/pull/4551), [#4562](https://github.com/s243a/UnifyWeaver/pull/4562)) with no compiler change.
- **The problem is repeated work.** Way A copies the rest of the sentence into every noun-phrase alternative: 6 × 6 × 6 copies for three phrases.
- **Size matters in practice.** A 53,255-op kernel from the same compiler needed more than 6 GB of host memory in the driver's JIT and was stopped ([§10.2](PTX_PREDICATE_BODIES.md)) **[repo]**. Way A with five patterns is larger.
- **D has the smallest code, and the grammar is data.** Its 32-state table changes with the grammar while the kernel doesn't. It can't yet say which phrase fills which role.

What it does not show: GPU time, JIT time, registers or memory for any of these kernels. In B the first kernel's answers went back through the host as facts, so it is not a demonstration of two GPU launches. C shows what a shared lowering could reach, since no compiler emits it yet.

### 2.2 A structure filter also fits one row

A row predicate asks whether document *D* states *type(agent, theme)*, with up to 4 events per document and 3 readings per word. It answers *yes*, *no* or *unknown*. Today's compiler lowers it to 485 ops, and all 320 rows match its SWI oracle **[probe]**. So the filter and the parser can share one compiler path. The facts are random, and its `covered(D)` is a given bit: the probe doesn't show that any real text or sense list is covered.

### 2.3 Senses and structure against cosine, on public text

**Task.** The WordNet filing task already in [`embedding_student_sweep`](../../prototypes/embedding_student_sweep/README.md): file a noun into its parent among 6,174 folders, from its definition. The ranker here is TF-IDF cosine, top 50.

**Rule.** Take the head noun of the definition, look up all its WordNet senses, and call a folder compatible when a sense is that folder, an ancestor of it or a descendant of it.

I chose the string rules and the bonus on one half of the items, then ran the other half (10,642 items) **[probe]**. A rerun after review changed only the statistics, not the rules.

| Arm | Hit@1 | Hit@10 | Right folder deleted, of the 8,502 shortlisted | Mean list |
|---|---|---|---|---|
| Cosine only | 30.1 | 64.0 | – | 50 |
| Delete what no sense allows | 34.8 | 61.5 | 16.5% | 15.5 |
| Same, but give no verdict when nothing survives | 37.0 | 66.0 | 9.4% | 19.6 |
| Same as row 2, using only the most frequent sense | 27.8 | 47.6 | 34.2% | 13.8 |
| **Bonus of 0.2 instead of deleting** | **37.5** | **71.1** | 0 | 50 |
| Control: bonus from *any* noun in the definition | 34.9 | 71.2 | 0 | 50 |
| Control: bonus from another item's head noun | 28.6 | 63.4 | 0 | 50 |

- **Logic over senses does add to cosine here:** +7.1 points at top 10 (95% interval 6.3 to 7.9) and +7.4 at top 1 (6.6 to 8.3).
- **Picking one sense too early is the worst choice.** Keeping every reading avoids it, at the price of a few more table rows.
- **Wrong "no" answers cost more than they save.** Many came from my string rules naming the wrong head, such as *member* in "a member of the Siouan people".
- **The grammar's own share is small here.** Head noun against any noun: −0.1 at top 10 (−0.7 to 0.5), +2.6 at top 1 (1.9 to 3.3). Most of the gain is the sense list plus the tree.

Limits: TF-IDF is a weak ranker, so a neural encoder may leave less to gain. WordNet definitions name their parent class by design, and the senses and the folders come from the same resource. Definitions have no agent and theme to swap, so this tests a head noun, not sentence roles. Intervals resample whole folders.

## 3. The general problem

Every task below has the same shape: a few candidates per slot, exact rules that link the slots, and a bound on everything.

| Task | Slots | Candidates per slot | Exact rules | Bound |
|---|---|---|---|---|
| Parsing | Token positions | Word classes | Grammar rules, adjacency | Tokens, phrase length |
| Structure filter | Event roles | Entities and readings | Same event, same role | Events per text |
| Filing a bookmark | Folder, topic word | Senses of the topic word | Folder tree | Senses, tree depth |
| Checking generated clauses ([auto-search-grammar](https://github.com/s243a/auto-search-grammar)) | Goals in a body | Allowed predicates | Modes and types | Goals per clause |

**One lowering, starting narrow [proposed].** Compile the program as a *chart*: one cell per goal and argument value, each computed once. The rules stay the same while the number type in the cells changes. This is semiring parsing [(Goodman, 1999)](https://aclanthology.org/J99-4004/), and treating a parser as deduction over shared items goes back to [Shieber, Schabes and Pereira](https://arxiv.org/abs/cmp-lg/9404008) **[lit]**.

**What it accepts at first:** the bounded, non-recursive rules of the grammar, with positive goals only. General bounded Prolog is not automatically such a chart. Cuts, negation, repeated variables and joins between distant slots each change what a cell means, so each is refused until it has its own rule. The cell and edge format should be general from the start; the accepted programs should not.

| What a cell holds | Combine with | Gives | Circuit |
|---|---|---|---|
| 0 or 1 | and, or | Is there an answer? | Exact **[repo ops]** |
| Whole number | ×, + | How many derivations? Do all of them agree? | Exact **[repo ops]** |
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

This keeps the Notion P1 contract and adds the passive. **Built** in [`src/unifyweaver/grammar`](../../src/unifyweaver/grammar/README.md), which lists every status detail and refused construction.

### 4.1 Grammar

SWI-Prolog DCG over an explicit lexical table. The table lists surface form, lemma, word class, number, count or mass, and verb frame. It never assigns a sense.

```prolog
sentence(transitive(V, A, P))        --> np(A), verb(trans, V), np(P).
sentence(passive(V, A, P))           --> np(P), [was], participle(V), [by], np(A).
sentence(motion(V, A, D))            --> np(A), verb(motion, V), [to], np(D).
sentence(motion_purpose(V, A, D, G)) --> np(A), verb(motion, V), [to], np(D), purpose(A, G).
purpose(A, intended(V, A, P))        --> [to], verb(base, V), np(P).
```

This is the outline. The code also carries number, so that *were* goes with a plural.

**Why add the passive.** Without it, the first noun phrase is always the agent, so a word-order rule could replace the parser and no test would notice.

- A noun phrase is an optional determiner, up to 2 adjectives and a noun.
- The two uses of *to* stay distinct: destination, and infinitive of purpose.
- The buyer is the traveller in this construction only. Don't extend that to other infinitives.
- The whole input must be consumed. In the first version of my probe the grammar accepted "the cat chased the dog . dog", so this needs its own fixture.

### 4.2 Output

```prolog
entity(h1, x1, cat).        np(h1, x1, span(0, 3), head(2), det(the, definite)).
modifier(h1, x1, cool, span(1, 2)).
event(h1, e1, go, asserted).  role(h1, e1, agent, x1).  role(h1, e1, destination, x2).
event(h1, e2, buy, intended). role(h1, e2, agent, x1).  role(h1, e2, theme, x3).
purpose(h1, e1, e2).
unit(h1, u1, x1, span(1, 2), token, cool).  unit(h1, u2, x1, span(2, 3), token, cat).
```

The first column is the hypothesis, one per parse (`h1`, `h2`), and not the sentence. A table of many sentences needs the sentence's own key beside it. Every adjective, noun and verb has a `unit` row with the word as written, which is where step G4 attaches its readings.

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
| 5 | `incomplete(cap)` | A word class or a parse was really dropped; an exactly full list is fine | No |
| 6 | `unsupported(Name)` | A rule recognises a construction that this grammar leaves out | No |
| 7 | `no_parse` | Fully evaluated, zero parses in *this* grammar | No |
| 8 | `complete` | At least one parse, and all of them found | Only if the readings are complete too (6.1) |

- Inside one status, report the first offending token in order.
- **`unsupported` wins even when there are parses.** "The cat went to cut wood" parses with *cut wood* as a place, while the likelier reading, a purpose, is outside the grammar. Calling that `complete` would let it say "no" wrongly. The parses that were found are still returned.
- A third adjective is over a limit of the grammar, not a dropped word class or parse, so it is `unsupported(too_many_adjectives)`.
- Nothing is parsed from a sentence with a dropped word class.
- `no_parse` is about the toy grammar, not about English, and it is never evidence against a query.
- The status covers parsing only. Whether the word meanings are covered is a separate bit.
- `unsupported` needs a rule that recognises the construction. Without one, report `no_parse`.

The last column is new, and section 6 depends on it.

### 4.4 Fixtures and exit gate

Freeze a hand-reviewed set before any lowering work:

- Each pattern with varied words; 0, 1 and 2 adjectives; every determiner; number and count errors.
- Active and passive pairs with the same roles, and pairs with roles swapped.
- Words with several classes and sentences with two real parses.
- Prefix followed by junk, missing arguments, empty input, an unknown word after a valid prefix.
- Both sides of every limit, and two faults at once: over-length plus unknown word, invalid record plus unknown word, full output plus late bad data.
- Held-out word families, not just new fillers.
- The split case of 5.1. "The giant saw cut wood" has it for whole phrases: *the giant saw* is a possible agent and *cut wood* a possible theme, but never in one parse. For head words alone it can't happen in these four patterns, because only the first head of a transitive sentence can vary.

G1 returns every complete canonical parse, in a canonical order. It reports two numbers and never mixes them: distinct interpretations, and derivations (ways to build them).

**Gate:** every tree, role, span and status matches the reviewed answers. No BERT, no GPU, and no claim about general English.

### 4.5 One grammar, two readings

The grammar text must be written once. A terminal `[W]` means "the next list element" for SWI's `phrase/2`, and "`tok(I, W)`, `next(I, J)`" for the row compiler. The probe generated both forms from one table. G1 translates the DCG clauses themselves and refuses any rule it can't translate. Both forms give the same derivations in the same order on every sentence in the tests, in SWI-Prolog. The translated clauses still build trees, so the row compiler doesn't take them yet.

## 5. Step G3: one forward pass

### 5.1 The shared chart

Following dot's guidance, the first candidate is a straight line of operations with every shared phrase computed once, in one launch (way C) **[proposed]**.

- **The compiler runs the chart at compile time.** It walks the positions 0..16 and emits one cell per rule prefix and position. Impossible cells are never emitted.
- **Sentence patterns share prefixes.** Transitive and *with* sentences share their first three parts, so two more patterns cost 70 ops in the probe.
- **Return two counts by default:** the number of parses, and the number of parses that state the queried event. The shape is fixed and there is no parse cap to overflow.
- **The second count is joint.** It runs the same chart with every phrase switched off that doesn't match the query in its slot. Event type, roles, polarity and mode (asserted or intended) are fixed together, so the count is of whole events.
- **What the probe shows of that.** It fixes the two head words and accepts only the transitive patterns, for 599 ops with both counts included, and matches SWI on 930 sentence and query pairs. In 30 pairs of a control run, only one of the two parses states the event, and the counts say so. It does not query a verb, polarity, asserted or intended mode, passive roles or word senses.
- **Counts per phrase are not enough [math].** Suppose one parse reads (agent A, theme X) and the other (agent B, theme P). Agent A and theme P are both possible, yet no parse states A–P. This exact case must be a fixture, with both single counts at 1 and the joint count at 0. G1 has it for phrases (4.4), and G3 must return those counts for the same sentence. The head-word case has not been tested.
- **"In every parse" needs a total above 0** and a joint count equal to it.
- **Counts are of derivations** unless the lowering proves each interpretation has one derivation. Counts for different slots may only be added when no parse can use both.
- **Parses stay recoverable.** An exact debug path walks the chart and rebuilds every canonical parse, which must equal G1's list.

Counts are exact below 2^24. The compiler must derive a bound for each grammar, covering every intermediate cell and not only the totals, and refuse a grammar it can't bound.

### 5.2 The alternatives, measured on the same rows

dot's [GPU execution tradeoffs](https://github.com/s243a/UnifyWeaver/pull/4607) (draft) explains today's loop and packing policy. This plan adds no new policy to it.

| Variant | Choose it when |
|---|---|
| **C. Shared straight-line chart** | Default candidate |
| **D. In-kernel loop over a token table** | Code size or JIT time dominates, or the grammar changes often. A backward loop is needed for roles |
| **B. Two or three launches** | One kernel is too large. Count the real hand-off, on the device or through the host |
| **A. Clauses as written** | Parity check only |

Compare variants only when they answer the same question on the same complete rows. On a GTX 1660 SUPER, record for each:

- Circuit IR ops, PTX instructions, registers per thread, spill bytes and binary size;
- the cold first call and JIT time at the default level and level 1, and peak host memory;
- peak device memory, occupancy where the tools report it, and kernel time from device events;
- warm end-to-end time, with transfers and any host hand-off shown apart.

Vary batch size (1, 1,024, 16,384, 262,144), length limit (8, 16), patterns (3, 5, about 20) and ambiguity (none, dense). Report kernels that were stopped as stopped. No host loop may step through grammar rules.

**Choosing, fixed before the run.** State the workload first: batch size and how many calls one compile must serve. Then take the lowest total time, cold compile included. Within 10%, take the smaller kernel. As a first engineering target, a cold compile should stay under 5 seconds and 2 GB of host memory. That target fits this card and this project; it is not a general dispatch rule.

### 5.3 Gate

CPU reference, simulator and GPU agree on every supported row: both counts, the rebuilt parses, status and zeroed padding. Include invalid IDs, reused buffers and dense ambiguity. Distinct statuses need a reason column, because today's row status has only `ok`, `fail`, `incomplete`, `check_failed` and `bad`.

### 5.4 Is a GPU needed for parsing?

Not for speed at this size. SWI-Prolog parsed about 100,000 short sentences per second on one 2.1 GHz cloud core with the five-pattern grammar (a one-off timing of three sentences, not in the committed scripts). The GPU version is worth building for other reasons:

- it is the smallest honest test of the shared lowering in section 3;
- word classes and readings may already be on the device, next to the embeddings;
- the filter in section 6 runs once per query and candidate pair, which is a much larger batch.

### 5.5 What is built: a parser demonstration

G2 was inconclusive, so it gives no reason to put a parser on the GPU for search. John asked for the parser itself on the GPU, as a demonstration with an exact right answer for every sentence. dot agreed to these differences from 5.1 and 5.2:

| Plan | Built | Why |
|---|---|---|
| Parse count and a joint count for a queried event | Interpretations, derivations and parse number K | A demonstration needs the parses. The joint count belongs to the filter, G5 |
| Rebuild parses on a debug path | The kernel returns parse K, counted along the chart | Every parse can then be held against G1 |
| One chart, counts of derivations | Two charts, one for each of G1's counts | They differ: *the dog chased the sheep* is 1 and 2 |
| Compare ways A, B, C and D | Way C only | Still open. This isn't the comparison in 5.2 |

**How it is compiled.** The rules of G1 are the source, unchanged. The compiler splits them into cases over word classes, since a chart cell can't hold a term, then draws up the chart for positions 0..16 as straight-line Circuit IR. The refused constructions are in it, their recursion unrolled by position. Words are tables. The [grammar README](../../src/unifyweaver/grammar/README.md#the-same-grammar-as-a-gpu-kernel-step-g3) has the row format and what is refused.

**Exactness.** The compiler works out the largest value every wire can take, for each sentence length, and refuses a grammar or word table that could pass 2^24.

**Size.** 3,811 ops for the counts and 5,370 with parse K, against 599 for the probe in 5.1, which had three patterns and no refused constructions. Four patterns alone take 1,203 and 2,847.

**Checked on a GTX 1660 SUPER** (2026-12-26, `examples/ptx_rows/gpu_check_grammar.py` at `bd88c19b`). All 146,702 sentences give G1's whole result, every parse included. The [grammar README](../../src/unifyweaver/grammar/README.md#on-a-gtx-1660-super) has the numbers, how they were taken and the receipt. At JIT level 1:

| | Counts | With parse K |
|---|---:|---:|
| First load | 2.1 s | 4.6 s |
| Kernel, 262,144 sentences | 15.6 ms | 24.7 ms |
| The same, from host array to host array | 27.7 ms | 39.6 ms |

- **Against the target in 5.2:** both load in under 5 s and 2 GB at level 1. At the default level the kernel with parse K takes 12.5 s and misses it. Both kernels already use all 255 registers and set local memory aside, so a grammar much larger than this one would probably miss it too **[inferred]**.
- **5.4 still holds: no text-to-tree end-to-end speedup has been demonstrated.** Splitting text now has a PyTorch version that takes 61 ms on the card for 262,144 sentences, but rebuilding a tree still takes longer than SWI's own parse of that sentence. Numbers in and numbers out is the promising use, which is the shape of the filter in section 6. That filter has not been measured.
- **Compiled for the CPU, the kernel reaches nearly the GPU's throughput (2026-12-27).** On one PC and for 262,144 sentences, the same instructions as C take 34 ms on 8 CPU threads, and the GPU 32 ms. From rows to answers it is 75 against 54 ms, and from text to answers 351 against 93 ms, where the CPU's text step was not tuned.
- **Facts no longer need a tree (2026-12-27).** Entities, events and roles are read from the kernel's numbers as columns, one row per parse, so an agent of one parse never meets the theme of another. All facts of the 12,787 test parses match G1's. The [grammar README](../../src/unifyweaver/grammar/README.md#who-did-what-without-a-tree) has the times: 170 ms on the GPU from text to facts for 262,144 sentences that all parse, and about 1.0 s on the CPU beside it. A joint count is then a sum over a sentence's rows; the filter of section 6 is still not built or measured.
- **Rules can be left out (2026-12-27), John's idea.** `without([passive])` gives a smaller grammar and kernel from the same source. On made-up sentences a missing pattern mostly fails in the open, as `no_parse`, while a missing refusal can turn a refused sentence into a `complete` answer with no sign of the refusal. `complete` then holds only for the smaller grammar, and its export says which one that is, so a filter has to check it. The [grammar README](../../src/unifyweaver/grammar/README.md#smaller-parsers-with-rules-left-out) has the table. How much time or memory a smaller kernel saves on a card is not measured.
- **Sentences inside sentences, first part built (2026-12-27), John's idea.** With `nested(true)`, *the cat that chased the dog went to the store* is read, and so is a clause inside a clause. The [grammar README](../../src/unifyweaver/grammar/README.md#sentences-inside-sentences) has the rules and tests. John's plan was to open one more level in each pass of a loop, up to a cap on the passes. **Counting turned out not to need that loop.** An inner phrase is always shorter than the one around it, so one bottom-up launch counts every depth, and a loop would repeat the same work. The loop belongs in the *reading* of a parse, where straight-line code costs most: 25,896 operations against 8,966 for the counts.
- **The loop, built for reading a parse (2026-12-28).** `LevelReader` opens one more level of parse number K in each pass, up to a limit on the passes. At the limit, a phrase that isn't open keeps its words, its kind, its own parse number and its place in the tree, so the reading can go on from there. The counts are exact at any limit. Three answers stay apart: whether the grammar covers the sentence, whether the list of trees was cut, and whether a parse was fully read. Only the last depends on the passes. Two kernels of 10,453 and 4,567 operations take the place of one of 25,896. On a CPU that is smaller but not faster. A GPU gives the same answers (next point).
- **Who did what in nested sentences, as columns (2026-12-28).** `NestedFactReader` gives the entities, events and roles of a parse that was read to the end, without a Prolog tree. Its tables describe one level of a sentence, and the reading says which phrase stands in which. An event from a relative clause is marked `described`, so a search doesn't take it for something the sentence asserts. All facts match the CPU parser's on about 5,700 parses. The first run on a GPU (2026-12-31) failed: outputs that share a value were stored once, which no simulator showed. With that fixed, a second run the same day got every parse and fact of 18,531 sentences right. From text to facts, the largest batch tested, 262,144 sentences, took a median of 229 ms on the GPU and 1,069 ms on all threads of the CPU beside it. The ratio is rough: the GPU's times ran from 219 to 503 ms, and facts from rows alone, timed separately, had a median of 323 ms. The cause was not measured. At the three smaller sizes tested (1, 1,024 and 16,384) the CPU's median was lower. The check is `examples/ptx_rows/gpu_check_nested_grammar.py`. [Details](../../src/unifyweaver/grammar/README.md#nested-sentences-on-a-gtx-1660-super).
- **Rule gates, John's idea. CPU reference built (2027-01-01), nothing trained on real data.** Leaving a rule out saves space. How much to *rely* on a rule that is there is a separate question, and needs a separate number.
  - Give each rule a value for how optional it is. A rule on the firm side of a threshold stays fixed at 1. For the others the value is the starting point of a gate that training moves.
  - A gate multiplies the weight of the parses that use its rule, in a second, real-valued chart (section 3). Gates of 0 and 1 have to give today's counts exactly.
  - A rule's error may depend on which other rules are there, so a predicted error for the *chosen set* of rules could set the starting value.
  - A wrong reading and no reading are different outcomes and need separate rates. The [table of rules left out](../../src/unifyweaver/grammar/README.md#smaller-parsers-with-rules-left-out) already keeps them apart.
  - A gate never touches the exact status. Turning a refusal down must not make a sentence `complete`.
  - **Microtheories.** A gate's input is a sum: the rule's own importance, that of each group it is in, a number for the logical type of each noun in a role, and a learned link from a language model. A group that adds one fixed number can be folded into its rules, so a group's part depends on the clauses around the rule's use (main, relative, purpose). Scope is not part of the sum: a rule that doesn't apply is off.
  - **Inheritance between microtheories is implication, also John's.** Being in one implies being in its parent, so the parent's importance is inherited. A *hard* implication is stated in Prolog and always holds, also backwards for scope: with the parent off, the child is off. A *soft* one is a gate of its own, which can be trained and may depend on the clauses around the rule. The [defaults of the circuit proposal](WAM_CIRCUIT_IR_PROPOSAL.md) keep hard and soft apart in the same way. Here both only pass importance on; nothing is proved by a soft one.
  - **The link** goes through a basis of John's: the top singular vectors of the table that says which rules are valid for which sentence. A map from the sentence's embedding to that basis is fitted first, and the gates learn how much to use it. An earlier look at 12 *other* rules (the spaCy search rules of `prototypes/rule_gates`, used practice data) found sensible directions, verb rules against noun rules, and no gain from using which rules fired as an input to the gates. So the link has to bring something that the rules don't.
  - **What the reference shows:** the arithmetic is right, against a list of every reading. It also shows how little there is to choose on this grammar: apart from one ambiguous noun, 10 of 1,256 made-up sentences had two readings. The [grammar README](../../src/unifyweaver/grammar/README.md#how-far-to-trust-a-rule-gates) has the details.
  - **Next [proposed, dot's review]:** judged sentences, in matched sets (main clause, relative clause, purpose), with "none of these" as an answer, split by verb and by construction. An only reading has a share of 1 whatever its gates, so accepting or refusing it needs its own trained part, reported as coverage against errors. Compare one constant, one number per rule, real groups, shuffled groups, clause kinds and types, and then the link, on held-out log loss. Learned degrees for soft implications are a comparison of their own. Only if something wins there is a GPU version worth building.
- **Still open:** ways A, B and D, and two planted mistakes in the arithmetic of the parse number that no test sentence shows (see the README).

## 6. Steps G2 and G4: from structure to a better list

### 6.1 Three answers per candidate

Let *Z(d)* be every interpretation of text *d*: each parse combined with each reading of its words. Call it **closed** when it is not empty, every sentence has status `complete`, and every word that matters has its full declared reading list.

| Verdict | Condition | Effect |
|---|---|---|
| **For** | *Z(d)* is closed, and every interpretation states the query | Raise |
| **Against** | *Z(d)* is closed, and no interpretation states it | Lower; delete only after 6.3 |
| **Unknown** | Anything else, including an empty *Z(d)* | Leave to cosine |

- **Both verdicts need a closed set.** A missing parse could break "every" as easily as "no". The only exception is a separate proof that holds whatever was left out.
- **A top-k cut of readings is never closed.** "None of the top 3 senses match" is weak evidence, not a contradiction.
- **Closed means closed over our dictionary.** Words have uses that no dictionary lists, so even a closed "against" can be wrong. That is why deleting has to be earned.
- **"Against" means "this text does not state it".** It does not mean the claim is false. *The dog chased the cat* doesn't contradict *the cat chased the dog*.
- **Purpose, negation and quotation are part of the match.** *Went to buy* does not state *bought*.

Fixtures for this step: an empty *Z*, an incomplete parse, a missing reading list, an invalid record, and an error that appears only after a match was found. None may give "for" or "against".

The merged [keep mask](WAM_CIRCUIT_IR_PROPOSAL.md) already works this way: only against-only evidence prunes, and unknown stays ([#4536](https://github.com/s243a/UnifyWeaver/pull/4536)) **[repo]**.

### 6.2 Where word senses come in

```prolog
reading(Occurrence, Concept, Score, Source).   % candidates, never one winner
readings_complete(Occurrence).                 % the full declared list is present
```

- Begin with hand-labelled readings, so a failure points at the logic and not at BERT.
- Then swap in the masked-context head from draft [#4600](https://github.com/s243a/UnifyWeaver/pull/4600), using the fixed halfway construction. On its crossed test, learned rotation did not beat halfway: −0.159 on the relative margin for *cool*, 95% interval −0.188 to −0.127.
- The layer-wise work ([#4605](https://github.com/s243a/UnifyWeaver/pull/4605), [#4606](https://github.com/s243a/UnifyWeaver/pull/4606)) can replace the source later. This plan doesn't wait for it.
- That head reads a masked target, so it is a compatibility check. The natural baseline is BERT reading the intact sentence, which #4600 did not test.
- Align WordPieces to words explicitly.

Role preferences are helpful but weak on their own. Resnik's 1997 study raised verb–object sense choice from 28.5% to 44.3% and concluded that such preferences need other evidence beside them [(W97-0209)](https://aclanthology.org/W97-0209/) **[lit]**.

### 6.3 When deleting is allowed

Take only queries whose right answer is in the cosine shortlist of length *K*. Let ε be the share of those whose right answer the filter deletes. Then over all queries **[math]**

$$
\text{hit@}k\ \text{after deleting}\ \le\ (1-\varepsilon)\cdot \text{hit@}K ,
$$

so deleting can help only if ε is below $1-\text{hit@}k/\text{hit@}K$.

| List | hit@10 | hit@50 | ε must stay below | Measured ε |
|---|---|---|---|---|
| WordNet probe, TF-IDF | 64.0 | 79.9 | 19.9% | 16.5%, and hit@10 still fell |
| Bookmark filing, tuned e5-base ([receipt](../../prototypes/gating_topk_coverage/README.md)) **[repo]** | 64.9 | 84.3 | 23.0% | not measured |

So the limit is necessary and not sufficient: what survives must also be short enough. **Rule [proposed]:** use the verdict as a bonus first. Allow deletion for a class of verdicts only when held-out counts put its error rate under a limit set beforehand. The exact count gate ([#4594](https://github.com/s243a/UnifyWeaver/pull/4594)) can make that decision. If deleting leaves an empty list, return the original list.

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

**Three sets, with different jobs.**

| Set | Job |
|---|---|
| Made-up sentences with swapped roles, passives and swapped senses | Shows that the mechanism works. A win is expected, so it proves little |
| **Natural sentences and queries**, chosen independently, where roles, direction or scope change what is relevant | **The decision.** Same shortlist and same controls in every arm |
| WordNet definitions with e5 vectors | Guides the filing task only |

The [Princeton gloss corpus](https://wordnetcode.princeton.edu/glosstag.shtml) has about 340,000 hand-made sense tags on the definitions, which would give real sense labels for the third set **[lit]**. The natural set still has to be found or built, and finding it is part of G2.

**Run on 2026-12-26, inconclusive:** [`G2_SENTENCE_STRUCTURE_TEST_PLAN.md`](G2_SENTENCE_STRUCTURE_TEST_PLAN.md) uses as the natural set single sentences from 40 RELEVER queries whose relation could run either way. It replaces hit@10 with precision@10, because those queries have many right answers. Structure added −0.0125 (−0.052 to +0.024) over a word check, so it doesn't support a bigger grammar for search. The tests that followed are summed up in [`G2_SEARCH_TESTS_SUMMARY.md`](G2_SEARCH_TESTS_SUMMARY.md): on selected sentences that Prolog reads, direction and how well the other party fits help judge a statement, but a general benefit for search, in the order or as a filter, is not established.

**Primary measure:** paired change in hit@10 on the natural set against *readings, words unordered*, resampled by query family. Also report hit@1, coverage, wrong deletions and cost per query.

**Decision rule, locked before any score is seen.** Fix δ, the smallest gain worth having, and a sample size that could detect it. I suggest δ = 2 points. Then read the 95% interval of the primary measure:

- **Upper end below δ:** no useful gain. Stop expanding the grammar for retrieval, keep the sense and tree filter, and publish the result.
- **Lower end above 0 and estimate at least δ:** useful gain. Go on to G4.
- **Anything else:** inconclusive, and reported as that. It is not evidence of no benefit, and it calls for more data or a decision by John.

The shared chart is worth building on its own merits in all three cases.

**Bookmark titles come later.** They are mostly noun phrases, so they need a title grammar built from the noun-phrase rules, not these sentence patterns **[conjecture]**.

### 6.5 Open text without growing the grammar

Adding rules until the toy grammar reads real English is the wrong direction. Keep the role tables as the interface and let another producer fill them, such as an off-the-shelf dependency parser on the CPU. Its output is a guess, so it is never `complete` and can only earn a bonus **[proposed]**.

### 6.6 Learning later (G6)

Because all interpretations are enumerated, a model can train on "this text is the right answer" with no parse labels:

$$
\text{loss}=-\log\frac{\sum_{z\ \text{that state the query}}e^{\,\text{score}(z)}}{\sum_{\text{all } z}e^{\,\text{score}(z)}} .
$$

Both sums are the real-valued chart with `logsumexp`, which already has gradients in JAX. The PTX path has none, so training stays in JAX **[conjecture that it helps]**. BERT scores are not calibrated probabilities, and several scores from one sentence are not independent evidence.

### 6.7 A possible next step: links inside a paragraph

John's idea: let attention inform which earlier mention a word like *they* refers to, and write the conditions on that link as Prolog constraints **[proposed, nothing built]**. Everything above reads one sentence at a time. Plain, narrative text spreads one fact over several short sentences, so it needs such links.

**Why it matters here.** In a screening of RELEVER results for G2, about 40% of the 67 passages that both Claude readers judged right needed a second sentence, the page title or a pronoun to state the fact. No person checked those labels **[probe, uncommitted reading notes]**.

**Unit: one paragraph plus its title.** Topics drift and timelines jump over longer text, so links do not cross a paragraph at first. This is a deliberate small starting point, not a finding that paragraphs are the best unit. BERT-base coreference did best with segments of at most 128 word pieces (74.4 F1 on OntoNotes development, against 70.7 at 512) [(Joshi et al., 2019)](https://arxiv.org/abs/1908.09091) **[lit]**, so a short context at least costs little there. A mention taken from the title is marked as such.

**Neither source is enough alone.** For mentions known to refer back, Clark et al. measured how often each method points to a right earlier mention, on CoNLL-2012 text cut to 128 tokens. That is easier than full coreference, where the mentions must be found too [(2019, Table 2)](https://arxiv.org/abs/1906.04341) **[lit]**:

| Method | All mentions | Pronouns |
|---|---|---|
| Nearest mention | 27% | 29% |
| Best single attention head in BERT-base | 65% | 64% |
| Simple rules (string, head word, number, gender and person) | 69% | 70% |

The head was not trained for the task. The paper doesn't say which data it was picked on, so 65% may be flattering. It did not test the head and the rules together, so a gain from joining them is a **[conjecture]**.

**From one head to sensitivity.** John's second point: think of attention as sensitivity, meaning how much an earlier token influences the current prediction. That extends past a single head, because influence can be read as a sum over products of attention heads.

**The precise form is the chain rule.** Let $h_\ell(i)$ be token *i* after layer *ℓ*, and $J_\ell(i,j)$ its sensitivity to the input vector of token *j* **[math, pointed out by dot]**:

$$
J_\ell(i,j)=\frac{\partial h_\ell(i)}{\partial h_0(j)},\qquad
J_\ell(i,j)=\sum_k \frac{\partial h_\ell(i)}{\partial h_{\ell-1}(k)}\,J_{\ell-1}(k,j).
$$

This is a sum over paths of products, and it covers everything in the layer: attention, the way attention patterns shift, feed-forward parts and normalization. Its cells are matrices, so nobody should compute it in full. It says what the cheaper scores approximate.

- **Products of heads alone are exact in a smaller case.** With attention layers only, no layer normalization and patterns held fixed, the output before any softmax is linear in the input embeddings, apart from biases. Two heads in a row then act like one head whose pattern is the product of theirs [(Elhage et al., 2021)](https://transformer-circuits.pub/2021/framework/index.html) **[lit]**. Each path also carries the product of the heads' value and output matrices.
- **Attention rollout is a cheap stand-in.** It averages the heads, adds the residual link, scales each row to sum to 1 and multiplies the layers [(Abnar and Zuidema, 2020)](https://arxiv.org/abs/2005.00928) **[lit]**. They tried it on masked pronouns in BERT, on two example sentences only, and rollout matched the model's own prediction in one of them.
- **Rollout is already a chart.** It is the ×, + row of section 3 with real numbers in the cells, so shared parts are computed once. The recurrence is exact for rollout, not for BERT's true influence **[math]**:

$$
\tilde A_\ell=\mathrm{rownorm}\big(\mathrm{Id}+\mathrm{mean}_h A_{\ell,h}\big),\qquad
I_0=\mathrm{Id},\qquad I_\ell(i,j)=\sum_k \tilde A_\ell(i,k)\,I_{\ell-1}(k,j).
$$

**Three scores to compare**, all from a frozen model on a CPU: the best single head, rollout, and masking. Masking hides one earlier mention at a time and measures the change at the pronoun, at the cost of one extra pass per candidate. It is a finite change, not a derivative, and no proof of reference. Its recipe is fixed before the test:

- The pronoun stays visible, and the score is the change in its hidden state, at a layer and with a distance chosen on development documents. Hiding the pronoun and comparing word predictions asks a different question, so it is reported apart and never mixed in.
- All word pieces of the candidate are masked in place, so positions don't move.
- Mentions that are not the referent, matched for length and distance, serve as controls.

High influence is not the same as reference. A verb can influence a pronoun without being what it refers to, so only mentions are scored.

**Links as relations**

```prolog
mention(P, M, Source, Span, Head).             % P: paragraph; Source: sentence(N) or title
link_candidate(P, M, Earlier, Score, From).    % From: head, rollout, masking, rule, model
link_choice(P, M, abstain).                    % always allowed
link_choice(P, M, to(Earlier)) :-
    link_candidate(P, M, Earlier, _, _),
    before(P, Earlier, M),
    \+ known_clash(P, M, Earlier).
```

- **Scores rank and constraints remove.** A score never becomes an exact bit (section 3).
- **`abstain` is not a claim that nothing earlier fits.** Record the reason apart: a first mention, a link outside the paragraph, or no candidate left.
- **A clash needs a known, incompatible fact on both sides.** A number or type guessed by a model is only a hint to the ranking. *They* can be one person, and *the company* can be *they*.
- **Being in the same event is not a clash.** *She hired herself* has one person in two roles.
- **Don't infer gender from a name.** Use it only when the text states it.
- **Keep every allowed link**, each as its own interpretation in 6.1. The candidate list is a guess, so it is never closed, even when all kept links agree. A fact joined through a link carries that link as its source. It may raise a candidate and never establishes *for* or *against* in the exact sense. A contradiction proved without the link still counts.
- **Time is a separate question.** The order of sentences is not the order of events, so a join does not claim one.
- **Bound:** at most *k* earlier candidates per mention, and a cap on interpretations, because links that depend on each other multiply. Reaching a cap is `incomplete`, never a contradiction.

**First test: the mechanism alone, on the CPU, apart from G2.** Use text with human-made coreference labels, split into development and test documents. The head, the kind of score, tie-breaks, *k* and the stopping rule are chosen on development documents only.

| Arm | Question it answers |
|---|---|
| Nearest mention | Floor |
| Rules alone | How far do the constraints and simple matching get? |
| Influence score alone | What does the frozen model know? |
| **Both joined** | The proposal |
| Small trained coreference model, same context | Would an ordinary model do as well? |

- Every arm sees the same mention spans, the same candidates and the same cap. Results on hand-marked mentions and on detected mentions are reported apart.
- **Main measure:** top-1 accuracy, joined minus rules alone, resampled by document, with every eligible mention in the denominator. Joined minus influence alone shows what the constraints add.
- Also report how often a right candidate is in the list before and after the constraints, abstentions, wrong links, pronouns apart, and right links that fall outside the paragraph.
- Lock the smallest gain worth having first.

If the joined arm shows no useful gain, the evidence doesn't justify its extra cost and the rules stay. That would not prove the two equal. If the small trained model is clearly better at a similar cost, use its scores as the source; the constraints stay the same. Attention weights are a convenient signal, not an explanation of what the model used.

Not decided: the labelled text and its licence, and the size of *k*.

## 7. The budget

Do the costly work once per text, store small integers, and keep the per-query work cheap.

| Work | How often | Where |
|---|---|---|
| Embedding and BERT readings | Once per text | CPU or the 6 GB card, offline |
| Parsing | Once per text | CPU, or one GPU pass |
| Cosine shortlist | Per query | GPU or CPU |
| Verdicts for 50 candidates | Per query | 50 rows of integer lookups |

**Storage [math].** A 768-number float32 vector takes 3,072 bytes. Four events with four integer fields and eight words with three readings take at least 160 bytes as int32, about 5%. For a million texts that is 0.16 GB beside 3.1 GB of vectors. It is a lower bound: scores, masks, spans and indexes come on top.

Current tables also limit scale: integers must stay within 2^24, and all ID columns share one domain, so a table keyed by two IDs grows with the square of the largest one. In the probe the 32 × 11 automaton table became N × N. **Separate domains per column** would fix that **[proposed, small compiler change]**.

## 8. What the compiler would gain

| Addition | Used by | Size |
|---|---|---|
| Shared chart for bounded, non-recursive, positive rules, with bit and count cells | Parser first, then the filter | Main piece of work |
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
| **G1** (built) | DCG, lexical table, reviewed fixtures, statuses, translation to indexed clauses | Exact match on all fixtures |
| **G2** | Natural test set, and the filter test with hand labels | The three-way rule in 6.4 |
| **G3** (demonstration built and run on a GPU, see 5.5; ways A, B and D not compared) | Shared chart lowering and the four-way comparison | Exact parity, then the rule in 5.2 |
| **G4** | BERT readings, then parser output, in place of hand labels | Loss against G2 reported source by source |
| **G5** | Verdicts and re-ranking next to the vectors | Same list as the CPU path, with timings |
| **G6** | Learned compatibility | Beats G5 on held-out word families |

G2 and G3 don't depend on each other. **The first implementation PR should be G1 only.** Suggested files: `src/unifyweaver/grammar/bounded_grammar.pl`, `tests/test_bounded_grammar.pl` and a fixtures file.

## 10. Departures from the Notion proposal

| Notion | Here | Why |
|---|---|---|
| Three active patterns | Adds the passive | Otherwise word order alone gives the roles |
| P2: a restricted grammar-to-relation pass | A shared chart that starts with the grammar and keeps a general cell format | The row compiler already takes the grammar; what it lacks is sharing (2.1) |
| Return up to M parse records | G3 returns the parse count and a joint count for the queried event; an exact debug path rebuilds the parses. G1 still lists them all | Fixed size, no cap, and it answers the filter's question directly |
| GPU parity before senses | The CPU filter test runs beside GPU work | It is the cheapest way to learn whether this helps retrieval |
| Exact constraints, then ranking | Bonus first; deletion must be earned | Deleting lowered hit@10 in the WordNet probe |
| Missing readings must not be pruned as false | The same for "for" and "against", enforced by a closed set | So a sense cut-off can't pose as a proof either way |
| Compare against BERT alone | Also unordered readings, word order and a small cross-encoder | Unordered nouns matched the head noun at top 10 |

Kept: CPU reference first, exact spans and determiners, separate parsing and sense steps, held-out word families, honest status, and no claim of general English parsing.

## 11. Open questions

**For John**

1. **Which list should decide G2?** It needs natural text where who did what to whom changes the right answer. News or encyclopedia sentences are my suggestion, because they are public. Your bookmark titles are mostly noun phrases, so they fit later.
2. **Is the passive acceptable as a fourth pattern in G1?** I suggest yes, and G1 is built with it.
3. **Should G2 and G3 run side by side, or one first?** If one, I suggest G2, because it decides how much grammar is worth building.

**Technical**

4. How large may a chart get before two launches win?
5. For roles in way D, is a backward loop enough, or are counts needed at each position?
6. What error limit should allow deletion, and per which class of verdict?
7. How should readings that depend on each other, such as *cool* and *cat* as one idiom, enter the chart? As one lexical unit covering both words is the first idea.

## 12. References

**In this repository:** [WAM Circuit status](../WAM_CIRCUIT_STATUS.md) · [Declarative model status](../DECLARATIVE_MODEL_STATUS.md) · [Predicate bodies on the GPU](PTX_PREDICATE_BODIES.md) · [Collecting answers on the GPU](PTX_PROOF_ENUMERATION_DESIGN_SPACE.md) · [Exp/log circuits](WAM_CIRCUIT_EXP_LOG_PROPOSAL.md) · [Masked-context sense mapping](MASKED_CONTEXT_SENSE_MAPPING.md) · [Grammar as soft context](../../examples/wam_circuit_grammar_register/README.md)

**Checked for this document:**

- Abnar, Zuidema, 2020. [Quantifying attention flow in transformers](https://arxiv.org/abs/2005.00928).
- Biberstein, Li, Devietti, Naik. [Lobster: a GPU-accelerated framework for neurosymbolic programming](https://arxiv.org/abs/2503.21937).
- Canny, Hall, Klein, 2013. [A multi-teraflop constituency parser using GPUs](https://aclanthology.org/D13-1195/).
- Clark, Khandelwal, Levy, Manning, 2019. [What does BERT look at? An analysis of BERT's attention](https://arxiv.org/abs/1906.04341).
- Elhage et al., 2021. [A mathematical framework for transformer circuits](https://transformer-circuits.pub/2021/framework/index.html).
- Goodman, 1999. [Semiring parsing](https://aclanthology.org/J99-4004/).
- Joshi, Levy, Weld, Zettlemoyer, 2019. [BERT for coreference resolution: baselines and analysis](https://arxiv.org/abs/1908.09091).
- [Princeton WordNet Gloss Corpus](https://wordnetcode.princeton.edu/glosstag.shtml).
- Ralev et al., 2026. [Training for compositional sensitivity reduces dense retrieval generalization](https://iclr.cc/virtual/2026/10016058).
- Resnik, 1997. [Selectional preference and sense disambiguation](https://aclanthology.org/W97-0209/).
- Shieber, Schabes, Pereira, 1994. [Principles and implementation of deductive parsing](https://arxiv.org/abs/cmp-lg/9404008).
- Weller, Lawrie, Van Durme, 2023. [NevIR: negation in neural information retrieval](https://arxiv.org/abs/2305.07614).
- Zhang, Baldridge, He, 2019. [PAWS: paraphrase adversaries from word scrambling](https://arxiv.org/abs/1904.01130), a possible later test set.

**Carried over from the Notion page, not re-read:** Pereira and Warren 1980 (definite clause grammars), PropBank, Universal Dependencies v2, Poelman et al. 2022, XPLAINSIM.
