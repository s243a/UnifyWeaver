# Bounded grammar: the CPU reference parser and its GPU kernel

Steps G1 and G3 of the [bounded grammar proposal](../../../docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md). It turns a short sentence into who did what to whom, and says plainly when it can't. The reference parser is plain SWI-Prolog, with no BERT and no GPU. The same rules also [compile to one GPU kernel](#the-same-grammar-as-a-gpu-kernel-step-g3), held to the reference's exact answers. It covers a toy grammar and makes no claim about general English.

```bash
swipl -q -g "use_module('src/unifyweaver/grammar/bounded_grammar'), show_parse('The dog was chased by the cat.')" -t halt
swipl -q -g run_tests -t halt tests/test_bounded_grammar.pl
swipl -q -g "run_tests([nested_answers,nested_brute_force,cut_counts])" -t halt tests/test_nested_grammar.pl
```

| File | Holds |
|---|---|
| `bounded_grammar_rules.pl` | The grammar, written once as DCG rules |
| `bounded_lexicon.pl` | The word table |
| `bounded_grammar.pl` | `parse_sentence/2,3`: splits text, checks it, parses, writes the result |
| `indexed_grammar.pl` | Translates the same rules to clauses over row numbers |
| `grammar_productions.pl` | Step G3: splits the rules into a finite set of cases |
| `grammar_chart.pl` | Step G3: draws up the kernel's chart from those cases, encodes sentences and decodes answers |
| [`grammar_levels.py`](../targets/wam_circuit_py/grammar_levels.py) | Reads a nested parse [level by level](#reading-a-parse-level-by-level), with a limit on the passes |
| `grammar_facts.pl` | Writes the lookup tables that turn the kernel's numbers into [who did what](#who-did-what-without-a-tree) |
| `grammar_gates.pl`, [`grammar_gates.py`](../targets/wam_circuit_py/grammar_gates.py) | [Rule gates](#how-far-to-trust-a-rule-gates): a weight per reading, added up in a second chart (CPU) |
| [`tests/fixtures/bounded_grammar_fixtures.pl`](../../../tests/fixtures/bounded_grammar_fixtures.pl) | 102 sentences with hand-written answers |
| [`tests/fixtures/role_voice_pairs.pl`](../../../tests/fixtures/role_voice_pairs.pl) | 127 made-up sentence pairs with answers, for a later comparison step. The parser doesn't use them |

## What it reads

| Pattern | Example |
|---|---|
| Transitive | The cat chased the dog. |
| Passive | The dog was chased by the cat. |
| Motion | The cool cat went to the store. |
| Motion with a purpose | The cool cat went to the store to buy some smokes. |

A noun phrase is an optional *the*, *a* or *some*, up to 2 adjectives, and a noun. *a* needs a singular count noun. *some*, or no determiner, needs a plural or a mass noun.

## What it returns

`result(Status, Detail, Counts, Parses)`. The first status that applies wins:

| Status | Detail | Parses |
|---|---|---|
| `malformed` | `input` or `token(I)` | None |
| `incomplete(length)` | `words(Found, 16)` | None |
| `invalid_candidate` | `class(I, Word, Row)`, a bad or repeated row of the word table | None |
| `oov(Word)` | `token(I)` | None |
| `incomplete(cap)` | `classes(I, Word, Found, 4)`: not parsed | None |
| `incomplete(cap)` | `parses(Found, Max)` | The first `Max` |
| `unsupported(Name)` | `none` | Those inside the grammar, if any |
| `no_parse` | `none` | None |
| `complete` | `none` | All |

- **Only `complete` promises the full list.** Even then it means every parse of this grammar, with no left-out construction recognised.
- **`Counts` is `counts(Interpretations, Derivations)`**, or `none` if the sentence was never parsed. In *the dog chased the sheep*, *sheep* is one or many. The output leaves number out, so that is 1 interpretation with 2 derivations. Don't read singular or plural into it: a later rule that needs number has to record it first.
- **Each parse is `parse(h1, Tree, Facts)`**, with facts like these for *the dog was chased by the cat*:

```prolog
entity(h1, x1, dog).    np(h1, x1, span(0, 2), head(1), det(the, definite)).
entity(h1, x2, cat).    np(h1, x2, span(5, 7), head(6), det(the, definite)).
event(h1, e1, chase, asserted).
role(h1, e1, agent, x2).
role(h1, e1, theme, x1).
unit(h1, u1, x1, span(1, 2), token, dog).
unit(h1, u2, e1, span(3, 4), token, chased).
unit(h1, u3, x2, span(6, 7), token, cat).
```

- **IDs follow positions.** `x1` is the leftmost noun phrase, `u1` the leftmost adjective, noun or verb. `h1`, `h2` number the parses: by pattern, then verb position, then standard order of terms.
- **IDs start again in every sentence.** In a table of many sentences, add a key for the sentence and join on the key and `h1` together. `keyed_facts/3` does that. Without the key, the agent of one sentence is read as the agent of another.
- **`entity`, `modifier` and `event` hold the dictionary form** (`smoke`, `gray`), and `unit` holds the word as used (`smokes`, `grey`), its span and the entity or event it belongs to. Spans match, so a `modifier` finds its `unit`. `unit` also has a kind, always `token` for now, so a phrase like *cool cat* can be a unit of its own later.
- **No row says what a word means.** A reading belongs in a table of its own, so it can't replace the word.

## What it refuses

A rule recognises each of these, so the answer is `unsupported(Name)`. If several fit, the first in this list is reported. Never use the parses returned with it as evidence for a "no".

| Name | Example |
|---|---|
| `second_sentence` | The cat chased the dog. The dog chased the cat. |
| `negation` | The cat did not chase the dog. |
| `coordination` | The cat and the dog chased the sheep. |
| `relative_clause` | The cat that chased the dog went to the store. ([An option](#sentences-inside-sentences) reads it) |
| `with_phrase` | The cat saw the dog with the light. |
| `agentless_passive` | The dog was chased. |
| `second_destination` | The cat went to the store to the dog. |
| `second_purpose` | … to buy some smokes to see the dog. |
| `purpose_without_destination` | The cat went to cut wood. |
| `purpose_without_motion` | The cat chased the dog to see the store. |
| `too_many_adjectives` | The cool big old cat chased the dog. |

Anything else made of known words is `no_parse`. Questions, contractions, pronouns and *an* are outside the word table, so they come back as `oov`. Present tense is one or the other: *chases* is unknown, and *cats chase dogs* has known words but no rule.

## Judgment calls to review

The answers were written by hand before the parser, by the agent that also wrote the parser. These are the ones a person should look at:

| Sentence | Answer | Why it could be argued |
|---|---|---|
| The giant saw cut wood. | 2 parses | A giant looked at cut wood, or a huge saw sliced wood. Both are returned, and neither is preferred |
| The cat went to cut wood. | `unsupported`, 1 parse | The parse makes *cut wood* a place. The natural reading is a purpose, which the grammar leaves out |
| The dog chased the sheep. | 1 interpretation, 2 derivations | One sheep or many is not kept apart |
| The giant cut the axes. | 2 parses | Plural of *axe* or of *axis*: two words, so two parses |
| The cat chased the dog . dog | `unsupported(second_sentence)` | It could also be `no_parse` |
| Empty text | `no_parse` | It could also be `malformed` |

## What the tests compare

Whole results, so a missing or an extra row fails.

- **The 102 answers**, status and output.
- **A brute-force parser** in the test file, which shares only the word table. It settles the parses, both counts and the exact status, refused names included, on 42,214 sentences: every one of up to 5 words over two vocabularies of seven words, and 3,000 random ones of up to 16 words.
- **The translated grammar**, which must give the same derivations in the same order on those sentences too.

The brute-force parser was written by the same agent from the same description, so it finds coding mistakes, not a wrong idea of what a sentence means.

## The same grammar as a GPU kernel (step G3)

One launch parses a batch of sentences, one row each. Every answer is held against `parse_sentence/3`, whole. It is a demonstration that Prolog rules can be compiled this way. It makes no claim about search.

> **It runs on a GPU.** On 2026-12-26 a GTX 1660 SUPER gave SWI's whole answer for all 146,702 test sentences ([numbers below](#on-a-gtx-1660-super)). CI has no GPU: there the kernel's instruction list runs on the CPU, by PTX's rules (`ptx_batch_sim.py`).

```bash
python3 -m unittest tests/test_grammar_chart.py -v     # CPU
python3 examples/ptx_rows/gpu_check_grammar.py         # CUDA machine with swipl
```

```python
from wam_circuit_py import grammar_chart as G
chart = G.GrammarChart()                                     # compiles the rules
texts = [G.quoted("The giant saw cut wood.")]
answers = chart.parse_all(G.encode(texts), chart.run_torch("cuda:0"))   # or no 2nd argument: the simulator
print(G.show(texts, answers)[0])                             # result(complete, none, counts(2, 2), [...])
```

**Who does what**

| Part | Where |
|---|---|
| Splitting text and looking up words | `encode`, SWI-Prolog on the host, or `grammar_text.TextEncoder`, PyTorch on any device |
| Status, position, both counts, whether a refused construction fits, and parse number K | The kernel |
| Entities, events and roles of each parse, as columns of numbers | `grammar_facts.FactReader`, or [`NestedFactReader`](#who-did-what-in-nested-sentences), PyTorch on any device |
| Building the Prolog tree and its facts from the numbers, `decode` | SWI-Prolog on the host, for the few sentences where someone wants to see one |

**A row** is `K, length, word 1 .. word 16`. **An answer** is `status, position, trees, derivations, refused`, then `pattern, tag 1 .. tag 16` for parse K. A tag is `4096 × place + row of the word table`, so it says which adjective, noun or verb of the tree a word fills and with which dictionary form.

**How it works**

1. **The rules are split into cases at compile time.** `sentence(passive(...))` shares a number between the noun phrase and *was* or *were*. That becomes a singular case and a plural case. The compiler finds the cases by running the rules over word classes, not words.
2. **Going forward, the chart counts.** It has one number for each phrase and each stretch of words. Each is computed once and shared. There are two charts, one for interpretations and one for derivations, because *the dog chased the sheep* has 1 and 2.
3. **Going back, it picks parse K.** From the whole sentence down to the words, each choice takes the side that K falls in, using the counts already there. K counts along the chart, which need not be G1's order: the decoder puts the parses in that order, and fails if one is missing or comes twice.
4. **All parses** take a second launch, with one row for each further parse. `enumerate` does that on the device, and raises an error rather than give a list cut short.

A parse number outside the range gives `pattern` 0 and zero tags, and the sentence's own answer stands.

**Words are data, rules are code.** A new word changes only the tables (up to 128 words), so it needs no new kernel. A changed rule gives a new kernel, and the tests check that such a change reaches the kernel and SWI alike.

**Size.** In Circuit IR operations: 3,811 for the counts and 5,370 with parse K. The four patterns alone take 1,203 and 2,847; the rest is recognising the refused constructions.

**What it refuses to compile** (`domain_error(chart_grammar, Reason)`): a rule that looks at the word itself or ties two words together, two rules that build the same tree, two trees that the numbers couldn't tell apart, a tree that hides a phrase or a word's position, recursion in the tree (except where the order of the words settles it, as [below](#sentences-inside-sentences)), any test but `agrees/3` and `member`, and any grammar or word table whose counts could pass 2^24, where float32 stops being exact.

**What the tests compare**, whole results each time:

| Sentences | Number |
|---|---|
| G1's fixtures and brute-force sentences | 42,316 |
| Every noun phrase shape, and splices of two sentences | 25,319 |
| Every fourth shape with each word in turn made wrong, using words of one or two classes | 43,107 |
| Words with four classes each, up to 16 parses | 20,000 |
| Words that are singular, plural and mass at once, up to 64 parses and 1,728 derivations | 12,960 |
| Unknown, broken or too many words | 3,000 |

Then odd parse numbers and lengths, junk after the end, and wrong answers and launches, which the checks must notice.

**How good are the tests?** One wrong number planted at random in the kernel is noticed 21 times out of 24. In a one-off run it was 72 of 80. Of the 8 missed, 4 can't change an answer (three double a term that is only compared with 0, one compares two positions that are never equal). Two were noticed by a longer list of sentences. The last two are in the arithmetic of the parse number, and no sentence was found that shows them.

### On a GTX 1660 SUPER

One run of `gpu_check_grammar.py` at `bd88c19b`, 2026-12-26 (driver 591.74, PyTorch 2.13.0, CUDA 13.0). [Its receipt](../../../examples/ptx_rows/results/grammar_gpu_bd88c19b.json) has every number and the full hashes. That file was reconstructed from the receipt printed in the run's log, and its SHA-256 equals the original's on the PC (`304fae20…`). The check itself was changed a little afterwards, and that version has not run on a card. The compiler was too, but it still gives the same PTX, circuit and tables for all 15 word tables and options of the run, for both kernels.

**Answers: all right.** Every sentence in the table above, from launches into buffers full of junk. Also 7,200 edge rows, every parse of 67,533 sentences in two launches, and no wait for the host inside a launch.

**Times.** Medians in ms, for sentences already turned into word numbers. "There and back" is from host array to host array.

| Sentences in one launch | Counts: kernel | Counts: there and back | With parse K: kernel | With parse K: there and back | Every parse: there and back |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.13 | 2.1 | 0.19 | 2.6 | 3.8 |
| 1,024 | 0.21 | 2.2 | 0.36 | 2.3 | 5.0 |
| 16,384 | 1.03 | 3.5 | 1.61 | 4.1 | 7.0 |
| 262,144 | 15.6 | 27.7 | 24.7 | 39.6 | 42.0 |

These are at JIT level 1, which kernels of this size get by themselves. The batches hold the 67,533 brute-force, shape and splice sentences in random order, repeated or cut to size. Only 1% of them have more than one parse. 16,384 sentences that all have several take 9.0 ms for every parse.

| Kernel | JIT level | First load | Kernel, 262,144 sentences | Local memory allocated per thread |
|---|---|---:|---:|---:|
| Counts | 1 | 2.1 s | 15.6 ms | 2,864 bytes |
| Counts | default | 4.2 s | 12.5 ms | 3,328 bytes |
| With parse K | 1 | 4.6 s | 24.7 ms | 3,664 bytes |
| With parse K | default | 12.5 s | 27.6 ms | 5,344 bytes |

- **Registers:** all four use 255 per thread. The local memory is what the driver sets aside for a thread. How much of it is read and written was not measured.
- **Level 1** loads faster both times. For the counts alone the default level then runs 20% faster; with parse K it runs 12% slower.
- **Host memory** stayed under 1.3 GiB. That is only an upper limit, since the reading took in the parent process's peak. The script now reads the process's own.

**No text-to-tree end-to-end speedup has been demonstrated on the GPU.** [Text in and trees out](#text-in-and-trees-out) says where the time goes.

### The same kernel on a CPU

**Compiled as C, the kernel on 8 CPU threads reaches nearly the throughput of the GPU in the same PC (93 to 95% at 262,144 sentences). From rows to answers the GPU is ahead by 1.4 to 1.5 times.** `c_rows.py` prints the kernel's instruction list as C, with several sentences in each register. It gives the simulator's outputs and statuses, bit for bit, on 75,574 rows: the 67,533 sentences of the batches above, their further parses, and rows with odd parse numbers, lengths and tails. It is for these grammar kernels only, and refuses instructions, constants or table reads that it can't show to be exact.

One run of `examples/ptx_rows/grammar_cpu_vs_gpu.py` at `a0f06ec3`, 2026-12-27, on an i7-10700KF (AVX2, 8 sentences to a register) and the GTX 1660 SUPER beside it ([all numbers](../../../examples/ptx_rows/results/grammar_cpu_vs_gpu_pc_a0f06ec3.json)). It checked every answer on both before it timed anything. Medians of 7 in ms, for 262,144 sentences:

| Kernel | Step | CPU, 1 thread | CPU, 8 threads | GPU |
|---|---|---:|---:|---:|
| Counts | Kernel alone, on prepared numbers | 101 | 19.7 | 18.3 |
| Counts | From rows to answers, on the host | 132 | 53 | 36 |
| Counts | From text to answers, on the host | | 339 | 78 |
| With parse K | Kernel alone, on prepared numbers | 161 | 33.7 | 32.1 |
| With parse K | From rows to answers, on the host | 207 | 75 | 54 |
| With parse K | From text to answers, on the host | | 351 | 93 |

- **Rows to answers** includes packing and unpacking on the CPU, which run on one thread, and both transfers on the GPU. No Prolog tree is built in any of these.
- **Text to answers** is where the GPU leads most, about 4 times. Nearly all of the CPU's time there is the text step, the same PyTorch code on 4 threads. It was not tuned for a CPU, so this says little about what a CPU could do.
- **Small batches were faster on this PC's CPU.** From rows to answers, one CPU thread is faster than the GPU up to 1,024 sentences (0.9 against 2.6 ms with parse K). At 16,384, 8 threads and the GPU are level (4.6 and 4.9 ms).
- **The GPU's own times moved.** Its kernel with parse K took 24.7 to 32.5 ms in the seven rounds, and 24.7 ms in the earlier run above.
- **On another CPU:** four cores of a cloud Xeon at 2.1 GHz with AVX-512 took 27 ms for the kernel with parse K and 89 ms from rows to answers ([numbers](../../../examples/ptx_rows/results/grammar_cpu_cloud_2026-12-27.json)).

### Text in and trees out

For the 67,533 sentences, CPU seconds on one core:

| Step | Cloud, before | Cloud, now | The PC, now |
|---|---:|---:|---:|
| `parse_sentence/3`, from text to whole results | 10.8 | 9.0 | 8.3 |
| `encode`, from text to word numbers | 4.4 | 1.7 | 1.6 |
| `decode`, from the kernel's numbers to whole results | 7.5 | 2.8 | 4.4 |

The first column is a separate run of the old code on the same kind of cloud core. The other two are from the two result files above.

- **What was slow:** `read_input/2` split each text twice and then checked its own tokens in quadratic time, and `decode` worked out the same places in the tree again for every phrase of every tree. The first of these slowed `parse_sentence/3` too.
- **Text can now go to the GPU.** `grammar_text.TextEncoder` takes the batch as one array of bytes and splits, lower-cases and looks up all of it in a fixed number of PyTorch steps. It gives `encode`'s rows on all of these sentences and on thousands of odd texts. A text that isn't ASCII still goes through Prolog. On the PC, 262,144 sentences take 61 ms on the GPU and 319 ms on the CPU, with the joining of the texts and the upload included. The card gave the same rows and answers, a few texts beyond ASCII among them.
- **Trees are still slow.** `encode` and `decode` now add up to less than SWI's parse on this mix, but only because most of it needs no tree, and no run from text to trees has been timed as a whole. Of these sentences 2,894 (4%) have at least one tree: 2,763 are `complete`, and 131 are `unsupported` because a refused construction fits them too. For the complete ones, `decode` takes about 0.4 to 0.5 ms each, against 0.25 ms for `parse_sentence/3` from the text, on a cloud core. So the kernel pays off when its numbers are the answer, or when only a few trees are wanted. The tags already hold the whole tree, so [the facts can be read without building it](#who-did-what-without-a-tree).

```python
from wam_circuit_py.grammar_text import TextEncoder
rows = TextEncoder(chart.export, device="cuda:0")(["The giant saw cut wood."])
numbers, bad, status = chart.op(rows)                        # text to numbers, all on the card
```

### Who did what, without a tree

`grammar_facts.FactReader` gives the entities, events and roles of every parse as columns of numbers, on the device where the kernel's answers are. A tag already says a word's place in the tree and its dictionary form, so this is one lookup per word and builds no tree.

```python
from wam_circuit_py.grammar_facts import FactReader
reader = FactReader(chart.export, device="cuda:0")
answers, facts = reader.every_parse(chart, rows)             # one row of facts per parse
agent = facts.role_entity(reader.roles.index("agent"))       # [parse, event]
giant_cut = (agent == reader.lemma("giant")) & (facts.event == reader.lemma("cut"))
facts.sentence[giant_cut.any(1)]                             # empty for "The giant saw cut wood."
```

- **One row is one parse, and parses are never added up.** In *the giant saw cut wood*, *giant* is an agent in one parse and *cut* an event in the other. No row has both, so the question above finds nothing. `sentence` and `k` name the parse. `k` is the kernel's number for it, not G1's `h1`, `h2`.
- **What a row can't say is kept beside it:** the sentence's `status` and its number of `trees`, and for each event whether it is asserted or only intended. Only a `complete` sentence shows all its parses. Never read an `unsupported` one, or a missing row, as "it didn't happen".
- **It has all of G1's facts:** entities with their spans and determiners, modifiers, events, roles, purposes and units. `reader.terms(facts)` writes them out for people.
- **No role is written by hand.** `grammar_facts.pl` builds one tree of every shape that the rules allow, asks `bounded_grammar.pl` for its facts, and reads the tables off those. Then it repeats the lookup on every shape and must get every fact back, or it refuses the grammar. A changed rule changes the tables.

**What the tests compare:** all the facts of all 12,787 parses of the test sentences above. For each K the reference rebuilds tree K and takes G1's facts for it. Separately, a sentence's parses taken together, in any order, must have the facts that `parse_sentence/3` gives. G1 numbers its parses in its own order, so K itself is not compared with it. Any one of 200-odd changes to the tables is noticed.

**Times**, from Python strings to the columns of every parse in host memory. One run of `grammar_cpu_vs_gpu.py` at `d70b279c`, 2026-12-27, on the i7-10700KF and GTX 1660 SUPER of the tables above ([numbers](../../../examples/ptx_rows/results/grammar_facts_pc_d70b279c.json)). It first checked all facts of 18,518 parses against G1's, and that both devices give the same columns. Medians of 7 in ms:

| Sentences | Usual mix, CPU | Usual mix, GPU | Every sentence parses, CPU | Every sentence parses, GPU |
|---:|---:|---:|---:|---:|
| 1 | 2.3 | 8.7 | 2.1 | 9.9 |
| 1,024 | 5.0 | 11.4 | 9.1 | 12.8 |
| 16,384 | 25 | 16 | 76 | 25 |
| 262,144 | 456 | 85 | 1,028 | 170 |

In the usual mix 4% of the sentences have a parse. In the other batch every one does, 2 on average.

- **What is timed:** splitting the text, the kernel, a second launch for the further parses, the lookups, and copying the columns to host memory. Setting up and writing Prolog terms are left out.
- **The lookups are a small part on the card:** 9 ms for 262,144 answers that are already there (K = 0 only), against about 146 ms on the CPU.
- **The CPU's times moved a lot in this run.** The 1,028 ms is the median of rounds from 983 to 1,830, and the GPU's 170 of rounds from 145 to 198. The CPU uses 8 threads for the kernel and 4 for the PyTorch steps, which were not tuned for it. Four cores of a cloud Xeon took 824 ms ([numbers](../../../examples/ptx_rows/results/grammar_facts_cloud_2026-12-27.json)).
- **SWI-Prolog, for scale:** on the same PC `parse_sentence/3` takes 0.42 ms of one core for each of the 9,440 sentences in that batch. At that rate 262,144 would take 111 s. That is worked out, not measured, on one core, and its output is trees and terms, not columns. So it isn't a measured speedup for the same output. The larger batches repeat the 9,440.
- **For a single sentence Prolog is the fastest:** 0.4 ms, against 2 on the CPU and 10 on the GPU.
- **This is text to facts, not text to trees.** The columns hold the same information as G1's facts, but nothing here writes Prolog terms.

### Smaller parsers, with rules left out

`without(Names)` leaves rules out, for the Prolog parser and the kernel alike. The reduced grammar is made from the same source, so there is no second copy to keep in step.

```prolog
?- parse_sentence("The dog was chased by the cat.", [without([passive])], R).
R = result(no_parse, none, counts(0, 0), []).
```

```python
small = G.GrammarChart(options="[without([passive, coordination])]")
```

A name is a sentence pattern (`transitive`, `passive`, `motion`, `motion_purpose`), one of the constructions under [What it refuses](#what-it-refuses), or `refusals` for all of those. At least one pattern has to stay. An unknown name is an error.

**`complete` then means complete for the smaller grammar.** Its patterns and refusals are also numbered anew, so the kernel's numbers mustn't be read with another grammar's names. The export says which grammar it is: `small.grammar` holds the names left out, the name of each remaining clause and the hash of the rules (None for the full grammar). `small.show`, `small.compare` and `FactReader(small.export)` read with that grammar, and refuse options or tables of another. The plain functions `G.show`, `G.compare` and `facts_of` check it only if they get `export=`; without it, giving the right options is up to the caller. A search has to look at `reader.grammar` before it relies on a `complete`.

**What goes wrong without a rule.** `examples/ptx_rows/grammar_rule_report.py` compiles each smaller kernel and compares its answers with the full one's. These are 86,583 made-up sentences, of which 8,980 have a complete answer ([all numbers, with examples](../../../examples/ptx_rows/results/grammar_rules_2026-12-27.json)). The counts show which *kinds* of sentence need a rule, not how often real text would. Sizes are Circuit IR operations.

| Left out | Counts kernel | With parse K | Answer lost, and the status says so | Newly `complete`, with no sign of the refusal |
|---|---:|---:|---:|---:|
| `transitive` | -7% | -7% | 2,524 | 0 |
| `passive` | -13% | -15% | 912 | 0 |
| `motion` | -2% | -2% | 1,668 | 188 |
| `motion_purpose` | -10% | -21% | 3,876 | 0 |
| `coordination` | -18% | -13% | 0 | 0 |
| `too_many_adjectives` | -29% | -21% | 0 | 6 |
| `second_destination` | -0.5% | -0.4% | 0 | 188 |
| `purpose_without_destination` | -0.3% | -0.2% | 0 | 130 |
| Each of the other 7 refusals | -4% or less | -3% or less | 0 | 0 |
| Those 7 and `coordination` | -34% | -24% | 0 | 0 |
| `refusals`, all 11 | -68% | -49% | 0 | 324 |

- **Leaving out a pattern mostly fails in the open.** Its sentences come back as `no_parse` or `unsupported`.
- **Leaving out a refusal can fail silently.** *The cat went to cut wood* is then `complete`, with *cut wood* as a place. That breaks the full grammar's promise of what `complete` means. Nobody judged whether each of the 324 parses is a wrong reading.
- **Rules lean on each other.** `second_destination` is written as a `motion` sentence with more after it, so it stops working when `motion` goes. That is where that row's 188 come from. `second_purpose` needs `motion_purpose` in the same way, and several others need some pattern to be there.
- **Eight refusals caused no lost and no newly complete answer on these sentences**, together either. They did change the reason given, from the refusal's name to `no_parse`. That is a finding about this workload and this word table, not a proof.
- **Every change is counted once.** The report has four more columns: a reading missing from a sentence that both answer, a cut list that the smaller grammar calls complete (both 0 here), a changed reason, and a change in the counts alone.

The tests hold 18 smaller grammars against SWI-Prolog with the same rules left out, whole results and facts. Smaller here means fewer operations. Load time, speed and memory of the smaller kernels on a card have not been measured. `--gpu` is there to do that, and has not run on a card yet.

### How far to trust a rule: gates

Leaving a rule out is one thing. How much to rely on a rule that is there is another, and that is a gate: a number from 0 to 1 for each rule, which training can move. A reading weighs the product of the gates of the rules it uses, once per use. This is John's idea. What is built is a reference on the CPU, checked with made-up gates only. **Nothing here shows that gates help.** That needs judged sentences of this grammar, and there are none yet.

```python
from wam_circuit_py.grammar_gates import GateGrammar, RuleGates, WeightedChart

grammar = GateGrammar("[nested(true)]")
gates = RuleGates(grammar, start={"transitive": 0.95, "passive": 0.7}, fixed_from=0.9)
words = grammar.encode(["The dog went to the cat that went to the store to buy milk."])
log_mass = WeightedChart(grammar)(words, gates())       # log of the summed weight of all readings
```

Nine rules have a gate: the four sentence patterns and the five kinds of relative clause. `start` says how firm a rule is. At `fixed_from` or above it stays at 1 and isn't trained; otherwise training starts from that value, or from 0.5.

**What goes into a gate.** In log-odds it is a sum, so each part can push it up or down:

| Part | Depends on | Today |
|---|---|---|
| The rule's own importance | The rule | Learned number |
| Its groups (microtheories) | The groups it is in, and the clauses around the place where it is used: main, relative, purpose | Groups and what they imply set by hand, in `gated_rule/2` and `group_implies/3`; numbers learned |
| Logical types | Which kind of thing (animate, place, thing, substance, other) fills which role | Types set by hand in `logical_type/2`, numbers learned |
| A link from a language model | The sentence's embedding, mapped to a few directions in the space of rules | Map fitted by `fit_link`, strength learned from 0 |

- **Inheritance is implication** (also John's). `group_implies/3` says that what is in one group is in another too, and inherits its importance. Today `passive_voice` implies `acts_on`, and `intention` implies `travel`.
  - **Hard**, stated in Prolog: it always holds, and training can't move it. It holds for scope as well: with `acts_on` switched off, `passive_voice` is off. `grammar.scope([["acts_on"]])` works that out.
  - **Soft**: it holds to a degree, which is a gate of its own. It starts from the number in Prolog. With `RuleGates(..., learn_implications=True)` it is trained, and can differ by the clauses around the rule. It says nothing about scope, however close to 1 it comes, and it isn't the probability that the implication is true.
  - Degrees multiply along a chain. If two chains reach one group, the stronger one counts, so nothing is inherited twice. Cycles are refused.
  - A rule's shares of its groups add up to 1. So a new parent also takes some of the share of the groups that were there.
  - The option `implies([implies(travel, event, hard), implies(intention, travel, soft(0.8))])` adds links or replaces them; `none` takes one out.
- **A group needs something to depend on.** If it only added one number, that number could move into its rules and nothing would change. A test shows it. The degree of a soft implication is mixed up with the parent's number in the same way. So single numbers can't be read as "how important this group is". `penalty` picks small ones, which doesn't make them the true ones. That is why degrees stay fixed unless asked: learned ones are a comparison to run.
- **The link uses John's basis.** Write down which rules are valid for which sentence, and take the top singular vectors of that table (`rule_basis`). `fit_link` learns to foresee, from the embedding alone, where a sentence lies along them. Only a made-up embedding has been tried. Basis and link belong to the training sentences alone, and `valid_rules` refuses a sentence without a full list of readings.
- **Out of scope isn't the same as little trusted.** A rule that doesn't apply is switched off, with `without(...)` or the `scope` argument, and no importance brings it back.
- **The status stays exact.** It comes from the parser and never from the weights. If a complete sentence has no reading with any weight left, `verdict` says `abstain` and not `no_parse`.
- **The weight is over trees.** Two derivations of one tree count once, as in the counts of the kernel. With all gates at 1 the sum is the number of trees.

**What the gates could decide here.** Of 1,500 made-up sentences, 1,256 have a complete answer and 320 of those have several readings. In 314 of them a noun is ambiguous (*axes* is the plural of *axe* and *axis*), which only the logical types can weigh. With *axes* replaced by *giants*, 10 are left. In 9 of them the question is who went to buy something, the one in the main clause or the one in the relative clause, and there the rules differ. The kind of clause never told two readings apart. So on this grammar there is little to choose, and the useful question is whether to trust a sentence's only reading. **These gates don't answer that yet.** The share of an only reading is 1 whatever its gates are, and the summed weight is no confidence either: it grows with the number of readings and shrinks with the number of rules in one. That takes a part of its own, trained on labels that include "none of these".

`tests/test_grammar_gates.py` holds the chart against SWI-Prolog's own list of readings for 152 sentences, with each gate worked out by hand from the formula, and every chain of implications walked. It also checks the gradients against small steps and against expected uses, rules out of scope, and weights far too small for a float. Bad numbers, batches that don't match and cut lists of readings have to be refused. And it lets gates that start level learn the shares that made-up gates give. The GPU kernel has no gates yet.

### Sentences inside sentences

`nested(true)` lets a noun phrase have a relative clause, and that clause a noun phrase with a clause of its own, as deep as the 16 words allow. It is off unless you ask for it. Without it, every answer and the kernel itself are what they were, byte for byte.

```prolog
?- parse_sentence("The cat that chased the dog that saw the light went to the store.", [nested(true)], R).
```

| Clause | Example |
|---|---|
| The noun does it | the cat **that chased the dog** |
| It is done to the noun | the cat **that the dog chased** |
| Motion | the cat **that went to the store** |
| Motion with a purpose | the cat **that went to the store to buy some milk** |
| Passive | the dog **that was chased by the cat** |

A clause about the place, such as *the store that the cat went to*, isn't in the grammar and comes back as `no_parse`. So does a clause with *who* or *which*, as `oov`.

**What a clause says is not reported as an event of its own.** Its event has the mode `described`: *the cat that chased the dog went to the store* reports that a cat went, and says which cat. `clause(h1, x1, e2)` ties the noun to that event. Don't count a `described` event as one that the sentence asserts. Its purpose stays `intended`, as in a plain sentence.

**Where a clause ends can be open.** In *the dog went to the cat that went to the store to buy milk*, either the dog or the cat means to buy the milk. Both readings come back, each as its own parse.

**One launch counts every depth.** An inner phrase covers fewer words than the phrase around it, so the chart, filled from short stretches to long ones, has counted it already. No loop over depth is needed, and no sentence of up to 16 words is cut short because of its depth. At most 4 clauses fit inside each other.

| Kernel | Plain | With `nested(true)` |
|---|---:|---:|
| Counts, Circuit IR operations | 3,811 | 8,966 |
| With parse K | 5,370 | 25,896 |

Counting grows 2.4 times, but following parse K down through every possible depth in straight-line code grows 4.8 times. **That kernel is for checking.** It gives right answers on a card too, but takes 108 s to load there ([the run](#nested-sentences-on-a-gtx-1660-super)). [Reading level by level](#reading-a-parse-level-by-level) needs less than two thirds of its operations, in two kernels.

**Counts at or above 2^20 are lower bounds.** The compiler can't show that nested counts stay below 2^24, though no sentence comes near. So where a sum could pass 2^24, each of its terms is cut at 2^20. A smaller count is exact, and any other means "at least that many". That many trees are always `incomplete(cap)`, since `max_parses` has to be 4,096 or less here, and `max_rank` 1,024 or less. For the derivations the status says nothing: a `complete` sentence can have a lower bound there. A word table or grammar that could still pass 2^24 is refused.

**Which rules may hold themselves.** All nested phrases use the same numbers for their places in the tree, so the order of the words has to say which phrase is which. The compiler accepts such a rule only if someone reading one place at a time always knows which rule comes next and where each part ends (the LL(1) condition, on places). Relative clauses pass, and so does a list of adjectives of any length. `np(pair(A, B)) --> np(A), np(B)` is refused, because *a b c* would look the same with either pair inside. So is a second kind of phrase that holds itself, or a second way into the same kind. The check is strict and also refuses some harmless rules.

**What the tests compare:**

- The Prolog parser with 21 hand-written answers, and with a second parser on 22,530 sentences: every one of up to 6 words over five words, and 3,000 random ones with up to 4 clauses inside each other. The second parser shares the word table and the lists of patterns with the tests of G1. It doesn't share code with the rules. Both were written by the same agent.
- The kernel with `parse_sentence/3`, whole results with every tree and fact, on about 12,500 sentences with *that*, 2,000 with odder words and 6,000 plain ones.
- The cut counts and what parse number K does with them, on made-up numbers around 2^20: no real sentence gets there.

### Reading a parse level by level

`grammar_levels.LevelReader` reads parse K in passes, with a limit if you give one. A parse that isn't fully read by then is marked unfinished and can go on later.

```python
from wam_circuit_py.grammar_levels import LevelReader
reader = LevelReader(device="cuda:0")                        # compiles two kernels
reading = reader.start(rows, passes=2)                       # rows as before: K, length, words
reading.unfinished()                                         # one bool per row
reader.go_on(reading)                                        # the rest, from where it stopped
```

- **The first pass** counts the parses of the whole sentence and opens the outermost level: which pattern, and which stretches of words are its noun phrases. **Each further pass** opens all phrases that the one before found. The deepest sentence of 16 words takes 6 passes.
- **A phrase is a row of its own.** Its words have the same parses, in the same order, as they have inside the sentence. So the second kernel is a chart of one phrase, and it gets parse number, length, words and the kind of phrase. The kind says which parses count: before *was*, only the singular ones do.
- **The limit cuts the reading, not the counting.** After one pass, status, both counts and the pattern are the same as from the one-launch kernel (so a count at or above 2^20 is a lower bound here too). Whether the parse is read to the end is a separate answer, `unfinished()`, and `reading.phrases` lists each phrase that is still closed, with all that is needed to open it. A missing word in such a row means "not read yet". `reader.show` and `reader.compare` raise an error on one.
- **A reading belongs to its rules, word table and limits.** Their hash goes with it, and a reader made from anything else refuses to go on with it, before it writes a number. The two kernels are held to the same hash.
- **Each pass waits for the host,** to look at the checks and to learn how many phrases come next.

| Kernel | Circuit IR operations | Lines of PTX |
|---|---:|---:|
| All depths in one launch | 25,896 | 183,113 |
| First pass | 10,453 | 59,268 |
| Each further pass | 4,567 | 29,565 |

**Smaller, not faster on a CPU.** Compiled as C on one thread of a cloud CPU, 26,560 parses of the random test sentences take 77 ms level by level and 47 ms in one launch. On a card both give the right answers ([the run](#nested-sentences-on-a-gtx-1660-super)); which is faster there was not measured.

**What the tests compare:** every parse of about 2,500 sentences, and of 2,500 more with odder words, with the one-launch kernel, number for number, and with SWI. Also every limit from 1 to 6 passes: which words are missing, that all others are right, and that going on ends at the same numbers, also with the closed phrases in another order.

### Who did what in nested sentences

`NestedFactReader` turns a finished reading into the same columns as `FactReader`, one row per parse, and builds no tree.

```python
from wam_circuit_py.grammar_facts import NestedFactReader
reader = NestedFactReader(LevelReader(device="cuda:0"))
first, facts = reader.every_parse(rows)                      # rows with K = 0
a_cat = facts.role_entity(reader.roles.index("agent")) == reader.lemma("cat")
chased = facts.event == reader.lemma("chase")
facts.sentence[(a_cat & chased & reader.asserted(facts)).any(1)]    # "The cat chased the dog that saw the light."
                                                             # not "The cat that chased the dog went to the store."
```

- **Use `reader.asserted(facts)` before you count an event.** What a relative clause says is `described`, not `asserted`, and a purpose is `intended`. All of them are in the columns, for a search that wants them: `event_mode` holds the mode, and one more column, `describes`, says which entity a clause tells apart. As before, `status` says whether the parses are all there are, and two parses of a sentence are alternatives.
- **The tables describe one level.** A nested tree has no end of places, so there can't be a table of all of them. For the sentence and for each kind of phrase, the tables say what its own words are and how its events reach its own entity and the phrases right inside it. The looped reader lists the phrases it opened, and so which stands in which. All levels are then joined at once, not one after the other.
- **No role is written by hand here either.** `grammar_facts.pl` reads the tables off `bounded_grammar.pl`'s answers for 3,343 made-up trees: every form of a phrase one level down, and every kind of clause inside every other, three deep. The same lookup must then give back every fact of all of them, or the grammar is refused. For deeper sentences, and for rules of your own where a rarer mix of forms might behave differently, that is evidence and not a proof.
- **An unfinished reading is refused.** A phrase that nobody has opened would look like a role that nobody fills. A reading whose phrases don't lie inside each other, or don't have the words that the tables expect, is refused too.
- **Tables that you pass in yourself are trusted.** Their hash says which rules, words and limits they are for, not that nobody edited them.
- **The width is fixed:** 6 entities and 5 events, the most that 16 words can hold. The reader works that out from the tables.
- **Each phrase has to be about one entity.** A grammar where some other kind of phrase holds itself, such as a list of adjectives without a limit, has no such tables and is refused.

On one thread of a cloud CPU, the columns of 20,140 parses take about 0.1 s once the reading is there, and the reading takes 0.2 s with the kernels compiled as C. `decode` needs about 0.6 ms for each parse, so about 11 s for as many. On a card the columns are right too ([the run](#nested-sentences-on-a-gtx-1660-super)).

**What the tests compare:** every fact of about 4,100 parses of nested sentences, 900 of plain ones and 700 with odder words, for each K, with the facts that `bounded_grammar.pl` writes for that tree. Any one of 165 changes to the tables is noticed.

**The GPU check** is `examples/ptx_rows/gpu_check_nested_grammar.py`. It compares every parse and every fact of 18,531 sentences with SWI and with the kernels compiled as C, stops each reading after every number of passes and goes on, tries the sizes at which a launch could lose a row, and then takes the times beside the CPU's. Without `--full` it is a small first run. All of it runs in a process with a time limit, and the receipt is kept after every step, so a stop is `INCOMPLETE` and never a wrong answer. The kernel for all depths comes last, with a limit of its own, since its compile may take too long.

**Its first run found a mistake.** On a GTX 1660 SUPER on 2026-12-31, at `87e44890`, the counts of 947 sentences and 6,800 odd rows were right, and the first reading of the parses was not ([receipt](../../../examples/ptx_rows/results/grammar_nested_pc_87e44890_failed.json)). In the kernel for the first pass five outputs are the same constant 0, and `emit_row_ptx` stored only the last of them. The other four columns kept what was in the memory before. No simulator showed it, because they run the instruction list and look an output up by its name.

- **The fix:** every column is stored, and `emit_row_ptx` refuses a kernel with an output that it never stores.
- **Who was affected:** a kernel with two outputs on one wire. That is both kernels that read one level, and those of three grammars in the tests. The kernels with GPU results on this page had none, and their PTX is unchanged.
- **So that a CPU sees it:** `ptx_text.py` runs the printed PTX itself, line by line as C, into buffers full of junk. `--cpu` now uses it in the card's place, and with the old printing it fails at the same step as the card did.

#### Nested sentences on a GTX 1660 SUPER

One small and one full run of that check at `34bd4de8`, 2026-12-31 (driver 591.74, PyTorch 2.13.0, CUDA 13.0), with an i7-10700KF beside the card. The receipts of [the small run](../../../examples/ptx_rows/results/grammar_nested_pc_34bd4de8_small.json) and [the full run](../../../examples/ptx_rows/results/grammar_nested_pc_34bd4de8_full.json) have every number and hash.

**Answers: all right.** All 18,531 sentences, 12,531 of them nested, with 4,451 parses and every fact of each. Also 20,400 odd rows, every limit from 1 to 6 passes, and launches at the sizes where a row could get lost. The kernel for all depths gives the same numbers in one launch.

**Times.** Medians of 7 in ms. The CPU has 8 threads for the kernels and PyTorch uses 4. The batches repeat 12,531 sentences, of which 3,464 (28%) have a parse, 4,105 parses in all.

| Sentences | Parses | Every parse: CPU, all threads | Every parse: GPU | Text to facts: CPU, 1 thread | Text to facts: CPU, all threads | Text to facts: GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 4.4 | 20.7 | 5.7 | 6.6 | 31.1 |
| 1,024 | 331 | 12.3 | 36.1 | 14.8 | 17.6 | 48.6 |
| 16,384 | 5,388 | 36.6 | 76.6 | 124.9 | 63.3 | 101.3 |
| 262,144 | 85,892 | 495.6 | 273.9 | 2,391.0 | 1,069.0 | 228.6 |

- **The GPU's medians were lower only at the largest size tested,** 262,144 sentences. At the three smaller sizes the CPU's were. Where that turns was not measured.
- **The GPU's times spread widely.** Text to facts took from 219 to 503 ms at 262,144 sentences, and from 48 to 105 ms at 16,384. At 262,144 its median is even below that of a part of the same work, facts from rows, at 323 ms. Each step was timed by itself, so they don't add up to a breakdown. The cause was not measured, so take the ratios as rough.
- **The counting kernel alone is no faster on the card:** 50.5 ms for 262,144 sentences, and 42.7 ms on 8 CPU threads.
- **Loading** takes 5.2, 7.3 and 5.0 s for the kernels for counts, the first pass and each further pass. The one for all depths takes 108 s, and then 175 ms for 262,144 parses. The launches of the other two were not timed by themselves.

The indexed clauses (`show_indexed_grammar/0`) are the other route, through the general row compiler. That compiler unrolls every call where it stands, so phrases would not be shared.
