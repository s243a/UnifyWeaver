# Bounded grammar: the CPU reference parser

Step G1 of the [bounded grammar proposal](../../../docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md). It turns a short sentence into who did what to whom, and says plainly when it can't. Plain SWI-Prolog, no BERT and no GPU. It covers a toy grammar and makes no claim about general English.

```bash
swipl -q -g "use_module('src/unifyweaver/grammar/bounded_grammar'), show_parse('The dog was chased by the cat.')" -t halt
swipl -q -g run_tests -t halt tests/test_bounded_grammar.pl
```

| File | Holds |
|---|---|
| `bounded_grammar_rules.pl` | The grammar, written once as DCG rules |
| `bounded_lexicon.pl` | The word table |
| `bounded_grammar.pl` | `parse_sentence/2,3`: splits text, checks it, parses, writes the result |
| `indexed_grammar.pl` | Translates the same rules to clauses over row numbers, for step G3 |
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
| `relative_clause` | The cat that chased the dog went to the store. |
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

## For step G3

`show_indexed_grammar/0` prints the translated clauses. A GPU lowering would need to settle three things:

- **Tables.** `tok(Row, Word)` and `next(Row, Row)` are integer tables already. The class list inside a token would become one table row per word and class, at most 4 each. `end_row/1` marks where a sentence ends.
- **Rules that use no words.** *No determiner* and *no adjectives* are clauses with equal start and end rows.
- **Recursion.** The four patterns have none. Two helpers behind `unsupported` do (`more_adjectives`, `rest`), so those names need unrolling by position or can stay on the CPU.
