# Grammar as soft context: filling in a missing word

A small demo of A7's context gating (#4521, lowered in #4539) with grammar
as the context, following the "normal" word-sense demo
([`wam_circuit_word_senses`](../wam_circuit_word_senses/README.md), #4559).
A made-up sentence has one blank, and the model scores every word in a
small lexicon for it:

    furthermore we _ review the report      ->  will, should, must, can
    lol _ grab lunch with the team          ->  gonna, wanna (casual only)
    lol the game was _                      ->  cool, sick (casual sense: great)

Three ideas, nested:

| Idea | In the demo |
|---|---|
| The parse state is a context | "the" opens a noun phrase, so the rules for "after a determiner" apply. A toy parser turns the words left of the blank into one of 8 states. |
| The grammar is a soft constraint | `fits(State, Class)` is answered by rule rows: soft rules (defaults with learned weights) almost everywhere, and a hard false only where the toy grammar truly forbids a word ("the the", "the old the", "with about"). |
| A register picks the grammar | `formal` is the base grammar; `casual` inherits it and overrides four rules (subject drop, "gonna" after the subject). A classifier reads markers in the text ("lol", "btw", "furthermore", "kindly") and picks the register. |

The register picks the grammar rows, the parse state picks the word's
role ("can" is a noun after "the" and a modal after "we"), and the role
and register pick the sense ("sick" is ill in formal text and great in
casual text; "can" is a container or ability). The register is keyed on
markers in the text itself, never on who the speaker is.

## How it works

- **Rule tables** (`grammar_register.pl`). 8 parse states × 8 word
  classes, one rule row each where the toy grammar decides, as context
  tables for `wam_circuit_contexts` with `casual` inheriting from
  `formal` by rule id. A pair the grammar doesn't decide (a noun right
  after an object noun, a possible compound) is unknown. Only three pairs
  are hard, and they are hard in both registers.
- **Word scorer.** Frozen hashed features (the two words on each side of
  the blank by position, and the bag of the sentence; nothing learned, no
  download) and a linear score per candidate. It stands in for a language
  model.
- **Grammar evidence.** For each candidate, its class in the blank's
  parse state picks a rule row in each register. The staged gate
  (`relaxed_logic.soft_gate`) passes hard evidence as it is and soft
  evidence times a learned weight, one weight per register and rule row,
  so a casual override and the formal rule it replaces keep their own
  weights. Training blends the two registers by the classifier's softmax
  (`relaxed_logic.context_mix`). The fill score is
  `lm(w) + k_for · for(w) − k_against · against(w)`, with `k` learned, and
  a hard false is a Boolean mask (−∞), never a weighted penalty.
- **Loss.** Cross entropy over the 45 candidates, plus a cross entropy on
  the register (the made-up templates are labelled formal or casual).
  `--reg-weight 0` drops the register term; see the results for why it is
  on by default.
- **Inference.** The register logits become integer scores
  (round(8 · logit)) and go through the exact pick (`cir_run_context_infer/4`):
  a register is picked when it leads by θ = 8 (one logit). With a pick,
  the fills use that register's grammar. Without one, they use only the
  rules both registers answer the same way, and a rule they disagree on
  counts as no rule.

## Results

`python3 examples/wam_circuit_grammar_register/fill_demo.py` (CPU, about
10 s; made-up sentences, 120 for training from 20 templates, 60 held out
from 10 other templates). The held-out templates put the blank in new
surroundings, which a hashed word scorer trained on 120 sentences
handles badly, so the word itself is rarely right. The grammar's job is
the class and grammaticality of the fill:

| Held out (60) | Word right | Class right | Grammatical |
|---|---|---|---|
| Word scorer alone | 5.0% | 30.0% | 68.3% |
| + grammar, picked register | 15.0% | **50.0%** | **100%** |
| + grammar, both registers pooled | 13.3% | 30.0% | 80.0% |
| + grammar, the wrong register | 6.7% | 20.0% | 80.0% |
| + grammar, the true register | 16.7% | 50.0% | 100% |

"Class right" means the top fill plays the answer's word class there;
"grammatical" means the sentence's own register doesn't say false (or
both) for it. The register is picked on 58 of 60 held-out sentences and is
right every time, so the picked row matches the true-register row. Over
seeds 0 to 4 the picked grammar's held-out class accuracy is 47% to 57%
against 30% to 42% for the word scorer alone, and grammaticality is 100%
every time.

Pooling both grammars (no register) gives no gain in class over the
word scorer and leaves a fifth of the fills ungrammatical: where the
registers disagree, the pooled answer is both, so a subject-dropped fill
is pushed up and down at once. The wrong
register does worst on class, because it rules out what the sentence
needs.

The exact Prolog circuit agrees with the Python pick and lookup on all
216 held-out (sentence, class) cases.

**The register term.** With the fill loss alone (`--reg-weight 0`), the
register is picked on only 40% of held-out sentences (always rightly).
Only the four casual overrides carry any signal about the register, and
formal sentences carry almost none, since every formal rule also holds in
casual text. The word senses in #4559 trained without labels because
every field's answers differed; here the registers differ in 4 of 64
rows.

Probes (no label; weights formal / casual, top three fills):

| Sentence | Weights | Pick | Top fills | Sense of the top fill |
|---|---|---|---|---|
| lol the game was _ | 0.12 / 0.88 | casual | cool, sick, old | excellent |
| hey they grabbed the _ for lunch | 0.07 / 0.93 | casual | dog, can, meeting | (one sense) |
| furthermore they _ finish the plan | 0.90 / 0.10 | formal | will, can, should | (one sense) |
| furthermore my _ is old | 0.93 / 0.07 | formal | report, meeting, lunch | (one sense) |
| we _ finish the report | 0.70 / 0.30 | none | wrote, read, grabbed | (one sense) |
| furthermore she was _ | 0.76 / 0.24 | formal | this, the, my | (one sense) |

The last two show the toy grammar's limit: it reads only the words left
of the blank. "we _" allows a verb as much as a modal, and "she was _"
allows a determiner, because nothing looks at what follows. A
right-context rule (what can end a sentence, what can come before a base
verb) would be a second rule row for the same conclusion, pooled with
the left one.

Limits: the sentences, lexicon and grammar are made up and small, the
word scorer is a hashed stand-in, θ = 8 is set by hand, and the targets
are drawn from a slot, so several fills are often right (word accuracy
undercounts). On training sentences the grammar costs some class accuracy
(84% against 100% for the word scorer alone): where two classes both fit,
the learned rule weights can prefer one, so the grammar shifts choices
between fills that fit, not only against fills that don't.

## The nested lookup as one exact circuit

`fill_lookup/6` answers "does this word fit the blank, and in which
sense" with chained `index_read`s, each choosing the next one's index:

    class = role_tab[State · W + Word]                the parse state picks the role
    fit   = fit_*[(Reg · S + State) · K + class]      the register picks the grammar row
    sense = sense_tab[(Reg · S + State) · W + Word]   register and role pick the sense

As #4559 found, an out-of-range read returns 0 and raises incomplete, and
0 is a valid register, state, word and class. So every input has its own
guard, the reads use guarded (safe) indices, the class read gets its own
guard too, and every output is masked by the conjunction of the guards.
A guard read at the raw index makes any bad input raise incomplete (A4).
The test checks the circuit against the context tables for every
register, state and word, and checks bad ids in each position.

## Files

- `grammar_register.pl`: lexicon, parser, grammar rows per register,
  senses, JSON dump, exact inference and parse for the Python side, and
  the nested lookup circuit.
- `fill_demo.py`: sentences, frozen features, training, held-out
  evaluation, probes, and the cross-check against the exact circuit.
- `tests/test_wam_circuit_grammar_register.pl`, `tests/test_wam_circuit_grammar_fill.py`:
  the tests, run in CI next to the word-sense suites.
