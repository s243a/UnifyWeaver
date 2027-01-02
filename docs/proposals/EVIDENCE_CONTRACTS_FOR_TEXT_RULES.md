# Evidence contracts for the rules that read text

**Status:** an assessment and a proposed path, asked for by John on Jan 2, 2027. Nothing here changes a rule, a locked test or any default. It builds on [Search microtheories](SEARCH_EVIDENCE_CONTRACTS.md) and [Proof obligations for microtheories](MICROTHEORY_PROOF_DESIGN.md), and leaves the proofs to that work.

## Short answer

1. **The four states fit.** Our rules for amounts, dates, lengths and roles already say *unknown* when they find nothing, so absence isn't their main fault.
2. **Their mistakes come one step earlier, where a sentence becomes evidence.** The date and length rules don't see a "not". Most rules take "may", "if" and "critics wrongly claimed" as plain statements. A proof about combining evidence can't catch that, because the sign is wrong before it arrives.
3. **Two parents are worth sharing, not one:** what the sentence says (grammar) and how quantities compare (numbers). Ownership, roles and time stay separate and use both.
4. **Much of the first parent exists.** [`claims.pl`](../../prototypes/sentence_claims/claims.pl) marks an event as claimed, denied or only mentioned, and keeps readings apart. The rules for amounts, dates and lengths don't use it.

## What today's rules do

[`look.py`](../../prototypes/evidence_controls/look.py) runs the unchanged rules on small made-up sentences, 45 questions in all; [`today.txt`](../../prototypes/evidence_controls/today.txt) is its output. 24 of them break. They were picked to find mistakes, so **this doesn't say how often real text goes wrong.** That isn't measured.

| Sentence | Question | A contract wants | Today | Where |
|---|---|---|---|---|
| The museum did not open in 2015. | opened in 2015? | against | **for** | `times.pl`: `own/4` ties the date to the verb, and nothing looks for "not" |
| He did not serve for ten years. | served more than 5 years? | silent | **for** | `lengths.pl`: `lasted/4`, the same |
| The river may be 400 km long. | longer than 300 km? | silent | **for** | `amounts.pl`: `has/5` has no mark for "may", "if" or "planned" |
| Critics wrongly claimed that Germany occupied France. | was France occupied? | silent | **for** | `noun_rules/rules.pl`: `status/3` looks at the verb and not at who says it |
| The river is 250 km long, but the river is 400 km long. | longer than 300 km? | contradiction | **against** | `amounts.pl`: `answer/7` asks about one word, so the second "river" is another thing |
| The glacier was 5 km long in 1990 and 2 km long in 2020. | longer than 3 km? | depends on the year | **contradiction** | `amounts.pl`: a size has no time |
| The river is 200 km long in the north and 300 km long in the south. | longer than 400 km? | silent | **against** | `amounts.pl`: a stretch counts as the whole |
| The band played in Oslo in 2015. | played there in 2018? | silent | **against** | `times.pl`: `holds/4` takes every event to happen once |
| He served for four years from 1990 to 2000. | more than 5 years? | contradiction | **silent** | `lengths.pl`: `long/6` turns a conflict into unknown, with no flag |
| One book says Germany occupied France, and another says it did not. | did Germany? | depends on the source | **for** | `noun_rules/rules.pl`: `answer/3` stops at the first match |
| The river is long, but the river is not long. | is it long? | contradiction | **for** | `claims.pl`: `settle/5` tries yes before no |
| The bridge is at least 35 cm long. | more than 0.35 m? | silent | **for** | `amounts.pl`: 35 x 0.01 is a little over 0.35 in floating point |

The last one is the clearest case for a proof. "At least K units" gives a false "more than" in 304 of 2,793 made-up cases at the exact edge. The rules of the locked test gave it in 2,662, because they kept no open or closed ends; the newer ones do.

What holds today: no date, no length or another owner gives *unknown*; open and closed bounds are right apart from the rounding; and `amounts.pl` reports a conflict when two rules about the same word disagree.

## Two meanings of "microtheory"

It helps to keep these apart, because they need different contracts.

- **A group of rules** says which rules are switched on: numbers, roles, time. John's five groups and the groups of the rule gates are of this kind.
- **A context** says where a statement holds: this sentence, this speaker, 1990, "if the plan goes ahead". Cyc's microtheories are mostly this kind, and so is the key `(claim, microtheory)` in the evidence core.

Two signs contradict each other only within one context. Most breaks in the table are a lost context and not a missing group of rules.

## Shared parents, and what stays separate

```text
evidence core:    signs, contexts, witnesses                      (the proof work)
  what is said:   mentions, events, claimed / denied / mentioned, who says it, which reading
  quantities:     exact units, open and closed bounds, comparison
      ownership   uses both     whose size is it, and which measure
      time        uses both     dates, lengths, which event they belong to
      roles       uses the first    who did what to whom, can it go both ways
```

| Group in John's list | Proposal | Why |
|---|---|---|
| 5. Grammar and syntax | **Parent.** It gives evidence and decides nothing | "Which verb does this hang on?" is written separately in `times.pl`, `amounts.pl` and the role rules, and lengths borrow it from dates. "Not" is handled in two of the four |
| 2. Numerical inference | **Second parent**, not a sibling | `fits/4` is the same pair of clauses in `amounts.pl` and `lengths.pl`, and `holds/4` in `times.pl` compares periods in much the same way |
| 1. Measurements and ownership | Separate | Its mistakes are about links in a sentence. A proof can't fix them, only labelled text can show them |
| 4. Time | Separate | It needs facts of its own: does this very event happen once, and does it last |
| 3. Roles | Separate | It needs to be told which relations can't go both ways for the same two and the same event |

The five kinds of dataset fit the five groups well as **tests**. The three leaves need labelled text most. The two parents can mostly be checked by contract.

## Contracts that would catch these mistakes

[`controls.pl`](../../prototypes/evidence_controls/controls.pl) has ten small ones, each with a right version and up to four wrong ones. All cases of a small finite table are checked. Every right version passes and every wrong one fails. That is a test and no proof.

| Contract | Wrong Prolog that fails it |
|---|---|
| **Bounds.** For only if every size in the bounds fits, against only if none does | `more(N, b(Lo/_, _), for) :- Lo >= N.` reads "at least" as "more than" |
| **Empty bounds** are refused before anything is compared | going on, so that no size at all speaks for and against everything |
| **Units.** A size against the same size typed in metres, and a little less and more, for "at least" and "at most" | `X is K * 0.3048` in place of `X is K * (3048 rdiv 10000)`, and a rule that is always silent |
| **Dimension.** A mass isn't compared with a length | comparing the bare numbers |
| **Scope.** Signs meet only for the same thing, measure and time, and every rule is heard | leaving out any one of the three, or `answer(A) :- member(R, Rules), says(R, A), !.` |
| **Readings.** If the readings of a sentence differ, the answer is *depends* | pooling the signs of all readings, or taking the first |
| **Mark.** A denied event speaks against its own year, and about other years it says nothing | `when(_, D, Q, for) :- D =:= Q.` |
| **Parts.** For a measure that grows with its parts, such as length along one river, a part can support "longer than" and never refutes it | `part(P, N, against) :- P =< N.`, or doing the same with an average depth |
| **Other way round.** One direction refutes the other only if the relation is stated to be one-way, for the same two and the same event | `against(did(B, A)) :- did(A, B).` |
| **Once.** A date refutes another date only if this very event is stated to happen once | `against(in(E, Q)) :- in(E, D), D =\= Q.` |

The two controls already in [the pilot](../../prototypes/search_evidence_contract) (absence as negation, and a conflict that hides the negative side) aren't repeated.

## Hard inference, soft ranking

| Layer | May do | May not do |
|---|---|---|
| **Hard** | compare exact bounds, apply a stated relation, keep both signs | guess a link, or use a margin without saying so |
| **Convention** | "about 300 km" is 270 to 330, a bare number is 3% either way | pass as hard. A verdict that changes without the margin should be tagged as assumed |
| **Soft** | say how likely a reading is, and how far to trust a rule | turn silence into "against", or flip a hard sign |

- **The gates fit as they are.** [`rule_gates`](../../prototypes/rule_gates/README.md) weigh readings and add nothing where nothing is read. They should weigh *which reading*, never the sign inside one.
- **Silence can still cost a place.** In [the list test](../../prototypes/search_lists/README.md), 26 of 38 worse lists had a wrong sentence with a weak bonus that overtook a right one without any. No contract on a single sentence sees that, because each score was as designed. It has to be measured on lists.

## Conflict or uncertainty?

| State | Example | What a strict filter does |
|---|---|---|
| **Contradiction**: one reading, one context, both signs | The river is 250 km long and 400 km long. | abstains and shows both |
| **Depends on the reading**: each reading is clear, and they differ | He saw the bridge from the tower that was 90 m tall. Which one is 90 m tall? | abstains, and the gates may say which reading is likelier |
| **Depends on the context**: another year or speaker | 5 km in 1990, 2 km in 2020 | asks the question for one context, or answers for each |
| **Silent**: read, and nothing about it | The river crosses three states. | abstains |
| **Not read**: no rule could follow the sentence | | abstains, and is counted apart |

The last two share the outward state *insufficient evidence*. They should keep different reasons, because an error is different from not parsing, and only *not read* can be mended by writing a rule. `depends` in `claims.pl` already is the second state.

## Proposed path

Each step stands alone, and each later one needs its own go-ahead.

1. **Agree on the record.** The key is `(ground claim, context)`, as in the evidence core. The claim is the whole statement that is asked about, such as "the river is longer than 300 km", and not only the river and its length. The context holds the time, the speaker, whether the statement is made, or only mentioned or supposed, and the **reading**, because two readings of a sentence can't both be meant. Saying it and denying it are two signs in one context, so that they can meet. The rule and the source are kept beside the key and are no part of it, so that two rules about one claim can meet.
2. **Exact numbers first.** That is the next planned proof slice: rational units, open and closed ends. This side brings the edge cases in `controls.pl` and `look.py`.
3. **Run beside, change nothing.** A small adapter collects what each rule finds *before* one answer is picked, and adds the marks of `claims.pl`. It can't work from the final yes, no or unknown, because a hidden conflict is already lost there. Run it on sentences that are already used up, and count how many answers would change and which ones were right.
4. **Shared parents in new files.** Only if step 3 shows that it pays: *what is said* and *quantities*, with new versions of the date, length, amount and role rules on top. The files of the locked tests stay as they are.
5. **One fresh test, on filtering.** The question is how many right sentences a strict filter wrongly throws out, and not the order of a list, where no gain has repeated so far.

**If only one thing is done, it should be step 3 with the marks.** "Not", "may" and "if" are the plainest mistakes here, and the rules that see them are written and tested. They have a price: on [real sentences](../../prototypes/sentence_claims/real/README.md) they were careful but missed many answers.

## Who does what

| Proof work | This side |
|---|---|
| The core: signs, contexts, inheritance, cycles, duplicates | Negative controls from sentences that our rules really get wrong |
| Exact units and bounds | Which words give which bound, and which margins are only conventions |
| Hard evidence can't be changed by a soft score | Whether the soft part helps, measured on text |

## Limits

- The sentences are made up, by the same agent that wrote most of the rules. Counts of breaks are no error rate.
- What a contract wants was judged by hand. "Against" for "the museum opened in 2015" and 2018 holds only because a museum is taken to open once.
- A mark is more than a plus or a minus. What somebody denied or planned is a statement about that person, and the word inside isn't a fact about the world. How to treat it is still to be worked out.
- All rules read spaCy's links. If a link is wrong, a contract is kept and the answer is still wrong.
