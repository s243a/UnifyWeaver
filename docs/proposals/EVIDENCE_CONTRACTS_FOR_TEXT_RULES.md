# Evidence contracts for the rules that read text

**Status:** an assessment and a proposed path, asked for by John on Jan 2, 2027. Nothing here changes a rule, a locked test or any default. It builds on [Search microtheories](SEARCH_EVIDENCE_CONTRACTS.md) and [Proof obligations for microtheories](MICROTHEORY_PROOF_DESIGN.md), and leaves the proofs to that work.

## Short answer

1. **The four states fit.** Our rules for amounts, dates, lengths and roles already say *unknown* when they find nothing, so absence isn't their main fault.
2. **Their mistakes come one step earlier, where a sentence becomes evidence.** The date and length rules don't see a "not" by themselves (in their tests, the code that picks the questions left those verbs out). Most rules take "may", "if" and "critics wrongly claimed" as plain statements. A proof about combining evidence can't catch that, because the sign is wrong before it arrives.
3. **Two parents are worth sharing, not one:** what the sentence says (grammar) and how quantities compare (numbers). Ownership, roles and time stay separate and use both.
4. **Much of the first parent exists.** [`claims.pl`](../../prototypes/sentence_claims/claims.pl) marks an event as claimed, denied or only mentioned, and keeps readings apart. The rules for amounts, dates and lengths don't use it.
5. **Step 3 has been run, and one set of marks for all rules isn't worth it.** On used sentences the marks sort answers about *who did what* a little, and would mostly throw out right answers about dates and lengths. In 102 questions with opposite signs, one reader found no real contradiction: [what the run shows](#step-3-run-beside-todays-rules).

## What today's rules do

[`look.py`](../../prototypes/evidence_controls/look.py) runs the unchanged rules on small made-up sentences, 45 questions in all; [`today.txt`](../../prototypes/evidence_controls/today.txt) is its output. 24 of them break. They were picked to find mistakes, so **this doesn't say how often real text goes wrong.** That isn't measured.

| Sentence | Question | A contract wants | Today | Where |
|---|---|---|---|---|
| The museum did not open in 2015. | opened in 2015? | against | **for** | `times.pl`: `own/4` ties the date to the verb, and nothing looks for "not". The test never asked this: `date_filter/statements.py` leaves out a verb with "not", "would", "could", "should" or "might" |
| He did not serve for ten years. | served more than 5 years? | silent | **for** | `lengths.pl`: `lasted/4`, the same, and its test picks its questions with the same code |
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

## Step 3: run beside today's rules

Done on Jan 2, 2027, with [`beside/`](../../prototypes/evidence_controls/beside). **Exploratory:** the sentences were used before and were drawn by what the rules found, so the shares describe these samples and no everyday text. No rule was changed, no model was scored, and the 600 sentences of the unit test were left out. The mark of a group of findings is the best one among them, a stand-in and not proof of what is said of the very occurrence judged.

**The marks, on who did what.** Today's rules speak for a side 8,146 times: 1,089 right, 7,047 wrong, and 10 that the judges left open ([`counts.txt`](../../prototypes/evidence_controls/beside/counts.txt)):

| The sentence says that it ... | Right | Wrong | Share right |
|---|---|---|---|
| happened | 801 | 4,630 | 15% |
| didn't happen ("not", "refused to") | 1 | 37 | 3% |
| may or would happen ("may", "if") | 10 | 143 | 7% |
| was wanted or planned ("voted to") | 28 | 391 | 7% |
| is what somebody said ("claimed that") | 51 | 407 | 11% |
| can't be told, for want of a rule in `claims.pl` | 47 | 723 | 6% |
| (no mark of its own: `claims.pl` takes the word for no event, most often a noun such as "the occupation") | 151 | 716 | 17% |

- Keeping the first and the last row and holding back the rest would drop 1,701 wrong ones and lose 137 right ones. Of the answers that stay, 15.1% are right, up from 13.4%.
- So the marks carry something, but **4,630 of the 7,047 wrong answers (66%) are about something that the sentence does claim**, and 716 more have no mark of their own. Those come from the meaning of the word or from who is who.

**The marks, on dates, lengths and amounts.** Few answers have a mark, and nearly all of those were right: 21 of 24 for dates, 15 of 16 for lengths, 8 of 10 for amounts. Holding them back would lose 44 right answers to drop 6 wrong ones (amounts by the rules of the locked test; the newer rules would lose 8 and drop 1). The judges took "a report says it opened in 2015" as an opening in 2015, and the questions left out most verbs with "not" and "would" from the start.

**Opposite signs.** Asked one by one, the rules found both a yes and a no for 102 questions: 57 on dates, 44 on lengths and 1 on amounts. One reader (Claude) read them all and **found no contradiction about one and the same occurrence**. They tell of two events under one verb ("first degree in 1999 and a master's in 2012"), a life in brackets beside an office, or a date that belongs to another noun.

- Today's answers to them: 55 right, 25 wrong, and 22 that abstain already. Calling all of them contradictions would take the first two back.
- So what is missing is *which occurrence*: a date or a length refutes only the occurrence it belongs to. That is the **Once** contract above.

**What follows for the path.** The counts are a reason for this design. They don't measure what it would gain.

1. The shared parent *what is said* hands on the mark and its reason, and decides nothing. What a mark does is a policy of the question: "said that" may count for a date and not for who occupied whom.
2. A gap in the rules for marks is its own reason, because 723 of the 1,701 held-back wrong answers and 47 right ones are gaps and no reading.
3. The claim names the occurrence when the fact belongs to one event, as in `duration(E, gt(5, years))`; the speaker, the reading and the document stay in the context.
   - A word's place in the sentence is only the source. Two mentions of one event are one occurrence, or a contradiction between them would vanish.
   - "Did they ever play there in 2018?" asks about any occurrence, so one performance in 2015 can't refute it.
   - Where it isn't clear which occurrence is meant, the rule abstains.
4. Step 4 isn't shown to pay as a whole. Exact quantities stand on their own, because rounding is wrong whatever the sentence says.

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
