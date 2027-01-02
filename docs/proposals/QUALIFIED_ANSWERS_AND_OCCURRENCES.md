# Default, assumed and hard answers, and which event a date belongs to

**Status:** a design note with two practice prototypes, Jan 2, 2027. It writes down what John and dot discussed that day, and builds on [Evidence contracts for the rules that read text](EVIDENCE_CONTRACTS_FOR_TEXT_RULES.md). No rule, locked test or default changes, and nothing loads the new files.

## What is settled

| Point | In short | From |
|---|---|---|
| **Four evidence states stay exact** | for, against, both, neither. Failing to prove something never counts against it | John and dot |
| **Assumed and default are two kinds of reason, not two strengths** | They are a tag on the answer, and no extra truth values | dot, and John sees the same difference |
| **Default** | The text says nothing, and a prior fills in | John's distinction |
| **Assumed** | The text says something, and an added premise is needed to get to the answer | John's distinction |
| **Hard evidence goes first** | Both of them give way to it, and the conflict stays on record | dot |
| **A tolerance comes from an explicit default rule** | An `assume` statement can set another one for one question or context | John |
| **Applying a tolerance makes the answer assumed** | A proof shows that the answer follows from the tolerance, not that the tolerance is right | dot |
| **Occurrences** | Two events under one verb have two identities, two mentions of one event can share one, and where that can't be told the rule abstains | dot |
| **What a "not" or "may" does depends on the question** | There is no one policy for all rules | dot, after the run in #4797 |

"Assumed" is only for an added premise. That 250 km is not more than 300 km follows from the number alone, and is hard.

```text
hard evidence?            -> that, with both signs if there are two
an assumption applies?    -> its sign, tagged with every premise. Two that lead to opposite signs: insufficient evidence
nothing was said?         -> the default, tagged default, if there is one
otherwise                 -> insufficient evidence, with the reason: too near the limit, unclear whose, not read
```

The last line matters. A default is for silence. Where the text did say something that the rules couldn't follow, or a number too near the limit, a default would cover up a reading problem.

## What is open

1. **Which tolerance?** John isn't sure what "about" should mean, so no value is declared anywhere in the new files. Today's rules have them inside the code: "about" is 10% for sizes and 20% for lengths of time.
2. **Does a bare number have one?** Today "310 km" is taken as 3% either way, and "ten years" as 10%. It could also be taken as written. The prototype asks for a declaration, under the word `bare`.
3. **When may a default answer at all,** and does it ever say no? dot's page on Notion asks the same.
4. **Are "likely" and "probably" needed?** Both wait until there is a score that has been checked against data.
5. **Two assumptions that differ:** the prototype abstains. A rule for which one goes first could come later.

## 1. How much tolerance does an answer withstand?

[`prototypes/tolerance_contract`](../../prototypes/tolerance_contract). This can be told without choosing a tolerance:

| The text | Longer than 300 km? | Holds for |
|---|---|---|
| about 400 km | for | every tolerance **below** 25%. At exactly 25% the lower end is 300, so it is unknown |
| about 310 km | for | every tolerance below 1/31, about 3.2%. It needs a tight reading |
| about 250 km | against | every tolerance **up to and including** 20%. At exactly 20% the upper end is 300, and 300 isn't longer than 300 |
| nearly 300 km | against | any tolerance, if "nearly" is read as under the number. So this answer is assumed too, and not hard |

So the choice of a default hardly matters for the first row and decides the second. Both can be noted beside the answer, and a list can show which answers hang on the default.

- **The contract:** a sign is given exactly if every size within the tolerance gives it. SWI's `library(clpq)` decides that for all positive fractions at once, for two shapes ("about", "nearly") and four questions (more, less, at least, at most). That is a decision by one library and not a proof that another checker has read.
- **Wrong Prolog fails it:** taking the end in at 25%, leaving it out at 20%, taking the share of the wrong number (33%), looking at one end only, or letting "nearly 300" go over 300.
- Two smaller contracts cover the tolerance that is declared (no hidden fallback, the tag stays, `assume` before the rule, no winner by order in the file) and what goes first (the block above, against a table of every case). A word without a reading, such as "hardly", gets no answer.

## 2. Which event does a date belong to?

[`prototypes/event_occurrences`](../../prototypes/event_occurrences). "She obtained a diploma in music in 1987 and a higher diploma in law in 2003" has one verb and two events.

- **Two events:** a joining word or a comma between two dates starts a new one. The words of the question say which one is meant.
- **One event, two mentions:** in "opened in 2015, and the opening was in 2016" both are probably one event, and grammar can't settle that. So such a conflict is *unclear*. It is a contradiction only where the caller declares that the two are the same event, and then the answer names that premise. "The opening in 2016 was cancelled" tells of a plan, and its year isn't used.
- **Unclear:** two dates of one event that differ, a question that mixes the words of two events, or the same verb again. The rule abstains and says why.
- **Three kinds of question:** *any* of the events described (one match is enough), *this* one (if several fit and they differ, it stays open), and *ever* (a concert in 2015 never speaks against one in 2018, and a conflict about one occurrence leaves the question open). "In 1962 or 1964" is one of the two years, and not both.
- **Marks:** what "not", "may" or "said that" does is declared for each kind of question. None is declared, and a mark without a policy holds the answer.

**On practice sentences,** asked as *any*. These are the 545 questions on dates and 460 on lengths that were practice from the start. The rows of the locked tests were left out.

| | Right | Wrong | Abstains |
|---|---|---|---|
| Dates, today | 360 | 17 | 168 |
| Dates, by occurrence | 365 | 9 | 171 |
| Lengths, today | 278 | 23 | 159 |
| Lengths, by occurrence | 277 | 23 | 160 |

- Of the seven answers on dates that went from wrong to right, four come from telling events apart, two from reading a list such as "in 2001, 2004 and 2009" whole, and one from a year that is part of a name.
- The rules find both signs for 31 of these questions. Today 23 are right, 7 wrong and 1 abstains; by occurrence 27, 1 and 3. None is called a contradiction. A version that takes one verb for one event would call 23 questions contradictions.
- **What this doesn't show.** The rule was written after reading these very sentences, so the counts flatter it. They were picked for having dates or lengths, so they give no rate for everyday text. For lengths there is no gain. Whether it helps on new sentences isn't known, and would need fresh ones and John's go-ahead.

## Who does what

| Contract on dot's design page in Notion | Here | Left to the proof side |
|---|---|---|
| Numerical validity | the limits for a tolerance, with exact fractions | units, empty bounds, a proof in Lean. [`controls.pl`](../../prototypes/evidence_controls/controls.pl) has cases for the first two |
| Qualification mapping | the tags assumed and default | bands such as likely and probably |
| Hard priority | the order hard, assumed, default | the bound on a sum of soft scores |
| Absence and default | a default answers only silence | the core: #4793 and PyroLogi #19 are merged, PyroLogi #20 is a draft |
| Valid perspective | the occurrence, and made-up sentences that wrong versions fail | contexts and how they inherit |

An occurrence goes into the claim, as in `during(E, year(2015))`. The speaker, the reading and the document stay in the context. The place of a word is only the source, or two mentions of one event could never meet.

## Limits

- Everything reads spaCy's links. A wrong link gives a wrong owner, and no contract notices.
- The 66 made-up sentence cases and what they should answer were written together with the rule, by the same agent.
- Amounts such as heights and areas belong to a thing and not to an event, so they aren't covered.
- The mark of a sentence isn't wired to the practice run. #4797 counted what the marks would do.
- The rule keeps today's order of rules, where the first one that finds a date is heard. So it doesn't show every signed finding.
- While checking the format of the private file, the writer of the rule saw one sentence of the locked test #4740. It wasn't used, but no sentence of that test can count as unseen for this rule.
