# Whose size it is, mended on amounts that people marked

A copy of `../amounts/amounts.pl` with better rules. The original stays as it was locked for its test, which ended without an answer, and nothing here was compared with that test.

People marked amounts and their owners in two public datasets: MeasEval (science papers) and NewsQuant (news). The old rules went wrong most where a sentence says *where* something happens and not how big it is: *recovered sediments to a depth of 12 m* made the team 12 m deep.

What changed in `amounts.pl`:

- a measure word gives its size to the subject only through a noun, not through any verb
- the word in front of the measure (*a sediment depth of 8 m*), and what stands before a bracket (*sand (1 mm thick)*), can be the owner
- `∼2`, `<`, `>`, a unit that ends the sentence (*0.025 m.*), *radius*, *diameter*, *thickness* and plurals are read

| Owner named | Right, before | now | Wrong, before | now |
|---|---:|---:|---:|---:|
| MeasEval, 193 amounts in our units | 25 | 27 | 13 | 11 |
| NewsQuant, about 70 | 13 | 15 | 2 | 2 |

**The rules were mended while reading these sentences**, MeasEval above all, so the table shows no more than that the changes do what they were made for. The rules still name an owner for few of the amounts. A fair check needs other sentences.

Neither dataset states a licence for its text, so no sentence of them is here. `test_amounts_learned.py` uses made-up ones. To run the scripts of `../amounts` with these rules, set `read.HERE` to this folder.
