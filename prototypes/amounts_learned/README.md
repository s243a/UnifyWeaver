# Whose size it is, mended on amounts that people marked

A copy of `../amounts/amounts.pl` with better rules. The original stays as it was locked for its test, which ended without an answer, and nothing here was compared with that test.

People marked amounts and their owners in two public datasets: MeasEval (science papers) and NewsQuant (news). A third, EQUATE, has pairs of news sentences. The old rules went wrong most where a sentence says *where* something happens and not how big it is: *recovered sediments to a depth of 12 m* made the team 12 m deep.

What changed in `amounts.pl`:

- A measure word gives its size to the subject only through a noun, and through *with* only in a passive (*the pit was dug with a depth of 12 m*, but not *workers dug with a depth of 12 m*).
- The noun in front of the measure owns it: in *a base diameter of 5 m* the base does, and the mast doesn't. Only an area may belong to both (*a land area of 5 acres*).
- What stands before a bracket can own what is inside (*the sand (1 mm thick)*), when nothing inside could and the links don't lead elsewhere. After *of* there are two candidates (*a box of bolts (5 mm in diameter)*), so the rules say nothing unless the links lead to the nearer one.
- **Rules can disagree.** The first rule that finds an owner answers, in the order noun, subject, front, bracket, same, of, above. Where its amount leaves the question open, the answer stays unknown, whatever a later rule says. If another rule says the opposite, the answer is unknown, with `conflict` as its reason.
- *At least 5 m* may be 5 m, so whether it is more than 5 m is unknown. Each end of an amount is open or closed, and *up to*, `≥`, `≤`, `>=` and `<=` are closed.
- `∼2`, `<2`, `>`, a unit that ends the sentence (*0.025 m.*), *radius*, *diameter*, *thickness* and plurals are read.

EQUATE came last, so the rules met it unread, once, at `9b747cc11`. Of its 166 RTE-Quant pairs, 250 RedditNLI pairs and the 92 of 968 NewsNLI pairs that name a unit or a length of time, 139 sentences had an amount in our units, by the rules' own reading. They named 68 owners in 60 of those sentences. Claude judged the owners by hand, and 62 of the 68 fit, one of them loosely (*a lot*). In the rest of the 139 they named none. What EQUATE then changed:

- `$374m` is money, and so is a number behind another currency sign.
- *5 feet 7 inches* is one size, when the second part is a bare number. *5 feet and 7 inches* is one only before a measure word (*tall*) and with a link between the two. With the word and no link, or with *respectively*, neither part is used.
- The subject can name the measure (*the depth of the lake is 40 m*, *exceeds 5 m*, but not *reached 5 m*), and so can the word behind the amount (*a 6-foot wingspan*, *a 10-inch diameter hole*), but *at 10 cm depth* is a place.
- *From* makes a distance only with no verb in between, so a *ten thousand metres champion* who *is from Rome* has none.
- In *contained 30 kg (66 lbs) of coal* both amounts are the coal's, because the bracket holds nothing but an amount of the same kind. A *lot of junk* and *one climber* behind a comma own nothing here.

Also: a *not* up to six words in front leaves the size open (*is not 40 m*, *not over 5 m*, *did not exceed 5 m*). Only *not more than* and *not less than* are bounds.

Reading *the boards are 5 feet and 7 inches long* as one size is a rule of thumb. It could also mean one board of each length.

**Known limit:** verbs of size and place, such as *lies* and *rises*, still pass on any measure. In *the wreck lies at a depth of 30 m* the wreck gets the depth. A test pins it.

| Owner named | Right, before | now | Wrong, before | now |
|---|---:|---:|---:|---:|
| MeasEval, 193 amounts in our units | 25 | 29 | 13 | 12 |
| NewsQuant, about 70 | 13 | 15 | 2 | 2 |

On the 390 practice statements of `../amounts`, labelled by Claude, the rules decide 6 of the first 201 that the sentence leaves open before, and 3 now. Of those that the sentence decides, 71 were answered right before and 70 now.

**The rules were mended while reading these sentences**, MeasEval above all, so the table shows no more than that the changes do what they were made for. The rules still name an owner for few of the amounts. A fair check needs other sentences.

MeasEval and NewsQuant state no licence for their text. EQUATE's repository has an MIT licence, but its sentences come from news and Reddit. So no sentence of the three is here. `test_amounts_learned.py` uses made-up ones, most of them with their links given by hand, so that spaCy's mistakes don't hide the rules'. To run the scripts of `../amounts` with these rules, set `read.HERE` to this folder.
