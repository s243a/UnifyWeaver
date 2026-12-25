# Role codebook

You see one sentence, with every action word marked like `[[1:exports]]`. You are not told why it was picked. For **each marked word** write who did what, using only this sentence.

One JSON object per marked word, one per line:

`{"n": item, "k": mark, "doer": "", "acted": "", "to": "", "from": "", "place": "", "status": "fact"}`

| Slot | What goes in it |
|---|---|
| `doer` | Who does the marked action. For "sold by X" it is X. For "X, a supplier of" it is X |
| `acted` | What the action is done to or on: the goods sold, the person trained, the election monitored |
| `to` | Who or where it goes to, or who it is for: sold **to**, supplied **to**, trained **for**, shipped **into** |
| `from` | Where or whom it comes from |
| `place` | Where the action happens: sold **in**, held **at** |
| `status` | `fact` (it happens or happened, even if it has ended or was cut back), `planned` (planned, proposed, agreed but not done, possible), `negated` (it did not happen), `unclear` |

- Copy the words of the sentence. Keep a phrase whole when it says who or where: "the port of Hamburg in Germany", "German carmakers".
- Leave a slot `""` when the sentence doesn't say it.
- Write `"?"` when the slot is filled only by a word like *it*, *they* or *the company* that the sentence doesn't explain, or when you can't tell. If the sentence itself names who *it* is, write the name.
- The roles belong to the marked word. If the sentence has two actions, don't lend one the other's roles.
- A marked word that isn't an action here, such as "Export" in a company name, gets empty slots and `unclear`.

Settled after the practice run:

- **An adjective on goods is their origin:** for "Ethiopian coffee exports", `from` is "Ethiopian" and `acted` is "Ethiopian coffee". "China's exports" gives `doer` "China's". A film or game's nationality is not an origin.
- **Languages count:** "translated into Japanese" gives `to` "Japanese".
- **"Support for X", "funding of X":** X is `acted`.
- **Trade partners:** "export partners: Italy" gives `to`, "import partners" gives `from`.
- **Unexplained "the country", "the mine", "the project"** are `"?"`, like *the company*.
- **Status:** a purpose, an ability or a plan is `planned`. Doubt about a past event is `unclear`. Something that did happen is `fact`, also when it was later halted, restricted or reduced. `negated` is only for what did not happen. Bare titles and headings are `unclear`, and lists of facts are `fact`.
- **A route** ("via Berbera") goes in `place`.
- **Shorten a long list** only by dropping percentages and asides. Keep every name.
