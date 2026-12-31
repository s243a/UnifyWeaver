# What the readers are told

You get sentences from Wikipedia. Each one comes with a statement about who did what, and a period. Earlier readers already found the statement right without the period, so take that as given. Decide only the **time**: does the sentence say or imply that it happened in that period? Decide from the sentence alone. Don't use anything you know about the people, countries or events, and don't look anything up.

Each item has a number, a `sentence`, a `statement` and a `when`. A statement such as "Japan occupied at least one of the countries" is about any of the countries that the sentence says Japan occupied.

- **yes**: by the sentence, at least one event that makes the statement right happened, or was still going on, at some time in that period. "Italy sold it ships from 1969 to 1974" gives yes for *in 1972*, for *before 1972* and for *in the 1970s*.
- **no**: the sentence says or implies a time for every such event, and all of them lie wholly outside the period.
- **unknown**: the sentence gives no time for such an event, only for something else, or a time too rough to decide. "In the 1970s the company bought a rival" gives unknown for *in 1974*.
- **broken**: the statement can't be matched to the sentence at all.

How to count:

- *before 1950* means earlier than January 1, 1950. *after 1950* means later than December 31, 1950. *between 1950 and 1956* includes both years.
- Use what the sentence implies: "founded in 1950 and sold to Fiat ten years later" was sold in 1960. "At the 1964 Winter Olympics Italy beat Norway" is 1964. A year that is only part of a name or a source doesn't by itself date the event, but it may when the event plainly belongs to it.
- "In the 1950s and 1960s" covers the whole of both decades. "By 2005 it had sold two" leaves the exact time open before 2005.
- A named war or event without any year in the sentence is unknown, however well you know its dates.
- When a date stands in the sentence but it isn't clear that it belongs to this event, choose the reading that an ordinary reader would take. If there is none, choose unknown.

Judge every item yourself, one by one. Don't write a program that decides. Don't fill in a default. If you couldn't get to some, leave them out and say which.
