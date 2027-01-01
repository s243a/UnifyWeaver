# What the readers are told

You get sentences from Wikipedia, each with one statement about how long something lasted. Decide from the sentence alone whether the statement is right. Don't use anything you know about the people or events, and don't look anything up.

Each item has a number, a `sentence`, an `event` and a `length`. The statement is: *event* + *length*.

The event may be cut short or a little clumsy. Judge only **how long it lasted**, for the event as the sentence tells it.

- **yes**: the sentence says or implies that it lasted that long. "Lee was mayor from 1969 to 1974" gives yes for *for more than 3 years* and for *for less than 8 years*.
- **no**: the sentence says or implies how long it lasted, and that doesn't fit the statement.
- **unknown**: the sentence doesn't say how long this event lasted, only how long something else did, or it is too rough to decide.
- **broken**: the event can't be understood at all, or the sentence doesn't state it.

How to count:

- Two years give about the difference between them: "from 1969 to 1974" is about 5 years. The numbers in the statements are chosen well away from that, so don't worry about months.
- The start and the end must be those of this event. "The mill was built in 1950 and sold in 1960" doesn't say how long the building took, nor how long the selling took: unknown. But "the club was founded in 1950 and existed until 1960" says how long it existed.
- **A span in which something happened isn't how long it lasted.** "She won five titles from 1990 to 2000", "the report counted 82 deaths between 1995 and 2007" and "the site was surveyed between 1900 and 1950" say when things happened: unknown. It is a length only if the sentence implies that the thing itself went on all along, like holding an office, living somewhere, being published, running a shop, or a steady growth or decline "from 1990 to 2000".
- Something that happened at one moment inside a span, like being born, opening, signing or winning, has no length: unknown.
- "For over ten years" gives yes for *for more than 8 years* and unknown for *for more than 15 years*. "Since 1990" has no end: unknown, unless the sentence gives one.
- If the sentence gives several stretches for the event, take each on its own. Choose yes or no only if they all agree, and otherwise unknown.
- When only the birth and death dates could tell, choose unknown.
- When a length stands in the sentence but it isn't clear that it belongs to this event, choose the reading that an ordinary reader would take. If there is none, choose unknown.

Judge every item yourself, one by one. Don't write a program that decides. Don't fill in a default. If you couldn't get to some, leave them out and say which.
