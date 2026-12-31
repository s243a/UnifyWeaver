# What the readers are told

You get sentences from Wikipedia, each with one statement about when something happened. Decide from the sentence alone whether the statement is right. Don't use anything you know about the people or events, and don't look anything up.

Each item has a number, a `sentence`, an `event` and a `when`. The statement is: *event* + *when*.

The event may be cut short or a little clumsy. Judge only the **time**, for the event as the sentence tells it.

- **yes**: the sentence says or implies that it was so at some time in that period. "Lee was mayor from 1969 to 1974" gives yes for *in 1972*, for *before 1972* and for *in the 1970s*. Something that happened "on 3 May 1960" gives yes for *in the 1960s* and *after 1955*.
- **no**: the sentence says or implies a time for the event, and it lies wholly outside the period.
- **unknown**: the sentence gives no time for this event, only for something else, or a time too rough to decide. "In the 1970s the band moved" gives unknown for *in 1974*.
- **broken**: the event can't be understood at all, or the sentence doesn't state it.

How to count:

- *before 1950* means earlier than January 1, 1950. *after 1950* means later than December 31, 1950. *between 1950 and 1956* includes both years.
- Use what the sentence implies: "founded in 1950 and closed ten years later" closed in 1960. "At the 1964 Winter Olympics he competed" is 1964. A year that is only part of a name or a source doesn't by itself date the event, but it may when the event plainly belongs to it.
- When a date stands in the sentence but it isn't clear that it belongs to this event, choose the reading that an ordinary reader would take. If there is none, choose unknown.

Judge every item yourself, one by one. Don't write a program that decides. Don't fill in a default. If you couldn't get to some, leave them out and say which.
