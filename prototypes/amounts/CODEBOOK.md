# What the readers are told

You get sentences from Wikipedia, each with one statement about how big, high, heavy or long something is. Decide from the sentence alone whether the statement is right. Don't use anything you know about the thing, and don't look anything up.

- **yes**: if the sentence is true, the statement must be true.
- **no**: if the sentence is true, the statement must be false.
- **unknown**: the sentence leaves it open. It gives no such size of this thing, or a size that doesn't settle the statement.
- **broken**: the thing or the sentence can't be understood, as with a cut name or a piece of a table, or the thing can't have such a size at all. A clear statement that the sentence doesn't settle is *unknown*, not *broken*.

## Units

Convert them yourself: 1 mile is 1.609 km, 1 foot is 0.3048 m, 1 inch is 2.54 cm, 1 acre is 0.4047 hectares, 1 hectare is 10,000 square metres, 1 square mile is 2.59 square kilometres, 1 square foot is 0.0929 square metres, 1 pound is 0.4536 kg. A tonne is 1,000 kg. A plain "ton" may be 907, 1,000 or 1,016 kg. The numbers are at least a tenth away from every figure in the sentence, so neither rounding, nor the kind of ton, nor "equal" matters.

## Limits, ranges and rough figures

| The sentence says | yes | no | unknown |
|---|---|---|---|
| The bridge is 2 miles long. | more than 2 km | more than 5 km | |
| The bridge is over 2 miles long. | more than 2 km | less than 2 km | more than 5 km |
| The bridge is at least 2 miles long. | more than 2 km | less than 2 km | less than 5 km |
| The dog weighs up to 60 kg. | less than 200 pounds | more than 200 pounds | less than 50 pounds |
| The wall is between 2 and 4 metres high. | less than 20 feet | more than 20 feet | more than 10 feet |
| The tower is about 200 metres tall. | more than 500 feet | more than 800 feet | |

Take "about" and a bare number at their word: a tenth more or less changes nothing here.

## Whose size, and which

| The sentence says | Statement | Answer |
|---|---|---|
| The hotel added a ballroom of 3,000 square metres. | The ballroom has an area of more than 20,000 square feet. | yes |
| | The hotel has an area of more than 20,000 square feet. | unknown |
| The town covers 5 hectares and has a market. | The market has an area of less than 20 hectares. | unknown |
| The park in Leeds covers 5 hectares. | Leeds has an area of less than 20 acres. | unknown |
| The company bought 300 acres. | The company has an area of more than 100 hectares. | unknown |
| The hut stands at 2,000 metres above sea level. | The hut is more than 5,000 feet above sea level. | yes |
| | The hut is more than 5,000 feet tall. | unknown |
| The village lies 4 km from Oxford. | The village is less than 5 miles long. | unknown |

- **A part and the whole.** Only a size that the sentence gives *for the thing itself* counts. Don't work it out from a part of the thing, from what it is part of or from something in it, **even where that would settle the statement**: then it is *unknown*.
- **A group and its members.** Don't work out one member's size from a total: after "the three ships weighed 9,000 tonnes together", every statement about one of them is *unknown*. "The ships are 30 to 50 metres long" holds for each of them: choose yes or no only if it holds for all.
- **Area.** Any area that the sentence gives *for the thing itself* counts, be it land or floor: "a store of 800 square metres", "20,000 square feet of office space". The area of the plot or site is the plot's and not the building's, and the area of one room is the room's. If the sentence gives several areas for the thing, such as floor and ground, choose yes or no only if all agree, and otherwise unknown.
- **Now, before and planned.** A sentence in the past tense still counts: "the chimney was 208 metres tall" gives the chimney's size. If the size changed, take the latest one that the sentence gives as real. A planned or estimated later size of something that exists is not its size: unknown, unless the sentence also gives the real one. For something that is itself only planned, its planned size counts.

| The sentence says | Statement | Answer |
|---|---|---|
| The park covers 30 hectares and will grow to 90. | The park has an area of more than 150 acres. | no |
| The park will grow to 90 hectares. | The park has an area of more than 150 acres. | unknown |
| The planned tower will be 300 metres tall. | The planned tower is more than 800 feet tall. | yes |

When it isn't clear whose size it is, choose the reading that an ordinary reader would take. If there is none, choose unknown.

Judge every item yourself, one by one. Don't write a program that decides. Don't fill in a default.
