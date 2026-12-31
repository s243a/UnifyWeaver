# Dates on search lists, and what to ask of Prolog next

**Practice only. Nothing here was scored on new sentences.** [../date_filter](../date_filter) found that Prolog's reading of dates helps judge a statement when a sentence's dates disagree. This folder asks whether that would show in a search list, such as "countries that Japan occupied before 1943".

## A list of dates

`events.pl` takes `../date_filter/times.pl` as it was tested and adds one rule: a date in a list takes the first date's preposition, so "in 1974 and 1977" gives both years. On the 1,135 judged statements of that test and its practice, all of them used, the rule put 6 answers right and none wrong. That isn't a new test. Turning a "no" into "unknown" when another date might fit was tried and dropped: it removed 9 wrong answers and about 70 right ones.

## The practice

`questions.py` puts a period on the lists of [../search_lists](../search_lists), whose sentences were already judged without one. A search gets up to two periods, each drawn near a year of a sentence that is right without the period. One Claude reader judged the time of the 407 sentences that are right without it. All numbers are from actions that the weights didn't see (`arms.py`, `run/practice.txt`; another split of the actions moves a gain by 0.007 or less).

| Order by | Average precision, 93 searches |
|---|---|
| the language model, asked with the period | 0.825 |
| and whether the sentence holds a year | 0.896 |
| and whether a bare year lies in the period | 0.938 |
| and the dates as Prolog reads them | 0.927 |
| and the date that Prolog ties to the event | 0.922 |
| the readers' own answer in place of Prolog's | 0.976 |

- **Dates help:** comparing bare years gains 0.112 (0.062 to 0.172) over the language model.
- **Grammar doesn't, here:** Prolog's reading loses 0.015 against bare years (0.047 lost to 0.016 gained). Only 8 of the 407 sentences hold dates that disagree about the period.
- **There is little left to gain:** even a perfect reading would add 0.038 (0.007 to 0.070).

The searches are made from sentences that hold a year, so the gain of the years is larger than on searches picked without looking.

## If it were tested

The plan would be 205 searches from the older lists (`questions.py test`), one period each, two readers for the 645 sentences that are right without the period, a third where they differ, and one scoring: bare years over the language model first, then Prolog over bare years. The practice says that the first would very likely pass and the second would very likely show nothing. **It isn't recommended**, because the open question is what Prolog adds.

## What only reasoning gives

Comparing years can't tell how long something lasted. `lasted.py` takes the 55 used sentences with one "from 1982 to 1992" of four years or more, and makes statements that are far too long or too short, such as "for more than 20 years". **The language model accepted 95 of the 110 false ones**, and 100 of the 110 true ones (`run/lasted.txt`). A subtraction settles them, once the reading says which two dates start and end the event. Nothing has to be stored.

Such spans stand in about 1 in 9 of the sentences that hold a year (245 of 2,248 among 6,000 from Wikipedia, counted by a pattern).

The next plan would be a filter on how long something lasted, or how old somebody was, with these rivals: the language model, and the difference between the smallest and the largest year of the sentence. The second rival is the one to beat, since it needs no grammar either.
