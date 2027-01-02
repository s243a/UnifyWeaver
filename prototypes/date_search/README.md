# Dates on search lists, and what to ask of Prolog next

**Practice only. Nothing here was scored on new sentences.** [../date_filter](../date_filter) found that Prolog's reading of dates helps judge a statement when a sentence's dates disagree. This folder asks whether that would show in a search list, such as "countries that Japan occupied before 1943".

## A list of dates

`events.pl` takes `../date_filter/times.pl` as it was tested and adds one rule: a date in a list takes the first date's preposition, so "in 1974 and 1977" gives both years. On the 1,135 judged statements of that test and its practice, all of them used, the rule put 6 answers right and none wrong. That isn't a new test. Turning a "no" into "unknown" when another date might fit was tried and dropped: it removed 9 wrong answers and about 70 right ones.

## The practice

`questions.py` puts a period on the lists of [../search_lists](../search_lists), whose sentences were already judged without one. A search gets up to two periods, each drawn near a year of a sentence that is right without the period. One Claude reader judged the time of the 407 sentences that are right without it. The 76 searches with no right sentence aren't in the averages. All numbers are from actions that the weights didn't see (`arms.py`, `run/practice.txt`; another split of the actions moves a gain by 0.007 or less).

| Order by | Average precision, 93 searches |
|---|---|
| the language model, asked with the period | 0.825 |
| and whether the sentence holds a year | 0.896 |
| and whether a bare year lies in the period | 0.938 |
| and the dates as Prolog reads them | 0.927 |
| and the date that Prolog ties to the event | 0.922 |
| a diagnostic: the readers' labels in place of Prolog's answer | 0.976 |

- **Dates help:** comparing bare years gains 0.112 (0.062 to 0.172) over the language model.
- **Grammar doesn't, here:** Prolog's reading loses 0.015 against bare years (0.047 lost to 0.016 gained). Only 8 of the 407 sentences hold dates that disagree about the period.
- **The diagnostic** is 0.038 (0.007 to 0.070) above bare years. It is no bound on what a better reading could give: it uses labels that no filter has, only on sentences that are right without the period, so it also tells which ones those are.

The searches are made around a year of a sentence that is right without the period, and the lists were used before. So the gain of the years belongs to this construction, and would be smaller on searches picked without looking. With so few sentences whose dates disagree, this is a poor test of grammar. It doesn't rule out that grammar helps on other date searches.

## Why the search test isn't recommended

A test of 205 searches from the older lists is ready to be drawn (`questions.py test`). The practice says that it would very likely confirm the years and show nothing for grammar, for want of sentences whose dates disagree. The open question is what Prolog adds, so this test wouldn't answer it. dot agrees.

## What to ask next: how long something lasted

Comparing years can't tell how long something lasted. `lasted.py` takes the 55 used sentences with one "from 1982 to 1992" of four years or more, and builds statements such as "for more than 20 years" that are far too long or too short for that span. **The language model accepted 95 of these 110**, and 100 of the 110 that fit the span (`run/lasted.txt`). Nobody judged them, and the clause may be about another event than the span. So this is a stress test on numbers, and no rate of true and false statements.

Such spans stand in about 1 in 9 of the sentences that hold a year (245 of 2,248 among 6,000 from Wikipedia, counted by a pattern).

What a plan would hold, with dot's points:

- **Only how long events lasted.** Ages come later: a birthday leaves a year open, and one must know whose dates they are.
- **The rivals:** the language model, the largest year minus the smallest, and, as the one to beat, every duration that Prolog can work out from the sentence's dates or its "for ten years", with the one nearest to the verb. Prolog's part is then only which duration belongs to which event.
- **The sentences:** new ones, sorted before anyone judges them by whether their possible durations disagree, never by whether Prolog can read them. Also one-span sentences, dates of other events, several spans and open or rough dates.
- **The readers' rules:** no duration from two years that don't start and end the same event, no thresholds near the edge, and "unknown" kept apart from "no".
