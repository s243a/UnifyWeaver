# How much tolerance does an answer withstand?

"About 400 km" is more than 300 km for every tolerance below 25%. That can be told before anybody decides what "about" means. Nothing loads these files, and **no tolerance is declared in them**. What it is for: [Default, assumed and hard answers](../../docs/proposals/QUALIFIED_ANSWERS_AND_OCCURRENCES.md).

| File | What it does |
|---|---|
| `tolerance.pl` | `withstands/6`: the tolerances for which an answer holds. `answer/5`: the answer with the tolerance that is declared. `settle/6`: hard evidence, then an assumption, then a default |
| `controls.pl` | three contracts, each with the right version and wrong ones. `controls.txt` is its output |
| `test_tolerance.py` | runs them, on dot's 25% case and the margins of today's `lengths.pl` written as declared rules |

```bash
swipl -q -g main -t halt controls.pl
swipl -q -g "withstands(both, 400, more, 300, Sign, Limit), print(Sign-Limit), nl" -t halt tolerance.pl    # for-below(1r4)
```

To try a tolerance, declare it. The number is an example and no advice:

```prolog
default_tolerance(about, length, relative(1 rdiv 10)).
assume(this_query, tolerance(about, length, relative(1 rdiv 50))).
```

- "Nearly" is read as under the number and "about" as either way. Those readings are conventions too, and a word without one gets no answer.
- Numbers are whole or fractions. A float is an error, because its limit would be a little off.
- The first contract is decided for all positive fractions by SWI's `library(clpq)`. The step from a distance in km to a share of the number (divide by the number) is checked on a small table only.
