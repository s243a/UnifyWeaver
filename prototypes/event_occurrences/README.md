# Which event does a date or a length belong to?

A practice prototype. It loads today's rules for dates and lengths and doesn't change them, and nothing loads it. What it is for, and what the counts do and don't show: [Default, assumed and hard answers, and which event a date belongs to](../../docs/proposals/QUALIFIED_ANSWERS_AND_OCCURRENCES.md).

| File | What it does |
|---|---|
| `occurrences.pl` | the occurrences under a verb, the one that is meant, second mentions, and the answer: for, against, contradiction, silent or unclear. Questions are asked as *any*, *this* or *ever* |
| `wrong.pl` | eight wrong versions |
| `cases.tsv`, `cases.pl`, `cases.txt` | 62 cases on made-up sentences with the wanted answer, the same as spaCy reads them, and the output. Every wrong version fails some |
| `cases.py`, `read.py` | run the cases, or any sentence |
| `practice.py`, `practice.txt` | counts on the practice sentences. They can't be made again from this folder, since the sentences aren't here because of their licences |

```bash
python3 cases.py                                                       # needs SWI-Prolog only
python3 read.py "She sang in Oslo in 1999 and in Bergen in 2012."      # needs spaCy 3.8.21 and en_core_web_md 3.8.0
```

`practice.py` reads only the rows that were practice from the start: dates 583 to 1127 and lengths 0 to 459. The rule was written after reading them, so the counts flatter it. The input is `rows.json` of [`evidence_controls`](../evidence_controls), with the SHA-256 given there. The counts are from SWI-Prolog 9.0.4.

One slip: while checking the format of the private file, the writer of this rule saw one sentence of the locked test #4740. It wasn't used, but that test can't count as unseen for this rule.
