# Negative controls for the rules that read text

Small cases where our own rules make wrong evidence, and contracts that wrong Prolog fails. Nothing loads these files and no rule is changed. What they mean is in [Evidence contracts for the rules that read text](../../docs/proposals/EVIDENCE_CONTRACTS_FOR_TEXT_RULES.md).

| File | What it does |
|---|---|
| `controls.pl` | ten contracts, each with a right version and wrong ones, checked on every case of a small table. `controls.txt` is its output |
| `look.py` | today's rules on made-up sentences, 45 questions, beside what a contract wants. `today.txt` is its output |
| `test_controls.py` | every right version passes, and every wrong one fails |
| `beside/` | step 3: what today's rules find in used sentences, before one answer is picked, with the marks of `claims.pl` |

```bash
swipl -q -g main -t halt controls.pl
python3 look.py                          # needs spaCy's en_core_web_md and en_core_web_sm
```

The sentences were picked to find mistakes: 24 of 45 are selected examples, and no error rate.

## beside/

`marks.pl` and `marks.py` ask the unchanged `claims.pl` what a sentence says of one word. `witness.pl` asks every date, length and amount rule on its own, where today's rules stop at the first. `roles.py` and `roles_count.py` do who did what, `others.py` the rest. `counts.txt` holds their output: "wrong" includes questions that the judges called unknown or broken.

**These counts can't be made again from the public folder.** The sentences aren't here because of their licences. The private inputs are kept in the task's workspace, and were read by spaCy 3.8.21 with en_core_web_md 3.8.0 and SWI-Prolog version 9.0.4 for x86_64-linux:

| Input | SHA-256 |
|---|---|
| rows.json (dates, lengths, amounts) | `39c9c40acaa200474dcac3e40e3fbcc7ded170e750701b3ed474e0a277313398` |
| direction_check, part 1 | `667230153575b74bfe22ba0a06a480afdedcc942c8b440a5aee5de62be8c28cd` |
| direction_check, part 2 | `baf63a7fa5c585116533f90dfdb750f3b0c563a2ee9963f2fa9c003691527ed7` |
| kind_check | `426176b286d077a34c87fbbff680b87f1cb98a846de2f9709bb3950b1a990bda` |
| topic_gates | `6e572427db178f030d5aec49da5fe6c44fdf69a99b6b14c4486037a723b89bac` |

Two limits: a group of findings takes the best mark among them, which needn't belong to the occurrence that was judged, and the 102 questions with opposite signs were read by one reader.
