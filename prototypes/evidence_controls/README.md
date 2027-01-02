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

The sentences aren't here because of their licences, so the counts can't be made again from this folder alone.
