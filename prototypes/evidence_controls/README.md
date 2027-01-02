# Negative controls for the rules that read text

Small cases where our own rules make wrong evidence, and contracts that wrong Prolog fails. Nothing loads these files and no rule is changed. What they mean is in [Evidence contracts for the rules that read text](../../docs/proposals/EVIDENCE_CONTRACTS_FOR_TEXT_RULES.md).

| File | What it does |
|---|---|
| `controls.pl` | ten contracts, each with a right version and wrong ones, checked on every case of a small table. `controls.txt` is its output |
| `look.py` | today's rules on made-up sentences, 45 questions, beside what a contract wants. `today.txt` is its output |
| `test_controls.py` | every right version passes, and every wrong one fails |

```bash
swipl -q -g main -t halt controls.pl
python3 look.py                          # needs spaCy's en_core_web_md and en_core_web_sm
```

The sentences were picked to find mistakes: 24 of 45 are selected examples, and no error rate.
