# Sentence structure test (G2): query rule and trial

Inputs to [`G2_SENTENCE_STRUCTURE_TEST_PLAN.md`](../../docs/proposals/G2_SENTENCE_STRUCTURE_TEST_PLAN.md). **No arm of the test is scored here.**

| File | What it is |
|---|---|
| `select_queries.py` | The rule that picks queries. Reads relation names and query sentences only |
| `eligible_queries.json` | Its output: 102 RELEVER query ids, 62 development and 40 test |
| `CODEBOOK.md` | What the readers were told |
| `trial_codes.csv` | Two blind readers' codes for 148 sentences from 15 development queries, with no text |
| `summarize_trial.py`, `trial_summary.txt` | The counts quoted in the plan |

```bash
pip install spacy==3.8.21 && python3 -m spacy download en_core_web_sm   # 3.8.0
python3 select_queries.py RELEVER_DIR > eligible_queries.json           # RELEVER at ed075c6
python3 summarize_trial.py
```

Both readers were Claude, so their agreement is not a human check. [RELEVER](https://github.com/airbagdeer/Relever) data is CC BY-SA 4.0. Its sentences are not copied here.
