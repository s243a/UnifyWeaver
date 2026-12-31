# Dates as a filter

Prolog reads when something happened and compares periods, with nothing stored. A prototype, opt-in, not wired into anything. **Not tested yet:** [PLAN.md](PLAN.md) says how it would be.

| File | What it is |
|---|---|
| `times.pl` | Dates, date phrases, which verb they belong to, and yes, no or unknown |
| `read.py` | Hands spaCy's links to Prolog |
| `statements.py` | One statement about a time for each sentence, and the cheap signs without a grammar |
| `arms.py`, `practice.py` | The arms, and the practice numbers (`run/practice.txt`) |
| `gather.py` | Draws new sentences. Not run yet |
| `CODEBOOK.md` | What the readers are told |
| `run/practice.jsonl` | 340 used statements: hashes, signs and readers' answers, no text |

```bash
pip install spacy==3.8.21 numpy && python3 -m spacy download en_core_web_md   # and SWI-Prolog
python3 -m pytest -q && python3 practice.py
```
