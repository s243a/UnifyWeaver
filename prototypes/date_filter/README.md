# Dates as a filter

Prolog reads when something happened and compares periods, with nothing stored. A prototype, opt-in, not wired into anything. **Not tested yet:** [PLAN.md](PLAN.md) says how it would be.

| File | What it is |
|---|---|
| `times.pl` | Dates, date phrases, which verb they belong to, and yes, no or unknown |
| `read.py` | Hands spaCy's links to Prolog |
| `statements.py` | One statement about a time for each sentence, and the signs without Prolog's rules |
| `arms.py`, `practice.py` | The arms, and the practice numbers (`run/practice.txt`) |
| `source.py`, `gather.py`, `packets.py`, `score_model.py` | Draw new sentences, make the readers' packets, and get the model's scores. Not run on new sentences yet |
| `result.py`, `test_result.py` | Freeze, collect, score once, and repeat; and a rehearsal of all that |
| `CODEBOOK.md` | What the readers are told |
| `run/practice.jsonl`, `run/practice.txt` | 561 used statements: hashes, signs and readers' answers, no text |
| `run/second_untouched.txt` | The second practice set before any rule was changed for it |
| `run/source.json` | The corpus files by hash, and the slice of articles |
| `run/earlier_texts.json` | Hashes of the texts of `../search_lists`, to leave them out |

```bash
pip install spacy==3.8.21 numpy && python3 -m spacy download en_core_web_md   # and SWI-Prolog
python3 -m pytest -q && python3 practice.py
```
