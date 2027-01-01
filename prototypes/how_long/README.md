# How long did it last?

A filter for statements such as "Ann was mayor for more than 7 years". [PLAN.md](PLAN.md) says what is asked and what practice found. **Nothing here has been tested on new sentences yet.**

- `lengths.pl` works out every length that a sentence gives, and whose it is. `lengths.py` runs it on spaCy's reading.
- `statements.py` draws a statement and gives the signs that need no grammar.
- `arms.py` and `practice.py` compare them: `python3 practice.py` prints `run/practice.txt`.
- `gather.py` draws new sentences, `packets.py` writes what a reader gets, `reading.py` runs one reader's session and files it, and `result.py` locks, collects and scores. `test_result.py` rehearses all that. [READING.md](READING.md) is for whoever runs the readers.
- `run/practice.jsonl` holds signs, scores and the readers' answers, and no sentence text. `run/practice_texts.json` has the hashes of all practice texts, to leave them out.
