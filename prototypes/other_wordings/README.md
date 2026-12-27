# Other wordings

Does a ready-made model that judges whether a sentence implies the search improve a search list, and does Prolog's check of who did what add to it? The rules of the test are in [PLAN.md](PLAN.md). Nothing has been scored yet.

| File | What it does |
|---|---|
| `pick_searches.py` | picks 100 new RELEVER searches from names and query texts (`searches.json`) |
| `questions.json`, `words.json` | each search as a question, and its word list, written from the query text |
| `candidates.py` | the 30 closest sentences for each search |
| `wording.py` | the two models: RoBERTa on MNLI (chosen) and BERT on SQuAD |
| `judge.py` | packets for the blind readers, and their answers put together |
| `orders.py` | what each arm needs to order the candidates, read without labels |
| `freeze.py` | records every input (`frozen.json`) and stops a run on anything else |
| `result.py` | the measures and the decision |
| `direction.py` | a separate test of who did it to whom (`direction.json`) |
