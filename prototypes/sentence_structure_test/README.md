# Sentence structure test (G2)

Inputs to [`G2_SENTENCE_STRUCTURE_TEST_PLAN.md`](../../docs/proposals/G2_SENTENCE_STRUCTURE_TEST_PLAN.md). **Result: inconclusive.** Gold roles minus words is −0.0125 in precision@10 (−0.052 to +0.024).

| File | What it is |
|---|---|
| `select_queries.py` | The rule that picks queries. Reads relation names and query sentences only |
| `eligible_queries.json` | Its output: 102 RELEVER query ids, 62 development and 40 test |
| `CODEBOOK.md` | What the trial's readers were told |
| `trial_codes.csv` | Two blind readers' codes for 148 sentences from 15 development queries, with no text |
| `summarize_trial.py`, `trial_summary.txt` | The counts quoted in the plan |
| `words_development.json`, `words_test.json` | Words and expected roles per query, written from the query sentence alone |
| `manifest.py`, `inputs.json` | Settings, versions and hashes every run is checked against |
| `retrieve.py` | Top 50 sentences per query by cosine |
| `arms.py`, `parse_roles.py` | The matching rule and arms, and roles from spaCy |
| `packets.py` | Blind packets for the role readers and the judges |
| `ROLE_CODEBOOK.md`, `JUDGE_CODEBOOK.md` | What those readers are told |
| `audit.py`, `score.py` | The pairs a person checks, and the decision |
| `panel.py` | Which pairs are hard enough for a person |
| `run/hashes.json` | Hashes of the frozen shortlists, roles, rankings, model labels and audit list |
| `run/result.txt`, `run/per_query.json`, `run/person.jsonl` | The scores, per query too, and the person's 29 answers |
| `run/why_demoted.jsonl` | Written after scoring: why each of 19 right sentences was called *against*, for [this note](../../docs/proposals/G2_WHY_AND_ATTENTION_LINKS.md) |
| `run/spacy_on_hard.jsonl` | Written after scoring: the rule's answer on the person's 29 sentences, with roles from spaCy and with written roles |
| `test_arms.py` | Tests of the rule and the statistics |

```bash
pip install spacy==3.8.21 && python3 -m spacy download en_core_web_sm   # 3.8.0
python3 select_queries.py RELEVER_DIR > eligible_queries.json           # RELEVER at ed075c6
python3 summarize_trial.py
```

The test itself, in order (`RUN` is any folder):

```bash
pip install numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3 && python3 -m spacy download en_core_web_md   # 3.8.0
curl -O https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz
# SHA-256 913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3
python3 retrieve.py RELEVER_DIR onnx RUN/cand words_test.json                     # 1 min a query on 4 cores
python3 packets.py roles words_test.json RUN/cand RUN                             # two readers fill roles_A, roles_B
python3 packets.py judge words_test.json RUN/cand RUN/roles_A.jsonl RUN/roles_B.jsonl RUN
python3 audit.py pick RUN RUN/judge_A.jsonl RUN/judge_B.jsonl > RUN/audit_items.json
python3 panel.py items RUN && python3 panel.py pick RUN                           # two more readers in between
python3 audit.py combine RUN RUN/panel.jsonl RUN/panel.jsonl RUN/person.jsonl > RUN/labels.jsonl
python3 score.py eligible_queries.json RUN RUN/labels.jsonl
python3 audit.py stress eligible_queries.json RUN RUN/panel.jsonl RUN/panel.jsonl RUN/person.jsonl
```

All readers so far were Claude, so their agreement is not a human check. [RELEVER](https://github.com/airbagdeer/Relever) data is CC BY-SA 4.0. Its sentences are not copied here.
