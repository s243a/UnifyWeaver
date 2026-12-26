# What attention links

Scripts for sections 3 and 4 of [`G2_WHY_AND_ATTENTION_LINKS.md`](../../docs/proposals/G2_WHY_AND_ATTENTION_LINKS.md). An exploratory look, not a planned test.

| File | What it is |
|---|---|
| `bert_numpy.py` | BERT base in NumPy, returning every attention matrix. Reads the weights without running pickled code |
| `links.py` | The kinds of link per head, and six ways to pick the noun a pronoun means |
| `sample.json` | 84 RELEVER paragraph ids. 60 carry a pronoun's token index and the right nouns, written by Claude before any score was seen |
| `run/kinds.txt`, `run/pronouns.txt` | The output quoted in the note |
| `test_links.py` | Tests of the pooling, rollout and link rules. No weights needed |

```bash
pip install numpy==2.5.5 scipy==1.18.1 tokenizers==0.23.3 spacy==3.8.21 && python3 -m spacy download en_core_web_md   # 3.8.0
mkdir bert && B=https://s3.amazonaws.com/models.huggingface.co/bert
curl -o bert/weights.bin $B/bert-base-uncased-pytorch_model.bin   # SHA-256 097417381d6c7230bd9e3557456d726de6e83245ec8b24f529f60198a67b203a
curl -o bert/vocab.txt $B/bert-base-uncased-vocab.txt             # SHA-256 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3
export BERT_DIR=$PWD/bert OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 bert_numpy.py                                             # checks the model
python3 links.py kinds RELEVER_DIR                                # RELEVER at ed075c6, 20 seconds on 4 cores
python3 links.py pronouns RELEVER_DIR                             # about a minute
```

[RELEVER](https://github.com/airbagdeer/Relever) data is CC BY-SA 4.0. Its paragraphs are not copied here.
