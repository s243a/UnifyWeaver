# What attention links

Scripts for sections 3 and 4 of [`G2_WHY_AND_ATTENTION_LINKS.md`](../../docs/proposals/G2_WHY_AND_ATTENTION_LINKS.md). An exploratory look, not a planned test.

| File | What it is |
|---|---|
| `bert.py` | Loads the originally published BERT base weights into Transformers. Checks the file hashes first and never runs pickled code |
| `links.py` | The kinds of link per head, six ways to pick the noun a pronoun means, and a verb with the word after it |
| `related.py`, `plot_related.py` | Five ways to score how related two words are, layer by layer, against other pairs the same distance apart |
| `sample.json` | 84 RELEVER paragraph ids. 60 carry a pronoun's token index and the right nouns, written by Claude before any score was seen |
| `run/kinds.txt`, `run/pronouns.txt`, `run/verbs.txt` | The output quoted in the note |
| `run/related.json`, `run/related.png` | The output of `related.py` and its plot |
| `test_links.py` | Tests of the pooling, rollout, link rules and weights reader. No weights needed |

```bash
pip install torch==2.16.0 transformers==5.27.1 tokenizers==0.23.3 spacy==3.8.21 && python3 -m spacy download en_core_web_md   # 3.8.0
mkdir bert && B=https://s3.amazonaws.com/models.huggingface.co/bert
curl -o bert/weights.bin $B/bert-base-uncased-pytorch_model.bin   # SHA-256 097417381d6c7230bd9e3557456d726de6e83245ec8b24f529f60198a67b203a
curl -o bert/vocab.txt $B/bert-base-uncased-vocab.txt             # SHA-256 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3
export BERT_DIR=$PWD/bert OMP_NUM_THREADS=1
python3 bert.py                                                   # checks the model
python3 links.py kinds RELEVER_DIR                                # RELEVER at ed075c6, 20 seconds on 4 cores
python3 links.py pronouns RELEVER_DIR                             # about a minute
python3 links.py verbs RELEVER_DIR                                # 20 seconds
python3 related.py RELEVER_DIR run/related.json                   # 4 minutes
pip install matplotlib && python3 plot_related.py run/related.json run/related.png
```

The first version ran BERT in NumPy. On 21 of the paragraphs its attention agreed with Transformers to within 0.00002, and every count was the same.

[RELEVER](https://github.com/airbagdeer/Relever) data is CC BY-SA 4.0. Its paragraphs are not copied here.
