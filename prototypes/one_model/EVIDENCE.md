# What each number rests on

For the nine folders of this work. Labels and hand readings are Claude's, and nobody else has checked them, except for the treebanks in the last row. Commits are on the branch of PR #4646 and stay reachable there after a squash merge (`git fetch origin pull/4646/head`). The two rows before the last belong to PR #4663 in the same way.

## Three kinds of evidence

- **Exploratory:** the data had been looked at while building. The numbers flatter the method.
- **One run after a freeze:** the code was committed first, then run once on articles that nothing was built or tuned on.
- **Reused:** an earlier test set, used again for a comparison. Nothing was tuned on it in between.

| Result | Kind | Frozen at | Data | Counted over |
|---|---|---|---|---|
| `fallback_rules`: rules, shares, prepositions, question answering | Exploratory | – | The 40 searches of the merged test and 12 practice searches, all seen | 36 and 11 searches with matching sentences |
| `fallback_rules`: pronouns by rule and type | One run | `d0078ef84` | 39 new pronouns | 39 |
| `attention_links`: relatedness | Exploratory | – | Wikipedia passages, layers compared on the same data | Pairs, see its README |
| `trainable_gate` | Reused | – | 98 conflicts, tested once before for the start | 98 |
| `trained_heads` | One run | weights chosen in folds of the other 200 | 100 new pronouns, labelled first | 100 |
| `parser_comparison` | Exploratory | – | Made-up sentences from the grammar's own patterns | 1,968 |
| `missing_rules` | Count, no test | – | 0-4000 | 2,857 sentences |
| `clause_rules`: seven rules | One run | `eda479c62` | 4000-6000 | 3,242 actions |
| `clause_rules`: BERT word uses | One run | `b91ccd9b2` | 6000-8000 | 1,467 sentences |
| `clause_rules`: six joining rules | One run | `984f99a67` | 8000-10000 | 3,210 actions |
| `clause_rules`: attention on subjects | One run | `238ec1b64` | 10000-12000 | 917 clauses |
| `one_model`: our table against spaCy's | One run | `9ae8b2d9c` | 122 new pronouns, labelled first | 122 |
| `one_model`: actions, one pass of BERT | Reused | `9ae8b2d9c` | 10000-12000 | 3,240 actions |
| `one_model`: trained through the rules, first version | One run, superseded | `7253d183f` | 12000-14000 | 3,453 actions |
| `one_model`: trained through the rules, second version | One run | `877e1f678` | 14000-16000 | 3,255 actions |
| `clause_rules`: names with a present-tense verb, "most of", "$259M" | One run | `d444d35fb` | 16000-18000 | 3,246 actions |
| `fallback_rules`: our reader on the search sentences | Exploratory | – | The same 40 and 12 searches, all seen | 36 and 11 searches with matching sentences |
| `one_model`: against treebanks | Exploring: three counts of the same sentences, the last with a stricter script after review | `0654af411`, and the last commit of PR #4791 | UD English PUD, and GUM's test part; mended on GUM's training part | 1,994 and 704 verbs, labelled by the treebanks' makers |

## The sentence sets

`python ../missing_rules/sample.py RELEVER_DIR out.json FROM TO` draws one whole sentence from each article, in a fixed random order, and keeps the places FROM to TO. The set names are those places. No article is in two of them. *Practice* and *use lessons* are the two halves of 0-4000.

`evidence.json` holds a hash of each set's article ids. `python evidence.py out.json [...]` recognises the sets and checks that they don't overlap. No Wikipedia text is in the repository.

Later training used earlier test sets: the layer trained through the rules learned from *use lessons*, 6000-8000 and 8000-10000, and its settings were chosen on *practice*.

## Files and versions

- Learned tensors: `../clause_rules/artifacts.json` has their hashes. `artifacts.py` checks them, loads tensors only (`weights_only=True`) and refuses wrong shapes.
- BERT: pinned by hash in `../attention_links/bert.py`, which reads the old file with a reader that accepts tensors only. It is not in the repository.
- RELEVER, WordNet, spaCy, PyTorch and SWI-Prolog versions: `evidence.json`.
