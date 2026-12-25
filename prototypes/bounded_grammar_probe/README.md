# Bounded grammar probe

Small CPU measurements behind [`BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md`](../../docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md), section 2. **This is not the reference parser.** The toy grammars have no spans, roles, determiner rules or diagnostics, and no kernel here was compiled by a driver or run on a GPU.

| Script | Question | Needs |
|---|---|---|
| `kernel_sizes.py` | How many Circuit IR ops does one toy grammar take, run several ways? | `swipl`, NumPy |
| `structure_verdict.py` | Does a three-valued structure filter lower to one row? | `swipl`, NumPy |
| `wordnet_filter.py` | Do senses and the folder tree improve a TF-IDF cosine list? | NumPy, SciPy, WordNet 3.0 (`WNDB`) |

```bash
python3 prototypes/bounded_grammar_probe/kernel_sizes.py
python3 prototypes/bounded_grammar_probe/structure_verdict.py
python3 prototypes/bounded_grammar_probe/wordnet_filter.py dev 4000        # rules and bonus were chosen here
python3 prototypes/bounded_grammar_probe/wordnet_filter.py report 11000 0.2
```

`results.txt` is the output on 2026-12-25, against `main` at `63b3292`, with SWI-Prolog 9.0.4 and Debian's WordNet 3.0 (`data.noun` sha256 `fea17d2f…`).

- Every way in `kernel_sizes.py` runs the same 104 frozen sentences per grammar. A missing row, a wrong row or an SWI failure stops the script. Compare sizes only between ways that return the same thing.
- The staged way passes its phrases back through the host. It does not show two launches on a GPU.
- `structure_verdict.py` uses random facts. Its `covered` table is a given bit, not evidence that a text or a sense list is covered.
- `shared_chart.py` builds its IR by hand. It shows what a shared lowering could reach, not what the compiler emits.
- `token_loop.py` only accepts or rejects.
- In `wordnet_filter.py`, `eps% of shortlisted` is the share of right folders in the cosine top 50 that the rule deletes. `rejected% of decided` counts every item with a verdict, shortlisted or not. `rho%` is the share of wrong shortlist folders rejected. `d1` and `d10` are 95% bootstrap intervals, over whole folders, for the change at hit@1 and hit@10.
- The SWI rate quoted in section 5.4 of the proposal came from a one-off loop over three sentences and is not in these scripts.
