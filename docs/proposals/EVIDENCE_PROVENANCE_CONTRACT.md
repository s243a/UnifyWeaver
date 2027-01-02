# Provenance-preserving evidence projection

**Proposal-only research**, a separate follow-up to
[search evidence contracts](SEARCH_EVIDENCE_CONTRACTS.md).
#4800 addresses exact arithmetic conditional on declared premises;
#4799 addresses occurrence and qualified/tolerance premises. This pilot
depends on neither implementation. It does not load into the compiler,
parser, registry, proof admission, search policy or runtime defaults.

## What the proof should prevent

An exact arithmetic computation does not make its premise exact,
asserted, or true. For the question "longer than 300 km", suppose the
same river, occurrence and reading has an explicit exact 250 km
measurement, and an assumed reading of "about 310 km" with a supplied
3% tolerance. The former is hard negative. Conditional on the latter
assumption, its lower endpoint is 300.7 km, so the arithmetic supports
the query; that result is *assumed positive*, not hard positive. This
is an illustrative declared assumption, not a default tolerance for
the word "about". There is no hard conflict yet. If a further explicit
exact 400 km measurement is supplied for the same occurrence and
reading, it contributes hard positive and now the hard signs conflict.
Conflicting readings or different occurrences must have different keys;
this projection does not infer identity, source independence or premise
validity.

## Finite interface

The standalone opt-in `inspect_evidence(+Rows,+Context,?Result)`
accepts a finite ground acyclic proper list of
`row(Context,Qualifier,State,Source,Premise)`. Context is an opaque atom
identifying the complete proposition, occurrence and reading; Source and
Premise are opaque atoms referring to an external provenance record. The
caller must validate this identity, the sign and the qualifier before
entering the model. The pilot validates the data shape and never calls a
source or premise. Qualifiers are hard, assumed, default, likely and
probably. States are pos, neg, straddle and blocked; default candidates
must have pos or neg. Likely/probably are uninterpreted tags, not
calibrated probabilities or an ordering of evidence strengths.

Every row is validated, even unrelated rows or rows after hard conflict.
All local rows are retained as a sorted set of full tuples; identical
tuples deduplicate, but distinct sources/premises do not. This does not
count them as statistically independent. Return

`result(signs(P,N),Presence,PositiveWitnesses,NegativeWitnesses,LocalRows,EligibleDefaults)`.

Only hard pos rows enter PositiveWitnesses, only hard neg rows enter
NegativeWitnesses; each bit is nonemptiness of its witness set.
Presence is missing iff there are no local nondefault rows, otherwise
present. EligibleDefaults is the set of local default candidates *only
if* missing, otherwise empty. This is a restrictive proposed eligibility
gate, not a policy that chooses or applies a default. Opposing eligible
defaults are retained but not decided. Qualified nondefault answers,
including straddle/blocked, prevent default eligibility. A hard
conflict remains two signs and present. A hard straddle or blocked
reading has (0,0) and present, unlike missing, which has (0,0) and missing;
the retained row distinguishes straddle from blocked. An unrelated
context does not fill the queried context. An absent row is never
turned into a negative witness. No policy silently promotes qualified
results into hard facts.

## Abstract proof and boundary

In `prototypes/evidence_provenance_contract/Provenance.lean`, a witness
is existential membership of a complete row in a finite list with the
requested context, hard qualifier and requested state. Following the
two independent witness predicates yields hard signs. Appending only
nonhard rows cannot introduce a hard witness: any new witness would
contradict its qualifier, and each original witness remains a member.
This argument applies separately to both signs. Equality of full-row
membership preserves witnesses and eligibility, hence reordering and
duplication do not affect the abstract result. Missing is defined by
absence of any nondefault row for the requested context; a relevant
row blocks eligibility, specifically a hard straddle or blocked row.
Missing implies neither hard sign, but the reverse is false, as the
straddle example demonstrates. The concrete 250/assumed310 and
additional exact400 examples prove the intended hard-sign projection.
A wrong qualifier-stripping model is shown to create spurious support.

Native Lean 4.19.0 checks eleven printed theorems: six axiom-free,
one uses propext, four use propext and Quot.sound. No added axioms,
sorry, or admission. Two deliberately false theorem attempts (promotion
and treating straddle as missing) fail with unsolved goals, exit 1.
The model proves the witness and eligibility predicates, not source
refinement of SWI, correctness of the provenance contents, a grammar,
a confidence calibration, or an actual default resolver.

## Executable correspondence and controls

`replay.py` independently builds sets of complete rows in Python and
compares all outputs of the real Prolog entry point on 8,206 synthetic
cases: all 4,096 subsets of twelve local qualifier/sign/state rows, each
replayed in reverse with duplication and an unrelated context, plus
14 named controls including malformed rows. Exact output order, every
row ID, singleton answer, both witness lists, provenance, presence and
default candidates are checked. Direct entry tests exercise bound-result
rejection, nonground and cyclic input. No production data or frozen
evaluation sets are read.

All 8,206 rows match on SWI-Prolog 9.2.9. Four executable wrong Prolog
copies each return every row, but the independent comparison detects
the failures (not corpus error rates):

| Mutation | Mismatches |
|---|---:|
| Remove hard-qualifier guard | 8167 |
| Last hard signed row wins | 2051 |
| No hard signs means missing | 2043 |
| Discard local provenance | 8198 |

The runner writes sources, oracle, case inputs, all native output, tool
versions, hashes and receipt into a new directory. Replay:

```sh
python3 prototypes/evidence_provenance_contract/replay.py \
  --swipl swipl --lean lean --out /tmp/new-provenance-receipt
```

Native proof and finite runtime correspondence are separate evidence.
There is no general source-to-proof equivalence or theorem that the
producer tags, entity/occurrence identities or supplied premises are
correct. The arithmetic, parser/polarity, assumption and provenance
producer contracts remain independently reviewable.
