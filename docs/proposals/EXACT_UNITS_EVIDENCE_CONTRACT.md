# Exact units and finite-interval evidence contract

**Status:** isolated research/proposal pilot. A next slice of
[Search evidence contracts](SEARCH_EVIDENCE_CONTRACTS.md), section 5,
not an active compiler contract, a grammar change, or an admission result.

## Why a unit proof is useful

The existing `prototypes/amounts/amounts.pl` uses a rounded speed scale
`0.2777778` km/h to m/s and decimal factors such as `0.01` for cm.
The strict comparison of 36 km/h with 10 m/s is thereby vulnerable at
equality. The newer producer work (#4797, #4799) separately addresses the
meaning of a sentence, occurrence, and tolerance: a size that belongs to a
different object or event must not be treated as comparable evidence.
That work is untouched, as are all locked tests, data and defaults.
`prototypes/how_long/lengths.pl` also uses intervals and strict-endpoint
checks, but the duration semantics and time units are outside this pilot.

The arithmetic microtheory below operates **only on explicitly supplied
hard exact premises**. It is not a decision that bare text quantities are
exact, that an approximation has any particular tolerance, or that a
document's statement is real-world truth. An assumed tolerance can lead
to a conditional result in #4799's separate policy; this pilot supplies
no tolerance, prior, default, or soft gate. It never repairs an invalid or
absent quantity by substituting a default.

## Interface and admissible input

`prototypes/exact_units_contract/exact_units.pl` exposes the standalone
`exact_evidence(+Observations,+Query,?Signs)` predicate. It is not loaded
by any other project code. The observations are a finite proper ground
acyclic list of `interval(q(N,D),LowerEnd,q(N,D),UpperEnd,Unit)` terms:
each endpoint is a signed integer numerator and strictly positive integer
denominator, and each end is `open` or `closed`. Both ends are finite.
A query is `query(Op,q(N,D),Unit)` with Op in `lt,le,gt,ge`.

The caller must have established that every observation in the list refers
to the same quantity, entity, occurrence, context and reading, and is
eligible for hard exact arithmetic. The function does not read text, infer
ownership, or resolve ambiguous identities. It validates the dimension and
all arithmetic premises itself. The unit whitelist is m, cm, ft, km
(length), m_s and km_h (speed), with exact positive factors to canonical
m or m/s. There are no offset conversions, composite or ambiguous units,
floating inputs, half-infinite endpoints, tolerance or unit guessing.

- Require lower < upper, or equal endpoints with both included; otherwise
  the interval is empty. Require matching dimensions, even if earlier
  observations already give both signs. Invalid, unknown or inapplicable
  input is refused with an error rather than an answer or silent deletion.
- On valid input return exactly one pair `signs(P,N)`, with each bit 0 or 1.
  A prebound result does not select a different answer. An empty observation
  list with a valid query gives `signs(0,0)`. A nonempty interval that
  straddles the threshold may also give `signs(0,0)`; the bits alone do not
  distinguish these reasons. A later policy must not equate a straddle
  with textual silence when deciding whether to offer a default.
- P is true if at least one supplied admissible interval entails the
  comparison; N if at least one entails its complement. No statement is
  refuted by absence of support. The union of signs is order-independent,
  duplicate-idempotent and preserves genuine two-sign conflicts.
  This is evidence from the stipulated premises, not a fourth mandatory
  truth value or any choice about how to rank disagreements.

Example (the source quantity and threshold are exact and preidentified):

```prolog
?- [prototypes/exact_units_contract/exact_units].
?- exact_evidence([interval(q(36,1),closed,q(36,1),closed,km_h)],
                  query(gt,q(10,1),m_s), Signs).
Signs = signs(0,1).
?- exact_evidence([interval(q(35,1),closed,q(36,1),open,cm)],
                  query(gt,q(35,100),m), Signs).
Signs = signs(0,0).
?- exact_evidence([interval(q(35,1),open,q(36,1),closed,cm)],
                  query(gt,q(35,100),m), Signs).
Signs = signs(1,0).
```

## Exact arithmetic and proof boundary

Represent a rational by `n/d`, d > 0, and a scale by `a/b`, a,b > 0.
Fractions need not be reduced. Comparing x = n/d and y = m/e uses the
integer cross-products n*e and m*d. Comparing their scaled values
(na)/(db) and (ma)/(eb) multiplies these two cross-products by the same
strictly positive integer a*b. This proves equality, < and <= are
preserved both ways; reversing the operands gives > and >=.
It is a theorem for a **common correct declared scale**, not a proof that
the table chose the physical conversion factors correctly. E.g. the
positive factor 0.2777778 also preserves order mathematically if used
consistently, but maps 36 km/h to a wrong physical value. The exact factors
must themselves be independently checked.

Independently typed unit anchors: 36 km/h = 10 m/s (1000/3600 = 5/18),
3 ft = 9144/10000 m (1 ft = 381/1250 m), 35 cm = 35/100 m. These are
exact declared identities, with strict and inclusive boundary tests.

A finite rational interval is nonempty exactly when lower < upper, or
the endpoints are equal and both closed. If unequal, their rational
midpoint lies in its interior; if equal, that one point is available only
when both ends include it. If reversed, it contains no point. Positive
scaling preserves this validity as well as point membership, including
open/closed equality at each endpoint.

For a valid interval I with lower L, upper H, threshold T, the universal
endpoint conditions are:

| Query | Every point satisfies it (support) | Every point satisfies its complement (refutation) |
|---|---|---|
| x < T | H < T, or H = T and H is open | L >= T |
| x <= T | H <= T | L > T, or L = T and L is open |
| x > T | L > T, or L = T and L is open | H <= T |
| x >= T | L >= T | H < T, or H = T and H is open |

For x < T, the sufficient side follows from the upper bound. If H = T
and H is closed, that included endpoint is a counterexample. If H > T,
either the valid singleton H or a rational point strictly between
max(L,T) and H is a counterexample, regardless of endpoint openness.
The same argument gives the inclusive upper comparison (H = T is now
allowed), and reflection gives both lower comparisons. Refutation of
one comparison is universal entailment of its logical complement,
not failure to find universal entailment. For a nonempty interval the
query and complement cannot both hold of all its points, because it
has a witness. Separate valid measurements can entail opposite signs;
the outer disjunction per sign does not discard either.

The standalone Lean 4.19.0 file
[`ExactUnits.lean`](../../prototypes/exact_units_contract/ExactUnits.lean)
machine-checks the cross-product scaling equivalences for arbitrary
positive denominators and scales, interval validity and membership
preservation, **preservation of the endpoint support/refutation
formulas**, dimension+validity applicability, absence of sign when
inapplicable in the model, and extensional evidence aggregation.
It checks the three independently stated conversion identities and
rejects the rounded speed identity. Reordering or duplicating observations
does not alter their membership or thus the applicability and both-sign
predicates. The mathematical endpoint-denotation argument above explains
why the formulas implement universal entailment over rational intervals;
that denotation-equivalence argument and the actual Prolog implementation
are not a machine-checked refinement theorem. The Lean model uses
abstract admissibility; the runtime rejects an entire invalid batch rather
than collecting partial signs from its valid rows.

## Native and executable correspondence

The isolated runtime is checked against a Python stdlib Fraction oracle.
The oracle independently partitions each nonempty interval at the
threshold, uses included endpoints and rational midpoints of consecutive
cuts as representatives, and evaluates the original comparison at those
points. That is sufficient for a single threshold because its truth is
constant within each open cell. It does not reimplement the Prolog endpoint
decision table. The runner checks every ordered answer by ID, rejects
zero/multiple answers and incomplete output, and tests prebound results
and non-ground/cyclic inputs directly. It also checks malformed rows after
both signs are already established.

SWI-Prolog 9.2.9 and Lean 4.19.0 replay results: 3,020/3,020 fixed synthetic
cases agree, including inverse-unit queries and the anchors on each side
of the strict/inclusive boundary by 1/1000000000 in query units, all finite
endpoint combinations, zero/negative exact arithmetic premises,
invalid empty intervals and dimensions, duplicate/permuted conflicting
observations, and empty observations. Each of six deliberately wrong,
runnable Prolog copies is compared through the **same** entry point and
the same cases. Their nonzero mismatch counts are mistakes in the fixture
suite, not measured corpus error rates:

| Mutant | Mismatches / 3020 | Example |
|---|---:|---|
| Rounded floating speed scale 0.2777778 | 200 | 36 km/h > 10 m/s wrongly supported |
| Decimal cm float 0.01 | 25 | 35 cm > 0.35 m wrongly supported |
| Missing dimension guard | 3 | feet compared to m/s |
| Missing nonempty guard | 434 | reversed interval returns a sign |
| Always silent | 1609 | an exact false comparison becomes unknown |
| Last occurrence wins | 32 | erases conflict or depends on order |

The runtime processes for the mutants exit successfully with all case
rows; the *contract comparison* detects the mismatches, rather than
counting process crashes as violations. The Lean theorem trying to
establish the rounded conversion identity is separately rejected
with exit 1 and a false-proposition diagnostic. Its valid separate
inequality theorem checks with exit 0.

Native Lean axiom output is checked exactly: eleven scaling/admissibility
theorems report `propext, Quot.sound`, three invalid/admitted-membership
statements report no axioms, and four concrete identity/violation theorems
report `propext`. No new axiom, admission or `sorry` is used in the accepted
source. The failed deliberately false source is not accepted. The
runner copies sources and saves all fixture inputs, oracle results,
mutants, stdout/stderr, tool versions, exit statuses, and hashes to an
absent output directory.

Replay from the repository root (an absent output directory is required):

```sh
python3 prototypes/exact_units_contract/run_pilot.py \
  --swipl swipl --lean lean --out /tmp/new-exact-units-receipt
```

Only synthetic data is exercised, never the locked amount/length samples.
The exact native arithmetic proof and finite runtime-oracle comparison
are separate evidence: the latter does not prove source-to-Lean lowering,
all Prolog evaluations, parse correctness, occurrence identity, or any
semantic claim about real-world quantities. A general lowering contract,
source interpretation and qualified tolerance policies need separate
review. No loader, registry, CI workflow, existing grammar, or default
changes in this slice.
