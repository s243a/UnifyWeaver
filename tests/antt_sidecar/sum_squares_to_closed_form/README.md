# Experimental standalone AnTT prefix sum-of-squares proof fixture

**Research-only.** A separate hand-written fixture, not a generator profile or
trusted theorem admission. No production/CI changes. This follows the triangular
closed-form fixture with a polynomial of degree three, still using the opaque
Model interface. The model is an unbounded unary natural recurrence with
public base and successor equations. The target theorem is

```text
sum_squares_six : (n : ℕ) → six * sum_squares_to n ≡ n * suc n * suc (two * n)
```

where `six = two * suc two`. The expression avoids division. It describes the
sum of the squares of the positive integers up to and including n (zero at n=0),
not the Rattle list-of-i64-and-seed shape.

The base uses the exported base equality. For the successor write m=n+1,
k=n+2, a=2n+1. The proof uses ordinary Nat path combinators and the following
identities:

1. a+k=3m; expand the left using suc-add and the right using suc-mul.
2. 2a+2k=6m; commute k*2, factor two by distributivity, use (1).
3. n*a+6m=k*(2m+1); rewrite 6m with (2), expand in reverse by
   distributivity, and compute successors (k=n+2 and 2m+1=a+2).
4. 6m²+n*m*a=m*(n*a+6m)=m*k*(2m+1); factor m and use (3).
5. Distribute six in the model's public successor equation, apply the inductive
   hypothesis, and use (4).

No unfolding outside Model, and no theorem about compilation. The local
ProofConsumer uses the public theorem; Consumer uses only the exported equation
proofs. The standard-library lemmas and definitions come from upstream
anthropics/rattle 3237c1496bb7566637d2bacf51c67d8c984d4e56,
antt/lib/src/Nat.antt blob 529ec35a331dd934800bf4c7e01a08322fc7eae5.

Controls each replace one source module in a separate complete package:
`omitted_induction.antt` and `wrong_formula.antt` replace ClosedForm (respectively
using the base equation where an inductive hypothesis is needed and changing
the claimed formula, false at n=1); `opaque_consumer.antt` replaces Consumer
(attempt to prove the base by reflexivity without Model's public lemma). These
are intended to fail the respective proof obligations, not parser/setup.
The source.pl oracle uses just the specific ground nonnegative integer input
and plain output variable mode; finite tests do not prove all Prolog behaviour.

```sh
python3 tests/antt_sidecar/sum_squares_to_closed_form/verify.py --static-only
python3 tests/antt_sidecar/sum_squares_to_closed_form/verify.py \
  --parser /path/to/pinned/maraca-pl/prolog/antt_syntax.pl
```

The first command checks exact source mutations and finite Python arithmetic,
not the emitted AnTT, SWI or Maraca. The second adds SWI source oracle and
Maraca grammar validation (syntax only). Native validation is separate:
use each complete package's own fresh absolute ANTT_CACHE_DIR and sibling
exact pinned std library, `antt check --no-cache -j 1 --arena-nodes 500000
--process-memory 1536MiB src`. Also elaborate the positive package into a
fresh cache and use `antt-core --kernel proved` on the exact core modules and
dependencies; replay exact printed positive core and mutated core proofs
(omitted/wrong induction or wrong endpoint). No native proof verdict is asserted
until a receipt records those outcomes. Native fast and proved checkers share
upstream infrastructure. No proof of source-to-core fidelity, general module
privacy, Prolog semantics or termination, i64 overflow safety, ABI, WAM,
compiled machine code, resource limits, or trusted admission.
