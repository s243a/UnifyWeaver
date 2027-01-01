# Experimental standalone AnTT triangular closed-form proof fixture

**Research-only.** A separate fixture, not a generator profile or trusted theorem admission.
No production/CI changes. Requires the prior sum_to_nat profile; the copied Model,
old Consumer and project JSON exactly match its golden source. Lib adds two module
declarations. The new public theorem has type

```text
sum_to_twice : (n : ℕ) → two * sum_to n ≡ n * suc n
```

This expresses the triangular-sum closed form without division. It is proved
structurally on unary naturals. The base rewrites the public base equation.
For the successor step, write S = sum_to(n), m = suc(n). The path chain is:

1. two * sum_to(m) = two * (m + S), from Model's exported successor equality.
2. = two*m + two*S, by distributivity.
3. = two*m + n*m, by the inductive hypothesis.
4. = (m+m) + n*m, by two-mul.
5. = n*m + (m+m), by commutativity.
6. = (n*m + m) + m, by associativity.
7. = (m*m) + m = m*suc(m), by suc-mul and definitional computation
   (std.Nat multiplication recurses on its second argument).

The proof uses only public Model equations, not unfolding. The separate local
ProofConsumer imports and applies the closed-form theorem. The standard library
names and operations were checked against upstream anthropics/rattle
3237c1496bb7566637d2bacf51c67d8c984d4e56, antt/lib/src/Nat.antt blob
529ec35a331dd934800bf4c7e01a08322fc7eae5.

Controls each overwrite only positive/package/src/ClosedForm.antt in a separate
copy: omitted_induction supplies the base equation where the inductive hypothesis
is needed; wrong_formula changes the asserted endpoint to n*n, false at n=1.
Both should fail at the intended theorem type-checking obligation, not parsing
or setup. The finite source oracle checks only trusted Prolog inputs; grammar
validation is not proof checking. Run from the checkout:

```sh
python3 tests/antt_sidecar/sum_to_closed_form/verify.py \
  --parser tests/rattle_check/maraca-pl/prolog/antt_syntax.pl
```

For native checking, each complete package must use its own fresh absolute
ANTT_CACHE_DIR and sibling exact pinned std library. Use `antt check --no-cache
-j 1 --arena-nodes 500000 --process-memory 1536MiB src`. Separately elaborate
positive to fresh cache and check with `antt-core --kernel proved` and the
complete checked module dependencies. See native receipt if available; this
source fixture by itself makes no native proof verdict. No proof of
source-to-core fidelity, no trusted theorem admission, no claim about
Prolog semantics, runtime termination, machine arithmetic, ABI, WAM,
compiled code, resource usage, or all modules' visibility guarantees.
