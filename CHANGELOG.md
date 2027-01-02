# Changelog

All notable changes to UnifyWeaver will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **A caught error is a copy on the Rust WAM target.** `throw/1` gave the catcher the
  program's own variables, so `catch(throw(w(B)), w(A), true), A = 1` bound `B` too, and some
  catchers ran the program out of stack. Both machines give a copy now, and `throw(_)` is an
  instantiation error. See `docs/reports/wam_rust_throw_copy.md`.
- **The Rust WAM target has the other arithmetic functions.** `X is max(2, 3)` failed
  without an error, and so did `min`, `sqrt`, `floor`, `round`, `^`, `rem`, the bit
  operators, `pi` and about 40 more. Both machines give SWI-Prolog's results now, and a
  result that is undefined, such as `sqrt(-1)`, fails. See
  `docs/reports/wam_rust_arithmetic.md`.
- **The shared WAM compiler emits a constant aggregate template.**
  `findall(x, p(_), L)` gave the first arguments of the answers in place of
  `[x, x]`, and `aggregate_all(sum(5), G, S)` added them up, because the constant
  was never put in the register that is collected. Measured right now on C++, F#,
  Haskell, JavaScript, Python and Rust, and in part on C, Elixir, Go, R, Scala and
  WAT, where older faults are left. See `docs/reports/wam_constant_template.md`.
- **`call/N` and `catch/3` give every answer on the Rust WAM target.** Both machines
  kept only the first answer of the goal, so `G = p(X), call(G)` inside `findall/3`
  collected one, and a conjunction under `call/1` could not retry its left side. A
  deep recursion through them no longer runs out of stack. See
  `docs/reports/wam_rust_call_catch_answers.md`.
- **A failed goal no longer stops the heap-cell machine of the Rust WAM target.**
  With `UW_WAM_CELLS=1`, `ignore(G)` could end the program with a panic when `G`
  failed after it had made a choice point. So could `\+`, if-then-else and a
  disjunction under `call/N`, and `include/3`, `exclude/3` and `partition/4`. The
  argument registers still pointed to cells that were gone. See
  `docs/reports/wam_rust_failed_goal.md`.
- **Integers and floats stay apart in arithmetic on the Rust WAM target.**
  `X is 2.0 * 1.5` gave `3` and gives `3.0` now, and integers past 2^53 keep all
  their digits. `//` and `mod` take integers only. A float is written as SWI-Prolog
  writes it, `3.0` and not `3`. An integer result past 64 bits became the largest
  64-bit integer; now the evaluation fails, as for a division by zero, and an
  `aggregate_all/3` of such an expression fails too and leaves no answer out. See
  `docs/reports/wam_rust_number_types.md`.
- **Two different numbers are different on the Rust WAM target.** `1.0e-17 = 0.0`
  succeeded, because floats less than 2.2e-16 apart were taken for equal, and
  `X is 1.0e-17` gave 0. `0.1 + 0.2` is no longer the same term as `0.3`, and `0.0`
  and `-0.0` are two terms, as in SWI-Prolog. See
  `docs/reports/wam_rust_exact_floats.md`.
- **An aggregate fills in a result that is known in part on the Rust WAM
  target.** `findall(X, p(X), [1|Rest])` failed, because the result was compared
  with the answers and not unified. The same holds for `bagof/3`, `setof/3` and
  `aggregate_all/3`. See `docs/reports/wam_rust_aggregate_result.md`.
- **A term in a clause head reaches the caller on the Haskell WAM target.** With
  the fact `c(g(1))`, `c(T)` left `T` unbound, and so did every predicate that
  returns a term or a list through its head, such as `append/3`. An aggregate now
  keeps what is inside its answers, and two answers share no variable. `member/2`
  looks at every item of the list, not only at the first. When the goal of
  `catch/3` fails, the clause goes back into its own earlier goals; it could end
  the query with success before. See `docs/reports/wam_haskell_head_terms.md`.
- **`catch/3` and `call/N` work under `findall/3` on the Elixir WAM target.**
  `findall(X, call(p(X)), L)` and `findall(X, catch(p(X), _, true), L)` had no
  answer when the clauses of `p/1` run in parallel, and
  `findall(X, (p(X), catch(q(X), _, true)), L)` ended with an Elixir error. The
  goal of a `call/N` or `catch/3` lost the way back to the `findall/3`. Outside
  `findall/3` a goal that failed lost the alternatives before it, and after a
  builtin goal, as in `catch(X > 1, _, true)`, the rest of the clause did not
  run. A `catch/3` that has ended no longer takes an exception of what comes
  after it, and an exception keeps the answers that a `findall/3` around the
  `catch/3` has. `call(!)` no longer cuts the clause that it is in. A variable
  in a list that a builtin or `findall/3` has made keeps its value in
  `throw/1`, `copy_term/2` and the solutions of a `findall/3`, and the free
  variables of two solutions are no longer the same one.
- **The name of a term is an atom on the Haskell WAM target.** A structure was
  stored under `g/1` and the atom under `g`, so `functor(g(5), N, _), N == g`
  failed, a term built with `=../2` or `functor/3` was not the one in the source,
  and `catch/3` found neither the clauses of a goal with arguments nor the errors
  of the runtime. See `docs/reports/wam_haskell_term_names.md`.
- **Side effects under `findall/3` keep their order on the Elixir WAM
  target.** With `findall(X, (p(X), write(X)), L)`, or a `write/1` in a
  predicate that a clause of `p/1` calls, the text came out in the order in
  which the parallel clauses got there, and a `call/1` or `catch/3` after
  `p(X)` could end the query with an error. The check that decides what may run
  in parallel only looked at the goals of the clause itself. It now looks into
  if-then-else, negation, the goals that a builtin is given and the predicates
  that are called. Only what it knows to be free of effects may run in parallel:
  a goal that is only known at run time, a predicate without clauses and a
  builtin that is in no list do not. A call also runs its clauses in order when
  a side effect comes after it. A declaration (`parallel`, `order_independent`,
  `parallel_safe`) settles what the check cannot know, but on Elixir and
  Haskell it no longer makes a predicate parallel whose clauses show a side
  effect; a message says so. C# and Go use the check too. Go still runs goals
  side by side when a predicate in them has no clauses here.
- **`T =.. [N, A]` and `functor(T, N, 1)` build the term on the WAM targets.**
  In a clause that proves `T` unbound (`var(T)` or a mode declaration), the
  shared compiler used an instruction that only F# and Haskell have. Rust, Go,
  C, Elixir, Scala and WAT refused the program, and Python, JavaScript, C++ and R
  answered wrongly. They call the builtin now. Python also mixed up the name of
  a term with its name and arity, C had no `=../2`, C++ lost the link to a
  variable that occurs in the list, Scala had neither builtin, and WAT never
  compared the result with what was there. See
  `docs/reports/wam_dynamic_structure_build.md`.
- **A cut after a call under an aggregate works on the Haskell WAM target.**
  With `h(Y) :- q(Y), !.`, `findall(Y, h(Y), L)` gave every answer of `q/1`,
  and counts and sums took them all. A call now runs its clauses in order
  while a cut is still to come, in the clause itself or in one that called
  it. A call inside a `catch/3` goal under `findall/3` could end the query
  without an answer, for the same reason: its clauses ran in parallel where
  they could not reach the aggregate.
- **`findall/3` gives each answer once and in order on the Elixir WAM
  target.** For the facts `p(1). p(2). p(3).`, `findall(X, p(X), L)` could
  give `[3,3,2,2,1]`: the parallel run took the body of an indexed clause for
  one more clause, and it took the answers as the clauses finished, last one
  first. There is now one parallel branch per clause, in clause order. A
  predicate with two clauses no longer forks.
  A clause that ran for more than five seconds also lost its answers without
  an error. There is no time limit now, and an exception in a clause reaches
  the `catch/3` around the `findall/3`.
- **A cut after a call under `findall/3` works on the Elixir WAM target.**
  With `h(Y) :- q(Y), !.`, `findall(Y, h(Y), L)` gave every answer of `q/1`:
  its clauses ran in parallel, and the cut stopped none of the others. A call
  now runs its clauses in order while a cut is still to come, in the clause
  itself or in one that called it.
- **A cut after a call keeps the caller's other answers on the F# WAM
  target.** Backtracking into a call that had returned did not bring back
  its caller's cut barrier, and neither did the end of a `findall/3`, a
  `catch/3` or a call such as `is_lax/2`. A later `!` then dropped choice
  points of the callers, or kept its own. A cut inside the goal of a
  `catch/3` did the same, and a clause that ended in `catch/3`
  ended the whole query there.
- **First-argument lookup keeps every answer on the F# WAM target.** With a
  variable clause beside the constants, the jump to a matching clause worked
  on the caller's choice point, and dropped or changed it. When two clauses
  had the same constant, only the last was found, and the number `3` and the
  atom `'3'` were one key. A predicate whose clauses all start with a structure
  succeeded without running any of them.
- **Second-argument lookup looks at the second argument on the F# WAM
  target.** When the first argument is a variable in every clause, the
  compiler indexes the second one, but the generated code looked up the first.
  If that was a key of the table too, the call went to the wrong clause and
  lost answers. The switches now read the right argument, and the
  one for structures, which tried every clause, uses its table.
- **`catch/3` gives every answer of its goal on the F# WAM target.** Later
  answers of the goal were lost or came back as unbound variables, what the
  recovery bound was thrown away, and a recovery that failed could succeed
  with an answer of the caller. The goal and the recovery now run as calls of
  the same machine, so backtracking goes into them, and a goal that is asked
  for another answer is under its `catch/3` again. A `findall/3` around a
  `catch/3` keeps the answers it has when the goal throws.
- **Goals that are terms run on the F# WAM target.** `call/N` always failed, and
  so did `catch/3` with a conjunction, another control construct or
  `Module:Goal` as its goal or recovery. The WAM text reader also dropped the
  name of a `','/2` term. Such a goal now gives the answers it gives in a
  clause, with a local cut, and `call((fail, 1))` is a `type_error(callable, _)`.
  An aggregate as a term stops with an error, and so does `Module:Goal` for a
  predicate that the project has from another module.
- **`once(G)` and `forall(G, T)` with a variable goal compile on every WAM
  target.** They ran out of stack in the shared compiler.
- **An if-then-else commits to its first answer on the F# WAM target.** The
  commit took one choice point off, whichever was on top. When the condition
  had left one of its own, the else branch ran as well: `( q(X) -> A ; B )`
  could give both. A `\+` cut the whole clause, and so did a cut in a
  condition. Each now goes back to the choice points there were before
  (`get_level` / `cut`, as on Haskell, Python, Go and others).
- **F# lowered functions (`emit_mode(functions)`) give every answer.** When
  a goal after a call failed, the call was not asked for its next answer,
  and reaching a second clause could crash; a predicate with a plain `!`
  could not be generated at all. A lowered function now runs a clause up to
  its first call and hands over to the run loop there, with the choice
  point for the next clause in place. Calls made by the run loop now enter
  lowered functions too.
- **`findall/3` over if-then-else code on the Elixir WAM target.** The
  parallel run took every label of a predicate for a clause, so it ran the
  arms of an if-then-else, a disjunction, `\+` or `once/1` on their own: a
  wrong list or a crash. Such a predicate now runs in order. So does a call
  inside a condition, or after a goal with answers left.
- **`else if` chains work on the Elixir WAM target.** An if-then-else,
  disjunction or negation that is the last goal of an else-arm or a right
  arm ends where the one around it ends. The lowered code stopped there, so
  `( X =:= 1 -> Y = a ; X =:= 2 -> Y = b ; Y = c )` ended without an answer
  for every arm but the first.
- **A clause's `!` stops its later clauses on the Haskell, Elixir and
  Scala WAM targets.** The three runtimes measured the cut barrier at
  `allocate`, after `try_me_else` had already pushed the choice point of
  the next clause, so `p(Y) :- !, Y = a.` still went on to `p(c).` The
  barrier is now the choice-point height at the call. Elixir and Scala
  give an if-then-else, `\+` and `once/1` a barrier of their own, so a
  cut inside a condition and a failing negation no longer reach the
  clause. Lowered functions and parallel clause forking leave a
  predicate alone when one of its cuts can stop a later clause.
- **`aggregate_all/3` works inside a branch or another aggregate on the C++,
  JavaScript, Go, Python, R, Haskell, F# and Rust WAM targets**, and on Elixir
  except that a parallel aggregate repeats answers. `( aggregate_all(count, G,
  N), N > 0 -> ... ; ... )` always took the else branch, because the aggregate
  was a call to a predicate that only Rust has. `bagof/3` and `setof/3` work
  there too on C++ and JavaScript, and without free variables on Go and Rust.
  C and Scala still have no count, sum, max or min, and WAT has those but no
  lists.
- **`aggregate_all(sum(X * 2), G, S)`, and `max/1` and `min/1` of an
  expression, are evaluated for each answer** on the same targets and WAT. Sums,
  maxima and minima of integers are exact on C++, Go, Python, Haskell, Elixir
  and Rust.
- **`findall/3` over a predicate with three clauses or more on the Haskell WAM
  target** gives its answers in the order of the clauses, also with another
  aggregate in its goal, and no longer counts answers twice after a goal that
  has another answer, or more than the first in a condition, `once/1` or `\+`.
- **`bagof/3` and `setof/3` group by the result of a `findall/3` or other
  aggregate in their goal**, unless `^/2` has it, on C++ and JavaScript, and on
  Rust's cell engine.
- **An aggregate that a WAM target cannot run is an error when it is compiled**
  (`unsupported_aggregate`), not a goal that always fails: a cut or a variable
  as the goal, `max(X, W)`, and `bagof/3` and `setof/3` on Python, Haskell, F#,
  WAT, Lua, Kotlin and CIL.
- **Cross-target sweep: PutStructure A-register bind-through
  (M139/M140 class) fixed in Go, Scala, Kotlin, Haskell, C, and WAT.**
  After the Rust P4 fix, behavioral probes through every other
  target's real project writer and toolchain found the same ancestral
  defect in six runtimes: put_structure (and sometimes put_list)
  bound the target register's old occupant to the freshly built term,
  so any clause shaped `p(X, ...) :- q(f(X), ...), use(X)` created a
  cyclic term `X = f(X)` and wrong-failed (in C the bind was also
  UNTRAILED — a backtracking corruption hazard). The fix everywhere:
  condition the bind-through on the register class (A registers are
  argument staging and never bind; X/Y keep the top-down
  structure-chaining placeholder bind). Kotlin additionally had a
  put-as-get defect (put_structure/put_list routed through the
  get-style `beginStructure`, wrong-failing on any stale constant
  occupant — fixed with a write-mode `beginStructurePut`) and gained
  `==/2`/`\==/2` builtin arms. C++, LLVM (M140 regression-verified),
  F# (cycle-check-guarded), and Rust are clean; class 2 (non-atom
  list heads, the Rust P5 put_list bug) is clean on all probed
  targets; ILasm is blocked by a newly pinned structural defect
  (cross-predicate calls resolve against the local label table and
  self-loop); Python/Lua/R/Clojure/Elixir probes are pending (agent
  quota). Full verdicts, per-target evidence, verification
  methodology, and side findings (missing `==/2` in C/Haskell, the
  Kotlin env-restore defect, an F# theoretical aliasing divergence)
  in `docs/reports/wam_bindthrough_cross_target_sweep.md`. New
  regression test `tests/test_wam_go_bindthrough.pl`; gated by the
  cross-target conformance suite (go/scala/haskell/c/wat) plus
  per-target suites. SWEEP COMPLETION: the five pending script
  targets are now probed — Python, R, Clojure clean (guards already
  present; R uses the F#-style cycle check), **Lua BUGGY and fixed**
  (the worst variant: no register-class guard AND no deref, so the
  bind-through clobbered already-bound variables too; fixed in
  `push_built_term` with guard + deref, gated by the Lua generator
  suite 37/37 + lowered ite/t4/t5), Elixir interpreter mode BLOCKED
  (structurally cannot cross-call — module-local label maps; lowered
  mode clean on both classes). Also fixed from the side findings:
  **missing `==/2`/`\==/2` in the C and Haskell runtimes**
  (fail-closed class-7 gap; C gains a read-only
  `wam_term_strict_equal` traversal, Haskell `derefDeep`-based
  BuiltinCall arms — both verified against the previously confounded
  probe batteries and the conformance gate). Newly filed: Lua
  Y-registers not frame-local, Elixir interpreter cross-call defect,
  Clojure lowered numeric-literals-as-atoms defect, Elixir lowered
  `==/2` gap.
- **`select/3` takes a list that is written in a clause on the F# WAM target.**
  `select(X, [1, 2, 3], R)` had no answer, and neither had a list that clause
  heads build, because only a list made by another builtin was accepted.
  `is_list/1`, and `atom_chars/2` from characters to an atom, had the same fault.
  See `docs/WAM_FSHARP_TARGET.md`.
- **An answer of `findall/3` is whole on the F# WAM target.** `findall(X, X = [3,
  1], L)` left a variable in `L`, because only the outermost term of an answer was
  kept when the goal was undone. Two answers could share a variable, and a template
  with a term in a term, such as `findall([X, Y], G, L)`, was not compiled. The same
  holds for `aggregate_all/3` with `bag/1` and `set/1`, and `copy_term/2` lost what
  was bound inside its term. A cyclic term in an answer is now an error. See
  `docs/WAM_FSHARP_TARGET.md`.
- **Parallel branches of the F# WAM target have registers of their own.** The
  clauses of a goal that run at the same time, in an aggregate or a negation, wrote
  into one register array, so now and then an answer was wrong.
- **Very large clauses keep their variables on the F# WAM target.** Register X101 had the
  number of Y1, so a clause with more than 100 temporary variables, such as one with 49
  calls that each bring a new variable, had no answer or a wrong one, without an error. A
  predicate with 100 arguments or more had the same fault, and a large aggregate template
  was refused. Each register has a number of its own now. See `docs/WAM_FSHARP_TARGET.md`.
- **The standard order of terms holds for lists on the F# WAM target.** `compare/3`,
  `@</2`, `sort/2`, `msort/2` and the set of an aggregate ordered a list by how it
  was made, so a list that a clause builds and the same one from `append/3` were
  different, and they did not see what is bound inside a term. `==/2` of two cyclic
  terms ended the program with a stack overflow. Two cyclic terms with no first
  place where they differ have no order, which is now an error. See
  `docs/WAM_FSHARP_TARGET.md`.

### Added
- **WAM Rust target: maplist family, atomic_list_concat, char_type
  (parity P5 — closes the builtin ledger).** Built on the P4
  meta-call machinery (`call_goal_value` + per-element first-solution
  commit): `maplist/2..5` (unbound list arguments unified with
  fresh-variable lists), `include/3`, `exclude/3` (trial calls,
  bindings unwound per element), `partition/4`, `foldl/4`, `foldl/5`
  (accumulator threaded through fresh variables). Plus
  `atomic_list_concat/2`, `atomic_list_concat/3` (join + split modes;
  empty-separator split rejected), and `char_type/2` (+Char mode:
  alpha/alnum/csym/csymf/space/white/punct/graph/ascii/upper/lower/
  end_of_line/newline, parameterized digit(W)/to_lower/to_upper/
  upper(L)/lower(U)). 7 new cargo-built tests (28 total), incl.
  compiled-predicate paths calling user-defined goals per element
  through label sub-runs.

### Fixed
- **WAM Rust target: put_list never completed lists with non-atom
  heads (latent).** `set_heap_or_list` keyed list-completion on the
  head cell being a non-placeholder *atom*, so a literal list whose
  first element was an integer/float/compound (e.g.
  `maplist(double, [1,2,3], L)`) never materialised — the second
  value fell through to a plain heap push and the register kept the
  put_list scratch marker (`Integer(0)`). All earlier list tests
  happened to use atom heads. List mode is now identified by the
  tail sentinel at marker+1, independent of the head value. Exposed
  by the P5 maplist tests; all existing suites pass unchanged.
- **WAM Rust target: ISO catch/3, throw/1 and succ/2 (parity P4).**
  Completes the F#-parity control-flow milestone. Mechanism (mutable
  WamState in place of F#'s exception + immutable-snapshot design): a
  `thrown_ball: Option<Value>` field set by `throw/1`; the run loop
  treats a failing step with a ball in flight as an abort (no
  backtracking — alternatives are discarded until a catch consumes the
  ball); `catch/3` snapshots regs/trail/heap/stack/choice-point depth,
  meta-calls the goal (builtin dispatch first, then labelled-predicate
  sub-run — the negation architecture), and on a ball restores the
  snapshot, unifies the catcher (rethrowing on mismatch for an outer
  catch), and runs the recovery goal. First-solution semantics, like
  the F# port. Since the shared WAM compiler emits these as
  Call/Execute (no `is_builtin_pred` entry), the Call and Execute arms
  gained an ISO meta-builtin fallback (`is_iso_meta_builtin`,
  mirroring F#'s `isIsoMetaBuiltin` routing) — which also delivers the
  previously deferred bidirectional `succ/2`. 8 new cargo-built tests:
  matching/non-matching catchers, propagation through nested predicate
  calls, nested catch rethrow, transparency without a throw,
  plain-goal-failure, and succ both modes + edge cases.

### Fixed
- **WAM Rust target: PutStructure bound A-register old occupants
  through to the new cell (M139/M140 bind-through class, latent).**
  Building a goal structure into an A register whose old occupant was
  a still-live variable (e.g. `p(X) :- catch(member(X, L), ...)` —
  X in A1, then the goal structure built into A1 with X as an
  argument) bound X to the structure's own heap cell, creating a
  cyclic term (`X = member(X, L)`) on which `deref_heap` recursed to
  stack overflow. Same defect class the LLVM target fixed in M140;
  same fix: the bind-through (needed for top-down structure chaining
  placeholders, which only live in X/Y registers) is now conditioned
  on the register class — A registers are argument staging and never
  bind. Exposed by the catch/3 tests; all existing suites pass
  unchanged.
- **WAM Rust target: builtin parity sweep (F# parity campaign P3).**
  New `execute_ext_builtin` dispatch tier closes the largest
  builtin-coverage gap vs the F# target — every op below was already
  emitted as `builtin_call` by the shared WAM compiler and previously
  failed closed at runtime:
  - **Term ordering**: standard order of terms (`term_compare`:
    Var < Number < Atom < Compound; numbers by value, lists cons-wise,
    compounds by arity/name/args) shared by `@</2 @=</2 @>/2 @>=/2`,
    `compare/3`, `sort/2` (dedup), `msort/2`, `keysort/2` (stable).
  - **Unification tests**: `\=/2` (trial-unify + unwind), `\==/2`.
  - **List utilities**: `memberchk/2`, `last/2`, `nth0/3`/`nth1/3`
    (bound-index deterministic + unbound-index enumeration),
    `numlist/3`, `delete/3`, `select/3` (full enumeration),
    `sum_list/2`/`sumlist/2`, `max_list/2`, `min_list/2`.
  - **Integer relations**: `between/3` (bound check + enumeration),
    `plus/3` (all three modes).
  - **Atom/string text ops**: `atom_length/2`, `string_length/2`,
    `atom_concat/3`/`string_concat/3` (concat + split-mode
    enumeration over a bound third argument), `char_code/2`,
    `atom_chars/2` (both directions), `atom_string/2`,
    `string_to_atom/2`, `upcase_atom/2`, `downcase_atom/2`,
    `atom_number/2` (both directions), `ground/1`.
  The nondeterministic builtins use the established
  ChoicePoint/BuiltinState resume protocol (shared attempt methods
  called from both first dispatch and `resume_builtin`). New
  `tests/test_wam_rust_builtin_parity.pl`: 13 cargo-built tests —
  four compiled-predicate paths (between/select/nth enumeration and
  atom_concat split through real WAM emission + backtracking) plus
  direct dispatch coverage for the deterministic families. Deferred,
  noted for the campaign ledger: `succ/2` (not emitted as a builtin
  by the shared compiler; needs a shared-table entry or a Call-arm
  builtin fallback), `catch/3`/`throw/1` (own milestone — needs
  catcher-frame machinery like F#), `char_type/2`,
  `atomic_list_concat`, `maplist` family.
- **WAM Rust target: reverse-CSR child index reader (parity campaign
  P2).** New `csr_child_index(true)` project option emits
  `src/csr_fact_source.rs`: a `CsrLookupSource` over the binary
  reverse-CSR artifact built by `build_reverse_csr_artifact.py`
  (format `unifyweaver.reverse_csr.v1`: key-sorted 16-byte index
  records binary-searched in memory + positioned reads on the values
  file — the F# `csr_reader.fs.mustache` shape). It implements the
  existing `LookupSource` trait, so registering it under
  `"category_child/2"` makes the bidirectional kernel's child
  accessor use it automatically (`resolve_edge_accessor` prefers a
  lazy source over the eager reverse-derived table), with intern↔raw
  id translation via the same `build_lazy_int_maps` machinery as the
  LMDB lazy path. No new crate dependencies (minimal manifest field
  extraction; the manifest is machine-written). `sorted_array` index
  backend only — `lmdb_offset` is rejected explicitly (port from the
  C target's `wam_reverse_csr_load_lmdb_offset*` if needed). E2E test
  writes a struct-packed artifact containing an asymmetric child edge
  absent from the parent table and asserts a path that exists only
  via that edge — decisive proof the kernel consults the CSR source
  rather than the derived reverse index.
- **WAM Rust target: bidirectional ancestor kernel (F# parity port,
  P1 of the Rust-F# parity campaign).** `kernel_mode(bidirectional)`
  upgrades a detected `category_ancestor` kernel to the 5-ary
  `bidirectional_ancestor` interface
  (`Pred(Cat, Root, TotalHops, ParentHops, ChildHops)`), streaming one
  solution per budget-feasible path. Faithful port of the F# kernel
  template (`kernel_bidirectional_ancestor.fs.mustache`): graph
  calibration (dimensionality `D = E[d_child]`, branch ratio
  `b = (E[d²_child]/E[d²_parent]) · routing_correction`, BFS
  `min_dist` from root via child edges) and direction-cost path
  exploration with A*-style lower-bound elimination
  (`cost + min_dist[n]·parent_cost > budget` prunes the branch).
  Costs/budget are f64 configs (`parent_step_cost`/`child_step_cost`/
  `cost_budget`, defaults 1.0/3.0/10.0 matching F# and C); the
  child-direction index is read from a registered `child_pred` source
  (default `category_child`, e.g. the LMDB DUPSORT sub-db) or derived
  once by reversing the eager parent table
  (`ensure_reverse_edge_index`). Runtime additions:
  `register_foreign_f64_config`/`foreign_f64_config`,
  `register_ffi_fact_pairs`. Mirrors the Haskell/F# opt-in upgrade
  shape (`maybe_upgrade_bidirectional`); default emission is
  unchanged (regression-guarded). New
  `tests/test_wam_rust_bidirectional_e2e.pl`: codegen assertions,
  default-mode guard, and a cargo-built execution test with
  hand-checked path enumerations (two pure-parent paths; a mixed
  child+parent route that exists only because the A* bound prunes the
  upward detour; unreachable-root failure). The benchmark harness
  (`main.rs.mustache`) gained a `{{#bidirectional_kernel}}` branch:
  calibration hoisted out of the seed loop, per-seed direction-weighted
  power mean (F# `effectiveDistanceWeighted`); first numbers in
  `docs/reports/wam_rust_bidirectional_kernel_synthetic_bench.md`
  (tuple_count parity with the upward-only kernel at 1k/10k; ~6.5×
  query cost at 10k — the price of enumerating both directions).

### Fixed
- **WAM R target (M152): lowered fast path shadowed runtime-asserted
  clauses.** Review finding from the Tn-lowering-vs-fact-sources
  audit: `dispatch_call`/`Call`/`Execute` consulted
  `program$lowered_dispatch` before the dynamic-clause tier, and a
  lowered fn returns TRUE/FALSE definitively — so a predicate lowered
  at codegen that later gained `assertz/1` clauses would have them
  silently invisible. New `WamRuntime$lowered_path_ok` guard skips
  the fast path whenever dynamic clauses exist for the key (the
  interpreter path unions compiled + dynamic correctly). External
  fact sources (LMDB/CSV) were audited SAFE by construction across
  Scala/R/Rust: they compile to CallForeign stubs that fail lowering
  gates (Scala), or the lowered path delegates foreign calls to step
  (R), and runtime-built fact indexes are shared by both paths.
- **WAM Rust target (M151): all-native/kernel projects generated
  uncompilable crates.** The long-standing `test_wam_rust_runtime`
  e2e failure (last item of the campaign ledger's small fixes) was
  not a wrong answer — the generated crate never compiled. Three
  interacting generator defects: (1) `shared_wam_program()` was not
  emitted when no predicate used the shared-WAM strategy, but the
  main template imports/calls it unconditionally (now emits an empty
  stub); (2) FFI-kernel predicates emitted only a `// dispatched via
  CallForeign` comment with no public symbol for library consumers
  (now also emit a self-registering wrapper); (3) the runtime-parser
  era arity-suffix rename (`tc_descendant` → `tc_descendant_2`)
  leaked into foreign-lowered entry points, breaking the documented
  import contract (kernel wrappers now use the bare name; generic
  WAM wrappers keep the suffix).
- **WAM Scala target (M150): any format string containing a space
  wrong-failed its predicate.** `tokenize_wam_line`'s quote-aware
  tokenizer left a residual empty token when a quoted operand was
  followed by the operand comma (`put_constant '~a is ~w!', A1`), so
  the parts list never matched the 3-arg `put_constant` clause and
  the instruction fell to the failing fallback. Empty tokens are now
  filtered. Fixes the pre-existing `builtin_format` failure in the
  runtime smoke (`wam_format_combo/2`).
- **WAM Haskell target (M150): silent lowering failure on an
  uninitialized intern table.** `intern_atom/2` failed silently
  (failed `retract`) when called before `init_atom_intern_table` —
  standalone callers of the exported `lower_predicate_to_haskell`
  API (e.g. the phase-4 suite's `put_structure` test) failed without
  a message for months. Now self-initializing. Also fixed the
  phase-4 `escape_dq` test, whose atom-vs-string `==` comparison
  could never have succeeded. `test_wam_haskell_lowered_phase4` now
  exits 0 with all tests passing (the last ledger "exits false
  despite all-PASS output" mystery).
- **WAM ILasm target (M149): full repair campaign — the target now
  assembles, runs, and executes correctly end-to-end.** All 13
  structural defects documented by the sweep are fixed in the
  generators: `tail.` directive, valid + lazily-invoked per-predicate
  initializers, real IL `Instruction` construction (was C# pseudo-code
  spliced into bodies), indexed label-table stores, top-level type
  emission (Value/WamState were nested inside Program while referenced
  top-level), default ctors for StackEntry/TrailEntry/ChoicePoint,
  receiver-before-argument IL operand order across the step cases,
  `!0` generic memberrefs, real `call`/`deallocate` bodies, run_loop
  merge-point stack balance, List.Add receiver order, `cut_ite`/`jump`
  lowerings (ITE-commit class), and the `var/nonvar/atom/=` builtins —
  with `=/2` doing full unification whose var-var case ALIASES cells
  via a forwarding pointer (the M143 lesson), trailed and dissolved on
  backtrack. Integer constants now pack `(tag<<16)|reg` so
  `put_constant 1` stops decoding as the atom "1". Builtin ids
  harmonized with LLVM's numbering. New gated exec smoke test
  (`tests/test_wam_ilasm_exec_smoke.pl`): all 14 probe legs pass under
  ilasm + mono. Suites: structural 45/45, integration e2e 12/12,
  cross-target consistency 22/22, pipeline script 7/7 (its test 6 was
  failing before this work). Project writers now open output streams
  with `encoding(utf8)` (POSIX-locale safety).
- **WAM Kotlin target (M148): builtin table and ITE commit.** The
  final sweep target (kotlinc 2.1.0). The runtime's `builtin_call`
  case implemented ONLY `=/2` — `var/1`, `nonvar/1`, `atom/1`,
  `is/2`, `=:=/2`, even `true/0` all failed closed, and `cut_ite`
  was registered but had no `step()` case, so a successful ITE
  condition backtracked into the else branch (the M144 bug class,
  fifth target found with it). Added: six type-check builtins,
  `true/0`, `is/2` + the arith comparison family backed by a new
  `evalArith` (numeric leaves + standard binary/unary operators),
  and `cut_ite`/`jump`/`get_level`/`cut` step cases. Var-var
  aliasing was probed CLEAN (no M143 bug). All 15 probe query legs
  now pass; `test_wam_kotlin_target` 9/9.
- **WAM Elixir target (M147): interpreter mode entirely broken; type
  checks missing in all modes.** Round 2 of the cross-target sweep
  (Lua, R, Clojure, WAT: clean) found four layered defects:
  (1) interpreter-mode predicate modules were emitted with raw
  lowercase names (`defmodule WamPred.probe1`) — an Elixir
  `CompileError`, so such projects never loaded (now camelized);
  (2) the WAM compiler emits bare `allocate`, but the converter only
  knew `allocate N`, so it fell to the `{:raw, ...}` fallback and the
  runtime step catch-all turned it into `:fail` — every predicate
  with an environment frame wrong-failed (now `{:allocate, 0}`);
  (3) `cut_ite` and `jump` had no converter clauses or step arms, so
  if-then-else could never commit and a failing then-branch
  backtracked into the else (the M144 bug class; both now
  implemented); (4) the type-check builtins (`var/1`, `nonvar/1`,
  `atom/1`, `integer/1`, `number/1`, `atomic/1`) were absent from
  `execute_builtin` and crashed with `{:unknown_builtin, ...}` in
  every emit mode (all six added). All 12 probe queries now pass in
  both interpreter and lowered modes.
- **WAM Haskell target (M145): ST-mode crash on every if-then-else
  predicate.** The sweep-found known issue: `stepST`'s
  `GetLevel`/`Cut` handlers used raw `writeArray`/`readArray` on the
  register STArray sized `(1, maxRegId=199)`, but their operands are
  Y registers (ids 201+), which live in env frames on the ST path —
  any ITE predicate crashed `runMutableRegs` with an index error
  (the runner the generated default `Main.hs` actually uses). Both
  handlers now route through the env-frame-aware
  `putRegST`/`getRegST`. All 5 sweep probes now pass on both the
  pure and ST runners.
- **WAM Scala target (M146): lowered mode uncompilable with
  `put_variable`.** The sweep-found known issue: the lowered emitter
  emitted a bare `{ val v = ... }` block after a call statement,
  which scalac parses as an argument list to the preceding
  expression (`Unit does not take parameters`) — every
  `emit_mode(functions)` project containing `put_variable Yn, A1`
  failed to compile. Now emitted as `locally { ... }`, forcing
  statement position. Lowered projects compile and the sweep probes
  pass with R=1/R=0 discriminators.
- **WAM ILasm target: builtin opcode table never matched.**
  Sweep round 2 finding: `atom_string/2` arguments were reversed in
  `wam_line_to_cil_literal` for `builtin_call`, so the lookup key
  stayed a string and never matched the atom-keyed
  `builtin_op_to_cil_id/2` table — every builtin compiled to the
  unknown-op fallback and unconditionally failed. Fixed (with an
  explicit op-99 fallback instead of falling through to the `// TODO`
  comment, which produced null instruction slots). NOTE: this is one
  of 14 defects the sweep documented in this target — see Known
  issues; the target does not yet assemble end-to-end.

### Known issues (sweep round 2, 2026-06-11)
- **WAM JVM target: structurally non-executable.** The generated
  assembly is rejected by a real Krakatau v2 assembler: runtime
  emitted as method-less code fragments at class level, predicate
  files lack class headers, instruction operands are lost into `;`
  comments, and the harmful `ldc` catch-all (flagged in
  `docs/WAM_SWITCH_INDEXING_CROSS_TARGET.md`) is confirmed. No engine
  exists to host correctness probes — needs a ground-up
  implementation campaign, not fixes.
- **WAM Rust target (M144): if-then-else never committed.** The
  sweep-found known issue: `cut_ite` was translated to
  `Instruction::NoOp`, so a then-branch failure backtracked into the
  else branch (`( 1 =:= 1 -> R is 1 ; R is 0 )` queried with R=0
  succeeded). The Rust compile path now defaults
  `ite_use_y_level(true)` and the runtime implements
  `GetLevel`/`CutTo` (snapshot/truncate the choice-point stack, with
  the Y-register read going through the env-frame-aware `get_reg`),
  cutting the guard plus any inner condition choice points exactly.
  Legacy `cut_ite` maps to a real single-CP `CutIte` rather than
  NoOp. The lowered emitter accepts the new `get_level`/`cut Yn`
  bytecode (commit consumed by the shared structurer). Pre-existing
  unrelated failure noted: `test_wam_rust_runtime` e2e fails
  identically on unmodified main.
- **WAM C + C++ targets (M143): var-var unification created no
  alias.** Found by a behavioral sweep of 8 targets with the
  M139/M140 probe shapes (Rust, Python, Go, Haskell, F#, Scala
  interpreters: clean). Both runtimes copied one unbound marker over
  the other when unifying two unbound cells, leaving the variables
  independent: `X = Y, X = 1, Y = 2` **succeeded** and
  `X = Y, X = 42, Y =:= 42` failed — in the C++ case in both
  interpreter and lowered modes, since the bug sat in the shared
  runtime (`unify_cells`).
  - **C** (`wam_c_runtime/wam_runtime.h`): the unbound-unbound case
    now installs a `VAL_REF` from one cell to the other's heap slot
    (preferring a heap-resident referent; two non-heap cells keep
    the legacy copy as a last resort).
  - **C++** (`wam_cpp_target.pl` runtime): the cell model has no Ref
    tag and 100+ direct payload-read sites, so instead of a
    forwarding tag the fix records var-var **alias pairs**;
    `bind_cell` propagates a later real value across the alias graph
    (each write individually trailed), and `alias_pop` trail entries
    dissolve pairs on backtrack. All 13 inline trail-unwind loops
    were routed through the alias-aware `unwind_trail_to` (the
    first cut left them raw and segfaulted on backtrack over an
    alias entry).
  - New gated exec regression tests: `tests/test_wam_c_var_alias.pl`
    and `tests/test_wam_cpp_var_alias.pl` (chain, conflict-must-fail,
    3-deep chain, alias-dissolves-on-backtrack).
- **WAM LLVM test harness (M142): integer tag-check in exec-driver
  result reads.** Both integer drivers returned the raw payload of
  the result register — a non-integer result leaked its atom id or
  heap address as a mystery exit code (a test ending in `X = x`
  exited 90, the atom id of `x`), producing two red-herring diagnoses
  during the M138–M141 work. The drivers now deref the result and
  require an Integer tag: wrong tag exits 254 with an explanatory
  message, and predicate failure (255) gets one too.

- **WAM LLVM target (M141): `is_list/1` never succeeded.** The
  follow-up flagged in M140: `builtin_is_list_check` accepted only
  the legacy tag-4 List value, but the engine builds lists as
  `[|]/2` compounds and `[]` as an atom — so `is_list/1` failed on
  every list the engine actually produces, including `is_list([])`.
  Replaced with a proper ISO cons-chain walk: true at the `[]` atom
  (or a legacy tag-4 List), steps through `[|]/2` tails with full
  deref, false for atoms, partial lists (`[a|_]`), and unbound
  variables. Six tests in the new
  `--- M141 is_list/1 cons-chain walk ---` section.
- **WAM LLVM target (M141): duplicate predicate compilation with
  unqualified root specs.** `expand_wam_llvm_project_predicates`
  discovers call targets in qualified form (`user:node/1`), but the
  seen-set dedup compared them against the raw root list — an
  unqualified root (`node/1`) never matched, so the predicate was
  compiled into the merged module twice and `llc` rejected the
  duplicate `@<pred>_switch_N` globals (`redefinition of global`).
  Roots are now normalized to `Module:Pred/Arity` before seeding the
  expansion. Surfaced by `test_sum_float` failing in isolation;
  previously masked by in-suite test ordering.
- **WAM LLVM target (M140): remaining put-instruction bind-throughs**
  — completes the M139 audit. `put_constant`, `put_structure`, and
  `put_list` called `@wam_bind_through_if_unbound_ref(old, val)`
  unconditionally, binding any live unbound variable whose Ref
  remained in the target register when staging an argument:
  `var(X), atom(foo)` bound X to `foo`, `var(X), compound(f(a))`
  bound X to the compound, and the list variant corrupted X the same
  way. The bind-through is **conditional on register class** now:
  A-register writes (index < 16) are pure staging for the next goal
  and never bind the old occupant; X/Y-register writes keep the
  bind-through because top-down structure chaining depends on it —
  `set_variable Xn` leaves a Ref to the parent compound's arg slot
  in `Xn`, and the following `put_structure [|]/2, Xn` binding
  through that Ref is what links the nested cell into its parent
  (e.g. building `[33, 11, 22]` in `test_msort_head`; full removal
  broke it, caught by the suite). `get_list` keeps its bind-through —
  the legitimate write-mode head binding, guarded by a regression
  test. Removing the staging bind-throughs unmasked a deeper bug they
  had been compensating for: **bindings did not follow Ref chains to
  the end**. `X = Y` aliases `cell1 -> Ref{cell2}`, but a later
  `X = 42` wrote 42 into `cell1` — the alias link — leaving `cell2`
  (the cell Y reads) unbound, so `X = Y, X = 42, Y =:= 42` failed.
  Fixed in both binders: `@wam_bind_reg` now follows the Ref chain
  via a new `@wam_last_ref` helper and writes at the chain end
  (one-hop Refs behave exactly as before), and `@wam_unify_value`'s
  bind-through-Ref paths bind at the chain end, alias to the
  partner's chain-end Ref (keeping chains depth-bounded), and
  succeed without writing when both chains already end at the same
  cell (already-aliased vars; writing would self-reference). Six
  tests in the new
  `--- M140 remaining put-instruction bind-throughs ---` section.
  Found but out of scope: `is_list([a])` fails standalone (the
  pre-existing put_list heap-marker-representation limitation).
- **WAM LLVM target (M139): permanent-variable corruption via the
  put-instruction bind-through.** The pre-existing bug noted in the
  M138 test comments: top-level fresh-variable goals mis-executed —
  `var(X), X = done` failed, and `var(X)` followed by `nonvar(X)`
  BOTH succeeded on the same unbound variable. Root cause:
  `put_variable Yn, Ai` places the same `Ref{addr}` into both
  registers, and the later `put_value`/`put_variable` over `Ai`
  called `@wam_bind_through_if_unbound_ref(old_Ai, val)`, which
  either (a) wrote the Ref back into its own cell — a
  self-referential cell that derefs to itself, so `var/1` saw the
  variable as bound and every later unification corrupted — or
  (b) bound the live unbound variable previously occupying `Ai` to
  the incoming value, silently aliasing two unrelated variables
  (e.g. in `var(X), R0 is 1, X = x` the `put_variable` staging `R0`
  bound `X` to `R0`, so `X = x` then failed against `1`). Fixed
  three ways: a self-reference guard in
  `@wam_bind_through_if_unbound_ref` (never store a Ref into its own
  cell), `put_value` is now a pure register copy per standard WAM,
  and `put_variable` no longer binds `Ai`'s previous occupant. The
  remaining bind-through callers (`put_constant`, `put_structure`,
  `put_list`, `get_list`) are unchanged but now protected by the
  self-reference guard. Five regression tests in the new
  `--- M139 put_value Y-reg aliasing ---` section.
- **WAM LLVM target (M138): `@value_equals` call-site audit** — the
  follow-up flagged in the M137 (#2929) review. Three bound-bound
  compare sites used shallow equality where WAM semantics require
  unification, and one equality site inherited the M137 nested-Ref bug:
  - `get_value` now routes its bound-bound case through
    `@wam_unify_value` — `p(X, X)` heads called with unifiable
    compounds like `p(f(A), f(B))` previously failed instead of
    binding `A = B`.
  - `unify_value` (read mode) both-bound case likewise unifies; it
    also never dereffed either side, so Ref-wrapped values compared
    by heap address.
  - `arg/3` with bound A3 now unifies with the extracted argument
    (ISO behavior); the argument slot may hold a Ref the old compare
    saw as an address. `arg(1, h(f(a)), f(a))` previously failed.
  - `sort/2` dedup now uses `@wam_strict_eq` (dedup is `==/2`
    equality — it must not bind, so unification would be wrong):
    duplicate compounds with Ref-stored args survived dedup
    (`sort([f(g(a)), f(g(a))], L)` kept both).
  - `@wam_strict_eq` now derefs via a new `@wam_deref_keep_var`
    helper that stops at the last Ref when the target cell is
    unbound, so variable identity is the cell address: `X == X` is
    true, `X == Y` (distinct fresh vars) is false, and sort/2 keeps
    `f(X)` / `f(Y)` distinct without binding them. Previously every
    unbound var collapsed to the shared `{tag 6, payload 0}`
    sentinel and compared equal.
- **WAM LLVM target: undefined `@wam_dispatch_meta_call` when every
  predicate is fully lowered.** With `emit_mode(functions)` and all
  predicates natively lowered, no bytecode records exist, so the merged
  WAM section — which carries the `@wam_dispatch_meta_call` definition —
  was skipped entirely. The interpreter runtime's `do_call`/`do_execute`
  cases reference it unconditionally, so clang rejected the module
  (`use of undefined value`). Both empty-bytecode short-circuits now
  still emit the dispatch function with empty tables. Fixes the
  previously-failing `test_wam_llvm_lowered_ite_exec`.
- **WAM Haskell target: ITE bodies declined by the lowered emitter
  under `ite_use_y_level` bytecode.** The WAM compiler emits if-then-else
  as `get_level Yn` + `cut Yn`, but the Haskell lowered emitter's
  `supported/1` whitelist and `struct_item/3` only knew the legacy
  `cut_ite` marker, so every ITE predicate fell back to the interpreter
  (`lowered=0`) and the gated exec test's harness referenced lowered
  functions that were never generated. The whitelist now accepts
  `cut(_)`/`get_level(_)`, `struct_item` keeps `cut(Yn)` bare so the
  shared structurer folds it as the commit (its `is_commit/1` already
  accepted that form), and `get_level` is a no-op in the lowered
  if/else. Fixes the previously-failing
  `test_wam_haskell_lowered_ite_exec`.
- **WAM Haskell target: generated-file writes crash under POSIX/ASCII
  locales.** `write_hs_file/2` (and the T4/T5/ITE exec tests' harness
  writers) opened output streams without `encoding(utf8)`; the
  generated modules embed UTF-8 from the runtime templates, so
  `format/3` raised `Encoding cannot represent character` in CI-style
  containers. All writers now open with `encoding(utf8)`, matching the
  LLVM target's writer.
- **WAM Scala target: LMDB cursor-scan (`streamAll`) reflection.**
  `LmdbFactSource.scanCursorAll`/`cursorSeekAndCollectDupSort` looked up
  the lmdbjava cursor method via `getMethod("`val`")` — the Scala
  keyword-escaping backticks were embedded in the *reflective name
  string*, so the lookup (for a method actually named `val`) threw
  `NoSuchMethodException` at runtime. The earlier LMDB tests only used
  ground-key lookups (`Dbi.get`), never the cursor scan, so this never
  fired. Surfaced by running a graph kernel over an LMDB edge relation
  (which enumerates the whole relation via `streamAll`); fixed to
  `getMethod("val")`.

### Added
- **WAM Scala target: LMDB-backed graph kernels** verified end-to-end —
  `kernel_dispatch(true)` composes with an `lmdb(...)` edge fact source so
  a native kernel reads its adjacency directly from LMDB. New gated
  `lmdb_backed_kernel` test in `tests/test_wam_scala_lmdb_runtime_smoke.pl`
  (transitive closure over an LMDB-stored chain), which also covers the
  `streamAll` cursor-scan path the key-lookup tests miss.
- **Cross-target audit: WAM first-argument-indexing instruction handlers**
  (`docs/WAM_SWITCH_INDEXING_CROSS_TARGET.md`). After fixing the Scala
  `switch_on_*_a2` / `_fallthrough` gap, audited all WAM targets for the
  same gap and — crucially — quantified the *actual* correctness impact:
  first-arg indexing is an optimization, so a target that **drops** an
  unhandled switch instruction (Python/Go/Rust/R/Lua) stays correct (just
  unoptimised; confirmed by running `member/2` on the Python target),
  while only targets whose catch-all emits a **harmful** instruction
  (haskell → `Proceed`, elixir main path → `:fail`, wat → `allocate`,
  jvm → `ldc`) actually mis-execute indexed predicates. The doc gives the
  coverage matrix, the drop-vs-harmful classification with file:line
  evidence, and a prioritised fix plan (harmful-catch-all targets first).
- **WAM Scala target: arity-N LMDB fact sources.** The `lmdb(...)`
  fact-source backend, previously arity-2 only, now supports any arity
  ≥ 2: the LMDB key holds arg1 and the value holds args 2..N tab-joined,
  which `LmdbFactSource` splits back into registers 2..N (arity-2 is the
  no-tab degenerate case, unchanged). The codegen handler clause and the
  runtime drop the arity-2 restriction. `tests/test_wam_scala_lmdb_runtime_smoke.pl`
  gains a gated arity-3 end-to-end test (seed `k → a<TAB>b` → query the
  triple).

### Fixed
- **WAM Scala target: LMDB fact source now actually works (Phase S8).**
  The arity-2 `lmdb(...)` fact-source adaptor and its runtime test had
  never been able to run; validating them end-to-end (with `lmdbjava`
  0.9.0) surfaced and fixed several latent bugs:
  - `write_runtime_source/3` placed `WamRuntime` in the program's
    `package` but `GeneratedProgram` imports it from `runtime_package` —
    so whenever the two differ, including the **default options**
    (`…core` vs `…runtime`), the generated project failed to compile.
    All prior tests happened to pass the same package for both, hiding it.
    Now placed in `runtime_package`.
  - The LMDB runtime test's gate (`getenv('SCALA_LMDB_TESTS', "1")`) could
    never be true (`getenv/2` yields an atom, never the string `"1"`), so
    the test was permanently skipped. Gate now keys on the variable's
    presence.
  - `LmdbFactSource` reflection was written against a different lmdbjava
    API: fixed `Env.Builder.open(File, EnvFlags…)` + `setMapSize`/
    `setMaxReaders`, `Dbi.get(Txn, key)` (was `Txn.get`), `Cursor.get`,
    generic-erasure parameter types (`Object`, not `ByteBuffer`), and
    default/unnamed-DB handling; added a configurable `mapSize` (default
    1 GiB). The end-to-end LMDB smoke test (seed → read → query) now
    passes.
  - Documented the JDK 16+ module flags lmdbjava requires
    (`--add-opens java.base/java.nio` and
    `--add-exports java.base/sun.nio.ch`).

### Added
- **WAM Scala target: execution-mode benchmark** — new
  `tests/benchmarks/wam_scala_mode_bench.pl` compares the interpreter,
  lowered (`emit_mode(functions)`), and kernel (`kernel_dispatch(true)`)
  modes on a transitive-closure workload via the generated program's
  `--bench` inner-loop mode. Results + interpretation in
  `benchmarks/wam_scala_mode_bench.md`: the native graph kernel runs deep
  reachability ~4× faster at chain depth 100 and ~9× at depth 300 (the win
  grows with depth), with fixed setup overhead on trivial/shallow queries;
  the lowered emitter is roughly neutral for recursion-heavy predicates
  (its benefit is largest for single-clause inline-deterministic ones).
- **WAM Scala target: hot-path graph kernels (opt-in `kernel_dispatch(true)`)** —
  brings Scala onto the Rust/Haskell/Elixir/Go native-kernel route. The
  shared recursive-kernel detector runs over the predicates; a matching
  predicate is replaced by a synthesized Scala `ForeignHandler` that does
  the traversal natively, bypassing the WAM step loop. The handler builds
  its adjacency map from the kernel's edge relation via a new
  `WamRuntime.collectBinarySolutions/2` enumerator (works for WAM facts
  and fact sources alike). Kernel kinds implemented: `transitive_closure2`,
  `transitive_distance3` (BFS shortest-path distance),
  `transitive_parent_distance4` (target + immediate predecessor + distance),
  `transitive_step_parent_distance5` (target + first hop + parent +
  distance), `category_ancestor` (depth-bounded ancestor search with a
  visited list, `max_depth` from config; parses the visited list via a new
  `WamRuntime.wamListToVector/2` helper), and `weighted_shortest_path3`
  (Dijkstra over a ternary weighted edge relation via a new
  `WamRuntime.collectTernarySolutions/2` enumerator; binds the shortest
  total weight as a float), and `astar_shortest_path4` (goal-directed A*
  over the ternary weighted edges with a heuristic oracle
  (`direct_dist_pred`) and Minkowski dimensionality `f = g^D + h^D`; binds
  the shortest distance as a float). **All seven recognised kernel kinds
  are now implemented**, bringing Scala to full graph-kernel parity with
  the Rust/Haskell/Elixir/Go targets.
  `tests/test_wam_scala_kernels.pl` has structural tests plus gated runtime
  tests asserting kernel-mode and interpreter-mode results are identical
  and correct.
- **WAM Scala target: per-predicate lowered emitter** — brings the Scala
  hybrid WAM to parity with the Haskell/Rust/C++/F#/Go/Clojure targets,
  all of which already shipped a `wam_*_lowered_emitter.pl`.
  - New `src/unifyweaver/targets/wam_scala_lowered_emitter.pl` emits a
    native Scala `lowered_<pred>_<arity>(s, program): Boolean` function
    per lowerable predicate (deterministic clause 1; simple register ops
    inlined, structure/unify ops via new `lo*` `WamRuntime` helpers,
    deterministic builtins via `loBuiltin`).
  - New `emit_mode(Mode)` option on `write_wam_scala_project/3`
    (`interpreter` default / `functions` / `mixed([P/A,...])`), plus a
    global `user:wam_scala_emit_mode/1` hook. The generated
    `loweredEntries` map + `runEntry` try the fast path and fall back to a
    fresh interpreter run on a clause-1 miss, so results are identical to
    the pure interpreter for any boolean query.
  - New `tests/test_wam_scala_lowered_emitter.pl` — structural tests
    (always run) plus gated runtime parity tests that compile the same
    predicates in both modes and assert identical, correct results.
  - Fixed first-argument indexing instructions that were silently
    degrading to `Raw(...)` stubs and breaking the interpreter for some
    predicate shapes, now handled (matching the F#/C/C++/R targets):
    `switch_on_constant_fallthrough` (mixed fact+rule predicates such as
    the factorial/Ackermann/Fibonacci base cases) reuses the
    `SwitchOnConstant` instruction; `switch_on_term_a2` /
    `switch_on_constant_a2` (+`_fallthrough`) second-argument indexing
    (e.g. `member/2`) dispatch on the correct register via a new `reg`
    field on the `SwitchOnConstant` / `SwitchOnTerm` runtime instructions
    (defaulting to 1, so A1-indexed codegen is unchanged).
- **Client-Server Phase 8: Service Tracing** - OpenTelemetry-compatible distributed tracing
  - `tracing(Bool)` option to enable distributed tracing
  - Trace exporters: `otlp`, `jaeger`, `zipkin`, `datadog`, `console`, `none`
  - Trace propagation formats: `w3c`, `b3`, `b3_multi`, `jaeger`, `xray`, `datadog`
  - `trace_sampling(Rate)` for sampling rate (0.0-1.0)
  - `trace_service_name(Name)` for custom service name in traces
  - `trace_propagation(Format)` for context propagation format
  - `trace_attributes(List)` for default span attributes
  - `trace_batch_size(N)` and `trace_export_interval(Ms)` for batch export
  - SpanContext with W3C traceparent header generation/parsing
  - Span management with SpanKind (Server/Client/Producer/Consumer/Internal)
  - SpanEvent support for span events with timestamps
  - Tracer with sampling decision, context extraction/injection, batch export
  - SpanExporter interface with OTLP, Jaeger, Zipkin, Console implementations
  - Helper predicates: `is_tracing_enabled/1`, `get_trace_sampling/2`, `get_trace_exporter/2`, `get_trace_service_name/2`, `get_trace_propagation/2`, `get_trace_attributes/2`
  - Tracing service compilation for Python, Go, and Rust targets
  - 20 integration tests in `tests/integration/test_service_tracing.sh`
  - Documentation updated in `docs/CLIENT_SERVER_DESIGN.md`

- **Client-Server Phase 7: Service Discovery** - Automatic service registration and health checks
  - `discovery_enabled(Bool)` option to enable service discovery
  - Discovery backends: `consul`, `etcd`, `dns`, `kubernetes`, `zookeeper`, `eureka`
  - `health_check(Config)` for health check configuration: `http(Path, IntervalMs)`, `tcp(Port, IntervalMs)`
  - `discovery_ttl(Seconds)` for service TTL in heartbeat
  - `discovery_tags(List)` for service filtering tags
  - ServiceRegistry interface with ConsulRegistry and LocalRegistry implementations
  - HealthChecker with HTTP/TCP health check support
  - ServiceInstance with metadata, health status, and last heartbeat
  - Automatic heartbeat mechanism with TTL-based renewal
  - Graceful deregistration on shutdown
  - Helper predicates: `is_discovery_enabled/1`, `get_health_check_config/2`, `get_discovery_ttl/2`, `get_discovery_backend/2`, `get_discovery_tags/2`
  - Discovery service compilation for Python, Go, and Rust targets
  - 20 integration tests in `tests/integration/test_service_discovery.sh`
  - Documentation updated in `docs/CLIENT_SERVER_DESIGN.md`

- **Client-Server Phase 6: Distributed Services** - Cluster-aware services with sharding and replication
  - Sharding strategies: `hash`, `range`, `consistent_hash`, `geographic`
  - Consistency levels: `eventual`, `strong`, `quorum`, `read_your_writes`, `causal`
  - Partition key routing with `partition_key(Field)` option
  - Replication factor with `replication(N)` option
  - Cluster configuration with `cluster([node(Id, Host, Port)])` option
  - ConsistentHashRing implementation with virtual nodes for all targets
  - ShardRouter with configurable sharding strategies
  - ReplicationManager with write/read quorum support
  - Distributed service validation in `service_validation.pl`
  - Helper predicates: `get_replication_factor/2`, `get_consistency_level/2`, `get_sharding_strategy/2`, `get_partition_key/2`, `get_cluster_config/2`, `is_distributed_service/1`
  - Distributed service compilation for Python, Go, and Rust targets
  - Thread-safe implementations: Python threading.Lock, Go sync.RWMutex/atomic, Rust RwLock/AtomicU64
  - 24 integration tests in `tests/integration/test_distributed_services.sh`
  - Documentation updated in `docs/CLIENT_SERVER_DESIGN.md`

- **Client-Server Phase 5: Polyglot Services** - Cross-language service calls
  - `polyglot(true)` option for cross-language services
  - `target_language(Lang)` option (python, go, rust, javascript, csharp)
  - `depends_on([dep(Name, Lang, Transport)])` for service dependencies
  - ServiceClient class/struct for HTTP-based cross-language calls
  - ServiceRegistry for local and remote service management
  - Automatic endpoint extraction from transport configurations
  - Polyglot service validation in `service_validation.pl`
  - Helper predicates: `get_target_language/2`, `get_service_dependencies/2`, `get_service_endpoint/2`, `is_polyglot_service/1`, `is_valid_target_language/1`, `is_valid_service_dependency/1`
  - Polyglot service compilation for Python, Go, and Rust targets
  - Thread-safe implementations with HTTP clients: Python urllib.request, Go net/http, Rust reqwest
  - 22 integration tests in `tests/integration/test_polyglot_services.sh`
  - Documentation updated in `docs/CLIENT_SERVER_DESIGN.md`

- **Client-Server Phase 4: Service Mesh** - Load balancing, circuit breakers, and retry with backoff
  - Load balancing strategies: `round_robin`, `random`, `least_connections`, `weighted`, `ip_hash`
  - Circuit breaker pattern with `threshold`, `timeout`, `half_open_requests`, `success_threshold`
  - Retry with backoff: `fixed`, `linear`, `exponential` strategies
  - Retry options: `delay(Ms)`, `max_delay(Ms)`, `jitter(Bool)`
  - Service discovery configuration: `static`, `dns`, `consul`, `etcd`
  - Backend pool configuration for load balancing targets
  - Service mesh validation in `service_validation.pl`
  - Helper predicates: `get_load_balance_strategy/2`, `get_circuit_breaker_config/2`, `get_retry_config/2`, `has_load_balancing/1`, `has_circuit_breaker/1`, `has_retry/1`, `is_service_mesh_service/1`
  - Service mesh compilation for Python, Go, and Rust targets
  - Thread-safe implementations: Python threading.Lock, Go atomic operations, Rust RwLock/AtomicI32
  - 61 integration tests in `tests/integration/test_service_mesh.sh`
  - Documentation updated in `docs/CLIENT_SERVER_DESIGN.md`

- **Client-Server Phase 3: Network Services** - TCP and HTTP transport support
  - TCP transport for network socket communication (`transport(tcp(Host, Port))`)
  - HTTP/REST transport for web API endpoints (`transport(http(Endpoint))`)
  - JSONL protocol for TCP services (streaming JSON lines)
  - JSON protocol for HTTP services (REST API style)
  - Transport categorization: `is_network_service/1` predicate
  - Full REST method support: GET, POST, PUT, DELETE, PATCH
  - Stateful and stateless service variants for both TCP and HTTP
  - Service compilation for Python, Go, and Rust targets
  - Client generation for all three targets
  - 26 integration tests in `tests/integration/test_network_services.sh`
  - Documentation updated in `docs/CLIENT_SERVER_DESIGN.md`

- **Enhanced Pipeline Chaining** - Complex data flow patterns across all targets (#296-#300)
  - `fan_out(Stages)` — Broadcast records to stages (sequential execution)
  - `parallel(Stages)` — Execute stages concurrently using target-native parallelism
  - `merge` — Combine results from fan_out or parallel stages
  - `route_by(Pred, Routes)` — Conditional routing based on predicate
  - `filter_by(Pred)` — Filter records by predicate condition
  - `batch(N)` — Collect N records into batches for bulk processing
  - `unbatch` — Flatten batches back to individual records
  - Supported targets: Python, Go, C#, Rust, PowerShell, AWK, Bash, IronPython
  - `docs/ENHANCED_PIPELINE_CHAINING.md` — Unified documentation
  - Integration tests for all targets

- **Parallel Stage Execution** - True concurrent processing for performance-critical workloads
  - `parallel(Stages)` stage type for concurrent stage execution
  - `parallel(Stages, Options)` with options support:
    - `ordered(true)` — Preserve stage definition order in results (default: completion order)
  - Target-native parallelism mechanisms:
    - Python: `ThreadPoolExecutor`
    - Go: Goroutines with `sync.WaitGroup`
    - C#: `Task.WhenAll`
    - Rust: `std::thread` by default, rayon with `parallel_mode(rayon)` option
    - PowerShell: Runspace pools
    - Bash: Background processes with `wait`
    - IronPython: .NET `Task.Factory.StartNew` with `ConcurrentBag<T>`
    - AWK: Sequential by default, GNU Parallel with `parallel_mode(gnu_parallel)` option
  - Validation support: empty parallel detection, single-stage parallel warning, invalid option detection
  - Clear distinction from `fan_out` (sequential) vs `parallel` (concurrent)

- **Pipeline Validation** - Compile-time validation for enhanced pipeline stages
  - `src/unifyweaver/core/pipeline_validation.pl` — Validation module
  - Error detection: empty pipeline, invalid stages, empty fan_out, empty parallel, empty routes, invalid route format, invalid batch size
  - Warning detection: fan_out/parallel without merge, merge without fan_out/parallel
  - Options: `validate(Bool)` to enable/disable, `strict(Bool)` to treat warnings as errors
  - Integrated into all enhanced pipeline compilation predicates
  - `tests/integration/test_pipeline_validation.sh` — Integration tests
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Aggregation Stages** - Deduplication and grouping at pipeline level
  - Deduplication stages:
    - `unique(Field)` — Keep first occurrence of each unique field value
    - `first(Field)` — Alias for unique, keep first occurrence
    - `last(Field)` — Keep last occurrence of each unique field value
  - Grouping stage:
    - `group_by(Field, Aggregations)` — Group records by field with aggregations
    - Built-in aggregations: `count`, `sum(F)`, `avg(F)`, `min(F)`, `max(F)`, `first(F)`, `last(F)`, `collect(F)`
  - Sequential processing:
    - `reduce(Pred, Init)` — Fold all records into single result with custom reducer
    - `scan(Pred, Init)` — Like reduce but emits intermediate results
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_aggregation_stages.sh` — Integration tests (12 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Sorting Stages** - Ordering records at pipeline level
  - Field-based ordering:
    - `order_by(Field)` — Sort by field ascending
    - `order_by(Field, Dir)` — Sort by field with direction (asc/desc)
    - `order_by(FieldSpecs)` — Sort by multiple fields with individual directions
  - Custom comparator:
    - `sort_by(ComparePred)` — Sort using user-defined comparison function
  - Key distinction: `order_by` is declarative (fields), `sort_by` is programmatic (comparator)
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_sorting_stages.sh` — Integration tests (12 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Error Handling Stages** - Resilient data processing with error recovery
  - Try-catch pattern:
    - `try_catch(Stage, Handler)` — Execute stage, route failures to handler
  - Retry logic:
    - `retry(Stage, N)` — Retry stage up to N times on failure
    - `retry(Stage, N, Options)` — Retry with delay and backoff options
    - Options: `delay(Ms)`, `backoff(linear)`, `backoff(exponential)`
  - Global error handling:
    - `on_error(Handler)` — Global error handler for the pipeline
  - Nested error handling: `try_catch(retry(...), fallback)` for complex recovery
  - Error records: Failed retries emit `{_error, _record, _retries}` for downstream handling
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_error_handling_stages.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Timeout Stage** - Time-limited stage execution
  - `timeout(Stage, Ms)` — Execute stage with time limit, emit error record on timeout
  - `timeout(Stage, Ms, Fallback)` — Execute stage with time limit, use fallback on timeout
  - Timeout record: `{_timeout, _record, _limit_ms}` for downstream handling
  - Combines with other error handling: `try_catch(timeout(...), handler)`
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_timeout_stage.sh` — Integration tests (12 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Rate Limiting Stages** - Throughput control for pipeline processing
  - `rate_limit(N, Per)` — Limit throughput to N records per time unit
    - Time units: `second`, `minute`, `hour`, `ms(X)`
    - Uses interval-based timing for precise rate control
  - `throttle(Ms)` — Add fixed delay of Ms milliseconds between records
  - Combines with other stages: `try_catch(rate_limit(...), handler)`, `timeout(rate_limit(...), ms)`
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_rate_limiting_stages.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Buffer and Zip Stages** - Record batching and stream combination
  - `buffer(N)` — Collect N records into batches for bulk processing
    - Flushes remaining records at stream end
  - `debounce(Ms)` — Emit record only after Ms quiet period (no new records)
    - Useful for smoothing bursty traffic
  - `zip(Stages)` — Run multiple stages on same input, combine outputs record-by-record
    - Enables parallel enrichment from multiple sources
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_buffer_zip_stages.sh` — Integration tests (18 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Window/Sampling/Partition Stages** - Stream windowing and data reduction
  - Window stages:
    - `window(N)` — Collect records into non-overlapping windows of size N
    - `sliding_window(N, Step)` — Create overlapping windows with step size
  - Sampling stages:
    - `sample(N)` — Randomly sample N records using reservoir sampling
    - `take_every(N)` — Take every Nth record (deterministic sampling)
  - Partition stage:
    - `partition(Pred)` — Split stream into matches and non-matches based on predicate
  - Take/Skip stages:
    - `take(N)` — Take first N records
    - `skip(N)` — Skip first N records
    - `take_while(Pred)` — Take records while predicate is true
    - `skip_while(Pred)` — Skip records while predicate is true
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_window_sampling_stages.sh` — Integration tests (32 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Distinct/Dedup Stages** - Duplicate removal at pipeline level
  - Global deduplication:
    - `distinct` — Remove all duplicate records, keeping first occurrence
    - `distinct_by(Field)` — Remove duplicates based on specific field value
  - Consecutive deduplication:
    - `dedup` — Remove consecutive duplicate records only
    - `dedup_by(Field)` — Remove consecutive duplicates based on specific field
  - Key differences:
    - `distinct` uses hash set (memory: O(n) for seen records)
    - `dedup` only compares adjacent records (memory: O(1))
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_distinct_dedup_stages.sh` — Integration tests (22 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Interleave/Concat Stages** - Stream combination at pipeline level
  - Round-robin interleaving:
    - `interleave(Stages)` — Alternate records from multiple stage outputs in round-robin fashion
    - Takes one record from each stream in turn until all exhausted
  - Sequential concatenation:
    - `concat(Stages)` — Concatenate multiple stage outputs sequentially
    - Yields all records from first stage, then second, etc.
  - Use cases:
    - `interleave` — Merge multiple data sources with fair ordering
    - `concat` — Combine results from different transformations
  - Composable with other stages: `distinct`, `filter_by`, `window`, `parallel`, etc.
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_interleave_concat_stages.sh` — Integration tests (18 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Merge Sorted Stage** - Efficient k-way merge for pre-sorted streams
  - Merge pre-sorted streams:
    - `merge_sorted(Stages, Field)` — Merge streams sorted by field (ascending)
    - `merge_sorted(Stages, Field, Dir)` — Merge with direction (asc/desc)
  - Efficient k-way merge algorithm:
    - Python: Heap-based merge using `heapq`
    - Go: Index-tracking merge with type comparison
    - Rust: Iterator-based merge with `serde_json::Value` comparison
  - Use cases:
    - Merging time-series data from multiple sources
    - Combining sorted partitions for final output
    - Efficient merge phase in external sort
  - Assumes input streams are already sorted by the specified field
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_merge_sorted_stage.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Tap Stage** - Observe stream without modification for side effects
  - Side-effect observation:
    - `tap(Pred)` — Execute side effect predicate for each record without modifying stream
    - `tap(Pred/Arity)` — Explicit arity specification supported
  - Use cases:
    - Logging pipeline progress
    - Collecting metrics and telemetry
    - Debugging intermediate values
    - Audit trail generation
  - Error isolation: Side effect errors don't interrupt the pipeline
    - Python: Exception handling with pass
    - Go: defer/recover pattern
    - Rust: std::panic::catch_unwind
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_tap_stage.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Flatten Stage** - Flatten nested collections into individual records
  - Collection flattening:
    - `flatten` — Flatten nested lists/arrays into individual records
    - `flatten(Field)` — Flatten a specific field within each record, expanding arrays
  - Behavior:
    - Simple flatten: Records containing `__items__` arrays are expanded
    - Field flatten: Records where field contains an array become multiple records
  - Use cases:
    - Expanding nested JSON arrays
    - Normalizing denormalized data
    - Processing hierarchical structures
    - Exploding array fields for analysis
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_flatten_stage.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Debounce Stage** - Rate-limit noisy streams by emitting only after silence
  - Debounce variants:
    - `debounce(Ms)` — Emit record only after Ms milliseconds of silence
    - `debounce(Ms, Field)` — Use specified timestamp field for timing
  - Behavior:
    - Groups records by time windows
    - Emits only the last record when silence period is reached
    - Useful for suppressing rapid successive updates
  - Use cases:
    - Rate-limiting sensor data
    - Suppressing duplicate events
    - Coalescing rapid updates
    - Smoothing noisy time-series data
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_debounce_stage.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Branch Stage** - Conditional routing within pipeline
  - Branch syntax:
    - `branch(Cond, TrueStage, FalseStage)` — Route records based on condition
    - `branch(Cond/Arity, TrueStage, FalseStage)` — With explicit arity
  - Behavior:
    - Records matching condition go through TrueStage
    - Records not matching go through FalseStage
    - Results from both branches are combined in output
    - Supports nested branches and complex sub-stages
  - Use cases:
    - A/B processing paths
    - Conditional transformations
    - Error vs success routing
    - Type-based record handling
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_branch_stage.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **Pipeline Tee Stage** - Fork stream to side destination while passing through
  - Tee syntax:
    - `tee(Stage)` — Run Stage as side effect, discard results, pass original through
  - Behavior:
    - Like Unix `tee` - fork stream to side destination
    - Side stage receives full stream (not per-record like tap)
    - Side stage results are discarded
    - Original records pass through unchanged
    - Side effect errors don't interrupt main pipeline
  - Comparison with tap:
    - `tap(Pred)` — Per-record side effect function
    - `tee(Stage)` — Full pipeline stage as side effect
  - Use cases:
    - Writing to log files while continuing processing
    - Sending copies to monitoring systems
    - Archiving data streams
    - Audit trails and metrics collection
  - Supported targets: Python, Go, Rust
  - `tests/integration/test_tee_stage.sh` — Integration tests (16 tests)
  - Documentation in `docs/ENHANCED_PIPELINE_CHAINING.md`

- **XML Data Source Playbook** - A new playbook for processing XML data.
  - `playbooks/xml_data_source_playbook.md` - The playbook itself.
  - `playbooks/examples_library/xml_examples.md` - The implementation of the playbook.
  - `docs/development/testing/playbooks/xml_data_source_playbook__reference.md` - The reference document for reviewers.
  - Updated `docs/EXTENDED_README.md` to include the new playbook.

- **Client-Server Architecture Phase 1: In-Process Services** - Foundation for service-oriented pipeline composition
  - Service Definition DSL:
    - `service(Name, HandlerSpec)` — Define a stateless service with operations
    - `service(Name, Options, HandlerSpec)` — Define service with options (stateful, transport, timeout)
  - Service Operations:
    - `receive(Var)` — Bind incoming request to variable
    - `respond(Value)` — Send response to caller
    - `respond_error(Error)` — Send error response
    - `state_get(Key, Value)` — Get state value (stateful services)
    - `state_put(Key, Value)` — Set state value (stateful services)
    - `call_service(Name, Request, Response)` — Call another service
    - `transform(In, Out, Goal)` — Transform data with predicate
    - `branch(Cond, TrueOps, FalseOps)` — Conditional execution
    - `route_by(Field, Routes)` — Route by field value
  - Service Options:
    - `stateful(Bool)` — Enable/disable state management
    - `transport(Type)` — Transport type (in_process, unix_socket, tcp, http)
    - `protocol(Format)` — Wire format (jsonl, json, messagepack, protobuf)
    - `timeout(Ms)` — Request timeout in milliseconds
    - `max_concurrent(N)` — Maximum concurrent requests
    - `on_error(Handler)` — Error handler predicate
  - Pipeline Integration:
    - `call_service(Name, RequestExpr, ResponseVar)` — Pipeline stage for service calls
    - `call_service(Name, Request, Response, Options)` — With options (timeout, retry, fallback)
    - Call service options: `timeout(Ms)`, `retry(N)`, `retry_delay(Ms)`, `fallback(Value)`
  - Multi-Target Compilation:
    - Python: Service classes with `_services` registry
    - Go: Service interfaces with struct implementations
    - Rust: Service trait with lazy_static registration
  - Validation:
    - `src/unifyweaver/core/service_validation.pl` — Service definition validation
    - Extended `src/unifyweaver/core/pipeline_validation.pl` — call_service stage validation
  - `tests/integration/test_in_process_services.sh` — Integration tests (13 tests)
  - Documentation in `docs/CLIENT_SERVER_DESIGN.md`

- **Client-Server Architecture Phase 2: Cross-Process Services** - Unix socket transport for inter-process communication
  - Unix Socket Server:
    - `transport(unix_socket(Path))` — Service option for Unix socket transport
    - Multi-threaded connection handling
    - JSONL request/response protocol with `_id`, `_payload`, `_status` fields
    - Graceful shutdown with signal handling (SIGINT, SIGTERM)
    - Configurable timeout per connection
  - Unix Socket Client:
    - Connection pooling with automatic reconnect
    - Request/response correlation via `_id`
    - Error propagation with structured error responses
    - Convenience functions for one-shot calls
  - Service Helpers:
    - `get_service_transport/2` — Extract transport from service definition
    - `get_service_protocol/2` — Extract protocol from service definition
    - `get_service_timeout/2` — Extract timeout from service definition
    - `is_cross_process_service/1` — Check if service uses Unix sockets
    - `is_network_service/1` — Check if service uses network transport
  - Multi-Target Support:
    - Python: `socket.AF_UNIX`, threading, JSONL via `json` module
    - Go: `net.Listen("unix", ...)`, goroutines, `encoding/json`
    - Rust: `std::os::unix::net::UnixListener`, threads, `serde_json`
  - Stateful Services:
    - Thread-safe state with locks (Python: `threading.Lock`, Go: `sync.Mutex`, Rust: `RwLock`)
    - State persists across connections for stateful services
  - `tests/integration/test_unix_socket_services.sh` — Integration tests (18 tests)
  - Documentation in `docs/CLIENT_SERVER_DESIGN.md`

## [0.1] - 2025-11-15

### 🎉 Milestone Release: Initial Vision Achieved

This release represents the completion of UnifyWeaver's initial design vision: a multi-target Prolog compiler with comprehensive data source integration, cross-platform support, and production-ready tooling.

### Added

#### C# Compilation Target
- **LINQ-style query compilation** - Prolog predicates compile to C# with LINQ expressions
- **Automated testing infrastructure** - C# query target tests with .NET integration
- **Multi-target architecture** - Template-based system supports Bash and C# targets

#### LLM Workflow System
- **Declarative agent orchestration** - Prolog-based workflow definitions for AI agents
- **Comprehensive documentation** - Playbook authoring guides and best practices
- **Example library** - Production-ready workflow templates

#### Platform Compatibility Enhancements
- **Platform detection** - Automatic detection of Windows/WSL/Linux/macOS/Docker
- **Smart workarounds** - Platform-specific adaptations for known limitations
- **Emoji rendering** - Platform-aware Unicode/BMP/ASCII emoji support

#### Testing Infrastructure
- **Complete integration tests** - Full ETL pipeline validation across platforms
- **Cross-platform test plans** - Linux and PowerShell test environments
- **Automated test discovery** - Pattern-based test runner generation

### Fixed
- **Firewall configuration** - Corrected file_read_patterns, cache_dirs, and python_modules in data_sources_demo.pl
- **PowerShell integration** - Platform detection workaround for SQLite test cumulative state issue
- **Test reliability** - Improved cross-platform test stability

### Changed
- **Version updates** - All examples and documentation updated to v0.1
- **POST_RELEASE_TODO** - Updated to target v0.2 improvements

### Known Limitations
- PowerShell SQLite integration test skipped due to cumulative state issue (works in isolation and on Linux)
- C# test cleanup permission errors on Dropbox/WSL (low priority, doesn't affect functionality)

See `POST_RELEASE_TODO.md` for planned post-v0.1 improvements.

## [0.0.2] - 2025-10-14

### Added

#### Data Source Plugin System
- **Complete data source architecture** - Plugin-based system for external data integration
  - 4 production-ready data source plugins: CSV, Python, HTTP, JSON
  - Self-registering plugin architecture following established patterns
  - Template-based bash code generation with comprehensive error handling
  - Configuration validation with detailed error messages

#### New Data Source Plugins

- **CSV/TSV Source** (`src/unifyweaver/sources/csv_source.pl`)
  - Auto-header detection from first row with intelligent column mapping
  - Manual column specification for headerless files
  - Quote handling (strip/preserve/escape) for embedded delimiters
  - TSV support via configurable delimiter
  - Skip lines configuration for comments/metadata

- **Python Embedded Source** (`src/unifyweaver/sources/python_source.pl`)
  - Heredoc `/dev/fd/3` pattern for secure Python code execution
  - SQLite integration with automatic query generation and connection management
  - Inline Python code support with comprehensive error handling
  - External Python file loading and execution
  - Configurable timeout and multiple input modes (stdin, args, none)

- **HTTP Source** (`src/unifyweaver/sources/http_source.pl`)
  - curl and wget support with intelligent tool selection
  - Response caching with configurable TTL and cache management
  - Custom headers, POST data, and query parameter support
  - Cache invalidation and inspection utilities
  - Network timeout management and error handling

- **JSON Source** (`src/unifyweaver/sources/json_source.pl`)
  - jq integration with flexible filter expressions
  - File and stdin input modes for pipeline compatibility
  - Multiple output formats (TSV, JSON, raw, CSV) with @csv/@tsv support
  - Custom filter chaining and composition
  - Flag management (raw, compact, null input)

#### Enhanced Security Framework

- **Multi-Service Firewall** - Extended `src/unifyweaver/core/firewall.pl`
  - Multi-service validation (python3, curl, wget, jq, awk)
  - Network access control with host pattern matching and wildcards
  - Python import restriction system with regex parsing
  - File access patterns for read/write operations
  - Cache directory validation with pattern matching
  - Backward-compatible extensions to existing firewall predicates

- **New Security Policy Terms**
  ```prolog
  - network_access(allowed|denied) - Control HTTP source access
  - network_hosts([pattern1, pattern2, ...]) - Whitelist host patterns  
  - python_modules([module1, module2, ...]) - Restrict Python imports
  - file_read_patterns/file_write_patterns - Control file access
  - cache_dirs([dir1, dir2, ...]) - Restrict cache locations
  ```

#### Comprehensive Testing Suite

- **Unit Tests** - Individual plugin validation
  - `tests/core/test_csv_source.pl` - CSV parsing, headers, TSV support
  - `tests/core/test_python_source.pl` - Heredoc pattern, SQLite, file integration
  - `tests/core/test_firewall_enhanced.pl` - Enhanced security validation

- **Integration Tests** - `tests/core/test_data_sources_integration.pl`
  - Cross-plugin pipeline testing (CSV → Python, HTTP → JSON)
  - Multi-source firewall validation
  - Real-world ETL scenario testing (GitHub API → SQLite)
  - Complete system integration verification

#### Production Examples and Documentation

- **Complete Demo** - `examples/data_sources_demo.pl`
  - Real ETL pipeline: JSONPlaceholder API → JSON parsing → SQLite storage
  - CSV user data processing with auto-header detection
  - Multi-service firewall configuration showcase
  - Interactive and command-line execution modes

- **Implementation Plan** - `docs/DATA_SOURCES_IMPLEMENTATION_PLAN.md`
  - Complete architectural design and implementation timeline
  - Technical specifications and usage examples
  - Real-world use cases and best practices

### Technical Implementation

#### Architecture Features
- **Plugin Registration System** - Self-registering plugins with `:- initialization`
- **Template Integration** - Seamless integration with UnifyWeaver's template system
- **Configuration Validation** - Comprehensive validation with detailed error messages
- **Security-First Design** - Enhanced firewall with deny-by-default approach

#### Code Quality
- **2,000+ lines** of production-ready, thoroughly tested code
- **Comprehensive error handling** throughout all components
- **Proper documentation** with extensive inline comments
- **Follows UnifyWeaver conventions** and coding standards

### Files Added

```
docs/DATA_SOURCES_IMPLEMENTATION_PLAN.md    | 514 +++++++++++++++++
examples/data_sources_demo.pl               | 199 +++++++
src/unifyweaver/sources/csv_source.pl       | 300 ++++++++++
src/unifyweaver/sources/http_source.pl      | 344 +++++++++++
src/unifyweaver/sources/json_source.pl      | 285 ++++++++++
src/unifyweaver/sources/python_source.pl    | 310 ++++++++++
tests/core/test_csv_source.pl               | 108 ++++
tests/core/test_python_source.pl            | 124 ++++
tests/core/test_firewall_enhanced.pl        | 156 +++++
tests/core/test_data_sources_integration.pl | 201 +++++++
```

### Enhanced Existing Files

```
src/unifyweaver/core/firewall.pl            | 250 +++++++++++++++
```

### Compatibility

- **100% backward compatible** - No breaking changes to existing functionality
- **Additive enhancements only** - All existing predicates and behavior preserved
- **Self-contained plugins** - No impact on existing components
- **Safe firewall extensions** - New validation predicates don't affect existing rules

### Contributors
- John William Creighton (@s243a) - Project architecture and design guidance
- Cline (Claude 3.5 Sonnet) - Implementation of complete data source plugin system

## [0.0.1-alpha] - 2025-10-12

### Added
- **Pattern exclusion system** - `forbid_linear_recursion/1` to force alternative compilation strategies
  - Manual forbidding: `forbid_linear_recursion(pred/arity)`
  - Automatic forbidding for ordered constraints (`unordered=false`)
  - Check if forbidden: `is_forbidden_linear_recursion/1`
  - Clear forbid: `clear_linear_recursion_forbid/1`
  - Enables graph recursion with fold helpers for predicates like fibonacci
- **Educational materials workflow** - Support for Chapter 4 tutorial
  - `test_runner_inference.pl` accepts `output_dir(Dir)` option
  - Fixed module imports in `recursive_compiler.pl` for education library alias

### Changed
- **Linear recursion pattern** - Now handles 1+ independent recursive calls (not just single calls)
  - Fibonacci now compiles as linear recursion with aggregation (not tree recursion)
  - Added independence checks: arguments must be pre-computed, no inter-call data flow
  - Added structural pattern detection to distinguish tree recursion (pattern matching) from linear with aggregation (computed scalars)
  - Tests: `fibonacci/2` now uses linear recursion, `tree_sum/2` correctly identified as tree recursion

### Fixed
- **Fibonacci test isolation** - Removed from tree_recursion tests (belongs in linear_recursion)
- **Test runner inference** - Excluded `parse_tree` helper from being tested directly
- **Integration tests** - Fixed module context for test predicates (use `user:` prefix)
- **Pattern detection** - Tree recursion properly distinguished from linear with multiple calls

### Documentation
- Added `RECURSION_PATTERN_THEORY.md` - Comprehensive theory document explaining pattern distinctions
  - Detailed `forbid_linear_recursion` system documentation
  - Graph recursion with fold helper pattern
- Updated `ADVANCED_RECURSION.md` - Reflects new linear recursion behavior with examples
  - Pattern exclusion documentation
- Updated `README.md` - Corrected fibonacci classification and added pattern exclusion feature

## [1.0.0] - 2025-10-11

### Added

#### Core Features
- **Stream-based compilation** - Memory-efficient compilation using bash pipes and streams
- **Template system** - Mustache-style template rendering with file loading and caching
- **Constraint analysis** - Automatic detection of unique and ordering constraints
- **BFS optimization** - Transitive closures automatically optimized to breadth-first search
- **Cycle detection** - Proper handling of cyclic graphs without infinite loops
- **Control plane** - Firewall and preferences system for policy enforcement

#### Advanced Recursion Patterns
- **Tail recursion optimization** - Converts tail-recursive predicates to iterative bash loops
  - Accumulator pattern detection
  - Iterative loop generation
  - Tests: `count_items/3`, `sum_list/3`

- **Linear recursion** - Memoized compilation for single-recursive-call patterns
  - Automatic memoization with associative arrays
  - Pattern detection for exactly one recursive call per clause
  - Tests: `factorial/2`, `length/2`

- **Tree recursion** - Handles multiple recursive calls (2+)
  - List-based tree representation: `[value, [left], [right]]` or `[]`
  - Fibonacci-like pattern recognition
  - Binary tree operations (sum, height, count)
  - Bracket-depth tracking parser for nested structures
  - Tests: `fibonacci/2`, `tree_sum/2`

- **Mutual recursion** - Handles predicates calling each other cyclically
  - SCC (Strongly Connected Components) detection via Tarjan's algorithm
  - Shared memoization tables across predicate groups
  - Call graph analysis
  - Tests: `is_even/1`, `is_odd/1`

#### Module Structure
- `template_system.pl` - Template rendering engine
- `stream_compiler.pl` - Non-recursive predicate compilation
- `recursive_compiler.pl` - Basic recursion analysis and compilation
- `constraint_analyzer.pl` - Constraint detection and optimization
- `firewall.pl` - Policy enforcement for backend usage
- `preferences.pl` - Layered configuration management
- `advanced/` directory with specialized recursion compilers:
  - `advanced_recursive_compiler.pl` - Pattern orchestration
  - `call_graph.pl` - Predicate dependency graphs
  - `scc_detection.pl` - Tarjan's SCC algorithm
  - `pattern_matchers.pl` - Pattern detection utilities
  - `tail_recursion.pl` - Tail recursion compiler
  - `linear_recursion.pl` - Linear recursion compiler
  - `tree_recursion.pl` - Tree recursion compiler
  - `mutual_recursion.pl` - Mutual recursion compiler

#### Testing Infrastructure
- Comprehensive test suite with 28+ tests
- Auto-discovery test system
- Test environment with `init_testing.sh` and PowerShell support
- Individual test predicates: `test_stream`, `test_recursive`, `test_advanced`, `test_constraints`
- Bash test runners for generated scripts

#### Documentation
- README.md with comprehensive examples
- TESTING.md for test environment setup
- ADVANCED_RECURSION.md for recursion pattern details
- PROJECT_STATUS.md for roadmap tracking
- Implementation summaries in `context/` directory

### Fixed
- Module import paths in `stream_compiler.pl` (library → local paths)
- Singleton variable warning in `compile_facts_debug/4`
- Linear pattern matcher now correctly counts recursive calls
- Tree parser handles nested bracket structures properly

### Technical Details

#### Pattern Detection Priority
1. Tail recursion (simplest optimization)
2. Linear recursion (single recursive call)
3. Tree recursion (multiple recursive calls)
4. Mutual recursion (multi-predicate cycles)
5. Basic recursion (fallback with BFS)

#### Code Generation Features
- Associative arrays for O(1) lookups
- Work queues for BFS traversal
- Duplicate detection with process-specific temp files
- Stream functions for composition
- Memoization tables with automatic caching
- Iterative loops for tail recursion

#### Compilation Options
- `unique(true)` - Enables early exit optimization for single-result predicates
- `unordered(true)` - Enables sort-based deduplication
- Runtime options override declarative constraints

### Known Limitations
- Tree recursion uses simple list-based representation only
- Parser has limitations with deeply nested structures (addressed with bracket-depth tracking)
- Memoization disabled by default for tree recursion in v1.0
- Divide-and-conquer patterns not yet supported
- Bash 4.0+ required for associative arrays

### Contributors
- John William Creighton (@s243a) - Core development
- Gemini (via gemini-cli) - Constraint awareness features
- Claude (via Claude Code) - Advanced recursion system, test infrastructure

---

## Release Notes

### v1.0.0 Highlights

This is the initial stable release of UnifyWeaver, featuring:

**Complete Advanced Recursion Support:**
- 4 recursion pattern compilers (tail, linear, tree, mutual)
- Automatic pattern detection and optimization
- Comprehensive test coverage

**Production-Ready Features:**
- Stream-based compilation for memory efficiency
- Template system with file loading
- Constraint-aware code generation
- Policy enforcement via control plane

**Developer Experience:**
- Auto-discovery test environment
- Cross-platform support (Linux, WSL, Windows)
- Extensive documentation
- 28+ passing tests

### Upgrade Notes

This is the first release, so no upgrade path is needed.

### Future Roadmap

**v1.1:** Improved pattern detection and memoization defaults
**v1.2:** Better tree parsing and more complex tree structures
**v1.3:** C# backend with native type support
**v2.0:** Dynamic sources plugin system (AWK, SQL integration)

---

[1.0.0]: https://github.com/s243a/UnifyWeaver/releases/tag/v1.0.0
