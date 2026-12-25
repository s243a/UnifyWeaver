# Rattle target, stage 5: a baseline WAM

**Status:** plan for review (dot). Docs only; nothing here changes code.
Items are marked **exists** (on `main`) or **proposed**. **[dot]** marks
dot's review notes.

**Revision 3 (Dec 23):** dot cleared revision 2 (7edce94) with three W1
notes, folded in: A2 constant forms in W1, `dynamic` source predicates
compiled as frozen snapshots, and fuel that bounds traversals, not only
instructions.

**Revision 2 (Dec 23):** folds in dot's review of cf22e08: `patterns` stays
the default through W3 and `.rt` never falls back; `.rs` only; enum cells;
overflow and arithmetic errors get their own exits; a small Rust cell-machine
cross-check in CI; W1 pins its opcode set from the fixtures' items (indexing
on constants is in W1), assembles the call closure and has step fuel; the
checks no longer promise whole-domain parity. §7 records the answers.

Related: [RATTLE_TARGET.md](../RATTLE_TARGET.md) (stages 0 to 6),
[RATTLE_STAGE2_PLAN.md](RATTLE_STAGE2_PLAN.md) (rules 1 to 8, which this plan
keeps), [wam_rust_heap_cell_rewrite_design.md](wam_rust_heap_cell_rewrite_design.md)
(D128, the Rust WAM's cell machine) and [WAM_RUST_STATUS.md](../WAM_RUST_STATUS.md).

## 1. Why now

Stage 2 dispatches by pattern (S2.0), but each hook accepts only the clause
shapes it can check and give a contract (rule 1): the multi-call hook takes
Fibonacci's two calls and refuses `F1 * F2`. That keeps every contract honest,
but a predicate outside those shapes doesn't compile at all.

A baseline WAM closes that gap: it runs predicates in its supported slice of
what the shared WAM compiler emits, with no contract. The hooks stay in front as faster paths that carry
contracts. Stage 5 doesn't need stage 3 (bindings) or stage 4 (clause-body
lowering): it needs only the shared compiler and a runtime, so it can start
before them.

## 2. What it reuses (exists)

- **Instructions:** `wam_target:compile_predicate_to_wam_items/3`, the shared
  compiler every WAM target uses. Rattle runs the same instructions as the
  Rust WAM, so the two can be compared instruction for instruction.
- **Reference runtime:** the Rust WAM's cell machine
  (`templates/targets/rust_wam/cell.rs.mustache`, `cell_wam.rs.mustache`,
  `cell_machine.rs.mustache`; design D128): terms in a heap of cells,
  variables as heap cells, atoms and functors as integer ids, registers by
  index, labels resolved to program counters (the `*Pc` instructions).
- **Not the `Value` runtime** (`state.rs.mustache`): its string-named
  registers, `Arc`'d term trees and string-keyed labels are what D128 found
  slow, and `Arc`, `Mutex`, `thread_local!` and `OnceLock` are outside what the
  Rattle subset needs.

The Rust WAM templates are about 40,000 lines. The Rattle runtime is a port
of the cell machine's core, not a copy: the target is under about 1,500
lines, with no kernels, LMDB, parallelism, streams or bridge. The line
count is a goal, not a reason to drop a machine invariant or a refusal.
**[dot]**

## 3. Design (proposed)

1. **Dispatch.** An option `rattle_backend(patterns | wam | auto)` picks:
   `patterns` (today's behaviour, refusal when no hook accepts), `wam`
   (always the WAM) and `auto` (the hooks, unchanged, then the WAM). The
   default stays `patterns` through W3; a default of `auto` for the dialect
   form is reconsidered only with parity evidence. `auto` falls back to the
   WAM only when every hook refused the shape (`rattle_supported_predicate`);
   a bad name, a predicate with no clauses, a detector or compiler error
   still reaches the caller. **[dot]**
2. **Form.** The WAM is `dialect` (`.rs`) only, with a driver `main`. A
   requested or default `plain` form never falls back to `.rs`: `wam` with
   `plain` is refused, and `auto` with `plain` refuses what no hook takes. A
   contract-free `#[partial]` interpreter is not the stage 2 plain-form
   promise; a verified interpreter would be a separate research stage. **[dot]**
3. **Runtime.** One fixed template (`templates/targets/rattle_wam/`), checked
   like generated code, plus a generated program per crate:
   - `enum Cell { Ref(u32), Atom(u32), Int(i64), Str(u32), Lis(u32), Fun(u32, u8) }`
     in a `Vec<Cell>` heap. An enum, not the Rust WAM's 8-byte tagged `u64`,
     so integers keep the full `i64` range of stage 2's domains and no bit
     masks are needed. Packing is a stage 6 option, measured first. Every
     conversion into a payload (heap address and label to `u32`, arity to
     `u8`) is checked at generation or run time, never truncated. **[dot]**
   - Registers and environment slots in `Vec<Cell>` by index; a choice-point
     stack; a trail of heap addresses.
   - Atoms, functors and labels resolved at code generation: the program is a
     `fn program() -> Vec<Instr>` written with `vec!` (S2.0's `rattle_vec/2`),
     plus atom and functor name tables for printing. No `HashMap` at run time.
   - Integers are `i64` with `checked_*`. An overflow stops the run with a
     message and exit status 3, where SWI would go on with a big integer: a
     documented difference, not an emulation, and never an ordinary failure
     or a backtrack. An arithmetic instantiation or type error (`X is Y + 1`
     with `Y` unbound or an atom) stops with its own message and exit 4,
     not `false.`. A constant outside the supported kinds (a float, a string,
     a big integer) is refused at generation. **[dot]**
   - No `unsafe`, no printing outside `main` (rule 4).
4. **Call closure.** The shared compiler compiles one predicate at a time.
   The target collects the reachable call closure from the query predicate
   (mutual recursion included), compiles each predicate once, joins the code
   with per-predicate labels, dispatches builtins statically, and validates
   every emitted instruction, operand and jump target before writing. A call
   to an undefined or foreign predicate, or one qualified with another
   module, is refused rather than bound to a same-named user predicate. A
   predicate declared `dynamic` is compiled as a frozen snapshot of its
   clauses at generation time (some existing fixtures are declared dynamic);
   runtime dynamic dispatch and database changes (`assert`, `retract`) stay
   refused. **[dot]**
5. **Refuse what isn't covered.** Code generation accepts only the slice's
   pinned opcode set and builtins, and refuses the rest with
   `domain_error(rattle_wam_instruction, Name)` or
   `domain_error(rattle_wam_builtin, Name/Arity)` (rule 1 for the WAM).
   Index instructions are run, never dropped from the code. **[dot]**
6. **Driver.** The query is the predicate with declared input positions and
   output variables (`wam_query(Inputs, Outputs)`); inputs come in stage 2's
   driver forms (`i64`, `i64_list`) and are built on the heap. `main` prints
   the output bindings as SWI's `print/1` writes them, or `false.` when the
   query fails. Exits: 2 bad input, 3 overflow, 4 arithmetic error, 5 step
   fuel exhausted (a resource stop, never `false.`). Fuel is a configurable
   limit from W1 on, and it counts the steps of dereference, unification and
   printing traversals as well as instructions, so no single instruction on
   a long or cyclic term can run unbounded. **[dot]** The WAM has no result contract. A cyclic term
   (no occurs check, as in SWI) is refused at print time with its own
   message rather than printed. **[dot]**

## 4. Slices (proposed)

Each slice is one draft PR, reviewed by dot.

**W1 Core.** *(In: see [RATTLE_TARGET.md](../RATTLE_TARGET.md), "Stage 5, W1".
The dump showed `switch_on_term` and `switch_on_term_a2` in W1's own fixtures,
so they moved into W1 from W2; exits 6 and 7 were added for answers W1 can't
print and for machine errors.)* First, dump the items `compile_predicate_to_wam_items/3` emits
for every W1 fixture and pin the accepted opcode set from them. The shared
compiler emits `switch_on_constant` (and its fallthrough and A2 forms,
each included when emitted, not only A1) on
ordinary multi-clause predicates (Fibonacci's `0`, `1`, `N` clauses can hit
it; the dump says which fixtures do), so first-argument
indexing on constants, with the `try`/`retry`/`trust` dispatch blocks, is in
W1. **[dot]** Beside it: terms and unification (`get_*`, `put_*`, `unify_*`,
`set_*` for variables, values, constants, structures and lists), control
(`allocate`, `deallocate`, `call`, `execute`, `proceed`), clause choice
(`try_me_else`, `retry_me_else`, `trust_me`) with the trail, builtins `is/2`
on `+ - *`, the six integer comparisons and `=/2`, the call closure (§3.4)
and step fuel. First answer only, stated as such. Fixtures: the stage 2
predicates (`test_sum/3`, `factorial/2`, `list_length/2`, `test_fib/2`,
`is_even/1`) and ones no hook takes (`append/3`, `F1 * F2` Fibonacci,
`member/2`'s first answer). Machine tests: nested calls with live Y
variables; a failed unification and a retry that restore A, X and Y
registers, trail, heap top, environment and continuation; nested structures
and lists in read and write mode.

**W2 More indexing and cut.** `switch_on_term`, `switch_on_structure`,
`get_level`, `cut_to`, `cut_ite` (if-then-else), and `\+` as the shared
compiler emits it.
*(In: see [RATTLE_TARGET.md](../RATTLE_TARGET.md), "Stage 5, W2". W2 compiles
with the shared compiler's `ite_use_y_level(true)`, so if-then-else and `\+`
come out as `get_level Yn` / `cut Yn` rather than `cut_ite` and the hard-cut
negation, which drops choice points made before the negation; `cut_ite` stays
refused. W2 also runs the `try`/`retry`/`trust` chains for one key matching
several clauses, and moves temporaries the compiler keeps live across a call
into permanent registers.)*

**W3 All answers.** Backtrack after each answer and print them all as SWI's
`forall(Goal, print(Bindings))` does, duplicates included.
*(In: see [RATTLE_TARGET.md](../RATTLE_TARGET.md), "Stage 5, W3". No new opcode
or control-flow shape. `rattle_wam_answers(all)` asks for them; the default
stays the first answer. Comparing whole answer lists also turned up three faults of the
shared compiler on variables and cuts inside branches, fixed or worked around
there.)*

**G Hook generalisation (separate PRs, after W1).** The question behind this stage
is why hooks take Fibonacci rather than two-call recursion. Each hook can
widen to a schema, as long as the contract is built from the schema and the
counter-example search learns it (rule 5):
- G1: tail and right folds whose step is any expression over the item, the
  accumulator and integer literals with `+ - *`; the `foldl`/`foldr` lambda
  and the prefix-fits rule are generated from the step.
  *(In: see [RATTLE_TARGET.md](../RATTLE_TARGET.md), "Stage 5, G1".)*
- G2: two-call recursion whose combine is `F1 op F2` for `op` in `+ - *`,
  with the base cases and the decrements taken from the clauses.
  *(In: see [RATTLE_TARGET.md](../RATTLE_TARGET.md), "Stage 5, G2".)*
With the WAM in place, a refused shape still compiles in `auto`, so widening
a hook becomes speed and a contract, not coverage. Each widened hook keeps
the exact operation tree, evaluation order and intermediate-overflow
conditions of its clauses, and gets its own contract tests; G2 doesn't
assume a general two-call recurrence fits Fibonacci's two-value loop or its
domain. G1 and G2 are separate PRs, after W1. **[dot]**

## 5. Checks per slice (proposed)

- The dialect gate is the lint and allowlist (`form(dialect)`) and rustc.
  maraca-pl has no dialect mode (its README: the Rust dialect is not handled
  yet); the stage 2 tests still run its Rattle grammar over the `.rs` forms
  as a syntax smoke check, and the WAM's `.rs` gets the same, not as the
  gate. **[dot]**
- rustc `--edition 2024` builds them with `-C overflow-checks=on` and with
  `-O -C overflow-checks=off`.
- Answers match SWI, the semantic oracle, on fixed inputs for every
  fixture.
- **Hook against WAM:** for each predicate a hook accepts, the WAM and SWI
  agree with the hook on a declared feasible WAM domain (`factorial/2` on
  `0..20`, small `n` for naive `test_fib/2`, short sampled lists for the
  folds), not the hook's whole driver domain: naive `fib(92)` or a parity of
  `i64::MAX` would not finish. The hooks' own boundary tests stay as they
  are. **[dot]**
- **Rust cell-machine cross-check in CI:** one small generated Rust WAM
  crate with a few high-value fixtures, run with the cell path forced
  (`UW_WAM_CELLS`) and checked that it ran, compared with the Rattle WAM's
  answers. Broader cross-target runs stay local. **[dot]**
- Each refused instruction and builtin has a test that it is refused.

## 6. Out of scope

Stage 3 bindings, stage 4 clause-body lowering, stage 6 optimizations
(packed cells, lowered emission, kernels), exceptions (`catch/3`,
`throw/1`), `findall/3` and other aggregates, `assert`, floats, strings and
big integers. Each can follow as its own slice once W3 is in.

## 7. Questions answered in review (dot, on cf22e08)

1. Default: `patterns` through W3; `auto` explicit; never `.rs` for a
   requested or default `.rt`. (§3.1, §3.2)
2. `.rs` only; a verified interpreter would be its own stage. (§3.2)
3. Enum cells, full `i64`, checked conversions; measure before packing. (§3.3)
4. Overflow is a terminal runtime stop (exit 3), not failure; arithmetic
   errors get their own exit; unsupported constants refused at
   generation. (§3.3)
5. A small Rust cell-machine cross-check in CI; SWI stays the oracle. (§5)
6. W1 first. G1 and G2 are separate PRs, possibly beside W2 and W3. A
   widened hook keeps the exact operation tree, evaluation order and
   intermediate-overflow conditions of its clauses, and its new contract is
   tested on its own; a general two-call recurrence is not assumed to fit
   Fibonacci's loop or its domain. (§4)
