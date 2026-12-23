# Rattle target, stage 5: a baseline WAM

**Status:** plan for review (dot). Docs only; nothing here changes code.
Items are marked **exists** (on `main`) or **proposed**. **Open:** marks
questions for review.

Related: [RATTLE_TARGET.md](../RATTLE_TARGET.md) (stages 0 to 6),
[RATTLE_STAGE2_PLAN.md](RATTLE_STAGE2_PLAN.md) (rules 1 to 8, which this plan
keeps), [wam_rust_heap_cell_rewrite_design.md](wam_rust_heap_cell_rewrite_design.md)
(D128, the Rust WAM's cell machine) and [WAM_RUST_STATUS.md](../WAM_RUST_STATUS.md).

## 1. Why now

Stage 2 dispatches by pattern (S2.0), but each hook accepts only the clause
shapes it can check and give a contract (rule 1): the multi-call hook takes
Fibonacci's two calls and refuses `F1 * F2`. That keeps every contract honest,
but a predicate outside those shapes doesn't compile at all.

A baseline WAM closes that gap: it runs any predicate the shared WAM compiler
accepts, with no contract. The hooks stay in front as faster paths that carry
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
lines, with no kernels, LMDB, parallelism, streams or bridge.

## 3. Design (proposed)

1. **Dispatch.** `compile_predicate/3` tries the pattern hooks first,
   unchanged, then the WAM. An option `rattle_backend(patterns | wam | auto)`
   picks: `patterns` (today's behaviour, refusal when no hook accepts), `wam`
   (always the WAM) and `auto` (hooks, then WAM). The default stays `patterns`
   until W2 lands. **Open:** switch the default to `auto` then, or keep the WAM
   opt-in?
2. **Form.** The WAM ships as `dialect` (`.rs`) only, with a driver `main`
   (rule 3). It has no `ensures`, so it isn't a contracted `.rt` function.
   **Open:** is a `#[partial]` interpreter with no `ensures` worth emitting as
   `.rt` later, or does the WAM stay `.rs` and contracts stay with the hooks?
3. **Runtime.** One fixed template (`templates/targets/rattle_wam/`), checked
   like generated code, plus a generated program per crate:
   - `enum Cell { Ref(u32), Atom(u32), Int(i64), Str(u32), Lis(u32), Fun(u32, u8) }`
     in a `Vec<Cell>` heap. An enum, not the Rust WAM's 8-byte tagged `u64`,
     so integers keep the full `i64` range of stage 2's domains and no bit
     masks are needed. Packing is a stage 6 option.
   - Registers and environment slots in `Vec<Cell>` by index; a choice-point
     stack; a trail of heap addresses.
   - Atoms, functors and labels resolved at code generation: the program is a
     `fn program() -> Vec<Instr>` written with `vec!` (S2.0's `rattle_vec/2`),
     plus atom and functor name tables for printing. No `HashMap` at run time.
   - Integers are `i64` with `checked_*`. An overflow stops the run with a
     message and exit status 3, where SWI would go on with a big integer: a
     documented difference, not an emulation.
   - No `unsafe`, no printing outside `main` (rule 4).
4. **Refuse what isn't covered.** Code generation accepts only the slice's
   instruction subset and builtins, and refuses the rest with
   `domain_error(rattle_wam_instruction, Name)` or
   `domain_error(rattle_wam_builtin, Name/Arity)` (rule 1 for the WAM).
5. **Driver.** `main` reads its arguments in stage 2's driver forms (`i64`,
   `i64_list`), builds the query on the heap, runs it, and prints each answer's
   bindings as SWI's `print/1` writes them, or `false.` Exit 2 on bad input,
   3 on overflow or an exhausted step limit.

## 4. Slices (proposed)

Each slice is one draft PR, reviewed by dot.

**W1 Core.** Terms and unification (`get_*`, `put_*`, `unify_*`, `set_*` for
variables, values, constants, structures and lists), control (`allocate`,
`deallocate`, `call`, `execute`, `proceed`), clause choice (`try_me_else`,
`retry_me_else`, `trust_me`) with the trail, and builtins `is/2` on `+ - *`,
the six integer comparisons and `=/2`. First answer only. Test predicates:
the stage 2 ones (`test_sum/3`, `factorial/2`, `list_length/2`, `test_fib/2`,
`is_even/1`) and ones no hook takes: `append/3`, `F1 * F2` Fibonacci, and
`member/2`'s first answer.

**W2 Indexing and cut.** `switch_on_term`, `switch_on_constant`,
`switch_on_structure`, `try`/`retry`/`trust`, `get_level`, `cut_to`,
`cut_ite` (if-then-else), and `\+` as the shared compiler emits it.

**W3 All answers.** Backtrack after each answer, print them all as SWI's
`forall(Goal, print(Bindings))` does, and a step limit so a looping
predicate exits 3 rather than hanging.

**G Hook generalisation (beside W1 to W3).** The question behind this stage
is why hooks take Fibonacci rather than two-call recursion. Each hook can
widen to a schema, as long as the contract is built from the schema and the
counter-example search learns it (rule 5):
- G1: tail and right folds whose step is any expression over the item, the
  accumulator and integer literals with `+ - *`; the `foldl`/`foldr` lambda
  and the prefix-fits rule are generated from the step.
- G2: two-call recursion whose combine is `F1 op F2` for `op` in `+ - *`,
  with the base cases and the decrements taken from the clauses.
With the WAM in place, a refused shape still compiles, so widening a hook
becomes speed and a contract, not coverage.

## 5. Checks per slice (proposed)

- maraca-pl parses the runtime template and each generated program; the
  lint and allowlist accept them as `dialect`.
- rustc `--edition 2024` builds them with `-C overflow-checks=on` and with
  `-O -C overflow-checks=off`.
- Answers match SWI on fixed inputs for every test predicate.
- **Hook against WAM:** for each predicate a hook accepts, the WAM gives the
  same output on the hook's whole driver domain (`factorial/2` on `0..20`,
  sampled lists for the folds). This checks the hooks as well as the WAM.
- **Rust WAM cross-check:** **Open:** also build the same items with the
  Rust WAM target and compare answers? It is the reference, but its crate is
  large for CI; a local-only check may be enough.
- Each refused instruction and builtin has a test that it is refused.

## 6. Out of scope

Stage 3 bindings, stage 4 clause-body lowering, stage 6 optimizations
(packed cells, lowered emission, kernels), exceptions (`catch/3`,
`throw/1`), `findall/3` and other aggregates, `assert`, floats, strings and
big integers. Each can follow as its own slice once W3 is in.

## 7. Questions for review

1. Default `rattle_backend` after W2: `auto` or still `patterns`? (§3.1)
2. WAM in `.rs` only, or a later `#[partial]` `.rt` form? (§3.2)
3. `Cell` as an enum (proposed) or the Rust WAM's tagged `u64`? (§3.3)
4. Overflow: stop with exit 3 (proposed), or refuse at code generation any
   predicate whose arithmetic could leave `i64`? (§3.3)
5. Rust WAM cross-check in CI or local only? (§5)
6. Slice order: G1 and G2 before, beside or after W1?
