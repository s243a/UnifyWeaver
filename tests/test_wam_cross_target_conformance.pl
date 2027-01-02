:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% test_wam_cross_target_conformance.pl
%
% Cross-target WAM conformance harness. Compiles the SHARED classic
% programs (wam_conformance_fixtures.pl) to each WAM backend that has a
% toolchain on PATH, runs every backend against the SAME query vectors,
% and asserts the results match the single shared spec.
%
% Why: per-target classic-program tests already exist, but each
% re-declares its own fixtures, so a backend can silently diverge from
% the others without any test noticing. This harness is the safety net
% for exactly that: the Haskell `Proceed` and WAT `allocate`
% first-argument-indexing bugs (member/2 wrongly succeeding) are the kind
% of divergence it catches.
%
% INVOCATION is per-target (each adapter owns build + run):
%   - scala  passes the query args straight to GeneratedProgram (its
%     runtime parses "[a,b,c]" etc). It is NOT given 0-arity wrappers:
%     the Scala backend currently loops compiling 0-arity predicates.
%   - elixir / wat synthesise a ground 0-arity wrapper per query
%     (`ctw_N :- pred(args).`) and ask whether ctw_N succeeds — the shape
%     their own runtime tests use, sidestepping per-backend quirks in
%     feeding list args into a predicate entry point.
%
% SPEED. Builds are PER PROGRAM (one small project per program per
% backend) and the query set can be random-sampled to keep CI cheap while
% coverage accumulates across runs. Knobs (environment variables):
%   CONFORMANCE_TARGETS  = scala,elixir   limit which backends run
%   CONFORMANCE_PROGRAMS = member,fib     limit which programs run
%   CONFORMANCE_SAMPLE   = N              random N queries per program (every
%                          query of a conformance_unsampled/1 program)
%   CONFORMANCE_SEED     = N              seed the sampler (reproducible)
%
% Adding a target = implement ct_toolchain/2 + ct_build/4 + ct_run/5
% (+ ct_teardown/2) and register it in conformance_target/1. With no
% CONFORMANCE_TARGETS set, a missing toolchain skips that target.
% CONFORMANCE_TARGETS that names a backend whose executable is not on
% PATH fails the test and names the missing executable.
%
% ct_xfail does NOT swallow infrastructure failures:
%   - ct_xfail/2 tolerates only a genuine query-result mismatch
%     (and logs XPASS when the answer unexpectedly matches).
%   - ct_xfail(Target, Program, wrong(Args)) tolerates a mismatch only of the
%     queries whose argument is in the list Args; the program's other
%     queries must match.
%   - ct_xfail(Target, Program, timeout) tolerates only a timeout.
%   - ct_xfail(Target, Program, build_error(unsupported_instruction(Op)))
%     tolerates only a build error whose opcode is Op.
%   - any other build failure, missing toolchain, runner crash, timeout,
%     or wrong answer is a hard failure.

:- use_module(library(plunit)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).
:- use_module('helpers/smoke_paths', [tmp_root/1]).
:- use_module('wam_conformance_fixtures').
% library(pairs) is loaded before wam_cpp_target so the latter's load-time
% "lists_extra stdlib" directive (guarded by current_predicate(pairs_keys/2))
% short-circuits: without pairs_keys present it would assertz user:intersection
% etc., which clash with library(lists)' static predicates and raise a
% permission error on load.
:- use_module(library(pairs)).
:- use_module('helpers/wam_conformance_loader').
% Offline/opt-in isolation pilot: all compilers still load by default. No CI
% job or selector is changed. CONFORMANCE_LOAD_MODE=selected loads just the
% requested/default families. A full load check remains available explicitly.
% Initialization is at the end, after the target/default registry is defined.

% ============================================================
% Target registry + known-divergence (xfail) registry
% ============================================================

conformance_target(scala).
conformance_target(elixir).
conformance_target(wat).
conformance_target(haskell).
conformance_target(python).
conformance_target(javascript).
conformance_target(go).
conformance_target(rust).
conformance_target(c).
conformance_target(cpp).
conformance_target(kotlin).
conformance_target(kotlin_functions).
conformance_target(fsharp).
conformance_target(fsharp_functions).
conformance_target(r).
conformance_target(r_functions).

%% ct_default_target(Target): runs unless CONFORMANCE_TARGETS overrides.
%  Only scala and elixir run by default. Every other registered backend
%  (wat, haskell, python, go, rust, c, cpp, kotlin, kotlin_functions,
%  fsharp, fsharp_functions, r, r_functions) is opt-in via
%  CONFORMANCE_TARGETS because it builds a per-program project with an
%  external toolchain. Kotlin/F#/R stay opt-in (slow toolchains / Rscript).
%  Dynamic so the missing-toolchain self-test can add a probe default
%  and retract it.
:- dynamic ct_default_target/1.
ct_default_target(scala).
ct_default_target(elixir).

% Per-target adapter clauses are grouped by target, not by predicate.
:- discontiguous ct_build/4.
:- discontiguous ct_run/5.
:- discontiguous ct_teardown/2.
%% ct_xfail/2, ct_xfail/3 and ct_skip/2 may legitimately have zero
%% clauses. Declare them dynamic so calls fail cleanly instead of
%% raising existence_error when no entries remain.
%% ct_xfail(Target, Program) — tolerate a query-result mismatch only.
%% ct_xfail(Target, Program, wrong(Args)) — tolerate a mismatch of these
%%   queries only: a query is named by its one argument.
%% ct_xfail(Target, Program, timeout) — tolerate a timeout only.
%% ct_xfail(Target, Program, build_error(unsupported_instruction(Op)))
%%   — tolerate only a build error whose opcode is Op.
:- dynamic ct_xfail/2.
:- dynamic ct_xfail/3.
:- dynamic ct_skip/2.
:- discontiguous ct_xfail/2.
:- discontiguous ct_xfail/3.
%% Set by the xfail-policy regression tests. Empty unless those tests
%% are running; the harness hooks below only match ct_harness_probe.
:- dynamic ct_probe_mode/1.
%% Directories created by the real-adapter exit-status tests.
:- dynamic ct_contract_dir/1.

% arg_share / stale_arg / arg_live / arg_part / arg_unify / arg_self — literal arg/3 lowers to `arg N, Src, Dest`.
% The backends below do not translate that instruction yet, and only
% that build error is an expected failure.
% elixir: untranslated `arg` throws unsupported_instruction_tokens at build.
ct_xfail(elixir, arg_share, build_error(unsupported_instruction(arg))).
ct_xfail(elixir, stale_arg, build_error(unsupported_instruction(arg))).
ct_xfail(elixir, arg_live, build_error(unsupported_instruction(arg))).
ct_xfail(elixir, arg_part, build_error(unsupported_instruction(arg))).
ct_xfail(elixir, arg_unify, build_error(unsupported_instruction(arg))).
ct_xfail(elixir, arg_self, build_error(unsupported_instruction(arg))).
% Scala: literal `arg 1, Y1, X5` has no parser clause. It used to
% become Raw("arg 1 Y1 X5"), which the runtime fails. The build now
% throws unsupported_instruction_tokens([arg|_]). Only that opcode
% is an expected failure.
ct_xfail(scala, arg_share, build_error(unsupported_instruction(arg))).
ct_xfail(scala, stale_arg, build_error(unsupported_instruction(arg))).
ct_xfail(scala, arg_live, build_error(unsupported_instruction(arg))).
ct_xfail(scala, arg_part, build_error(unsupported_instruction(arg))).
ct_xfail(scala, arg_unify, build_error(unsupported_instruction(arg))).
ct_xfail(scala, arg_self, build_error(unsupported_instruction(arg))).
% wat: literal `arg N, Src, Dest` has no parser clause. The build
% throws unsupported_instruction_tokens([arg|_]). Only that opcode
% is an expected failure.
ct_xfail(wat, arg_share, build_error(unsupported_instruction(arg))).
ct_xfail(wat, stale_arg, build_error(unsupported_instruction(arg))).
ct_xfail(wat, arg_live, build_error(unsupported_instruction(arg))).
ct_xfail(wat, arg_part, build_error(unsupported_instruction(arg))).
ct_xfail(wat, arg_unify, build_error(unsupported_instruction(arg))).
ct_xfail(wat, arg_self, build_error(unsupported_instruction(arg))).
% findall_share: the collected V-V pair does not satisfy A == B,
% and the alias-group pair does not either.
ct_xfail(c, findall_share).
% wat: findall_share_ok(ok) and findall_share_alias(ok) are both false.
ct_xfail(wat, findall_share).
% c: two different findall answers come back as the same variable.
ct_xfail(c, findall_fresh).
% scala: findall_share_distinct/1 answers false (expected true).
ct_xfail(scala, findall_fresh).
% wat: findall_share_distinct(ok) is false.
ct_xfail(wat, findall_fresh).
% wat: ctail([tk(a)], a, []) is false. The other nested queries match.
ct_xfail(wat, nested).
% wat: both cbuild_chk queries are false.
ct_xfail(wat, buildnest).
% wat: crepeat(a) is false. csame/2 still matches.
ct_xfail(wat, repeatvar).
% wat: share_hd_read(yes) is false. The ground `no` queries still match.
ct_xfail(wat, sharevar).

% nan_ident, haskell (2026-12-12): cnan_ident/1([ok]) expected true, got false.
% The goal is `X is nan, X == X`.
ct_xfail(haskell, nan_ident).
% build_head (2026-12-26): p(f(X, b), X) called as p(Y, a) leaves the X inside
% Y unbound, so both shapes fail and `wrong` succeeds.
ct_xfail(wat, build_head).

%% ct_xfail(Target, ProgramName)
%  (Target, program) pairs known to diverge from the shared spec.
%  Only a query-result mismatch is tolerated (logged, not failed).
%  An unexpected full match (xpass) is logged so the entry can be
%  retired once the gap is fixed. Build failures, missing toolchains,
%  runner crashes, and timeouts are hard failures on this form.
%  ct_xfail(Target, Program, timeout) expects a timeout.
%  ct_xfail(Target, Program, build_error(unsupported_instruction(Op)))
%  expects a build error whose opcode is Op and nothing else.
%
%  WAT member/builtins USED to be xfail. Both are fixed in
%  wam_wat_target.pl (and templates/targets/wat_wam/state.wat.mustache):
%   - member: read-mode argument unification was unimplemented (unify_*
%     read-mode branches were nops; no S register), so get_structure/
%     get_list matched only the functor and element mismatches went
%     undetected. Added an S register (heap arg pointer at 65568),
%     wired get_structure/get_list to set it and unify_variable/
%     unify_value/unify_constant to consume successive arg cells, and
%     made get_list also accept a tag-3 [|]/2 compound as a list cell
%     (the compiler emits the outer list as put_list/tag-4 but nested
%     cons as put_structure [|]/2/tag-3 — the same ./2-vs-[|]/2 split
%     handled in the other backends), via a generated $cons_op1 global.
%   - builtins: eval_arith lacked // and mod, AND functor_arity_of
%     mis-parsed '///2' (split on '/' expecting two parts) to arity 0,
%     so // structures were skipped by eval_arith's arity-2 dispatch.
%     Fixed functor_arity_of to take the last '/'-component and added
%     //, mod (with zero guards and floored mod). cmp/eq already worked.
%
%  WAT fib USED to be xfail: cfib(10,54) wrongly succeeded. Root cause
%  (now fixed in wam_wat_target.pl): peephole_fused_arith rewrites
%  `F is F1+F2` into a single fused_is_add(Dest,Src1,Src2), and the WAT
%  handlers for the fused is/* forms (add/sub/mul and the _const variants)
%  called $bind_reg_deref to STORE the result into Dest unconditionally,
%  never checking an already-bound Dest. So a recursive predicate result
%  check (F bound to the queried value) always succeeded by clobbering F.
%  Added $is_unify_int (bind if unbound, else integer-equality check,
%  mirroring builtin_is) and routed all five fused forms through it.
%  (The non-fused is/2 path was already correct, which is why cbi_arith
%  passed — fib was the only program hitting the fused result-check.)

%  (Elixir append/reverse used to be xfail here: a freshly-constructed
%  list ("./2", from put_list) would not unify against an already-GROUND
%  list compound ("[|]/2", from put_structure) in a clause head, so
%  capp([a],[b],[a,b]) returned false while capp([a],[b],X), X=[a,b]
%  succeeded. Root cause: unify/3's compound clause demanded identical
%  functor names, never applying the ./2 <-> [|]/2 cons-cell aliasing
%  that the get_structure match path already used. Fixed in
%  wam_elixir_target.pl; both programs are now conformant and the xfails
%  are removed.)

%  Haskell builtins. The conformance driver
%  (tests/fixtures/haskell_conformance_driver.hs) runs a 0-arity wrapper
%  whose atoms are baked into the compiled instruction stream, which
%  removed the atom-interning mismatch that sank the earlier throwaway
%  driver (fib/ack discriminate correctly).
%
%  member/append/reverse USED to be xfail here, all failing on heap-built
%  cons lists. Root causes (now fixed in wam_haskell_target.pl):
%   1. unifyVal/unifyValues did NO structural unification (identity +
%      var-binding only) — added a shared structural unifyTerms.
%   2. the cons functor "[|]/2" interned to its own id, distinct from
%      atomDot. A structure is now stored under its bare name, and [|] is
%      atomDot.
%   3. GetValue had its own inline unify bypassing the above — now routed
%      through unifyVal.
%   4. THE multi-element bug: building [a|X] with X a set_variable tail
%      placeholder emitted VList [a, X] (X as a 2nd ELEMENT) instead of a
%      cons cell, and put_structure filling X did not bind the embedded
%      var. addToBuilder now emits Str atomDot [hd, tl] for a partial
%      tail and binds the placeholder var on finalize. This fixed member,
%      append, AND reverse on lists of any length; the xfails are removed.
%
%  builtins USED to be xfail (=/2 and //,mod). Both fixed in
%  wam_haskell_target.pl:
%   - // (interns as "///2") and / ("//2") evaluated to Nothing because
%     the arity-stripper used takeWhile (/= '/'), which truncates any
%     operator that contains '/'. The name has no arity now, so nothing is
%     stripped. (cbi_arith's 17//5 + 17 mod 5 now folds.)
%   - =/2 is emitted by the compiler as BuiltinCall "=/2" but had no
%     handler, so it fell to the default branch and always failed
%     (cbi_eq(foo) -> false). Added a handler routing through unifyVal.
%  fib/ack already passed, so +/-/comparison and is/2 bound-LHS checking
%  were fine; with these two fixes the Haskell adapter is fully green.

%  Go (now fully conformant; the WAM runtime is exercised here via
%  prefer_wam(true), since its default strategy is the dataflow/stream
%  backend, not the shared WAM pipeline). Onboarding surfaced four gaps,
%  all since fixed:
%   - is/2 produced a Float for every result, and Unify is type-strict
%     (Integer never unifies with Float), so `R is N + 1` failed whenever
%     R was bound to a ground Integer. Integral results now wrap as Integer
%     (state.go.mustache) — fixed fib/ack.
%   - nested-arithmetic (cbi_arith): the compiler builds `+(+(A,B),C)`
%     outer-first, emitting a set_variable placeholder into the outer arg
%     and then a put_structure into that placeholder register; put_structure
%     overwrote the register but never bound the embedded placeholder, so
%     the outer arg stayed unbound and evalArithmetic gave up at depth >= 2.
%     PutStructure now binds an unbound placeholder it overwrites
%     (wam_go_target.pl) — this also fixes list TAIL cells built the same
%     way (the ./2-vs-[|]/2 class).
%   - member/reverse (cons-cell traversal): two further GetList bugs —
%     (a) it recognised only the outer *List cell, not the inner "[|]/2"
%     *Structure tail cells (added consHeadTail in state.go.mustache), and
%     (b) it tested isUnbound BEFORE deref, so a *bound* variable tail was
%     mistaken for unbound and sent into write mode (now derefs first).

%  Rust is now fully conformant. The Rust WAM runtime had the same gap
%  family as Go, plus a missing =/2; the fixes (wam_rust_target.pl /
%  templates/targets/rust_wam/state.rs.mustache):
%   - =/2 had NO handler in execute_builtin (the compiler emits `X = Y` as
%     builtin_call =/2), so even `a = a` returned false. Added a handler
%     routing through unify(). This made fib and builtins pass.
%   - set_variable did not write the fresh var into the current
%     structure/list arg slot (unlike set_value/set_constant), so terms
%     with a variable argument had their args misaligned — now calls
%     set_heap_or_list.
%   - nested arithmetic: put_structure into a placeholder register did not
%     bind the embedded placeholder, and eval_arith did not deref Unbound.
%     Both fixed; nested cbi_arith now evaluates.
%   - cons-cell aliasing added to get_list (accepts "[|]/2"/"./2" Str and
%     Ref, derefs before the unbound test) and to unify (List <-> cons Str,
%     empty-list <-> "[]" atom).
%   - put_constant/get_constant emitted Value::Atom("28") for the integer
%     28 (unlike set_/unify_constant, which already used Value::Integer), so
%     `R is <expr>` with R bound to a ground integer (the head arg) failed —
%     is/2's result match handles Unbound/Integer/Float, not Atom. Now route
%     through rust_const_value; this made builtins conformant.
%   - switch_on_constant_fallthrough had NO codegen, so it fell to the
%     unknown-instruction comment and was dropped from the emitted vector.
%     That shifted every later label PC by one: backtracking into a clause
%     chain landed one instruction PAST retry_me_else, so the choice point's
%     next_pc was never advanced and execution looped on the same clause
%     (returning false at the step_limit). Any predicate indexed on a
%     constant first argument with 3+ clauses hit this — fib (cfib(0/1/N))
%     and ack (cack(0,_)/cack(M,_)). Added the instruction with proper
%     fallthrough semantics (jump on a table hit; advance to the try_me_else
%     chain on unbound/miss — never fail). fib and ack are now conformant.
%   - the list model (member/append/reverse) needed four fixes:
%     (a) a partial list whose tail is still an unbound variable
%         ([a|X2] then X2=[b|X3]) was materialised as Value::List([a,X2]),
%         treating the tail var as a SECOND ELEMENT; get_list then peeled a
%         wrong tail and member(z,...) bound the var and wrongly succeeded.
%         set_heap_or_list now keeps such a cell as a "[|]/2" cons so the
%         tail var derefs to the rest of the list.
%     (b) switch_on_term had no codegen and was dropped (same label-shift
%         class as switch_on_constant_fallthrough: a skipped trust_me made
%         the choice point loop). Unknown instructions now emit a real NoOp,
%         preserving PC alignment; falling through to the try chain is
%         correct for indexing hints.
%     (c) get_constant [] now matches an empty Value::List (append's base
%         case capp([],L,L) sees the peeled tail as Value::List([])).
%     (d) get_value did only raw equality + unbound-binding; it now routes
%         through unify(), so it follows heap Refs and structurally unifies
%         the accumulated result list (append/reverse output).
%  The runner driver keeps vm.step_limit as a guard against accidental
%  non-termination.

%% ct_skip(Target, ProgramName)
%  Stronger than xfail: do NOT even build/run this (target, program).
%  Used when *generation itself* is unusable, not just the answer.
%
%  WAT append/reverse USED to be skipped: the parser had no working clause
%  for the `switch_on_term` first-arg index that list-recursive predicates
%  emit (its `parse_term_entries` expected an old operand format), so it
%  fell to the `unrecognized instruction -> allocate` fallback and either
%  looped on warnings or silently failed to generate. Fixed by emitting an
%  empty (unindexed) switch_on_term header on register 0 -- the try_me_else
%  chain alone is correct -- mirroring switch_on_term_a2. With generation
%  working, the output-list unification then needed the same fix as the
%  read path: $unify_regs did only SHALLOW (tag+payload) equality, so a
%  constructed cons (tag-3 [|]/2) would not match an already-ground list
%  cell (tag-4) and append/reverse returned false on correct answers. It
%  is now recursive and cons-aware ($unify_addrs). Both are conformant;
%  the skips are removed.

%  Kotlin (CONF-KOTLIN, 2026-07-12). Adapter registered (opt-in). All classic
%  programs green after KT-ARITH-SLASH-FUNCTOR + KT-LIST-BACKTRACK +
%  KT-Y-ENV-RECURSION (no remaining kotlin ct_xfail entries).

%  F# (CONF-FSHARP, 2026-07-15). Adapter registered (opt-in). Measured:
%   - Green: member, fib, ack, builtins, append, reverse on interpreter.
%   - append / reverse ALSO green under emit_mode(functions) after
%     FS-LIST-PARTIAL-TAIL (2026-07-15): GetValue routes through
%     unifyVal/unifyTerms so ground Str("[|]",…) result spines unify with
%     compact VList. Builder was already correct; open-tail
%     `capp([a],[b],X),X=[a,b]` already passed via =/2.
%   - fsharp_functions + builtins: FIXED FS-FUNCTIONS-BUILTINS-LOWER
%     (2026-07-15). Stall was not cbi_eq/=/2 — parse_functor_fs soft-cut
%     on the first "/" so put_structure `///2` (integer-div) failed mid
%     emit of cbi_arith and lower_all_fs never finished. Last-slash parse
%     (Scala/R/Lua shape) unblocks all three builtins lowers; =/2 already
%     delegated to step via emit_one_fs(builtin_call).

%  ---------------------------------------------------------------
%  Head-shape programs (wide / nested / emptylist, added 2026-08-06)
%  ---------------------------------------------------------------
%  These three programs were added after the WAM-Go runtime-parser
%  bring-up (PARSE-GO) found eight defects in a backend that was
%  registered here and green on all six classic programs. The classics
%  are all arity <= 3 with flat list/atom arguments, so nothing
%  exercised: argument registers above A8, a structure nested inside a
%  cons-cell head, the cons TAIL after such a nested structure, or `[]`
%  reached as a tail versus written as a literal.
%
%  Adding them immediately found live divergences in two more mature
%  backends. Both are recorded as xfail below so the suite stays green;
%  each has a task card in docs/WAM_FLEET_GAP_TASKS.md.
%
%  Measured 2026-08-06 across every backend buildable in this
%  environment (go, python, c, cpp, rust, wat):
%    - go, python, cpp, wat: all three programs green.
%    - `wide` is green everywhere except the WAM-Go bug it was written
%      for, which is fixed — so it is a pure regression guard now.
%
%  C / nested — FIXED 2026-08-06 (CONF-FIX-C-NESTED). ctail/3
%  destructures `[tk(X)|R]` and then unifies the cons tail R. It returned
%  false on `ctail([tk(a),tk(b)], a, [tk(b)])` and SIGSEGV'd the
%  generated binary on `ctail([tk(a)], a, [])`.
%
%  Root cause: the C runtime carried a single S register, but the
%  compiler emits a nested term INTERLEAVED with the enclosing term's
%  arguments — `get_list; unify_variable; get_structure; unify_variable;
%  unify_variable` — so the nested get_structure overwrote the pointer to
%  the cons tail. The final unify_variable then read past the heap top
%  (S=4 with H=4 for a one-element list): a wrong answer at -O0, a fault
%  at -O1. Fixed by saving S with an argument countdown around nested
%  read-mode terms (WamArgCtx in wam_runtime.h); the depth is restored on
%  backtracking so a clause that fails mid-head leaves nothing behind.
%  Same class as the WAM-Go write-context bug fixed in PARSE-GO.

%  Rust / nested + emptylist — FIXED 2026-08-06 (CONF-FIX-RUST-NESTED,
%  CONF-FIX-RUST-EMPTYLIST). Three separate defects, all in head
%  unification and none list-specific:
%
%   1. get_structure tested is_unbound on the RAW register. A variable
%      that is already bound is still *typed* Unbound, so an already-bound
%      argument went down the write branch, which builds a fresh structure
%      over the incoming value and reports success. `cnest([tk(a)], z)`
%      therefore returned TRUE -- a head matched a list whose element it
%      should have rejected. GetList already carried this fix and its
%      comment; get_structure had never been given it.
%
%   2. The get_structure read branch for a compound held directly in a
%      register rebuilt the functor key as format!("{}/{}", f, len).
%      Value::Str already stores the functor arity-qualified (put_structure
%      builds Str("s/1", ..)), so the key came out "s/1/1" and never
%      matched. This is what made ckind/2's three-way discrimination on the
%      inner functor match nothing at all.
%
%   3. unify_constant used raw equality plus an is_unbound short-circuit.
%      Both halves were wrong for a list tail: Value::List([]) and
%      Atom("[]") are the same term written two ways (so `cone(a,[a])`
%      failed), and the short-circuit accepted ANY unbound tail without
%      dereferencing or binding it (so `cone(a,[a,b])` succeeded). Now
%      routed through unify(), which already knows both aliasings --
%      the same treatment GetValue was given earlier.

%  C / repeatvar — FIXED 2026-08-09 (card CONF-FIX-C-EQ-DEREF; the card
%  name records where the symptom pointed, not where the bug was). It is
%  not the nested-head class fixed in CONF-FIX-C-NESTED either — C passed
%  all of `nested` throughout. Narrowed by binding each slot separately
%  after `T = p(A,B), csame(T, a)`:
%    A == a   -> FALSE      (first slot never bound)
%    B == a   -> true
%    A == B   -> FALSE
%  ==/2 was innocent: `wam_term_strict_equal` derefs correctly, and the
%  slot really was unbound. The defect was in INSTR_UNIFY_VARIABLE's READ
%  branch, which did `*cell = H_array[S]` — a by-value copy. For a bound
%  cell that is fine (REF/ATOM/STR/LIST each carry their own identity),
%  but VAL_UNBOUND carries no address, so the register ended up holding
%  its OWN fresh variable instead of an alias of the heap slot. The
%  repeated head variable in `csame(p(X, X), X)` then aliased X with the
%  SECOND slot (via unify_value) and bound that one from `get_value X, A2`,
%  leaving the first slot untouched. Read mode now installs a VAL_REF at S
%  when the cell is unbound, mirroring what the write branch already did.
%
%  Why `=/2` hid it and only `==/2` exposed it: `T = p(a,a)` re-unifies,
%  so it happily binds the still-unbound first slot and succeeds. Only an
%  identity comparison shows the binding never happened — which is exactly
%  why crepeat/1 is written with ==/2.

%  Elixir + R / buildnest — FIXED 2026-08-10. `buildnest` is the suite's
%  only WRITE-mode program, and it only became a real check on
%  2026-08-09: `cbuild_chk/1` used `=/2`, which re-unifies and therefore
%  reported success even when the head never bound the caller's output at
%  all. Switched to `==/2` while root-causing the WAM-Scala nqueens hang,
%  and four arms went red. Scala and Kotlin were fixed then; Elixir and R
%  are fixed now, so the harness carries no xfail again.
%
%  R was ONE bug, and it was the binding half, not the nesting half —
%  the three-way probe came back cons-only FALSE, struct-only FALSE,
%  struct-inside-cons FALSE, i.e. even flat construction failed.
%  `append_build_arg` gated its bind-through on `target_reg >= 101L`
%  (X/Y only). Correct for put_structure/put_list, where an A register is
%  body staging and binding its previous occupant aliases an unrelated
%  live variable; wrong for get_structure/get_list write mode, where the
%  A register holds the caller's output variable. Build frames now carry
%  `bind_through`, set by the get-family only. R already had a
%  `read_stack`/`build_stack` pair, so nesting was never the problem —
%  both arms share the runtime and both went green on the one fix.
%
%  Elixir was TWO bugs in sequence:
%    1. the same caller-binding defect (fixed 2026-08-09): write mode
%       overwrote `state.regs[ai]` without binding the variable it held.
%       Flat construction went false -> true on that alone.
%    2. nested write contexts. Write mode appended each argument at
%       `heap_len` as it arrived, which assumes the term stays
%       contiguous. A nested term allocates its own functor cell at
%       `heap_len`, in the middle of the enclosing term's argument
%       region, so the enclosing cons tail landed above the nested term
%       and the cons cell was never completed. get_structure/get_list now
%       RESERVE their argument cells up front and the write context
%       carries the destination address — the C runtime's WamArgCtx
%       treatment, expressed in Elixir's map-heap terms.
%
%  Scoped deliberately: the reserved-cell form is a THIRD write_ctx
%  shape, `{:write_ctx, dest, n}`, and only the get-family emits it.
%  put_structure/put_list keep the appending `{:write_ctx, n}` form,
%  because their `set_*` handlers never consume the counter at all and
%  the compiler emits nested puts args-first, so contiguity does hold
%  there. Both consumer clauses live side by side in step_unify_*.
%
%  Both fixes had to be applied twice — once in the interpreter runtime
%  and once in the lowered emitter — because the Elixir conformance arm
%  builds with `emit_mode(lowered)`. Fixing only the interpreter changed
%  nothing observable, which is the same trap CONF-FIX-FSHARP-LOWERED-
%  GETVALUE recorded.

%  R (CONF-R). Adapter registered (opt-in via CONFORMANCE_TARGETS=r[,r_functions]).
%  runtime_parser(off) is pinned so generation is deterministic: classic
%  queries use 0-arity wrappers (no CLI term parsing); R's default is
%  native(parse_term), which is unused on the wrapper path.
%
%  Measured maturity (interpreter + functions): all classic programs green
%  after R-SWITCH-INDEX-CONFORMANCE. Both switch_on_constant_fallthrough
%  and switch_on_term_a2 map to the existing SwitchOnTerm() no-op so the
%  complete try/retry/trust chain retains every backtracking alternative.
%  No new runtime/indexing machinery.

% nan_ident: SWI answers true for `X is nan, X == X`. These backends
% answer false (nan is not an arithmetic constant, or float == is numeric).
ct_xfail(python, nan_ident).
ct_xfail(javascript, nan_ident).
ct_xfail(go, nan_ident).
ct_xfail(c, nan_ident).
% elixir: cnan_ident(ok) is false; nan is not an arithmetic constant.
ct_xfail(elixir, nan_ident).
% scala: cnan_ident/1 answers false (`X is nan, X == X` expected true).
ct_xfail(scala, nan_ident).
% wat: cnan_ident(ok) is false (`X is nan, X == X`).
ct_xfail(wat, nan_ident).

% findall_functor: a findall over between/3 (3000 answers), then
% functor(T, f, 8) bound to f(b,...); every saved answer must still be
% unbound. Rust passes since its findall answers got their own "_FA"
% names. The failures below are older gaps, the same on main:
% python: findall over between/3 does not return its answers.
ct_xfail(python, findall_functor).
% c, r, r_functions: findall_functor_apart(ok) answers false.
ct_xfail(c, findall_functor).
ct_xfail(r, findall_functor).
ct_xfail(r_functions, findall_functor).
% scala: findall_functor_apart(ok) answers false (seen in CI; Scala's
% findall_fresh entry above is the same kind of gap).
ct_xfail(scala, findall_functor).
% haskell, fsharp: no between/3, so the findall is empty and length/2 fails.
% They answered true for as long as an empty findall ended the clause with
% success (see findall_after).
ct_xfail(haskell, findall_functor, wrong([ok])).
ct_xfail(fsharp, findall_functor, wrong([ok])).
ct_xfail(fsharp_functions, findall_functor, wrong([ok])).
% elixir: crashes with {:unknown_builtin, "between/3", 3}. wat: TRAP.
% A crash is not a wrong answer, so these are skips (lost coverage, not
% passes) until those backends support between/3.
ct_skip(elixir, findall_functor).
ct_skip(wat, findall_functor).
% elixir: the called bagof/3 and setof/3 crash on these goals.
ct_skip(elixir, bagof_term).
ct_skip(elixir, bagof_inner).
ct_skip(elixir, bagof_sum).
ct_skip(elixir, bagof_result).
ct_skip(elixir, bagof_fixed).
% fsharp, scala: integers have 32 bits, so the program does not compile.
ct_skip(scala, agg_big).
ct_skip(fsharp, agg_big).
ct_skip(fsharp_functions, agg_big).
% rust: refuses the groups of a bagof/3 in the clause body; the cell engine's
% are tested in test_wam_rust_r6b_meta_on_cells.pl.
ct_skip(rust, bagof_sum).
ct_skip(rust, bagof_result).
ct_skip(rust, bagof_fixed).
% haskell: arg/3 into the argument's own variable binds that variable to
% itself, and the program loops (2026-12-26).
ct_skip(haskell, arg_self).

% cond_cut needs a cut barrier of its own for a condition. These targets
% compile in the legacy cut_ite mode (no ite_use_y_level(true)), where every
% `!` is the clause's cut and cut_ite drops one choice point: a cut inside a
% condition, at its top level or nested, cannot be kept local. The targets
% with get_level/cut Yn must pass.
ct_xfail(c, cond_cut).
ct_xfail(wat, cond_cut).
ct_xfail(c, cond_cut_all).
ct_xfail(wat, cond_cut_all).
% goal_cut: the same mode gives a negation the clause's cut, so when it
% fails, the goals before it and the next clause are lost too.
ct_xfail(c, goal_cut).
ct_xfail(wat, goal_cut).
% wat: `!` drops every choice point, the caller's included, and a clause
% `p(X, Y) :- X > 1, !, ...` whose test fails does not reach the next clause.
ct_xfail(wat, cut_caller).
% wat: findall/3 with a goal that calls a user predicate has no answers to
% return, also `findall(X, p(X), L), L == [1, 2]` on its own (measured
% 2026-12-24, before and after init_branch_vars/3).
ct_xfail(wat, findall_var).
% build_answers needs the same findall/3; build_term passes.
ct_xfail(wat, build_answers).

% findall_live*, findall_result, sum_result, findall_after, findall_nested,
% count_after, findall_term, count_term (measured 2026-12-26, every query).
% Each entry names the queries that an older fault of the runtime makes wrong;
% the others must be right.
% c: begin_aggregate takes findall, bagof and setof only, so sum/1 and count
% fail.
ct_xfail(c, findall_live_sum, wrong([all])).
ct_xfail(c, sum_result, wrong([alias, share, empty, bound])).
ct_xfail(c, count_after, wrong([none_true, one_true])).
ct_xfail(c, count_term, wrong([count, none])).
% scala: collects a list for every kind of aggregate, also sum/1.
ct_xfail(scala, findall_live_sum, wrong([all])).
ct_xfail(scala, sum_result, wrong([alias, share, empty, bound])).
ct_xfail(scala, count_after, wrong([none_true, one_true])).
ct_xfail(scala, count_term, wrong([count, none])).
% r, r_functions: a variable left unbound in a compound findall answer cannot
% be bound afterwards.
ct_xfail(r, findall_live_new, wrong([all])).
ct_xfail(r_functions, findall_live_new, wrong([all])).
% fsharp, haskell: the result overwrites a bound term: a mismatch succeeds, and
% a variable in the term stays unbound.
ct_xfail(fsharp, findall_result, wrong([bound, mismatch])).
ct_xfail(fsharp, sum_result, wrong([mismatch])).
ct_xfail(fsharp_functions, findall_result, wrong([bound, mismatch])).
ct_xfail(fsharp_functions, sum_result, wrong([mismatch])).
ct_xfail(haskell, findall_result, wrong([bound, mismatch])).
ct_xfail(haskell, sum_result, wrong([mismatch])).
% findall_partly (measured 2026-12-31, every query): a result that is known in
% part. c: bag/1 and set/1 fail, as every aggregate_all/3. cpp: when the result
% does not match, the query ends there, and the next clause is not tried.
% fsharp, haskell, wat: as in findall_result, so the three queries that must
% fail succeed, and undo is right by chance.
ct_xfail(c, findall_partly, wrong([bag, set])).
ct_xfail(cpp, findall_partly, wrong([undo])).
ct_xfail(fsharp, findall_partly, wrong([open, rest, last, term, inner, fresh, bag, set, mismatch, short, long])).
ct_xfail(fsharp_functions, findall_partly, wrong([open, rest, last, term, inner, fresh, bag, set, mismatch, short, long])).
ct_xfail(haskell, findall_partly, wrong([open, rest, last, term, inner, fresh, bag, set, mismatch, short, long])).
ct_xfail(wat, findall_partly, wrong([rest, last, term, inner, fresh, bag, set, mismatch, short, long])).
% findall_fixed, bagof_fixed (measured 2027-01-01, every query): a constant
% template. The same queries are wrong when the template is a variable that the
% goal binds to the constant: c, scala: no aggregate_all/3, as in agg_inner; c:
% no floats, and the called bagof/3 as in bagof_inner. go: [] in an answer, and
% no groups. r: the groups of a called bagof/3. wat: no lists and floats.
ct_xfail(c, findall_fixed, wrong([float, bag, set, sum, sum_none, max, min])).
ct_xfail(scala, findall_fixed, wrong([set, sum, sum_none, max, min])).
ct_xfail(go, findall_fixed, wrong([nil, inner])).
ct_xfail(wat, findall_fixed, wrong([number, float, nil, none, branch, inner, conj, bag, set])).
ct_xfail(c, bagof_fixed, wrong([all, group, group_split])).
ct_xfail(scala, bagof_fixed, wrong([all, set, group, group_next])).
ct_xfail(go, bagof_fixed, wrong([group, group_next])).
ct_xfail(r, bagof_fixed, wrong([group_next])).
ct_xfail(r_functions, bagof_fixed, wrong([group_next])).
% agg_inner, agg_expr, bagof_inner (measured 2026-12-27, every query): the same
% faults as in the clause body. c, scala: every kind of aggregate_all/3 collects
% a list, or fails. wat: no lists, and one accumulator for nested aggregates.
ct_xfail(c, agg_inner, wrong([bag, after, count, else_arm, findall_in, forall, in_count, in_findall, max, max_expr, min, not_wrong, once, or_arm, redo, set, sum, sum_expr, term, then_arm, zero])).
ct_xfail(scala, agg_inner, wrong([max_none, after, count, else_arm, findall_in, forall, in_count, in_findall, max, max_expr, min, not_wrong, once, or_arm, redo, set, sum, sum_expr, term, then_arm, zero])).
ct_xfail(wat, agg_inner, wrong([bag, findall_in, in_count, in_findall, in_findall_none, not_wrong, set])).
ct_xfail(c, agg_expr, wrong([max, min, outside, plain, sum, sum_none, sum_term])).
ct_xfail(scala, agg_expr, wrong([max, min, outside, plain, plain_none, sum, sum_none, sum_term])).
ct_xfail(wat, agg_expr, wrong([plain_none])).
% c, scala, r: the called bagof/3. go, rust: in line without groups, or refused
% by the old engine.
ct_xfail(c, bagof_inner, wrong([count_in, hat])).
ct_xfail(scala, bagof_inner, wrong([count_in, hat, set])).
ct_xfail(r, bagof_inner, wrong([count_in, set])).
ct_xfail(r_functions, bagof_inner, wrong([count_in, set])).
ct_xfail(go, bagof_inner, wrong([in_findall])).
ct_xfail(rust, bagof_inner, wrong([in_findall])).
% agg_num, agg_big, bagof_sum, bagof_result. c, scala: as agg_inner. wat: no
% floats and lists.
% c, r: a number beyond the range of an int is not exact, or a float. javascript:
% an integer keeps its low 32 bits. r: a called bagof/3 cannot run a findall/3 or
% aggregate_all/3 in its goal. go: no groups. cpp: the groups come in
% the order they are found, not sorted by the free variables (find_first).
ct_xfail(c, agg_num, wrong([sum_half, sum_whole, sum_ints, max_int, max_float, min_int, min_float, tie_max_int, tie_max_float, tie_min_int, tie_min_float, set_atoms, set_ints])).
ct_xfail(scala, agg_num, wrong([tie_max_int, tie_max_float, tie_min_int, tie_min_float, sum_half, sum_whole, sum_ints, max_int, max_float, min_int, min_float, max_none, min_none, set_atoms, set_ints])).
ct_xfail(wat, agg_num, wrong([tie_max_int, tie_max_float, tie_min_int, tie_min_float, sum_half, sum_whole, max_int, max_float, min_float, max_none, min_none, set_atoms, set_ints])).
ct_xfail(c, agg_big, wrong([sum, max_up, max_down, min_up, min_down, mix_max_int, mix_max_float, mix_min_int, mix_min_float, mix_less])).
ct_xfail(r, agg_big, wrong([sum, max_up, max_down, min_up, min_down, mix_max_int, mix_max_float, mix_min_int, mix_min_float, mix_less])).
ct_xfail(r_functions, agg_big, wrong([sum, max_up, max_down, min_up, min_down, mix_max_int, mix_max_float, mix_min_int, mix_min_float, mix_less])).
ct_xfail(wat, agg_big, wrong([mix_max_int, mix_max_float, mix_min_int, mix_min_float, mix_less])).
ct_xfail(javascript, agg_big, wrong([rounded, mix_min_int, mix_min_float])).
ct_xfail(c, bagof_sum, wrong([bag, bag_next, set, set_next, all])).
ct_xfail(scala, bagof_sum, wrong([bag, bag_next, set, set_next, all])).
ct_xfail(r, bagof_sum, wrong([bag, bag_next, set, set_next, all])).
ct_xfail(r_functions, bagof_sum, wrong([bag, bag_next, set, set_next, all])).
ct_xfail(go, bagof_sum, wrong([bag, bag_next, set, set_next])).
ct_xfail(cpp, bagof_result, wrong([find_first])).
ct_xfail(go, bagof_result, wrong([find, find_first, find_next, set, set_next, count, count_next, own, own_next, nested, nested_next])).
ct_xfail(c, bagof_result, wrong([find, find_first, find_next, set, set_next, count, count_next, own, own_next, nested, nested_next, hat])).
ct_xfail(scala, bagof_result, wrong([find, find_first, find_next, set, set_next, count, count_next, own, own_next, nested, nested_next, hat])).
ct_xfail(r, bagof_result, wrong([find, find_first, find_next, set, set_next, count, count_next, own, own_next, nested, hat])).
ct_xfail(r_functions, bagof_result, wrong([find, find_first, find_next, set, set_next, count, count_next, own, own_next, nested, hat])).
% term_names (measured 2026-12-27, every query). list_*: the constructor of a list
% has the name `.` in the runtime, or two names. order: aggregate_all(set(T), ..)
% is not the sorted list. c, wat: a term with the name '5' is not named by the atom,
% and functor/3 with the name / does not make 8 / 2. elixir, rust: a name with a
% slash is cut at the wrong one. python: X is T fails for / and //.
ct_xfail(python, term_names, wrong([quotient, divide, list_name, list_dot, list_make, list_make_dot])).
ct_xfail(javascript, term_names, wrong([list_make_dot])).
ct_xfail(go, term_names, wrong([list_name, list_dot, list_make_dot])).
ct_xfail(rust, term_names, wrong([slash, slash_part, list_name, list_dot, list_make_dot])).
ct_xfail(c, term_names, wrong([divide, digit, order, list_name, list_dot, list_make_dot])).
ct_xfail(cpp, term_names, wrong([order, order_wrong])).
ct_xfail(elixir, term_names, wrong([divide, divide_name, slash, order, order_wrong, list_name, list_dot,
    list_make_dot])).
ct_xfail(wat, term_names, wrong([divide, digit, order])).
ct_xfail(scala, term_names, wrong([order])).
% name_goal: catch/3 does not find the clauses of a goal, or of a recovery, that is
% a term with arguments. wat has no catch/3, and traps.
ct_xfail(python, name_goal, wrong([goal_true, recovery])).
% javascript name_goal now matches SWI: catch/3 runs a goal that is a term.
ct_xfail(c, name_goal, wrong([caught, goal_true, recovery])).
ct_xfail(r, name_goal, wrong([caught, goal_true])).
ct_xfail(r_functions, name_goal, wrong([caught, goal_true])).
ct_xfail(elixir, name_goal, wrong([recovery])).
ct_xfail(scala, name_goal, wrong([caught, goal_true, recovery])).
ct_skip(wat, name_goal).
% same_variable. elixir, scala, wat: no literal arg/3. c: copy_term(T, T) fails.
ct_xfail(Target, same_variable, build_error(unsupported_instruction(arg))) :-
    member(Target, [elixir, scala, wat]).
ct_xfail(c, same_variable, wrong([copy])).
% head_answers, head_collect (measured 2026-12-27, every query). wat: a term in a
% clause head does not reach a caller with an unbound argument (as build_head); its
% lists and findall/3 as above, and `diff` traps. python, javascript, r, scala: `sh`
% binds the variable of p(f(W), W) after the call, and f(W) does not see it. scala:
% no switch_on_structure. thr: catch/3 does not find the clauses of the goal. three:
% answers of findall/3 share their variables. c, go: aggregates as above.
ct_xfail(wat, head_answers, wrong([two, two2, nest, lst_len, lst2, sh, app, app_split, app_open, rev, mk,
    inner, chk, chk2, tree, univ, arith, dbl_twice])).
ct_xfail(Target, head_answers, wrong([sh])) :-
    member(Target, [python, javascript, r, r_functions, scala]).
ct_xfail(go, head_answers, wrong([part2])).
ct_xfail(c, head_answers, wrong([copy])).
ct_xfail(elixir, head_answers, wrong([dbl_twice])).
ct_skip(wat, head_collect).
ct_xfail(scala, head_collect, build_error(unsupported_instruction(switch_on_structure))).
% javascript head_collect thr now matches SWI: catch/3 keeps the structured ball.
ct_xfail(go, head_collect, wrong([pair_sum, nested])).
ct_xfail(c, head_collect, wrong([pair_count, pair_set, pair_sum, thr, set_new, twin])).
ct_xfail(r, head_collect, wrong([three, thr, twin, nested])).
ct_xfail(r_functions, head_collect, wrong([three, thr, twin, nested])).
ct_xfail(Target, head_collect, wrong([twin, nested])) :-
    member(Target, [fsharp, fsharp_functions]).
% head_lists (measured 2026-12-28, every query). next: member/2 gives its first
% answer only. open, not_open: a list with an open tail counts as ended. elixir:
% member/2 does not find a term in a list of terms. wat: the head as above.
ct_xfail(haskell, head_lists, wrong([next])).
ct_xfail(Target, head_lists, wrong([open, not_open])) :-
    member(Target, [python, javascript, rust, fsharp, fsharp_functions, r, r_functions, scala]).
ct_xfail(c, head_lists, wrong([open])).
ct_xfail(elixir, head_lists, wrong([term, not_term, next, open, not_open])).
ct_xfail(wat, head_lists, wrong([first, second, not_first, not_second, term, not_term, made, not_made,
    open, not_open, next])).
% catch_goal (measured 2026-12-27, every query). redo, every, go_on: catch/3 gives
% the first answer of its goal only, and only_first and go_on_none say so: they ask
% for the shorter list. two_then_*: where the goal has another answer, the query
% ends with success, whatever it asks (cpp, r). The others: no clauses found for
% the goal. python: a failure in the goal of catch/3 ends the program (a skip).
% wat: no catch/3. rust has been right since D181.
ct_xfail(Target, catch_goal, wrong([redo, every, only_first, go_on, go_on_none])) :-
    member(Target, [haskell, go]).
ct_xfail(Target, catch_goal, wrong([some, caught, next, first, redo, every, go_on, go_on_none])) :-
    member(Target, [scala, c]).
% javascript catch_goal: goal and recovery redo now match SWI, including
% redo, every, only_first, go_on and go_on_none.
ct_xfail(cpp, catch_goal, wrong([two_then_fail, two_then_none, only_first, go_on_none])).
ct_xfail(Target, catch_goal, wrong([caught, two_then_fail, two_then_none, only_first, go_on_none])) :-
    member(Target, [r, r_functions]).
ct_skip(python, catch_goal).
ct_skip(wat, catch_goal).
% No bagof/3 and setof/3: the shared compiler says so.
ct_xfail(Target, Program, build_error(unsupported_aggregate(bagof/3))) :-
    member(Target, [python, haskell, fsharp, fsharp_functions, wat]),
    member(Program, [bagof_term, bagof_inner, bagof_sum, bagof_result, bagof_fixed]).
% bagof_term: the called bagof/3 runs its goal as a term, and a findall/3 in
% such a goal fails. elixir: it crashes, which is not a wrong answer (a skip).
ct_xfail(c, bagof_term, wrong([bag, set, hat])).
ct_xfail(r, bagof_term, wrong([bag, set, hat])).
ct_xfail(r_functions, bagof_term, wrong([bag, set, hat])).
ct_xfail(scala, bagof_term, wrong([bag, set, hat])).
% wat: findall/3 is not implemented (`collect` binds the result to the sum, 0).
% The queries that it answers as expected (all, alias) are right by chance. On
% main the 0 went to an overwritten register, so the result stayed unbound and
% `bare` and `wrong` could answer true.
ct_xfail(wat, findall_live, wrong([bare, head, head_bare])).
ct_xfail(wat, findall_result, wrong([share, empty, bound, mismatch])).
ct_xfail(wat, sum_result, wrong([mismatch])).
ct_xfail(wat, findall_after, wrong([none_true, test_none, one_true, one_equal, some_true, redo,
                                    called, head, two])).
ct_xfail(wat, findall_nested, wrong([inner_none, inner_some, outer_none, called])).
ct_xfail(wat, findall_term, wrong([one, two, tail, nil, known, struct, template, cond, branch, inner,
                                   redo])).

% ============================================================
% Toolchain probes
% ============================================================

ct_toolchain(scala,  [scalac]).
ct_toolchain(elixir, [elixir]).
ct_toolchain(wat,    [wat2wasm, node]).
ct_toolchain(haskell, [ghc, cabal]).
ct_toolchain(python, [python3]).
ct_toolchain(javascript, [node]).
ct_toolchain(go,     [go]).
ct_toolchain(rust,   [cargo]).
ct_toolchain(c,      [gcc]).
ct_toolchain(cpp,    ['g++']).
ct_toolchain(kotlin, [gradle]).
ct_toolchain(kotlin_functions, [gradle]).
ct_toolchain(fsharp, [dotnet]).
ct_toolchain(fsharp_functions, [dotnet]).
ct_toolchain(r, ['Rscript']).
ct_toolchain(r_functions, ['Rscript']).
% Not a conformance_target. The selection self-tests use an executable
% that is never on PATH.
ct_toolchain(ct_missing_probe, ['__no_such_uw_ct_exe__']).

ct_available(Target) :-
    ct_enabled(Target),
    ct_toolchain_ready(Target).

ct_toolchain_ready(scala) :-
    !,
    exe_on_path(scalac),
    ct_scala_runtime_ready.
ct_toolchain_ready(Target) :-
    ct_toolchain(Target, Exes),
    forall(member(E, Exes), exe_on_path(E)).

ct_scala_runtime_ready :-
    exe_on_path(java),
    scala_runtime_jars(_), !.
ct_scala_runtime_ready :-
    exe_on_path(scala).

%% ct_selection_outcome(+Target, -Outcome) is det.
%  Outcome is `run`, `skip`, or `fail(MissingExes)`.
%  A target that is not selected is skipped. A selected target with its
%  toolchain on PATH runs. A backend named in CONFORMANCE_TARGETS whose
%  toolchain is missing fails and names the missing executables. A
%  default target (no CONFORMANCE_TARGETS) with a missing toolchain is
%  skipped.
ct_selection_outcome(Target, skip) :-
    \+ ct_enabled(Target), !.
ct_selection_outcome(Target, run) :-
    ct_toolchain_ready(Target), !.
ct_selection_outcome(Target, fail(Missing)) :-
    ct_explicitly_requested(Target), !,
    ct_missing_exes(Target, Missing),
    Missing \== [].
ct_selection_outcome(_, skip).

ct_conformance_active(Target) :-
    ct_selection_outcome(Target, Outcome),
    Outcome \== skip.

ct_run_selected(Target) :-
    ct_selection_outcome(Target, run), !,
    run_target_conformance(Target).
ct_run_selected(Target) :-
    ct_selection_outcome(Target, fail(Missing)), !,
    atomic_list_concat(Missing, ', ', Names),
    format(atom(F), 'missing toolchain for ~w: ~w', [Target, Names]),
    throw(error(conformance_failures(Target, [F]), _)).

ct_explicitly_requested(Target) :-
    ct_requested_targets(Targets),
    memberchk(Target, Targets).

% Re-read the environment on each selection, including the policy tests'
% temporary ct_with_targets/2 values. The loader validates real compiler
% families at startup; the runtime additionally admits the synthetic
% missing-toolchain policy probe, never as an initial compiler selection.
ct_requested_targets(Targets) :-
    getenv('CONFORMANCE_TARGETS', Spec),
    Spec \== '',
    ct_parse_targets(Spec, Targets),
    maplist(ct_valid_runtime_target, Targets).

ct_valid_runtime_target(Target) :-
    ( conformance_target(Target) ; Target == ct_missing_probe ), !.
ct_valid_runtime_target(Target) :-
    throw(error(domain_error(conformance_target, Target), _)).

ct_missing_exes(scala, Missing) :-
    !,
    (   exe_on_path(scalac) -> Scalac = [] ; Scalac = [scalac] ),
    (   ct_scala_runtime_ready -> Runtime = [] ; ct_scala_runtime_missing(Runtime) ),
    append(Scalac, Runtime, Missing),
    Missing \== [].
ct_missing_exes(Target, Missing) :-
    ct_toolchain(Target, Exes),
    exclude(exe_on_path, Exes, Missing).

ct_scala_runtime_missing([scala]) :-
    \+ exe_on_path(java),
    \+ exe_on_path(scala), !.
ct_scala_runtime_missing([java]) :-
    \+ exe_on_path(java), !.
ct_scala_runtime_missing([scala_runtime_jars]) :-
    exe_on_path(java),
    \+ scala_runtime_jars(_),
    \+ exe_on_path(scala), !.
ct_scala_runtime_missing([scala]).

ct_enabled(Target) :-
    (   ct_requested_targets(Targets)
    ->  memberchk(Target, Targets)
    ;   ct_default_target(Target) ).

exe_on_path(Exe) :-
    catch(
        ( process_create(path(Exe), ['--version'],
                         [stdout(null), stderr(null), process(Pid)]),
          process_wait(Pid, _) ),
        _, fail).

% ============================================================
% Tests — one per target, looping the (sampled) shared programs
% ============================================================

:- begin_tests(wam_cross_target_conformance).

test(scala,  [condition(ct_conformance_active(scala))])  :- ct_run_selected(scala).
test(elixir, [condition(ct_conformance_active(elixir))]) :- ct_run_selected(elixir).
test(wat,    [condition(ct_conformance_active(wat))])    :- ct_run_selected(wat).
% Without this clause, CONFORMANCE_TARGETS=haskell makes every other
% arm's condition fail and plunit exits 0 without building anything.
test(haskell, [condition(ct_conformance_active(haskell))]) :- ct_run_selected(haskell).
test(python, [condition(ct_conformance_active(python))]) :- ct_run_selected(python).
test(javascript, [condition(ct_conformance_active(javascript))]) :- ct_run_selected(javascript).
test(go,     [condition(ct_conformance_active(go))])     :- ct_run_selected(go).
test(rust,   [condition(ct_conformance_active(rust))])   :- ct_run_selected(rust).
test(c,      [condition(ct_conformance_active(c))])      :- ct_run_selected(c).
test(cpp,    [condition(ct_conformance_active(cpp))])    :- ct_run_selected(cpp).
test(kotlin, [condition(ct_conformance_active(kotlin))]) :- ct_run_selected(kotlin).
test(kotlin_functions, [condition(ct_conformance_active(kotlin_functions))]) :-
    ct_run_selected(kotlin_functions).
test(fsharp, [condition(ct_conformance_active(fsharp))]) :- ct_run_selected(fsharp).
test(fsharp_functions, [condition(ct_conformance_active(fsharp_functions))]) :-
    ct_run_selected(fsharp_functions).
test(r, [condition(ct_conformance_active(r))]) :- ct_run_selected(r).
test(r_functions, [condition(ct_conformance_active(r_functions))]) :-
    ct_run_selected(r_functions).

:- end_tests(wam_cross_target_conformance).

% ============================================================
% xfail policy — infrastructure failures are not expected failures
% ============================================================
%
% These drive run_program_/4 with target ct_harness_probe. The probe
% build/run hooks (first clauses of ct_build/4, ct_run/5, ct_teardown/2)
% fire only for that target, so registered backends are unchanged.
% A deliberately broken build is the codegen throw below: the same
% shape as C's unsupported_instruction_tokens error.

:- begin_tests(wam_cross_target_xfail_policy).

test(xfail_build_failure_is_hard, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(codegen, expect_mismatch),
    ct_probe_failures(Codegen),
    ct_probe_failure_kind(Codegen, 'build failure'),
    ct_probe_begin(compile, expect_mismatch),
    ct_probe_failures(Compile),
    ct_probe_failure_kind(Compile, 'build failure').

% wrong(Args) tolerates a mismatch of the queries it names, and nothing else.
test(xfail_wrong_names_its_queries,
     [setup(assertz(user:ct_xfail(ct_harness_probe, one_arg, wrong([old])))),
      cleanup(retractall(user:ct_xfail(ct_harness_probe, one_arg, _)))]) :-
    ct_class_tolerated(ct_harness_probe, one_arg, mismatch, query([old])),
    \+ ct_class_tolerated(ct_harness_probe, one_arg, mismatch, query([new])),
    \+ ct_class_tolerated(ct_harness_probe, one_arg, mismatch, query([old, x])),
    \+ ( member(Class, [timeout, runner_crash, build_failure, missing_toolchain]),
         ct_class_tolerated(ct_harness_probe, one_arg, Class, query([old])) ),
    \+ ct_class_tolerated(ct_harness_probe, other, mismatch, query([old])),
    ct_query_xfail(ct_harness_probe, one_arg, [old]),
    \+ ct_query_xfail(ct_harness_probe, one_arg, [new]).

% Each name in a wrong(Args) entry is a query of its program.
test(xfail_wrong_queries_exist, Unknown == []) :-
    findall(T/P/A,
            ( ct_xfail(T, P, wrong(As)), member(A, As),
              \+ conformance_query(P, _, [A], _) ),
            Unknown).

test(xfail_missing_toolchain_is_hard, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(missing_toolchain, expect_mismatch),
    ct_probe_failures(Failures),
    ct_probe_failure_kind(Failures, 'missing toolchain').

test(xfail_runner_crash_is_hard, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(runner_crash, expect_mismatch),
    ct_probe_failures(Failures),
    ct_probe_ran,
    ct_probe_failure_kind(Failures, 'runner crash').

test(xfail_timeout_without_declaration_is_hard, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(timeout, expect_mismatch),
    ct_probe_failures(Failures),
    ct_probe_ran,
    ct_probe_failure_kind(Failures, timeout).

test(xfail_declared_timeout_is_tolerated, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(timeout, expect_timeout),
    ct_probe_failures(Failures),
    ct_probe_ran,
    Failures == [].

test(xfail_query_mismatch_is_tolerated, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(mismatch, expect_mismatch),
    ct_probe_failures(Failures),
    ct_probe_ran,
    Failures == [].

test(xfail_arg_build_error_is_tolerated, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(arg_build, expect_arg_build),
    ct_probe_failures(Failures),
    Failures == [].

test(xfail_other_build_error_is_hard, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(other_instr, expect_arg_build),
    ct_probe_failures(OtherInstr),
    ct_probe_failure_kind(OtherInstr, 'build failure'),
    ct_probe_begin(compile, expect_arg_build),
    ct_probe_failures(Compile),
    ct_probe_failure_kind(Compile, 'build failure').

test(xfail_build_error_entry_rejects_other_outcomes, [cleanup(ct_probe_clear)]) :-
    ct_probe_begin(runner_crash, expect_arg_build),
    ct_probe_failures(Crash),
    ct_probe_ran,
    ct_probe_failure_kind(Crash, 'runner crash'),
    ct_probe_begin(timeout, expect_arg_build),
    ct_probe_failures(TimedOut),
    ct_probe_ran,
    ct_probe_failure_kind(TimedOut, timeout),
    ct_probe_begin(mismatch, expect_arg_build),
    ct_probe_failures(Mismatch),
    ct_probe_ran,
    Mismatch \== [],
    forall(member(F, Mismatch), sub_atom(F, _, _, _, expected)).

test(explicit_target_missing_toolchain_fails) :-
    ct_with_targets('ct_missing_probe', ct_explicit_missing_fails).

test(default_run_skips_missing_toolchain, [cleanup(ct_clear_missing_probe_default)]) :-
    ct_with_targets(unset, ct_default_missing_skips).

:- end_tests(wam_cross_target_xfail_policy).

% ============================================================
% Real-adapter exit status. Each case launches python3, node, go,
% cargo, elixir, scala, or the WAT node harness through ct_run/5. A child
% that exits nonzero and prints nothing must be a runner crash even
% when the expected answer is true and the pair is an xfail. Scala treats
% exit 0 with anything other than exactly `true` or `false` as a crash.
% WAT `TRAP` / `ERR` text is a crash too. Elixir also rejects a status-0
% line that is not exactly `true` or `false` (the classic driver
% prints `error: ...` that way). Contract true/false children must
% still pass.
% ============================================================

:- begin_tests(wam_cross_target_run_contract).

test(scala_silent_nonzero_is_crash, [condition(ct_toolchain_ready(scala)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(scala, crash, true).
test(scala_nonbool_is_crash, [condition(ct_toolchain_ready(scala)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(scala, garbage, false).
test(scala_true_control, [condition(ct_toolchain_ready(scala)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(scala, true, true).
test(scala_false_control, [condition(ct_toolchain_ready(scala)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(scala, false, false).

test(python_silent_nonzero_is_crash, [condition(exe_on_path(python3)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(python, crash, true).
test(python_true_control, [condition(exe_on_path(python3)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(python, true, true).
test(python_false_control, [condition(exe_on_path(python3)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(python, false, false).

test(javascript_silent_nonzero_is_crash, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(javascript, crash, true).
test(javascript_trap_is_crash, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(javascript, trap, false).
test(javascript_true_control, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(javascript, true, true).
test(javascript_false_control, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(javascript, false, false).

test(go_silent_nonzero_is_crash, [condition(exe_on_path(go)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(go, crash, true).
test(go_true_control, [condition(exe_on_path(go)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(go, true, true).
test(go_false_control, [condition(exe_on_path(go)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(go, false, false).

test(rust_silent_nonzero_is_crash, [condition(exe_on_path(cargo)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(rust, crash, true).
test(rust_true_control, [condition(exe_on_path(cargo)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(rust, true, true).
test(rust_false_control, [condition(exe_on_path(cargo)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(rust, false, false).

test(elixir_silent_nonzero_is_crash, [condition(exe_on_path(elixir)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(elixir, crash, true).
test(elixir_nonbool_stdout_is_crash, [condition(exe_on_path(elixir)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(elixir, nonbool, true).
test(elixir_true_control, [condition(exe_on_path(elixir)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(elixir, true, true).
test(elixir_false_control, [condition(exe_on_path(elixir)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(elixir, false, false).

test(wat_silent_nonzero_is_crash, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(wat, crash, true).
test(wat_trap_is_crash, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_crash(wat, trap, false).
test(wat_true_control, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(wat, true, true).
test(wat_false_control, [condition(exe_on_path(node)), cleanup(ct_contract_cleanup)]) :-
    ct_contract_passes(wat, false, false).

:- end_tests(wam_cross_target_run_contract).

ct_contract_crash(Target, Mode, Expected) :-
    ct_contract_prepare(Target, Mode, Ctx),
    assertz(ct_xfail(Target, ct_run_contract)),
    run_query(Target, Ctx, ct_run_contract,
              q('cmem/2', [a, [a, b, c]], Expected), [], Failures),
    Failures \== [],
    forall(member(F, Failures),
           ( sub_atom(F, _, _, _, 'runner crash'),
             sub_atom(F, _, _, _, 'is not an expected failure') )).

ct_contract_passes(Target, Mode, Expected) :-
    ct_contract_prepare(Target, Mode, Ctx),
    run_query(Target, Ctx, ct_run_contract,
              q('cmem/2', [a, [a, b, c]], Expected), [], Failures),
    Failures == [].

ct_contract_prepare(Target, Mode, Ctx) :-
    ct_contract_layout(Target, Mode, Dir, Ctx),
    assertz(ct_contract_dir(Dir)).

ct_contract_map([('cmem/2'-[a, [a, b, c]])-ctw_contract]).

ct_contract_layout(scala, Mode, Dir, scala_ctx(Dir)) :-
    ct_tmp_dir('tmp_ct_contract_scala', Dir),
    absolute_file_name(Dir, Abs),
    directory_file_path(Abs, 'classes', ClassDir),
    make_directory_path(ClassDir),
    directory_file_path(Abs, 'GeneratedProgram.scala', SrcPath),
    ct_contract_source(scala, Mode, Src),
    ct_write_text(SrcPath, Src),
    run_proc(scalac, ['-d', ClassDir, SrcPath], Abs, Exit, Err),
    ( Exit =:= 0 -> true ; throw(scala_compile_failed(Exit, Err)) ).
ct_contract_layout(python, Mode, Dir, python_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_contract_py', Dir),
    ct_contract_map(Map),
    directory_file_path(Dir, 'main.py', Path),
    ct_contract_source(python, Mode, Src),
    ct_write_text(Path, Src).
ct_contract_layout(javascript, Mode, Dir, javascript_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_contract_js', Dir),
    ct_contract_map(Map),
    directory_file_path(Dir, js, JsDir),
    make_directory_path(JsDir),
    directory_file_path(JsDir, 'generated_program.js', Path),
    ct_contract_source(javascript, Mode, Src),
    ct_write_text(Path, Src).
ct_contract_layout(go, Mode, Dir, go_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_contract_go', Dir),
    ct_contract_map(Map),
    directory_file_path(Dir, 'main.go', Main),
    directory_file_path(Dir, 'go.mod', Mod),
    ct_contract_source(go, Mode, Src),
    ct_write_text(Main, Src),
    ct_write_text(Mod, "module uw_go_ct\n\ngo 1.18\n").
ct_contract_layout(rust, Mode, Dir, rust_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_contract_rust', Dir),
    ct_contract_map(Map),
    directory_file_path(Dir, src, SrcDir),
    make_directory_path(SrcDir),
    directory_file_path(SrcDir, 'main.rs', Main),
    directory_file_path(Dir, 'Cargo.toml', Cargo),
    ct_contract_source(rust, Mode, Src),
    ct_write_text(Main, Src),
    ct_write_text(Cargo, "[package]\nname = \"uw_contract\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\n[[bin]]\nname = \"bench\"\npath = \"src/main.rs\"\n").
ct_contract_layout(elixir, Mode, Dir, elixir_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_contract_ex', Dir),
    ct_contract_map(Map),
    directory_file_path(Dir, 'run_classic.exs', Path),
    ct_contract_source(elixir, Mode, Src),
    ct_write_text(Path, Src).
ct_contract_layout(wat, Mode, Dir, wat_ctx(Dir, HarnessJs, WasmFile, Map)) :-
    ct_tmp_dir('tmp_ct_contract_wat', Dir),
    ct_contract_map(Map),
    directory_file_path(Dir, 'harness.js', HarnessJs),
    directory_file_path(Dir, 'prog.wasm', WasmFile),
    ct_contract_source(wat, Mode, Src),
    ct_write_text(HarnessJs, Src),
    ct_write_text(WasmFile, "").

ct_contract_source(scala, crash,
    "package generated.wam_ct.core\nobject GeneratedProgram {\n  def main(args: Array[String]): Unit = sys.exit(1)\n}\n").
ct_contract_source(scala, garbage,
    "package generated.wam_ct.core\nobject GeneratedProgram {\n  def main(args: Array[String]): Unit = println(\"oops\")\n}\n").
ct_contract_source(scala, true,
    "package generated.wam_ct.core\nobject GeneratedProgram {\n  def main(args: Array[String]): Unit = println(\"true\")\n}\n").
ct_contract_source(scala, false,
    "package generated.wam_ct.core\nobject GeneratedProgram {\n  def main(args: Array[String]): Unit = println(\"false\")\n}\n").
ct_contract_source(python, crash, "import sys\nsys.exit(1)\n").
ct_contract_source(python, true, "print(\"A1 = a\")\n").
ct_contract_source(python, false, "print(\"false.\")\n").
ct_contract_source(javascript, crash, "process.exit(1);\n").
ct_contract_source(javascript, trap, "process.stdout.write(\"TRAP\\n\");\nprocess.exit(2);\n").
ct_contract_source(javascript, true, "process.stdout.write(\"true\\n\");\nprocess.exit(0);\n").
ct_contract_source(javascript, false, "process.stdout.write(\"false\\n\");\nprocess.exit(1);\n").
ct_contract_source(go, crash, "package main\nimport \"os\"\nfunc main() { os.Exit(1) }\n").
ct_contract_source(go, true, "package main\nimport \"fmt\"\nfunc main() { fmt.Println(\"true\") }\n").
ct_contract_source(go, false, "package main\nimport \"fmt\"\nfunc main() { fmt.Println(\"false\") }\n").
ct_contract_source(rust, crash, "fn main() { std::process::exit(1); }\n").
ct_contract_source(rust, true, "fn main() { println!(\"true\"); }\n").
ct_contract_source(rust, false, "fn main() { println!(\"false\"); }\n").
ct_contract_source(elixir, crash, "System.halt(1)\n").
ct_contract_source(elixir, nonbool, "IO.puts(\"error: nil\")\n").
ct_contract_source(elixir, true, "IO.puts(\"true\")\n").
ct_contract_source(elixir, false, "IO.puts(\"false\")\n").
ct_contract_source(wat, crash, "process.exit(1);\n").
ct_contract_source(wat, trap, "process.stdout.write(\"TRAP\\n\");\nprocess.exit(2);\n").
ct_contract_source(wat, true, "process.stdout.write(\"1\\n\");\nprocess.exit(0);\n").
ct_contract_source(wat, false, "process.stdout.write(\"0\\n\");\nprocess.exit(0);\n").

ct_write_text(Path, Text) :-
    setup_call_cleanup(open(Path, write, S, [encoding(utf8)]),
                       write(S, Text), close(S)).

ct_contract_cleanup :-
    forall(retract(ct_contract_dir(Dir)), cleanup_dir(Dir)),
    retractall(ct_xfail(_, ct_run_contract)).

ct_explicit_missing_fails :-
    ct_selection_outcome(ct_missing_probe, fail(Missing)),
    memberchk('__no_such_uw_ct_exe__', Missing),
    catch(ct_run_selected(ct_missing_probe), E, true),
    E = error(conformance_failures(ct_missing_probe, [F]), _),
    sub_atom(F, _, _, _, '__no_such_uw_ct_exe__').

ct_default_missing_skips :-
    assertz(ct_default_target(ct_missing_probe)),
    call_cleanup(
        (   ct_selection_outcome(ct_missing_probe, skip),
            \+ ct_conformance_active(ct_missing_probe)
        ),
        retractall(ct_default_target(ct_missing_probe))).

ct_clear_missing_probe_default :-
    retractall(ct_default_target(ct_missing_probe)).

ct_with_targets(unset, Goal) :-
    !,
    ct_with_targets_value('', Goal).
ct_with_targets(Spec, Goal) :-
    ct_with_targets_value(Spec, Goal).

ct_with_targets_value(Spec, Goal) :-
    (   getenv('CONFORMANCE_TARGETS', Old) -> Had = yes(Old) ; Had = no ),
    (   Spec == '' -> unsetenv('CONFORMANCE_TARGETS') ; setenv('CONFORMANCE_TARGETS', Spec) ),
    setup_call_cleanup(true, Goal, ct_restore_targets(Had)).

ct_restore_targets(no) :-
    unsetenv('CONFORMANCE_TARGETS').
ct_restore_targets(yes(Old)) :-
    setenv('CONFORMANCE_TARGETS', Old).

% ============================================================
% Driver
% ============================================================

run_target_conformance(Target) :-
    ct_load_target_compiler(Target),
    seed_sampler,
    selected_programs(Programs),
    nb_setval(ct_wrapper_counter, 0),
    foldl(run_program(Target), Programs, [], Failures),
    (   Failures == []
    ->  true
    ;   throw(error(conformance_failures(Target, Failures), _))
    ).

seed_sampler :-
    (   getenv('CONFORMANCE_SEED', S), S \== ''
    ->  (   atom_number(S, Seed), integer(Seed)
        ->  set_random(seed(Seed)),
            log_conformance_seed_once(Seed)
        ;   throw(error(domain_error(conformance_seed, S), _))
        )
    ;   true
    ).

log_conformance_seed_once(Seed) :-
    (   nb_current(ct_conformance_seed_logged, Seed)
    ->  true
    ;   format(user_error, '  [conformance] CONFORMANCE_SEED=~w~n', [Seed]),
        nb_setval(ct_conformance_seed_logged, Seed)
    ).

selected_programs(Programs) :-
    findall(P, conformance_program(P, _), All0),
    list_to_set(All0, All),
    (   getenv('CONFORMANCE_PROGRAMS', Spec), Spec \== ''
    ->  split_string(Spec, ",", " ", Parts),
        include({Parts}/[P]>>( atom_string(P, PS), memberchk(PS, Parts) ), All, Programs)
    ;   Programs = All ).

run_program(Target, Program, In, Out) :-
    (   ct_skip(Target, Program)
    ->  log_line(Target, Program, "SKIP (generation unusable, tracked)", []),
        Out = In
    ;   run_program_(Target, Program, In, Out) ).

run_program_(Target, Program, In, Out) :-
    conformance_program(Program, Preds),
    sampled_queries(Program, Queries),      % [q(K,A,E)...]
    (   Queries == []
    ->  Out = In
    ;   (   catch(
                setup_call_cleanup(
                    ct_build(Target, Preds, Queries, Ctx),
                    run_queries(Target, Ctx, Program, Queries, In, Out),
                    ct_teardown(Target, Ctx)),
                Err,
                build_error(Target, Program, Err, In, Out))
        ->  true
        ;   build_error(Target, Program, build_failed, In, Out) )
    ).

build_error(Target, Program, Err, In, Out) :-
    ct_classify_phase(build, Err, Class),
    ct_record_class(Target, Program, Class, Err, In, Out).

run_queries(Target, Ctx, Program, Queries, In, Out) :-
    foldl(run_query(Target, Ctx, Program), Queries, In, Out).

run_query(Target, Ctx, Program, q(K, A, Expected), In, Out) :-
    (   catch(ct_run(Target, Ctx, K, A, Got), E, ( Got = error(E), true ))
    ->  true ; Got = error(run_failed) ),
    (   Got == Expected
    ->  (   ct_query_xfail(Target, Program, A)
        ->  log_line(Target, Program, "XPASS ~w(~w) matched under xfail", [K, A])
        ;   true ),
        Out = In
    ;   ct_query_failure_class(Got, Class),
        (   ct_class_tolerated(Target, Program, Class, query(A))
        ->  ct_log_tolerated_query(Target, Program, K, A, Expected, Got, Class),
            Out = In
        ;   ct_format_query_failure(Target, Program, K, A, Expected, Got, Class, F),
            Out = [F|In] )
    ).

%% ct_is_xfail(+Target, +Program) is semidet.
%  True when either xfail form names this pair.
ct_is_xfail(Target, Program) :-
    ct_xfail(Target, Program), !.
ct_is_xfail(Target, Program) :-
    ct_xfail(Target, Program, _).

%% ct_query_xfail(+Target, +Program, +Args) is semidet.
%  As ct_is_xfail/2, for one query: a wrong(_) entry counts only when it
%  names the query.
ct_query_xfail(Target, Program, _) :-
    ct_xfail(Target, Program), !.
ct_query_xfail(Target, Program, [Arg]) :-
    ct_xfail(Target, Program, wrong(Args)),
    memberchk(Arg, Args), !.
ct_query_xfail(Target, Program, _) :-
    ct_xfail(Target, Program, Kind),
    Kind \= wrong(_), !.

%% ct_class_tolerated(+Target, +Program, +Class, +Detail) is semidet.
%  Class is mismatch | timeout | build_failure | missing_toolchain |
%  runner_crash. A query mismatch needs ct_xfail/2, or ct_xfail/3 with
%  wrong(Args) that names the query. A timeout needs ct_xfail/3 with
%  `timeout`. A build failure needs
%  build_error(unsupported_instruction(Op)) and Detail's opcode must
%  be Op. Detail is query(Args) on the query path.
ct_class_tolerated(Target, Program, mismatch, _) :-
    ct_xfail(Target, Program), !.
ct_class_tolerated(Target, Program, mismatch, query([Arg])) :-
    ct_xfail(Target, Program, wrong(Args)),
    memberchk(Arg, Args), !.
ct_class_tolerated(Target, Program, timeout, _) :-
    ct_xfail(Target, Program, timeout), !.
ct_class_tolerated(Target, Program, build_failure, Detail) :-
    ct_xfail(Target, Program, build_error(Spec)),
    ct_build_error_matches(Spec, Detail), !.

%% ct_build_error_matches(+Spec, +Err) is semidet.
%  Spec = unsupported_aggregate(Name/3): the shared compiler refused that
%  aggregate for the target.
%  Spec = unsupported_instruction(Op). Err matches only when it is a
%  build error whose opcode is Op. The C backend throws
%  wam_c_target_error(unsupported_instruction_tokens([Op|Args])) with
%  Op a string.
ct_build_error_matches(unsupported_instruction(Op), Err) :-
    atom(Op),
    ct_build_error_instruction(Err, Op).
ct_build_error_matches(unsupported_aggregate(PI), error(unsupported_aggregate(PI, _), _)).

ct_build_error_instruction(error(Formal, _), Op) :-
    !,
    ct_build_error_instruction(Formal, Op).
ct_build_error_instruction(error(E), Op) :-
    !,
    ct_build_error_instruction(E, Op).
ct_build_error_instruction(wam_c_target_error(Inner), Op) :-
    !,
    ct_build_error_instruction(Inner, Op).
ct_build_error_instruction(unsupported_instruction(Instr), Op) :-
    !,
    ct_instruction_name(Instr, Op).
ct_build_error_instruction(unsupported_instruction_tokens([Instr|_]), Op) :-
    ct_instruction_name(Instr, Op).

ct_instruction_name(Instr, Op) :-
    atom(Instr), !,
    Instr == Op.
ct_instruction_name(Instr, Op) :-
    string(Instr),
    atom_string(Op, Instr).

ct_record_class(Target, Program, Class, Detail, In, Out) :-
    ct_class_tolerated(Target, Program, Class, Detail),
    !,
    ct_class_label(Class, Label),
    log_line(Target, Program, "xfail ~w (tolerated): ~w", [Label, Detail]),
    Out = In.
ct_record_class(Target, Program, Class, Detail, In, Out) :-
    ct_class_label(Class, Label),
    (   ct_is_xfail(Target, Program)
    ->  format(atom(F), '~w/~w: ~w is not an expected failure: ~w',
               [Target, Program, Label, Detail]),
        log_line(Target, Program, "~w is not an expected failure: ~w",
                 [Label, Detail])
    ;   format(atom(F), '~w/~w: build/run error: ~w',
               [Target, Program, Detail])
    ),
    Out = [F|In].

ct_query_failure_class(Got, mismatch) :-
    \+ ct_error_result(Got), !.
ct_query_failure_class(Got, Class) :-
    ct_unwrap_result_error(Got, Err),
    ct_classify_phase(run, Err, Class).

ct_error_result(error(_, _)).
ct_error_result(error(_)).

% run_query wraps the caught exception as error/1. Peel that once so an
% ISO error/2 is classified by its formal term, not as a nested error.
ct_unwrap_result_error(error(error(Formal, Ctx)), error(Formal, Ctx)) :- !.
ct_unwrap_result_error(error(E), E) :- !.
ct_unwrap_result_error(E, E).

%% ct_classify_phase(+Phase, +Err, -Class) is det.
%  Phase is `build` (anything unrecognized is a build failure) or `run`
%  (anything unrecognized is a runner crash). Timeouts, missing
%  toolchains, and known crash/build terms are recognized in either phase.
ct_classify_phase(_Phase, Err, Class) :-
    ct_classify_known(Err, Class), !.
ct_classify_phase(build, _, build_failure) :- !.
ct_classify_phase(run, _, runner_crash).

ct_classify_known(error(Formal, _), Class) :-
    !,
    ct_classify_known(Formal, Class).
ct_classify_known(error(E), Class) :-
    !,
    ct_classify_known(E, Class).
ct_classify_known(timeout, timeout) :- !.
ct_classify_known(time_limit_exceeded, timeout) :- !.
ct_classify_known(time_limit_exceeded(_), timeout) :- !.
ct_classify_known(process_error(_, exit(S)), Class) :-
    integer(S), !,
    ct_status_class(S, Class).
ct_classify_known(Term, Class) :-
    ct_run_failed_status(Term, S), !,
    ct_status_class(S, Class).
ct_classify_known(missing_toolchain, missing_toolchain) :- !.
ct_classify_known(missing_toolchain(_), missing_toolchain) :- !.
ct_classify_known(existence_error(source_sink, path(_)), missing_toolchain) :- !.
ct_classify_known(existence_error(source_sink, Exe), missing_toolchain) :-
    atom(Exe),
    \+ sub_atom(Exe, _, _, _, '/'), !.
ct_classify_known(run_failed, runner_crash) :- !.
ct_classify_known(runner_crash, runner_crash) :- !.
ct_classify_known(runner_crash(_), runner_crash) :- !.
ct_classify_known(Term, runner_crash) :-
    ct_functor_suffix(Term, '_run_failed'), !.
ct_classify_known(Term, runner_crash) :-
    ct_functor_suffix(Term, '_crashed'), !.
ct_classify_known(build_failed, build_failure) :- !.
ct_classify_known(Term, build_failure) :-
    ct_functor_suffix(Term, '_build_failed'), !.
ct_classify_known(Term, build_failure) :-
    ct_functor_suffix(Term, '_compile_failed'), !.

% GNU timeout(1) exits 124. 127 is the shell "command not found" status.
ct_status_class(124, timeout) :- !.
ct_status_class(127, missing_toolchain) :- !.
ct_status_class(_, runner_crash).

ct_run_failed_status(Term, Status) :-
    compound(Term),
    functor(Term, Name, Arity),
    Arity >= 1,
    sub_atom(Name, _, _, 0, '_run_failed'),
    arg(Arity, Term, Status),
    integer(Status).

ct_functor_suffix(Term, Suffix) :-
    compound(Term),
    functor(Term, Name, _),
    atom(Name),
    sub_atom(Name, _, _, 0, Suffix).

ct_class_label(build_failure, 'build failure').
ct_class_label(missing_toolchain, 'missing toolchain').
ct_class_label(runner_crash, 'runner crash').
ct_class_label(timeout, timeout).
ct_class_label(mismatch, 'query mismatch').

ct_log_tolerated_query(Target, Program, K, A, Expected, Got, mismatch) :-
    !,
    log_line(Target, Program,
             "xfail ~w(~w): expected ~w got ~w (tolerated)",
             [K, A, Expected, Got]).
ct_log_tolerated_query(Target, Program, K, A, _Expected, _Got, timeout) :-
    log_line(Target, Program, "xfail ~w(~w): timeout (tolerated)", [K, A]).

ct_format_query_failure(Target, Program, K, A, Expected, Got, mismatch, F) :-
    !,
    format(atom(F), '~w/~w: ~w(~w) expected ~w got ~w',
           [Target, Program, K, A, Expected, Got]).
ct_format_query_failure(Target, Program, K, A, _Expected, Got, Class, F) :-
    ct_class_label(Class, Label),
    format(atom(F), '~w/~w: ~w(~w) ~w is not an expected failure: ~w',
           [Target, Program, K, A, Label, Got]),
    log_line(Target, Program, "~w(~w) ~w is not an expected failure: ~w",
             [K, A, Label, Got]).

log_line(Target, Program, Fmt, Args) :-
    format(string(Body), Fmt, Args),
    format(user_error, '  [conformance] ~w/~w: ~w~n', [Target, Program, Body]).

% ============================================================
% Query sampling
% ============================================================

sampled_queries(Program, Picked) :-
    findall(q(K, A, E), conformance_query(Program, K, A, E), Qs),
    (   \+ conformance_unsampled(Program),
        getenv('CONFORMANCE_SAMPLE', NS), atom_number(NS, N), integer(N), N >= 0
    ->  random_subset(Qs, N, Picked)
    ;   Picked = Qs ).

random_subset(List, N, Picked) :-
    length(List, Len),
    (   N >= Len -> Picked = List
    ;   random_permutation(List, Shuffled),
        length(Picked, N), append(Picked, _, Shuffled) ).

% ============================================================
% Shared helpers
% ============================================================

%% render_arg(+Term, -Atom): textual form the arg-passing drivers parse:
%  ints -> '10', atoms -> 'a', atom-lists -> '[a,b,c]'.
render_arg(Term, Atom) :- format(atom(Atom), '~w', [Term]).

bool_of_string(S, B) :-
    string_to_atom(S, A),
    ( A == true -> B = true ; A == false -> B = false ; B = A ).

%% ct_output_lines(+Text, -Lines) is det.
%  Non-empty trimmed lines. Empty stdout is the empty list.
ct_output_lines(Text, Lines) :-
    split_string(Text, "\n", "\r", Raw),
    convlist(ct_nonempty_line, Raw, Lines).

ct_nonempty_line(Raw, Line) :-
    normalize_space(string(Line), Raw),
    Line \== "".

%% Register dump shared by the Python and JavaScript CLIs: `A<n> = <value>`.
ct_reg_dump_line(Line) :-
    string_concat("A", Rest, Line),
    split_string(Rest, " ", "", [Num, "="|_]),
    number_string(N, Num),
    integer(N),
    N >= 1.

%% Go and Rust drivers: exit 0 and exactly `true` or `false`.
%% Anything else, including empty stdout and a nonzero status, is a crash.
ct_plain_bool_answer(_Target, _Key, Exit, OutStr, Bool) :-
    normalize_space(string(Out), OutStr),
    Exit =:= 0,
    ( Out == "true" -> Bool = true ; Out == "false" -> Bool = false ), !.
ct_plain_bool_answer(go, Key, Exit, OutStr, _) :-
    !,
    throw(go_run_failed(Key, OutStr, Exit)).
ct_plain_bool_answer(rust, Key, Exit, OutStr, _) :-
    throw(rust_run_failed(Key, OutStr, Exit)).

ct_tmp_dir(Prefix, Dir) :-
    get_time(T), Stamp is floor(T * 1000000),
    tmp_root(Root),
    format(atom(Base), '~w_~w', [Prefix, Stamp]),
    directory_file_path(Root, Base, Dir),
    make_directory_path(Dir).

cleanup_dir(Dir) :-
    ( atom(Dir), exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

strip_pred(_Mod:N/A, N/A) :- !.
strip_pred(N/A, N/A).

run_proc(Exe, Args, Cwd, Exit, ErrStr) :-
    process_create(path(Exe), Args,
                   [cwd(Cwd), stdout(null), stderr(pipe(Err)), process(Pid)]),
    read_string(Err, _, ErrStr), close(Err), process_wait(Pid, exit(Exit)).

run_proc_out(Exe, Args, Cwd, Exit, OutStr) :-
    process_create(path(Exe), Args,
                   [cwd(Cwd), stdout(pipe(Out)), stderr(null), process(Pid)]),
    read_string(Out, _, OutStr), close(Out), process_wait(Pid, exit(Exit)).

run_proc_out_err(Exe, Args, Cwd, Exit, OutStr, ErrStr) :-
    process_create(path(Exe), Args,
                   [cwd(Cwd), stdout(pipe(Out)), stderr(pipe(Err)), process(Pid)]),
    read_string(Out, _, OutStr),
    read_string(Err, _, ErrStr),
    close(Out), close(Err),
    process_wait(Pid, exit(Exit)).

%% Wrapper synthesis (elixir / wat). One ground 0-arity wrapper per
%  query, asserted into user as `ctw_N :- pred(Args).`. The global
%  counter keeps names unique across programs in one run. Returns the
%  wrapper predicate indicators and a (K-A)->WName lookup map.
synth_wrappers([], [], []).
synth_wrappers([q(K, A, _E)|Rest], [WName/0|WPs], [(K-A)-WName|Map]) :-
    nb_getval(ct_wrapper_counter, I0), I is I0 + 1,
    nb_setval(ct_wrapper_counter, I),
    atom_concat(ctw_, I, WName),
    pred_name_of_key(K, PredName),
    Goal =.. [PredName|A],
    assertz(user:(WName :- Goal)),
    synth_wrappers(Rest, WPs, Map).

abolish_wrappers([]).
abolish_wrappers([(_K-_A)-WName|Rest]) :-
    ( current_predicate(user:WName/0) -> abolish(user:WName/0) ; true ),
    abolish_wrappers(Rest).

pred_name_of_key(Key, Name) :-
    atomic_list_concat([NameA|_], '/', Key), atom_string(Name, NameA).

% ============================================================
% Probe hooks for the xfail-policy regression
% ============================================================
%
% First clauses. clause/2 fails for every registered target, so those
% adapters are unchanged. ct_harness_probe is not a conformance_target.

ct_build(Target, Preds, Queries, Ctx) :-
    clause(ct_harness_build(Target, _, _, _), _),
    !,
    ct_harness_build(Target, Preds, Queries, Ctx).

ct_run(Target, Ctx, K, A, Bool) :-
    clause(ct_harness_run(Target, _, _, _, _), _),
    !,
    ct_harness_run(Target, Ctx, K, A, Bool).

ct_teardown(Target, Ctx) :-
    clause(ct_harness_teardown(Target, _), _),
    !,
    ct_harness_teardown(Target, Ctx).

ct_harness_build(ct_harness_probe, _Preds, _Queries, Ctx) :-
    ct_probe_mode(Mode),
    ct_probe_build(Mode, Ctx).

ct_probe_build(codegen, _) :-
    !,
    throw(error(wam_c_target_error(unsupported_instruction_tokens([arg])), probe)).
% String opcode, matching wam_c_target's token lists.
ct_probe_build(arg_build, _) :-
    !,
    throw(error(wam_c_target_error(
        unsupported_instruction_tokens(["arg", "1", "Y1", "X5"])), probe)).
ct_probe_build(other_instr, _) :-
    !,
    throw(error(wam_c_target_error(
        unsupported_instruction_tokens(["allocate"])), probe)).
ct_probe_build(compile, _) :-
    !,
    throw(c_build_failed(1, 'deliberately broken')).
ct_probe_build(missing_toolchain, _) :-
    !,
    throw(error(existence_error(source_sink, path(gcc)), probe)).
ct_probe_build(Mode, probe_ctx) :-
    ct_probe_runs(Mode).

ct_probe_runs(mismatch).
ct_probe_runs(timeout).
ct_probe_runs(runner_crash).

ct_harness_run(ct_harness_probe, _Ctx, _K, _A, Bool) :-
    ct_probe_mode(Mode),
    ct_probe_note_hit,
    ct_probe_run_result(Mode, Bool).

ct_probe_run_result(mismatch, false).
ct_probe_run_result(timeout, _) :-
    throw(c_run_failed(probe_key, 124)).
ct_probe_run_result(runner_crash, _) :-
    throw(c_run_failed(probe_key, 139)).

ct_harness_teardown(ct_harness_probe, _).

ct_probe_begin(Mode, Expect) :-
    ct_probe_clear,
    ct_probe_expect(Expect),
    assertz(ct_probe_mode(Mode)),
    nb_setval(ct_probe_hits, 0).

ct_probe_expect(expect_timeout) :-
    !,
    assertz(ct_xfail(ct_harness_probe, member, timeout)).
ct_probe_expect(expect_arg_build) :-
    !,
    assertz(ct_xfail(ct_harness_probe, member,
                     build_error(unsupported_instruction(arg)))).
ct_probe_expect(expect_mismatch) :-
    assertz(ct_xfail(ct_harness_probe, member)).

ct_probe_clear :-
    retractall(ct_probe_mode(_)),
    retractall(ct_xfail(ct_harness_probe, _)),
    retractall(ct_xfail(ct_harness_probe, _, _)).

ct_probe_note_hit :-
    (   nb_current(ct_probe_hits, N), integer(N) -> true ; N = 0 ),
    N1 is N + 1,
    nb_setval(ct_probe_hits, N1).

ct_probe_ran :-
    findall(q(K, A, E), conformance_query(member, K, A, E), Qs),
    length(Qs, N),
    N > 0,
    nb_getval(ct_probe_hits, N).

ct_probe_failures(Failures) :-
    (   getenv('CONFORMANCE_SAMPLE', Old) -> Had = yes(Old) ; Had = no ),
    unsetenv('CONFORMANCE_SAMPLE'),
    setup_call_cleanup(
        true,
        run_program_(ct_harness_probe, member, [], Failures),
        ct_probe_restore_sample(Had)).

ct_probe_restore_sample(no) :- !.
ct_probe_restore_sample(yes(Old)) :- setenv('CONFORMANCE_SAMPLE', Old).

ct_probe_failure_kind(Failures, Label) :-
    Failures \== [],
    forall(member(F, Failures),
           (   sub_atom(F, _, _, _, Label),
               sub_atom(F, _, _, _, 'is not an expected failure')
           )).

% ============================================================
% Adapter: Scala  (direct args: GeneratedProgram <predkey> <args>)
% ============================================================

ct_build(scala, Preds, _Queries, scala_ctx(Dir)) :-
    ct_tmp_dir('tmp_ct_scala', Dir),
    Opts = [ package('generated.wam_ct.core'),
             runtime_package('generated.wam_ct.core'), module_name('wam-ct') ],
    write_wam_scala_project(Preds, Opts, Dir),
    absolute_file_name(Dir, Abs),
    directory_file_path(Abs, 'classes', ClassDir), make_directory_path(ClassDir),
    directory_file_path(Abs, 'src', SrcDir),
    findall(F, ( directory_member(SrcDir, RelF,
                     [extensions([scala]), recursive(true)]),
                 directory_file_path(SrcDir, RelF, F) ), Sources),
    Sources \= [],
    run_proc(scalac, ['-d', ClassDir | Sources], Abs, Exit, Err),
    ( Exit =:= 0 -> true ; throw(scala_compile_failed(Exit, Err)) ).

ct_run(scala, scala_ctx(Dir), PredKey, Args, Bool) :-
    absolute_file_name(Dir, Abs),
    directory_file_path(Abs, 'classes', ClassDir),
    atom_string(PredKey, PredStr),
    maplist(render_arg, Args, ArgAtoms),
    maplist([X,S]>>atom_string(X,S), ArgAtoms, ArgStrs),
    scala_run_command(ClassDir, 'generated.wam_ct.core.GeneratedProgram', PredStr,
                      ArgStrs, Exe, ProcArgs),
    run_proc_out_err(Exe, ProcArgs, Abs, Exit, OutStr, ErrStr),
    % Exit 0 and exactly `true` or `false`. Empty stdout, any other
    % text, and a nonzero status are runner crashes, so ct_xfail/2
    % cannot treat them as a query answer.
    (   normalize_space(string(Out), OutStr),
        Exit =:= 0,
        ( Out == "true" -> Bool = true ; Out == "false" -> Bool = false )
    ->  true
    ;   throw(scala_run_failed(Exit, PredKey, Args, ErrStr))
    ).

scala_run_command(ClassDir, MainClass, PredStr, ArgStrs, java, ProcArgs) :-
    scala_runtime_classpath(ClassDir, ClassPath),
    !,
    append(['-cp', ClassPath, MainClass, PredStr], ArgStrs, ProcArgs).
scala_run_command(ClassDir, MainClass, PredStr, ArgStrs, scala, ProcArgs) :-
    append(['-classpath', ClassDir, MainClass, PredStr], ArgStrs, ProcArgs).

scala_runtime_classpath(ClassDir, ClassPath) :-
    scala_runtime_jars(Jars),
    path_list_separator(Sep),
    atomic_list_concat([ClassDir|Jars], Sep, ClassPath).

scala_runtime_jars(Jars) :-
    findall(Jar, scala_runtime_jar(Jar), Jars0),
    sort(Jars0, Jars),
    Jars \= [].

path_list_separator(';') :- current_prolog_flag(windows, true), !.
path_list_separator(':').

scala_runtime_jar(Jar) :-
    scala_lang_maven_root(Root),
    member(Artifact, ['scala-library', 'scala3-library_3', 'tasty-core_3']),
    directory_file_path(Root, Artifact, ArtifactDir),
    exists_directory(ArtifactDir),
    directory_member(ArtifactDir, Rel,
                     [extensions([jar]), recursive(true)]),
    directory_file_path(ArtifactDir, Rel, Jar).

scala_lang_maven_root(Root) :-
    getenv('SCALA_MAVEN_ROOT', Raw),
    Raw \== '',
    exists_directory(Raw),
    !,
    Root = Raw.
scala_lang_maven_root(Root) :-
    getenv('PREFIX', Prefix),
    Prefix \== '',
    directory_file_path(Prefix, 'opt/scala/maven2/org/scala-lang', Root),
    exists_directory(Root).

ct_teardown(scala, scala_ctx(Dir)) :- cleanup_dir(Dir).

% ============================================================
% Adapter: Elixir  (0-arity wrapper via run_classic.exs <Module> <wname>/0)
% ============================================================

ct_build(elixir, Preds, Queries, elixir_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_elixir', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds),
    ct_compile_preds_to_wam(AllPreds, [ite_use_y_level(true)], PredWamPairs),
    write_wam_elixir_project(PredWamPairs,
        [ module_name('wam_ct'), emit_mode(lowered), source_module(user),
          ite_use_y_level(true) ], Dir),
    classic_elixir_driver(DriverSrc),
    directory_file_path(Dir, 'run_classic.exs', DriverDst),
    copy_file(DriverSrc, DriverDst),
    ct_elixir_precompile(Dir).

%% ct_elixir_precompile(+Dir)
%  Compiles the project once for all its queries: the driver uses ebin/ if it is
%  there. Compiling is most of a query's time, and all of it counts towards the
%  time limit in ct_run/5. If it fails, every query compiles the sources itself
%  and reports the error as before.
ct_elixir_precompile(Dir) :-
    directory_file_path(Dir, ebin, Ebin),
    directory_file_path(Dir, 'lib/*.ex', Pattern),
    expand_file_name(Pattern, Files0),
    maplist([F, Abs]>>absolute_file_name(F, Abs), Files0, Files),
    make_directory(Ebin),
    (   exe_on_path(elixirc),
        run_proc_out(timeout, ['300', elixirc, '-o', ebin | Files], Dir, 0, _)
    ->  true
    ;   delete_directory_and_contents(Ebin)
    ).

%% Contract: exit 0 and stdout exactly `true` or `false`. The classic
%% driver prints `error: <inspect>` and exits 0 when run/1 returns
%% anything else; that is a runner crash, not a query mismatch.
%% `timeout` 30 makes a looping query status 124 (harness timeout)
%% instead of hanging the smoke job. A signaled or empty run is
%% elixir_run_failed/3, which the #4450 classifier reads by status.
ct_run(elixir, elixir_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    absolute_file_name(Dir, Abs),
    format(atom(PredKey), '~w/0', [WName]), atom_string(PredKey, PredStr),
    run_proc_out(timeout, ['30', 'elixir', 'run_classic.exs', "WamCt", PredStr],
                 Abs, Exit, OutStr),
    ct_elixir_answer(PredKey, Exit, OutStr, Bool).

ct_elixir_answer(_Key, Exit, OutStr, Bool) :-
    normalize_space(string(Out), OutStr),
    Exit =:= 0,
    ( Out == "true" -> Bool = true ; Out == "false" -> Bool = false ), !.
ct_elixir_answer(Key, Exit, OutStr, _) :-
    throw(elixir_run_failed(Key, OutStr, Exit)).

ct_teardown(elixir, elixir_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

ct_compile_preds_to_wam([], _Opts, []).
ct_compile_preds_to_wam([Pred|Rest], Opts, [Name/Arity-WamCode|RestPairs]) :-
    strip_pred(Pred, Name/Arity),
    (   wam_target:compile_predicate_to_wam(Name/Arity, Opts, WamCode) -> true
    ;   wam_target:compile_predicate_to_wam(user:Name/Arity, Opts, WamCode) -> true
    ;   throw(wam_compile_failed(Pred))
    ),
    ct_compile_preds_to_wam(Rest, Opts, RestPairs).

:- ( prolog_load_context(directory, Dir),
     directory_file_path(Dir, 'elixir_e2e/run_classic.exs', P),
     assertz(classic_elixir_driver_fact(P))
   ; true ).
classic_elixir_driver(P) :- classic_elixir_driver_fact(P).

% ============================================================
% Adapter: WAT  (0-arity wrapper -> wasm export <wname>_0 -> 1/0)
%
% The node harness prints `1` or `0` and exits 0 for both answers.
% `ERR` (missing export, exit 1), `TRAP` (instantiate or trap, exit 2),
% empty stdout, and any other status are runner crashes. Exit status
% is part of the answer: stdout `1` on a nonzero status is still a crash,
% so a crash cannot be recorded as a query mismatch.
% ============================================================

ct_build(wat, Preds, Queries, wat_ctx(Dir, HarnessJs, WasmFile, Map)) :-
    ct_tmp_dir('tmp_ct_wat', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds),
    directory_file_path(Dir, 'prog.wat', WatFile),
    write_wam_wat_project(AllPreds, [module_name(wam_ct)], WatFile),
    directory_file_path(Dir, 'prog.wasm', WasmFile),
    run_proc(wat2wasm, [WatFile, '-o', WasmFile], Dir, CExit, CErr),
    ( CExit =:= 0 -> true ; throw(wat2wasm_failed(CExit, CErr)) ),
    wat_write_harness(Dir, HarnessJs).

ct_run(wat, wat_ctx(_Dir, HarnessJs, WasmFile, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(Export), '~w_0', [WName]), atom_string(Export, ExportStr),
    run_proc_out(node, [HarnessJs, WasmFile, ExportStr], '.', Exit, OutStr),
    ct_wat_answer(Export, Exit, OutStr, Bool).

%% Node harness contract. Only exit 0 with stdout `1` or `0` is an
%% answer. Anything else throws wat_run_failed/3, which the harness
%% classifies as a runner crash (or timeout / missing toolchain when
%% the status is 124 / 127).
ct_wat_answer(_Key, Exit, OutStr, Bool) :-
    normalize_space(string(Out), OutStr),
    ct_wat_contract(Exit, Out, Bool), !.
ct_wat_answer(Key, Exit, OutStr, _) :-
    throw(wat_run_failed(Key, OutStr, Exit)).

ct_wat_contract(0, "1", true) :- !.
ct_wat_contract(0, "0", false) :- !.

ct_teardown(wat, wat_ctx(Dir, _, _, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

wat_write_harness(Dir, HarnessJs) :-
    directory_file_path(Dir, 'harness.js', HarnessJs),
    Src = "const fs=require('fs');\n\c
const [,,wasmPath,exportName]=process.argv;\n\c
const buf=fs.readFileSync(wasmPath);\n\c
const imports={env:{print_i64:()=>{},print_char:()=>{},print_newline:()=>{}}};\n\c
WebAssembly.instantiate(buf,imports).then(({instance})=>{\n\c
  const fn=instance.exports[exportName];\n\c
  if(typeof fn!=='function'){console.log('ERR');process.exit(1);}\n\c
  console.log(fn());\n\c
}).catch(e=>{console.log('TRAP');process.exit(2);});\n",
    open(HarnessJs, write, S), write(S, Src), close(S).

% ============================================================
% Adapter: Haskell  (0-arity wrapper via `cabal run <key>`)
%
% write_wam_haskell_project/3 compiles predicate INDICATORS itself
% (unlike elixir, which takes WAM pairs), so this mirrors the WAT
% adapter shape. The driver (haskell_conformance_driver.hs) runs one
% wrapper key and prints true/false. Crucially it wires the context
% with compileTimeAtomTable and runs a 0-arity wrapper whose atoms are
% all baked into the compiled instruction stream — so there is NO
% runtime atom parsing and hence none of the atom-interning mismatch
% that sank the earlier throwaway driver.
%
% The build is a cabal compile (done once in ct_build); ct_run then
% `cabal run`s per query (fast, no recompile). Opt-in only.
% ============================================================

ct_build(haskell, Preds, Queries, haskell_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_haskell', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_haskell_project(AllPreds,
        [no_kernels(true), module_name('uw-hs-ct'), use_hashmap(false)], Dir),
    classic_haskell_driver(DriverSrc),
    directory_file_path(Dir, 'src/Main.hs', DriverDst),
    copy_file(DriverSrc, DriverDst),
    run_proc(cabal, ['build'], Dir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(haskell_build_failed(BExit, BErr)) ).

ct_run(haskell, haskell_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    absolute_file_name(Dir, Abs),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    run_proc_out(cabal, ['run', '-v0', 'uw-hs-ct', '--', KeyStr], Abs, _Exit, OutStr),
    normalize_space(string(Out), OutStr), bool_of_string(Out, Bool).

ct_teardown(haskell, haskell_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: Python  (0-arity wrapper -> `python3 main.py <key>` -> bool)
%
% write_wam_python_project/3 compiles predicate INDICATORS itself (like
% the Haskell adapter), so this mirrors that shape: synthesise one ground
% 0-arity wrapper per query, generate the project, and run each wrapper.
% Python is interpreted, so there is NO build step — generation in
% ct_build is the whole cost, and ct_run is a fast `python3 main.py` per
% query. Contract of the generated main.py: exit 0 and stdout `false.`
% is failure; exit 0 and one or more `A<n> = ...` register lines (and
% nothing else) is success. Any other exit status or output, including
% empty stdout, is a runner crash. Opt-in via CONFORMANCE_TARGETS=python.
% ============================================================

ct_build(python, Preds, Queries, python_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_python', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_python_project(AllPreds, [module_name(wam_ct)], Dir).

ct_run(python, python_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    run_proc_out(python3, ['main.py', KeyStr], Dir, Exit, OutStr),
    ct_python_answer(KeyAtom, Exit, OutStr, Bool).

%% Python CLI: both answers exit 0. Failure is exactly `false.`.
%% Success is only `A<n> = <value>` lines. Empty output is not success.
ct_python_answer(_Key, Exit, OutStr, Bool) :-
    ct_output_lines(OutStr, Lines),
    ct_python_contract(Exit, Lines, Bool), !.
ct_python_answer(Key, Exit, OutStr, _) :-
    throw(python_run_failed(Key, OutStr, Exit)).

ct_python_contract(0, ["false."], false) :- !.
ct_python_contract(0, Lines, true) :-
    Lines \== [],
    maplist(ct_reg_dump_line, Lines), !.

ct_teardown(python, python_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: JavaScript / Node
%   (0-arity wrapper -> `node generated_program.js <key>` -> true/false)
%
% write_wam_javascript_project/3 emits js/wam_runtime.js + js/generated_program.js.
% Node is interpreted, so there is NO build step — ct_build is pure generation,
% ct_run is a fast `node generated_program.js <wrapper>/0` per query. The CLI
% shim prints optional `A<n> = ...` lines and then `true` (exit 0) or
% exactly `false` (exit 1). Any other status or text, including empty
% stdout, `TRAP`, or exit 2, is a runner crash.
% Opt-in via CONFORMANCE_TARGETS=javascript.
% ============================================================

ct_build(javascript, Preds, Queries, javascript_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_javascript', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_javascript_project(AllPreds,
        [emit_mode(interpreter), module_name(wam_ct)], Dir).

ct_run(javascript, javascript_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    directory_file_path(Dir, 'js', JsDir),
    run_proc_out(node, ['generated_program.js', KeyStr], JsDir, Exit, OutStr),
    ct_javascript_answer(KeyAtom, Exit, OutStr, Bool).

%% JavaScript CLI: `true` is exit 0; `false` is exit 1. Register dumps
%% may precede `true`. Exit 1 is not a crash when the line is `false`.
ct_javascript_answer(_Key, Exit, OutStr, Bool) :-
    ct_output_lines(OutStr, Lines),
    ct_javascript_contract(Exit, Lines, Bool), !.
ct_javascript_answer(Key, Exit, OutStr, _) :-
    throw(javascript_run_failed(Key, OutStr, Exit)).

ct_javascript_contract(0, Lines, true) :-
    append(Regs, ["true"], Lines),
    maplist(ct_reg_dump_line, Regs), !.
ct_javascript_contract(1, ["false"], false) :- !.

ct_teardown(javascript, javascript_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: Go  (0-arity wrapper -> `./bin <key>` -> true/false)
%
% write_wam_go_project/3 compiles predicate INDICATORS itself, but its
% DEFAULT strategy is the dataflow/stream Go backend (a stdin filter),
% NOT the WAM pipeline the other backends share. prefer_wam(true) forces
% every predicate through compile_predicate_to_wam, so Go is tested on the
% same WAM lowering as scala/elixir/wat/haskell/python. We generate with
% package_name(main) (which emits a domain-specific benchmark main.go) and
% then OVERWRITE main.go with a tiny query-runner driver: it looks up the
% wrapper label in SharedWamLabels, sets vm.PC, and runs vm.Run() — which
% returns true only when the machine halts (Proceed with CP<=0), false on
% backtrack exhaustion. Go compiles fast to a single binary, so ct_build
% does the `go build` and ct_run is a cheap exec per query. The driver
% prints exactly `true` or `false` and exits 0 for both. Any other
% status or stdout (panic text, empty output, exit 1/2/3) is a runner
% crash. Opt-in via CONFORMANCE_TARGETS=go.
% ============================================================

go_runner_driver('package main

import (
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: runner <pred/arity>")
		os.Exit(2)
	}
	key := os.Args[1]
	pc, ok := SharedWamLabels[key]
	if !ok {
		fmt.Fprintln(os.Stderr, "unknown predicate: "+key)
		os.Exit(3)
	}
	ctx := NewWamContext(SharedWamCode, SharedWamLabels)
	vm := NewWamStateFromCtx(ctx)
	setupSharedForeignPredicates(vm)
	vm.PC = pc
	if vm.Run() {
		fmt.Println("true")
	} else {
		fmt.Println("false")
	}
}
').

ct_build(go, Preds, Queries, go_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_go', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_go_project(AllPreds,
        [package_name(main), module_name('uw_go_ct'), prefer_wam(true)], Dir),
    go_runner_driver(DriverSrc),
    directory_file_path(Dir, 'main.go', MainPath),
    setup_call_cleanup(open(MainPath, write, S), write(S, DriverSrc), close(S)),
    run_proc(go, ['build', '-o', 'runner', '.'], Dir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(go_build_failed(BExit, BErr)) ).

ct_run(go, go_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    % Execute via `go run` rather than exec'ing the built binary directly:
    % process_create(path(AbsPath)) fails to launch a binary under some
    % $TMPDIR layouts, whereas `go` is resolved on PATH and runs the program
    % from its own (warm) build cache. ct_build already gated compilation.
    run_proc_out(go, ['run', '.', KeyStr], Dir, Exit, OutStr),
    ct_plain_bool_answer(go, KeyAtom, Exit, OutStr, Bool).

ct_teardown(go, go_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: Rust  (0-arity wrapper -> `cargo run -- <key>` -> true/false)
%
% Like Go, write_wam_rust_project/3 attempts native lowering first and
% falls back to the shared WAM pipeline; the conformance predicates all
% take the WAM path. We generate the project, overwrite the emitted
% benchmark src/main.rs with a tiny query-runner driver (look up the
% wrapper label in shared_wam_program(), set vm.pc, run vm.run() — which
% returns true when the machine halts with pc==0), gate compilation with
% `cargo build`, and run each query with `cargo run` (cargo execs the
% binary from its own target dir, sidestepping the $TMPDIR exec issue the
% Go adapter hit). The generated crate has no external deps, so --offline
% needs no network. The driver prints exactly `true` or `false` and
% exits 0 for both (compiler warnings stay on stderr). Any other status
% or stdout is a runner crash. Opt-in via CONFORMANCE_TARGETS=rust.
% ============================================================

rust_runner_driver('use std::env;
use uw_rust_ct::state::WamState;
use uw_rust_ct::{shared_wam_program, setup_foreign_predicates};

fn main() {
    let key = match env::args().nth(1) {
        Some(k) => k,
        None => { eprintln!("usage: runner <pred/arity>"); std::process::exit(2); }
    };
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels.clone());
    setup_foreign_predicates(&mut vm);
    // Bound execution so a not-yet-conformant (xfailed) program that loops
    // returns false instead of hanging the harness. 5M is generous for the
    // legitimate conformance computations (fib(10)/ack(2,3) are well under
    // it) while bounding the runaway backtracking some programs still hit.
    vm.step_limit = 5_000_000;
    match labels.get(&key) {
        Some(&pc) => {
            vm.pc = pc;
            println!("{}", if vm.run() { "true" } else { "false" });
        }
        None => { eprintln!("unknown predicate: {}", key); std::process::exit(3); }
    }
}
').

ct_build(rust, Preds, Queries, rust_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_rust', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_rust_project(AllPreds,
        [module_name('uw_rust_ct'), no_kernels(true)], Dir),
    rust_runner_driver(DriverSrc),
    directory_file_path(Dir, 'src/main.rs', MainPath),
    setup_call_cleanup(open(MainPath, write, S), write(S, DriverSrc), close(S)),
    run_proc(cargo, ['build', '--offline', '-q'], Dir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(rust_build_failed(BExit, BErr)) ).

ct_run(rust, rust_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    run_proc_out(cargo, ['run', '--offline', '-q', '--bin', bench, '--', KeyStr],
                 Dir, Exit, OutStr),
    ct_plain_bool_answer(rust, KeyAtom, Exit, OutStr, Bool).

ct_teardown(rust, rust_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: C  (0-arity wrapper -> compiled binary, result via exit code)
%
% write_wam_c_project/3 emits wam_runtime.c + lib.c (and reuses the static
% wam_runtime.h shipped in the targets tree, which we copy in). Each
% predicate gets a setup_<pred>_<arity>() that registers its code; the
% driver calls them all, then wam_run_predicate(state, "ctw_N/0", ...).
% wam_run returns 0 on success (machine halted) and WAM_HALT on failure,
% which the driver maps to process exit status 0/1. We exec via shell/2
% (the pattern the C target's own tests use) rather than
% process_create(path(AbsBinary)), which is unreliable under $TMPDIR.
% Opt-in via CONFORMANCE_TARGETS=c.
% ============================================================

ct_build(c, Preds, Queries, c_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_c', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_c_project(AllPreds, [no_kernels(true)], Dir),
    c_copy_runtime_header(Dir),
    c_runner_driver(AllPreds, DriverSrc),
    directory_file_path(Dir, 'driver.c', DriverPath),
    setup_call_cleanup(open(DriverPath, write, S), write(S, DriverSrc), close(S)),
    run_proc(gcc, ['-O1', '-o', 'runner', 'driver.c', 'lib.c', 'wam_runtime.c', '-lm'],
             Dir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(c_build_failed(BExit, BErr)) ).

ct_run(c, c_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]),
    absolute_file_name(Dir, AbsDir),
    directory_file_path(AbsDir, runner, Exe),
    % Result is carried by the process exit status: 0 = true, 1 = false.
    format(atom(Cmd), 'timeout 30 ~w ~w', [Exe, KeyAtom]),
    shell(Cmd, Status),
    ( Status =:= 0 -> Bool = true
    ; Status =:= 1 -> Bool = false
    ; throw(c_run_failed(KeyAtom, Status)) ).

ct_teardown(c, c_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: C++  (0-arity wrapper -> compiled binary, result via exit code)
%
% write_wam_cpp_project/3 with emit_main(true) materialises a self-contained
% project under <Dir>/cpp/ (wam_runtime.{h,cpp}, generated_program.cpp, and
% a main.cpp CLI shim). The shim runs vm.query(argv[1], parsed_args),
% printing true/false and exiting 0/1 — so we need no hand-written driver.
% We build the three .cpp files with g++ and exec via shell/2 (matching the
% C adapter; process_create(path(tmpbin)) is unreliable under $TMPDIR).
% Opt-in via CONFORMANCE_TARGETS=cpp.
% ============================================================

ct_build(cpp, Preds, Queries, cpp_ctx(Dir, Map)) :-
    ct_tmp_dir('tmp_ct_cpp', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_cpp_project(AllPreds, [emit_main(true)], Dir),
    directory_file_path(Dir, cpp, CppDir),
    run_proc('g++', ['-O1', '-std=c++17', '-o', 'runner',
                     'wam_runtime.cpp', 'generated_program.cpp', 'main.cpp'],
             CppDir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(cpp_build_failed(BExit, BErr)) ).

ct_run(cpp, cpp_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]),
    absolute_file_name(Dir, AbsDir),
    directory_file_path(AbsDir, 'cpp/runner', Exe),
    % Result carried by the process exit status: 0 = true, 1 = false.
    format(atom(Cmd), 'timeout 30 ~w ~w', [Exe, KeyAtom]),
    shell(Cmd, Status),
    ( Status =:= 0 -> Bool = true
    ; Status =:= 1 -> Bool = false
    ; throw(cpp_run_failed(KeyAtom, Status)) ).

ct_teardown(cpp, cpp_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: Kotlin  (0-arity wrapper -> gradle run --args=<key> -> true/false)
%
% write_wam_kotlin_project/3 emits a Gradle Kotlin project. The human-facing
% Main prints "Ran <pred>" + registers; for conformance we pass
% conformance_main(true) so Main uses WamRuntime.tryRun and prints true/false
% (additive — default Main output for existing e2e tests is unchanged).
%
% Two opt-in targets share this adapter:
%   kotlin            — emit_mode(interpreter)
%   kotlin_functions  — emit_mode(functions) (native-first + WAM fallback)
% Classic multi-clause programs with last-call execute (member/append/acc-reverse)
% and deterministic mid-body call + arithmetic (fib/ack) lower under
% kotlin_functions (EMIT-KOTLIN-4/5). Nondeterministic mid-body call declines.
% ============================================================

ct_build(kotlin, Preds, Queries, kotlin_ctx(Dir, Map)) :-
    kotlin_ct_build(interpreter, Preds, Queries, Dir, Map).

ct_build(kotlin_functions, Preds, Queries, kotlin_ctx(Dir, Map)) :-
    kotlin_ct_build(functions, Preds, Queries, Dir, Map).

kotlin_ct_build(EmitMode, Preds, Queries, Dir, Map) :-
    ct_tmp_dir('tmp_ct_kotlin', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_kotlin_project(AllPreds,
        [module_name(wam_ct),
         emit_mode(EmitMode),
         conformance_main(true)], Dir),
    run_proc(gradle, ['-q', 'compileKotlin'], Dir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(kotlin_build_failed(BExit, BErr)) ).

ct_run(kotlin, Ctx, K, A, Bool) :-
    kotlin_ct_run(Ctx, K, A, Bool).
ct_run(kotlin_functions, Ctx, K, A, Bool) :-
    kotlin_ct_run(Ctx, K, A, Bool).

kotlin_ct_run(kotlin_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    format(atom(ArgsOpt), '--args=~w', [KeyStr]),
    run_proc_out(gradle, ['-q', 'run', ArgsOpt], Dir, _Exit, OutStr),
    normalize_space(string(Out), OutStr),
    bool_of_string(Out, Bool).

ct_teardown(kotlin, kotlin_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).
ct_teardown(kotlin_functions, kotlin_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: F#  (0-arity wrapper -> `dotnet run -- <key>` -> true/false)
%
% write_wam_fsharp_project/3 emits a .NET F# exe. The default Program.fs is
% a TSV/LMDB benchmark driver; for conformance we pass conformance_main(true)
% so Program.fs uses tryRun (dispatchCall) and prints true/false (additive —
% default human-facing benchmark output for existing smokes is unchanged).
%
% Two opt-in targets share this adapter:
%   fsharp            — emit_mode(interpreter)
%   fsharp_functions  — emit_mode(functions) (native-first + WAM fallback)
% Opt-in via CONFORMANCE_TARGETS=fsharp[,fsharp_functions].
% ============================================================

ct_build(fsharp, Preds, Queries, fsharp_ctx(Dir, Map)) :-
    fsharp_ct_build(interpreter, Preds, Queries, Dir, Map).

ct_build(fsharp_functions, Preds, Queries, fsharp_ctx(Dir, Map)) :-
    fsharp_ct_build(functions, Preds, Queries, Dir, Map).

fsharp_ct_build(EmitMode, Preds, Queries, Dir, Map) :-
    setenv('DOTNET_CLI_TELEMETRY_OPTOUT', '1'),
    setenv('DOTNET_NOLOGO', '1'),
    ct_tmp_dir('tmp_ct_fsharp', Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_fsharp_project(AllPreds,
        [module_name(wam_ct),
         no_kernels(true),
         emit_mode(EmitMode),
         conformance_main(true)], Dir),
    run_proc(dotnet, ['build', '--nologo', '-v', 'q'], Dir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(fsharp_build_failed(BExit, BErr)) ).

ct_run(fsharp, Ctx, K, A, Bool) :-
    fsharp_ct_run(Ctx, K, A, Bool).
ct_run(fsharp_functions, Ctx, K, A, Bool) :-
    fsharp_ct_run(Ctx, K, A, Bool).

fsharp_ct_run(fsharp_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    % --no-build: ct_build already gated compilation. Do NOT pass --nologo
    % here: on some SDK versions it is forwarded as argv[0] even after `--`,
    % which makes tryRun look up the wrong predicate key. DOTNET_NOLOGO=1
    % (set in fsharp_ct_build) suppresses the banner instead.
    run_proc_out(dotnet, ['run', '--no-build', '--', KeyStr],
                 Dir, _Exit, OutStr),
    normalize_space(string(Out), OutStr),
    bool_of_string(Out, Bool).

ct_teardown(fsharp, fsharp_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).
ct_teardown(fsharp_functions, fsharp_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

% ============================================================
% Adapter: R  (0-arity wrapper -> `Rscript generated_program.R <key>` -> true/false)
%
% write_wam_r_project/3 emits DESCRIPTION + R/wam_runtime.R +
% R/generated_program.R. The default Rscript main is a human/bench CLI; for
% conformance we pass conformance_main(true) so main prints only true/false
% via WamRuntime$run_predicate (additive — default CLI unchanged).
%
% runtime_parser(off) is pinned: classic queries use 0-arity wrappers so CLI
% term parsing is unused; pinning off keeps generation deterministic (R's
% default is native(parse_term)).
%
% Two opt-in targets share this adapter:
%   r            — emit_mode(interpreter)
%   r_functions  — emit_mode(functions) (native-first + WAM fallback)
% No compile step — ct_build writes the project; ct_run sources from R/.
% Opt-in via CONFORMANCE_TARGETS=r[,r_functions].
% ============================================================

ct_build(r, Preds, Queries, r_ctx(Dir, Map)) :-
    r_ct_build(interpreter, Preds, Queries, Dir, Map).

ct_build(r_functions, Preds, Queries, r_ctx(Dir, Map)) :-
    r_ct_build(functions, Preds, Queries, Dir, Map).

r_ct_build(EmitMode, Preds, Queries, Dir, Map) :-
    % Distinct prefix per emit mode: both modes write R/generated_program.R
    % (no compile-artifact isolation), so a shared tmp_ct_r stamp collision
    % would silently overwrite the other mode's sources.
    format(atom(TmpPrefix), 'tmp_ct_r_~w', [EmitMode]),
    ct_tmp_dir(TmpPrefix, Dir),
    synth_wrappers(Queries, WPreds, Map),
    maplist(strip_pred, Preds, BarePreds),
    append(WPreds, BarePreds, AllPreds0),
    maplist(qualify_user, AllPreds0, AllPreds),
    write_wam_r_project(AllPreds,
        [module_name(wam_ct),
         emit_mode(EmitMode),
         runtime_parser(off),
         conformance_main(true)], Dir),
    % Syntax gate: source under Rscript -e (sys.nframe()>0 skips CLI main).
    directory_file_path(Dir, 'R', RDir),
    run_proc('Rscript', ['-e', 'source("generated_program.R")'],
             RDir, BExit, BErr),
    ( BExit =:= 0 -> true ; throw(r_build_failed(BExit, BErr)) ).

ct_run(r, Ctx, K, A, Bool) :-
    r_ct_run(Ctx, K, A, Bool).
ct_run(r_functions, Ctx, K, A, Bool) :-
    r_ct_run(Ctx, K, A, Bool).

r_ct_run(r_ctx(Dir, Map), K, A, Bool) :-
    memberchk((K-A)-WName, Map),
    format(atom(KeyAtom), '~w/0', [WName]), atom_string(KeyAtom, KeyStr),
    directory_file_path(Dir, 'R', RDir),
    % cwd = R/ so wam_runtime.R resolves next to generated_program.R
    % (sys.frame(1)$ofile is unreliable under Rscript path invocation).
    % Keep bool_of_string strict: empty/garbage stdout must fail the run
    % (→ error(run_failed)), not collapse to false — that would mask
    % crashes as correct negatives.
    run_proc_out('Rscript', ['generated_program.R', KeyStr],
                 RDir, _Exit, OutStr),
    normalize_space(string(Out), OutStr),
    bool_of_string(Out, Bool).

ct_teardown(r, r_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).
ct_teardown(r_functions, r_ctx(Dir, Map)) :-
    cleanup_dir(Dir), abolish_wrappers(Map).

%% c_copy_runtime_header(+Dir) — copy the static wam_runtime.h into Dir.
c_copy_runtime_header(Dir) :-
    module_property(wam_c_target, file(TargetFile)),
    file_directory_name(TargetFile, TargetsDir),
    directory_file_path(TargetsDir, 'wam_c_runtime/wam_runtime.h', HdrSrc),
    directory_file_path(Dir, 'wam_runtime.h', HdrDst),
    copy_file(HdrSrc, HdrDst).

%% c_runner_driver(+QualifiedPreds, -CSource)
%  A main() that registers every predicate (setup_<pred>_<arity>) then runs
%  the predicate named on argv[1], exiting 0 (true) / 1 (false).
c_runner_driver(Preds, Src) :-
    findall(Decl-Call,
        ( member(_M:N/A, Preds),
          format(atom(Decl), 'void setup_~w_~w(WamState*);', [N, A]),
          format(atom(Call), '    setup_~w_~w(&state);', [N, A]) ),
        Pairs),
    pairs_keys_values(Pairs, Decls, Calls),
    atomic_list_concat(Decls, '\n', DeclS),
    atomic_list_concat(Calls, '\n', CallS),
    format(atom(Src),
'#include <string.h>\n#include <stdio.h>\n#include "wam_runtime.h"\n~w\n\c
int main(int argc, char **argv) {\n\c
    WamState state; wam_state_init(&state);\n~w\n\c
    if (argc < 2) { return 2; }\n\c
    WamValue args[1];\n\c
    int rc = wam_run_predicate(&state, argv[1], args, 0);\n\c
    wam_free_state(&state);\n\c
    return (rc == 0) ? 0 : 1;\n\c
}\n', [DeclS, CallS]).

qualify_user(_M:N/A, user:N/A) :- !.
qualify_user(N/A, user:N/A).

:- ( prolog_load_context(directory, Dir),
     directory_file_path(Dir, 'fixtures/haskell_conformance_driver.hs', P),
     assertz(classic_haskell_driver_fact(P))
   ; true ).
classic_haskell_driver(P) :- classic_haskell_driver_fact(P).

ct_prepare_compilers :-
    findall(T, ct_default_target(T), Defaults),
    ct_compiler_selection(Defaults, Targets),
    ct_compiler_load_mode(Mode),
    ct_load_compilers(Mode, Targets).

% A load-time error must be nonzero even with SWI's `-g run_tests -t halt`
% entrypoint, which can otherwise leave consult/setup errors as false greens.
ct_initialize_compilers :-
    catch(( ct_prepare_compilers -> true
          ; throw(error(conformance_compiler_load_failed, _)) ),
          Error, (print_message(error, Error), halt(1))).
:- initialization(ct_initialize_compilers).
