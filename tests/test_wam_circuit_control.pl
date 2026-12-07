:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Milestone 2b tests: deterministic control flow for the WAM Circuit IR
% (program code table, call/execute/allocate/deallocate, cp/E/env stack,
% Y registers via encoded get/put operands, absorbing halt + inactive
% isolation, SWI-Prolog parity, seeded randomized step parity).
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_control.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_target').
:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(random)).

% Resolve fixture modules from this file's directory so the suite runs
% from any working directory (not only the repo root).
:- dynamic wcc_test_file_dir/1.
:- prolog_load_context(directory, Dir),
   asserta(wcc_test_file_dir(Dir)).

wcc_fixture_path(BaseName, Path) :-
    wcc_test_file_dir(Dir),
    directory_file_path(Dir, fixtures, FixDir),
    directory_file_path(FixDir, BaseName, Path).

% ---------------------------------------------------------------------------
% Fixtures (single-clause; multi-clause preds remain unsupported)
% ---------------------------------------------------------------------------

:- dynamic user:wcc_color/1, user:wcc_alias/1,
           user:wcc_edge1/2, user:wcc_edge2/2, user:wcc_chain/2,
           user:wcc_both/2, user:wcc_loop/0, user:wcc_d/0,
           user:wcc_leaf/1, user:wcc_mid/1, user:wcc_deep/2,
           user:wcc_deep2/1, user:wcc_mid2/1, user:wcc_inner/1,
           user:wcc_pick/2, user:wcc_use/2,
           user:wcc_pair/2, user:wcc_same/2,
           user:wcc_wide_leaf/4, user:wcc_wide_mid/1, user:wcc_wide_root/1.

user:wcc_color(red).
user:wcc_alias(X) :- wcc_color(X).
user:wcc_edge1(a, b).
user:wcc_edge2(b, c).
user:wcc_chain(X, Z) :- wcc_edge1(X, Y), wcc_edge2(Y, Z).
user:wcc_both(X, Y) :- wcc_color(X), wcc_color(Y).
user:wcc_loop :- wcc_loop.
user:wcc_d :- wcc_d, wcc_color(_).
user:wcc_leaf(b).
user:wcc_mid(X) :- wcc_leaf(X).
% X is unused after the head (singleton); Y is permanent across mid/1.
user:wcc_deep(_X, Z) :- wcc_mid(Y), wcc_edge2(Y, Z).
% Nested non-tail: caller and callee each keep a distinct Y across a call.
% deep2's Y must stay b (from mid2) for use/2; mid2's Q must stay a for pick/2.
% Mixing frames yields a wrong answer (unlike deep/2, whose second goal can
% still succeed if the caller's Y were replaced by a fresh variable).
user:wcc_deep2(Z) :- wcc_mid2(Y), wcc_use(Y, Z).
user:wcc_mid2(X) :- wcc_inner(Q), wcc_pick(Q, X).
user:wcc_inner(a).
user:wcc_pick(a, b).
user:wcc_use(b, c).
user:wcc_pair(a, b).
user:wcc_same(X, X).
% Callee needs A1..A4; root arity is 1 — A-bank must size from the program.
user:wcc_wide_leaf(a, b, c, d).
user:wcc_wide_mid(X) :- wcc_wide_leaf(X, b, c, d).
user:wcc_wide_root(X) :- wcc_wide_mid(X).

:- begin_tests(wam_circuit_control).

ctrl_opts(Opts) :-
    % max_pdl(4) covers same/2 constant queries without the huge
    % step-circuit cost of the historical default of 16.
    Opts = [heap_size(32), deref_k(4), max_env(8), max_pdl(4)].

% =====================================================================
% Real compiler fixtures
% =====================================================================

test(alias_allocate_deallocate_execute) :-
    ctrl_opts(Opts),
    compile_predicate_to_circuit(wcc_alias/1, Opts, C),
    assertion(memberchk(allocate, C.instructions)),
    assertion(memberchk(deallocate, C.instructions)),
    assertion(once((member(I, C.instructions), I = execute(_)))),
    assertion(memberchk((user:wcc_color/1)-_, C.entries)),
    wam_circuit_run(C, [red], ok, [red]),
    wam_circuit_run(C, [_], ok, [X]),
    assertion(X == red),
    wam_circuit_run(C, [blue], fail, _).

test(chain_y_across_call) :-
    ctrl_opts(Opts),
    compile_predicate_to_circuit(wcc_chain/2, Opts, C),
    assertion(once((member(I, C.instructions), I = call(_, _)))),
    assertion(once((member(get_variable(Y, _), C.instructions),
                    (string_chars(Y, ['Y'|_]) ; atom_chars(Y, ['Y'|_]))))),
    wam_circuit_run(C, [a, c], ok, [a, c]),
    wam_circuit_run(C, [a, _], ok, [a, Z]),
    assertion(Z == c),
    wam_circuit_run(C, [a, b], fail, _).

test(both_two_calls) :-
    ctrl_opts(Opts),
    compile_predicate_to_circuit(wcc_both/2, Opts, C),
    wam_circuit_run(C, [red, red], ok, [red, red]),
    wam_circuit_run(C, [_, _], ok, [X, Y]),
    assertion(X == red),
    assertion(Y == red),
    wam_circuit_run(C, [red, blue], fail, _).

test(loop_max_steps_incomplete) :-
    ctrl_opts(Opts0),
    Opts = [max_steps(16)|Opts0],
    compile_predicate_to_circuit(wcc_loop/0, Opts, C),
    wam_circuit_run(C, [], incomplete, _).

test(env_overflow_incomplete) :-
    % max_env(1): recursive allocate in d/0 overflows the environment stack.
    Opts = [heap_size(32), deref_k(4), max_env(1), max_steps(64)],
    compile_predicate_to_circuit(wcc_d/0, Opts, C),
    wam_circuit_run(C, [], incomplete, _).

test(nested_non_tail_preserves_y_and_cp) :-
    % deep calls mid (non-tail), mid calls leaf; Y from mid must survive
    % so edge2(Y,Z) can succeed after return.
    ctrl_opts(Opts),
    compile_predicate_to_circuit(wcc_deep/2, Opts, C),
    assertion(memberchk((user:wcc_mid/1)-_, C.entries)),
    assertion(memberchk((user:wcc_leaf/1)-_, C.entries)),
    assertion(memberchk((user:wcc_edge2/2)-_, C.entries)),
    wam_circuit_run(C, [_, c], ok, [_, c]),
    wam_circuit_run(C, [ignored, c], ok, [ignored, c]),
    wam_circuit_run(C, [_, b], fail, _).

test(nested_caller_and_callee_y_across_call) :-
    % deep2(Z) :- mid2(Y), use(Y, Z).
    % mid2(X)  :- inner(Q), pick(Q, X).
    % Caller Y (b) and callee Y (a) must both survive; a frame mix-up
    % feeds use/2 the wrong value and fails or binds the wrong Z.
    ctrl_opts(Opts),
    compile_predicate_to_circuit(wcc_deep2/1, Opts, C),
    assertion(memberchk((user:wcc_mid2/1)-_, C.entries)),
    assertion(memberchk((user:wcc_inner/1)-_, C.entries)),
    assertion(memberchk((user:wcc_pick/2)-_, C.entries)),
    assertion(memberchk((user:wcc_use/2)-_, C.entries)),
    wam_circuit_run(C, [_], ok, [Z]),
    assertion(Z == c),
    wam_circuit_run(C, [c], ok, [c]),
    wam_circuit_run(C, [b], fail, _),
    % SWI-Prolog agrees.
    wcc_deep2(SZ),
    assertion(SZ == c),
    assertion(user:wcc_deep2(c)),
    assertion(\+ user:wcc_deep2(b)).

test(a_register_bank_sized_from_reachable_program) :-
    % Without reg_size override: root/1 → mid/1 → leaf/4 must allocate
    % A0..A3 from the callee, matching SWI (X = a).
    ctrl_opts(Opts),
    compile_predicate_to_circuit(wcc_wide_root/1, Opts, C),
    assertion(C.config.reg_size >= 4),
    wam_circuit_run(C, [_], ok, [X]),
    assertion(X == a),
    wam_circuit_run(C, [a], ok, [a]),
    wam_circuit_run(C, [z], fail, _).

test(init_state_cp_is_top_level_return_sentinel) :-
    % Hand-built step state that never sets cp: cir_init_state must leave
    % cp = CodeLen so proceed finishes done/ok (cp=0 would loop at addr 0).
    H = 8, R = 4, CodeLen = 2, MaxImm = 20, K = 4,
    cir_step_decls(H, R, CodeLen, MaxImm, Decls),
    cir_init_state(Decls, S0),
    cir_get_wire(S0, cp, CP0),
    assertion(CP0 =:= CodeLen),
    cir_get_wire(S0, e, E0),
    cir_decl_table(Decls, env_ce, MaxEnv, _),
    assertion(E0 =:= MaxEnv),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    cir_set_table(S3, code_op, [OGC, OPR], S4),
    cir_set_table(S4, code_a1, [5, 0], S5),
    cir_set_table(S5, code_a2, [0, 0], S6),
    cir_tag_ref(REF),
    cir_set_table(S6, heap_tag, [REF,0,0,0,0,0,0,0], S7),
    cir_set_table(S7, heap_val, [0,0,0,0,0,0,0,0], S8),
    cir_set_wire(S8, heap_top, 1, S9),
    cir_set_table(S9, reg_tag, [REF,0,0,0], S10),
    cir_set_table(S10, reg_val, [0,0,0,0], S11),
    S12 = S11.put(deref_k, K),
    % Deliberately do not touch cp / e / env_top after init.
    cir_run_steps(S12, 4, Final, St),
    cir_get_wire(Final, done, Done),
    cir_get_wire(Final, incomplete, Inc),
    cir_get_wire(Final, p, P),
    assertion(St == ok),
    assertion(Done =:= 1),
    assertion(Inc =:= 0),
    assertion(P =:= CodeLen).

% =====================================================================
% Module resolution (qualified root, imports, inheritance, dual leaves)
% =====================================================================

ensure_module_fixtures :-
    % Load without importing into the plunit module (avoids export clashes).
    % current_module/1 can be true for an empty auto-created module after the
    % test source mentions Mod:Goal, so key off a real exported predicate.
    % Paths are absolute under this test file's directory (cwd-independent).
    (   current_predicate(wcc_mod_shadow:shadow_entry/1)
    ->  true
    ;   wcc_fixture_path(wcc_mod_shadow, PathShadow),
        use_module(PathShadow, [])
    ),
    (   current_predicate(wcc_mod_import:import_entry/1)
    ->  true
    ;   wcc_fixture_path(wcc_mod_import, PathImport),
        use_module(PathImport, [])
    ),
    (   current_predicate(wcc_mod_inherit:inherit_entry/1)
    ->  true
    ;   wcc_fixture_path(wcc_mod_inherit, PathInherit),
        use_module(PathInherit, [])
    ),
    (   current_predicate(wcc_mod_a:dual_entry/2)
    ->  true
    ;   wcc_fixture_path(wcc_mod_a, PathA),
        use_module(PathA, [])
    ),
    (   current_predicate(user:leaf/1)
    ->  true
    ;   assertz(user:leaf(blue))
    ),
    (   current_predicate(user:wcc_inherit_leaf/1)
    ->  true
    ;   assertz(user:wcc_inherit_leaf(yellow))
    ).

test(module_shadowed_local_leaf) :-
    ensure_module_fixtures,
    % Empty options: Module:Pred/Arity wins over module(...).
    compile_predicate_to_circuit(wcc_mod_shadow:shadow_entry/1, [], C),
    assertion(memberchk((wcc_mod_shadow:leaf/1)-_, C.entries)),
    assertion(\+ memberchk((user:leaf/1)-_, C.entries)),
    wam_circuit_run(C, [_], ok, [X]),
    assertion(X == red),
    wam_circuit_run(C, [red], ok, [red]),
    wam_circuit_run(C, [blue], fail, _),
    % SWI agrees.
    wcc_mod_shadow:shadow_entry(SX),
    assertion(SX == red).

test(module_imported_callee) :-
    ensure_module_fixtures,
    compile_predicate_to_circuit(wcc_mod_import:import_entry/1, [], C),
    assertion(memberchk((wcc_mod_provider:provided/1)-_, C.entries)),
    wam_circuit_run(C, [_], ok, [X]),
    assertion(X == green),
    wam_circuit_run(C, [green], ok, [green]),
    wam_circuit_run(C, [red], fail, _).

test(module_inherited_from_user) :-
    ensure_module_fixtures,
    compile_predicate_to_circuit(wcc_mod_inherit:inherit_entry/1, [], C),
    assertion(memberchk((user:wcc_inherit_leaf/1)-_, C.entries)),
    wam_circuit_run(C, [_], ok, [X]),
    assertion(X == yellow),
    wam_circuit_run(C, [yellow], ok, [yellow]),
    wam_circuit_run(C, [red], fail, _).

test(module_dual_same_callee_name) :-
    ensure_module_fixtures,
    compile_predicate_to_circuit(wcc_mod_a:dual_entry/2, [], C),
    assertion(memberchk((wcc_mod_a:leaf/1)-_, C.entries)),
    assertion(memberchk((wcc_mod_b:leaf/1)-_, C.entries)),
    assertion(memberchk((wcc_mod_b:get_leaf/1)-_, C.entries)),
    wam_circuit_run(C, [_, _], ok, [X, Y]),
    assertion(X == from_a),
    assertion(Y == from_b),
    wam_circuit_run(C, [from_a, from_b], ok, [from_a, from_b]),
    wam_circuit_run(C, [from_b, from_a], fail, _).

% Imported entry point: lookup module is wcc_mod_a, but clauses live in
% wcc_mod_b — root calls must resolve from the implementation module.
test(module_imported_entry_qualified) :-
    ensure_module_fixtures,
    compile_predicate_to_circuit(wcc_mod_a:get_leaf/1, [], C),
    assertion(memberchk((wcc_mod_b:get_leaf/1)-_, C.entries)),
    assertion(memberchk((wcc_mod_b:leaf/1)-_, C.entries)),
    assertion(\+ memberchk((wcc_mod_a:leaf/1)-_, C.entries)),
    wam_circuit_run(C, [_], ok, [X]),
    assertion(X == from_b),
    wam_circuit_run(C, [from_b], ok, [from_b]),
    wam_circuit_run(C, [from_a], fail, _),
    wcc_mod_a:get_leaf(SX),
    assertion(SX == from_b).

test(module_imported_entry_via_option) :-
    ensure_module_fixtures,
    compile_predicate_to_circuit(get_leaf/1, [module(wcc_mod_a)], C),
    assertion(memberchk((wcc_mod_b:get_leaf/1)-_, C.entries)),
    assertion(memberchk((wcc_mod_b:leaf/1)-_, C.entries)),
    wam_circuit_run(C, [_], ok, [X]),
    assertion(X == from_b),
    wam_circuit_run(C, [from_b], ok, [from_b]),
    wam_circuit_run(C, [from_a], fail, _).

% Hand-built WAM items with no source predicate still compile (no
% implementation_module to resolve; lookup module is kept as the key).
test(hand_built_items_still_compile) :-
    compile_wam_items_to_circuit(wcc_hand/1,
        [label("wcc_hand/1"), get_constant("ok", "A1"), proceed],
        [], C),
    assertion(C.pred == wcc_hand/1),
    assertion(memberchk((user:wcc_hand/1)-_, C.entries)),
    wam_circuit_run(C, [ok], ok, [ok]),
    wam_circuit_run(C, [no], fail, _).

% =====================================================================
% Parity with SWI-Prolog (constants + shared variables)
% =====================================================================

test(parity_with_prolog_control) :-
    Pool = [a, b, c, red, blue, v1, v2],
    forall(member(PI, [wcc_alias/1, wcc_chain/2, wcc_both/2,
                       wcc_deep/2, wcc_deep2/1, wcc_color/1,
                       wcc_pair/2, wcc_same/2]),
           parity_for(PI, Pool)).

parity_for(Name/Arity, Pool) :-
    ctrl_opts(Opts),
    compile_predicate_to_circuit(Name/Arity, Opts, C),
    forall(arg_pattern(Arity, Pool, Args),
           parity_case(Name, C, Args)).

arg_pattern(N, Pool, Args) :-
    length(Tokens, N),
    maplist([T]>>member(T, Pool), Tokens),
    maplist(token_arg(_V1, _V2), Tokens, Args).

token_arg(V1, _, v1, V1) :- !.
token_arg(_, V2, v2, V2) :- !.
token_arg(_, _, C, C).

parity_case(Name, C, Args) :-
    Goal =.. [Name|Args],
    copy_term(Args-Goal, Expected-ExpGoal),
    (   call(user:ExpGoal)
    ->  wam_circuit_run(C, Args, Status, Answer),
        assertion(Status == ok),
        assertion(Answer =@= Expected),
        assert_alias_parity(Args, Answer, Expected)
    ;   wam_circuit_run(C, Args, Status, _),
        assertion(Status == fail)
    ).

assert_alias_parity(Args, Answer, Expected) :-
    findall(I-J,
            ( nth0(I, Args, Ai), nth0(J, Args, Aj), I < J,
              var(Ai), Ai == Aj ),
            Shared),
    forall(member(I-J, Shared),
           ( nth0(I, Answer, Ai), nth0(J, Answer, Aj),
             nth0(I, Expected, Ei), nth0(J, Expected, Ej),
             assertion(Ai == Aj),
             assertion((Ei == Ej) ; (nonvar(Ei), nonvar(Ej), Ei == Aj)) )).

% =====================================================================
% Absorbing halt + inactive-branch isolation for new instructions
% =====================================================================

mk_ctrl_machine(H, R, CodeLen, MaxImm, MaxEnv, MaxY, K, Decls, State) :-
    cir_step_decls(H, R, CodeLen, MaxImm, MaxEnv, MaxY, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    State = S6.put(deref_k, K).

install_code_tables(State0, Op, A1, A2, State) :-
    cir_set_table(State0, code_op, Op, S1),
    cir_set_table(S1, code_a1, A1, S2),
    cir_set_table(S2, code_a2, A2, State).

snapshot_ctrl(State, snap{
    heap_tag: HT, heap_val: HV, reg_tag: RT, reg_val: RV,
    xreg_tag: XT, xreg_val: XV,
    code_op: CO, code_a1: CA1, code_a2: CA2,
    env_ce: ECE, env_cp: ECP, env_y_tag: EYT, env_y_val: EYV,
    fail: F, incomplete: I, heap_top: Top, struct_ptr: S,
    mode_read: M, p: P, done: D, cp: CP, e: E, env_top: ET, status: St
}) :-
    cir_get_table(State, heap_tag, HT),
    cir_get_table(State, heap_val, HV),
    cir_get_table(State, reg_tag, RT),
    cir_get_table(State, reg_val, RV),
    cir_get_table(State, xreg_tag, XT),
    cir_get_table(State, xreg_val, XV),
    cir_get_table(State, code_op, CO),
    cir_get_table(State, code_a1, CA1),
    cir_get_table(State, code_a2, CA2),
    cir_get_table(State, env_ce, ECE),
    cir_get_table(State, env_cp, ECP),
    cir_get_table(State, env_y_tag, EYT),
    cir_get_table(State, env_y_val, EYV),
    cir_get_wire(State, fail, F),
    cir_get_wire(State, incomplete, I),
    cir_get_wire(State, heap_top, Top),
    cir_get_wire(State, struct_ptr, S),
    cir_get_wire(State, mode_read, M),
    cir_get_wire(State, p, P),
    cir_get_wire(State, done, D),
    cir_get_wire(State, cp, CP),
    cir_get_wire(State, e, E),
    cir_get_wire(State, env_top, ET),
    cir_get_status(State, St).

states_ctrl_equal(A, B) :-
    snapshot_ctrl(A, Snap),
    snapshot_ctrl(B, Snap).

assert_unchanged(Snap, State) :-
    snapshot_ctrl(State, Snap2),
    assertion(Snap == Snap2).

direct_eval_step(State0, State) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_decl_table(Decls, code_op, CodeLen, _),
    (   get_dict(deref_k, State0, K0) -> K = K0 ; K = 8 ),
    Config0 = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
    cir_config_with_control(Config0, Config),
    cir_lower_step(Config, CodeLen, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    cir_eval_compiled(Decls, Compiled, State0, State).

test(absorbing_halt_done_with_control_state) :-
    mk_ctrl_machine(4, 2, 2, 8, 4, 2, 4, _Decls, S0),
    cir_op_allocate(OAL),
    cir_op_proceed(OPR),
    install_code_tables(S0, [OAL, OPR], [0, 0], [0, 0], S1),
    cir_set_wire(S1, done, 1, S2),
    snapshot_ctrl(S2, Snap),
    direct_eval_step(S2, CirS),
    ref_wam_step(S2, RefS, _),
    assertion(states_ctrl_equal(CirS, RefS)),
    assert_unchanged(Snap, CirS).

test(inactive_deallocate_masks_bad_e) :-
    % E = MaxEnv (null) would be OOR for env_ce if read unmasked.
    % An inactive deallocate (proceed is active) must leave state ok.
    MaxEnv = 4,
    mk_ctrl_machine(4, 2, 2, 8, MaxEnv, 2, 4, _Decls, S0),
    cir_op_proceed(OPR),
    cir_op_deallocate(ODL),
    % Slot 0 = proceed (active); slot 1 unused. Force a bad E and ensure
    % an inactive deallocate branch elsewhere cannot raise incomplete.
    % Build code where only proceed runs at P=0; deallocate is never fetched
    % but its branch Active is false — covered by lowering all branches.
    install_code_tables(S0, [OPR, ODL], [0, 0], [0, 0], S1),
    cir_set_wire(S1, e, MaxEnv, S2),  % null environment
    cir_set_wire(S2, env_top, 0, S3),
    direct_eval_step(S3, CirS),
    ref_wam_step(S3, RefS, _),
    assertion(states_ctrl_equal(CirS, RefS)),
    cir_get_status(CirS, ok),
    cir_get_wire(CirS, incomplete, 0),
    cir_get_wire(CirS, done, 1).

test(inactive_deallocate_when_allocate_runs) :-
    MaxEnv = 4,
    mk_ctrl_machine(4, 2, 2, 8, MaxEnv, 2, 4, _Decls, S0),
    cir_op_allocate(OAL),
    cir_op_deallocate(ODL),
    install_code_tables(S0, [OAL, ODL], [0, 0], [0, 0], S1),
    cir_set_wire(S1, e, MaxEnv, S2),
    cir_set_wire(S2, env_top, 0, S3),
    % P=0 runs allocate; deallocate branch is inactive with bad E.
    direct_eval_step(S3, CirS),
    ref_wam_step(S3, RefS, _),
    assertion(states_ctrl_equal(CirS, RefS)),
    cir_get_status(CirS, ok),
    cir_get_wire(CirS, incomplete, 0),
    cir_get_wire(CirS, env_top, 1).

% =====================================================================
% Seeded randomized full-state step parity (incl. cp/E/stack)
% =====================================================================

test(randomized_control_step_parity, [true(NTrials =:= 80)]) :-
    NTrials = 80,
    set_random(seed(7026)),
    forall(between(1, NTrials, _), random_ctrl_step_trial).

random_ctrl_step_trial :-
    (   random(2) =:= 0 -> K = 4 ; K = 8 ),
    R is 2 + random(3),
    CodeLen is 2 + random(4),
    MaxEnv is 2 + random(3),
    MaxY is 1 + random(3),
    cir_reg_x_base(XBase),
    cir_reg_y_base(YBase),
    MaxImm is max(32, max(XBase + R, YBase + MaxY)),
    H is 4 + random(4),
    mk_ctrl_machine(H, R, CodeLen, MaxImm, MaxEnv, MaxY, K, _Decls, S0),
    random_ctrl_code(CodeLen, R, MaxY, MaxImm, CodeLen, Op, A1, A2),
    install_code_tables(S0, Op, A1, A2, S1),
    random_heap_regs(S1, H, R, S2),
    random_env(S2, MaxEnv, MaxY, S3),
    HaltKind is random(4),
    (   HaltKind =:= 0
    ->  cir_set_wire(S3, fail, 1, T0), S4 = T0.put(status, fail)
    ;   HaltKind =:= 1
    ->  cir_set_wire(S3, incomplete, 1, T0), S4 = T0.put(status, incomplete)
    ;   HaltKind =:= 2
    ->  cir_set_wire(S3, done, 1, T0),
        ( random(2) =:= 0 -> PDone = CodeLen ; PDone = 0 ),
        cir_set_wire(T0, p, PDone, S4)
    ;   PLive is random(CodeLen + 1),
        cir_set_wire(S3, p, PLive, S4)
    ),
    direct_eval_step(S4, CirS),
    ref_wam_step(S4, RefS, _),
    (   states_ctrl_equal(CirS, RefS)
    ->  true
    ;   format(user_error,
               'ctrl step parity mismatch K=~w~ncircuit=~p~nref=~p~n',
               [K, CirS, RefS]),
        fail
    ).

random_ctrl_code(CodeLen, R, MaxY, MaxImm, CL, Op, A1, A2) :-
    length(Op0, CodeLen),
    length(A10, CodeLen),
    length(A20, CodeLen),
    maplist(random_ctrl_instr(R, MaxY, MaxImm, CL), Op0, A10, A20),
    (   random(3) =:= 0
    ->  cir_op_proceed(OPR),
        Last is CodeLen - 1,
        nth0(Last, Op0, _, OpRest),
        nth0(Last, Op, OPR, OpRest),
        nth0(Last, A10, _, A1Rest),
        nth0(Last, A1, 0, A1Rest),
        nth0(Last, A20, _, A2Rest),
        nth0(Last, A2, 0, A2Rest)
    ;   Op = Op0, A1 = A10, A2 = A20
    ).

random_ctrl_instr(R, MaxY, MaxImm, CL, Op, A1, A2) :-
    Kind is random(12),
    (   Kind =:= 0
    ->  cir_op_get_constant(Op), A1 is 1 + random(max(1, MaxImm)), A2 is random(R)
    ;   Kind =:= 1
    ->  cir_op_get_variable(Op),
        random_reg_enc(R, MaxY, A1),
        random_reg_enc(R, MaxY, A2)
    ;   Kind =:= 2
    ->  cir_op_get_value(Op),
        random_reg_enc(R, MaxY, A1),
        random_reg_enc(R, MaxY, A2)
    ;   Kind =:= 3
    ->  cir_op_put_variable(Op),
        random_reg_enc(R, MaxY, A1),
        random_reg_enc(R, MaxY, A2)
    ;   Kind =:= 4
    ->  cir_op_unify_value(Op), random_reg_enc(R, MaxY, A1), A2 = 0
    ;   Kind =:= 5
    ->  cir_op_proceed(Op), A1 = 0, A2 = 0
    ;   Kind =:= 6
    ->  cir_op_put_constant(Op), A1 is 1 + random(max(1, MaxImm)),
        random_reg_enc(R, MaxY, A2)
    ;   Kind =:= 7
    ->  cir_op_put_value(Op),
        random_reg_enc(R, MaxY, A1),
        random_reg_enc(R, MaxY, A2)
    ;   Kind =:= 8
    ->  cir_op_call(Op), A1 is random(CL), A2 is random(R)
    ;   Kind =:= 9
    ->  cir_op_execute(Op), A1 is random(CL), A2 = 0
    ;   Kind =:= 10
    ->  cir_op_allocate(Op), A1 = 0, A2 = 0
    ;   cir_op_deallocate(Op), A1 = 0, A2 = 0
    ).

random_reg_enc(R, MaxY, Enc) :-
    cir_reg_x_base(XBase),
    cir_reg_y_base(YBase),
    Kind is random(3),
    (   Kind =:= 0
    ->  Enc is random(R)
    ;   Kind =:= 1
    ->  Enc is XBase + random(R)
    ;   Enc is YBase + random(max(1, MaxY))
    ).

random_heap_regs(State0, H, R, State) :-
    HT is random(H + 1),
    cir_get_table(State0, heap_tag, Tags0),
    cir_get_table(State0, heap_val, Vals0),
    random_fill_heap(0, H, HT, Tags0, Vals0, Tags, Vals),
    cir_set_table(State0, heap_tag, Tags, S1),
    cir_set_table(S1, heap_val, Vals, S2),
    cir_set_wire(S2, heap_top, HT, S3),
    SP is random(H + 1),
    cir_set_wire(S3, struct_ptr, SP, S4),
    cir_get_table(S4, reg_tag, RT0),
    cir_get_table(S4, reg_val, RV0),
    random_fill_regs(0, R, H, RT0, RV0, RT, RV),
    cir_set_table(S4, reg_tag, RT, S5),
    cir_set_table(S5, reg_val, RV, State).

random_fill_heap(I, H, _, T, V, T, V) :- I >= H, !.
random_fill_heap(I, H, HT, T0, V0, T, V) :-
    Kind is random(4),
    (   Kind =:= 0 -> Tag = 0, Val = I
    ;   Kind =:= 1 -> Tag = 0, (HT > 0 -> Val is random(HT) ; Val = I)
    ;   Kind =:= 2 -> Tag = 1, Val is random(20)
    ;   Tag = 2, Val is random(20)
    ),
    nth0(I, T0, _, TR), nth0(I, T1, Tag, TR),
    nth0(I, V0, _, VR), nth0(I, V1, Val, VR),
    I1 is I + 1,
    random_fill_heap(I1, H, HT, T1, V1, T, V).

random_fill_regs(I, R, _, T, V, T, V) :- I >= R, !.
random_fill_regs(I, R, H, T0, V0, T, V) :-
    Addr is random(H),
    nth0(I, T0, _, TR), nth0(I, T1, 0, TR),
    nth0(I, V0, _, VR), nth0(I, V1, Addr, VR),
    I1 is I + 1,
    random_fill_regs(I1, R, H, T1, V1, T, V).

random_env(State0, MaxEnv, MaxY, State) :-
    Top is random(MaxEnv + 1),
    (   Top =:= 0
    ->  E = MaxEnv
    ;   E is random(Top)
    ),
    CP is random(MaxEnv + 1),  % may be any saved cp; grid allows 0..CodeLen
    % Clamp CP into env_cp grid by reading CodeLen from decls.
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, code_op, CodeLen, _),
    CP1 is CP mod (CodeLen + 1),
    cir_set_wire(State0, env_top, Top, S1),
    cir_set_wire(S1, e, E, S2),
    cir_set_wire(S2, cp, CP1, S3),
    cir_get_table(S3, env_ce, CE0),
    cir_get_table(S3, env_cp, CP0),
    random_fill_env_meta(0, MaxEnv, MaxEnv, CodeLen, CE0, CP0, CE, CPs),
    cir_set_table(S3, env_ce, CE, S4),
    cir_set_table(S4, env_cp, CPs, S5),
    cir_get_table(S5, env_y_tag, YT0),
    cir_get_table(S5, env_y_val, YV0),
    EnvY is MaxEnv * MaxY,
    random_fill_y(0, EnvY, YT0, YV0, YT, YV),
    cir_set_table(S5, env_y_tag, YT, S6),
    cir_set_table(S6, env_y_val, YV, State).

random_fill_env_meta(I, N, _, _, CE, CP, CE, CP) :- I >= N, !.
random_fill_env_meta(I, N, MaxEnv, CodeLen, CE0, CP0, CE, CP) :-
    CEv is random(MaxEnv + 1),
    CPv is random(CodeLen + 1),
    nth0(I, CE0, _, CER), nth0(I, CE1, CEv, CER),
    nth0(I, CP0, _, CPR), nth0(I, CP1, CPv, CPR),
    I1 is I + 1,
    random_fill_env_meta(I1, N, MaxEnv, CodeLen, CE1, CP1, CE, CP).

random_fill_y(I, N, T, V, T, V) :- I >= N, !.
random_fill_y(I, N, T0, V0, T, V) :-
    Tag is random(2),
    Val is random(8),
    nth0(I, T0, _, TR), nth0(I, T1, Tag, TR),
    nth0(I, V0, _, VR), nth0(I, V1, Val, VR),
    I1 is I + 1,
    random_fill_y(I1, N, T1, V1, T, V).

:- end_tests(wam_circuit_control).
