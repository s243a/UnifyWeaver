:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump M2b (control flow) + M2c (compound / PDL) step-circuit eval cases
% as JSONL for NumPy / Handwired JS / JAX exact full-state parity.
%
% Same schema as tests/wam_circuit_numpy_step_parity_dump.pl via
% cir_export_step_case/6: name, mode=step, decls, state0, ops, max_steps,
% expected_trace, expected (+ expected_direct when halted on entry).
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_m2bc_parity_dump.pl
%
% Coverage:
%   M2b — call / execute / allocate / deallocate, nested env_top,
%         cp / e transitions, absorbing halt with control state
%   M2c — get/put_structure, get/put_list, unify_*/set_*, PDL ticks
%         with pdl_top > 0, compound program fixtures

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module('../src/unifyweaver/targets/wam_circuit_target').
:- use_module(library(lists)).
:- use_module(library(random)).

% ---------------------------------------------------------------------------
% Fixture predicates (module user)
% ---------------------------------------------------------------------------

:- dynamic user:wcc_color/1, user:wcc_alias/1,
           user:wcc_edge1/2, user:wcc_edge2/2, user:wcc_chain/2,
           user:wcc_both/2, user:wcc_leaf/1, user:wcc_mid/1,
           user:wcc_deep/2, user:wcc_deep2/1, user:wcc_mid2/1,
           user:wcc_inner/1, user:wcc_pick/2, user:wcc_use/2,
           user:wcc2_wrap/2, user:wcc2_first/2, user:wcc2_nest/1,
           user:wcc2_same/2, user:wcc2_ycall/1, user:wcc2_s/1,
           user:wcc2_inner_s/1, user:wcc2_box/2.

user:wcc_color(red).
user:wcc_alias(X) :- wcc_color(X).
user:wcc_edge1(a, b).
user:wcc_edge2(b, c).
user:wcc_chain(X, Z) :- wcc_edge1(X, Y), wcc_edge2(Y, Z).
user:wcc_both(X, Y) :- wcc_color(X), wcc_color(Y).
user:wcc_leaf(b).
user:wcc_mid(X) :- wcc_leaf(X).
user:wcc_deep(_X, Z) :- wcc_mid(Y), wcc_edge2(Y, Z).
user:wcc_deep2(Z) :- wcc_mid2(Y), wcc_use(Y, Z).
user:wcc_mid2(X) :- wcc_inner(Q), wcc_pick(Q, X).
user:wcc_inner(a).
user:wcc_pick(a, b).
user:wcc_use(b, c).

user:wcc2_wrap(X, f(X)).
user:wcc2_first([H|_], H).
user:wcc2_nest(g(f(a), [b, c])).
user:wcc2_same(X, X).
user:wcc2_inner_s(a).
user:wcc2_s(Y) :- wcc2_inner_s(Y).
user:wcc2_box(T, T).
user:wcc2_ycall(Z) :- wcc2_s(Y), wcc2_box(f(Y), Z).

:- dynamic cached_ctrl_ops/7.  % H-R-CodeLen-K-MaxEnv-MaxY-Ops
:- dynamic cached_cmp_ops/6.   % H-R-CodeLen-K-MaxPdl-Ops

main :-
    dump_all_fixtures(user_output),
    halt.

dump_all_fixtures(Stream) :-
    retractall(cached_ctrl_ops(_, _, _, _, _, _, _)),
    retractall(cached_cmp_ops(_, _, _, _, _, _)),
    forall(ctrl_deterministic_fixture(Name, Decls, State0, Ops, MaxSteps),
           (   cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
               cir_write_json_line(Stream, Case)
           )),
    forall(cmp_deterministic_fixture(Name, Decls, State0, Ops, MaxSteps),
           (   cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
               cir_write_json_line(Stream, Case)
           )),
    forall(program_fixture(Name, Decls, State0, Ops, MaxSteps),
           (   cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
               cir_write_json_line(Stream, Case)
           )),
    set_random(seed(7026)),
    forall(between(1, 24, I),
           (   random_ctrl_fixture(I, Name, Decls, State0, Ops, MaxSteps),
               cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
               cir_write_json_line(Stream, Case)
           )),
    set_random(seed(9102)),
    forall(between(1, 16, I),
           (   random_cmp_fixture(I, Name, Decls, State0, Ops, MaxSteps),
               cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
               cir_write_json_line(Stream, Case)
           )).

% =====================================================================
% Shared helpers
% =====================================================================

cir_list_replace([_|T], 0, V, [V|T]) :- !.
cir_list_replace([H|T], I, V, [H|T2]) :-
    I > 0, I1 is I - 1,
    cir_list_replace(T, I1, V, T2).

set_heap_cell(State0, Addr, Tag, Val, State) :-
    cir_get_table(State0, heap_tag, Tags0),
    cir_get_table(State0, heap_val, Vals0),
    cir_list_replace(Tags0, Addr, Tag, Tags),
    cir_list_replace(Vals0, Addr, Val, Vals),
    cir_set_table(State0, heap_tag, Tags, S1),
    cir_set_table(S1, heap_val, Vals, State).

set_unbound(State0, Addr, State) :-
    cir_tag_ref(REF),
    set_heap_cell(State0, Addr, REF, Addr, State).

set_con(State0, Addr, ConstId, State) :-
    cir_tag_con(CON),
    set_heap_cell(State0, Addr, CON, ConstId, State).

set_reg_ref(State0, Reg, Addr, State) :-
    cir_tag_ref(REF),
    cir_get_table(State0, reg_tag, Tags0),
    cir_get_table(State0, reg_val, Vals0),
    cir_list_replace(Tags0, Reg, REF, Tags),
    cir_list_replace(Vals0, Reg, Addr, Vals),
    cir_set_table(State0, reg_tag, Tags, S1),
    cir_set_table(S1, reg_val, Vals, State).

install_code_tables(State0, Op, A1, A2, State) :-
    cir_set_table(State0, code_op, Op, S1),
    cir_set_table(S1, code_a1, A1, S2),
    cir_set_table(S2, code_a2, A2, State).

cir_set_fail_flag(State0, State) :-
    cir_set_wire(State0, fail, 1, S1),
    State = S1.put(status, fail).

cir_set_incomplete_flag(State0, State) :-
    cir_set_wire(State0, incomplete, 1, S1),
    State = S1.put(status, incomplete).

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

mk_cmp_machine(H, R, CodeLen, MaxImm, MaxEnv, MaxY, MaxFunctors, MaxPdl, K,
               Decls, State) :-
    cir_step_decls(H, R, R, CodeLen, MaxImm, MaxEnv, MaxY, MaxFunctors, MaxPdl,
                   Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    State = S6.put(deref_k, K).

ctrl_ops_for(State0, Ops) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_decl_table(Decls, code_op, CodeLen, _),
    cir_decl_table(Decls, env_ce, MaxEnv, _),
    cir_decl_table(Decls, env_y_tag, EnvY, _),
    MaxY is max(1, EnvY // MaxEnv),
    (   get_dict(deref_k, State0, K0) -> K = K0 ; K = 8 ),
    (   cached_ctrl_ops(H, R, CodeLen, K, MaxEnv, MaxY, Compiled)
    ->  Ops = Compiled
    ;   Config0 = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
        cir_config_with_control(Config0, Config),
        cir_require_matching_deref_k(Config, State0),
        cir_lower_step(Config, CodeLen, Macros),
        cir_compile_ops(Decls, Macros, Compiled),
        assertz(cached_ctrl_ops(H, R, CodeLen, K, MaxEnv, MaxY, Compiled)),
        Ops = Compiled
    ).

cmp_ops_for(State0, Ops) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_decl_table(Decls, code_op, CodeLen, _),
    (   cir_decl_wire(Decls, pdl_top, _)
    ->  cir_decl_table(Decls, pdl_a1, MaxPdl, _)
    ;   MaxPdl = 0
    ),
    (   get_dict(deref_k, State0, K0) -> K = K0 ; K = 8 ),
    (   cached_cmp_ops(H, R, CodeLen, K, MaxPdl, Compiled)
    ->  Ops = Compiled
    ;   Config0 = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R,
                         compounds: 1},
        cir_config_with_control(Config0, Config),
        cir_require_matching_deref_k(Config, State0),
        cir_lower_step(Config, CodeLen, Macros),
        cir_compile_ops(Decls, Macros, Compiled),
        assertz(cached_cmp_ops(H, R, CodeLen, K, MaxPdl, Compiled)),
        Ops = Compiled
    ).

% =====================================================================
% M2b deterministic hand-built fixtures
% =====================================================================

%% allocate then proceed: env_top 0→1, e bound to new frame.
ctrl_deterministic_fixture(ctrl_allocate_then_proceed, Decls, State0, Ops, 4) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 2, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_allocate(OAL),
    cir_op_proceed(OPR),
    install_code_tables(S0, [OAL, OPR], [0, 0], [0, 0], State0),
    ctrl_ops_for(State0, Ops).

%% call: saves cp and jumps to A1.
ctrl_deterministic_fixture(ctrl_call_sets_cp_and_jumps, Decls, State0, Ops, 4) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 3, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_call(OCall),
    cir_op_proceed(OPR),
    % P=0 call → addr 1; slot 1/2 proceed.
    install_code_tables(S0, [OCall, OPR, OPR], [1, 0, 0], [0, 0, 0], State0),
    ctrl_ops_for(State0, Ops).

%% execute: tail jump, no cp save.
ctrl_deterministic_fixture(ctrl_execute_tail_jump, Decls, State0, Ops, 4) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 3, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_execute(OEx),
    cir_op_proceed(OPR),
    install_code_tables(S0, [OEx, OPR, OPR], [1, 0, 0], [0, 0, 0], State0),
    ctrl_ops_for(State0, Ops).

%% allocate + deallocate restores cp/e and trims env_top.
ctrl_deterministic_fixture(ctrl_deallocate_restores_cp_e, Decls, State0, Ops, 6) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 3, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_allocate(OAL),
    cir_op_deallocate(ODL),
    cir_op_proceed(OPR),
    install_code_tables(S0, [OAL, ODL, OPR], [0, 0, 0], [0, 0, 0], State0),
    ctrl_ops_for(State0, Ops).

%% nested allocate: env_top 0→1→2.
ctrl_deterministic_fixture(ctrl_nested_env_allocate_allocate, Decls, State0, Ops, 6) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 3, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_allocate(OAL),
    cir_op_proceed(OPR),
    install_code_tables(S0, [OAL, OAL, OPR], [0, 0, 0], [0, 0, 0], State0),
    ctrl_ops_for(State0, Ops).

%% absorbing halt done with control wires present.
ctrl_deterministic_fixture(ctrl_absorbing_halt_done_with_env, Decls, State0, Ops, 1) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 2, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_allocate(OAL),
    cir_op_proceed(OPR),
    install_code_tables(S0, [OAL, OPR], [0, 0], [0, 0], S1),
    cir_set_wire(S1, done, 1, S2),
    State0 = S2.put(status, ok),
    ctrl_ops_for(State0, Ops).

%% inactive deallocate with null E while proceed is active.
ctrl_deterministic_fixture(ctrl_inactive_deallocate_null_e, Decls, State0, Ops, 2) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 2, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_proceed(OPR),
    cir_op_deallocate(ODL),
    install_code_tables(S0, [OPR, ODL], [0, 0], [0, 0], S1),
    cir_set_wire(S1, e, MaxEnv, S2),
    cir_set_wire(S2, env_top, 0, State0),
    ctrl_ops_for(State0, Ops).

%% allocate while inactive deallocate branch has bad E.
ctrl_deterministic_fixture(ctrl_inactive_deallocate_when_allocate_runs, Decls, State0, Ops, 2) :-
    MaxEnv = 4, MaxY = 2, H = 8, R = 4, CodeLen = 2, K = 4,
    mk_ctrl_machine(H, R, CodeLen, 20, MaxEnv, MaxY, K, Decls, S0),
    cir_op_allocate(OAL),
    cir_op_deallocate(ODL),
    install_code_tables(S0, [OAL, ODL], [0, 0], [0, 0], S1),
    cir_set_wire(S1, e, MaxEnv, S2),
    cir_set_wire(S2, env_top, 0, State0),
    ctrl_ops_for(State0, Ops).

% =====================================================================
% M2c deterministic hand-built fixtures
% =====================================================================

install_functor_arity(State0, Functors, State) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, functor_arity, MF, _),
    length(FA0, MF),
    maplist(=(0), FA0),
    foldl(install_fun_arity_slot, Functors, FA0, FA),
    cir_set_table(State0, functor_arity, FA, State).

install_fun_arity_slot(Id-Arity, FA0, FA) :-
    Idx is Id - 1,
    (   Idx >= 0
    ->  cir_list_replace(FA0, Idx, Arity, FA)
    ;   FA = FA0
    ).

%% get_structure in read mode + unify_constant.
cmp_deterministic_fixture(cmp_get_structure_read_then_unify_const, Decls, State0, Ops, 4) :-
    H = 8, R = 4, CodeLen = 3, MaxPdl = 4, K = 4,
    mk_cmp_machine(H, R, CodeLen, 20, 4, 2, 8, MaxPdl, K, Decls, S0),
    cir_op_get_structure(OGS),
    cir_op_unify_constant(OUC),
    cir_op_proceed(OPR),
    % Functor id 1 arity 1; get_structure A1=1 (functor), A2=0 (A0).
    install_code_tables(S0, [OGS, OUC, OPR], [1, 5, 0], [0, 0, 0], S1),
    install_functor_arity(S1, [1-1], S2),
    cir_tag_str(STR), cir_tag_fun(FUN), cir_tag_con(CON),
    % heap: [0]=STR→1, [1]=FUN id1, [2]=CON 5
    set_heap_cell(S2, 0, STR, 1, S3),
    set_heap_cell(S3, 1, FUN, 1, S4),
    set_heap_cell(S4, 2, CON, 5, S5),
    cir_set_wire(S5, heap_top, 3, S6),
    set_reg_ref(S6, 0, 0, State0),
    cmp_ops_for(State0, Ops).

%% put_structure + set_variable + set_constant in write mode.
cmp_deterministic_fixture(cmp_put_structure_set_variable_set_constant, Decls, State0, Ops, 6) :-
    H = 8, R = 4, CodeLen = 4, MaxPdl = 4, K = 4,
    mk_cmp_machine(H, R, CodeLen, 20, 4, 2, 8, MaxPdl, K, Decls, S0),
    cir_op_put_structure(OPS),
    cir_op_set_variable(OSV),
    cir_op_set_constant(OSC),
    cir_op_proceed(OPR),
    cir_reg_x_base(XB),
    X0 is XB + 0,
    install_code_tables(S0, [OPS, OSV, OSC, OPR],
                        [1, X0, 7, 0], [0, 0, 0, 0], S1),
    install_functor_arity(S1, [1-2], S2),
    cir_set_wire(S2, heap_top, 0, S3),
    cir_set_wire(S3, mode_read, 0, State0),  % write mode for put_*
    cmp_ops_for(State0, Ops).

%% get_list + unify_variable + unify_constant.
cmp_deterministic_fixture(cmp_get_list_unify_pair, Decls, State0, Ops, 6) :-
    H = 8, R = 4, CodeLen = 4, MaxPdl = 4, K = 4,
    mk_cmp_machine(H, R, CodeLen, 20, 4, 2, 8, MaxPdl, K, Decls, S0),
    cir_op_get_list(OGL),
    cir_op_unify_variable(OUV),
    cir_op_unify_constant(OUC),
    cir_op_proceed(OPR),
    cir_reg_x_base(XB),
    X0 is XB + 0,
    install_code_tables(S0, [OGL, OUV, OUC, OPR],
                        [0, X0, 3, 0], [0, 0, 0, 0], S1),
    install_functor_arity(S1, [], S2),
    cir_tag_lis(LIS), cir_tag_con(CON), cir_tag_ref(REF),
    % [0]=LIS → head at 1, tail at 2; head unbound REF, tail CON 3
    set_heap_cell(S2, 0, LIS, 1, S3),
    set_heap_cell(S3, 1, REF, 1, S4),
    set_heap_cell(S4, 2, CON, 3, S5),
    cir_set_wire(S5, heap_top, 3, S6),
    set_reg_ref(S6, 0, 0, State0),
    cmp_ops_for(State0, Ops).

%% put_list + set_value + set_constant.
cmp_deterministic_fixture(cmp_put_list_set_value_set_constant, Decls, State0, Ops, 6) :-
    H = 8, R = 4, CodeLen = 4, MaxPdl = 4, K = 4,
    mk_cmp_machine(H, R, CodeLen, 20, 4, 2, 8, MaxPdl, K, Decls, S0),
    cir_op_put_list(OPL),
    cir_op_set_value(OSVal),
    cir_op_set_constant(OSC),
    cir_op_proceed(OPR),
    cir_reg_x_base(XB),
    X0 is XB + 0,
    install_code_tables(S0, [OPL, OSVal, OSC, OPR],
                        [X0, X0, 5, 0], [0, 0, 0, 0], S1),
    % Seed X0 as unbound cell 0 so set_value has something to copy.
    set_unbound(S1, 0, S2),
    cir_get_table(S2, xreg_tag, XT0),
    cir_get_table(S2, xreg_val, XV0),
    cir_tag_ref(REF),
    cir_list_replace(XT0, 0, REF, XT1),
    cir_list_replace(XV0, 0, 0, XV1),
    cir_set_table(S2, xreg_tag, XT1, S3),
    cir_set_table(S3, xreg_val, XV1, S4),
    cir_set_wire(S4, heap_top, 1, S5),
    cir_set_wire(S5, mode_read, 0, State0),
    cmp_ops_for(State0, Ops).

%% PDL tick: pdl_top>0 drains one unify without advancing P.
cmp_deterministic_fixture(cmp_pdl_tick_pdl_top_gt_0, Decls, State0, Ops, 2) :-
    H = 8, R = 4, CodeLen = 2, MaxPdl = 4, K = 4,
    mk_cmp_machine(H, R, CodeLen, 20, 4, 2, 8, MaxPdl, K, Decls, S0),
    cir_op_proceed(OPR),
    install_code_tables(S0, [OPR, OPR], [0, 0], [0, 0], S1),
    % Two unbound cells; push PDL entry unifying them.
    set_unbound(S1, 0, S2),
    set_unbound(S2, 1, S3),
    cir_set_wire(S3, heap_top, 2, S4),
    cir_get_table(S4, pdl_a1, A1s0),
    cir_get_table(S4, pdl_a2, A2s0),
    cir_get_table(S4, pdl_rem, Rems0),
    cir_list_replace(A1s0, 0, 0, A1s),
    cir_list_replace(A2s0, 0, 1, A2s),
    cir_list_replace(Rems0, 0, 1, Rems),
    cir_set_table(S4, pdl_a1, A1s, S5),
    cir_set_table(S5, pdl_a2, A2s, S6),
    cir_set_table(S6, pdl_rem, Rems, S7),
    cir_set_wire(S7, pdl_top, 1, State0),
    cmp_ops_for(State0, Ops).

%% unify_value after get_structure (structure-arg unify).
cmp_deterministic_fixture(cmp_unify_value_after_get_structure, Decls, State0, Ops, 6) :-
    H = 8, R = 4, CodeLen = 4, MaxPdl = 4, K = 4,
    mk_cmp_machine(H, R, CodeLen, 20, 4, 2, 8, MaxPdl, K, Decls, S0),
    cir_op_get_structure(OGS),
    cir_op_unify_variable(OUVar),
    cir_op_unify_value(OUVal),
    cir_op_proceed(OPR),
    cir_reg_x_base(XB),
    X0 is XB + 0,
    install_code_tables(S0, [OGS, OUVar, OUVal, OPR],
                        [1, X0, X0, 0], [0, 0, 0, 0], S1),
    install_functor_arity(S1, [1-2], S2),
    cir_tag_str(STR), cir_tag_fun(FUN), cir_tag_con(CON),
    set_heap_cell(S2, 0, STR, 1, S3),
    set_heap_cell(S3, 1, FUN, 1, S4),
    set_heap_cell(S4, 2, CON, 5, S5),
    set_heap_cell(S5, 3, CON, 5, S6),
    cir_set_wire(S6, heap_top, 4, S7),
    set_reg_ref(S7, 0, 0, State0),
    cmp_ops_for(State0, Ops).

% =====================================================================
% Program / e2e fixtures (compile_predicate_to_circuit + query state)
% =====================================================================

ctrl_opts(Opts) :-
    Opts = [heap_size(32), deref_k(4), max_env(8), max_pdl(4), max_steps(64)].

cmp_opts(Opts) :-
    Opts = [heap_size(32), deref_k(4), max_env(8), max_pdl(4),
            max_functors(16), max_steps(96)].

program_fixture(Name, Decls, State0, Ops, MaxSteps) :-
    member(Spec, [
        ctrl-wcc_alias/1-[red],
        ctrl-wcc_chain/2-[a, c],
        ctrl-wcc_deep2/1-[_],
        ctrl-wcc_both/2-[red, red],
        cmp-wcc2_wrap/2-[a, _],
        cmp-wcc2_first/2-[[a, b], _],
        cmp-wcc2_nest/1-[g(f(a), [b, c])],
        cmp-wcc2_same/2-[f(a), f(a)],
        cmp-wcc2_ycall/1-[_]
    ]),
    Spec = Kind-PI-Args,
    (   Kind == ctrl -> ctrl_opts(Opts) ; cmp_opts(Opts) ),
    compile_predicate_to_circuit(PI, Opts, Circuit),
    Decls = Circuit.decls,
    Ops = Circuit.compiled_ops,
    MaxSteps = Circuit.max_steps,
    circuit_query_state(Circuit, Args, State0),
    PI = Name0/_,
    format(atom(Name), 'm2bc_prog_~w', [Name0]).

%% Mirror wam_circuit_run's step-mode query setup (supports compounds).
circuit_query_state(Circuit, Args, State) :-
    Decls = Circuit.decls,
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    copy_term(Args, Args1),
    wam_circuit_target:circuit_functors(Circuit, Functors0),
    wam_circuit_target:load_args(Args1, 0, 0, [], Circuit.constants, _Consts,
                                 Functors0, Functors, Circuit.config.heap_size,
                                 S1, S2, _Cells),
    K = Circuit.config.deref_k,
    S2k = S2.put(deref_k, K),
    wam_circuit_target:install_code(Circuit, Functors, S2k, State).

% =====================================================================
% Seeded random M2b control fixtures
% =====================================================================

random_ctrl_fixture(I, Name, Decls, State0, Ops, MaxSteps) :-
    (   random(2) =:= 0 -> K = 4 ; K = 8 ),
    R is 2 + random(3),
    CodeLen is 2 + random(4),
    MaxEnv is 2 + random(3),
    MaxY is 1 + random(3),
    cir_reg_x_base(XBase),
    cir_reg_y_base(YBase),
    MaxImm is max(32, max(XBase + R, YBase + MaxY)),
    H is 4 + random(4),
    mk_ctrl_machine(H, R, CodeLen, MaxImm, MaxEnv, MaxY, K, Decls, S0),
    random_ctrl_code(CodeLen, R, MaxY, MaxImm, CodeLen, Op, A1, A2),
    install_code_tables(S0, Op, A1, A2, S1),
    random_heap_regs(S1, H, R, S2),
    random_env(S2, MaxEnv, MaxY, S3),
    HaltKind is random(4),
    (   HaltKind =:= 0
    ->  cir_set_fail_flag(S3, S4)
    ;   HaltKind =:= 1
    ->  cir_set_incomplete_flag(S3, S4)
    ;   HaltKind =:= 2
    ->  cir_set_wire(S3, done, 1, T0),
        ( random(2) =:= 0 -> PDone = CodeLen ; PDone = 0 ),
        cir_set_wire(T0, p, PDone, S4b),
        S4 = S4b.put(status, ok)
    ;   PLive is random(CodeLen + 1),
        cir_set_wire(S3, p, PLive, S4)
    ),
    State0 = S4,
    MaxSteps is CodeLen + 1,
    ctrl_ops_for(State0, Ops),
    format(atom(Name), 'm2b_random_~d', [I]).

random_ctrl_code(CodeLen, R, MaxY, MaxImm, CL, Op, A1, A2) :-
    length(Op0, CodeLen),
    length(A10, CodeLen),
    length(A20, CodeLen),
    maplist(random_ctrl_instr(R, MaxY, MaxImm, CL), Op0, A10, A20),
    (   random(3) =:= 0
    ->  cir_op_proceed(OPR),
        Last is CodeLen - 1,
        cir_list_replace(Op0, Last, OPR, Op),
        cir_list_replace(A10, Last, 0, A1),
        cir_list_replace(A20, Last, 0, A2)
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
    cir_list_replace(T0, I, Tag, T1),
    cir_list_replace(V0, I, Val, V1),
    I1 is I + 1,
    random_fill_heap(I1, H, HT, T1, V1, T, V).

random_fill_regs(I, R, _, T, V, T, V) :- I >= R, !.
random_fill_regs(I, R, H, T0, V0, T, V) :-
    Addr is random(H),
    cir_list_replace(T0, I, 0, T1),
    cir_list_replace(V0, I, Addr, V1),
    I1 is I + 1,
    random_fill_regs(I1, R, H, T1, V1, T, V).

random_env(State0, MaxEnv, MaxY, State) :-
    Top is random(MaxEnv + 1),
    (   Top =:= 0
    ->  E = MaxEnv
    ;   E is random(Top)
    ),
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, code_op, CodeLen, _),
    CP is random(CodeLen + 1),
    cir_set_wire(State0, env_top, Top, S1),
    cir_set_wire(S1, e, E, S2),
    cir_set_wire(S2, cp, CP, S3),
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
    cir_list_replace(CE0, I, CEv, CE1),
    cir_list_replace(CP0, I, CPv, CP1),
    I1 is I + 1,
    random_fill_env_meta(I1, N, MaxEnv, CodeLen, CE1, CP1, CE, CP).

random_fill_y(I, N, T, V, T, V) :- I >= N, !.
random_fill_y(I, N, T0, V0, T, V) :-
    Tag is random(2),
    Val is random(8),
    cir_list_replace(T0, I, Tag, T1),
    cir_list_replace(V0, I, Val, V1),
    I1 is I + 1,
    random_fill_y(I1, N, T1, V1, T, V).

% =====================================================================
% Seeded random M2c compound / PDL fixtures
% =====================================================================

random_cmp_fixture(I, Name, Decls, State0, Ops, MaxSteps) :-
    (   random(2) =:= 0 -> K = 4 ; K = 8 ),
    H is 8 + random(4),
    R is 2 + random(2),
    CodeLen is 2 + random(3),
    MaxImm = 32,
    MaxPdl = 8,
    mk_cmp_machine(H, R, CodeLen, MaxImm, 4, 2, 8, MaxPdl, K, Decls, S0),
    random_fill_compound_heap(S0, H, ForcePdl, S1),
    random_code_compound(CodeLen, R, Op, A1, A2),
    install_code_tables(S1, Op, A1, A2, S2),
    cir_decl_table(Decls, functor_arity, MF, _),
    length(FA, MF), maplist(=(1), FA),
    cir_set_table(S2, functor_arity, FA, S3),
    Halt is random(5),
    (   Halt =:= 0
    ->  cir_set_fail_flag(S3, S4)
    ;   Halt =:= 1
    ->  cir_set_incomplete_flag(S3, S4)
    ;   Halt =:= 2
    ->  cir_set_wire(S3, done, 1, T0),
        S4 = T0.put(status, ok)
    ;   S4 = S3
    ),
    P is random(CodeLen),
    cir_set_wire(S4, p, P, State0),
    MaxSteps is CodeLen + 1,
    cmp_ops_for(State0, Ops),
    format(atom(Name), 'm2c_random_~d_pdl~w', [I, ForcePdl]).

%% Bias: at least ~1/3 force pdl_top>0 (ForcePdl=1).
random_fill_compound_heap(S0, H, ForcePdl, S) :-
    HT is 1 + random(H),
    cir_get_table(S0, heap_tag, T0),
    cir_get_table(S0, heap_val, V0),
    fill_heap(0, H, HT, T0, V0, T, V),
    cir_set_table(S0, heap_tag, T, S1),
    cir_set_table(S1, heap_val, V, S2),
    cir_set_wire(S2, heap_top, HT, S3),
    SP is random(HT),
    cir_set_wire(S3, struct_ptr, SP, S4),
    (   (random(3) =:= 0 ; HT >= 2, random(2) =:= 0), HT >= 2
    ->  ForcePdl = 1,
        cir_get_table(S4, pdl_a1, A1s0),
        cir_get_table(S4, pdl_a2, A2s0),
        cir_get_table(S4, pdl_rem, Rems0),
        cir_list_replace(A1s0, 0, 0, A1s),
        cir_list_replace(A2s0, 0, 1, A2s),
        cir_list_replace(Rems0, 0, 1, Rems),
        cir_set_table(S4, pdl_a1, A1s, S5),
        cir_set_table(S5, pdl_a2, A2s, S6),
        cir_set_table(S6, pdl_rem, Rems, S7),
        cir_set_wire(S7, pdl_top, 1, S)
    ;   ForcePdl = 0,
        S = S4
    ).

fill_heap(I, H, _, T, V, T, V) :- I >= H, !.
fill_heap(I, H, HT, T0, V0, T, V) :-
    Kind is random(6),
    (   Kind =:= 0 -> Tag = 0, Val = I
    ;   Kind =:= 1 -> Tag = 0, Val is random(max(1, HT))
    ;   Kind =:= 2 -> Tag = 1, Val is 1 + random(5)
    ;   Kind =:= 3 -> Tag = 2, Val is random(max(1, HT))
    ;   Kind =:= 4 -> Tag = 3, Val is random(max(1, HT))
    ;   Tag = 4, Val is 1 + random(3)
    ),
    cir_list_replace(T0, I, Tag, T1),
    cir_list_replace(V0, I, Val, V1),
    I1 is I + 1,
    fill_heap(I1, H, HT, T1, V1, T, V).

random_code_compound(CodeLen, R, Op, A1, A2) :-
    length(Op, CodeLen), length(A1, CodeLen), length(A2, CodeLen),
    maplist(random_one_instr(R), Op, A1, A2).

random_one_instr(R, Op, A1, A2) :-
    cir_reg_x_base(XB),
    Kind is random(12),
    (   Kind =:= 0 -> cir_op_get_constant(Op), A1 is 1+random(5), A2 is random(R)
    ;   Kind =:= 1 -> cir_op_proceed(Op), A1=0, A2=0
    ;   Kind =:= 2 -> cir_op_unify_value(Op), A1 is random(R), A2=0
    ;   Kind =:= 3 -> cir_op_get_structure(Op), A1 is 1+random(3), A2 is random(R)
    ;   Kind =:= 4 -> cir_op_get_list(Op), A1 is random(R), A2=0
    ;   Kind =:= 5 -> cir_op_put_structure(Op), A1 is 1+random(3),
                      (random(2)=:=0 -> A2 is XB+random(R) ; A2 is random(R))
    ;   Kind =:= 6 -> cir_op_put_list(Op),
                      (random(2)=:=0 -> A1 is XB+random(R) ; A1 is random(R)), A2=0
    ;   Kind =:= 7 -> cir_op_unify_variable(Op), A1 is XB+random(R), A2=0
    ;   Kind =:= 8 -> cir_op_set_variable(Op), A1 is XB+random(R), A2=0
    ;   Kind =:= 9 -> cir_op_set_constant(Op), A1 is 1+random(5), A2=0
    ;   Kind =:= 10 -> cir_op_unify_constant(Op), A1 is 1+random(5), A2=0
    ;   cir_op_set_value(Op), A1 is XB+random(R), A2=0
    ).
