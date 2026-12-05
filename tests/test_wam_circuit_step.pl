:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Milestone 2a tests: WAM Circuit IR step circuit (fetch at P, Active-gated
% opcode branches, get_variable/get_value, aliasing read-back, parity with
% the reference WAM and with SWI-Prolog).
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_step.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_target').
:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(random)).

% Fixture predicates (module user).
:- dynamic user:wcs_same/2, user:wcs_color/1, user:wcs_pair/2,
           user:wcs_same_value/2, user:wcs_num/1,
           user:wcs_qatom/1, user:wcs_qstr/1, user:wcs_nilatom/1,
           user:wcs_nil/1, user:wcs_upper/1, user:wcs_numatom/1.
user:wcs_same(X, X).
user:wcs_color(red).
user:wcs_pair(a, b).
user:wcs_same_value(a, a).
user:wcs_num(42).
user:wcs_qatom('"hi"').
user:wcs_qstr("hi").
user:wcs_nilatom('[]').
user:wcs_nil([]).
user:wcs_upper('A').
user:wcs_numatom('42').

:- begin_tests(wam_circuit_step).

% =====================================================================
% Helpers
% =====================================================================

mk_step_machine(H, R, CodeLen, MaxImm, Decls, State) :-
    cir_step_decls(H, R, CodeLen, MaxImm, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, State).

install_code_tables(State0, Op, A1, A2, State) :-
    cir_set_table(State0, code_op, Op, S1),
    cir_set_table(S1, code_a1, A1, S2),
    cir_set_table(S2, code_a2, A2, State).

set_heap_cell(State0, Addr, Tag, Val, State) :-
    cir_get_table(State0, heap_tag, Tags0),
    cir_get_table(State0, heap_val, Vals0),
    cir_list_replace(Tags0, Addr, Tag, Tags),
    cir_list_replace(Vals0, Addr, Val, Vals),
    cir_set_table(State0, heap_tag, Tags, S1),
    cir_set_table(S1, heap_val, Vals, State).

cir_list_replace([_|T], 0, V, [V|T]) :- !.
cir_list_replace([H|T], I, V, [H|T2]) :-
    I > 0, I1 is I - 1,
    cir_list_replace(T, I1, V, T2).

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

snapshot_step(State, snap{
    heap_tag: HT, heap_val: HV, reg_tag: RT, reg_val: RV,
    code_op: CO, code_a1: CA1, code_a2: CA2,
    fail: F, incomplete: I, heap_top: Top, struct_ptr: S,
    mode_read: M, p: P, done: D, status: St
}) :-
    cir_get_table(State, heap_tag, HT),
    cir_get_table(State, heap_val, HV),
    cir_get_table(State, reg_tag, RT),
    cir_get_table(State, reg_val, RV),
    cir_get_table(State, code_op, CO),
    cir_get_table(State, code_a1, CA1),
    cir_get_table(State, code_a2, CA2),
    cir_get_wire(State, fail, F),
    cir_get_wire(State, incomplete, I),
    cir_get_wire(State, heap_top, Top),
    cir_get_wire(State, struct_ptr, S),
    cir_get_wire(State, mode_read, M),
    cir_get_wire(State, p, P),
    cir_get_wire(State, done, D),
    cir_get_status(State, St).

states_step_equal(A, B) :-
    snapshot_step(A, Snap),
    snapshot_step(B, Snap).

assert_unchanged(Snap, State) :-
    snapshot_step(State, Snap2),
    assertion(Snap == Snap2).

cir_set_fail_flag(State0, State) :-
    cir_set_wire(State0, fail, 1, S1),
    State = S1.put(status, fail).

cir_set_incomplete_flag(State0, State) :-
    cir_set_wire(State0, incomplete, 1, S1),
    State = S1.put(status, incomplete).

:- dynamic cached_step_ops/4. % H-R-CodeLen - CompiledOps

direct_eval_step(State0, State) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_decl_table(Decls, code_op, CodeLen, _),
    (   cached_step_ops(H, R, CodeLen, Compiled)
    ->  true
    ;   Config = config{decls: Decls, deref_k: 4, heap_size: H, reg_size: R},
        cir_lower_step(Config, CodeLen, Ops),
        cir_compile_ops(Decls, Ops, Compiled),
        assertz(cached_step_ops(H, R, CodeLen, Compiled))
    ),
    cir_eval_compiled(Decls, Compiled, State0, State).

% =====================================================================
% same(X, X) via the target
% =====================================================================

step_opts([heap_size(8), deref_k(4)]).

test(same_aa_ok) :-
    step_opts(Opts),
    compile_predicate_to_circuit(wcs_same/2, Opts, C),
    wam_circuit_run(C, [a, a], ok, [a, a]).

test(same_ab_fail) :-
    step_opts(Opts),
    compile_predicate_to_circuit(wcs_same/2, Opts, C),
    wam_circuit_run(C, [a, b], fail, _).

test(same_Xa_binds) :-
    step_opts(Opts),
    compile_predicate_to_circuit(wcs_same/2, Opts, C),
    wam_circuit_run(C, [_, a], ok, [A, a]),
    assertion(A == a).

test(same_aX_binds) :-
    step_opts(Opts),
    compile_predicate_to_circuit(wcs_same/2, Opts, C),
    wam_circuit_run(C, [a, _], ok, [a, A]),
    assertion(A == a).

test(same_XY_aliases) :-
    step_opts(Opts),
    compile_predicate_to_circuit(wcs_same/2, Opts, C),
    wam_circuit_run(C, [_, _], ok, [A, B]),
    assertion(A == B),
    assertion(var(A)).

test(same_XX_ok) :-
    step_opts(Opts),
    compile_predicate_to_circuit(wcs_same/2, Opts, C),
    wam_circuit_run(C, [X, X], ok, [A, B]),
    assertion(A == B),
    assertion(var(A)).

% =====================================================================
% Parity with SWI-Prolog (same/2 + M1 fixtures)
% =====================================================================

test(parity_with_prolog_step) :-
    Pool = [a, b, red, blue, 42, '42', '"hi"', "hi", '[]', [], 'A', v1, v2],
    forall(member(PI, [wcs_same/2, wcs_color/1, wcs_pair/2, wcs_num/1,
                       wcs_same_value/2, wcs_qatom/1, wcs_qstr/1,
                       wcs_nilatom/1, wcs_nil/1, wcs_upper/1, wcs_numatom/1]),
           parity_for(PI, Pool)).

parity_for(Name/Arity, Pool) :-
    step_opts(Opts),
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
        % Aliasing: shared unbound cells → same Prolog variable.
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
% Step mode vs M1 straight-line answers on every M1 fixture
% =====================================================================

test(step_matches_straight_line_m1_fixtures) :-
    forall(member(PI, [wcs_color/1, wcs_pair/2, wcs_num/1, wcs_same_value/2,
                       wcs_qatom/1, wcs_qstr/1, wcs_nilatom/1, wcs_nil/1,
                       wcs_upper/1, wcs_numatom/1]),
           modes_agree(PI)).

modes_agree(Name/Arity) :-
    step_opts(Base),
    compile_predicate_to_circuit(Name/Arity, [circuit_mode(step)|Base], CStep),
    compile_predicate_to_circuit(Name/Arity, [circuit_mode(straight_line)|Base], CLine),
    Pool = [a, b, red, blue, 42, '42', '"hi"', "hi", '[]', [], 'A', v1, v2],
    forall(arg_pattern(Arity, Pool, Args),
           ( wam_circuit_run(CStep, Args, St1, Ans1),
             wam_circuit_run(CLine, Args, St2, Ans2),
             assertion(St1 == St2),
             assertion(Ans1 =@= Ans2) )).

% =====================================================================
% Absorbing halt via direct cir_eval (bypass runner short-circuit)
% =====================================================================

seed_get_constant_prog(H, R, State) :-
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    MaxImm = 20,
    mk_step_machine(H, R, 2, MaxImm, _Decls, S0),
    install_code_tables(S0, [OGC, OPR], [5, 0], [0, 0], S1),
    set_unbound(S1, 0, S2),
    cir_set_wire(S2, heap_top, 1, S3),
    set_reg_ref(S3, 0, 0, State).

test(absorbing_halt_fail_no_state_change) :-
    seed_get_constant_prog(8, 4, S0),
    cir_set_fail_flag(S0, S1),
    snapshot_step(S1, Snap),
    direct_eval_step(S1, CirS),
    ref_wam_step(S1, RefS, _),
    assertion(states_step_equal(CirS, RefS)),
    assert_unchanged(Snap, CirS).

test(absorbing_halt_incomplete_no_state_change) :-
    seed_get_constant_prog(8, 4, S0),
    cir_set_incomplete_flag(S0, S1),
    snapshot_step(S1, Snap),
    direct_eval_step(S1, CirS),
    ref_wam_step(S1, RefS, _),
    assertion(states_step_equal(CirS, RefS)),
    assert_unchanged(Snap, CirS).

test(absorbing_halt_done_no_state_change) :-
    seed_get_constant_prog(8, 4, S0),
    cir_set_wire(S0, done, 1, S1),
    S2 = S1.put(status, ok),
    snapshot_step(S2, Snap),
    direct_eval_step(S2, CirS),
    ref_wam_step(S2, RefS, _),
    assertion(states_step_equal(CirS, RefS)),
    assert_unchanged(Snap, CirS).

% =====================================================================
% Inactive-branch isolation
%
% index_read raises incomplete on OOR by itself. Inactive branches must
% mask every read address with select(Active, Idx, 0) so a foreign
% operand (e.g. ConstId used as a register index, or struct_ptr = H)
% never trips incomplete.
% =====================================================================

test(inactive_get_variable_masks_const_id_as_reg) :-
    % code: get_constant(ConstId=99, A1=0), proceed
    % R=4 so 99 is OOR as a register index. Inactive get_variable would
    % read reg[99] unless masked.
    H = 8, R = 4, ConstId = 99,
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    mk_step_machine(H, R, 2, ConstId, _D, S0),
    install_code_tables(S0, [OGC, OPR], [ConstId, 0], [0, 0], S1),
    set_unbound(S1, 0, S2),
    cir_set_wire(S2, heap_top, 1, S3),
    set_reg_ref(S3, 0, 0, S4),
    direct_eval_step(S4, CirS),
    ref_wam_step(S4, RefS, RefSt),
    assertion(states_step_equal(CirS, RefS)),
    cir_get_status(CirS, St),
    assertion(St == ok),
    assertion(RefSt == ok),
    assertion(St \== incomplete),
    % Bound the unbound cell to ConstId.
    cir_get_table(CirS, heap_tag, [1|_]),
    cir_get_table(CirS, heap_val, [ConstId|_]).

test(inactive_unify_value_masks_struct_ptr_at_h) :-
    % code: proceed only. struct_ptr = H (OOR for heap reads).
    % Inactive unify_value must not deref struct_ptr=H.
    H = 8, R = 4,
    cir_op_proceed(OPR),
    mk_step_machine(H, R, 1, 0, _D, S0),
    install_code_tables(S0, [OPR], [0], [0], S1),
    cir_set_wire(S1, heap_top, 0, S2),
    cir_set_wire(S2, struct_ptr, H, S3),
    set_reg_ref(S3, 0, 0, S4),
    direct_eval_step(S4, CirS),
    ref_wam_step(S4, RefS, RefSt),
    assertion(states_step_equal(CirS, RefS)),
    cir_get_status(CirS, St),
    assertion(St == ok),
    assertion(RefSt == ok),
    cir_get_wire(CirS, done, 1),
    cir_get_wire(CirS, incomplete, 0),
    cir_get_wire(CirS, struct_ptr, H).

test(inactive_get_constant_masks_when_get_variable_runs) :-
    % code: get_variable(X1,A1), proceed — operands are registers.
    % Put a large immediate only in an unused sense: ensure a concurrent
    % get_constant branch seeing A1 as ConstId cannot OOR-read heap via
    % a bogus path. Here A1=0, Xn=1 are in range; isolation is that
    % status stays ok and matches ref.
    H = 8, R = 4,
    cir_op_get_variable(OGV),
    cir_op_proceed(OPR),
    mk_step_machine(H, R, 2, 20, _D, S0),
    install_code_tables(S0, [OGV, OPR], [1, 0], [0, 0], S1),
    set_unbound(S1, 0, S2),
    cir_set_wire(S2, heap_top, 1, S3),
    set_reg_ref(S3, 0, 0, S4),
    % Leave X1 (reg 1) at 0; get_variable copies A1→X1.
    direct_eval_step(S4, CirS),
    ref_wam_step(S4, RefS, _),
    assertion(states_step_equal(CirS, RefS)),
    cir_get_status(CirS, ok),
    cir_get_wire(CirS, incomplete, 0).

% =====================================================================
% Randomized full-state step parity (circuit vs reference WAM)
% =====================================================================

test(randomized_step_parity, [true(NTrials =:= 120)]) :-
    retractall(cached_step_ops(_, _, _, _)),
    set_random(seed(7026)),
    NTrials = 120,
    forall(between(1, NTrials, _), random_step_trial).

random_step_trial :-
    H is 4 + random(4),
    R is 2 + random(3),
    CodeLen is 1 + random(4),
    MaxImm is max(20, R),
    mk_step_machine(H, R, CodeLen, MaxImm, _D, S0),
    random_code(CodeLen, R, MaxImm, Op, A1, A2),
    install_code_tables(S0, Op, A1, A2, S1),
    random_heap_regs(S1, H, R, S2),
    HaltKind is random(4),
    (   HaltKind =:= 0 -> cir_set_fail_flag(S2, S3)
    ;   HaltKind =:= 1 -> cir_set_incomplete_flag(S2, S3)
    ;   HaltKind =:= 2 -> (cir_set_wire(S2, done, 1, T), S3 = T.put(status, ok))
    ;   S3 = S2
    ),
    (   HaltKind >= 3
    ->  P is random(CodeLen + 1)  % may be OOR (==CodeLen)
    ;   P = 0
    ),
    cir_set_wire(S3, p, P, S4),
    direct_eval_step(S4, CirS),
    ref_wam_step(S4, RefS, _),
    (   states_step_equal(CirS, RefS)
    ->  true
    ;   snapshot_step(CirS, CSnap),
        snapshot_step(RefS, RSnap),
        format(user_error, 'step parity mismatch~ncircuit=~p~nref=~p~n',
               [CSnap, RSnap]),
        fail
    ).

random_code(CodeLen, R, MaxImm, Op, A1, A2) :-
    length(Op0, CodeLen),
    length(A10, CodeLen),
    length(A20, CodeLen),
    maplist(random_instr(R, MaxImm), Op0, A10, A20),
    % Ensure a proceed appears last often enough for done paths.
    (   random(3) =:= 0
    ->  cir_op_proceed(OPR),
        Last is CodeLen - 1,
        cir_list_replace(Op0, Last, OPR, Op),
        cir_list_replace(A10, Last, 0, A1),
        cir_list_replace(A20, Last, 0, A2)
    ;   Op = Op0, A1 = A10, A2 = A20
    ).

random_instr(R, MaxImm, Op, A1, A2) :-
    Kind is random(6),
    (   Kind =:= 0
    ->  cir_op_get_constant(Op), A1 is 1 + random(MaxImm), A2 is random(R)
    ;   Kind =:= 1
    ->  cir_op_get_variable(Op), A1 is random(R), A2 is random(R)
    ;   Kind =:= 2
    ->  cir_op_get_value(Op), A1 is random(R), A2 is random(R)
    ;   Kind =:= 3
    ->  cir_op_put_variable(Op), A1 is random(R), A2 is random(R)
    ;   Kind =:= 4
    ->  cir_op_unify_value(Op), A1 is random(R), A2 = 0
    ;   cir_op_proceed(Op), A1 = 0, A2 = 0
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

:- end_tests(wam_circuit_step).
