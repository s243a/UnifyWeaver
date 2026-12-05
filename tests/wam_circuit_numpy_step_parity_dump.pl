:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump M2a step-circuit eval cases as JSONL for NumPy per-step parity.
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_numpy_step_parity_dump.pl
%
% Each line is one cir_export_step_case/6 dict: name, mode=step, decls
% (including code tables + p/done grids), state0, compiled step ops,
% max_steps, expected_trace (after every Prolog cir_run_step_ops), and
% expected (cir_run_steps_ops final). Halted-on-entry cases also carry
% expected_direct from cir_eval_compiled (runner bypass).
%
% Generators reuse the M2a step suite's helpers (exact K / K+1 REF chains
% at deref_k 4 and 8, absorbing halt, same/2 + M1 facts, seeded random).
% Random trials are live ~3/4 of the time (halted on entry 1 in 4).

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module('../src/unifyweaver/targets/wam_circuit_target').
:- use_module(library(lists)).
:- use_module(library(random)).

% Fixture predicates (module user) — same set as tests/test_wam_circuit_step.pl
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

:- dynamic cached_step_ops/5. % H-R-CodeLen-K - CompiledOps

main :-
    dump_all_fixtures(user_output),
    halt.

dump_all_fixtures(Stream) :-
    retractall(cached_step_ops(_, _, _, _, _)),
    forall(deterministic_fixture(Name, Decls, State0, Ops, MaxSteps),
           (   cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
               cir_write_json_line(Stream, Case)
           )),
    forall(program_fixture(Name, Decls, State0, Ops, MaxSteps),
           (   cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
               cir_write_json_line(Stream, Case)
           )),
    % Seeded randomized trials: 80 per deref_k (4 and 8), reusing the step
    % suite generator (exact K / K+1 REF chains included via ChainMode).
    set_random(seed(7026)),
    NPerK = 80,
    forall(member(K, [4, 8]),
           forall(between(1, NPerK, I),
                  (   random_step_fixture(K, I, Name, Decls, State0, Ops, MaxSteps),
                      cir_export_step_case(Name, Decls, State0, Ops, MaxSteps, Case),
                      cir_write_json_line(Stream, Case)
                  ))).

% =====================================================================
% Helpers (mirrors tests/test_wam_circuit_step.pl)
% =====================================================================

mk_step_machine(H, R, CodeLen, MaxImm, K, Decls, State) :-
    cir_step_decls(H, R, CodeLen, MaxImm, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    State = S3.put(deref_k, K).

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

cir_set_fail_flag(State0, State) :-
    cir_set_wire(State0, fail, 1, S1),
    State = S1.put(status, fail).

cir_set_incomplete_flag(State0, State) :-
    cir_set_wire(State0, incomplete, 1, S1),
    State = S1.put(status, incomplete).

install_exact_ref_chain(State0, Hops, State) :-
    Hops >= 1,
    numlist(0, Hops, Addrs),
    install_ref_chain(State0, Addrs, State).

install_ref_chain(State0, Addrs, State) :-
    install_links(State0, Addrs, S1),
    last(Addrs, Last),
    set_unbound(S1, Last, S2),
    HT is Last + 1,
    cir_set_wire(S2, heap_top, HT, State).

install_links(State, [_], State) :- !.
install_links(State0, [A, B | Rest], State) :-
    cir_tag_ref(REF),
    set_heap_cell(State0, A, REF, B, S1),
    install_links(S1, [B | Rest], State).

%% Compile step ops once per (H,R,CodeLen,K); reuse cir_require_matching_deref_k.
step_ops_for(State0, Ops) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_decl_table(Decls, code_op, CodeLen, _),
    (   get_dict(deref_k, State0, K0) -> K = K0 ; K = 8 ),
    (   cached_step_ops(H, R, CodeLen, K, Compiled)
    ->  Ops = Compiled
    ;   Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
        cir_require_matching_deref_k(Config, State0),
        cir_lower_step(Config, CodeLen, Macros),
        cir_compile_ops(Decls, Macros, Compiled),
        assertz(cached_step_ops(H, R, CodeLen, K, Compiled)),
        Ops = Compiled
    ).

seed_get_constant_prog(H, R, K, Decls, State) :-
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    MaxImm = 20,
    mk_step_machine(H, R, 2, MaxImm, K, Decls, S0),
    install_code_tables(S0, [OGC, OPR], [5, 0], [0, 0], S1),
    set_unbound(S1, 0, S2),
    cir_set_wire(S2, heap_top, 1, S3),
    set_reg_ref(S3, 0, 0, State).

% =====================================================================
% Deterministic step fixtures
% =====================================================================

%% Successful get_constant bind then proceed (2 steps).
deterministic_fixture(step_success_get_constant_proceed, Decls, State0, Ops, 4) :-
    seed_get_constant_prog(8, 4, 4, Decls, State0),
    step_ops_for(State0, Ops).

%% Constant mismatch → fail on first step.
deterministic_fixture(step_fail_get_constant_mismatch, Decls, State0, Ops, 2) :-
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    mk_step_machine(8, 4, 2, 20, 4, Decls, S0),
    install_code_tables(S0, [OGC, OPR], [9, 0], [0, 0], S1),
    set_con(S1, 0, 7, S2),
    cir_set_wire(S2, heap_top, 1, S3),
    set_reg_ref(S3, 0, 0, State0),
    step_ops_for(State0, Ops).

%% Exact K REF hops succeed; K+1 is incomplete and must not commit binds.
deterministic_fixture(Name, Decls, State0, Ops, 2) :-
    member(K, [4, 8]),
    member(Hops-Kind, [K-ok, (K+1)-incomplete]),
    HopsVal is Hops,
    H is HopsVal + 2,
    R = 4,
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    mk_step_machine(H, R, 2, 20, K, Decls, S0),
    install_code_tables(S0, [OGC, OPR], [7, 0], [0, 0], S1),
    install_exact_ref_chain(S1, HopsVal, S2),
    set_reg_ref(S2, 0, 0, State0),
    step_ops_for(State0, Ops),
    format(atom(Name), 'step_deref_k_~w_hops_~w_~w', [K, HopsVal, Kind]).

%% Absorbing halt on entry: fail / incomplete / done (and done with P=CodeLen).
deterministic_fixture(step_absorbing_halt_fail, Decls, State0, Ops, 1) :-
    seed_get_constant_prog(8, 4, 4, Decls, S0),
    cir_set_fail_flag(S0, State0),
    step_ops_for(State0, Ops).

deterministic_fixture(step_absorbing_halt_incomplete, Decls, State0, Ops, 1) :-
    seed_get_constant_prog(8, 4, 4, Decls, S0),
    cir_set_incomplete_flag(S0, State0),
    step_ops_for(State0, Ops).

deterministic_fixture(step_absorbing_halt_done, Decls, State0, Ops, 1) :-
    seed_get_constant_prog(8, 4, 4, Decls, S0),
    cir_set_wire(S0, done, 1, S1),
    State0 = S1.put(status, ok),
    step_ops_for(State0, Ops).

deterministic_fixture(step_absorbing_halt_done_p_at_codelen, Decls, State0, Ops, 1) :-
    CodeLen = 2,
    seed_get_constant_prog(8, 4, 4, Decls, S0),
    cir_set_wire(S0, done, 1, S1),
    cir_set_wire(S1, p, CodeLen, S2),
    State0 = S2.put(status, ok),
    step_ops_for(State0, Ops).

%% Inactive-branch isolation: large ConstId must not OOR-read as a register.
deterministic_fixture(step_inactive_mask_const_as_reg, Decls, State0, Ops, 2) :-
    H = 8, R = 4, ConstId = 99,
    cir_op_get_constant(OGC),
    cir_op_proceed(OPR),
    mk_step_machine(H, R, 2, ConstId, 4, Decls, S0),
    install_code_tables(S0, [OGC, OPR], [ConstId, 0], [0, 0], S1),
    set_unbound(S1, 0, S2),
    cir_set_wire(S2, heap_top, 1, S3),
    set_reg_ref(S3, 0, 0, State0),
    step_ops_for(State0, Ops).

%% Incomplete from OOR P leaves working memory unchanged aside from sticky flag.
deterministic_fixture(step_incomplete_oor_p, Decls, State0, Ops, 1) :-
    cir_op_proceed(OPR),
    mk_step_machine(8, 4, 1, 0, 4, Decls, S0),
    install_code_tables(S0, [OPR], [0], [0], S1),
    cir_set_wire(S1, p, 1, State0),  % CodeLen=1 → P=1 is OOR
    step_ops_for(State0, Ops).

% =====================================================================
% same/2 + M1 facts in step mode (query args loaded like wam_circuit_run)
% =====================================================================

step_opts([heap_size(8), deref_k(4), circuit_mode(step)]).

program_fixture(Name, Decls, State0, Ops, MaxSteps) :-
    member(PI, [wcs_same/2, wcs_color/1, wcs_pair/2, wcs_num/1,
                wcs_same_value/2, wcs_qatom/1, wcs_qstr/1,
                wcs_nilatom/1, wcs_nil/1, wcs_upper/1, wcs_numatom/1]),
    step_opts(Opts),
    compile_predicate_to_circuit(PI, Opts, Circuit),
    Decls = Circuit.decls,
    Ops = Circuit.compiled_ops,
    MaxSteps = Circuit.max_steps,
    program_args(PI, Args),
    circuit_query_state(Circuit, Args, State0),
    PI = Name0/_,
    format(atom(Name), 'step_prog_~w', [Name0]).

program_args(wcs_same/2, [_, a]).
program_args(wcs_color/1, [red]).
program_args(wcs_pair/2, [a, b]).
program_args(wcs_num/1, [42]).
program_args(wcs_same_value/2, [a, a]).
program_args(wcs_qatom/1, ['"hi"']).
program_args(wcs_qstr/1, ["hi"]).
program_args(wcs_nilatom/1, ['[]']).
program_args(wcs_nil/1, [[]]).
program_args(wcs_upper/1, ['A']).
program_args(wcs_numatom/1, ['42']).

%% Build the same initial state wam_circuit_run uses (args + code tables).
circuit_query_state(Circuit, Args, State) :-
    Decls = Circuit.decls,
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    copy_term(Args, Args1),
    load_query_args(Args1, 0, 0, [], Circuit.constants, _Consts, S1, S2),
    K = Circuit.config.deref_k,
    S2k = S2.put(deref_k, K),
    cir_require_matching_deref_k(Circuit.config, S2k),
    cir_set_table(S2k, code_op, Circuit.code_op, S3),
    cir_set_table(S3, code_a1, Circuit.code_a1, S4),
    cir_set_table(S4, code_a2, Circuit.code_a2, S5),
    cir_set_wire(S5, p, 0, S6),
    cir_set_wire(S6, done, 0, State).

%% Minimal copy of wam_circuit_target:load_args (atomic/unbound only).
load_query_args([], _, _, _, Consts, Consts, S, S).
load_query_args([A|As], Reg, HT0, Map0, Consts0, Consts, S0, S) :-
    (   var(A), member(V-Addr0, Map0), V == A
    ->  Addr = Addr0, HT1 = HT0, Map1 = Map0, Consts1 = Consts0, S2 = S0
    ;   Addr = HT0,
        (   var(A)
        ->  cir_tag_ref(Tag), Val = Addr, Consts1 = Consts0, Map1 = [A-Addr|Map0]
        ;   atomic(A)
        ->  cir_tag_con(Tag), intern_const(A, Consts0, Val, Consts1), Map1 = Map0
        ;   domain_error(atomic_or_unbound_argument, A)
        ),
        set_heap_cell(S0, Addr, Tag, Val, S1),
        HT1 is HT0 + 1,
        cir_set_wire(S1, heap_top, HT1, S2)
    ),
    set_reg_ref(S2, Reg, Addr, S3),
    Reg1 is Reg + 1,
    load_query_args(As, Reg1, HT1, Map1, Consts1, Consts, S3, S).

intern_const(Const, Table0, Id, Table0) :-
    member(C-Id, Table0),
    C == Const, !.
intern_const(Const, Table0, Id, Table) :-
    length(Table0, N),
    Id is N + 1,
    append(Table0, [Const-Id], Table).

% =====================================================================
% Seeded random step fixtures (step suite generator, fixed K)
% =====================================================================

random_step_fixture(K, I, Name, Decls, State0, Ops, MaxSteps) :-
    R is 2 + random(3),
    CodeLen is 1 + random(4),
    MaxImm is max(20, R),
    % Run repeatedly through the code table (and one spare) so live states
    % exercise multi-step traces; absorbing-halt seeds still yield empty traces.
    MaxSteps is CodeLen + 1,
    ChainMode is random(3),
    (   ChainMode =:= 0
    ->  MinH is K + 2
    ;   ChainMode =:= 1
    ->  MinH is K + 3
    ;   MinH = 4
    ),
    H is MinH + random(3),
    mk_step_machine(H, R, CodeLen, MaxImm, K, Decls, S0),
    random_code(CodeLen, R, MaxImm, Op, A1, A2),
    install_code_tables(S0, Op, A1, A2, S1),
    random_heap_regs_or_chain(S1, H, R, K, ChainMode, S2),
    % Halted on entry ~1/4 of trials; the other ~3/4 stay live and step.
    HaltRoll is random(4),
    (   HaltRoll =:= 0
    ->  HaltKind is random(3),
        (   HaltKind =:= 0
        ->  cir_set_fail_flag(S2, S3), P = 0
        ;   HaltKind =:= 1
        ->  cir_set_incomplete_flag(S2, S3), P = 0
        ;   cir_set_wire(S2, done, 1, T0),
            (   random(2) =:= 0 -> P = CodeLen ; P = 0 ),
            S3 = T0.put(status, ok)
        )
    ;   S3 = S2,
        P is random(CodeLen + 1)
    ),
    cir_set_wire(S3, p, P, State0),
    step_ops_for(State0, Ops),
    format(atom(Name), 'step_random_k~w_~d_chain~w', [K, I, ChainMode]).

random_heap_regs_or_chain(State0, H, R, K, ChainMode, State) :-
    (   ChainMode =:= 0
    ->  install_exact_ref_chain(State0, K, S1),
        set_reg_ref(S1, 0, 0, S1b)
    ;   ChainMode =:= 1
    ->  Hops is K + 1,
        install_exact_ref_chain(State0, Hops, S1),
        set_reg_ref(S1, 0, 0, S1b)
    ;   random_heap_regs(State0, H, R, S1b)
    ),
    (   ChainMode =< 1
    ->  SPMax is min(H, 3),
        ( SPMax =< 0 -> SP = 0 ; SP is random(SPMax) ),
        cir_set_wire(S1b, struct_ptr, SP, State)
    ;   State = S1b
    ).

random_code(CodeLen, R, MaxImm, Op, A1, A2) :-
    length(Op0, CodeLen),
    length(A10, CodeLen),
    length(A20, CodeLen),
    maplist(random_instr(R, MaxImm), Op0, A10, A20),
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
