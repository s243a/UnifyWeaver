:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% A15 Slice 1 parity + 3-way benchmark for guarded k=2 put_constant bundles.
%
% Usage (not yet wired into .github/workflows/test.yml — avoid CI conflicts):
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_bundle.pl
%   swipl -q -g "consult('tests/test_wam_circuit_bundle.pl'), \
%                run_bundle_benchmark, halt." -t halt

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_bundle').
:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(statistics)).

% =====================================================================
% Helpers (file scope — shared by plunit tests and the benchmark driver)
% =====================================================================

mk_bundle_machine(H, R, CodeLen, MaxImm, Decls, State) :-
    cir_step_decls(H, R, CodeLen, MaxImm, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_decl_table(Decls, env_ce, MaxEnv, _),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    State = S6.put(deref_k, 8).

%% Machine with PDL tables so pending-PDL guards can be tested.
mk_bundle_machine_pdl(H, R, CodeLen, MaxImm, MaxPdl, Decls, State) :-
    cir_step_decls(H, R, R, CodeLen, MaxImm, 8, 4, 16, MaxPdl, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_decl_table(Decls, env_ce, MaxEnv, _),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    cir_set_wire(S6, pdl_top, 0, S7),
    State = S7.put(deref_k, 8).

install_code(State0, Op, A1, A2, State) :-
    cir_set_table(State0, code_op, Op, S1),
    cir_set_table(S1, code_a1, A1, S2),
    cir_set_table(S2, code_a2, A2, State).

put_pair_code(Const0, Ai0, Const1, Ai1, Op, A1, A2) :-
    cir_op_put_constant(PC),
    cir_op_proceed(PR),
    Op = [PC, PC, PR],
    A1 = [Const0, Const1, 0],
    A2 = [Ai0, Ai1, 0].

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

%% Full wire/table snapshot for parity (includes optional PDL).
snapshot_all(State, Snap) :-
    findall(W-V,
            (   member(W, [fail, incomplete, done, p, heap_top, struct_ptr,
                           mode_read, cp, e, env_top, pdl_top]),
                (   cir_get_wire(State, W, V) -> true ; fail )
            ),
            Wires),
    findall(T-Vals,
            (   member(T, [heap_tag, heap_val, reg_tag, reg_val,
                           xreg_tag, xreg_val, code_op, code_a1, code_a2,
                           env_ce, env_cp, env_y_tag, env_y_val,
                           functor_arity, pdl_a1, pdl_a2, pdl_rem]),
                (   cir_get_table(State, T, Vals) -> true ; fail )
            ),
            Tables),
    cir_get_status(State, Status),
    Snap = snap{wires: Wires, tables: Tables, status: Status}.

states_equal_all(A, B) :-
    snapshot_all(A, Snap),
    snapshot_all(B, Snap).

%% Reference oracle: N exact ref_wam_step ticks (Budget-limited).
ref_ticks(State, 0, State) :- !.
ref_ticks(State0, N, State) :-
    N > 0,
    ref_wam_step(State0, State1, _),
    N1 is N - 1,
    ref_ticks(State1, N1, State).

expect_parallel_parity(State0, Budget) :-
    bundle_run_pass(State0, Budget, BundS, BundSt, Info),
    assertion(Info.mode == parallel),
    assertion(Info.steps =:= 2),
    ref_ticks(State0, 2, RefS),
    cir_get_status(RefS, RefSt),
    assertion(BundSt == RefSt),
    assertion(states_equal_all(BundS, RefS)).

expect_fallback_parity(State0, Budget) :-
    bundle_run_pass(State0, Budget, BundS, BundSt, Info),
    assertion(Info.mode == fallback),
    assertion(Info.steps =:= 1),
    ref_wam_step(State0, RefS, RefSt),
    assertion(BundSt == RefSt),
    assertion(states_equal_all(BundS, RefS)).

:- begin_tests(wam_circuit_bundle).

% =====================================================================
% Happy-path 2-tick put_constant pairs
% =====================================================================

test(happy_path_put_constant_pair) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    expect_parallel_parity(S1, 8).

test(happy_path_nonadjacent_a_regs) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(7, 0, 9, 3, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    expect_parallel_parity(S1, 2).

test(happy_path_mid_program_p) :-
    mk_bundle_machine(8, 4, 4, 16, _D, S0),
    cir_op_put_constant(PC),
    cir_op_proceed(PR),
    Op = [PC, PC, PC, PR],
    A1 = [1, 2, 3, 0],
    A2 = [0, 1, 2, 0],
    install_code(S0, Op, A1, A2, S1),
    cir_set_wire(S1, p, 1, S2),
    expect_parallel_parity(S2, 4).

% =====================================================================
% One-slot-left capacity (exact fallback, then incomplete)
% =====================================================================

test(one_slot_left_capacity) :-
    H = 4,
    mk_bundle_machine(H, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    HT is H - 1,
    cir_set_wire(S1, heap_top, HT, S2),
    % Pass 1: guard fails (need 2 slots) → exact 1-step commits first put.
    bundle_run_pass(S2, 8, Pass1, St1, Info1),
    assertion(Info1 == info{mode:fallback, steps:1}),
    assertion(St1 == ok),
    cir_get_wire(Pass1, p, P1),
    assertion(P1 =:= 1),
    cir_get_wire(Pass1, heap_top, HT1),
    assertion(HT1 =:= H),
    cir_get_table(Pass1, reg_val, RVs1),
    nth0(0, RVs1, AddrA),
    assertion(AddrA =:= HT),
    cir_tag_con(CON),
    cir_get_table(Pass1, heap_tag, HTags1),
    nth0(HT, HTags1, TagA),
    assertion(TagA =:= CON),
    % Pass 2: heap full → incomplete, P unchanged.
    bundle_run_pass(Pass1, 8, Pass2, St2, Info2),
    assertion(Info2 == info{mode:fallback, steps:1}),
    assertion(St2 == incomplete),
    cir_get_wire(Pass2, p, P2),
    assertion(P2 =:= 1),
    cir_get_wire(Pass2, incomplete, Inc2),
    assertion(Inc2 =:= 1),
    % Full parity vs two reference ticks from the capacity-tight start.
    ref_wam_step(S2, Ref1, _),
    assertion(states_equal_all(Pass1, Ref1)),
    ref_wam_step(Ref1, Ref2, _),
    assertion(states_equal_all(Pass2, Ref2)).

% =====================================================================
% One-tick-left caller budget
% =====================================================================

test(one_tick_left_budget) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    % Budget=1 must execute only 1 tick even though the pair is otherwise safe.
    assertion(\+ bundle_k2_put_constant_guard(S1, 1)),
    expect_fallback_parity(S1, 1),
    bundle_run_pass(S1, 1, BundS, _, Info),
    assertion(Info.steps =:= 1),
    cir_get_wire(BundS, p, P),
    assertion(P =:= 1),
    cir_get_wire(BundS, heap_top, HT),
    assertion(HT =:= 1).

% =====================================================================
% Terminal / absorbing halt + pending PDL
% =====================================================================

test(absorbing_halt_done) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    cir_set_wire(S1, done, 1, S2),
    expect_fallback_parity(S2, 8).

test(absorbing_halt_fail) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    cir_set_wire(S1, fail, 1, S2),
    S3 = S2.put(status, fail),
    expect_fallback_parity(S3, 8).

test(absorbing_halt_incomplete) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    cir_set_wire(S1, incomplete, 1, S2),
    S3 = S2.put(status, incomplete),
    expect_fallback_parity(S3, 8).

test(pending_pdl_tick) :-
    mk_bundle_machine_pdl(8, 4, 3, 16, 4, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    % Seed a pending PDL entry; bundle must refuse and take 1 exact PDL tick.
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
    cir_set_wire(S7, pdl_top, 1, S8),
    assertion(\+ bundle_k2_put_constant_guard(S8, 8)),
    expect_fallback_parity(S8, 8),
    bundle_run_pass(S8, 8, BundS, _, _),
    % PDL tick must not advance P.
    cir_get_wire(BundS, p, P),
    assertion(P =:= 0).

% =====================================================================
% Negative: same A register / non-bundleable opcodes
% =====================================================================

test(negative_same_target_a_register) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 1, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    assertion(\+ bundle_k2_put_constant_guard(S1, 8)),
    expect_fallback_parity(S1, 8).

test(negative_get_constant_fail_before_bind) :-
    % Slot0 get_constant fails on a ground mismatch; slot1 would bind an
    % unbound var. Guard must refuse bundling; 1-step fallback fails without
    % touching the unbound register.
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    cir_op_get_constant(GC),
    cir_op_proceed(PR),
    Op = [GC, GC, PR],
    A1 = [11, 22, 0],
    A2 = [0, 1, 0],
    install_code(S0, Op, A1, A2, S1),
    set_con(S1, 0, 99, S2),          % A0 → ground CON 99 (≠ 11) → fail
    set_unbound(S2, 1, S3),           % heap[1] unbound
    set_reg_ref(S3, 0, 0, S4),
    set_reg_ref(S4, 1, 1, S5),
    cir_set_wire(S5, heap_top, 2, S6),
    assertion(\+ bundle_k2_put_constant_guard(S6, 8)),
    expect_fallback_parity(S6, 8),
    bundle_run_pass(S6, 8, BundS, St, Info),
    assertion(Info.mode == fallback),
    assertion(St == fail),
    % Unbound cell at addr 1 must remain unbound (no write-after-fail).
    cir_get_table(BundS, heap_tag, HTags),
    cir_get_table(BundS, heap_val, HVals),
    nth0(1, HTags, T1),
    nth0(1, HVals, V1),
    cir_tag_ref(REF),
    assertion(T1 =:= REF),
    assertion(V1 =:= 1),
    cir_get_wire(BundS, p, P),
    assertion(P =:= 1).   % fail advances P for non-transfer ops

test(negative_mixed_opcodes) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    cir_op_put_constant(PC),
    cir_op_put_variable(PV),
    cir_op_proceed(PR),
    Op = [PC, PV, PR],
    A1 = [11, 0, 0],
    A2 = [0, 1, 0],
    install_code(S0, Op, A1, A2, S1),
    assertion(\+ bundle_k2_put_constant_guard(S1, 8)),
    expect_fallback_parity(S1, 8).

% =====================================================================
% Multi-pass driver integrity on a long straight-line program
% =====================================================================

test(multipass_straight_line_matches_ref) :-
    NPairs = 8,                         % 16 put_constant + proceed
    CodeLen is NPairs * 2 + 1,
    H is CodeLen + 4,
    R = 8,
    mk_bundle_machine(H, R, CodeLen, 64, _D, S0),
    mk_put_pairs_code(NPairs, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    run_bundle_until_halt(S1, 64, BundS),
    run_ref_until_halt(S1, 64, RefS),
    assertion(states_equal_all(BundS, RefS)).

mk_put_pairs_code(NPairs, Op, A1, A2) :-
    cir_op_put_constant(PC),
    cir_op_proceed(PR),
    NInstr is NPairs * 2,
    LastI is NInstr - 1,
    findall(PC, between(1, NInstr, _), OpPuts),
    findall(C, (between(0, LastI, I), C is 100 + I), A1Puts),
    % Consecutive indices always differ mod 4, so each even/odd pair is distinct.
    findall(Ai, (between(0, LastI, I), Ai is I mod 4), A2Puts),
    append(OpPuts, [PR], Op),
    append(A1Puts, [0], A1),
    append(A2Puts, [0], A2).

run_bundle_until_halt(State0, Budget, State) :-
    (   Budget =< 0
    ->  State = State0
    ;   cir_get_wire(State0, done, Done),
        cir_get_wire(State0, fail, Fail),
        cir_get_wire(State0, incomplete, Inc),
        (   (Done =:= 1 ; Fail =:= 1 ; Inc =:= 1)
        ->  State = State0
        ;   bundle_run_pass(State0, Budget, State1, _, Info),
            Spent = Info.steps,
            (   Spent =:= 0 -> State = State1
            ;   Left is Budget - Spent,
                run_bundle_until_halt(State1, Left, State)
            )
        )
    ).

run_ref_until_halt(State0, Budget, State) :-
    (   Budget =< 0
    ->  State = State0
    ;   cir_get_wire(State0, done, Done),
        cir_get_wire(State0, fail, Fail),
        cir_get_wire(State0, incomplete, Inc),
        (   (Done =:= 1 ; Fail =:= 1 ; Inc =:= 1)
        ->  State = State0
        ;   ref_wam_step(State0, State1, _),
            Left is Budget - 1,
            run_ref_until_halt(State1, Left, State)
        )
    ).

:- end_tests(wam_circuit_bundle).

% =====================================================================
% 3-way benchmark (single-step vs serial-2 vs parallel k=2)
% =====================================================================

:- multifile user:file_search_path/2.

run_bundle_benchmark :-
    format('~n=== A15 Slice 1: 3-way bundle benchmark ===~n', []),
    bench_program(straight, Straight),
    bench_program(mixed, Mixed),
    format('~n| Program | Mode | Wall ms | Op count | SSA depth | Avg steps/pass | Passes |~n', []),
    format('|---|---|---:|---:|---:|---:|---:|~n', []),
    maplist(bench_one_program, [Straight, Mixed]),
    format('~nNotes: Op count/SSA depth are for one circuit pass lowering (specialized~n', []),
    format('parallel put_constant pair vs full step mux / 2x serial step).~n', []),
    format('Avg steps/pass is measured reference ticks committed per circuit invocation.~n', []).

bench_program(straight, prog{name:straight_put_constant, state:S, code_len:CodeLen, n_instr:N}) :-
    % Sized for interactive wall-time measurement of the Prolog IR evaluator.
    N = 16,
    CodeLen is N + 1,
    H is N + 8,
    R = 4,
    mk_bundle_machine(H, R, CodeLen, 256, _D, S0),
    cir_op_put_constant(PC),
    cir_op_proceed(PR),
    LastI is N - 1,
    findall(PC, between(1, N, _), OpPuts),
    findall(C, (between(0, LastI, I), C is 1000 + I), A1Puts),
    findall(Ai, (between(0, LastI, I), Ai is I mod 4), A2Puts),
    append(OpPuts, [PR], Op),
    append(A1Puts, [0], A1),
    append(A2Puts, [0], A2),
    install_code(S0, Op, A1, A2, S).

bench_program(mixed, prog{name:mixed_put_get, state:S, code_len:CodeLen, n_instr:N}) :-
    % Alternating put_constant / get_constant over freshly written regs.
    N = 16,
    CodeLen is N + 1,
    H is N + 8,
    R = 4,
    mk_bundle_machine(H, R, CodeLen, 256, _D, S0),
    cir_op_put_constant(PC),
    cir_op_get_constant(GC),
    cir_op_proceed(PR),
    LastI is N - 1,
    % put_constant(C,Ai) then get_constant(C,Ai) with matching C/Ai pairs.
    findall(OpI,
            (   between(0, LastI, I),
                (   I mod 2 =:= 0 -> OpI = PC ; OpI = GC )
            ),
            OpPuts),
    findall(C,
            (   between(0, LastI, I),
                (   I mod 2 =:= 0 -> C is 2000 + I ; C is 2000 + (I - 1) )
            ),
            A1Puts),
    findall(Ai, (between(0, LastI, I), Ai is (I // 2) mod 4), A2Puts),
    append(OpPuts, [PR], Op),
    append(A1Puts, [0], A1),
    append(A2Puts, [0], A2),
    install_code(S0, Op, A1, A2, S).

bench_one_program(Prog) :-
    MemberModes = [single, serial2, parallel],
    maplist(bench_mode(Prog), MemberModes).

bench_mode(Prog, Mode) :-
    State0 = Prog.state,
    Name = Prog.name,
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    CodeLen = Prog.code_len,
    (   get_dict(deref_k, State0, K0) -> K = K0 ; K = 8 ),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
    (   Mode == single
    ->  cir_lower_step(Config, CodeLen, Ops),
        Runner = run_single_loop
    ;   Mode == serial2
    ->  cir_lower_serial_two_step(Config, CodeLen, Ops),
        Runner = run_serial_loop
    ;   Mode == parallel
    ->  cir_lower_bundle_k2_put_constant(Config, CodeLen, Ops),
        Runner = run_parallel_loop
    ),
    format(user_error, '  measuring ~w / ~w ...~n', [Name, Mode]),
    bundle_circuit_metrics(Decls, Ops, OpCount, Depth),
    % Warmup compile/cache
    Budget is CodeLen + 4,
    call(Runner, State0, Budget, _, _, _),
    NIters = 10,
    get_time(T0),
    aggregate_wall(NIters, Runner, State0, Budget, Passes, Steps),
    get_time(T1),
    WallMs is (T1 - T0) * 1000.0 / NIters,
    (   Passes =:= 0 -> AvgSteps = 0
    ;   AvgSteps is Steps / Passes
    ),
    format('| ~w | ~w | ~2f | ~d | ~d | ~2f | ~d |~n',
           [Name, Mode, WallMs, OpCount, Depth, AvgSteps, Passes]).

aggregate_wall(0, _, _, _, 0, 0) :- !.
aggregate_wall(N, Runner, State0, Budget, Passes, Steps) :-
    call(Runner, State0, Budget, _Final, PassesThis, StepsThis),
    N1 is N - 1,
    aggregate_wall(N1, Runner, State0, Budget, _PassesRest, _StepsRest),
    Passes = PassesThis,
    Steps = StepsThis.

%% Repeated single-step circuit until halt/budget.
%% Runner(-State0, +Budget, -State, -Passes, -StepsCommitted).
run_single_loop(State0, Budget, State, Passes, Steps) :-
    bundle_compile_cached(single, State0, Decls, Compiled),
    run_compiled_loop(Decls, Compiled, State0, Budget, 1, State, 0, Passes, 0, Steps).

run_serial_loop(State0, Budget, State, Passes, Steps) :-
    run_budgeted(State0, Budget, serial2, State, 0, Passes, 0, Steps).

run_parallel_loop(State0, Budget, State, Passes, Steps) :-
    run_budgeted(State0, Budget, parallel, State, 0, Passes, 0, Steps).

run_budgeted(State0, Budget, Kind, State, Passes0, Passes, Steps0, Steps) :-
    (   Budget =< 0
    ->  State = State0, Passes = Passes0, Steps = Steps0
    ;   cir_get_wire(State0, done, Done),
        cir_get_wire(State0, fail, Fail),
        cir_get_wire(State0, incomplete, Inc),
        (   (Done =:= 1 ; Fail =:= 1 ; Inc =:= 1)
        ->  State = State0, Passes = Passes0, Steps = Steps0
        ;   (   Kind == parallel,
                bundle_k2_put_constant_guard(State0, Budget)
            ->  bundle_eval_parallel(State0, State1, _),
                Spent = 2
            ;   Kind == serial2,
                Budget >= 2,
                % Serial unroll only when live and not PDL; else 1-step.
                serial_two_safe(State0)
            ->  bundle_eval_serial_two(State0, State1, _),
                Spent = 2
            ;   bundle_compile_cached(single, State0, Decls, Compiled),
                cir_eval_compiled(Decls, Compiled, State0, State1),
                Spent = 1
            ),
            Left is Budget - Spent,
            Passes1 is Passes0 + 1,
            Steps1 is Steps0 + Spent,
            run_budgeted(State1, Left, Kind, State, Passes1, Passes, Steps1, Steps)
        )
    ).

serial_two_safe(State0) :-
    cir_get_wire(State0, fail, 0),
    cir_get_wire(State0, incomplete, 0),
    cir_get_wire(State0, done, 0),
    cir_state_decls(State0, Decls),
    (   cir_decl_wire(Decls, pdl_top, _)
    ->  cir_get_wire(State0, pdl_top, 0)
    ;   true
    ),
    cir_get_wire(State0, p, P),
    cir_get_table(State0, code_op, CodeOp),
    length(CodeOp, CodeLen),
    P1 is P + 1,
    P1 < CodeLen.

run_compiled_loop(_Decls, _Compiled, State0, Budget, _StepCost, State, P0, P0, S0, S0) :-
    (Budget =< 0 ; halted(State0)), !,
    State = State0.
run_compiled_loop(Decls, Compiled, State0, Budget, StepCost, State, P0, Passes, S0, Steps) :-
    cir_eval_compiled(Decls, Compiled, State0, State1),
    Left is Budget - StepCost,
    P1 is P0 + 1,
    S1 is S0 + StepCost,
    run_compiled_loop(Decls, Compiled, State1, Left, StepCost, State, P1, Passes, S1, Steps).

halted(State) :-
    cir_get_wire(State, done, Done),
    cir_get_wire(State, fail, Fail),
    cir_get_wire(State, incomplete, Inc),
    (Done =:= 1 ; Fail =:= 1 ; Inc =:= 1).
