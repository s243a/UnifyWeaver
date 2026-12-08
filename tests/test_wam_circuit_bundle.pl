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

%% Bypass cir_set_wire grid checks so tests can inject negative P/HT.
force_wire(State0, Name, Value, State) :-
    Wires0 = State0.wires,
    put_dict(Name, Wires0, Value, Wires),
    State = State0.put(wires, Wires).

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
% Guard lower-bound / ACount regressions
% =====================================================================

test(guard_rejects_negative_p) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    force_wire(S1, p, -1, S2),
    assertion(\+ bundle_k2_put_constant_guard(S2, 8)),
    % Fallback must not raise; OOR P path stays exact vs ref.
    expect_fallback_parity(S2, 8).

test(guard_rejects_negative_heap_top) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    force_wire(S1, heap_top, -1, S2),
    % Without HT>=0, HT+2=<H would spuriously pass for HT=-1.
    % ref_wam_step itself fails on negative HT (not incomplete), so we only
    % require the guard to refuse bundling — never commit a parallel write.
    assertion(\+ bundle_k2_put_constant_guard(S2, 8)).

test(guard_rejects_a_index_ge_acount) :-
    % ACount=4 < XBase=128: Ai=5 is an A-encoding that is still OOR for reg_tag.
    mk_bundle_machine(8, 4, 3, 16, Decls, S0),
    cir_decl_table(Decls, reg_tag, ACount, _),
    assertion(ACount =:= 4),
    cir_reg_x_base(XBase),
    assertion(5 < XBase),
    put_pair_code(11, 0, 22, 5, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    assertion(\+ bundle_k2_put_constant_guard(S1, 8)),
    expect_fallback_parity(S1, 8).

test(guard_rejects_both_a_indices_ge_acount) :-
    mk_bundle_machine(8, 4, 3, 16, _D, S0),
    put_pair_code(11, 5, 22, 6, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    assertion(\+ bundle_k2_put_constant_guard(S1, 8)),
    expect_fallback_parity(S1, 8).

% =====================================================================
% Compile-cache identity (Decls + Config; no size-only aliasing)
% =====================================================================

test(cache_does_not_alias_pdl_layouts) :-
    % Same H/R/CodeLen/K, different PDL layout must not share a cached circuit.
    retractall(wam_circuit_bundle:bundle_ops_cache(_, _, _, _)),
    mk_bundle_machine(8, 4, 3, 16, Decls0, S0),
    mk_bundle_machine_pdl(8, 4, 3, 16, 4, Decls1, Sp0),
    assertion(\+ cir_decl_wire(Decls0, pdl_top, _)),
    assertion(cir_decl_wire(Decls1, pdl_top, _)),
    put_pair_code(11, 0, 22, 1, Op, A1, A2),
    install_code(S0, Op, A1, A2, S1),
    install_code(Sp0, Op, A1, A2, Sp1),
    % cir_state_decls rebuilds decls from dict pairs (order may differ from
    % the original Decls0/Decls1 terms), so leave the out-arg free.
    bundle_compile_cached(single, S1, _, Comp0),
    bundle_compile_cached(single, Sp1, _, Comp1),
    assertion(Comp0 \== Comp1),
    length(Comp0, L0),
    length(Comp1, L1),
    assertion(L1 > L0),   % PDL drain adds ops to the full step circuit
    % Re-lookup must stay layout-faithful (no cross-alias).
    bundle_compile_cached(single, S1, _, Comp0b),
    bundle_compile_cached(single, Sp1, _, Comp1b),
    assertion(Comp0 == Comp0b),
    assertion(Comp1 == Comp1b),
    assertion(Comp0b \== Comp1b),
    % Cache holds two distinct (Decls,Config) entries for Kind=single.
    findall(D, wam_circuit_bundle:bundle_ops_cache(single, D, _, _), Ds),
    sort(Ds, Unique),
    length(Unique, NLayouts),
    assertion(NLayouts =:= 2).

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
% Fair benchmark: full single vs specialized single vs parallel k=2
% (+ serial2 for completeness). Reports effective ops/depth including
% fallbacks (important for mixed programs).
% =====================================================================

:- multifile user:file_search_path/2.

run_bundle_benchmark :-
    format('~n=== A15 Slice 1: fair bundle benchmark ===~n', []),
    bench_program(straight, Straight),
    bench_program(mixed, Mixed),
    format('~n| Program | Mode | Wall ms | Static ops | Static depth | Eff ops/pass | Eff depth/pass | Avg steps/pass | Passes |~n', []),
    format('|---|---|---:|---:|---:|---:|---:|---:|---:|~n', []),
    maplist(bench_one_program, [Straight, Mixed]),
    format('~nNotes:~n', []),
    format('- Static ops/depth: the preferred circuit for that mode.~n', []),
    format('- Eff ops/depth: average over circuits actually executed (includes~n', []),
    format('  full-step fallbacks). Separates specialization (~~450 ops) from~n', []),
    format('  parallel k=2 bundling (~~900 ops, ~~2 steps/pass).~n', []).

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
    MemberModes = [single, spec_single, parallel, serial2],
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
    lower_for_mode(Mode, Config, CodeLen, Ops),
    bundle_circuit_metrics(Decls, Ops, StaticOps, StaticDepth),
    % Precompute metrics for every circuit a runner may invoke.
    cir_lower_step(Config, CodeLen, OpsFull),
    cir_lower_specialized_put_constant(Config, CodeLen, OpsSpec),
    cir_lower_bundle_k2_put_constant(Config, CodeLen, OpsPar),
    cir_lower_serial_two_step(Config, CodeLen, OpsSer),
    bundle_circuit_metrics(Decls, OpsFull, OpFull, DFull),
    bundle_circuit_metrics(Decls, OpsSpec, OpSpec, DSpec),
    bundle_circuit_metrics(Decls, OpsPar, OpPar, DPar),
    bundle_circuit_metrics(Decls, OpsSer, OpSer, DSer),
    Metrics = metrics{
        single: ops_depth(OpFull, DFull),
        spec_single: ops_depth(OpSpec, DSpec),
        parallel: ops_depth(OpPar, DPar),
        serial2: ops_depth(OpSer, DSer)
    },
    format(user_error, '  measuring ~w / ~w ...~n', [Name, Mode]),
    Budget is CodeLen + 4,
    Runner = run_mode_loop(Mode, Metrics),
    call(Runner, State0, Budget, _, _, _, _, _),
    NIters = 10,
    get_time(T0),
    aggregate_wall(NIters, Runner, State0, Budget, Passes, Steps, EffOpsSum, EffDepthSum),
    get_time(T1),
    WallMs is (T1 - T0) * 1000.0 / NIters,
    (   Passes =:= 0
    ->  AvgSteps = 0, EffOps = 0, EffDepth = 0
    ;   AvgSteps is Steps / Passes,
        EffOps is EffOpsSum / Passes,
        EffDepth is EffDepthSum / Passes
    ),
    format('| ~w | ~w | ~2f | ~d | ~d | ~2f | ~2f | ~2f | ~d |~n',
           [Name, Mode, WallMs, StaticOps, StaticDepth, EffOps, EffDepth, AvgSteps, Passes]).

lower_for_mode(single, Config, CodeLen, Ops) :-
    cir_lower_step(Config, CodeLen, Ops).
lower_for_mode(spec_single, Config, CodeLen, Ops) :-
    cir_lower_specialized_put_constant(Config, CodeLen, Ops).
lower_for_mode(parallel, Config, CodeLen, Ops) :-
    cir_lower_bundle_k2_put_constant(Config, CodeLen, Ops).
lower_for_mode(serial2, Config, CodeLen, Ops) :-
    cir_lower_serial_two_step(Config, CodeLen, Ops).

aggregate_wall(0, _, _, _, 0, 0, 0, 0) :- !.
aggregate_wall(N, Runner, State0, Budget, Passes, Steps, EffOps, EffDepth) :-
    call(Runner, State0, Budget, _Final, PassesThis, StepsThis, EffOpsThis, EffDepthThis),
    N1 is N - 1,
    aggregate_wall(N1, Runner, State0, Budget, _, _, _, _),
    Passes = PassesThis,
    Steps = StepsThis,
    EffOps = EffOpsThis,
    EffDepth = EffDepthThis.

%% Runner API:
%%   run_mode_loop(Mode, Metrics, State0, Budget, State, Passes, Steps, EffOps, EffDepth)
run_mode_loop(Mode, Metrics, State0, Budget, State, Passes, Steps, EffOps, EffDepth) :-
    run_budgeted(State0, Budget, Mode, Metrics, State, 0, Passes, 0, Steps, 0, EffOps, 0, EffDepth).

run_budgeted(State0, Budget, _Mode, _Metrics, State, P0, P0, S0, S0, O0, O0, D0, D0) :-
    (Budget =< 0 ; halted(State0)), !,
    State = State0.
run_budgeted(State0, Budget, Mode, Metrics, State, P0, Passes, S0, Steps, O0, EffOps, D0, EffDepth) :-
    choose_circuit(Mode, State0, Budget, UsedKind, Spent),
    eval_kind(UsedKind, State0, State1),
    Metrics.get(UsedKind) = ops_depth(OpC, Dep),
    Left is Budget - Spent,
    P1 is P0 + 1,
    S1 is S0 + Spent,
    O1 is O0 + OpC,
    D1 is D0 + Dep,
    run_budgeted(State1, Left, Mode, Metrics, State, P1, Passes, S1, Steps, O1, EffOps, D1, EffDepth).

choose_circuit(single, _State0, _Budget, single, 1) :- !.
choose_circuit(parallel, State0, Budget, Kind, Spent) :- !,
    (   bundle_k2_put_constant_guard(State0, Budget)
    ->  Kind = parallel, Spent = 2
    ;   Kind = single, Spent = 1
    ).
choose_circuit(spec_single, State0, _Budget, Kind, 1) :- !,
    (   specialized_put_constant_guard(State0)
    ->  Kind = spec_single
    ;   Kind = single
    ).
choose_circuit(serial2, State0, Budget, Kind, Spent) :- !,
    (   Budget >= 2,
        serial_two_safe(State0)
    ->  Kind = serial2, Spent = 2
    ;   Kind = single, Spent = 1
    ).

eval_kind(single, State0, State) :-
    bundle_compile_cached(single, State0, Decls, Compiled),
    cir_eval_compiled(Decls, Compiled, State0, State).
eval_kind(spec_single, State0, State) :-
    bundle_eval_spec_single(State0, State, _).
eval_kind(parallel, State0, State) :-
    bundle_eval_parallel(State0, State, _).
eval_kind(serial2, State0, State) :-
    bundle_eval_serial_two(State0, State, _).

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
    P >= 0,
    cir_get_table(State0, code_op, CodeOp),
    length(CodeOp, CodeLen),
    P1 is P + 1,
    P1 < CodeLen.

halted(State) :-
    cir_get_wire(State, done, Done),
    cir_get_wire(State, fail, Fail),
    cir_get_wire(State, incomplete, Inc),
    (Done =:= 1 ; Fail =:= 1 ; Inc =:= 1).
