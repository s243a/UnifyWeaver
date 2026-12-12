:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% A15 Slice 1b — multi-tick capacity harness (existing backends only).
% Does not modify wam_circuit_ir.pl. Serial N-tick unrolling lives in
% wam_circuit_bundle; guarded bundling is the existing A15 k=2 path.
%
% Oracle: serial exact ref_wam_step/3 ticks (reference-tick budget, not
% instruction count). 24 transformer layers are a reference budget only —
% this module never converts IR depth into layer-equivalence claims.

:- module(wam_circuit_capacity, [
    capacity_budgets/1,                 % -Budgets
    capacity_workload/3,                % +Name, -Decls, -State0
    capacity_workload_names/1,          % -Names
    capacity_config_for/2,              % +State0, -Config
    capacity_lower_serial/4,            % +State0, +Budget, -Ops, -Metrics
    capacity_peak_state_size/2,         % +Decls, -StaticCells
    capacity_oracle_ticks/4,            % +State0, +Budget, -State, -TicksDone
    capacity_run_serial_call/5,         % +State0, +Budget, -State, -Status, -Split
    capacity_run_bundle_window/5,       % +State0, +Budget, -State, -Status, -Split
    capacity_states_equal/2,            % +A, +B
    capacity_snapshot/2,                % +State, -Snap
    capacity_export_serial_case/4,      % +Name, +State0, +Budget, -Case
    capacity_bundle_supported/1,        % +WorkloadName is semidet
    capacity_tick_split/3,              % +Split, -PerInv, -RestDict
    capacity_nested_expected_pcs/1,     % -PCList (hard-coded oracle)
    capacity_nested_trace_pcs/3,        % +State0, +MaxTicks, -PCList
    capacity_assert_nested_oracle/1     % +State0 is det (throws via assertion fail)
]).

:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(apply)).
:- use_module(wam_circuit_ir).
:- use_module(wam_circuit_bundle).
:- use_module(wam_circuit_json).

:- dynamic capacity_serial_cache/3. % Decls-Budget-CompMetrics

capacity_budgets([1, 2, 4, 8]).

capacity_workload_names([straight_writes, nested_calls, compound_pdl]).

%% Guarded bundling (A15 k=2 put_constant) applies only to straight writes.
capacity_bundle_supported(straight_writes).

% =====================================================================
% Workloads (small; sized so 1/2/4/8 budgets exercise live + early-halt)
% =====================================================================

capacity_workload(straight_writes, Decls, State) :-
    % 6 put_constant + proceed → 7 oracle ticks to halt when heap fits.
    NPuts = 6,
    CodeLen is NPuts + 1,
    H is NPuts + 4,
    R = 4,
    cir_step_decls(H, R, CodeLen, 64, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_decl_table(Decls, env_ce, MaxEnv, _),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    State0 = S6.put(deref_k, 8),
    cir_op_put_constant(PC),
    cir_op_proceed(PR),
    LastI is NPuts - 1,
    findall(PC, between(1, NPuts, _), OpPuts),
    findall(C, (between(0, LastI, I), C is 100 + I), A1Puts),
    findall(Ai, (between(0, LastI, I), Ai is I mod 4), A2Puts),
    append(OpPuts, [PR], Op),
    append(A1Puts, [0], A1),
    append(A2Puts, [0], A2),
    install_code(State0, Op, A1, A2, State).

capacity_workload(nested_calls, Decls, State) :-
    % Nested call/return with frames that restore CP on deallocate.
    % CodeLen = 9, initial CP = 9:
    %   0-3: allocate; call 4; deallocate; proceed
    %   4-7: allocate; call 8; deallocate; proceed
    %   8:   proceed
    % Exact reference PC trace (hard-coded oracle, not derived from
    % ref_wam_step expectations): 0,1,4,5,8,6,7,2,3 — then done at P=9.
    CodeLen = 9,
    H = 8, R = 4, MaxEnv = 4, MaxY = 2, K = 4,
    cir_step_decls(H, R, CodeLen, 20, MaxEnv, MaxY, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    State0 = S6.put(deref_k, K),
    cir_op_call(OCall),
    cir_op_allocate(OAL),
    cir_op_deallocate(ODL),
    cir_op_proceed(OPR),
    Op = [OAL, OCall, ODL, OPR, OAL, OCall, ODL, OPR, OPR],
    A1 = [0, 4, 0, 0, 0, 8, 0, 0, 0],
    A2 = [0, 0, 0, 0, 0, 0, 0, 0, 0],
    install_code(State0, Op, A1, A2, State).

capacity_workload(compound_pdl, Decls, State) :-
    % Pending PDL work (pdl_top>0) then proceed. First ticks drain PDL
    % without advancing P; later ticks fetch proceed → done.
    H = 8, R = 4, CodeLen = 2, MaxPdl = 4, K = 4,
    cir_step_decls(H, R, R, CodeLen, 20, 4, 2, 8, MaxPdl, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_set_wire(S4, e, 4, S5),
    cir_set_wire(S5, env_top, 0, S6),
    State0 = S6.put(deref_k, K),
    cir_op_proceed(OPR),
    install_code(State0, [OPR, OPR], [0, 0], [0, 0], S7),
    set_unbound(S7, 0, S8),
    set_unbound(S8, 1, S9),
    cir_set_wire(S9, heap_top, 2, S10),
    % Two PDL entries so budgets 1/2/4 all see pending-PDL ticks.
    cir_get_table(S10, pdl_a1, A1s0),
    cir_get_table(S10, pdl_a2, A2s0),
    cir_get_table(S10, pdl_rem, Rems0),
    cir_list_replace(A1s0, 0, 0, A1s1),
    cir_list_replace(A2s0, 0, 1, A2s1),
    cir_list_replace(Rems0, 0, 1, Rems1),
    set_unbound(S10, 2, S11),
    set_unbound(S11, 3, S12),
    cir_set_wire(S12, heap_top, 4, S13),
    cir_list_replace(A1s1, 1, 2, A1s),
    cir_list_replace(A2s1, 1, 3, A2s),
    cir_list_replace(Rems1, 1, 1, Rems),
    cir_set_table(S13, pdl_a1, A1s, S14),
    cir_set_table(S14, pdl_a2, A2s, S15),
    cir_set_table(S15, pdl_rem, Rems, S16),
    cir_set_wire(S16, pdl_top, 2, State).

%% Early-halt variant of straight writes (1 put + proceed = 2 ticks).
capacity_workload(straight_writes_early_halt, Decls, State) :-
    CodeLen = 2, H = 4, R = 4,
    cir_step_decls(H, R, CodeLen, 64, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_decl_table(Decls, env_ce, MaxEnv, _),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    State0 = S6.put(deref_k, 8),
    cir_op_put_constant(PC),
    cir_op_proceed(PR),
    install_code(State0, [PC, PR], [42, 0], [0, 0], State).

%% Guard-rejection seed: one heap slot left, two put_constants queued.
capacity_workload(straight_writes_guard_reject, Decls, State) :-
    CodeLen = 3, H = 4, R = 4,
    cir_step_decls(H, R, CodeLen, 64, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_set_wire(S1, p, 0, S2),
    cir_set_wire(S2, done, 0, S3),
    cir_set_wire(S3, cp, CodeLen, S4),
    cir_decl_table(Decls, env_ce, MaxEnv, _),
    cir_set_wire(S4, e, MaxEnv, S5),
    cir_set_wire(S5, env_top, 0, S6),
    cir_set_wire(S6, heap_top, 3, S7),   % H-1 ⇒ bundle capacity guard fails
    State0 = S7.put(deref_k, 8),
    cir_op_put_constant(PC),
    cir_op_proceed(PR),
    install_code(State0, [PC, PC, PR], [1, 2, 0], [0, 1, 0], State).

%% Hard-coded expected executed PCs for nested_calls (independent oracle).
capacity_nested_expected_pcs([0, 1, 4, 5, 8, 6, 7, 2, 3]).

%% Collect P before each live ref_wam_step (trace of executed PCs).
capacity_nested_trace_pcs(State0, MaxTicks, PCs) :-
    capacity_nested_trace_pcs_(State0, MaxTicks, [], PCsRev),
    reverse(PCsRev, PCs).

capacity_nested_trace_pcs_(State0, Left, Acc, Acc) :-
    (Left =< 0 ; capacity_halted(State0)), !.
capacity_nested_trace_pcs_(State0, Left, Acc, PCs) :-
    Left > 0,
    \+ capacity_halted(State0),
    cir_get_wire(State0, p, P),
    ref_wam_step(State0, State1, _),
    Left1 is Left - 1,
    capacity_nested_trace_pcs_(State1, Left1, [P|Acc], PCs).

%% Assert hard-coded PC trace + final done/P/env_top after 9 ticks.
capacity_assert_nested_oracle(State0) :-
    capacity_nested_expected_pcs(Expected),
    capacity_nested_trace_pcs(State0, 9, GotPCs),
    GotPCs == Expected,
    capacity_oracle_ticks(State0, 9, Final, Ticks),
    Ticks =:= 9,
    cir_get_wire(Final, done, 1),
    cir_get_wire(Final, p, 9),
    cir_get_wire(Final, env_top, 0).

% =====================================================================
% Lowering / metrics
% =====================================================================

capacity_config_for(State0, Config) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    (   get_dict(deref_k, State0, K0) -> K = K0 ; K = 8 ),
    (   cir_decl_wire(Decls, pdl_top, _)
    ->  Compounds = 1
    ;   Compounds = 0
    ),
    Config0 = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R,
                     compounds: Compounds},
    cir_config_with_control(Config0, Config).

capacity_lower_serial(State0, Budget, Ops, Metrics) :-
    must_be(positive_integer, Budget),
    cir_state_decls(State0, Decls),
    (   capacity_serial_cache(Decls, Budget, Cached)
    ->  Metrics = Cached,
        % Reconstruct macro ops only when caller needs them; prefer compiled.
        (   get_dict(ops, Cached, Ops0)
        ->  Ops = Ops0
        ;   cir_decl_table(Decls, code_op, CodeLen, _),
            capacity_config_for(State0, Config),
            cir_lower_serial_n_step(Config, CodeLen, Budget, Ops)
        )
    ;   cir_decl_table(Decls, code_op, CodeLen, _),
        capacity_config_for(State0, Config),
        get_time(Tl0),
        cir_lower_serial_n_step(Config, CodeLen, Budget, Ops),
        get_time(Tl1),
        LowerMs is (Tl1 - Tl0) * 1000.0,
        get_time(Tc0),
        bundle_circuit_metrics(Decls, Ops, OpCount, Depth),
        cir_compile_ops(Decls, Ops, Compiled),
        get_time(Tc1),
        BackendCompileMs is (Tc1 - Tc0) * 1000.0,
        CombinedMs is LowerMs + BackendCompileMs,
        capacity_peak_state_size(Decls, PeakCells),
        Metrics = metrics{
            mode: serial_unroll,
            budget: Budget,
            op_count: OpCount,
            lowered_depth: Depth,
            peak_state_cells_static: PeakCells,
            % Legacy alias kept for dump consumers.
            peak_state_cells: PeakCells,
            lower_ms: LowerMs,
            backend_compile_ms: BackendCompileMs,
            % Legacy combined field (lower + Prolog compile).
            compile_ms: CombinedMs,
            compiled: Compiled,
            decls: Decls,
            ops: Ops
        },
        assertz(capacity_serial_cache(Decls, Budget, Metrics))
    ).

capacity_peak_state_size(decls(Tables, _Wires), Cells) :-
    foldl(capacity_table_size, Tables, 0, Cells).

capacity_table_size(state_table(_Name, size(N), _), Acc0, Acc) :-
    Acc is Acc0 + N.

% =====================================================================
% Oracle + runners (reference-tick accounting)
% =====================================================================

%% capacity_oracle_ticks(+State0, +Budget, -State, -TicksDone) is det.
%  Run exactly Budget ref_wam_step ticks (or stop counting once halted —
%  absorbing steps still execute for parity but TicksDone stops at halt).
capacity_oracle_ticks(State0, Budget, State, TicksDone) :-
    capacity_oracle_loop(State0, Budget, 0, State, TicksDone).

capacity_oracle_loop(State, 0, Done, State, Done) :- !.
capacity_oracle_loop(State0, Left, Done0, State, Done) :-
    Left > 0,
    (   capacity_halted(State0)
    ->  % Still step for absorbing parity when caller wants Budget steps;
        % but completed reference work is already Done0.
        ref_wam_step(State0, State1, _),
        Left1 is Left - 1,
        capacity_oracle_loop(State1, Left1, Done0, State, Done)
    ;   ref_wam_step(State0, State1, _),
        Left1 is Left - 1,
        Done1 is Done0 + 1,
        capacity_oracle_loop(State1, Left1, Done1, State, Done)
    ).

%% One compiled serial-unroll call of Budget ticks.
%% Tick columns:
%%   ticks_per_invocation — reference ticks completed in this one forward pass
%%   invocations — always 1 for a single serial call
%%   total_compiled_ticks — same as ticks_per_invocation here
%%   ticks_via_continuation / ticks_via_fallback — host-side remainders
capacity_run_serial_call(State0, Budget, State, Status, Split) :-
    capacity_lower_serial(State0, Budget, _Ops, Metrics),
    Compiled = Metrics.compiled,
    Decls = Metrics.decls,
    get_time(T0),
    cir_eval_compiled(Decls, Compiled, State0, State1),
    get_time(T1),
    WarmMs is (T1 - T0) * 1000.0,
    cir_get_status(State1, Status),
    capacity_oracle_ticks(State0, Budget, _Oracle, Inside),
    (   capacity_halted(State1)
    ->  Cont = 0
    ;   capacity_ticks_to_halt(State1, Cont)
    ),
    Split = split{
        ticks_per_invocation: Inside,
        invocations: 1,
        total_compiled_ticks: Inside,
        ticks_via_continuation: Cont,
        ticks_via_fallback: 0,
        % Legacy alias used by older dump/bench consumers.
        ticks_inside_call: Inside,
        warm_ms: WarmMs,
        metrics: Metrics
    },
    State = State1.

%% Guarded k=2 multipass within Budget (Prolog A15 only).
%% Each *compiled* parallel pass commits up to 2 ticks (ticks_per_invocation).
%% Fallback steps are host exact steps and go in ticks_via_fallback only —
%% they must not be counted as compiled-invocation ticks.
%% Example: three successful k=2 passes ⇒ per_inv=2, invocations=3,
%% total_compiled_ticks=6 (not "6 ticks in one forward pass").
capacity_run_bundle_window(State0, Budget, State, Status, Split) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, code_op, CodeLen, _),
    capacity_config_for(State0, Config),
    get_time(Tl0),
    cir_lower_bundle_k2_put_constant(Config, CodeLen, OpsPar),
    get_time(Tl1),
    LowerMs is (Tl1 - Tl0) * 1000.0,
    get_time(Tc0),
    bundle_circuit_metrics(Decls, OpsPar, OpCount, Depth),
    get_time(Tc1),
    BackendCompileMs is (Tc1 - Tc0) * 1000.0,
    CombinedMs is LowerMs + BackendCompileMs,
    capacity_peak_state_size(Decls, PeakCells),
    get_time(Tw0),
    capacity_bundle_loop(State0, Budget,
                         0, 0, 0, 0, 0,
                         State1, PerInv, Invocs, TotalComp, Fallback, ContAfter),
    get_time(Tw1),
    WarmMs is (Tw1 - Tw0) * 1000.0,
    cir_get_status(State1, Status),
    Metrics = metrics{
        mode: guarded_bundle_k2,
        budget: Budget,
        op_count: OpCount,
        lowered_depth: Depth,
        peak_state_cells_static: PeakCells,
        peak_state_cells: PeakCells,
        lower_ms: LowerMs,
        backend_compile_ms: BackendCompileMs,
        compile_ms: CombinedMs
    },
    Split = split{
        ticks_per_invocation: PerInv,
        invocations: Invocs,
        total_compiled_ticks: TotalComp,
        ticks_via_continuation: ContAfter,
        ticks_via_fallback: Fallback,
        ticks_inside_call: TotalComp,
        warm_ms: WarmMs,
        metrics: Metrics
    },
    State = State1.

%% Accumulators: PerInvAcc (max parallel steps/pass), Invocs, TotalComp, Fallback.
capacity_bundle_loop(State0, Budget,
                     Per0, Inv0, Tot0, Fb0, _C0,
                     State, PerInv, Invocs, TotalComp, Fb, Cont) :-
    (   Budget =< 0
    ->  State = State0, PerInv = Per0, Invocs = Inv0, TotalComp = Tot0, Fb = Fb0,
        ( capacity_halted(State0) -> Cont = 0
        ; capacity_ticks_to_halt(State0, Cont) )
    ;   capacity_halted(State0)
    ->  State = State0, PerInv = Per0, Invocs = Inv0, TotalComp = Tot0, Fb = Fb0,
        Cont = 0
    ;   bundle_run_pass(State0, Budget, State1, _Status, Info),
        Steps = Info.steps,
        Mode = Info.mode,
        (   Steps =:= 0
        ->  State = State1, PerInv = Per0, Invocs = Inv0, TotalComp = Tot0, Fb = Fb0,
            ( capacity_halted(State1) -> Cont = 0
            ; capacity_ticks_to_halt(State1, Cont) )
        ;   Left is Budget - Steps,
            (   Mode == parallel
            ->  Per1 is max(Per0, Steps),
                Inv1 is Inv0 + 1,
                Tot1 is Tot0 + Steps,
                Fb1 = Fb0
            ;   % Host fallback: exact 1-step, not a compiled invocation.
                Per1 = Per0,
                Inv1 = Inv0,
                Tot1 = Tot0,
                Fb1 is Fb0 + Steps
            ),
            capacity_bundle_loop(State1, Left,
                                 Per1, Inv1, Tot1, Fb1, 0,
                                 State, PerInv, Invocs, TotalComp, Fb, Cont)
        )
    ).

capacity_ticks_to_halt(State0, N) :-
    capacity_ticks_to_halt_(State0, 0, N).

capacity_ticks_to_halt_(State0, Acc, N) :-
    (   capacity_halted(State0)
    ->  N = Acc
    ;   Acc >= 64
    ->  N = Acc          % safety cap for reporting
    ;   ref_wam_step(State0, State1, _),
        Acc1 is Acc + 1,
        capacity_ticks_to_halt_(State1, Acc1, N)
    ).

capacity_halted(State) :-
    cir_get_wire(State, done, Done),
    cir_get_wire(State, fail, Fail),
    cir_get_wire(State, incomplete, Inc),
    (Done =:= 1 ; Fail =:= 1 ; Inc =:= 1).

capacity_tick_split(Split, PerInv, Rest) :-
    PerInv = Split.ticks_per_invocation,
    Rest = _{invocations: Split.invocations,
             total_compiled_ticks: Split.total_compiled_ticks,
             continuation: Split.ticks_via_continuation,
             fallback: Split.ticks_via_fallback}.

% =====================================================================
% Parity snapshot
% =====================================================================

capacity_snapshot(State, Snap) :-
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

capacity_states_equal(A, B) :-
    capacity_snapshot(A, Snap),
    capacity_snapshot(B, Snap).

% =====================================================================
% JSON export for NumPy / JAX / Handwired (serial unroll only)
% =====================================================================

capacity_export_serial_case(Name, State0, Budget, Case) :-
    cir_state_decls(State0, Decls),
    capacity_lower_serial(State0, Budget, Ops, Metrics),
    % Expected = oracle Budget ticks (full-state parity contract).
    capacity_oracle_ticks(State0, Budget, ExpectedState, Inside),
    cir_compile_ops(Decls, Ops, Compiled),
    cir_decls_to_json(Decls, DeclsJson),
    cir_state_to_json(State0, State0Json),
    cir_ops_to_json(Compiled, OpsJson),
    cir_state_to_json(ExpectedState, ExpectedJson),
    atom_string(Name, NameS),
    Peak = Metrics.peak_state_cells_static,
    Case = _{
        name: NameS,
        mode: "serial_unroll",
        budget: Budget,
        ticks_per_invocation_oracle: Inside,
        ticks_inside_call_oracle: Inside,
        invocations: 1,
        total_compiled_ticks_oracle: Inside,
        decls: DeclsJson,
        state0: State0Json,
        ops: OpsJson,
        expected: ExpectedJson,
        op_count: Metrics.op_count,
        lowered_depth: Metrics.lowered_depth,
        peak_state_cells_static: Peak,
        peak_state_cells: Peak,
        lower_ms: Metrics.lower_ms,
        backend_compile_ms: Metrics.backend_compile_ms,
        compile_ms: Metrics.compile_ms,
        bundling: "unsupported"
    }.

% =====================================================================
% Local helpers
% =====================================================================

install_code(State0, Op, A1, A2, State) :-
    cir_set_table(State0, code_op, Op, S1),
    cir_set_table(S1, code_a1, A1, S2),
    cir_set_table(S2, code_a2, A2, State).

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
