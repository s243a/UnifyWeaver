:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% A15 Slice 1 — standalone guarded k=2 put_constant bundle.
% Imports wam_circuit_ir read-only; does not edit the single-step IR.
%
% Contract (docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md):
%   - Bundle only two consecutive put_constant to distinct A registers
%     when every guard passes, deriving heap cells H0 and H0+1 from the
%     entry heap_top and advancing P by 2 on commit.
%   - Otherwise fall back to exactly one ref_wam_step/3 before committing
%     any bundle writes (never report incomplete from a rejected bundle).

:- module(wam_circuit_bundle, [
    bundle_k2_put_constant_guard/2,   % +State0, +Budget
    bundle_run_pass/5,                % +State0, +Budget, -State, -Status, -Info
    cir_lower_bundle_k2_put_constant/3, % +Config, +CodeLen, -Ops
    cir_lower_specialized_put_constant/3, % +Config, +CodeLen, -Ops
    cir_lower_serial_two_step/3,      % +Config, +CodeLen, -Ops
    cir_lower_serial_n_step/4,        % +Config, +CodeLen, +N, -Ops
    bundle_eval_parallel/3,           % +State0, -State, -Status
    bundle_eval_spec_single/3,        % +State0, -State, -Status
    bundle_eval_serial_two/3,         % +State0, -State, -Status
    specialized_put_constant_guard/1, % +State0
    bundle_circuit_metrics/4,         % +Decls, +Ops, -OpCount, -Depth
    bundle_compile_cached/4           % +Kind, +State0, -Decls, -Compiled
]).

:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(assoc)).
:- use_module(wam_circuit_ir).

% ---------------------------------------------------------------------------
% Guards (Prolog-side; fail closed → exact 1-step fallback)
% ---------------------------------------------------------------------------

%% bundle_k2_put_constant_guard(+State0, +Budget) is semidet.
%  Succeeds only when a parallel put_constant pair is safe to commit.
bundle_k2_put_constant_guard(State0, Budget) :-
    must_be(nonneg, Budget),
    Budget >= 2,
    cir_get_wire(State0, fail, Fail), Fail =:= 0,
    cir_get_wire(State0, incomplete, Inc), Inc =:= 0,
    cir_get_wire(State0, done, Done), Done =:= 0,
    cir_state_decls(State0, Decls),
    (   cir_decl_wire(Decls, pdl_top, _)
    ->  cir_get_wire(State0, pdl_top, PdlTop),
        PdlTop =:= 0
    ;   true
    ),
    cir_get_wire(State0, p, P),
    P >= 0,
    cir_get_table(State0, code_op, CodeOp),
    length(CodeOp, CodeLen),
    P1 is P + 1,
    P1 < CodeLen,
    nth0(P, CodeOp, Op0),
    nth0(P1, CodeOp, Op1),
    cir_op_put_constant(OPC),
    Op0 =:= OPC,
    Op1 =:= OPC,
    cir_get_table(State0, code_a2, CodeA2),
    nth0(P, CodeA2, Ai0),
    nth0(P1, CodeA2, Ai1),
    Ai0 =\= Ai1,
    cir_decl_table(Decls, reg_tag, ACount, _),
    cir_reg_x_base(XBase),
    % A-bank only, and in-range for the declared A-register file size
    % (ACount may be < XBase, so XBase alone is not enough).
    Ai0 >= 0, Ai0 < ACount, Ai0 < XBase,
    Ai1 >= 0, Ai1 < ACount, Ai1 < XBase,
    cir_get_wire(State0, heap_top, HT),
    HT >= 0,
    cir_decl_table(Decls, heap_tag, H, _),
    HT + 2 =< H.

%% specialized_put_constant_guard(+State0) is semidet.
%  One current put_constant to an in-range A register with heap capacity.
specialized_put_constant_guard(State0) :-
    cir_get_wire(State0, fail, Fail), Fail =:= 0,
    cir_get_wire(State0, incomplete, Inc), Inc =:= 0,
    cir_get_wire(State0, done, Done), Done =:= 0,
    cir_state_decls(State0, Decls),
    (   cir_decl_wire(Decls, pdl_top, _)
    ->  cir_get_wire(State0, pdl_top, PdlTop),
        PdlTop =:= 0
    ;   true
    ),
    cir_get_wire(State0, p, P),
    P >= 0,
    cir_get_table(State0, code_op, CodeOp),
    length(CodeOp, CodeLen),
    P < CodeLen,
    nth0(P, CodeOp, Op),
    cir_op_put_constant(OPC),
    Op =:= OPC,
    cir_get_table(State0, code_a2, CodeA2),
    nth0(P, CodeA2, Ai),
    cir_decl_table(Decls, reg_tag, ACount, _),
    cir_reg_x_base(XBase),
    Ai >= 0, Ai < ACount, Ai < XBase,
    cir_get_wire(State0, heap_top, HT),
    HT >= 0,
    cir_decl_table(Decls, heap_tag, H, _),
    HT + 1 =< H.

% ---------------------------------------------------------------------------
% Pass driver
% ---------------------------------------------------------------------------

%% bundle_run_pass(+State0, +Budget, -State, -Status, -Info) is det.
%  Info = info{mode:parallel|fallback, steps:1|2}.
%  When any guard fails, execute one exact ref_wam_step/3 (exact P rules).
bundle_run_pass(State0, Budget, State, Status, Info) :-
    must_be(nonneg, Budget),
    (   Budget =< 0
    ->  State = State0,
        cir_get_status(State0, Status),
        Info = info{mode:fallback, steps:0}
    ;   bundle_k2_put_constant_guard(State0, Budget)
    ->  bundle_eval_parallel(State0, State, Status),
        Info = info{mode:parallel, steps:2}
    ;   ref_wam_step(State0, State, Status),
        Info = info{mode:fallback, steps:1}
    ).

% ---------------------------------------------------------------------------
% Parallel k=2 put_constant circuit (assumes guards already passed)
% ---------------------------------------------------------------------------

%% cir_lower_bundle_k2_put_constant(+Config, +CodeLen, -Ops) is det.
%  Derives heap addresses H0=heap_top and H1=heap_top+1, writes both CON
%  cells and A-register REFs in one pass, advances heap_top by 2 and P by 2.
%  Only A-register targets are supported (Slice 1 Case A).
cir_lower_bundle_k2_put_constant(Config0, CodeLen, Ops) :-
    must_be(positive_integer, CodeLen),
    put_dict(code_len, Config0, CodeLen, Config1),
    cir_config_with_control(Config1, _Config),
    gensym(bk2_, Pref),
    atom_concat(Pref, '_h0', H0),
    atom_concat(Pref, '_h1', H1),
    atom_concat(Pref, '_p0', P0),
    atom_concat(Pref, '_p1', P1),
    atom_concat(Pref, '_c0', C0),
    atom_concat(Pref, '_c1', C1),
    atom_concat(Pref, '_ai0', Ai0),
    atom_concat(Pref, '_ai1', Ai1),
    atom_concat(Pref, '_sai0', SAi0),
    atom_concat(Pref, '_sai1', SAi1),
    atom_concat(Pref, '_pnext', PNext),
    cir_tag_ref(REF),
    cir_tag_con(CON),
    Ops = [
        affine(H0, 0, [1 * heap_top]),
        affine(H1, 1, [1 * heap_top]),
        affine(P0, 0, [1 * p]),
        affine(P1, 1, [1 * p]),
        index_read(C0, code_a1, P0),
        index_read(Ai0, code_a2, P0),
        index_read(C1, code_a1, P1),
        index_read(Ai1, code_a2, P1),
        % Both heap CON cells (independent addresses → parallelizable).
        table_write(heap_tag, H0, CON, 1),
        table_write(heap_val, H0, C0, 1),
        table_write(heap_tag, H1, CON, 1),
        table_write(heap_val, H1, C1, 1),
        % Distinct A-register REF bindings.
        select(SAi0, 1, Ai0, 0),
        select(SAi1, 1, Ai1, 0),
        table_write(reg_tag, SAi0, REF, 1),
        table_write(reg_val, SAi0, H0, 1),
        table_write(reg_tag, SAi1, REF, 1),
        table_write(reg_val, SAi1, H1, 1),
        affine(heap_top, 2, [1 * H0]),
        affine(PNext, 2, [1 * P0]),
        affine(p, 0, [1 * PNext])
    ].

%% cir_lower_specialized_put_constant(+Config, +CodeLen, -Ops) is det.
%  One put_constant at P: heap[HT]=CON(C), A=REF(HT), HT+=1, P+=1.
%  Isolates specialization savings from k=2 bundling in benchmarks.
cir_lower_specialized_put_constant(Config0, CodeLen, Ops) :-
    must_be(positive_integer, CodeLen),
    put_dict(code_len, Config0, CodeLen, Config1),
    cir_config_with_control(Config1, _Config),
    gensym(spc_, Pref),
    atom_concat(Pref, '_ht', HT),
    atom_concat(Pref, '_p0', P0),
    atom_concat(Pref, '_c', C),
    atom_concat(Pref, '_ai', Ai),
    atom_concat(Pref, '_sai', SAi),
    atom_concat(Pref, '_pnext', PNext),
    cir_tag_ref(REF),
    cir_tag_con(CON),
    Ops = [
        affine(HT, 0, [1 * heap_top]),
        affine(P0, 0, [1 * p]),
        index_read(C, code_a1, P0),
        index_read(Ai, code_a2, P0),
        table_write(heap_tag, HT, CON, 1),
        table_write(heap_val, HT, C, 1),
        select(SAi, 1, Ai, 0),
        table_write(reg_tag, SAi, REF, 1),
        table_write(reg_val, SAi, HT, 1),
        affine(heap_top, 1, [1 * HT]),
        affine(PNext, 1, [1 * P0]),
        affine(p, 0, [1 * PNext])
    ].

%% cir_lower_serial_two_step(+Config, +CodeLen, -Ops) is det.
%  Two single-step lowerings concatenated (true serial depth inside one pass).
cir_lower_serial_two_step(Config, CodeLen, Ops) :-
    cir_lower_serial_n_step(Config, CodeLen, 2, Ops).

%% cir_lower_serial_n_step(+Config, +CodeLen, +N, -Ops) is det.
%  Concatenate N single-step lowerings into one compiled call (serial
%  dependency depth). N is a positive integer (capacity budgets use 1/2/4/8).
%  Each step gets a fresh gensym prefix, so concatenated wires do not alias.
cir_lower_serial_n_step(Config, CodeLen, N, Ops) :-
    must_be(positive_integer, N),
    cir_lower_serial_n_acc(Config, CodeLen, N, [], Ops).

cir_lower_serial_n_acc(_Config, _CodeLen, 0, Acc, Acc) :- !.
cir_lower_serial_n_acc(Config, CodeLen, N, Acc, Ops) :-
    N > 0,
    cir_lower_step(Config, CodeLen, StepOps),
    append(Acc, StepOps, Acc1),
    N1 is N - 1,
    cir_lower_serial_n_acc(Config, CodeLen, N1, Acc1, Ops).

% ---------------------------------------------------------------------------
% Evaluators
% ---------------------------------------------------------------------------

bundle_eval_parallel(State0, State, Status) :-
    bundle_compile_cached(parallel, State0, Decls, Compiled),
    cir_eval_compiled(Decls, Compiled, State0, State),
    cir_get_status(State, Status).

bundle_eval_spec_single(State0, State, Status) :-
    bundle_compile_cached(spec_single, State0, Decls, Compiled),
    cir_eval_compiled(Decls, Compiled, State0, State),
    cir_get_status(State, Status).

bundle_eval_serial_two(State0, State, Status) :-
    bundle_compile_cached(serial2, State0, Decls, Compiled),
    cir_eval_compiled(Decls, Compiled, State0, State),
    cir_get_status(State, Status).

:- dynamic bundle_ops_cache/4. % Kind, Decls, Config, Compiled

%% bundle_compile_cached(+Kind, +State0, -Decls, -Compiled) is det.
%  Cache key is the full declarations and lowering Config (not just
%  H/R/CodeLen/K sizes), so PDL vs non-PDL layouts of the same size
%  never alias.
bundle_compile_cached(Kind, State0, Decls, Compiled) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_decl_table(Decls, code_op, CodeLen, _),
    (   get_dict(deref_k, State0, K0) -> K = K0 ; K = 8 ),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
    (   bundle_ops_cache(Kind, Decls, Config, Compiled)
    ->  true
    ;   (   Kind == parallel
        ->  cir_lower_bundle_k2_put_constant(Config, CodeLen, Ops)
        ;   Kind == spec_single
        ->  cir_lower_specialized_put_constant(Config, CodeLen, Ops)
        ;   Kind == serial2
        ->  cir_lower_serial_two_step(Config, CodeLen, Ops)
        ;   Kind == single
        ->  cir_lower_step(Config, CodeLen, Ops)
        ;   domain_error(bundle_kind, Kind)
        ),
        cir_compile_ops(Decls, Ops, Compiled),
        assertz(bundle_ops_cache(Kind, Decls, Config, Compiled))
    ).

% ---------------------------------------------------------------------------
% Circuit metrics (expanded op count + SSA critical-path depth)
% ---------------------------------------------------------------------------

%% bundle_circuit_metrics(+Decls, +Ops, -OpCount, -Depth) is det.
bundle_circuit_metrics(Decls, Ops, OpCount, Depth) :-
    cir_compile_ops(Decls, Ops, Compiled),
    length(Compiled, OpCount),
    circuit_ssa_depth(Compiled, Depth).

circuit_ssa_depth(Ops, Depth) :-
    empty_assoc(Empty),
    foldl(ssa_depth_op, Ops, Empty-0, _Final-Depth).

ssa_depth_op(Op, Map0-Max0, Map-Max) :-
    (   ssa_def_deps(Op, Out, Deps)
    ->  maplist(ssa_lookup_depth(Map0), Deps, DepDepths),
        (   DepDepths == [] -> DIn = 0 ; max_list(DepDepths, DIn) ),
        DOut is DIn + 1,
        put_assoc(Out, Map0, DOut, Map),
        Max is max(Max0, DOut)
    ;   Map = Map0,
        Max = Max0
    ).

ssa_lookup_depth(Map, Wire, D) :-
    (   get_assoc(Wire, Map, D0) -> D = D0 ; D = 0 ).

ssa_def_deps(boolean(Out, Expr), Out, Deps) :- !,
    expr_deps(Expr, Deps0),
    sort(Deps0, Deps).
ssa_def_deps(affine(Out, _Bias, Terms), Out, Deps) :- !,
    findall(W, member(_C * W, Terms), Deps0),
    sort(Deps0, Deps).
ssa_def_deps(select(Out, Cond, A, B), Out, Deps) :- !,
    flatten_deps([Cond, A, B], Deps).
ssa_def_deps(index_read(Out, _Table, Index), Out, Deps) :- !,
    flatten_deps([Index], Deps).
ssa_def_deps(reglu(Out, A, B), Out, Deps) :- !,
    flatten_deps([A, B], Deps).
ssa_def_deps(_, _, _) :- fail.

expr_deps(and(A, B), D) :- !, expr_deps(A, DA), expr_deps(B, DB), append(DA, DB, D).
expr_deps(or(A, B), D) :- !, expr_deps(A, DA), expr_deps(B, DB), append(DA, DB, D).
expr_deps(not(A), D) :- !, expr_deps(A, D).
expr_deps(eq(A, B), D) :- !, flatten_deps([A, B], D).
expr_deps(eq_round(A, B), D) :- !, flatten_deps([A, B], D).
expr_deps(lt(A, B), D) :- !, flatten_deps([A, B], D).
expr_deps(le(A, B), D) :- !, flatten_deps([A, B], D).
expr_deps(gt(A, B), D) :- !, flatten_deps([A, B], D).
expr_deps(ge(A, B), D) :- !, flatten_deps([A, B], D).
expr_deps(X, [X]) :- atom(X), !.
expr_deps(_, []).

flatten_deps(Items, Deps) :-
    findall(W,
            (   member(I, Items),
                (   atom(I) -> W = I
                ;   number(I) -> fail
                ;   expr_deps(I, Ws), member(W, Ws)
                )
            ),
            Deps0),
    sort(Deps0, Deps).
