:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR — Milestone 1 + 2a (step) + 2b (control) + 2c (compounds).
%
% Defines a minimal Circuit IR for lowering WAM steps into a fixed FP32
% DAG over tagged heap/register tables, plus a reference exact evaluator
% and lowerings for:
%   deref (bounded K), put_variable, put_value, put_constant,
%   get_constant, get_variable, get_value, unify_value, proceed,
%   call, execute, allocate, deallocate,
%   get/put_structure, get/put_list, unify_variable/constant,
%   set_variable/value/constant, and general unification via a PDL.
%
% Milestone 2a adds a step circuit that fetches the instruction at P from
% fixed code tables and runs Active-gated opcode branches, so inactive
% branches never raise fail/incomplete (e.g. from OOR index_read).
%
% Milestone 2b adds a program code table (transitive callees), cp / E /
% environment stack, and deterministic call/execute/allocate/deallocate
% with Y registers encoded in the existing get/put operand immediates
% (no separate *_y opcodes). Choice points remain unsupported (M2d).
%
% Milestone 2c adds compound terms (FUN tag, structure/list instructions,
% mode_read unify/set family) and general unification with a bounded PDL
% in step machines. M1 machines without pdl_top keep STR/LIS both-bound
% → incomplete.
%
% Semantics follow docs/proposals/WAM_CIRCUIT_IR_PROPOSAL.md (IR sketch,
% A3 centered-bin index_read via floor(i+0.5), A4 ok/fail/incomplete,
% A4/A13 exact-mode FP32 integer contract ±2^24).
%
% Exact mode (this evaluator): every wire value, every index, every
% affine term product, every ReGLU product, and every left-to-right
% affine partial sum (bias included) must be an integer in
% [-16777216, 16777216]. Violations raise domain_error rather than
% computing a value FP32 cannot represent exactly — so Prolog and
% NumPy float32 agree by construction regardless of summation order.
% Fractional index_read (floor(i+0.5) with non-integer i) belongs to
% smoothed mode (A3), not exact mode.
%
% Non-goals for this module: Handwired/JS emitter, JAX backends,
% Gaussian smoothing, embeddings, JSON-diff memory, quantifiers, learned
% search, choice points / trail. NumPy parity lives in
% wam_circuit_json.pl + wam_circuit_py/.

:- module(wam_circuit_ir, [
    % Tag / status constants
    cir_tag_ref/1,
    cir_tag_con/1,
    cir_tag_str/1,
    cir_tag_lis/1,
    cir_tag_fun/1,
    cir_status_ok/1,
    cir_status_fail/1,
    cir_status_incomplete/1,

    % Opcode constants (step circuit code table)
    cir_op_get_constant/1,
    cir_op_get_variable/1,
    cir_op_get_value/1,
    cir_op_put_variable/1,
    cir_op_unify_value/1,
    cir_op_proceed/1,
    cir_op_put_constant/1,
    cir_op_put_value/1,
    cir_op_call/1,
    cir_op_execute/1,
    cir_op_allocate/1,
    cir_op_deallocate/1,
    cir_op_get_structure/1,
    cir_op_get_list/1,
    cir_op_unify_variable/1,
    cir_op_unify_constant/1,
    cir_op_put_structure/1,
    cir_op_put_list/1,
    cir_op_set_variable/1,
    cir_op_set_value/1,
    cir_op_set_constant/1,

    % Register encoding (A plain; X = XBase+i; Y = YBase+i)
    cir_reg_x_base/1,             % -XBase (128)
    cir_reg_y_base/1,             % -YBase (256)
    cir_encode_reg/3,             % +Class(a|x|y), +Index0, -Enc
    cir_decode_reg/3,             % +Enc, -Class, -Index0

    % Declarations & default machine layout
    cir_default_decls/3,          % +HeapSize, +RegSize, -Decls
    cir_step_decls/5,             % +HeapSize, +RegSize, +CodeLen, +MaxImm, -Decls
    cir_step_decls/7,             % +H, +R, +CodeLen, +MaxImm, +MaxEnv, +MaxY, -Decls
    cir_step_decls/8,             % +H, +RA, +RX, +CodeLen, +MaxImm, +MaxEnv, +MaxY, -Decls
    cir_step_decls/10,            % +H,+RA,+RX,+CodeLen,+MaxImm,+MaxEnv,+MaxY,+MaxFunctors,+MaxPdl,-Decls
    cir_step_decls/11,            % ... +MaxNest, -Decls
    cir_decl_table/4,             % +Decls, ?Name, ?Size, ?Grid
    cir_decl_wire/3,              % +Decls, ?Name, ?Grid
    cir_config_with_control/2,    % +Config0, -Config (fill max_env/max_y/code_len/xreg_size/max_pdl/max_functors/max_nest)

    % Macro expansion
    cir_expand_ops/2,             % +Ops, -ExpandedOps
    cir_expand_op/2,              % +Op, -ExpandedOps

    % Exact FP32/reference evaluator
    cir_init_state/2,             % +Decls, -State
    cir_set_table/4,              % +State0, +Name, +Values, -State
    cir_set_wire/4,               % +State0, +Name, +Value, -State
    cir_get_table/3,              % +State, +Name, -Values
    cir_get_wire/3,               % +State, +Name, -Value
    cir_get_status/2,             % +State, -Status
    cir_state_decls/2,            % +State, -Decls  (recover decls from live state)
    cir_eval/3,                   % +Decls, +Ops, +State0, -State  (via cir_eval/4)
    cir_eval/4,                   % +Decls, +Ops, +State0, -State
    cir_compile_ops/3,            % +Decls, +Ops, -CompiledOps (expand+materialize once)
    cir_eval_compiled/4,          % +Decls, +CompiledOps, +State0, -State
    cir_round_index/2,            % +FloatIndex, -IntIndex  (floor(i+0.5); A3)
    cir_fp32_exact_int_max/1,     % -Max  (16777216 = 2^24)
    cir_check_exact_int/2,        % +Value, +Context  (exact-mode contract)
    cir_require_matching_deref_k/2, % +Config, +State (Config/State deref_k)

    % Lowerings (produce IR op lists; status is sticky incomplete/fail)
    cir_lower_deref/5,            % +K, +AddrIn, +AddrOut, +Active, -Ops
    cir_lower_put_variable/4,     % +Xn, +Ai, +Config, -Ops
    cir_lower_get_constant/4,     % +ConstId, +Ai, +Config, -Ops
    cir_lower_get_variable/4,     % +Xn, +Ai, +Config, -Ops
    cir_lower_get_value/4,        % +Xn, +Ai, +Config, -Ops
    cir_lower_unify_value/3,      % +Vn, +Config, -Ops
    cir_lower_proceed/1,          % -Ops

    % Wire-operand / Active-gated lowerings (step circuit branches)
    cir_lower_put_variable_w/5,   % +XnW, +AiW, +Active, +Config, -Ops
    cir_lower_put_value_w/5,      % +SrcW, +DstW, +Active, +Config, -Ops
    cir_lower_put_constant_w/5,   % +ConstW, +AiW, +Active, +Config, -Ops
    cir_lower_get_constant_w/5,   % +ConstW, +AiW, +Active, +Config, -Ops
    cir_lower_get_variable_w/5,   % +XnW, +AiW, +Active, +Config, -Ops
    cir_lower_get_value_w/5,      % +XnW, +AiW, +Active, +Config, -Ops
    cir_lower_unify_value_w/4,    % +VnW, +Active, +Config, -Ops
    cir_lower_proceed_w/3,        % +Active, +Config, -Ops
    cir_lower_call_w/4,           % +EntryW, +Active, +Config, -Ops
    cir_lower_execute_w/4,        % +EntryW, +Active, +Config, -Ops
    cir_lower_allocate_w/3,       % +Active, +Config, -Ops
    cir_lower_deallocate_w/3,     % +Active, +Config, -Ops
    cir_lower_get_structure_w/5,  % +FidW, +RegW, +Active, +Config, -Ops
    cir_lower_get_list_w/4,       % +RegW, +Active, +Config, -Ops
    cir_lower_put_structure_w/5,  % +FidW, +RegW, +Active, +Config, -Ops
    cir_lower_put_list_w/4,       % +RegW, +Active, +Config, -Ops
    cir_lower_unify_variable_w/4, % +RegW, +Active, +Config, -Ops
    cir_lower_unify_constant_w/4, % +ConstW, +Active, +Config, -Ops
    cir_lower_set_variable_w/4,   % +RegW, +Active, +Config, -Ops
    cir_lower_set_value_w/4,      % +RegW, +Active, +Config, -Ops
    cir_lower_set_constant_w/4,   % +ConstW, +Active, +Config, -Ops

    % Step circuit (fetch at P + gated opcode branches)
    cir_lower_step/3,             % +Config, +CodeLen, -Ops
    cir_run_step/3,               % +State0, -State, -Status
    cir_run_step_ops/4,           % +Decls, +OpsOrCompiled, +State0, -State
    cir_run_steps/4,              % +State0, +MaxSteps, -State, -Status
    cir_run_steps_ops/5,          % +Decls, +Ops, +State0, +MaxSteps, -State

    % High-level instruction runners (lower + expand + eval)
    cir_run_deref/5,              % +K, +State0, +Addr, -State, -Result
    cir_run_put_variable/5,       % +Xn, +Ai, +State0, -State, -Status
    cir_run_get_constant/5,       % +ConstId, +Ai, +State0, -State, -Status
    cir_run_get_variable/5,       % +Xn, +Ai, +State0, -State, -Status
    cir_run_get_value/5,          % +Xn, +Ai, +State0, -State, -Status
    cir_run_unify_value/4,        % +Vn, +State0, -State, -Status
    cir_run_proceed/3,            % +State0, -State, -Status
    cir_run_get_structure/5,      % +Fid, +Reg, +State0, -State, -Status
    cir_run_get_list/4,           % +Reg, +State0, -State, -Status
    cir_run_put_structure/5,      % +Fid, +Reg, +State0, -State, -Status
    cir_run_put_list/4,           % +Reg, +State0, -State, -Status
    cir_run_unify_variable/4,     % +Reg, +State0, -State, -Status
    cir_run_unify_constant/4,     % +ConstId, +State0, -State, -Status
    cir_run_set_variable/4,       % +Reg, +State0, -State, -Status
    cir_run_set_value/4,          % +Reg, +State0, -State, -Status
    cir_run_set_constant/4,       % +ConstId, +State0, -State, -Status

    % Reference WAM (same table encoding) for parity tests
    ref_wam_deref/5,              % +K, +State0, +Addr, -State, -Result
    ref_wam_put_variable/5,       % +Xn, +Ai, +State0, -State, -Status
    ref_wam_get_constant/5,       % +ConstId, +Ai, +State0, -State, -Status
    ref_wam_get_variable/5,       % +Xn, +Ai, +State0, -State, -Status
    ref_wam_get_value/5,          % +Xn, +Ai, +State0, -State, -Status
    ref_wam_unify_value/4,        % +Vn, +State0, -State, -Status
    ref_wam_proceed/3,            % +State0, -State, -Status
    ref_wam_get_structure/5,      % +Fid, +Reg, +State0, -State, -Status
    ref_wam_get_list/4,           % +Reg, +State0, -State, -Status
    ref_wam_put_structure/5,      % +Fid, +Reg, +State0, -State, -Status
    ref_wam_put_list/4,           % +Reg, +State0, -State, -Status
    ref_wam_unify_variable/4,     % +Reg, +State0, -State, -Status
    ref_wam_unify_constant/4,     % +ConstId, +State0, -State, -Status
    ref_wam_set_variable/4,       % +Reg, +State0, -State, -Status
    ref_wam_set_value/4,          % +Reg, +State0, -State, -Status
    ref_wam_set_constant/4,       % +ConstId, +State0, -State, -Status
    ref_wam_unify_addrs/7,        % +Config, +State0, +A1, +A2, +Adv, -State, -Status
    ref_wam_step/3                % +State0, -State, -Status
]).

:- use_module(library(lists)).
:- use_module(library(error)).

% ---------------------------------------------------------------------------
% Constants (proposal tag encoding + A4 status)
% ---------------------------------------------------------------------------

cir_tag_ref(0).
cir_tag_con(1).
cir_tag_str(2).
cir_tag_lis(3).
cir_tag_fun(4).

cir_status_ok(ok).
cir_status_fail(fail).
cir_status_incomplete(incomplete).

% Step-circuit opcode encoding (code_op table).
cir_op_get_constant(1).
cir_op_get_variable(2).
cir_op_get_value(3).
cir_op_put_variable(4).
cir_op_unify_value(5).
cir_op_proceed(6).
cir_op_put_constant(7).
cir_op_put_value(8).
cir_op_call(9).
cir_op_execute(10).
cir_op_allocate(11).
cir_op_deallocate(12).
cir_op_get_structure(13).
cir_op_get_list(14).
cir_op_unify_variable(15).
cir_op_unify_constant(16).
cir_op_put_structure(17).
cir_op_put_list(18).
cir_op_set_variable(19).
cir_op_set_value(20).
cir_op_set_constant(21).

%% Register class encoding in code_a1/a2 immediates (UnifyWeaver WAM):
%%   A: plain 0-based index in [0, XBase)
%%   X: Enc = XBase + Index
%%   Y: Enc = YBase + Index
%% Matches the separate A/X banks used by the WAM compiler / runtimes
%% (A and X are NOT the same register file).
cir_reg_x_base(128).
cir_reg_y_base(256).

cir_encode_reg(a, Index, Index) :-
    must_be(nonneg, Index).
cir_encode_reg(x, Index, Enc) :-
    must_be(nonneg, Index),
    cir_reg_x_base(XBase),
    Enc is XBase + Index.
cir_encode_reg(y, Index, Enc) :-
    must_be(nonneg, Index),
    cir_reg_y_base(YBase),
    Enc is YBase + Index.

cir_decode_reg(Enc, y, Index) :-
    integer(Enc),
    cir_reg_y_base(YBase),
    Enc >= YBase, !,
    Index is Enc - YBase.
cir_decode_reg(Enc, x, Index) :-
    integer(Enc),
    cir_reg_x_base(XBase),
    Enc >= XBase, !,
    Index is Enc - XBase.
cir_decode_reg(Enc, a, Enc) :-
    integer(Enc),
    Enc >= 0,
    cir_reg_x_base(XBase),
    Enc < XBase.

% ---------------------------------------------------------------------------
% Declarations
%
% Decls = decls(Tables, Wires)
%   Tables = [state_table(Name, size(N), grid(Lo,Hi)), ...]
%   Wires  = [state_wire(Name, grid(Lo,Hi)), ...]
% ---------------------------------------------------------------------------

%% cir_default_decls(+HeapSize, +RegSize, -Decls) is det.
%  Standard WAM working-memory layout from the proposal IR sketch, plus
%  heap_top / struct_ptr (S) / incomplete sticky flag for A4.
%  struct_ptr shares grid(0, H) with heap_top so advancing S past the
%  last live cell (to H) is in-bounds.
cir_default_decls(H, R, decls(Tables, Wires)) :-
    must_be(positive_integer, H),
    must_be(positive_integer, R),
    MaxAtom is 1_000_000,
    Tables = [
        state_table(heap_tag, size(H), grid(0, 4)),
        state_table(heap_val, size(H), grid(0, MaxAtom)),
        state_table(reg_tag,  size(R), grid(0, 4)),
        state_table(reg_val,  size(R), grid(0, MaxAtom))
    ],
    Wires = [
        state_wire(fail,       grid(0, 1)),
        state_wire(incomplete, grid(0, 1)),
        state_wire(heap_top,   grid(0, H)),
        state_wire(struct_ptr, grid(0, H)),
        state_wire(mode_read,  grid(0, 1))   % 1 = read, 0 = write
    ].

%% cir_step_decls(+HeapSize, +RegSize, +CodeLen, +MaxImm, -Decls) is det.
%  Milestone 2a/2b/2c layout with default environment, X-regs, functors, PDL,
%  and structure-context nest stack (MaxNest=8).
cir_step_decls(H, R, CodeLen, MaxImm, Decls) :-
    cir_step_decls(H, R, R, CodeLen, MaxImm, 8, 4, 16, 16, 8, Decls).

%% cir_step_decls(+H, +R, +CodeLen, +MaxImm, +MaxEnv, +MaxY, -Decls) is det.
%  Convenience: X-register file sized like the A-register file.
cir_step_decls(H, R, CodeLen, MaxImm, MaxEnv, MaxY, Decls) :-
    cir_step_decls(H, R, R, CodeLen, MaxImm, MaxEnv, MaxY, 16, 16, 8, Decls).

%% cir_step_decls(+H, +RA, +RX, +CodeLen, +MaxImm, +MaxEnv, +MaxY, -Decls)
%  Backward-compatible wrapper: MaxFunctors=16, MaxPdl=16, MaxNest=8.
cir_step_decls(H, RA, RX, CodeLen, MaxImm, MaxEnv, MaxY, Decls) :-
    cir_step_decls(H, RA, RX, CodeLen, MaxImm, MaxEnv, MaxY, 16, 16, 8, Decls).

%% cir_step_decls(+H,+RA,+RX,+CodeLen,+MaxImm,+MaxEnv,+MaxY,+MaxFunctors,+MaxPdl,-Decls)
%  Backward-compatible wrapper: MaxNest=8.
cir_step_decls(H, RA, RX, CodeLen, MaxImm, MaxEnv, MaxY, MaxFunctors, MaxPdl, Decls) :-
    cir_step_decls(H, RA, RX, CodeLen, MaxImm, MaxEnv, MaxY, MaxFunctors, MaxPdl, 8, Decls).

%% cir_step_decls(+H,+RA,+RX,+CodeLen,+MaxImm,+MaxEnv,+MaxY,+MaxFunctors,+MaxPdl,+MaxNest,-Decls)
%  Working memory + separate A/X register files + code tables + P/done/cp
%  + environment stack + read-only functor_arity + PDL + structure nest stack.
%  E = MaxEnv is the null-environment sentinel. CodeLen is the top-level
%  return sentinel for cp / proceed. MaxOp includes compound opcodes through
%  set_constant. MaxNest bounds nested get/put_structure|list contexts.
cir_step_decls(H, RA, RX, CodeLen, MaxImm, MaxEnv, MaxY, MaxFunctors, MaxPdl, MaxNest,
               decls(Tables, Wires)) :-
    must_be(positive_integer, H),
    must_be(positive_integer, RA),
    must_be(positive_integer, RX),
    must_be(positive_integer, CodeLen),
    must_be(nonneg, MaxImm),
    must_be(positive_integer, MaxEnv),
    must_be(positive_integer, MaxY),
    must_be(positive_integer, MaxFunctors),
    must_be(positive_integer, MaxPdl),
    must_be(positive_integer, MaxNest),
    MaxAtom is 1_000_000,
    ImmHi is max(MaxImm, MaxAtom),
    cir_op_set_constant(MaxOp),
    EnvYSize is MaxEnv * MaxY,
    Tables = [
        state_table(heap_tag, size(H), grid(0, 4)),
        state_table(heap_val, size(H), grid(0, MaxAtom)),
        state_table(reg_tag,  size(RA), grid(0, 4)),
        state_table(reg_val,  size(RA), grid(0, MaxAtom)),
        state_table(xreg_tag, size(RX), grid(0, 4)),
        state_table(xreg_val, size(RX), grid(0, MaxAtom)),
        state_table(code_op,  size(CodeLen), grid(0, MaxOp)),
        state_table(code_a1,  size(CodeLen), grid(0, ImmHi)),
        state_table(code_a2,  size(CodeLen), grid(0, ImmHi)),
        state_table(env_ce,   size(MaxEnv), grid(0, MaxEnv)),
        state_table(env_cp,   size(MaxEnv), grid(0, CodeLen)),
        state_table(env_y_tag, size(EnvYSize), grid(0, 4)),
        state_table(env_y_val, size(EnvYSize), grid(0, MaxAtom)),
        state_table(functor_arity, size(MaxFunctors), grid(0, MaxAtom)),
        state_table(pdl_a1, size(MaxPdl), grid(0, H)),
        state_table(pdl_a2, size(MaxPdl), grid(0, H)),
        state_table(pdl_rem, size(MaxPdl), grid(0, MaxAtom)),
        state_table(struct_s_stack, size(MaxNest), grid(0, H)),
        state_table(struct_rem_stack, size(MaxNest), grid(0, MaxAtom))
    ],
    Wires = [
        state_wire(fail,       grid(0, 1)),
        state_wire(incomplete, grid(0, 1)),
        state_wire(heap_top,   grid(0, H)),
        state_wire(struct_ptr, grid(0, H)),
        state_wire(mode_read,  grid(0, 1)),
        state_wire(p,          grid(0, CodeLen)),
        state_wire(done,       grid(0, 1)),
        state_wire(cp,         grid(0, CodeLen)),
        state_wire(e,          grid(0, MaxEnv)),
        state_wire(env_top,    grid(0, MaxEnv)),
        state_wire(pdl_top,    grid(0, MaxPdl)),
        state_wire(struct_rem, grid(0, MaxAtom)),
        state_wire(struct_sp,  grid(0, MaxNest))
    ].

cir_decl_table(decls(Tables, _), Name, Size, Grid) :-
    memberchk(state_table(Name, size(Size), Grid), Tables).

cir_decl_wire(decls(_, Wires), Name, Grid) :-
    memberchk(state_wire(Name, Grid), Wires).

% ---------------------------------------------------------------------------
% Macro expansion — select/4, table_write/5, unroll/5 → primitives
% ---------------------------------------------------------------------------

%% cir_expand_ops(+Ops, -Expanded) is det.
%  Recursively expand macros until no select/4 or unroll/5 remain.
%  table_write/4 markers are kept for later size-aware materialization.
cir_expand_ops(Ops, Expanded) :-
    maplist(cir_expand_op, Ops, Nested),
    append(Nested, Flat),
    (   cir_ops_need_reexpand(Flat)
    ->  cir_expand_ops(Flat, Expanded)
    ;   Expanded = Flat
    ).

cir_ops_need_reexpand(Ops) :-
    member(Op, Ops),
    cir_is_expandable_macro(Op),
    !.

cir_is_expandable_macro(select(_, _, _, _)).
cir_is_expandable_macro(unroll(_, _, _, _)).

%% cir_expand_op(+Op, -ExpandedList) is det.
cir_expand_op(select(Out, Cond, Then, Else), Expanded) :- !,
    gensym(sel_, Pref),
    atom_concat(Pref, '_neg', NegCond),
    atom_concat(Pref, '_t1', T1),
    atom_concat(Pref, '_t2', T2),
    % Out = Cond*Then + (1-Cond)*Else
    Expanded = [
        affine(NegCond, 1, [-1 * Cond]),
        reglu(T1, Cond, Then),
        reglu(T2, NegCond, Else),
        affine(Out, 0, [1 * T1, 1 * T2])
    ].
cir_expand_op(table_write(Table, Index, Value, Enable), Expanded) :- !,
    % Masked write: slot i updated when Enable * (Index == i).
    % Expanded later against a concrete table size during evaluation.
    Expanded = [table_write(Table, Index, Value, Enable)].
cir_expand_op(unroll(K, StepName, In, Out), Expanded) :- !,
    gensym(unroll_, Pref),
    cir_expand_unroll(K, StepName, Pref, In, Out, Expanded).
cir_expand_op(Op, [Op]).

%% unroll/5 expands by instantiating named step macros.
%% Currently supports step_deref (one hop) used by lowerings.
cir_expand_unroll(K, step_deref, Pref, In, Out, Expanded) :-
    K >= 1, !,
    cir_unroll_deref_steps(K, 0, Pref, In, Out, Expanded).
cir_expand_unroll(0, _, _, In, In, []) :- !.
cir_expand_unroll(K, Step, _, _, _, _) :-
    domain_error(unroll_step(K, Step), cir_expand_unroll/6).

cir_unroll_deref_steps(0, _, _, Addr, Addr, []) :- !.
cir_unroll_deref_steps(K, I0, Pref0, AddrIn, AddrOut, Ops) :-
    K > 0,
    atomic_list_concat([Pref0, '_d', I0], Pref),
    atom_concat(Pref, '_tag', Tag),
    atom_concat(Pref, '_val', Val),
    atom_concat(Pref, '_isref', IsRef),
    atom_concat(Pref, '_notself', NotSelf),
    atom_concat(Pref, '_follow', Follow),
    atom_concat(Pref, '_inrange', InRange),
    atom_concat(Pref, '_inc', IncNext),
    I1 is I0 + 1,
    K1 is K - 1,
    (   K1 =:= 0
    ->  AddrNext = AddrOut
    ;   atom_concat(Pref, '_addr', AddrNext)
    ),
    Step = [
        % Bounds check against heap_top (live size), sticky incomplete.
        boolean(InRange, and(ge(AddrIn, 0), lt(AddrIn, heap_top))),
        index_read(Tag, heap_tag, AddrIn),
        index_read(Val, heap_val, AddrIn),
        boolean(IsRef, eq(Tag, 0)),
        boolean(NotSelf, neq(Val, AddrIn)),
        % Do not follow when out of range (A4); stay put and raise incomplete.
        boolean(Follow, and(InRange, and(IsRef, NotSelf))),
        select(AddrNext, Follow, Val, AddrIn),
        % Absorbing halt: do not raise incomplete when fail is already set.
        boolean(IncNext, or(incomplete, and(not(fail), not(InRange)))),
        affine(incomplete, 0, [1 * IncNext])
    ],
    cir_unroll_deref_steps(K1, I1, Pref0, AddrNext, AddrOut, Rest),
    append(Step, Rest, Ops).

% ---------------------------------------------------------------------------
% State representation
%
% State = cir_state{
%   tables: Dict Name -> list(number),
%   wires:  Dict Name -> number,
%   status: ok | fail | incomplete,
%   grids:  Dict Name -> grid(Lo,Hi)   % tables and wires
% }
% ---------------------------------------------------------------------------

cir_init_state(decls(Tables, Wires), State) :-
    maplist(cir_init_table, Tables, TablePairs, GridPairsT),
    maplist(cir_init_wire, Wires, WirePairs, GridPairsW),
    append(GridPairsT, GridPairsW, GridPairs),
    dict_create(TDict, tables, TablePairs),
    dict_create(WDict, wires, WirePairs),
    dict_create(GDict, grids, GridPairs),
    State = cir_state{
        tables: TDict,
        wires: WDict,
        status: ok,
        grids: GDict
    }.

cir_init_table(state_table(Name, size(N), Grid), Name-Zeros, Name-Grid) :-
    length(Zeros, N),
    maplist(=(0), Zeros).

%% Control sentinels: cp defaults to CodeLen (top-level return), E defaults
%% to MaxEnv (null environment). Other wires start at 0.
cir_init_wire(state_wire(cp, grid(Lo, Hi)), cp-Hi, cp-grid(Lo, Hi)) :- !.
cir_init_wire(state_wire(e, grid(Lo, Hi)), e-Hi, e-grid(Lo, Hi)) :- !.
cir_init_wire(state_wire(Name, Grid), Name-0, Name-Grid).

cir_set_table(State0, Name, Values, State) :-
    must_be(list, Values),
    Tables0 = State0.tables,
    (   get_dict(Name, Tables0, Old)
    ->  length(Old, N),
        length(Values, N)
    ;   existence_error(circuit_table, Name)
    ),
    get_dict(Name, State0.grids, Grid),
    maplist(cir_check_grid_value(Name, Grid), Values),
    put_dict(Name, Tables0, Values, Tables),
    State = State0.put(tables, Tables).

cir_set_wire(State0, Name, Value, State) :-
    Wires0 = State0.wires,
    (   get_dict(Name, Wires0, _)
    ->  true
    ;   existence_error(circuit_wire, Name)
    ),
    get_dict(Name, State0.grids, Grid),
    cir_check_grid_value(Name, Grid, Value),
    put_dict(Name, Wires0, Value, Wires),
    State = State0.put(wires, Wires).

%% cir_check_grid_value(+Name, +grid(Lo,Hi), +Value) is det.
%  Throws domain_error when Value is outside the declared integer grid.
%  Also enforces the exact-mode FP32 integer contract (A4/A13).
cir_check_grid_value(Name, grid(Lo, Hi), Value) :-
    cir_check_exact_int(Value, grid(Name)),
    (   number(Value), Value >= Lo, Value =< Hi
    ->  true
    ;   domain_error(grid(Name, Lo, Hi), Value)
    ).

%% cir_fp32_exact_int_max(-Max) is det.
%  Largest magnitude integer exactly representable in IEEE float32 (2^24).
cir_fp32_exact_int_max(16777216).

%% cir_check_exact_int(+Value, +Context) is det.
%  Exact-mode arithmetic contract (A4/A13): Value must be an integer in
%  [-2^24, 2^24]. Raises domain_error(fp32_exact_int(Context), Value)
%  otherwise — including non-integers (Case A) and intermediates that
%  FP32 cannot represent exactly (Case B).
cir_check_exact_int(Value, Context) :-
    cir_fp32_exact_int_max(Max),
    (   number(Value),
        Value =:= floor(Value),
        Value >= -Max,
        Value =< Max
    ->  true
    ;   domain_error(fp32_exact_int(Context), Value)
    ).

cir_get_table(State, Name, Values) :-
    get_dict(Name, State.tables, Values).

cir_get_wire(State, Name, Value) :-
    get_dict(Name, State.wires, Value).

cir_get_status(State, Status) :-
    Status = State.status.

% ---------------------------------------------------------------------------
% Index rounding (A3): smoothed / centered-bin read at floor(i + 0.5)
% Exact mode requires integer indices (cir_check_exact_int); this helper
% remains for A3 documentation and smoothed-mode backends.
% ---------------------------------------------------------------------------

cir_round_index(I, Idx) :-
    (   number(I), I =:= floor(I)
    ->  Idx is integer(I)          % exact mode: an integer index is used as is
    ;   Idx is floor(I + 0.5)      % smoothed mode (A3)
    ).

% ---------------------------------------------------------------------------
% Exact evaluator
% ---------------------------------------------------------------------------

%% cir_eval(+Decls, +Ops, +State0, -State) is det.
%  SSA env is per-evaluation only: a prior cir_eval's affine/boolean
%  temps (including shadows of state wires like incomplete/fail) must
%  not override the declared wires on entry.
cir_eval(Decls, Ops, State0, State) :-
    cir_compile_ops(Decls, Ops, Compiled),
    cir_eval_compiled(Decls, Compiled, State0, State).

%% cir_compile_ops(+Decls, +Ops, -Compiled) is det.
%  Fully expand macros (select/unroll) and materialize table_write markers
%  into per-slot primitives (boolean/reglu/affine/index_read/slot_assign).
%  Used by the step runner (reuse across ticks) and by JSON export so NumPy
%  (and later JAX) see the same flat op list the Prolog evaluator runs.
%  Formerly also exported as cir_prepare_ops/3 (#4414); unified here.
cir_compile_ops(Decls, Ops, Compiled) :-
    cir_expand_ops(Ops, Expanded0),
    cir_materialize_writes(Decls, Expanded0, Compiled).

%% cir_eval_compiled(+Decls, +CompiledOps, +State0, -State) is det.
%  Evaluate already-expanded/materialized ops (no further gensym).
cir_eval_compiled(Decls, CompiledOps, State0, State) :-
    cir_reset_env(State0, StateClean),
    cir_eval_ops(Decls, CompiledOps, StateClean, State1),
    cir_finalize_status(State1, State).

cir_reset_env(State0, State) :-
    (   del_dict(env, State0, _, State)
    ->  true
    ;   State = State0
    ).

%% Convenience: cir_eval/3 uses empty decls lookup from state grids only.
cir_eval(Ops, State0, State) :-
    cir_eval(decls([], []), Ops, State0, State).

cir_materialize_writes(Decls, Ops0, Ops) :-
    maplist(cir_materialize_op(Decls), Ops0, Nested),
    append(Nested, Ops).

cir_materialize_op(Decls, table_write(Table, Index, Value, Enable), Expanded) :- !,
    cir_table_size(Decls, Table, N),
    Max is N - 1,
    gensym(tw_, WriteId),
    findall(
        Op,
        (   between(0, Max, I0),
            cir_write_slot_ops(WriteId, Table, Index, Value, Enable, I0, OpList),
            member(Op, OpList)
        ),
        Expanded
    ).
cir_materialize_op(_, Op, [Op]).

cir_table_size(decls(Tables, _), Name, N) :-
    memberchk(state_table(Name, size(N), _), Tables), !.
cir_table_size(_, Name, _) :-
    existence_error(circuit_table, Name).

%% Per-slot masked write expansion:
%%   match_i = (floor(Index+0.5) == i) as boolean  (A3 centered bins)
%%   do_i    = Enable * match_i
%%   new_i   = do_i * Value + (1-do_i) * old_i
cir_write_slot_ops(WriteId, Table, Index, Value, Enable, I, [
        boolean(Match, eq_round(Index, I)),
        reglu(Do, Enable, Match),
        affine(NegDo, 1, [-1 * Do]),
        index_read(Old, Table, I),
        reglu(TNew, Do, Value),
        reglu(TKeep, NegDo, Old),
        affine(New, 0, [1 * TNew, 1 * TKeep]),
        slot_assign(Table, I, New)
    ]) :-
    atomic_list_concat([WriteId, '_', Table, '_', I], Pref),
    atom_concat(Pref, '_match', Match),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_neg', NegDo),
    atom_concat(Pref, '_old', Old),
    atom_concat(Pref, '_tnew', TNew),
    atom_concat(Pref, '_tkeep', TKeep),
    atom_concat(Pref, '_new', New).

cir_eval_ops(_, [], State, State) :- !.
cir_eval_ops(Decls, [Op|Ops], State0, State) :-
    cir_eval_one(Decls, Op, State0, State1),
    cir_eval_ops(Decls, Ops, State1, State).

%% Local environment for SSA wire names produced during evaluation.
%% Stored in state as env dict (not part of declared state wires).
cir_ensure_env(State0, State) :-
    (   get_dict(env, State0, _)
    ->  State = State0
    ;   dict_create(Env, env, []),
        State = State0.put(env, Env)
    ).

cir_bind(State0, Name, Value, State) :-
    cir_ensure_env(State0, S1),
    put_dict(Name, S1.env, Value, Env),
    State = S1.put(env, Env).

%% Declared state wires are authoritative within an evaluation: they are
%% read before the SSA env, so a wire updated outside cir_bind (for
%% example incomplete, set by an out-of-range index_read) is never shadowed
%% by a stale temporary of the same name.
cir_lookup(State, Name, Value) :-
    atom(Name),
    (   get_dict(Name, State.wires, Value)
    ->  true
    ;   get_dict(env, State, Env), get_dict(Name, Env, Value)
    ->  true
    ;   existence_error(circuit_name, Name)
    ), !.
cir_lookup(_, Number, Number) :-
    number(Number), !.
cir_lookup(_, Name, _) :-
    existence_error(circuit_name, Name).

cir_eval_one(_Decls, affine(Out, Bias, Terms), State0, State) :- !,
    % Left-to-right from bias: check bias, each product, each partial sum.
    cir_check_exact_int(Bias, affine_bias(Out)),
    cir_eval_affine_ltr(Terms, State0, Out, Bias, Val),
    cir_bind(State0, Out, Val, State1),
    cir_maybe_store_wire(Out, Val, State1, State).
cir_eval_one(_, reglu(Out, Gate, Val), State0, State) :- !,
    cir_lookup(State0, Gate, G),
    cir_lookup(State0, Val, V),
    cir_check_exact_int(G, reglu_gate(Out)),
    cir_check_exact_int(V, reglu_val(Out)),
    (   G > 0
    ->  R is G * V,
        cir_check_exact_int(R, reglu_product(Out))
    ;   R = 0
    ),
    cir_bind(State0, Out, R, State1),
    cir_maybe_store_wire(Out, R, State1, State).
cir_eval_one(_, boolean(Out, Expr), State0, State) :- !,
    cir_eval_bool(Expr, State0, B0, State0, State1),
    (   B0 =:= 1 -> B = 1 ; B = 0 ),
    cir_bind(State1, Out, B, State2),
    cir_maybe_store_wire(Out, B, State2, State).
cir_eval_one(_Decls, index_read(Out, Table, Index), State0, State) :- !,
    cir_lookup(State0, Index, IRaw),
    % Exact mode: non-integer indices are a contract violation (Case A).
    % floor(i+0.5) with fractional i is smoothed mode (A3), not exact.
    cir_check_exact_int(IRaw, index_read(Index)),
    cir_round_index(IRaw, Idx),
    cir_get_table(State0, Table, Values),
    length(Values, N),
    cir_get_wire(State0, fail, Fail0),
    (   Idx >= 0, Idx < N
    ->  nth0(Idx, Values, Val0),
        cir_check_exact_int(Val0, index_read_value(Table)),
        Val = Val0,
        Incomplete = 0
    ;   % A4: out-of-range is incomplete, not clamp/zero.
        % Absorbing halt: do not raise incomplete when already failed.
        Val = 0,
        (   Fail0 =:= 1 -> Incomplete = 0 ; Incomplete = 1 )
    ),
    cir_bind(State0, Out, Val, State1),
    (   Incomplete =:= 1
    ->  cir_set_incomplete(State1, State2)
    ;   State2 = State1
    ),
    cir_maybe_store_wire(Out, Val, State2, State).
cir_eval_one(_, param(Out, Init, _Frozen), State0, State) :- !,
    cir_check_exact_int(Init, param(Out)),
    cir_bind(State0, Out, Init, State1),
    cir_maybe_store_wire(Out, Init, State1, State).
cir_eval_one(_, slot_assign(Table, I, NewName), State0, State) :- !,
    cir_lookup(State0, NewName, NewVal),
    get_dict(Table, State0.grids, Grid),
    cir_check_grid_value(Table, Grid, NewVal),
    cir_get_table(State0, Table, Values0),
    cir_list_set(Values0, I, NewVal, Values),
    cir_set_table(State0, Table, Values, State).
cir_eval_one(Decls, select(Out, Cond, Then, Else), State0, State) :- !,
    % Defensive: expand if a select slipped through (select → reglu/affine).
    cir_expand_ops([select(Out, Cond, Then, Else)], Ops),
    cir_eval_ops(Decls, Ops, State0, State).
cir_eval_one(_, Op, _, _) :-
    domain_error(circuit_op, Op).

%% Left-to-right affine accumulation with exact-int checks at every step.
cir_eval_affine_ltr([], _State, _Out, Acc, Acc) :- !.
cir_eval_affine_ltr([W * X | Rest], State, Out, Acc0, Acc) :-
    cir_check_exact_int(W, affine_weight(Out, X)),
    cir_lookup(State, X, XV),
    cir_check_exact_int(XV, affine_input(Out, X)),
    Prod is W * XV,
    cir_check_exact_int(Prod, affine_product(Out, W, X)),
    Acc1 is Acc0 + Prod,
    cir_check_exact_int(Acc1, affine_partial(Out)),
    cir_eval_affine_ltr(Rest, State, Out, Acc1, Acc).

%% Store into declared state wires when the SSA name matches a wire.
cir_maybe_store_wire(Name, Val, State0, State) :-
    (   get_dict(Name, State0.wires, _)
    ->  cir_set_wire(State0, Name, Val, State)
    ;   State = State0
    ).

cir_set_incomplete(State0, State) :-
    cir_set_wire(State0, incomplete, 1, State1),
    State = State1.put(status, incomplete).

cir_finalize_status(State0, State) :-
    cir_get_wire(State0, fail, Fail),
    cir_get_wire(State0, incomplete, Inc),
    Status0 = State0.status,
    % Absorbing halt: fail and incomplete do not override each other.
    % Prefer the status already latched on entry when both wires are set
    % (should not happen under well-formed lowerings).
    (   Status0 == fail, Fail =:= 1
    ->  Status = fail
    ;   Status0 == incomplete, Inc =:= 1
    ->  Status = incomplete
    ;   Fail =:= 1
    ->  Status = fail
    ;   Inc =:= 1
    ->  Status = incomplete
    ;   Status0 == fail
    ->  Status = fail
    ;   Status0 == incomplete
    ->  Status = incomplete
    ;   Status = ok
    ),
    State = State0.put(status, Status).

% Boolean expression evaluator (exact {0,1}).
% Operand values must satisfy the exact-mode integer contract so Prolog
% and NumPy float32 comparisons cannot diverge.
cir_eval_bool(eq(A, B), State, R, S0, S0) :- !,
    cir_bool_operand(State, A, AV),
    cir_bool_operand(State, B, BV),
    (   AV =:= BV -> R = 1 ; R = 0 ).
cir_eval_bool(eq_round(A, B), State, R, S0, S0) :- !,
    % Exact mode: A must already be an exact integer (same as index_read).
    % floor(A+0.5) is then a no-op for valid integers; kept for A3 shape.
    cir_bool_operand(State, A, AV),
    cir_round_index(AV, AR),
    cir_bool_operand(State, B, BV),
    (   AR =:= BV -> R = 1 ; R = 0 ).
cir_eval_bool(neq(A, B), State, R, S0, S0) :- !,
    cir_bool_operand(State, A, AV),
    cir_bool_operand(State, B, BV),
    (   AV =\= BV -> R = 1 ; R = 0 ).
cir_eval_bool(ge(A, B), State, R, S0, S0) :- !,
    cir_bool_operand(State, A, AV),
    cir_bool_operand(State, B, BV),
    (   AV >= BV -> R = 1 ; R = 0 ).
cir_eval_bool(gt(A, B), State, R, S0, S0) :- !,
    cir_bool_operand(State, A, AV),
    cir_bool_operand(State, B, BV),
    (   AV > BV -> R = 1 ; R = 0 ).
cir_eval_bool(le(A, B), State, R, S0, S0) :- !,
    cir_bool_operand(State, A, AV),
    cir_bool_operand(State, B, BV),
    (   AV =< BV -> R = 1 ; R = 0 ).
cir_eval_bool(lt(A, B), State, R, S0, S0) :- !,
    cir_bool_operand(State, A, AV),
    cir_bool_operand(State, B, BV),
    (   AV < BV -> R = 1 ; R = 0 ).
cir_eval_bool(not(E), State, R, S0, S0) :- !,
    cir_eval_bool(E, State, R0, S0, S0),
    (   R0 =:= 1 -> R = 0 ; R = 1 ).
cir_eval_bool(and(E1, E2), State, R, S0, S0) :- !,
    cir_eval_bool(E1, State, R1, S0, S0),
    (   R1 =:= 0
    ->  R = 0
    ;   cir_eval_bool(E2, State, R, S0, S0)
    ).
cir_eval_bool(or(E1, E2), State, R, S0, S0) :- !,
    cir_eval_bool(E1, State, R1, S0, S0),
    (   R1 =:= 1
    ->  R = 1
    ;   cir_eval_bool(E2, State, R, S0, S0)
    ).
cir_eval_bool(Wire, State, R, S0, S0) :-
    atom(Wire), !,
    cir_bool_operand(State, Wire, V),
    (   V =:= 0 -> R = 0 ; R = 1 ).
cir_eval_bool(N, _, R, S0, S0) :-
    number(N), !,
    cir_check_exact_int(N, boolean_literal),
    (   N =:= 0 -> R = 0 ; R = 1 ).

cir_bool_operand(State, Spec, V) :-
    cir_num_or_lookup(State, Spec, V0),
    cir_check_exact_int(V0, boolean_operand(Spec)),
    V = V0.

cir_num_or_lookup(_, N, N) :- number(N), !.
cir_num_or_lookup(State, Name, V) :- cir_lookup(State, Name, V).

cir_list_set([_|T], 0, V, [V|T]) :- !.
cir_list_set([H|T], I, V, [H|T2]) :-
    I > 0, !,
    I1 is I - 1,
    cir_list_set(T, I1, V, T2).

% ---------------------------------------------------------------------------
% Lowerings
% ---------------------------------------------------------------------------

%% Config shared by put/get/unify/control lowerings.
%% config{decls, deref_k, heap_size, reg_size, max_env, max_y, code_len}

cir_default_config(H, R, Config) :-
    cir_default_decls(H, R, Decls),
    Config = config{decls: Decls, deref_k: 8, heap_size: H, reg_size: R,
                    xreg_size: R, max_env: 1, max_y: 1, code_len: 1}.

%% Fill control-flow fields from decls when missing (step machines).
cir_config_with_control(Config0, Config) :-
    Decls = Config0.decls,
    (   get_dict(max_env, Config0, MaxEnv0)
    ->  MaxEnv = MaxEnv0
    ;   ( cir_decl_table(Decls, env_ce, MaxEnv, _) -> true ; MaxEnv = 1 )
    ),
    (   get_dict(max_y, Config0, MaxY0)
    ->  MaxY = MaxY0
    ;   (   cir_decl_table(Decls, env_y_tag, EnvYSize, _),
            MaxY is max(1, EnvYSize // max(1, MaxEnv))
        ->  true
        ;   MaxY = 1
        )
    ),
    (   get_dict(xreg_size, Config0, RX0)
    ->  RX = RX0
    ;   ( cir_decl_table(Decls, xreg_tag, RX, _) -> true ; RX = Config0.reg_size )
    ),
    (   get_dict(code_len, Config0, CodeLen0)
    ->  CodeLen = CodeLen0
    ;   ( cir_decl_table(Decls, code_op, CodeLen, _) -> true ; CodeLen = 1 )
    ),
    (   get_dict(max_functors, Config0, MaxFun0)
    ->  MaxFun = MaxFun0
    ;   ( cir_decl_table(Decls, functor_arity, MaxFun, _) -> true ; MaxFun = 0 )
    ),
    (   get_dict(max_pdl, Config0, MaxPdl0)
    ->  MaxPdl = MaxPdl0
    ;   ( cir_decl_table(Decls, pdl_a1, MaxPdl, _) -> true ; MaxPdl = 0 )
    ),
    (   get_dict(compounds, Config0, Compounds0)
    ->  Compounds = Compounds0
    ;   Compounds = 0
    ),
    (   get_dict(max_nest, Config0, MaxNest0)
    ->  MaxNest = MaxNest0
    ;   ( cir_decl_table(Decls, struct_s_stack, MaxNest, _) -> true ; MaxNest = 0 )
    ),
    Config = Config0.put(_{max_env: MaxEnv, max_y: MaxY, xreg_size: RX,
                           code_len: CodeLen, max_functors: MaxFun,
                           max_pdl: MaxPdl, max_nest: MaxNest,
                           compounds: Compounds}).

%% cir_config_compounds(+Config) is semidet.
%  True when Config.compounds =:= 1 (or == true). Controls whether
%  cir_lower_step wires the compound opcode branches (get/put_structure/
%  list, unify_*, set_*). PDL drain + general unify activate whenever
%  decls declare pdl_top (independent of this flag). Direct compound
%  lowerings/runners do not require the flag. The target should set
%  compounds:1 when emitting compound opcodes.
cir_config_compounds(Config) :-
    get_dict(compounds, Config, C),
    ( C == true ; C =:= 1 ).

%% cir_check_reg(+Reg, +Config) is det.
%  Static X/A register operands must lie in [0, reg_size).
cir_check_reg(Reg, Config) :-
    R = Config.reg_size,
    (   integer(Reg), Reg >= 0, Reg < R
    ->  true
    ;   domain_error(register_index(0, R), Reg)
    ).

%% cir_fresh_prefix(+Base, -Pref) is det.
%  Unique SSA prefix per lowering instance (fixes wire-name collisions
%  when several instructions share one op list / step circuit).
cir_fresh_prefix(Base, Pref) :-
    gensym(Base, Pref).

%% cir_mask_index(+Active, +Index, +SafeName, -Ops) is det.
%  CRITICAL (M2a): index_read raises incomplete by itself on OOR indices,
%  so gating only writes/status is not enough. Every address an inactive
%  branch reads must be masked: Safe = select(Active, Index, 0). Inactive
%  branches then always read an in-range cell; only the active branch's
%  real OOR read may raise incomplete. Keeps the circuit side-effect free
%  for numeric backends.
cir_mask_index(Active, Index, SafeName, [
        select(SafeName, Active, Index, 0)
    ]).

%% cir_lower_deref(+K, +AddrIn, +AddrOut, +Active, -Ops)
%  Unrolled K-step deref with A4 incomplete sticky flag.
%  Active gates new incomplete transitions and follow hops; every
%  index_read address is masked with select(Active, Idx, 0) so inactive
%  branches never trip OOR incomplete.
%  After K steps, a still-followable REF or an out-of-range AddrOut
%  (not in [0, heap_top)) means incomplete — unless fail already holds
%  or Active is false.
cir_lower_deref(K, AddrIn, AddrOut, Active, Ops) :-
    K >= 1,
    cir_fresh_prefix(deref_, Pref0),
    atomic_list_concat([Pref0, '_', AddrOut], Pref),
    atom_concat(Pref, '_safe_in', SafeIn),
    atom_concat(Pref, '_tag', FinalTag),
    atom_concat(Pref, '_val', FinalVal),
    atom_concat(Pref, '_still', StillRef),
    atom_concat(Pref, '_ns', NotSelf),
    atom_concat(Pref, '_foll', Followable),
    atom_concat(Pref, '_inrange', InRangeFinal),
    atom_concat(Pref, '_bad', BadFinal),
    atom_concat(Pref, '_inc', IncFinal),
    atom_concat(Pref, '_safe_out', SafeOut),
    % When inactive, force the start address into range so index_read
    % never raises incomplete on a stale/foreign operand.
    Prefix = [
        select(SafeIn, Active, AddrIn, 0)
    ],
    cir_lower_deref_unroll_gated(K, SafeIn, AddrOut, Active, Pref0, UnrollOps),
    Suffix = [
        select(SafeOut, Active, AddrOut, 0),
        boolean(InRangeFinal, and(ge(SafeOut, 0), lt(SafeOut, heap_top))),
        index_read(FinalTag, heap_tag, SafeOut),
        index_read(FinalVal, heap_val, SafeOut),
        boolean(StillRef, eq(FinalTag, 0)),
        boolean(NotSelf, neq(FinalVal, SafeOut)),
        boolean(Followable, and(InRangeFinal, and(StillRef, NotSelf))),
        boolean(BadFinal, or(not(InRangeFinal), Followable)),
        boolean(IncFinal, or(incomplete, and(Active, and(not(fail), BadFinal)))),
        affine(incomplete, 0, [1 * IncFinal])
    ],
    append(Prefix, UnrollOps, Mid),
    append(Mid, Suffix, Ops).

%% Gated deref unroll: like step_deref but Follow/Inc require Active, and
%% every index_read uses an Active-sanitized address.
cir_lower_deref_unroll_gated(0, Addr, Addr, _Active, _Pref0, []) :- !.
cir_lower_deref_unroll_gated(K, AddrIn, AddrOut, Active, Pref0, Ops) :-
    K > 0,
    cir_fresh_prefix(Pref0, Pref),
    atom_concat(Pref, '_tag', Tag),
    atom_concat(Pref, '_val', Val),
    atom_concat(Pref, '_isref', IsRef),
    atom_concat(Pref, '_notself', NotSelf),
    atom_concat(Pref, '_follow', Follow),
    atom_concat(Pref, '_inrange', InRange),
    atom_concat(Pref, '_inc', IncNext),
    atom_concat(Pref, '_safe', SafeIn),
    K1 is K - 1,
    (   K1 =:= 0
    ->  AddrNext = AddrOut
    ;   atom_concat(Pref, '_addr', AddrNext)
    ),
    Step = [
        select(SafeIn, Active, AddrIn, 0),
        boolean(InRange, and(ge(SafeIn, 0), lt(SafeIn, heap_top))),
        index_read(Tag, heap_tag, SafeIn),
        index_read(Val, heap_val, SafeIn),
        boolean(IsRef, eq(Tag, 0)),
        boolean(NotSelf, neq(Val, SafeIn)),
        boolean(Follow, and(Active, and(InRange, and(IsRef, NotSelf)))),
        select(AddrNext, Follow, Val, SafeIn),
        boolean(IncNext, or(incomplete, and(Active, and(not(fail), not(InRange))))),
        affine(incomplete, 0, [1 * IncNext])
    ],
    cir_lower_deref_unroll_gated(K1, AddrNext, AddrOut, Active, Pref0, Rest),
    append(Step, Rest, Ops).

%% ------------------------------------------------------------------
%% Register read/write with X/A vs Y class encoded in the operand.
%% YBase.. : Y registers; below YBase : X/A. Y access with no frame
%% (e >= env_top) raises incomplete with no state change when Live.
%% ------------------------------------------------------------------

cir_lower_reg_read_w(EncW, Active, Config0, TagOut, ValOut, Ops) :-
    cir_config_with_control(Config0, Config),
    (   cir_decl_table(Config.decls, xreg_tag, _, _)
    ->  cir_lower_reg_read_axy(EncW, Active, Config, TagOut, ValOut, Ops)
    ;   cir_lower_reg_read_a_only(EncW, Active, TagOut, ValOut, Ops)
    ).

cir_lower_reg_read_a_only(EncW, Active, TagOut, ValOut, Ops) :-
    cir_fresh_prefix(rra_, Pref),
    atom_concat(Pref, '_se', SafeEnc),
    Ops = [
        select(SafeEnc, Active, EncW, 0),
        index_read(TagOut, reg_tag, SafeEnc),
        index_read(ValOut, reg_val, SafeEnc)
    ].

cir_lower_reg_read_axy(EncW, Active, Config, TagOut, ValOut, Ops) :-
    cir_reg_x_base(XBase),
    cir_reg_y_base(YBase),
    MaxY = Config.max_y,
    MaxEnv = Config.max_env,
    cir_fresh_prefix(rr_, Pref),
    atom_concat(Pref, '_se', SafeEnc),
    atom_concat(Pref, '_isy', IsY),
    atom_concat(Pref, '_isx0', IsX0),
    atom_concat(Pref, '_isx', IsX),
    atom_concat(Pref, '_isa', IsA),
    atom_concat(Pref, '_xi', Xi),
    atom_concat(Pref, '_yi', Yi),
    atom_concat(Pref, '_sxi', SafeXi),
    atom_concat(Pref, '_syi', SafeYi),
    atom_concat(Pref, '_sai', SafeAi),
    atom_concat(Pref, '_has', HasFrame),
    atom_concat(Pref, '_doy', DoY),
    atom_concat(Pref, '_dox', DoX),
    atom_concat(Pref, '_doa', DoA),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_se_e', SafeE),
    atom_concat(Pref, '_yidx', YIdx),
    atom_concat(Pref, '_syi2', SafeYIdx),
    atom_concat(Pref, '_at', AT),
    atom_concat(Pref, '_av', AV),
    atom_concat(Pref, '_xt', XT),
    atom_concat(Pref, '_xv', XV),
    atom_concat(Pref, '_yt', YT),
    atom_concat(Pref, '_yv', YV),
    atom_concat(Pref, '_t_ax', TAX),
    atom_concat(Pref, '_v_ax', VAX),
    Ops = [
        select(SafeEnc, Active, EncW, 0),
        boolean(IsY, ge(SafeEnc, YBase)),
        boolean(IsX0, ge(SafeEnc, XBase)),
        boolean(IsX, and(IsX0, not(IsY))),
        boolean(IsA, not(IsX0)),
        affine(Xi, 0, [1 * SafeEnc, -1 * XBase]),
        affine(Yi, 0, [1 * SafeEnc, -1 * YBase]),
        select(SafeXi, IsX, Xi, 0),
        select(SafeYi, IsY, Yi, 0),
        select(SafeAi, IsA, SafeEnc, 0),
        boolean(HasFrame, and(IsY, and(lt(e, env_top), lt(e, MaxEnv)))),
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        boolean(DoY, and(Live, HasFrame)),
        boolean(DoX, and(Active, IsX)),
        boolean(DoA, and(Active, IsA)),
        boolean(Inc, or(incomplete, and(Live, and(IsY, not(HasFrame))))),
        affine(incomplete, 0, [1 * Inc]),
        select(SafeE, DoY, e, 0),
        affine(YIdx, 0, [MaxY * SafeE, 1 * SafeYi]),
        select(SafeYIdx, DoY, YIdx, 0),
        index_read(AT, reg_tag, SafeAi),
        index_read(AV, reg_val, SafeAi),
        index_read(XT, xreg_tag, SafeXi),
        index_read(XV, xreg_val, SafeXi),
        index_read(YT, env_y_tag, SafeYIdx),
        index_read(YV, env_y_val, SafeYIdx),
        select(TAX, IsX, XT, AT),
        select(VAX, IsX, XV, AV),
        select(TagOut, IsY, YT, TAX),
        select(ValOut, IsY, YV, VAX)
    ].

%% Write TagW/ValW to register EncW when Enable is true. Enable should
%% already include Active/Live. Y with no frame → incomplete, no write.
cir_lower_reg_write_w(EncW, TagW, ValW, Enable, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    (   cir_decl_table(Config.decls, xreg_tag, _, _)
    ->  cir_lower_reg_write_axy(EncW, TagW, ValW, Enable, Config, Ops)
    ;   cir_lower_reg_write_a_only(EncW, TagW, ValW, Enable, Ops)
    ).

cir_lower_reg_write_a_only(EncW, TagW, ValW, Enable, Ops) :-
    cir_fresh_prefix(rwa_, Pref),
    atom_concat(Pref, '_se', SafeEnc),
    Ops = [
        select(SafeEnc, Enable, EncW, 0),
        table_write(reg_tag, SafeEnc, TagW, Enable),
        table_write(reg_val, SafeEnc, ValW, Enable)
    ].

cir_lower_reg_write_axy(EncW, TagW, ValW, Enable, Config, Ops) :-
    cir_reg_x_base(XBase),
    cir_reg_y_base(YBase),
    MaxY = Config.max_y,
    MaxEnv = Config.max_env,
    cir_fresh_prefix(rw_, Pref),
    atom_concat(Pref, '_se', SafeEnc),
    atom_concat(Pref, '_isy', IsY),
    atom_concat(Pref, '_isx0', IsX0),
    atom_concat(Pref, '_isx', IsX),
    atom_concat(Pref, '_isa', IsA),
    atom_concat(Pref, '_xi', Xi),
    atom_concat(Pref, '_yi', Yi),
    atom_concat(Pref, '_sxi', SafeXi),
    atom_concat(Pref, '_syi', SafeYi),
    atom_concat(Pref, '_sai', SafeAi),
    atom_concat(Pref, '_has', HasFrame),
    atom_concat(Pref, '_doy', DoY),
    atom_concat(Pref, '_dox', DoX),
    atom_concat(Pref, '_doa', DoA),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_se_e', SafeE),
    atom_concat(Pref, '_yidx', YIdx),
    atom_concat(Pref, '_syi2', SafeYIdx),
    Ops = [
        select(SafeEnc, Enable, EncW, 0),
        boolean(IsY, ge(SafeEnc, YBase)),
        boolean(IsX0, ge(SafeEnc, XBase)),
        boolean(IsX, and(IsX0, not(IsY))),
        boolean(IsA, not(IsX0)),
        affine(Xi, 0, [1 * SafeEnc, -1 * XBase]),
        affine(Yi, 0, [1 * SafeEnc, -1 * YBase]),
        select(SafeXi, IsX, Xi, 0),
        select(SafeYi, IsY, Yi, 0),
        select(SafeAi, IsA, SafeEnc, 0),
        boolean(HasFrame, and(IsY, and(lt(e, env_top), lt(e, MaxEnv)))),
        boolean(DoY, and(Enable, HasFrame)),
        boolean(DoX, and(Enable, IsX)),
        boolean(DoA, and(Enable, IsA)),
        boolean(Inc, or(incomplete, and(Enable, and(IsY, not(HasFrame))))),
        affine(incomplete, 0, [1 * Inc]),
        select(SafeE, DoY, e, 0),
        affine(YIdx, 0, [MaxY * SafeE, 1 * SafeYi]),
        select(SafeYIdx, DoY, YIdx, 0),
        table_write(reg_tag, SafeAi, TagW, DoA),
        table_write(reg_val, SafeAi, ValW, DoA),
        table_write(xreg_tag, SafeXi, TagW, DoX),
        table_write(xreg_val, SafeXi, ValW, DoX),
        table_write(env_y_tag, SafeYIdx, TagW, DoY),
        table_write(env_y_val, SafeYIdx, ValW, DoY)
    ].

%% put_variable(Xn, Ai): allocate unbound REF cell at heap_top, point both
%% registers at it, advance heap_top. Out-of-capacity → incomplete.
%% Absorbing halt: no mutations / status flips when fail or incomplete set.
cir_lower_put_variable(Xn, Ai, Config, Ops) :-
    cir_check_reg(Xn, Config),
    cir_check_reg(Ai, Config),
    cir_lower_put_variable_w(Xn, Ai, 1, Config, Ops).

cir_lower_put_variable_w(XnW, AiW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    H = Config.heap_size,
    cir_fresh_prefix(pv_, Pref),
    atom_concat(Pref, '_ht', HT),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    (   cir_decl_table(Config.decls, env_y_tag, _, _)
    ->  MaxEnv = Config.max_env,
        cir_reg_y_base(YBase),
        atom_concat(Pref, '_isy1', IsY1),
        atom_concat(Pref, '_isy2', IsY2),
        atom_concat(Pref, '_need', NeedF),
        atom_concat(Pref, '_has', HasF),
        atom_concat(Pref, '_fok', FrameOk),
        Head = [
            affine(HT, 0, [1 * heap_top]),
            boolean(CapOk, lt(HT, H)),
            boolean(Live, and(Active, and(not(fail), not(incomplete)))),
            boolean(IsY1, ge(XnW, YBase)),
            boolean(IsY2, ge(AiW, YBase)),
            boolean(NeedF, or(IsY1, IsY2)),
            boolean(HasF, and(lt(e, env_top), lt(e, MaxEnv))),
            boolean(FrameOk, or(not(NeedF), HasF)),
            boolean(Do, and(CapOk, and(Live, FrameOk))),
            boolean(Inc, or(incomplete, and(Live, not(and(CapOk, FrameOk))))),
            affine(incomplete, 0, [1 * Inc]),
            table_write(heap_tag, HT, 0, Do),
            table_write(heap_val, HT, HT, Do)
        ]
    ;   Head = [
            affine(HT, 0, [1 * heap_top]),
            boolean(CapOk, lt(HT, H)),
            boolean(Live, and(Active, and(not(fail), not(incomplete)))),
            boolean(Do, and(CapOk, Live)),
            boolean(Inc, or(incomplete, and(Live, not(CapOk)))),
            affine(incomplete, 0, [1 * Inc]),
            table_write(heap_tag, HT, 0, Do),
            table_write(heap_val, HT, HT, Do)
        ]
    ),
    cir_lower_reg_write_w(XnW, 0, HT, Do, Config, OpsX),
    cir_lower_reg_write_w(AiW, 0, HT, Do, Config, OpsA),
    Tail = [affine(heap_top, 0, [1 * HT, 1 * Do])],
    append([Head, OpsX, OpsA, Tail], Ops).

%% put_value(Src, Dst): copy register Src into Dst (put_unsafe_value ≡ this).
cir_lower_put_value_w(SrcW, DstW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    cir_fresh_prefix(pu_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_tag', Tag),
    atom_concat(Pref, '_val', Val),
    LiveOp = [boolean(Live, and(Active, and(not(fail), not(incomplete))))],
    cir_lower_reg_read_w(SrcW, Active, Config, Tag, Val, OpsR),
    cir_lower_reg_write_w(DstW, Tag, Val, Live, Config, OpsW),
    append([LiveOp, OpsR, OpsW], Ops).

%% put_constant(C, Ai): allocate CON cell on the heap, point Ai at it.
cir_lower_put_constant_w(ConstW, AiW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    H = Config.heap_size,
    cir_fresh_prefix(pc_, Pref),
    atom_concat(Pref, '_ht', HT),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    (   cir_decl_table(Config.decls, env_y_tag, _, _)
    ->  MaxEnv = Config.max_env,
        cir_reg_y_base(YBase),
        atom_concat(Pref, '_isy', IsY),
        atom_concat(Pref, '_has', HasF),
        atom_concat(Pref, '_fok', FrameOk),
        Head = [
            affine(HT, 0, [1 * heap_top]),
            boolean(CapOk, lt(HT, H)),
            boolean(Live, and(Active, and(not(fail), not(incomplete)))),
            boolean(IsY, ge(AiW, YBase)),
            boolean(HasF, and(lt(e, env_top), lt(e, MaxEnv))),
            boolean(FrameOk, or(not(IsY), HasF)),
            boolean(Do, and(CapOk, and(Live, FrameOk))),
            boolean(Inc, or(incomplete, and(Live, not(and(CapOk, FrameOk))))),
            affine(incomplete, 0, [1 * Inc]),
            table_write(heap_tag, HT, 1, Do),
            table_write(heap_val, HT, ConstW, Do)
        ]
    ;   Head = [
            affine(HT, 0, [1 * heap_top]),
            boolean(CapOk, lt(HT, H)),
            boolean(Live, and(Active, and(not(fail), not(incomplete)))),
            boolean(Do, and(CapOk, Live)),
            boolean(Inc, or(incomplete, and(Live, not(CapOk)))),
            affine(incomplete, 0, [1 * Inc]),
            table_write(heap_tag, HT, 1, Do),
            table_write(heap_val, HT, ConstW, Do)
        ]
    ),
    cir_lower_reg_write_w(AiW, 0, HT, Do, Config, OpsR),
    Tail = [affine(heap_top, 0, [1 * HT, 1 * Do])],
    append([Head, OpsR, Tail], Ops).

%% get_constant(C, Ai): deref register address, bind if unbound REF,
%% match if CON, else fail. Incomplete if deref incomplete / OOR.
%% Absorbing halt gates writes and new fail/incomplete transitions.
cir_lower_get_constant(ConstId, Ai, Config, Ops) :-
    cir_check_reg(Ai, Config),
    cir_lower_get_constant_w(ConstId, Ai, 1, Config, Ops).

cir_lower_get_constant_w(ConstW, AiW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    K = Config.deref_k,
    cir_fresh_prefix(gc_, Pref),
    atom_concat(Pref, '_start', Start),
    atom_concat(Pref, '_addr', Addr),
    atom_concat(Pref, '_tag', Tag),
    atom_concat(Pref, '_val', Val),
    atom_concat(Pref, '_rt', RTag),
    atom_concat(Pref, '_isunb', IsUnbound),
    atom_concat(Pref, '_iscon', IsCon),
    atom_concat(Pref, '_match', Match),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_do', DoWrite),
    atom_concat(Pref, '_ok', Ok),
    atom_concat(Pref, '_notok', NotOk),
    atom_concat(Pref, '_fail2', Fail2),
    atom_concat(Pref, '_safe_addr', SafeAddr),
    cir_lower_reg_read_w(AiW, Active, Config, RTag, Start, OpsR),
    cir_lower_deref(K, Start, Addr, Active, DerefOps),
    Suffix = [
        select(SafeAddr, Active, Addr, 0),
        index_read(Tag, heap_tag, SafeAddr),
        index_read(Val, heap_val, SafeAddr),
        boolean(IsUnbound, and(eq(Tag, 0), eq(Val, SafeAddr))),
        boolean(IsCon, eq(Tag, 1)),
        boolean(Match, eq(Val, ConstW)),
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        boolean(DoWrite, and(IsUnbound, Live)),
        table_write(heap_tag, SafeAddr, 1, DoWrite),
        table_write(heap_val, SafeAddr, ConstW, DoWrite),
        boolean(Ok, or(IsUnbound, and(IsCon, Match))),
        boolean(NotOk, not(Ok)),
        boolean(Fail2, or(fail, and(NotOk, Live))),
        affine(fail, 0, [1 * Fail2])
    ],
    append([OpsR, DerefOps, Suffix], Ops).

%% get_variable(Xn, Ai): copy register Ai into Xn (X or Y encodings).
cir_lower_get_variable(Xn, Ai, Config, Ops) :-
    cir_check_reg(Xn, Config),
    cir_check_reg(Ai, Config),
    cir_lower_get_variable_w(Xn, Ai, 1, Config, Ops).

cir_lower_get_variable_w(XnW, AiW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    cir_fresh_prefix(gv_, Pref),
    atom_concat(Pref, '_tag', Tag),
    atom_concat(Pref, '_val', Val),
    atom_concat(Pref, '_live', Live),
    cir_lower_reg_read_w(AiW, Active, Config, Tag, Val, OpsR),
    LiveOp = [boolean(Live, and(Active, and(not(fail), not(incomplete))))],
    cir_lower_reg_write_w(XnW, Tag, Val, Live, Config, OpsW),
    append([OpsR, LiveOp, OpsW], Ops).

%% get_value(Xn, Ai): unify heap cells pointed to by reg_val[Xn] and
%% reg_val[Ai] (same deref/bind/alias/compare rules as unify_value,
%% without modifying struct_ptr). A4: both-bound non-identical STR/LIS
%% → incomplete, not fail.
cir_lower_get_value(Xn, Ai, Config, Ops) :-
    cir_check_reg(Xn, Config),
    cir_check_reg(Ai, Config),
    cir_lower_get_value_w(Xn, Ai, 1, Config, Ops).

cir_lower_get_value_w(XnW, AiW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    K = Config.deref_k,
    cir_fresh_prefix(gue_, Pref),
    atom_concat(Pref, '_t1', T1u),
    atom_concat(Pref, '_t2', T2u),
    atom_concat(Pref, '_a1', A1),
    atom_concat(Pref, '_a2', A2),
    atom_concat(Pref, '_d1', D1),
    atom_concat(Pref, '_d2', D2),
    cir_lower_reg_read_w(XnW, Active, Config, T1u, A1, OpsR1),
    cir_lower_reg_read_w(AiW, Active, Config, T2u, A2, OpsR2),
    cir_lower_deref(K, A1, D1, Active, Deref1),
    cir_lower_deref(K, A2, D2, Active, Deref2),
    cir_lower_unify_cells(Pref, D1, D2, Active, _LiveInUnused, no_struct_adv,
                          Config, direct_push, UnifyOps),
    append([OpsR1, OpsR2, Deref1, Deref2, UnifyOps], Ops).

%% unify_value(Vn): mode_read=1 → general unify of reg cell with heap[S]
%% and advance S on entry-live non-incomplete outcomes; mode_read=0 →
%% write-mode set_value semantics (REF share into heap[S]).
%%
%% LiveIn is captured at Prefix entry (before derefs / fail updates) so a
%% failure detected by this instruction still advances struct_ptr, while
%% fail=1 on entry leaves struct_ptr unchanged (absorbing halt).
cir_lower_unify_value(Vn, Config, Ops) :-
    cir_check_reg(Vn, Config),
    cir_lower_unify_value_w(Vn, 1, Config, Ops).

cir_lower_unify_value_w(VnW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    cir_fresh_prefix(uv_, Pref),
    atom_concat(Pref, '_aread', ActRead),
    atom_concat(Pref, '_awrite', ActWrite),
    ModeGate = [
        boolean(ActRead, and(Active, mode_read)),
        boolean(ActWrite, and(Active, not(mode_read)))
    ],
    cir_lower_unify_value_read_w(VnW, ActRead, Pref, Config, OpsRead),
    cir_lower_set_value_w(VnW, ActWrite, Config, OpsWrite),
    append([ModeGate, OpsRead, OpsWrite], Ops).

cir_lower_unify_value_read_w(VnW, Active, Pref0, Config, Ops) :-
    K = Config.deref_k,
    atom_concat(Pref0, '_rd', Pref),
    atom_concat(Pref, '_s', S0),
    atom_concat(Pref, '_rt', RTag),
    atom_concat(Pref, '_a_reg', AReg),
    atom_concat(Pref, '_a_heap', AHeap),
    atom_concat(Pref, '_d1', D1),
    atom_concat(Pref, '_d2', D2),
    atom_concat(Pref, '_live_in', LiveIn),
    cir_lower_reg_read_w(VnW, Active, Config, RTag, AReg, OpsR),
    cir_lower_deref(K, AReg, D1, Active, Deref1),
    cir_lower_deref(K, AHeap, D2, Active, Deref2),
    cir_lower_unify_cells(Pref, D1, D2, Active, LiveIn, struct_adv(S0),
                          Config, direct_push, UnifyOps),
    Prefix = [
        boolean(LiveIn, and(Active, and(not(fail), not(incomplete)))),
        affine(S0, 0, [1 * struct_ptr]),
        select(AHeap, Active, S0, 0)
    ],
    append([OpsR, Prefix, Deref1, Deref2, UnifyOps], Ops).

%% Shared unify of two already-dereferenced heap addresses D1 and D2.
%% AdvMode = no_struct_adv | struct_adv(S0Wire).
%% PushMode = direct_push | deferred_push(PA1,PA2,PRem,DoPush) | no_push.
%% When decls lack pdl_top, both-bound STR/LIS → incomplete (M1).
cir_lower_unify_cells(Pref, D1, D2, Active, LiveIn, AdvMode, Config, PushMode, Ops) :-
    atom_concat(Pref, '_t1', T1),
    atom_concat(Pref, '_v1', V1),
    atom_concat(Pref, '_t2', T2),
    atom_concat(Pref, '_v2', V2),
    atom_concat(Pref, '_u1', U1),
    atom_concat(Pref, '_u2', U2),
    atom_concat(Pref, '_same', Same),
    atom_concat(Pref, '_both_unb', BothUnb),
    atom_concat(Pref, '_bind1', Bind1),
    atom_concat(Pref, '_bind2', Bind2),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_do1', Do1),
    atom_concat(Pref, '_do2', Do2),
    atom_concat(Pref, '_do_alias', DoAlias),
    atom_concat(Pref, '_ok', Ok),
    atom_concat(Pref, '_fail2', Fail2),
    atom_concat(Pref, '_sd1', SafeD1),
    atom_concat(Pref, '_sd2', SafeD2),
    Head = [
        select(SafeD1, Active, D1, 0),
        select(SafeD2, Active, D2, 0),
        index_read(T1, heap_tag, SafeD1),
        index_read(V1, heap_val, SafeD1),
        index_read(T2, heap_tag, SafeD2),
        index_read(V2, heap_val, SafeD2),
        boolean(U1, and(eq(T1, 0), eq(V1, SafeD1))),
        boolean(U2, and(eq(T2, 0), eq(V2, SafeD2))),
        boolean(Same, and(eq(T1, T2), eq(V1, V2))),
        boolean(BothUnb, and(U1, U2)),
        boolean(Bind1, and(U1, not(U2))),
        boolean(Bind2, and(U2, not(U1))),
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        boolean(Do1, and(Bind1, Live)),
        boolean(Do2, and(Bind2, and(Active, and(not(fail), not(incomplete))))),
        boolean(DoAlias, and(BothUnb, and(Active, and(not(fail), not(incomplete))))),
        table_write(heap_tag, SafeD1, T2, Do1),
        table_write(heap_val, SafeD1, V2, Do1),
        table_write(heap_tag, SafeD1, 0, DoAlias),
        table_write(heap_val, SafeD1, SafeD2, DoAlias),
        table_write(heap_tag, SafeD2, T1, Do2),
        table_write(heap_val, SafeD2, V1, Do2)
    ],
    (   cir_decl_wire(Config.decls, pdl_top, _),
        PushMode \== no_push
    ->  cir_lower_unify_cells_compound(Pref, T1, V1, T2, V2, U1, U2, Same,
                                       SafeD1, SafeD2, Active, Live,
                                       Config, PushMode, Ok, CompoundOps)
    ;   atom_concat(Pref, '_need_cmp', NeedCompound),
        atom_concat(Pref, '_inc2', Inc2),
        CompoundOps = [
            boolean(NeedCompound,
                    and(not(U1),
                        and(not(U2),
                            and(eq(T1, T2),
                                and(or(eq(T1, 2), eq(T1, 3)),
                                    not(Same)))))),
            boolean(Inc2, or(incomplete, and(Live, NeedCompound))),
            affine(incomplete, 0, [1 * Inc2]),
            boolean(Ok, or(Same, or(U1, U2)))
        ]
    ),
    FailOps = [
        boolean(Fail2, or(fail, and(not(Ok), and(Active, and(not(fail), not(incomplete)))))),
        affine(fail, 0, [1 * Fail2])
    ],
    (   AdvMode = struct_adv(S0)
    ->  atom_concat(Pref, '_adv', DoAdv),
        AdvCore = [
            boolean(DoAdv, and(LiveIn, not(incomplete))),
            affine(struct_ptr, 0, [1 * S0, 1 * DoAdv])
        ],
        cir_lower_struct_ctx_arg_done(Pref, DoAdv, Config, OpsDone),
        append(AdvCore, OpsDone, AdvOps)
    ;   AdvOps = []
    ),
    append([Head, CompoundOps, FailOps, AdvOps], Ops).

%% General compound unify when PDL is present (step machines).
cir_lower_unify_cells_compound(Pref, T1, V1, T2, V2, U1, U2, Same,
                               _SafeD1, _SafeD2, Active, Live,
                               Config, PushMode, Ok, Ops) :-
    cir_tag_str(STR),
    cir_tag_lis(LIS),
    cir_tag_fun(FUN),
    MaxFun = Config.max_functors,
    MaxPdl = Config.max_pdl,
    atom_concat(Pref, '_both_str', BothStr),
    atom_concat(Pref, '_both_lis', BothLis),
    atom_concat(Pref, '_sf1', SafeF1),
    atom_concat(Pref, '_sf2', SafeF2),
    atom_concat(Pref, '_ft1', FT1),
    atom_concat(Pref, '_fv1', FV1),
    atom_concat(Pref, '_ft2', FT2),
    atom_concat(Pref, '_fv2', FV2),
    atom_concat(Pref, '_fid_ok', FidOk),
    atom_concat(Pref, '_same_fid', SameFid),
    atom_concat(Pref, '_sfid', SafeFid),
    atom_concat(Pref, '_arity', Arity),
    atom_concat(Pref, '_ar0', Ar0),
    atom_concat(Pref, '_need_push_str', NeedPushStr),
    atom_concat(Pref, '_need_push_lis', NeedPushLis),
    atom_concat(Pref, '_need_push', NeedPush),
    atom_concat(Pref, '_pa1', PA1),
    atom_concat(Pref, '_pa2', PA2),
    atom_concat(Pref, '_prem', PRem),
    atom_concat(Pref, '_f1p1', F1p1),
    atom_concat(Pref, '_f2p1', F2p1),
    atom_concat(Pref, '_str_ok', StrOk),
    atom_concat(Pref, '_lis_ok', LisOk),
    atom_concat(Pref, '_cmp_ok', CmpOk),
    atom_concat(Pref, '_act_str', ActStr),
    atom_concat(Pref, '_act_fid', ActFid),
    OpsHead = [
        boolean(BothStr, and(not(U1), and(not(U2), and(eq(T1, STR), eq(T2, STR))))),
        boolean(BothLis, and(not(U1), and(not(U2), and(eq(T1, LIS), eq(T2, LIS))))),
        boolean(ActStr, and(Active, BothStr)),
        select(SafeF1, ActStr, V1, 0),
        select(SafeF2, ActStr, V2, 0),
        index_read(FT1, heap_tag, SafeF1),
        index_read(FV1, heap_val, SafeF1),
        index_read(FT2, heap_tag, SafeF2),
        index_read(FV2, heap_val, SafeF2),
        boolean(FidOk, and(eq(FT1, FUN), and(eq(FT2, FUN),
                         and(lt(FV1, MaxFun), lt(FV2, MaxFun))))),
        boolean(SameFid, and(FidOk, eq(FV1, FV2))),
        boolean(ActFid, and(Active, and(BothStr, SameFid))),
        select(SafeFid, ActFid, FV1, 0),
        index_read(Arity, functor_arity, SafeFid),
        boolean(Ar0, eq(Arity, 0)),
        boolean(NeedPushStr, and(BothStr, and(SameFid, not(Ar0)))),
        boolean(NeedPushLis, BothLis),
        boolean(NeedPush, or(NeedPushStr, NeedPushLis)),
        affine(F1p1, 1, [1 * V1]),
        affine(F2p1, 1, [1 * V2]),
        select(PA1, NeedPushStr, F1p1, V1),
        select(PA2, NeedPushStr, F2p1, V2),
        select(PRem, NeedPushStr, Arity, 2),
        boolean(StrOk, and(BothStr, SameFid)),
        boolean(LisOk, BothLis),
        boolean(CmpOk, or(StrOk, LisOk)),
        % Same / bind / compound-ok; other both-bound tag mismatches → fail.
        boolean(Ok, or(Same, or(U1, or(U2, CmpOk))))
    ],
    (   PushMode = deferred_push(OutA1, OutA2, OutRem, OutDo)
    ->  PushOps = [
            select(OutA1, NeedPush, PA1, 0),
            select(OutA2, NeedPush, PA2, 0),
            select(OutRem, NeedPush, PRem, 0),
            boolean(OutDo, and(Live, NeedPush))
        ]
    ;   PushMode = direct_push
    ->  atom_concat(Pref, '_top0', Top0),
        atom_concat(Pref, '_cap', CapOk),
        atom_concat(Pref, '_dopush', DoPush),
        atom_concat(Pref, '_incp', IncP),
        atom_concat(Pref, '_spush', SafePush),
        PushOps = [
            affine(Top0, 0, [1 * pdl_top]),
            boolean(CapOk, lt(Top0, MaxPdl)),
            boolean(DoPush, and(Live, and(NeedPush, CapOk))),
            boolean(IncP, or(incomplete, and(Live, and(NeedPush, not(CapOk))))),
            affine(incomplete, 0, [1 * IncP]),
            select(SafePush, DoPush, Top0, 0),
            table_write(pdl_a1, SafePush, PA1, DoPush),
            table_write(pdl_a2, SafePush, PA2, DoPush),
            table_write(pdl_rem, SafePush, PRem, DoPush),
            affine(pdl_top, 0, [1 * Top0, 1 * DoPush])
        ]
    ;   PushOps = []
    ),
    append([OpsHead, PushOps], Ops).

%% proceed: P := cp; if cp is the CodeLen sentinel, set done = 1.
%% Legacy M1 machines without a cp wire still treat Active as done := 1.
cir_lower_proceed(Ops) :-
    cir_lower_proceed_w(1, config{code_len: 0}, Ops).

cir_lower_proceed_w(Active, Config0, Ops) :-
    cir_fresh_prefix(pr_, Pref),
    atom_concat(Pref, '_d', Done2),
    atom_concat(Pref, '_at', AtSent),
    atom_concat(Pref, '_dod', DoDone),
    (   get_dict(decls, Config0, Decls),
        cir_decl_wire(Decls, cp, _)
    ->  cir_config_with_control(Config0, Config),
        CodeLen = Config.code_len,
        Ops = [
            boolean(AtSent, eq(cp, CodeLen)),
            boolean(DoDone, and(Active, AtSent)),
            boolean(Done2, or(done, DoDone)),
            affine(done, 0, [1 * Done2]),
            select(p, Active, cp, p)
        ]
    ;   % M1 / no-cp layout: Active latch of done (legacy proceed).
        Ops = [
            boolean(Done2, or(done, Active)),
            affine(done, 0, [1 * Done2])
        ]
    ).

%% call(Entry): cp := P+1, P := Entry (arity operand ignored).
cir_lower_call_w(EntryW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    CodeLen = Config.code_len,
    cir_fresh_prefix(cl_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_ret', Ret),
    atom_concat(Pref, '_ok', RetOk),
    atom_concat(Pref, '_entok', EntOk),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_se', SafeE),
    Ops = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(Ret, 1, [1 * p]),
        boolean(RetOk, le(Ret, CodeLen)),
        boolean(EntOk, and(ge(EntryW, 0), lt(EntryW, CodeLen))),
        boolean(Do, and(Live, and(RetOk, EntOk))),
        boolean(Inc, or(incomplete, and(Live, not(and(RetOk, EntOk))))),
        affine(incomplete, 0, [1 * Inc]),
        select(SafeE, Do, EntryW, p),
        select(cp, Do, Ret, cp),
        select(p, Do, SafeE, p)
    ].

%% execute(Entry): P := Entry, cp unchanged (tail call).
cir_lower_execute_w(EntryW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    CodeLen = Config.code_len,
    cir_fresh_prefix(ex_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_entok', EntOk),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    Ops = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        boolean(EntOk, and(ge(EntryW, 0), lt(EntryW, CodeLen))),
        boolean(Do, and(Live, EntOk)),
        boolean(Inc, or(incomplete, and(Live, not(EntOk)))),
        affine(incomplete, 0, [1 * Inc]),
        select(p, Do, EntryW, p)
    ].

%% allocate: push frame CE:=E, CP:=cp; E:=frame; env_top++. Overflow → incomplete.
cir_lower_allocate_w(Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    MaxEnv = Config.max_env,
    cir_fresh_prefix(al_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_top', Top),
    atom_concat(Pref, '_stop', SafeTop),
    Ops = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(Top, 0, [1 * env_top]),
        boolean(CapOk, lt(Top, MaxEnv)),
        boolean(Do, and(Live, CapOk)),
        boolean(Inc, or(incomplete, and(Live, not(CapOk)))),
        affine(incomplete, 0, [1 * Inc]),
        select(SafeTop, Do, Top, 0),
        table_write(env_ce, SafeTop, e, Do),
        table_write(env_cp, SafeTop, cp, Do),
        select(e, Do, Top, e),
        affine(env_top, 0, [1 * Top, 1 * Do])
    ].

%% deallocate: cp:=saved CP, E:=CE; trim env_top. No frame → incomplete.
%% Inactive branches mask E so a bad E never index_reads the stack.
cir_lower_deallocate_w(Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    MaxEnv = Config.max_env,
    cir_fresh_prefix(dl_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_has', HasFrame),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_olde', OldE),
    atom_concat(Pref, '_mask', MaskE),
    atom_concat(Pref, '_se', SafeE),
    atom_concat(Pref, '_ce', CE),
    atom_concat(Pref, '_scp', SCP),
    Ops = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(OldE, 0, [1 * e]),
        boolean(HasFrame, and(lt(OldE, env_top), lt(OldE, MaxEnv))),
        boolean(Do, and(Live, HasFrame)),
        boolean(Inc, or(incomplete, and(Live, not(HasFrame)))),
        affine(incomplete, 0, [1 * Inc]),
        boolean(MaskE, and(Active, HasFrame)),
        select(SafeE, MaskE, OldE, 0),
        index_read(CE, env_ce, SafeE),
        index_read(SCP, env_cp, SafeE),
        select(cp, Do, SCP, cp),
        select(e, Do, CE, e),
        select(env_top, Do, OldE, env_top)
    ].

% ---------------------------------------------------------------------------
% Milestone 2c: compound terms + unify/set family + PDL step + nest stack
% ---------------------------------------------------------------------------

%% True when step decls declare the structure-context nest stack.
cir_has_struct_nest(Config) :-
    cir_decl_wire(Config.decls, struct_sp, _).

%% Nest capacity gate: if struct_rem>0 need a free stack slot.
cir_lower_struct_ctx_nest_ok(Pref, NestOk, Ops) :-
    atom_concat(Pref, '_nest_ok', NestOk),
    Ops = [boolean(NestOk, 1)].

cir_lower_struct_ctx_nest_ok(Pref, Config, NestOk, Ops) :-
    (   cir_has_struct_nest(Config)
    ->  MaxNest = Config.max_nest,
        atom_concat(Pref, '_need_push', NeedPush),
        atom_concat(Pref, '_has_room', HasRoom),
        atom_concat(Pref, '_nest_ok', NestOk),
        Ops = [
            boolean(NeedPush, gt(struct_rem, 0)),
            boolean(HasRoom, lt(struct_sp, MaxNest)),
            boolean(NestOk, or(not(NeedPush), HasRoom))
        ]
    ;   cir_lower_struct_ctx_nest_ok(Pref, NestOk, Ops)
    ).

%% Enter a new structure/list arg window at NewS with NewRem args.
cir_lower_struct_ctx_enter(Pref, Active, Do, NewS, NewRem, Config, Ops) :-
    (   cir_has_struct_nest(Config)
    ->  atom_concat(Pref, '_en_need', NeedPush),
        atom_concat(Pref, '_en_dopush', DoPush),
        atom_concat(Pref, '_en_safesp', SafeSp),
        atom_concat(Pref, '_en_sp1', Sp1),
        Push = [
            boolean(NeedPush, gt(struct_rem, 0)),
            boolean(DoPush, and(Do, NeedPush)),
            select(SafeSp, Active, struct_sp, 0),
            table_write(struct_s_stack, SafeSp, struct_ptr, DoPush),
            table_write(struct_rem_stack, SafeSp, struct_rem, DoPush),
            affine(Sp1, 1, [1 * struct_sp]),
            select(struct_sp, DoPush, Sp1, struct_sp),
            select(struct_ptr, Do, NewS, struct_ptr),
            select(struct_rem, Do, NewRem, struct_rem)
        ],
        cir_lower_struct_ctx_pop_while(Pref, Do, Config, OpsPop),
        append(Push, OpsPop, Ops)
    ;   Ops = [select(struct_ptr, Do, NewS, struct_ptr)]
    ).

%% After an arg consume that advanced S: rem = max(0, rem-1), then pop while.
cir_lower_struct_ctx_arg_done(Pref, DoAdv, Config, Ops) :-
    (   cir_has_struct_nest(Config)
    ->  atom_concat(Pref, '_rem1', Rem1),
        atom_concat(Pref, '_hasrem', HasRem),
        atom_concat(Pref, '_remnew', RemNew),
        Dec = [
            affine(Rem1, -1, [1 * struct_rem]),
            boolean(HasRem, gt(struct_rem, 0)),
            select(RemNew, HasRem, Rem1, 0),
            select(struct_rem, DoAdv, RemNew, struct_rem)
        ],
        cir_lower_struct_ctx_pop_while(Pref, DoAdv, Config, OpsPop),
        append(Dec, OpsPop, Ops)
    ;   Ops = []
    ).

%% Unroll MaxNest pops: while rem==0 && sp>0 restore S/rem and sp--.
cir_lower_struct_ctx_pop_while(Pref, Gate, Config, Ops) :-
    MaxNest = Config.max_nest,
    findall(OpsI,
            (   between(1, MaxNest, I),
                atomic_list_concat([Pref, '_pop', I], PrefI),
                cir_lower_struct_ctx_pop_one(PrefI, Gate, OpsI)
            ),
            Nested),
    append(Nested, Ops).

cir_lower_struct_ctx_pop_one(Pref, Gate, Ops) :-
    atom_concat(Pref, '_dopop', DoPop),
    atom_concat(Pref, '_sp1', Sp1),
    atom_concat(Pref, '_sidx', SafeIdx),
    atom_concat(Pref, '_ss', SavedS),
    atom_concat(Pref, '_sr', SavedRem),
    Ops = [
        boolean(DoPop, and(Gate, and(eq(struct_rem, 0), gt(struct_sp, 0)))),
        affine(Sp1, -1, [1 * struct_sp]),
        select(SafeIdx, DoPop, Sp1, 0),
        index_read(SavedS, struct_s_stack, SafeIdx),
        index_read(SavedRem, struct_rem_stack, SafeIdx),
        select(struct_sp, DoPop, Sp1, struct_sp),
        select(struct_ptr, DoPop, SavedS, struct_ptr),
        select(struct_rem, DoPop, SavedRem, struct_rem)
    ].

%% Advance struct_ptr and grow heap_top when writing at S0, then nest arg_done.
cir_lower_s_write_advance(Pref, S0, Do, Config, Ops) :-
    atom_concat(Pref, '_s1', S1),
    atom_concat(Pref, '_grow', Grow),
    Adv = [
        affine(S1, 1, [1 * S0]),
        select(struct_ptr, Do, S1, struct_ptr),
        boolean(Grow, and(Do, gt(S1, heap_top))),
        select(heap_top, Grow, S1, heap_top)
    ],
    cir_lower_struct_ctx_arg_done(Pref, Do, Config, OpsDone),
    append(Adv, OpsDone, Ops).

%% Backward-compatible 4-arg form (no nest rem tracking).
cir_lower_s_write_advance(Pref, S0, Do, Ops) :-
    cir_lower_s_write_advance(Pref, S0, Do, config{decls: decls([], []), max_nest: 0}, Ops).


%% put_structure / put_list bind-through: X/Y unbound deref → bind cell to REF→HT.
%% A registers: register overwrite only (no heap bind).
cir_lower_put_bind_through(Pref, RegW, HT, Do, Active, Config, Ops) :-
    cir_reg_x_base(XBase),
    K = Config.deref_k,
    atom_concat(Pref, '_bt_isxy', IsXY),
    atom_concat(Pref, '_bt_act', ActBT),
    atom_concat(Pref, '_bt_rt', RT),
    atom_concat(Pref, '_bt_rv', RV),
    atom_concat(Pref, '_bt_d', D),
    atom_concat(Pref, '_bt_sd', SD),
    atom_concat(Pref, '_bt_dt', DT),
    atom_concat(Pref, '_bt_dv', DV),
    atom_concat(Pref, '_bt_unb', Unb),
    atom_concat(Pref, '_bt_do', DoBind),
    Gate = [
        boolean(IsXY, ge(RegW, XBase)),
        boolean(ActBT, and(Active, IsXY))
    ],
    cir_lower_reg_read_w(RegW, ActBT, Config, RT, RV, OpsR),
    cir_lower_deref(K, RV, D, ActBT, OpsD),
    Bind = [
        select(SD, ActBT, D, 0),
        index_read(DT, heap_tag, SD),
        index_read(DV, heap_val, SD),
        boolean(Unb, and(eq(DT, 0), eq(DV, SD))),
        boolean(DoBind, and(Do, and(IsXY, Unb))),
        table_write(heap_tag, SD, 0, DoBind),
        table_write(heap_val, SD, HT, DoBind)
    ],
    append([Gate, OpsR, OpsD, Bind], Ops).

%% get_* write-mode bind: always bind unbound deref cell to REF→HT (any class).
cir_lower_get_bind_unbound(Pref, RegW, HT, Do, Active, Config, Ops) :-
    K = Config.deref_k,
    atom_concat(Pref, '_gb_rt', RT),
    atom_concat(Pref, '_gb_rv', RV),
    atom_concat(Pref, '_gb_d', D),
    atom_concat(Pref, '_gb_sd', SD),
    atom_concat(Pref, '_gb_dt', DT),
    atom_concat(Pref, '_gb_dv', DV),
    atom_concat(Pref, '_gb_unb', Unb),
    atom_concat(Pref, '_gb_do', DoBind),
    cir_lower_reg_read_w(RegW, Active, Config, RT, RV, OpsR),
    cir_lower_deref(K, RV, D, Active, OpsD),
    Bind = [
        select(SD, Active, D, 0),
        index_read(DT, heap_tag, SD),
        index_read(DV, heap_val, SD),
        boolean(Unb, and(eq(DT, 0), eq(DV, SD))),
        boolean(DoBind, and(Do, Unb)),
        table_write(heap_tag, SD, 0, DoBind),
        table_write(heap_val, SD, HT, DoBind)
    ],
    append([OpsR, OpsD, Bind], Ops).

cir_lower_put_structure_w(FidW, RegW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    cir_fresh_prefix(ps_, Pref),
    cir_lower_structure_write(Pref, FidW, RegW, Active, Config, put_bind, Ops).

cir_lower_get_structure_w(FidW, RegW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    K = Config.deref_k,
    cir_tag_ref(REF),
    cir_tag_str(STR),
    cir_tag_fun(FUN),
    cir_fresh_prefix(gs_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_rt', RT),
    atom_concat(Pref, '_rv', RV),
    atom_concat(Pref, '_d', D),
    atom_concat(Pref, '_sd', SD),
    atom_concat(Pref, '_dt', DT),
    atom_concat(Pref, '_dv', DV),
    atom_concat(Pref, '_unb', Unb),
    atom_concat(Pref, '_isstr', IsStr),
    atom_concat(Pref, '_actstr', ActStrRd),
    atom_concat(Pref, '_sfun', SafeFun),
    atom_concat(Pref, '_ft', FT),
    atom_concat(Pref, '_fv', FV),
    atom_concat(Pref, '_match', Match),
    atom_concat(Pref, '_awrite0', ActWrite0),
    atom_concat(Pref, '_aread0', ActRead0),
    atom_concat(Pref, '_fail2', Fail2),
    atom_concat(Pref, '_s1', S1),
    atom_concat(Pref, '_sfid', SafeFid),
    atom_concat(Pref, '_arity', Arity),
    atom_concat(Pref, '_aread', ActRead),
    atom_concat(Pref, '_inc_rd', IncRd),
    Gate = [
        boolean(Live, and(Active, and(not(fail), not(incomplete))))
    ],
    cir_lower_reg_read_w(RegW, Active, Config, RT, RV, OpsR),
    cir_lower_deref(K, RV, D, Active, OpsD),
    atom_concat(Pref, '_rd', PrefRd),
    cir_lower_struct_ctx_nest_ok(PrefRd, Config, NestOk, OpsNest),
    Classify = [
        select(SD, Active, D, 0),
        index_read(DT, heap_tag, SD),
        index_read(DV, heap_val, SD),
        boolean(Unb, and(eq(DT, REF), eq(DV, SD))),
        boolean(IsStr, eq(DT, STR)),
        boolean(ActStrRd, and(Active, IsStr)),
        select(SafeFun, ActStrRd, DV, 0),
        index_read(FT, heap_tag, SafeFun),
        index_read(FV, heap_val, SafeFun),
        boolean(Match, and(IsStr, and(eq(FT, FUN), eq(FV, FidW)))),
        boolean(ActWrite0, and(Live, Unb)),
        boolean(ActRead0, and(Live, Match)),
        boolean(Fail2, or(fail, and(Live, and(not(Unb), not(Match))))),
        affine(fail, 0, [1 * Fail2]),
        affine(S1, 1, [1 * DV]),
        select(SafeFid, ActRead0, FidW, 0),
        index_read(Arity, functor_arity, SafeFid),
        boolean(ActRead, and(ActRead0, NestOk)),
        boolean(IncRd, or(incomplete, and(ActRead0, not(NestOk)))),
        affine(incomplete, 0, [1 * IncRd]),
        select(mode_read, ActRead, 1, mode_read)
    ],
    cir_lower_struct_ctx_enter(PrefRd, Active, ActRead, S1, Arity, Config, OpsEnter),
    cir_lower_structure_write(Pref, FidW, RegW, ActWrite0, Config, get_bind, OpsW),
    append([Gate, OpsR, OpsD, OpsNest, Classify, OpsEnter, OpsW], Ops).

cir_lower_structure_write(Pref, FidW, RegW, Active, Config, BindMode, Ops) :-
    H = Config.heap_size,
    MaxFun = Config.max_functors,
    cir_tag_str(STR),
    cir_tag_fun(FUN),
    atom_concat(Pref, '_ht', HT),
    atom_concat(Pref, '_ht1', HT1),
    atom_concat(Pref, '_ht2', HT2),
    atom_concat(Pref, '_htend', HTEnd),
    atom_concat(Pref, '_sfid', SafeFid),
    atom_concat(Pref, '_arity', Arity),
    atom_concat(Pref, '_need', Need),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_fidok', FidOk),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_do0', Do0),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    cir_lower_struct_ctx_nest_ok(Pref, Config, NestOk, OpsNest),
    Head = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(HT, 0, [1 * heap_top]),
        select(SafeFid, Active, FidW, 0),
        boolean(FidOk, and(ge(SafeFid, 0), lt(SafeFid, MaxFun))),
        index_read(Arity, functor_arity, SafeFid),
        affine(Need, 2, [1 * HT, 1 * Arity]),
        boolean(CapOk, and(FidOk, le(Need, H))),
        boolean(Do0, and(Live, CapOk)),
        boolean(Do, and(Do0, NestOk)),
        boolean(Inc, or(incomplete, and(Live, not(and(CapOk, NestOk))))),
        affine(incomplete, 0, [1 * Inc]),
        affine(HT1, 1, [1 * HT]),
        affine(HT2, 2, [1 * HT]),
        % Pre-reserve N arg slots so nested write alloc cannot collide with outer S.
        affine(HTEnd, 0, [1 * HT2, 1 * Arity]),
        table_write(heap_tag, HT, STR, Do),
        table_write(heap_val, HT, HT1, Do),
        table_write(heap_tag, HT1, FUN, Do),
        table_write(heap_val, HT1, FidW, Do),
        select(heap_top, Do, HTEnd, heap_top),
        select(mode_read, Do, 0, mode_read)
    ],
    cir_lower_struct_ctx_enter(Pref, Active, Do, HT2, Arity, Config, OpsEnter),
    (   BindMode = put_bind
    ->  cir_lower_put_bind_through(Pref, RegW, HT, Do, Active, Config, OpsBind)
    ;   cir_lower_get_bind_unbound(Pref, RegW, HT, Do, Active, Config, OpsBind)
    ),
    cir_lower_reg_write_w(RegW, 0, HT, Do, Config, OpsReg),
    append([OpsNest, Head, OpsEnter, OpsBind, OpsReg], Ops).

cir_lower_put_list_w(RegW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    cir_fresh_prefix(pl_, Pref),
    cir_lower_list_write(Pref, RegW, Active, Config, put_bind, Ops).

cir_lower_get_list_w(RegW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    K = Config.deref_k,
    cir_tag_ref(REF),
    cir_tag_lis(LIS),
    cir_fresh_prefix(gl_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_rt', RT),
    atom_concat(Pref, '_rv', RV),
    atom_concat(Pref, '_d', D),
    atom_concat(Pref, '_sd', SD),
    atom_concat(Pref, '_dt', DT),
    atom_concat(Pref, '_dv', DV),
    atom_concat(Pref, '_unb', Unb),
    atom_concat(Pref, '_islis', IsLis),
    atom_concat(Pref, '_awrite0', ActWrite0),
    atom_concat(Pref, '_aread0', ActRead0),
    atom_concat(Pref, '_aread', ActRead),
    atom_concat(Pref, '_fail2', Fail2),
    atom_concat(Pref, '_inc_rd', IncRd),
    atom_concat(Pref, '_lisrem', LisRem),
    Gate = [
        boolean(Live, and(Active, and(not(fail), not(incomplete))))
    ],
    cir_lower_reg_read_w(RegW, Active, Config, RT, RV, OpsR),
    cir_lower_deref(K, RV, D, Active, OpsD),
    atom_concat(Pref, '_rd', PrefRd),
    cir_lower_struct_ctx_nest_ok(PrefRd, Config, NestOk, OpsNest),
    Classify = [
        select(SD, Active, D, 0),
        index_read(DT, heap_tag, SD),
        index_read(DV, heap_val, SD),
        boolean(Unb, and(eq(DT, REF), eq(DV, SD))),
        boolean(IsLis, eq(DT, LIS)),
        boolean(ActWrite0, and(Live, Unb)),
        boolean(ActRead0, and(Live, IsLis)),
        boolean(Fail2, or(fail, and(Live, and(not(Unb), not(IsLis))))),
        affine(fail, 0, [1 * Fail2]),
        boolean(ActRead, and(ActRead0, NestOk)),
        boolean(IncRd, or(incomplete, and(ActRead0, not(NestOk)))),
        affine(incomplete, 0, [1 * IncRd]),
        affine(LisRem, 2, []),
        select(mode_read, ActRead, 1, mode_read)
    ],
    cir_lower_struct_ctx_enter(PrefRd, Active, ActRead, DV, LisRem, Config, OpsEnter),
    cir_lower_list_write(Pref, RegW, ActWrite0, Config, get_bind, OpsW),
    append([Gate, OpsR, OpsD, OpsNest, Classify, OpsEnter, OpsW], Ops).

cir_lower_list_write(Pref, RegW, Active, Config, BindMode, Ops) :-
    H = Config.heap_size,
    cir_tag_lis(LIS),
    atom_concat(Pref, '_ht', HT),
    atom_concat(Pref, '_ht1', HT1),
    atom_concat(Pref, '_htend', HTEnd),
    atom_concat(Pref, '_need', Need),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_do0', Do0),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_lisrem', LisRem),
    cir_lower_struct_ctx_nest_ok(Pref, Config, NestOk, OpsNest),
    Head = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(HT, 0, [1 * heap_top]),
        affine(Need, 3, [1 * HT]),
        boolean(CapOk, le(Need, H)),
        boolean(Do0, and(Live, CapOk)),
        boolean(Do, and(Do0, NestOk)),
        boolean(Inc, or(incomplete, and(Live, not(and(CapOk, NestOk))))),
        affine(incomplete, 0, [1 * Inc]),
        affine(HT1, 1, [1 * HT]),
        affine(HTEnd, 3, [1 * HT]),
        affine(LisRem, 2, []),
        table_write(heap_tag, HT, LIS, Do),
        table_write(heap_val, HT, HT1, Do),
        % Pre-reserve head+tail so nested write alloc stays past this list.
        select(heap_top, Do, HTEnd, heap_top),
        select(mode_read, Do, 0, mode_read)
    ],
    cir_lower_struct_ctx_enter(Pref, Active, Do, HT1, LisRem, Config, OpsEnter),
    (   BindMode = put_bind
    ->  cir_lower_put_bind_through(Pref, RegW, HT, Do, Active, Config, OpsBind)
    ;   cir_lower_get_bind_unbound(Pref, RegW, HT, Do, Active, Config, OpsBind)
    ),
    cir_lower_reg_write_w(RegW, 0, HT, Do, Config, OpsReg),
    append([OpsNest, Head, OpsEnter, OpsBind, OpsReg], Ops).

%% set_variable: unbound at S, reg→S, S++, heap_top=max (ignore mode_read).
cir_lower_set_variable_w(RegW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    H = Config.heap_size,
    cir_fresh_prefix(sv_, Pref),
    atom_concat(Pref, '_s0', S0),
    atom_concat(Pref, '_ss', SS),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    Head = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(S0, 0, [1 * struct_ptr]),
        select(SS, Active, S0, 0),
        boolean(CapOk, lt(S0, H)),
        boolean(Do, and(Live, CapOk)),
        boolean(Inc, or(incomplete, and(Live, not(CapOk)))),
        affine(incomplete, 0, [1 * Inc]),
        table_write(heap_tag, SS, 0, Do),
        table_write(heap_val, SS, SS, Do)
    ],
    cir_lower_reg_write_w(RegW, 0, S0, Do, Config, OpsR),
    cir_lower_s_write_advance(Pref, S0, Do, Config, OpsA),
    append([Head, OpsR, OpsA], Ops).

%% set_value: REF→reg_addr at S (sharing); ignore mode_read.
cir_lower_set_value_w(RegW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    H = Config.heap_size,
    cir_fresh_prefix(sval_, Pref),
    atom_concat(Pref, '_s0', S0),
    atom_concat(Pref, '_ss', SS),
    atom_concat(Pref, '_rt', RT),
    atom_concat(Pref, '_rv', RV),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    Head = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(S0, 0, [1 * struct_ptr]),
        select(SS, Active, S0, 0),
        boolean(CapOk, lt(S0, H)),
        boolean(Do, and(Live, CapOk)),
        boolean(Inc, or(incomplete, and(Live, not(CapOk)))),
        affine(incomplete, 0, [1 * Inc])
    ],
    cir_lower_reg_read_w(RegW, Active, Config, RT, RV, OpsR),
    Write = [
        table_write(heap_tag, SS, 0, Do),
        table_write(heap_val, SS, RV, Do)
    ],
    cir_lower_s_write_advance(Pref, S0, Do, Config, OpsA),
    append([Head, OpsR, Write, OpsA], Ops).

%% set_constant: CON at S; ignore mode_read.
cir_lower_set_constant_w(ConstW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    H = Config.heap_size,
    cir_tag_con(CON),
    cir_fresh_prefix(sc_, Pref),
    atom_concat(Pref, '_s0', S0),
    atom_concat(Pref, '_ss', SS),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    Head = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(S0, 0, [1 * struct_ptr]),
        select(SS, Active, S0, 0),
        boolean(CapOk, lt(S0, H)),
        boolean(Do, and(Live, CapOk)),
        boolean(Inc, or(incomplete, and(Live, not(CapOk)))),
        affine(incomplete, 0, [1 * Inc]),
        table_write(heap_tag, SS, CON, Do),
        table_write(heap_val, SS, ConstW, Do)
    ],
    cir_lower_s_write_advance(Pref, S0, Do, Config, OpsA),
    append([Head, OpsA], Ops).

%% unify_variable: read → reg:=REF→S, S++; write → set_variable.
cir_lower_unify_variable_w(RegW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    cir_fresh_prefix(uvar_, Pref),
    atom_concat(Pref, '_aread', ActRead),
    atom_concat(Pref, '_awrite', ActWrite),
    ModeGate = [
        boolean(ActRead, and(Active, mode_read)),
        boolean(ActWrite, and(Active, not(mode_read)))
    ],
    cir_lower_unify_variable_read_w(RegW, ActRead, Pref, Config, OpsRead),
    cir_lower_set_variable_w(RegW, ActWrite, Config, OpsWrite),
    append([ModeGate, OpsRead, OpsWrite], Ops).

cir_lower_unify_variable_read_w(RegW, Active, Pref0, Config, Ops) :-
    H = Config.heap_size,
    atom_concat(Pref0, '_rd', Pref),
    atom_concat(Pref, '_s0', S0),
    atom_concat(Pref, '_ss', SS),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_do', Do),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_s1', S1),
    Head = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(S0, 0, [1 * struct_ptr]),
        select(SS, Active, S0, 0),
        boolean(CapOk, lt(S0, H)),
        boolean(Do, and(Live, CapOk)),
        boolean(Inc, or(incomplete, and(Live, not(CapOk)))),
        affine(incomplete, 0, [1 * Inc]),
        affine(S1, 1, [1 * S0]),
        select(struct_ptr, Do, S1, struct_ptr)
    ],
    cir_lower_reg_write_w(RegW, 0, S0, Do, Config, OpsR),
    cir_lower_struct_ctx_arg_done(Pref, Do, Config, OpsDone),
    append([Head, OpsR, OpsDone], Ops).

%% unify_constant: read → unify CON with heap[S], S++; write → set_constant.
cir_lower_unify_constant_w(ConstW, Active, Config0, Ops) :-
    cir_config_with_control(Config0, Config),
    cir_fresh_prefix(uc_, Pref),
    atom_concat(Pref, '_aread', ActRead),
    atom_concat(Pref, '_awrite', ActWrite),
    ModeGate = [
        boolean(ActRead, and(Active, mode_read)),
        boolean(ActWrite, and(Active, not(mode_read)))
    ],
    cir_lower_unify_constant_read_w(ConstW, ActRead, Pref, Config, OpsRead),
    cir_lower_set_constant_w(ConstW, ActWrite, Config, OpsWrite),
    append([ModeGate, OpsRead, OpsWrite], Ops).

cir_lower_unify_constant_read_w(ConstW, Active, Pref0, Config, Ops) :-
    K = Config.deref_k,
    H = Config.heap_size,
    cir_tag_con(CON),
    atom_concat(Pref0, '_rd', Pref),
    atom_concat(Pref, '_s0', S0),
    atom_concat(Pref, '_ss', SS),
    atom_concat(Pref, '_live_in', LiveIn),
    atom_concat(Pref, '_d', D),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_inc0', Inc0),
    Head = [
        boolean(LiveIn, and(Active, and(not(fail), not(incomplete)))),
        affine(S0, 0, [1 * struct_ptr]),
        select(SS, Active, S0, 0),
        boolean(CapOk, lt(S0, H)),
        boolean(Inc0, or(incomplete, and(LiveIn, not(CapOk)))),
        affine(incomplete, 0, [1 * Inc0])
    ],
    cir_lower_deref(K, SS, D, Active, OpsD),
    atom_concat(Pref, '_sd', SD),
    atom_concat(Pref, '_dt', DT),
    atom_concat(Pref, '_dv', DV),
    atom_concat(Pref, '_unb', Unb),
    atom_concat(Pref, '_iscon', IsCon),
    atom_concat(Pref, '_match', Match),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_dow', DoW),
    atom_concat(Pref, '_ok', Ok),
    atom_concat(Pref, '_fail2', Fail2),
    atom_concat(Pref, '_adv', DoAdv),
    Suffix = [
        select(SD, Active, D, 0),
        index_read(DT, heap_tag, SD),
        index_read(DV, heap_val, SD),
        boolean(Unb, and(eq(DT, 0), eq(DV, SD))),
        boolean(IsCon, eq(DT, CON)),
        boolean(Match, eq(DV, ConstW)),
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        boolean(DoW, and(Unb, Live)),
        table_write(heap_tag, SD, CON, DoW),
        table_write(heap_val, SD, ConstW, DoW),
        boolean(Ok, or(Unb, and(IsCon, Match))),
        boolean(Fail2, or(fail, and(not(Ok), Live))),
        affine(fail, 0, [1 * Fail2]),
        boolean(DoAdv, and(LiveIn, not(incomplete))),
        affine(struct_ptr, 0, [1 * S0, 1 * DoAdv])
    ],
    cir_lower_struct_ctx_arg_done(Pref, DoAdv, Config, OpsDone),
    append([Head, OpsD, Suffix, OpsDone], Ops).

%% One PDL step: unify top pair; on success rem replace/pop then deferred push.
%% PDL overflow → incomplete with no rem/push mutation.
cir_lower_pdl_step(Active, Config, Ops) :-
    MaxPdl = Config.max_pdl,
    K = Config.deref_k,
    cir_fresh_prefix(pdl_, Pref),
    atom_concat(Pref, '_live', Live),
    atom_concat(Pref, '_top0', Top0),
    atom_concat(Pref, '_idx', Idx),
    atom_concat(Pref, '_sidx', SafeIdx),
    atom_concat(Pref, '_a1', A1),
    atom_concat(Pref, '_a2', A2),
    atom_concat(Pref, '_rem', Rem),
    atom_concat(Pref, '_d1', D1),
    atom_concat(Pref, '_d2', D2),
    atom_concat(Pref, '_pa1', PA1),
    atom_concat(Pref, '_pa2', PA2),
    atom_concat(Pref, '_prem', PRem),
    atom_concat(Pref, '_dopush0', DoPush0),
    atom_concat(Pref, '_remgt1', RemGt1),
    atom_concat(Pref, '_top1', Top1),
    atom_concat(Pref, '_cap', CapOk),
    atom_concat(Pref, '_ovf', Ovf),
    atom_concat(Pref, '_inc', Inc),
    atom_concat(Pref, '_okmut', OkMut),
    atom_concat(Pref, '_dorep', DoRep),
    atom_concat(Pref, '_dopop', DoPop),
    atom_concat(Pref, '_a1n', A1n),
    atom_concat(Pref, '_a2n', A2n),
    atom_concat(Pref, '_remn', RemN),
    atom_concat(Pref, '_dopush', DoPush),
    atom_concat(Pref, '_spush', SafePush),
    atom_concat(Pref, '_top2', Top2),
    atom_concat(Pref, '_live2', Live2),
    Head = [
        boolean(Live, and(Active, and(not(fail), not(incomplete)))),
        affine(Top0, 0, [1 * pdl_top]),
        affine(Idx, -1, [1 * Top0]),
        select(SafeIdx, Active, Idx, 0),
        index_read(A1, pdl_a1, SafeIdx),
        index_read(A2, pdl_a2, SafeIdx),
        index_read(Rem, pdl_rem, SafeIdx)
    ],
    cir_lower_deref(K, A1, D1, Active, Deref1),
    cir_lower_deref(K, A2, D2, Active, Deref2),
    cir_lower_unify_cells(Pref, D1, D2, Active, Live, no_struct_adv, Config,
                          deferred_push(PA1, PA2, PRem, DoPush0), UnifyOps),
    Tail = [
        boolean(Live2, and(Active, and(not(fail), not(incomplete)))),
        boolean(RemGt1, gt(Rem, 1)),
        select(Top1, RemGt1, Top0, Idx),
        boolean(CapOk, lt(Top1, MaxPdl)),
        boolean(Ovf, and(DoPush0, and(Live2, not(CapOk)))),
        boolean(Inc, or(incomplete, Ovf)),
        affine(incomplete, 0, [1 * Inc]),
        boolean(OkMut, and(Live2, not(Ovf))),
        boolean(DoRep, and(OkMut, RemGt1)),
        boolean(DoPop, and(OkMut, not(RemGt1))),
        affine(A1n, 1, [1 * A1]),
        affine(A2n, 1, [1 * A2]),
        affine(RemN, -1, [1 * Rem]),
        table_write(pdl_a1, SafeIdx, A1n, DoRep),
        table_write(pdl_a2, SafeIdx, A2n, DoRep),
        table_write(pdl_rem, SafeIdx, RemN, DoRep),
        boolean(DoPush, and(DoPush0, and(OkMut, CapOk))),
        select(SafePush, DoPush, Top1, 0),
        table_write(pdl_a1, SafePush, PA1, DoPush),
        table_write(pdl_a2, SafePush, PA2, DoPush),
        table_write(pdl_rem, SafePush, PRem, DoPush),
        affine(Top2, 0, [1 * Top1, 1 * DoPush]),
        select(pdl_top, OkMut, Top2, pdl_top)
    ],
    append([Head, Deref1, Deref2, UnifyOps, Tail], Ops).

% ---------------------------------------------------------------------------
% High-level runners
% ---------------------------------------------------------------------------

cir_machine(H, R, Decls, State, Config) :-
    cir_default_decls(H, R, Decls),
    cir_init_state(Decls, State0),
    % Default: empty heap, heap_top=0, mode_read=1.
    cir_set_wire(State0, mode_read, 1, State),
    Config = config{decls: Decls, deref_k: 8, heap_size: H, reg_size: R}.

%% cir_absorbing_halt(+State0, -State, -Status) is semidet.
%  Succeeds when fail or incomplete is already set; State is unchanged
%  aside from latching status to match the existing halt wire.
cir_absorbing_halt(State0, State, Status) :-
    cir_get_wire(State0, fail, Fail),
    cir_get_wire(State0, incomplete, Inc),
    (   Fail =:= 1
    ->  Status = fail,
        State = State0.put(status, fail)
    ;   Inc =:= 1
    ->  Status = incomplete,
        State = State0.put(status, incomplete)
    ).

cir_run_deref(K, State0, Addr, State, Result) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  Result = result{addr: Addr, status: Status}
    ;   cir_lower_deref(K, start_addr, end_addr, 1, Ops0),
        Ops = [affine(start_addr, Addr, []) | Ops0],
        cir_state_decls(State0, Decls2),
        cir_eval(Decls2, Ops, State0, State1),
        cir_lookup(State1, end_addr, EndAddr),
        cir_get_status(State1, Status),
        (   Status == incomplete
        ->  cir_set_incomplete(State1, State)
        ;   State = State1
        ),
        Result = result{addr: EndAddr, status: Status}
    ).

cir_state_decls(State, decls(Tables, Wires)) :-
    dict_pairs(State.tables, _, TPairs),
    dict_pairs(State.wires, _, WPairs),
    maplist(cir_pair_table_decl(State), TPairs, Tables),
    maplist(cir_pair_wire_decl(State), WPairs, Wires).

cir_pair_table_decl(State, Name-Vals, state_table(Name, size(N), Grid)) :-
    length(Vals, N),
    (   get_dict(Name, State.grids, Grid) -> true ; Grid = grid(0, 1_000_000) ).

cir_pair_wire_decl(State, Name-_, state_wire(Name, Grid)) :-
    (   get_dict(Name, State.grids, Grid) -> true ; Grid = grid(0, 1_000_000) ).

%% cir_state_deref_k(+State, -K) is det.
%  Read the state's deref bound (default 8). Step/runner Config and the
%  reference WAM must share this value for parity.
cir_state_deref_k(State, K) :-
    (   get_dict(deref_k, State, K0), integer(K0), K0 >= 1
    ->  K = K0
    ;   K = 8
    ).

%% cir_require_matching_deref_k(+Config, +State) is det.
%  Guard against silent Config/State deref_k drift (M2a / #4415).
%  Raises domain_error(deref_k_mismatch(...), ...) when they disagree.
cir_require_matching_deref_k(Config, State) :-
    get_dict(deref_k, Config, KC),
    (   get_dict(deref_k, State, KS)
    ->  (   integer(KS), KS >= 1, KC =:= KS
        ->  true
        ;   domain_error(deref_k_mismatch(config=KC, state=KS),
                         cir_require_matching_deref_k/2)
        )
    ;   (   KC =:= 8
        ->  true
        ;   domain_error(deref_k_mismatch(config=KC, state=default(8)),
                         cir_require_matching_deref_k/2)
        )
    ).

cir_state_config(State0, Config) :-
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_state_deref_k(State0, K),
    Config0 = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
    cir_config_with_control(Config0, Config).

cir_run_put_variable(Xn, Ai, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_put_variable(Xn, Ai, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_get_constant(ConstId, Ai, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_get_constant(ConstId, Ai, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_unify_value(Vn, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_unify_value(Vn, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_get_variable(Xn, Ai, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_get_variable(Xn, Ai, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_get_value(Xn, Ai, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_get_value(Xn, Ai, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_proceed(State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_proceed_w(1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_get_structure(Fid, Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_get_structure_w(Fid, Reg, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_get_list(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_get_list_w(Reg, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_put_structure(Fid, Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_put_structure_w(Fid, Reg, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_put_list(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_put_list_w(Reg, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_unify_variable(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_unify_variable_w(Reg, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_unify_constant(ConstId, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_unify_constant_w(ConstId, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_set_variable(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_set_variable_w(Reg, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_set_value(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_set_value_w(Reg, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

cir_run_set_constant(ConstId, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        cir_lower_set_constant_w(ConstId, 1, Config, Ops),
        cir_eval(Config.decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

% ---------------------------------------------------------------------------
% Step circuit (Milestone 2a + 2c)
% ---------------------------------------------------------------------------

%% cir_lower_step(+Config, +CodeLen, -Ops) is det.
%  One WAM step: if pdl_top>0, run one PDL unify (no fetch / no P advance);
%  else LiveIn → check P → fetch → Active-gated opcode branches → advance P
%  when the step stayed live, did not become incomplete/done, and did not
%  transfer control (call/execute/proceed). Fail still advances P for
%  non-transfer instructions.
cir_lower_step(Config0, CodeLen, Ops) :-
    must_be(positive_integer, CodeLen),
    put_dict(code_len, Config0, CodeLen, Config1),
    cir_config_with_control(Config1, Config),
    cir_fresh_prefix(st_, Pref),
    atom_concat(Pref, '_live', LiveIn),
    atom_concat(Pref, '_haspdl', HasPdl),
    atom_concat(Pref, '_actpdl', ActPdl),
    atom_concat(Pref, '_pin', PInRange),
    atom_concat(Pref, '_dofetch', DoFetch),
    atom_concat(Pref, '_oor', Por),
    atom_concat(Pref, '_inc_oor', IncOor),
    atom_concat(Pref, '_safep', SafeP),
    atom_concat(Pref, '_op', Op),
    atom_concat(Pref, '_a1', A1),
    atom_concat(Pref, '_a2', A2),
    atom_concat(Pref, '_agc', ActGC),
    atom_concat(Pref, '_agv', ActGV),
    atom_concat(Pref, '_ague', ActGUE),
    atom_concat(Pref, '_apv', ActPV),
    atom_concat(Pref, '_auv', ActUV),
    atom_concat(Pref, '_apr', ActPR),
    atom_concat(Pref, '_apc', ActPC),
    atom_concat(Pref, '_apu', ActPU),
    atom_concat(Pref, '_acl', ActCL),
    atom_concat(Pref, '_aex', ActEX),
    atom_concat(Pref, '_aal', ActAL),
    atom_concat(Pref, '_adl', ActDL),
    atom_concat(Pref, '_ags', ActGS),
    atom_concat(Pref, '_agl', ActGL),
    atom_concat(Pref, '_auvar', ActUVar),
    atom_concat(Pref, '_aucon', ActUCon),
    atom_concat(Pref, '_aps', ActPS),
    atom_concat(Pref, '_apl', ActPL),
    atom_concat(Pref, '_asvar', ActSVar),
    atom_concat(Pref, '_asval', ActSVal),
    atom_concat(Pref, '_ascon', ActSCon),
    atom_concat(Pref, '_jump', Jumped),
    atom_concat(Pref, '_doadv', DoAdv),
    atom_concat(Pref, '_pentry', PEntry),
    atom_concat(Pref, '_padv', PAdv),
    atom_concat(Pref, '_pnext', PNext),
    cir_op_get_constant(OGC),
    cir_op_get_variable(OGV),
    cir_op_get_value(OGUE),
    cir_op_put_variable(OPV),
    cir_op_unify_value(OUV),
    cir_op_proceed(OPR),
    cir_op_put_constant(OPC),
    cir_op_put_value(OPU),
    cir_op_call(OCL),
    cir_op_execute(OEX),
    cir_op_allocate(OAL),
    cir_op_deallocate(ODL),
    cir_op_get_structure(OGS),
    cir_op_get_list(OGL),
    cir_op_unify_variable(OUVar),
    cir_op_unify_constant(OUCon),
    cir_op_put_structure(OPS),
    cir_op_put_list(OPL),
    cir_op_set_variable(OSVar),
    cir_op_set_value(OSVal),
    cir_op_set_constant(OSCon),
    (   cir_decl_wire(Config.decls, pdl_top, _)
    ->  HasPdlExpr = gt(pdl_top, 0)
    ;   HasPdlExpr = 0
    ),
    Head = [
        affine(PEntry, 0, [1 * p]),
        boolean(LiveIn, and(not(fail), and(not(incomplete), not(done)))),
        boolean(HasPdl, HasPdlExpr),
        boolean(ActPdl, and(LiveIn, HasPdl)),
        boolean(PInRange, and(ge(p, 0), lt(p, CodeLen))),
        boolean(DoFetch, and(LiveIn, and(PInRange, not(HasPdl)))),
        boolean(Por, and(LiveIn, and(not(HasPdl), not(PInRange)))),
        boolean(IncOor, or(incomplete, Por)),
        affine(incomplete, 0, [1 * IncOor]),
        select(SafeP, DoFetch, p, 0),
        index_read(Op, code_op, SafeP),
        index_read(A1, code_a1, SafeP),
        index_read(A2, code_a2, SafeP),
        boolean(ActGC, and(DoFetch, eq(Op, OGC))),
        boolean(ActGV, and(DoFetch, eq(Op, OGV))),
        boolean(ActGUE, and(DoFetch, eq(Op, OGUE))),
        boolean(ActPV, and(DoFetch, eq(Op, OPV))),
        boolean(ActUV, and(DoFetch, eq(Op, OUV))),
        boolean(ActPR, and(DoFetch, eq(Op, OPR))),
        boolean(ActPC, and(DoFetch, eq(Op, OPC))),
        boolean(ActPU, and(DoFetch, eq(Op, OPU))),
        boolean(ActCL, and(DoFetch, eq(Op, OCL))),
        boolean(ActEX, and(DoFetch, eq(Op, OEX))),
        boolean(ActAL, and(DoFetch, eq(Op, OAL))),
        boolean(ActDL, and(DoFetch, eq(Op, ODL))),
        boolean(ActGS, and(DoFetch, eq(Op, OGS))),
        boolean(ActGL, and(DoFetch, eq(Op, OGL))),
        boolean(ActUVar, and(DoFetch, eq(Op, OUVar))),
        boolean(ActUCon, and(DoFetch, eq(Op, OUCon))),
        boolean(ActPS, and(DoFetch, eq(Op, OPS))),
        boolean(ActPL, and(DoFetch, eq(Op, OPL))),
        boolean(ActSVar, and(DoFetch, eq(Op, OSVar))),
        boolean(ActSVal, and(DoFetch, eq(Op, OSVal))),
        boolean(ActSCon, and(DoFetch, eq(Op, OSCon)))
    ],
    (   cir_decl_wire(Config.decls, pdl_top, _)
    ->  cir_lower_pdl_step(ActPdl, Config, OpsPdl)
    ;   OpsPdl = []
    ),
    cir_lower_get_constant_w(A1, A2, ActGC, Config, OpsGC),
    cir_lower_get_variable_w(A1, A2, ActGV, Config, OpsGV),
    cir_lower_get_value_w(A1, A2, ActGUE, Config, OpsGUE),
    cir_lower_put_variable_w(A1, A2, ActPV, Config, OpsPV),
    cir_lower_unify_value_w(A1, ActUV, Config, OpsUV),
    cir_lower_proceed_w(ActPR, Config, OpsPR),
    cir_lower_put_constant_w(A1, A2, ActPC, Config, OpsPC),
    cir_lower_put_value_w(A1, A2, ActPU, Config, OpsPU),
    cir_lower_call_w(A1, ActCL, Config, OpsCL),
    cir_lower_execute_w(A1, ActEX, Config, OpsEX),
    cir_lower_allocate_w(ActAL, Config, OpsAL),
    cir_lower_deallocate_w(ActDL, Config, OpsDL),
    (   cir_config_compounds(Config)
    ->  cir_lower_get_structure_w(A1, A2, ActGS, Config, OpsGS),
        cir_lower_get_list_w(A1, ActGL, Config, OpsGL),
        cir_lower_unify_variable_w(A1, ActUVar, Config, OpsUVar),
        cir_lower_unify_constant_w(A1, ActUCon, Config, OpsUCon),
        cir_lower_put_structure_w(A1, A2, ActPS, Config, OpsPS),
        cir_lower_put_list_w(A1, ActPL, Config, OpsPL),
        cir_lower_set_variable_w(A1, ActSVar, Config, OpsSVar),
        cir_lower_set_value_w(A1, ActSVal, Config, OpsSVal),
        cir_lower_set_constant_w(A1, ActSCon, Config, OpsSCon),
        OpsCompound = [OpsGS, OpsGL, OpsUVar, OpsUCon, OpsPS, OpsPL,
                       OpsSVar, OpsSVal, OpsSCon]
    ;   OpsCompound = []
    ),
    Tail = [
        boolean(Jumped, or(ActCL, or(ActEX, ActPR))),
        boolean(DoAdv, and(LiveIn, and(not(HasPdl),
                     and(not(incomplete), and(not(done), not(Jumped)))))),
        affine(PAdv, 1, [1 * PEntry]),
        select(PNext, DoAdv, PAdv, p),
        affine(p, 0, [1 * PNext])
    ],
    append([Head, OpsPdl, OpsGC, OpsGV, OpsGUE, OpsPV, OpsUV, OpsPR,
            OpsPC, OpsPU, OpsCL, OpsEX, OpsAL, OpsDL | OpsCompound], Parts0),
    append(Parts0, Tail, Ops).

%% cir_run_step(+State0, -State, -Status) is det.
%  Evaluate one step circuit against a state that already holds code_*
%  tables and p/done wires. Rebuilds the step lowering (for tests);
%  production runners should use cir_run_step_ops/4 with precompiled ops.
cir_run_step(State0, State, Status) :-
    (   cir_step_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_decls(State0, Decls),
        cir_decl_table(Decls, heap_tag, H, _),
        cir_decl_table(Decls, reg_tag, R, _),
        cir_decl_table(Decls, code_op, CodeLen, _),
        cir_state_deref_k(State0, K),
        Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
        cir_lower_step(Config, CodeLen, Ops),
        cir_eval(Decls, Ops, State0, State),
        cir_get_status(State, Status)
    ).

%% cir_run_step_ops(+Decls, +CompiledOps, +State0, -State) is det.
%  One step using ops from cir_compile_ops/3 (expand+materialize once).
cir_run_step_ops(Decls, CompiledOps, State0, State) :-
    (   cir_step_absorbing_halt(State0, State, _Status)
    ->  true
    ;   cir_eval_compiled(Decls, CompiledOps, State0, State)
    ).

%% Absorbing halt for step mode also treats done=1 as a no-op halt
%% (status stays ok).
cir_step_absorbing_halt(State0, State, Status) :-
    cir_get_wire(State0, fail, Fail),
    cir_get_wire(State0, incomplete, Inc),
    cir_get_wire(State0, done, Done),
    (   Fail =:= 1
    ->  Status = fail,
        State = State0.put(status, fail)
    ;   Inc =:= 1
    ->  Status = incomplete,
        State = State0.put(status, incomplete)
    ;   Done =:= 1
    ->  Status = ok,
        State = State0.put(status, ok)
    ).

%% cir_run_steps(+State0, +MaxSteps, -State, -Status) is det.
%  Repeat cir_run_step until done, fail, incomplete, or MaxSteps exhausted
%  (exhausted → incomplete). Prefer cir_run_steps_ops/5 with precompiled ops.
cir_run_steps(State0, MaxSteps, State, Status) :-
    must_be(nonneg, MaxSteps),
    cir_state_decls(State0, Decls),
    cir_decl_table(Decls, heap_tag, H, _),
    cir_decl_table(Decls, reg_tag, R, _),
    cir_decl_table(Decls, code_op, CodeLen, _),
    cir_state_deref_k(State0, K),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R},
    cir_lower_step(Config, CodeLen, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    cir_run_steps_ops(Decls, Compiled, State0, MaxSteps, State),
    cir_get_status(State, Status).

%% cir_run_steps_ops(+Decls, +CompiledOps, +State0, +MaxSteps, -State) is det.
cir_run_steps_ops(Decls, CompiledOps, State0, MaxSteps, State) :-
    must_be(nonneg, MaxSteps),
    cir_run_steps_loop_ops(Decls, CompiledOps, State0, MaxSteps, State).

cir_run_steps_loop_ops(_Decls, _Ops, State0, Left, State) :-
    cir_get_wire(State0, fail, Fail),
    cir_get_wire(State0, incomplete, Inc),
    cir_get_wire(State0, done, Done),
    (   Fail =:= 1
    ->  State = State0.put(status, fail)
    ;   Inc =:= 1
    ->  State = State0.put(status, incomplete)
    ;   Done =:= 1
    ->  State = State0.put(status, ok)
    ;   Left =< 0
    ->  cir_set_incomplete(State0, State)
    ;   fail
    ), !.
cir_run_steps_loop_ops(Decls, Ops, State0, Left, State) :-
    cir_eval_compiled(Decls, Ops, State0, State1),
    Left1 is Left - 1,
    cir_run_steps_loop_ops(Decls, Ops, State1, Left1, State).

% ---------------------------------------------------------------------------
% Reference WAM (exact, same encoding) — source of truth for parity
% ---------------------------------------------------------------------------

%% Cell encoding: tag 0=REF, 1=CON, 2=STR, 3=LIS.
%% Unbound = REF cell with val == its own address.

ref_wam_cell(State, heap, Addr, Tag, Val) :-
    cir_get_table(State, heap_tag, Tags),
    cir_get_table(State, heap_val, Vals),
    nth0(Addr, Tags, Tag),
    nth0(Addr, Vals, Val).

ref_wam_set_cell(State0, heap, Addr, Tag, Val, State) :-
    cir_get_table(State0, heap_tag, Tags0),
    cir_get_table(State0, heap_val, Vals0),
    cir_list_set(Tags0, Addr, Tag, Tags),
    cir_list_set(Vals0, Addr, Val, Vals),
    cir_set_table(State0, heap_tag, Tags, S1),
    cir_set_table(S1, heap_val, Vals, State).

ref_wam_reg(State, Reg, Tag, Val) :-
    cir_get_table(State, reg_tag, Tags),
    cir_get_table(State, reg_val, Vals),
    nth0(Reg, Tags, Tag),
    nth0(Reg, Vals, Val).

ref_wam_set_reg(State0, Reg, Tag, Val, State) :-
    cir_get_table(State0, reg_tag, Tags0),
    cir_get_table(State0, reg_val, Vals0),
    cir_list_set(Tags0, Reg, Tag, Tags),
    cir_list_set(Vals0, Reg, Val, Vals),
    cir_set_table(State0, reg_tag, Tags, S1),
    cir_set_table(S1, reg_val, Vals, State).

%% ref_wam_deref(+K, +State0, +Addr, -State, -Result)
%  Result = result{addr:A, status:ok|fail|incomplete}
%  Absorbing halt on entry: state unchanged, prior status preserved.
%  On newly detected incomplete, only the incomplete/status wires change.
ref_wam_deref(K, State0, Addr, State, Result) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  Result = result{addr: Addr, status: Status}
    ;   cir_get_wire(State0, heap_top, HT),
        cir_get_table(State0, heap_tag, Tags),
        length(Tags, Cap),
        ref_deref_loop(K, State0, Addr, HT, Cap, FinalAddr, Status0),
        (   ( FinalAddr < 0 ; FinalAddr >= Cap ; FinalAddr >= HT )
        ->  Status = incomplete
        ;   Status = Status0
        ),
        (   Status == incomplete
        ->  cir_set_incomplete(State0, State)
        ;   State = State0
        ),
        Result = result{addr: FinalAddr, status: Status}
    ).

ref_deref_loop(K, State, Addr, HT, Cap, Final, Status) :-
    (   ( Addr < 0 ; Addr >= Cap ; Addr >= HT )
    ->  Final = Addr,
        Status = incomplete
    ;   ref_wam_cell(State, heap, Addr, Tag, Val),
        cir_tag_ref(REF),
        (   Tag =:= REF, Val =\= Addr
        ->  (   K =< 0
            ->  Final = Addr,
                Status = incomplete
            ;   K1 is K - 1,
                ref_deref_loop(K1, State, Val, HT, Cap, Final, Status)
            )
        ;   Final = Addr,
            Status = ok
        )
    ).

ref_wam_put_variable(Xn, Ai, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_get_wire(State0, heap_top, HT),
        cir_get_table(State0, heap_tag, Tags),
        length(Tags, Cap),
        (   HT >= Cap
        ->  cir_set_incomplete(State0, State),
            Status = incomplete
        ;   cir_tag_ref(REF),
            ref_wam_set_cell(State0, heap, HT, REF, HT, S1),
            (   ref_wam_set_reg_enc(S1, Xn, REF, HT, S2),
                ref_wam_set_reg_enc(S2, Ai, REF, HT, S3)
            ->  HT1 is HT + 1,
                cir_set_wire(S3, heap_top, HT1, State),
                Status = ok
            ;   cir_set_incomplete(State0, State),
                Status = incomplete
            )
        )
    ).

ref_wam_put_value(Src, Dst, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   (   ref_wam_get_reg(State0, Src, Tag, Val, _),
            ref_wam_set_reg_enc(State0, Dst, Tag, Val, State)
        ->  Status = ok
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

ref_wam_put_constant(ConstId, Ai, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_get_wire(State0, heap_top, HT),
        cir_get_table(State0, heap_tag, Tags),
        length(Tags, Cap),
        (   HT >= Cap
        ->  cir_set_incomplete(State0, State),
            Status = incomplete
        ;   cir_tag_ref(REF),
            cir_tag_con(CON),
            ref_wam_set_cell(State0, heap, HT, CON, ConstId, S1),
            (   ref_wam_set_reg_enc(S1, Ai, REF, HT, S2)
            ->  HT1 is HT + 1,
                cir_set_wire(S2, heap_top, HT1, State),
                Status = ok
            ;   cir_set_incomplete(State0, State),
                Status = incomplete
            )
        )
    ).

ref_wam_get_constant(ConstId, Ai, State0, State, Status) :-
    cir_state_config(State0, Config),
    ref_wam_get_constant(ConstId, Ai, Config, State0, State, Status).

%% Config-taking form: uses Config.deref_k and rejects Config/State drift.
ref_wam_get_constant(ConstId, Ai, Config, State0, State, Status) :-
    cir_require_matching_deref_k(Config, State0),
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   (   ref_wam_get_reg(State0, Ai, _RTag, Start, _)
        ->  K = Config.deref_k,
            ref_wam_deref(K, State0, Start, _DerefState, result{addr: Addr, status: DStatus}),
            (   DStatus == incomplete
            ->  cir_set_incomplete(State0, State),
                Status = incomplete
            ;   ref_wam_cell(State0, heap, Addr, Tag, Val),
                cir_tag_ref(REF),
                cir_tag_con(CON),
                (   Tag =:= REF, Val =:= Addr
                ->  ref_wam_set_cell(State0, heap, Addr, CON, ConstId, State),
                    Status = ok
                ;   Tag =:= CON, Val =:= ConstId
                ->  State = State0,
                    Status = ok
                ;   cir_set_wire(State0, fail, 1, S1),
                    State = S1.put(status, fail),
                    Status = fail
                )
            )
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

ref_wam_unify_value(Vn, State0, State, Status) :-
    cir_state_config(State0, Config),
    ref_wam_unify_value(Vn, Config, State0, State, Status).

ref_wam_unify_value(Vn, Config, State0, State, Status) :-
    cir_require_matching_deref_k(Config, State0),
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_get_wire(State0, mode_read, Mode),
        (   Mode =:= 0
        ->  ref_wam_set_value(Vn, State0, State, Status)
        ;   cir_get_wire(State0, struct_ptr, S),
            (   ref_wam_get_reg(State0, Vn, _RT, AReg, _)
            ->  ref_wam_unify_addrs(Config, State0, AReg, S, advance_s(S), State, Status)
            ;   cir_set_incomplete(State0, State),
                Status = incomplete
            )
        )
    ).

ref_wam_call(Entry, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        CodeLen = Config.code_len,
        cir_get_wire(State0, p, P),
        Ret is P + 1,
        (   Ret =< CodeLen, Entry >= 0, Entry < CodeLen
        ->  cir_set_wire(State0, cp, Ret, S1),
            cir_set_wire(S1, p, Entry, State),
            Status = ok
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

ref_wam_execute(Entry, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        CodeLen = Config.code_len,
        (   Entry >= 0, Entry < CodeLen
        ->  cir_set_wire(State0, p, Entry, State),
            Status = ok
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

ref_wam_allocate(State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        MaxEnv = Config.max_env,
        cir_get_wire(State0, env_top, Top),
        (   Top >= MaxEnv
        ->  cir_set_incomplete(State0, State),
            Status = incomplete
        ;   cir_get_wire(State0, e, E),
            cir_get_wire(State0, cp, CP),
            cir_get_table(State0, env_ce, CEs0),
            cir_get_table(State0, env_cp, CPs0),
            cir_list_set(CEs0, Top, E, CEs),
            cir_list_set(CPs0, Top, CP, CPs),
            cir_set_table(State0, env_ce, CEs, S1),
            cir_set_table(S1, env_cp, CPs, S2),
            cir_set_wire(S2, e, Top, S3),
            Top1 is Top + 1,
            cir_set_wire(S3, env_top, Top1, State),
            Status = ok
        )
    ).

ref_wam_deallocate(State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        MaxEnv = Config.max_env,
        cir_get_wire(State0, e, E),
        cir_get_wire(State0, env_top, Top),
        (   E < Top, E < MaxEnv
        ->  cir_get_table(State0, env_ce, CEs),
            cir_get_table(State0, env_cp, CPs),
            nth0(E, CEs, CE),
            nth0(E, CPs, SCP),
            cir_set_wire(State0, cp, SCP, S1),
            cir_set_wire(S1, e, CE, S2),
            cir_set_wire(S2, env_top, E, State),
            Status = ok
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

%% get_variable(Xn, Ai): copy register Ai into Xn (X or Y encodings).
ref_wam_get_variable(Xn, Ai, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   (   ref_wam_get_reg(State0, Ai, Tag, Val, S1)
        ->  (   ref_wam_set_reg_enc(S1, Xn, Tag, Val, State)
            ->  Status = ok
            ;   cir_set_incomplete(State0, State),
                Status = incomplete
            )
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

%% get_value(Xn, Ai): unify heap cells of reg Xn and reg Ai (no S advance).
ref_wam_get_value(Xn, Ai, State0, State, Status) :-
    cir_state_config(State0, Config),
    ref_wam_get_value(Xn, Ai, Config, State0, State, Status).

ref_wam_get_value(Xn, Ai, Config, State0, State, Status) :-
    cir_require_matching_deref_k(Config, State0),
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   (   ref_wam_get_reg(State0, Xn, _T1, A1, _),
            ref_wam_get_reg(State0, Ai, _T2, A2, _)
        ->  ref_wam_unify_addrs(Config, State0, A1, A2, no_s, State, Status)
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

ref_wam_proceed(State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_decls(State0, Decls),
        (   cir_decl_wire(Decls, cp, _)
        ->  cir_get_wire(State0, cp, CP),
            cir_decl_table(Decls, code_op, CodeLen, _),
            cir_set_wire(State0, p, CP, S1),
            (   CP =:= CodeLen
            ->  cir_set_wire(S1, done, 1, State)
            ;   State = S1
            ),
            Status = ok
        ;   cir_set_wire(State0, done, 1, State),
            Status = ok
        )
    ).

%% Register access with A/X/Y encoding. Fails if Y has no frame.
ref_wam_get_reg(State, Enc, Tag, Val, State) :-
    cir_decode_reg(Enc, a, Idx), !,
    ref_wam_reg(State, Idx, Tag, Val).
ref_wam_get_reg(State, Enc, Tag, Val, State) :-
    cir_decode_reg(Enc, x, Idx), !,
    (   cir_get_table(State, xreg_tag, Tags)
    ->  cir_get_table(State, xreg_val, Vals),
        nth0(Idx, Tags, Tag),
        nth0(Idx, Vals, Val)
    ;   % M1 layout without xreg: treat X like A (legacy shared file).
        ref_wam_reg(State, Idx, Tag, Val)
    ).
ref_wam_get_reg(State, Enc, Tag, Val, State) :-
    cir_decode_reg(Enc, y, Yi),
    cir_state_config(State, Config),
    MaxY = Config.max_y,
    MaxEnv = Config.max_env,
    cir_get_wire(State, e, E),
    cir_get_wire(State, env_top, Top),
    E < Top, E < MaxEnv, Yi >= 0, Yi < MaxY, !,
    Idx is E * MaxY + Yi,
    cir_get_table(State, env_y_tag, Tags),
    cir_get_table(State, env_y_val, Vals),
    nth0(Idx, Tags, Tag),
    nth0(Idx, Vals, Val).

ref_wam_set_reg_enc(State0, Enc, Tag, Val, State) :-
    cir_decode_reg(Enc, a, Idx), !,
    ref_wam_set_reg(State0, Idx, Tag, Val, State).
ref_wam_set_reg_enc(State0, Enc, Tag, Val, State) :-
    cir_decode_reg(Enc, x, Idx), !,
    (   cir_get_table(State0, xreg_tag, Tags0)
    ->  cir_get_table(State0, xreg_val, Vals0),
        cir_list_set(Tags0, Idx, Tag, Tags),
        cir_list_set(Vals0, Idx, Val, Vals),
        cir_set_table(State0, xreg_tag, Tags, S1),
        cir_set_table(S1, xreg_val, Vals, State)
    ;   ref_wam_set_reg(State0, Idx, Tag, Val, State)
    ).
ref_wam_set_reg_enc(State0, Enc, Tag, Val, State) :-
    cir_decode_reg(Enc, y, Yi),
    cir_state_config(State0, Config),
    MaxY = Config.max_y,
    MaxEnv = Config.max_env,
    cir_get_wire(State0, e, E),
    cir_get_wire(State0, env_top, Top),
    E < Top, E < MaxEnv, Yi >= 0, Yi < MaxY, !,
    Idx is E * MaxY + Yi,
    cir_get_table(State0, env_y_tag, Tags0),
    cir_get_table(State0, env_y_val, Vals0),
    cir_list_set(Tags0, Idx, Tag, Tags),
    cir_list_set(Vals0, Idx, Val, Vals),
    cir_set_table(State0, env_y_tag, Tags, S1),
    cir_set_table(S1, env_y_val, Vals, State).

%% Shared unify of two heap addresses (after deref). Adv = no_s | advance_s(S0).
%% PushMode = direct | deferred(-Push) where Push = none | push(A1,A2,Rem).
ref_wam_unify_addrs(Config, State0, Addr1, Addr2, Adv, State, Status) :-
    ref_wam_unify_addrs(Config, State0, Addr1, Addr2, Adv, direct, State, Status).

ref_wam_unify_addrs(Config, State0, Addr1, Addr2, Adv, PushMode, State, Status) :-
    K = Config.deref_k,
    ref_wam_deref(K, State0, Addr1, _DS1, result{addr: D1, status: St1}),
    ref_wam_deref(K, State0, Addr2, _DS2, result{addr: D2, status: St2}),
    (   (St1 == incomplete ; St2 == incomplete)
    ->  cir_set_incomplete(State0, State),
        Status = incomplete,
        ref_wam_pushmode_none(PushMode)
    ;   ref_wam_cell(State0, heap, D1, T1, V1),
        ref_wam_cell(State0, heap, D2, T2, V2),
        cir_tag_ref(REF),
        cir_tag_str(STR),
        cir_tag_lis(LIS),
        (   T1 =:= REF, V1 =:= D1 -> Unb1 = true ; Unb1 = false ),
        (   T2 =:= REF, V2 =:= D2 -> Unb2 = true ; Unb2 = false ),
        (   T1 =:= T2, V1 =:= V2
        ->  ref_wam_after_unify(State0, Adv, ok, State, Status),
            ref_wam_pushmode_none(PushMode)
        ;   Unb1 == true, Unb2 == true
        ->  ref_wam_set_cell(State0, heap, D1, REF, D2, S2),
            ref_wam_after_unify(S2, Adv, ok, State, Status),
            ref_wam_pushmode_none(PushMode)
        ;   Unb1 == true
        ->  ref_wam_set_cell(State0, heap, D1, T2, V2, S2),
            ref_wam_after_unify(S2, Adv, ok, State, Status),
            ref_wam_pushmode_none(PushMode)
        ;   Unb2 == true
        ->  ref_wam_set_cell(State0, heap, D2, T1, V1, S2),
            ref_wam_after_unify(S2, Adv, ok, State, Status),
            ref_wam_pushmode_none(PushMode)
        ;   Unb1 == false, Unb2 == false,
            T1 =:= STR, T2 =:= STR,
            cir_decl_wire(Config.decls, pdl_top, _)
        ->  ref_wam_unify_both_str(Config, State0, V1, V2, Adv, PushMode, State, Status)
        ;   Unb1 == false, Unb2 == false,
            T1 =:= LIS, T2 =:= LIS,
            cir_decl_wire(Config.decls, pdl_top, _)
        ->  ref_wam_emit_push(Config, State0, Adv, PushMode, V1, V2, 2, State, Status)
        ;   Unb1 == false, Unb2 == false,
            T1 =:= T2,
            ( T1 =:= STR ; T1 =:= LIS )
        ->  cir_set_incomplete(State0, State),
            Status = incomplete,
            ref_wam_pushmode_none(PushMode)
        ;   cir_set_wire(State0, fail, 1, SF),
            ref_wam_after_unify(SF, Adv, fail, State, Status),
            ref_wam_pushmode_none(PushMode)
        )
    ).

ref_wam_pushmode_none(direct) :- !.
ref_wam_pushmode_none(deferred(none)).

ref_wam_unify_both_str(Config, State0, FunAddr1, FunAddr2, Adv, PushMode, State, Status) :-
    cir_tag_fun(FUN),
    MaxFun = Config.max_functors,
    ref_wam_cell(State0, heap, FunAddr1, FT1, FV1),
    ref_wam_cell(State0, heap, FunAddr2, FT2, FV2),
    (   FT1 =:= FUN, FT2 =:= FUN, FV1 =:= FV2, FV1 >= 0, FV1 < MaxFun
    ->  cir_get_table(State0, functor_arity, Arities),
        nth0(FV1, Arities, Arity),
        (   Arity =:= 0
        ->  ref_wam_after_unify(State0, Adv, ok, State, Status),
            ref_wam_pushmode_none(PushMode)
        ;   A1 is FunAddr1 + 1,
            A2 is FunAddr2 + 1,
            ref_wam_emit_push(Config, State0, Adv, PushMode, A1, A2, Arity, State, Status)
        )
    ;   cir_set_wire(State0, fail, 1, SF),
        ref_wam_after_unify(SF, Adv, fail, State, Status),
        ref_wam_pushmode_none(PushMode)
    ).

ref_wam_emit_push(Config, State0, Adv, direct, A1, A2, Rem, State, Status) :- !,
    ref_wam_pdl_push(Config, State0, A1, A2, Rem, SPush, StPush),
    (   StPush == incomplete
    ->  State = SPush, Status = incomplete
    ;   ref_wam_after_unify(SPush, Adv, ok, State, Status)
    ).
ref_wam_emit_push(_Config, State0, Adv, deferred(Push), A1, A2, Rem, State, Status) :-
    Push = push(A1, A2, Rem),
    ref_wam_after_unify(State0, Adv, ok, State, Status).

ref_wam_pdl_push(Config, State0, A1, A2, Rem, State, Status) :-
    MaxPdl = Config.max_pdl,
    cir_get_wire(State0, pdl_top, Top),
    (   Top >= MaxPdl
    ->  cir_set_incomplete(State0, State),
        Status = incomplete
    ;   cir_get_table(State0, pdl_a1, A1s0),
        cir_get_table(State0, pdl_a2, A2s0),
        cir_get_table(State0, pdl_rem, Rems0),
        cir_list_set(A1s0, Top, A1, A1s),
        cir_list_set(A2s0, Top, A2, A2s),
        cir_list_set(Rems0, Top, Rem, Rems),
        cir_set_table(State0, pdl_a1, A1s, S1),
        cir_set_table(S1, pdl_a2, A2s, S2),
        cir_set_table(S2, pdl_rem, Rems, S3),
        Top1 is Top + 1,
        cir_set_wire(S3, pdl_top, Top1, State),
        Status = ok
    ).

ref_wam_after_unify(State0, no_s, ok, State, ok) :- !,
    State = State0.
ref_wam_after_unify(State0, no_s, fail, State, fail) :- !,
    State = State0.put(status, fail).
ref_wam_after_unify(State0, advance_s(S0), ok, State, ok) :- !,
    S1 is S0 + 1,
    cir_set_wire(State0, struct_ptr, S1, S2),
    ref_wam_struct_ctx_arg_done(S2, State).
ref_wam_after_unify(State0, advance_s(S0), fail, State, fail) :- !,
    S1 is S0 + 1,
    cir_set_wire(State0, struct_ptr, S1, S2),
    ref_wam_struct_ctx_arg_done(S2, S3),
    State = S3.put(status, fail).

ref_wam_s_write_advance(State0, S0, State) :-
    S1 is S0 + 1,
    cir_set_wire(State0, struct_ptr, S1, S2),
    cir_get_wire(S2, heap_top, HT),
    (   S1 > HT
    ->  cir_set_wire(S2, heap_top, S1, S3)
    ;   S3 = S2
    ),
    ref_wam_struct_ctx_arg_done(S3, State).


%% Structure-context nest stack (step machines with struct_sp).
ref_wam_has_struct_nest(State) :-
    cir_state_decls(State, Decls),
    cir_decl_wire(Decls, struct_sp, _).

ref_wam_struct_ctx_nest_ok(State) :-
    (   ref_wam_has_struct_nest(State)
    ->  cir_get_wire(State, struct_rem, Rem),
        (   Rem > 0
        ->  cir_state_config(State, Config),
            MaxNest = Config.max_nest,
            cir_get_wire(State, struct_sp, Sp),
            Sp < MaxNest
        ;   true
        )
    ;   true
    ).

ref_wam_struct_ctx_enter(State0, NewS, NewRem, ModeRead, State, Status) :-
    (   \+ ref_wam_struct_ctx_nest_ok(State0)
    ->  cir_set_incomplete(State0, State),
        Status = incomplete
    ;   (   ref_wam_has_struct_nest(State0)
        ->  cir_get_wire(State0, struct_rem, Rem),
            (   Rem > 0
            ->  cir_get_wire(State0, struct_sp, Sp),
                cir_get_wire(State0, struct_ptr, CurS),
                cir_get_table(State0, struct_s_stack, Ss0),
                cir_get_table(State0, struct_rem_stack, Rs0),
                cir_list_set(Ss0, Sp, CurS, Ss1),
                cir_list_set(Rs0, Sp, Rem, Rs1),
                cir_set_table(State0, struct_s_stack, Ss1, T1),
                cir_set_table(T1, struct_rem_stack, Rs1, T2),
                Sp1 is Sp + 1,
                cir_set_wire(T2, struct_sp, Sp1, T3)
            ;   T3 = State0
            ),
            cir_set_wire(T3, struct_ptr, NewS, T4),
            cir_set_wire(T4, struct_rem, NewRem, T5),
            cir_set_wire(T5, mode_read, ModeRead, T6),
            ref_wam_struct_ctx_pop_while(T6, State),
            Status = ok
        ;   cir_set_wire(State0, struct_ptr, NewS, T1),
            cir_set_wire(T1, mode_read, ModeRead, State),
            Status = ok
        )
    ).

ref_wam_struct_ctx_arg_done(State0, State) :-
    (   ref_wam_has_struct_nest(State0)
    ->  cir_get_wire(State0, struct_rem, Rem0),
        Rem1 is max(0, Rem0 - 1),
        cir_set_wire(State0, struct_rem, Rem1, S1),
        ref_wam_struct_ctx_pop_while(S1, State)
    ;   State = State0
    ).

ref_wam_struct_ctx_pop_while(State0, State) :-
    (   ref_wam_has_struct_nest(State0),
        cir_get_wire(State0, struct_rem, Rem),
        Rem =:= 0,
        cir_get_wire(State0, struct_sp, Sp),
        Sp > 0
    ->  Sp1 is Sp - 1,
        cir_get_table(State0, struct_s_stack, Ss),
        cir_get_table(State0, struct_rem_stack, Rs),
        nth0(Sp1, Ss, SavedS),
        nth0(Sp1, Rs, SavedRem),
        cir_set_wire(State0, struct_sp, Sp1, T1),
        cir_set_wire(T1, struct_ptr, SavedS, T2),
        cir_set_wire(T2, struct_rem, SavedRem, T3),
        ref_wam_struct_ctx_pop_while(T3, State)
    ;   State = State0
    ).

ref_wam_put_bind_through(Reg, HT, State0, State) :-
    cir_reg_x_base(XBase),
    (   Reg >= XBase,
        ref_wam_get_reg(State0, Reg, _T, Start, _),
        cir_state_config(State0, Config),
        K = Config.deref_k,
        ref_wam_deref(K, State0, Start, _, result{addr: D, status: ok}),
        ref_wam_cell(State0, heap, D, Tag, Val),
        cir_tag_ref(REF),
        Tag =:= REF, Val =:= D
    ->  ref_wam_set_cell(State0, heap, D, REF, HT, State)
    ;   State = State0
    ).

ref_wam_get_bind_unbound(Reg, HT, State0, State) :-
    (   ref_wam_get_reg(State0, Reg, _T, Start, _),
        cir_state_config(State0, Config),
        K = Config.deref_k,
        ref_wam_deref(K, State0, Start, _, result{addr: D, status: ok}),
        ref_wam_cell(State0, heap, D, Tag, Val),
        cir_tag_ref(REF),
        Tag =:= REF, Val =:= D
    ->  ref_wam_set_cell(State0, heap, D, REF, HT, State)
    ;   State = State0
    ).

ref_wam_functor_arity(State, Fid, Arity) :-
    cir_get_table(State, functor_arity, Arities),
    nth0(Fid, Arities, Arity).

ref_wam_put_structure(Fid, Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        MaxFun = Config.max_functors,
        H = Config.heap_size,
        (   Fid >= 0, Fid < MaxFun,
            ref_wam_functor_arity(State0, Fid, Arity),
            cir_get_wire(State0, heap_top, HT),
            Need is HT + 2 + Arity,
            Need =< H
        ->  cir_tag_ref(REF), cir_tag_str(STR), cir_tag_fun(FUN),
            HT1 is HT + 1, HT2 is HT + 2, HTEnd is HT2 + Arity,
            ref_wam_set_cell(State0, heap, HT, STR, HT1, S1),
            ref_wam_set_cell(S1, heap, HT1, FUN, Fid, S2),
            ref_wam_put_bind_through(Reg, HT, S2, S3),
            (   ref_wam_set_reg_enc(S3, Reg, REF, HT, S4)
            ->  cir_set_wire(S4, heap_top, HTEnd, S5),
                ref_wam_struct_ctx_enter(S5, HT2, Arity, 0, State, Status)
            ;   cir_set_incomplete(State0, State),
                Status = incomplete
            )
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

ref_wam_put_list(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        H = Config.heap_size,
        cir_get_wire(State0, heap_top, HT),
        Need is HT + 3,
        (   Need =< H
        ->  cir_tag_ref(REF), cir_tag_lis(LIS),
            HT1 is HT + 1, HTEnd is HT + 3,
            ref_wam_set_cell(State0, heap, HT, LIS, HT1, S1),
            ref_wam_put_bind_through(Reg, HT, S1, S2),
            (   ref_wam_set_reg_enc(S2, Reg, REF, HT, S3)
            ->  cir_set_wire(S3, heap_top, HTEnd, S4),
                ref_wam_struct_ctx_enter(S4, HT1, 2, 0, State, Status)
            ;   cir_set_incomplete(State0, State),
                Status = incomplete
            )
        ;   cir_set_incomplete(State0, State),
            Status = incomplete
        )
    ).

ref_wam_get_structure(Fid, Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        K = Config.deref_k,
        (   ref_wam_get_reg(State0, Reg, _RT, Start, _)
        ->  ref_wam_deref(K, State0, Start, _, result{addr: D, status: DSt}),
            (   DSt == incomplete
            ->  cir_set_incomplete(State0, State), Status = incomplete
            ;   ref_wam_cell(State0, heap, D, Tag, Val),
                cir_tag_ref(REF), cir_tag_str(STR), cir_tag_fun(FUN),
                (   Tag =:= REF, Val =:= D
                ->  ref_wam_get_structure_write(Fid, Reg, State0, State, Status)
                ;   Tag =:= STR,
                    ref_wam_cell(State0, heap, Val, FT, FV),
                    FT =:= FUN, FV =:= Fid
                ->  S1 is Val + 1,
                    ref_wam_functor_arity(State0, Fid, Arity),
                    (   ref_wam_struct_ctx_nest_ok(State0)
                    ->  ref_wam_struct_ctx_enter(State0, S1, Arity, 1, State, Status)
                    ;   cir_set_incomplete(State0, State), Status = incomplete
                    )
                ;   cir_set_wire(State0, fail, 1, State),
                    Status = fail
                )
            )
        ;   cir_set_incomplete(State0, State), Status = incomplete
        )
    ).

ref_wam_get_structure_write(Fid, Reg, State0, State, Status) :-
    cir_state_config(State0, Config),
    MaxFun = Config.max_functors,
    H = Config.heap_size,
    (   Fid >= 0, Fid < MaxFun,
        ref_wam_functor_arity(State0, Fid, Arity),
        cir_get_wire(State0, heap_top, HT),
        Need is HT + 2 + Arity,
        Need =< H
    ->  cir_tag_ref(REF), cir_tag_str(STR), cir_tag_fun(FUN),
        HT1 is HT + 1, HT2 is HT + 2,
        ref_wam_set_cell(State0, heap, HT, STR, HT1, S1),
        ref_wam_set_cell(S1, heap, HT1, FUN, Fid, S2),
        ref_wam_get_bind_unbound(Reg, HT, S2, S3),
        (   ref_wam_set_reg_enc(S3, Reg, REF, HT, S4)
        ->  HTEnd is HT2 + Arity,
            cir_set_wire(S4, heap_top, HTEnd, S5),
            ref_wam_struct_ctx_enter(S5, HT2, Arity, 0, State, Status)
        ;   cir_set_incomplete(State0, State), Status = incomplete
        )
    ;   cir_set_incomplete(State0, State), Status = incomplete
    ).

ref_wam_get_list(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        K = Config.deref_k,
        (   ref_wam_get_reg(State0, Reg, _RT, Start, _)
        ->  ref_wam_deref(K, State0, Start, _, result{addr: D, status: DSt}),
            (   DSt == incomplete
            ->  cir_set_incomplete(State0, State), Status = incomplete
            ;   ref_wam_cell(State0, heap, D, Tag, Val),
                cir_tag_ref(REF), cir_tag_lis(LIS),
                (   Tag =:= REF, Val =:= D
                ->  ref_wam_get_list_write(Reg, State0, State, Status)
                ;   Tag =:= LIS
                ->  (   ref_wam_struct_ctx_nest_ok(State0)
                    ->  ref_wam_struct_ctx_enter(State0, Val, 2, 1, State, Status)
                    ;   cir_set_incomplete(State0, State), Status = incomplete
                    )
                ;   cir_set_wire(State0, fail, 1, State),
                    Status = fail
                )
            )
        ;   cir_set_incomplete(State0, State), Status = incomplete
        )
    ).

ref_wam_get_list_write(Reg, State0, State, Status) :-
    cir_state_config(State0, Config),
    H = Config.heap_size,
    cir_get_wire(State0, heap_top, HT),
    Need is HT + 3,
    (   Need =< H
    ->  cir_tag_ref(REF), cir_tag_lis(LIS),
        HT1 is HT + 1,
        ref_wam_set_cell(State0, heap, HT, LIS, HT1, S1),
        ref_wam_get_bind_unbound(Reg, HT, S1, S2),
        (   ref_wam_set_reg_enc(S2, Reg, REF, HT, S3)
        ->  HTEnd is HT + 3,
            cir_set_wire(S3, heap_top, HTEnd, S4),
            ref_wam_struct_ctx_enter(S4, HT1, 2, 0, State, Status)
        ;   cir_set_incomplete(State0, State), Status = incomplete
        )
    ;   cir_set_incomplete(State0, State), Status = incomplete
    ).

ref_wam_set_variable(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        H = Config.heap_size,
        cir_get_wire(State0, struct_ptr, S0),
        (   S0 < H
        ->  cir_tag_ref(REF),
            ref_wam_set_cell(State0, heap, S0, REF, S0, S1),
            (   ref_wam_set_reg_enc(S1, Reg, REF, S0, S2)
            ->  ref_wam_s_write_advance(S2, S0, State),
                Status = ok
            ;   cir_set_incomplete(State0, State), Status = incomplete
            )
        ;   cir_set_incomplete(State0, State), Status = incomplete
        )
    ).

ref_wam_set_value(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        H = Config.heap_size,
        cir_get_wire(State0, struct_ptr, S0),
        (   S0 < H,
            ref_wam_get_reg(State0, Reg, _RT, Addr, _)
        ->  cir_tag_ref(REF),
            ref_wam_set_cell(State0, heap, S0, REF, Addr, S1),
            ref_wam_s_write_advance(S1, S0, State),
            Status = ok
        ;   cir_set_incomplete(State0, State), Status = incomplete
        )
    ).

ref_wam_set_constant(ConstId, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_config(State0, Config),
        H = Config.heap_size,
        cir_get_wire(State0, struct_ptr, S0),
        (   S0 < H
        ->  cir_tag_con(CON),
            ref_wam_set_cell(State0, heap, S0, CON, ConstId, S1),
            ref_wam_s_write_advance(S1, S0, State),
            Status = ok
        ;   cir_set_incomplete(State0, State), Status = incomplete
        )
    ).

ref_wam_unify_variable(Reg, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_get_wire(State0, mode_read, Mode),
        (   Mode =:= 0
        ->  ref_wam_set_variable(Reg, State0, State, Status)
        ;   cir_state_config(State0, Config),
            H = Config.heap_size,
            cir_get_wire(State0, struct_ptr, S0),
            (   S0 < H
            ->  cir_tag_ref(REF),
                (   ref_wam_set_reg_enc(State0, Reg, REF, S0, S1)
                ->  S2 is S0 + 1,
                    cir_set_wire(S1, struct_ptr, S2, S3),
                    ref_wam_struct_ctx_arg_done(S3, State),
                    Status = ok
                ;   cir_set_incomplete(State0, State), Status = incomplete
                )
            ;   cir_set_incomplete(State0, State), Status = incomplete
            )
        )
    ).

ref_wam_unify_constant(ConstId, State0, State, Status) :-
    (   cir_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_get_wire(State0, mode_read, Mode),
        (   Mode =:= 0
        ->  ref_wam_set_constant(ConstId, State0, State, Status)
        ;   cir_state_config(State0, Config),
            K = Config.deref_k,
            H = Config.heap_size,
            cir_get_wire(State0, struct_ptr, S0),
            (   S0 < H
            ->  ref_wam_deref(K, State0, S0, _, result{addr: D, status: DSt}),
                (   DSt == incomplete
                ->  cir_set_incomplete(State0, State), Status = incomplete
                ;   ref_wam_cell(State0, heap, D, Tag, Val),
                    cir_tag_ref(REF), cir_tag_con(CON),
                    (   Tag =:= REF, Val =:= D
                    ->  ref_wam_set_cell(State0, heap, D, CON, ConstId, S1),
                        ref_wam_after_unify(S1, advance_s(S0), ok, State, Status)
                    ;   Tag =:= CON, Val =:= ConstId
                    ->  ref_wam_after_unify(State0, advance_s(S0), ok, State, Status)
                    ;   cir_set_wire(State0, fail, 1, SF),
                        ref_wam_after_unify(SF, advance_s(S0), fail, State, Status)
                    )
                )
            ;   cir_set_incomplete(State0, State), Status = incomplete
            )
        )
    ).

%% One PDL drain step (no fetch / no P advance), matching the circuit.
ref_wam_pdl_step(State0, State, Status) :-
    cir_state_config(State0, Config),
    MaxPdl = Config.max_pdl,
    cir_get_wire(State0, pdl_top, Top0),
    Idx is Top0 - 1,
    cir_get_table(State0, pdl_a1, A1s0),
    cir_get_table(State0, pdl_a2, A2s0),
    cir_get_table(State0, pdl_rem, Rems0),
    nth0(Idx, A1s0, A1),
    nth0(Idx, A2s0, A2),
    nth0(Idx, Rems0, Rem),
    ref_wam_unify_addrs(Config, State0, A1, A2, no_s, deferred(Push), S1, St1),
    (   St1 == incomplete
    ->  State = S1, Status = incomplete
    ;   cir_get_wire(S1, fail, Fail1),
        Fail1 =:= 1
    ->  State = S1, Status = fail
    ;   (   Rem > 1
        ->  Top1 = Top0,
            A1n is A1 + 1, A2n is A2 + 1, RemN is Rem - 1,
            cir_list_set(A1s0, Idx, A1n, A1s1),
            cir_list_set(A2s0, Idx, A2n, A2s1),
            cir_list_set(Rems0, Idx, RemN, Rems1),
            cir_set_table(S1, pdl_a1, A1s1, T1),
            cir_set_table(T1, pdl_a2, A2s1, T2),
            cir_set_table(T2, pdl_rem, Rems1, T3)
        ;   Top1 is Top0 - 1,
            cir_set_wire(S1, pdl_top, Top1, T3)
        ),
        (   Push = push(PA1, PA2, PRem)
        ->  (   Top1 >= MaxPdl
            ->  cir_set_incomplete(State0, State), Status = incomplete
            ;   ref_wam_pdl_push(Config, T3, PA1, PA2, PRem, State, Status)
            )
        ;   State = T3, Status = ok
        )
    ).

%% ref_wam_step(+State0, -State, -Status) is det.
%  One reference step matching cir_lower_step / cir_run_step semantics.
ref_wam_step(State0, State, Status) :-
    (   cir_step_absorbing_halt(State0, State, Status)
    ->  true
    ;   cir_state_decls(State0, Decls),
        (   cir_decl_wire(Decls, pdl_top, _),
            cir_get_wire(State0, pdl_top, Top),
            Top > 0
        ->  ref_wam_pdl_step(State0, State, Status)
        ;   cir_get_wire(State0, p, P),
            cir_get_table(State0, code_op, CodeOp),
            length(CodeOp, CodeLen),
            (   P >= 0, P < CodeLen
            ->  nth0(P, CodeOp, Op),
                cir_get_table(State0, code_a1, CodeA1),
                cir_get_table(State0, code_a2, CodeA2),
                nth0(P, CodeA1, A1),
                nth0(P, CodeA2, A2),
                ref_wam_dispatch(Op, A1, A2, State0, S1, _St1),
                ref_wam_advance_p(State0, S1, Op, State, Status)
            ;   cir_set_incomplete(State0, State),
                Status = incomplete
            )
        )
    ).

ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_get_constant(Op), !,
    ref_wam_get_constant(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_get_variable(Op), !,
    ref_wam_get_variable(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_get_value(Op), !,
    ref_wam_get_value(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_put_variable(Op), !,
    ref_wam_put_variable(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_unify_value(Op), !,
    ref_wam_unify_value(A1, S0, S, St).
ref_wam_dispatch(Op, _A1, _A2, S0, S, St) :-
    cir_op_proceed(Op), !,
    ref_wam_proceed(S0, S, St).
ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_put_constant(Op), !,
    ref_wam_put_constant(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_put_value(Op), !,
    ref_wam_put_value(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_call(Op), !,
    ref_wam_call(A1, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_execute(Op), !,
    ref_wam_execute(A1, S0, S, St).
ref_wam_dispatch(Op, _A1, _A2, S0, S, St) :-
    cir_op_allocate(Op), !,
    ref_wam_allocate(S0, S, St).
ref_wam_dispatch(Op, _A1, _A2, S0, S, St) :-
    cir_op_deallocate(Op), !,
    ref_wam_deallocate(S0, S, St).
ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_get_structure(Op), !,
    ref_wam_get_structure(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_get_list(Op), !,
    ref_wam_get_list(A1, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_unify_variable(Op), !,
    ref_wam_unify_variable(A1, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_unify_constant(Op), !,
    ref_wam_unify_constant(A1, S0, S, St).
ref_wam_dispatch(Op, A1, A2, S0, S, St) :-
    cir_op_put_structure(Op), !,
    ref_wam_put_structure(A1, A2, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_put_list(Op), !,
    ref_wam_put_list(A1, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_set_variable(Op), !,
    ref_wam_set_variable(A1, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_set_value(Op), !,
    ref_wam_set_value(A1, S0, S, St).
ref_wam_dispatch(Op, A1, _A2, S0, S, St) :-
    cir_op_set_constant(Op), !,
    ref_wam_set_constant(A1, S0, S, St).
ref_wam_dispatch(_Op, _A1, _A2, S0, S, incomplete) :-
    cir_set_incomplete(S0, S).

%% Advance P when entry was live, the step did not become incomplete/done,
%% and the opcode was not a control transfer (call/execute/proceed).
%% Fail still advances for non-transfer instructions. PDL steps do not advance.
ref_wam_advance_p(StateIn, State1, Op, State, Status) :-
    cir_get_wire(StateIn, fail, Fail0),
    cir_get_wire(StateIn, incomplete, Inc0),
    cir_get_wire(StateIn, done, Done0),
    (   Fail0 =:= 0, Inc0 =:= 0, Done0 =:= 0
    ->  LiveIn = true
    ;   LiveIn = false
    ),
    cir_op_call(OCL), cir_op_execute(OEX), cir_op_proceed(OPR),
    (   (Op =:= OCL ; Op =:= OEX ; Op =:= OPR)
    ->  Jumped = true
    ;   Jumped = false
    ),
    cir_get_wire(State1, incomplete, Inc1),
    cir_get_wire(State1, done, Done1),
    cir_get_status(State1, Status0),
    (   LiveIn == true, Inc1 =:= 0, Done1 =:= 0, Jumped == false
    ->  cir_get_wire(StateIn, p, PEntry),
        P1 is PEntry + 1,
        cir_get_table(State1, code_op, CodeOp),
        length(CodeOp, CodeLen),
        (   P1 =< CodeLen
        ->  cir_set_wire(State1, p, P1, State)
        ;   State = State1
        )
    ;   State = State1
    ),
    (   Status0 == fail -> Status = fail
    ;   Status0 == incomplete -> Status = incomplete
    ;   cir_get_status(State, Status)
    ).
