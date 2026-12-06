:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% wam_circuit_target.pl - WAM -> Circuit IR target (registry name: wam_circuit)
%
% Entry point that connects UnifyWeaver's WAM compiler to the Circuit IR in
% wam_circuit_ir.pl. It takes the structured WAM items produced by
% wam_target:compile_predicate_to_wam_items/3, lowers each supported
% instruction through the Circuit IR lowerings, and returns the resulting
% circuit as a Prolog term.
%
% Design: docs/proposals/WAM_CIRCUIT_IR_PROPOSAL.md
%
% Scope (Milestone 2a step + Milestone 2b deterministic control flow):
%   Supported instructions: get_constant/2, get_variable/2, get_value/2,
%   put_variable/2, put_value/2, put_constant/2, put_unsafe_value/2
%   (as put_value), unify_value/1, proceed/0, call/2, execute/1,
%   allocate/0, deallocate/0.
%   Registers A/X share one file (index n-1). Y registers use the same
%   get/put opcodes with class encoded in the operand (YBase+index).
%   Default compilation builds a program code table for the queried
%   predicate and every predicate it calls transitively, resolving
%   call/execute to entry addresses. Predicates with more than one
%   clause (choice points) still raise wam_circuit_unsupported/2.
%   Option circuit_mode(straight_line) keeps the M1 concatenated
%   lowering for the M1 instruction subset (no control flow).
%   Anything else raises
%       error(wam_circuit_unsupported(Instr, PredIndicator), _)
%
% Circuit term:
%   wam_circuit{
%       pred:         Pred/Arity,
%       mode:         step | straight_line,
%       config:       config{decls, deref_k, heap_size, reg_size, ...},
%       decls:        Decls (see wam_circuit_ir),
%       constants:    list of Constant-Id (interned atomic constants),
%       instructions: the accepted WAM items (queried pred, in order),
%       entries:      list of Pred/Arity-Addr (step mode),
%       code_len:     integer (step mode),
%       code_op/a1/a2: integer lists (step mode),
%       ops:          Circuit IR ops (one step, or concatenated M1 ops)
%   }
%
% Options:
%   heap_size(H)              heap cells (default 32)
%   reg_size(R)               A-register file size (default: max over the
%                             reachable program of arity and A registers used;
%                             option value is a floor)
%   deref_k(K)                deref unroll bound (default 8)
%   circuit_mode(step|straight_line)  default step
%   max_steps(N)              step runner budget (default CodeLen+8)
%   max_env(N)                environment stack frames (default 8)
%   module(M)                 module holding the predicate (default user)

:- module(wam_circuit_target, [
    compile_predicate/3,                  % +Pred/Arity, +Options, -Circuit
    compile_predicate_to_circuit/3,       % +Pred/Arity, +Options, -Circuit
    compile_wam_items_to_circuit/4,       % +Pred/Arity, +Items, +Options, -Circuit
    wam_circuit_supported_instruction/1,  % ?Name/Arity
    wam_circuit_run/4                     % +Circuit, +Args, -Status, -Answer
]).

:- use_module(library(lists)).
:- use_module(library(option)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(wam_target, [compile_predicate_to_wam_items/3]).
:- use_module(wam_circuit_ir).

% ---------------------------------------------------------------------------
% Registry dispatch
% ---------------------------------------------------------------------------

%% compile_predicate(+PredIndicator, +Options, -Circuit) is det.
%  target_registry:compile_to_target/4 dispatch alias.
compile_predicate(PredIndicator, Options, Circuit) :-
    compile_predicate_to_circuit(PredIndicator, Options, Circuit).

%% compile_predicate_to_circuit(+PredIndicator, +Options, -Circuit) is det.
compile_predicate_to_circuit(PredIndicator, Options, Circuit) :-
    compile_predicate_to_wam_items(PredIndicator, Options, Items),
    compile_wam_items_to_circuit(PredIndicator, Items, Options, Circuit).

%% wam_circuit_supported_instruction(?Name/Arity) is nondet.
wam_circuit_supported_instruction(get_constant/2).
wam_circuit_supported_instruction(get_variable/2).
wam_circuit_supported_instruction(get_value/2).
wam_circuit_supported_instruction(put_variable/2).
wam_circuit_supported_instruction(put_value/2).
wam_circuit_supported_instruction(put_constant/2).
wam_circuit_supported_instruction(put_unsafe_value/2).
wam_circuit_supported_instruction(unify_value/1).
wam_circuit_supported_instruction(proceed/0).
wam_circuit_supported_instruction(call/2).
wam_circuit_supported_instruction(execute/1).
wam_circuit_supported_instruction(allocate/0).
wam_circuit_supported_instruction(deallocate/0).

% ---------------------------------------------------------------------------
% Items -> circuit
% ---------------------------------------------------------------------------

%% compile_wam_items_to_circuit(+PredIndicator, +Items, +Options, -Circuit)
compile_wam_items_to_circuit(PredIndicator, Items0, Options, Circuit) :-
    resolve_circuit_root_key(PredIndicator, Options, RootKey, Pred, Arity),
    PA = Pred/Arity,
    strip_entry_label(Items0, Items),
    check_items(Items, PredIndicator),
    max_register_used(Items, MaxReg),
    max_x_used(Items, MaxX0),
    max_y_used(Items, MaxY0),
    option(reg_size(R), Options, 0),
    RegSize is max(R, max(Arity, MaxReg)),
    option(heap_size(H), Options, 32),
    option(deref_k(K), Options, 8),
    option(max_env(MaxEnv0), Options, 8),
    option(circuit_mode(Mode0), Options, step),
    must_be(positive_integer, H),
    must_be(positive_integer, K),
    must_be(positive_integer, MaxEnv0),
    RegSize1 is max(1, RegSize),
    MaxX is max(1, MaxX0),
    MaxY is max(1, MaxY0),
    (   Mode0 == straight_line
    ->  check_straight_line_items(Items, PredIndicator),
        compile_straight_line(PA, Items, H, RegSize1, K, Circuit)
    ;   Mode0 == step
    ->  compile_step_circuit(RootKey, Items, H, RegSize1, MaxX, K, MaxEnv0, MaxY,
                             Options, Circuit)
    ;   domain_error(circuit_mode, Mode0)
    ).

%% resolve_circuit_root(+PredIndicator, +Options, -LookupMod, -Pred, -Arity)
%  Same rule as wam_target:resolve_wam_predicate_indicator/5: an explicit
%  Module:Pred/Arity wins; otherwise module(...) defaults to user.
resolve_circuit_root(Module:Pred/Arity, _Options, Module, Pred, Arity) :- !.
resolve_circuit_root(Pred/Arity, Options, Module, Pred, Arity) :- !,
    option(module(Module), Options, user).
resolve_circuit_root(PI, _, _, _, _) :-
    domain_error(predicate_indicator, PI).

%% resolve_circuit_root_key(+PredIndicator, +Options, -RootKey, -Pred, -Arity)
%  Lookup module comes from Module:Pred/Arity or module(...). The root
%  entry is then keyed by the implementation module (import / inheritance),
%  so calls inside an imported entry resolve from the defining module.
%  Hand-built items with no source predicate keep the lookup module.
resolve_circuit_root_key(PredIndicator, Options, RootKey, Pred, Arity) :-
    resolve_circuit_root(PredIndicator, Options, LookupMod, Pred, Arity),
    functor(Head, Pred, Arity),
    (   predicate_property(LookupMod:Head, implementation_module(IM))
    ->  RootKey = IM:Pred/Arity
    ;   RootKey = LookupMod:Pred/Arity
    ).

pred_arity(_:P/A, P/A) :- !.
pred_arity(P/A, P/A) :- !.
pred_arity(PI, _) :-
    domain_error(predicate_indicator, PI).

circuit_pred_arity(_:P/A, P, A) :- !.
circuit_pred_arity(P/A, P, A) :- !.
circuit_pred_arity(PI, _, _) :-
    domain_error(predicate_indicator, PI).

%% key_module(+Key, -Module) is det.
key_module(Module:_/_, Module) :- !.
key_module(Key, _) :-
    domain_error(module_qualified_indicator, Key).

%% resolve_callee_key(+CallerMod, +Name/Arity, -IM:Name/Arity) is det.
%  Resolve a call/execute target the way SWI-Prolog would from CallerMod
%  (local definition, import, or inheritance from user).
resolve_callee_key(CallerMod, Name/Arity, IM:Name/Arity) :-
    functor(Head, Name, Arity),
    (   predicate_property(CallerMod:Head, implementation_module(IM0))
    ->  IM = IM0
    ;   throw_unsupported(unresolved_callee(CallerMod:Name/Arity),
                          CallerMod:Name/Arity)
    ).

strip_entry_label([label(_)|Items], Items) :- !.
strip_entry_label(Items, Items).

%% Every item must be supported. proceed may appear mid-program in a
%% multi-predicate code table; single-predicate lists still reject a
%% non-final proceed via encode. Choice-point ops are unsupported.
check_items(Items, PI) :-
    check_items_(Items, PI).

check_items_([], _).
check_items_([Item|Rest], PI) :-
    (   choice_point_item(Item)
    ->  throw_unsupported(Item, PI)
    ;   supported_item(Item)
    ->  true
    ;   throw_unsupported(Item, PI)
    ),
    check_items_(Rest, PI).

choice_point_item(try_me_else(_)).
choice_point_item(retry_me_else(_)).
choice_point_item(trust_me).
choice_point_item(switch_on_constant(_)).
choice_point_item(switch_on_constant_fallthrough(_)).
choice_point_item(switch_on_constant_a2(_)).
choice_point_item(switch_on_constant_a2_fallthrough(_)).
choice_point_item(switch_on_structure(_)).
choice_point_item(switch_on_term(_,_,_,_)).

supported_item(proceed).
supported_item(allocate).
supported_item(deallocate).
supported_item(get_constant(_, Reg))  :- register_enc(Reg, _).
supported_item(get_variable(X, A))    :- register_enc(X, _), register_enc(A, _).
supported_item(get_value(X, A))       :- register_enc(X, _), register_enc(A, _).
supported_item(put_variable(X, A))    :- register_enc(X, _), register_enc(A, _).
supported_item(put_value(X, A))       :- register_enc(X, _), register_enc(A, _).
supported_item(put_unsafe_value(X, A)):- register_enc(X, _), register_enc(A, _).
supported_item(put_constant(_, Reg))  :- register_enc(Reg, _).
supported_item(unify_value(X))        :- register_enc(X, _).
supported_item(call(Pred, _))         :- pred_token(Pred, _).
supported_item(execute(Pred))         :- pred_token(Pred, _).
supported_item(label(_)).

%% M1 straight-line mode rejects get_variable/get_value/control (needs step).
check_straight_line_items([], _).
check_straight_line_items([proceed], _) :- !.
check_straight_line_items([proceed|_], PI) :- !,
    throw_unsupported(proceed_not_last, PI).
check_straight_line_items([Item|Rest], PI) :-
    (   straight_line_item(Item)
    ->  true
    ;   throw_unsupported(Item, PI)
    ),
    check_straight_line_items(Rest, PI).

straight_line_item(get_constant(_, Reg)) :- register_index(Reg, _).
straight_line_item(put_variable(X, A)) :- register_index(X, _), register_index(A, _).
straight_line_item(unify_value(X)) :- register_index(X, _).

throw_unsupported(Item, PI) :-
    throw(error(wam_circuit_unsupported(Item, PI),
                context(wam_circuit_target:compile_predicate/3,
                        'supported: get/put/unify slice + call/execute/allocate/deallocate; single-clause predicates; A/X/Y registers'))).

%% register_index(+RegText, -Index) is semidet.
%  "A1"/"X1" (string or atom) -> 0. Y registers are not accepted here
%  (straight-line / X-only helpers).
register_index(Reg, Index) :-
    register_bank_index(Reg, Bank, Index),
    memberchk(Bank, [a, x]).

%% register_enc(+RegText, -Enc) is semidet.
%  A → plain index; X → XBase+index; Y → YBase+index.
register_enc(Reg, Enc) :-
    register_bank_index(Reg, Bank, Index),
    cir_encode_reg(Bank, Index, Enc).

register_bank_index(Reg, Bank, Index) :-
    (   string(Reg) -> string_chars(Reg, Chars)
    ;   atom(Reg)   -> atom_chars(Reg, Chars)
    ),
    Chars = [BankChar|Digits],
    Digits \== [],
    number_chars(N, Digits),
    integer(N),
    N >= 1,
    Index is N - 1,
    char_type(BankChar, upper),
    downcase_atom(BankChar, Bank),
    memberchk(Bank, [a, x, y]).

pred_token(Tok, Name/Arity) :-
    (   string(Tok) -> atom_string(A, Tok)
    ;   atom(Tok)   -> A = Tok
    ),
    atomic_list_concat([NameAtom, ArityAtom], '/', A),
    atom_number(ArityAtom, Arity),
    Name = NameAtom.

max_register_used(Items, Max) :-
    findall(N,
            ( member(Item, Items),
              item_register(Item, Reg),
              register_bank_index(Reg, a, I),
              N is I + 1
            ),
            Ns),
    max_list([0|Ns], Max).

max_x_used(Items, Max) :-
    findall(N,
            ( member(Item, Items),
              item_register(Item, Reg),
              register_bank_index(Reg, x, I),
              N is I + 1
            ),
            Ns),
    max_list([0|Ns], Max).

max_y_used(Items, Max) :-
    findall(N,
            ( member(Item, Items),
              item_register(Item, Reg),
              register_bank_index(Reg, y, I),
              N is I + 1
            ),
            Ns),
    max_list([0|Ns], Max).

item_register(get_constant(_, R), R).
item_register(get_variable(X, _), X).
item_register(get_variable(_, A), A).
item_register(get_value(X, _), X).
item_register(get_value(_, A), A).
item_register(put_variable(X, _), X).
item_register(put_variable(_, A), A).
item_register(put_value(X, _), X).
item_register(put_value(_, A), A).
item_register(put_unsafe_value(X, _), X).
item_register(put_unsafe_value(_, A), A).
item_register(put_constant(_, R), R).
item_register(unify_value(X), X).

% ---------------------------------------------------------------------------
% Straight-line (M1) compilation
% ---------------------------------------------------------------------------

compile_straight_line(PA, Items, H, RegSize, K, Circuit) :-
    cir_default_decls(H, RegSize, Decls),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: RegSize},
    foldl(lower_item_straight(PA, Config), Items, ([]-[]), (RevOps-Consts)),
    reverse(RevOps, OpLists),
    append(OpLists, Ops),
    Circuit = wam_circuit{
        pred: PA,
        mode: straight_line,
        config: Config,
        decls: Decls,
        constants: Consts,
        instructions: Items,
        code_len: 0,
        code_op: [],
        code_a1: [],
        code_a2: [],
        ops: Ops
    }.

lower_item_straight(_PI, _Config, proceed, Ops0-C0, Ops0-C0) :- !.
lower_item_straight(_PI, Config, get_constant(CText, Reg), Ops0-C0, [Ops|Ops0]-C) :- !,
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C),
    register_index(Reg, Ai),
    cir_lower_get_constant(Id, Ai, Config, Ops).
lower_item_straight(_PI, Config, put_variable(XText, AText), Ops0-C0, [Ops|Ops0]-C0) :- !,
    register_index(XText, Xn),
    register_index(AText, Ai),
    cir_lower_put_variable(Xn, Ai, Config, Ops).
lower_item_straight(_PI, Config, unify_value(XText), Ops0-C0, [Ops|Ops0]-C0) :- !,
    register_index(XText, Vn),
    cir_lower_unify_value(Vn, Config, Ops).
lower_item_straight(PI, _Config, Item, _, _) :-
    throw_unsupported(Item, PI).

% ---------------------------------------------------------------------------
% Step-circuit compilation (program code table)
% ---------------------------------------------------------------------------

compile_step_circuit(RootKey, Items, H, RegSize0, MaxX0, K, MaxEnv, MaxY0,
                     Options, Circuit) :-
    build_program_table(RootKey, Items, RegSize0, MaxX0, MaxY0,
                        CodeOp, CodeA1, CodeA2, Consts, Entries,
                        RegSize, MaxX, MaxY, MaxImm),
    length(CodeOp, CodeLen0),
    CodeLen is max(1, CodeLen0),
    (   CodeLen0 =:= 0
    ->  CodeOp1 = [0], CodeA11 = [0], CodeA21 = [0]
    ;   CodeOp1 = CodeOp, CodeA11 = CodeA1, CodeA21 = CodeA2
    ),
    cir_reg_y_base(YBase),
    ImmHi0 is max(MaxImm, YBase + MaxY),
    ImmHi1 is max(ImmHi0, CodeLen),
    cir_step_decls(H, RegSize, MaxX, CodeLen, ImmHi1, MaxEnv, MaxY, Decls),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: RegSize,
                    xreg_size: MaxX, max_env: MaxEnv, max_y: MaxY,
                    code_len: CodeLen},
    cir_lower_step(Config, CodeLen, Ops),
    cir_compile_ops(Decls, Ops, CompiledOps),
    option(max_steps(MaxSteps), Options, 0),
    (   MaxSteps =:= 0
    ->  MaxSteps1 is CodeLen + 8
    ;   MaxSteps1 = MaxSteps
    ),
    circuit_pred_arity(RootKey, Pred, Arity),
    Circuit = wam_circuit{
        pred: Pred/Arity,
        mode: step,
        config: Config,
        decls: Decls,
        constants: Consts,
        instructions: Items,
        entries: Entries,
        code_len: CodeLen,
        code_op: CodeOp1,
        code_a1: CodeA11,
        code_a2: CodeA21,
        max_steps: MaxSteps1,
        max_env: MaxEnv,
        ops: Ops,
        compiled_ops: CompiledOps
    }.

%% build_program_table(+RootKey, +RootItems, +RegSize0, +MaxX0, +MaxY0,
%%                     -Op, -A1, -A2, -Consts, -Entries,
%%                     -RegSize, -MaxX, -MaxY, -MaxImm)
%  RootKey is Module:Pred/Arity. Entries are keyed the same way so two
%  modules' identical Pred/Arity never collide. RegSize / MaxX / MaxY
%  cover the whole reachable program.
build_program_table(RootKey, RootItems, RegSize0, MaxX0, MaxY0,
                    Ops, A1s, A2s, Consts, Entries,
                    RegSize, MaxX, MaxY, MaxImm) :-
    collect_program_preds(RootKey, RootItems, PredItems),
    foldl(max_a_of_pred, PredItems, RegSize0, RegSize1),
    foldl(max_x_of_pred, PredItems, MaxX0, MaxX1),
    foldl(max_y_of_pred, PredItems, MaxY0, MaxY1),
    RegSize is max(1, RegSize1),
    MaxX is max(1, MaxX1),
    MaxY is max(1, MaxY1),
    assign_entries(PredItems, 0, Entries, _Chunks),
    encode_program(PredItems, RegSize, MaxX, MaxY, Entries,
                   Ops, A1s, A2s, Consts, MaxImm).

%% Highest A-bank size needed by one linked predicate: max(arity, A regs used).
max_a_of_pred(Key-Items, Max0, Max) :-
    circuit_pred_arity(Key, _, Arity),
    max_register_used(Items, MA),
    Max is max(Max0, max(Arity, MA)).

max_x_of_pred(_Key-Items, Max0, Max) :-
    max_x_used(Items, MX),
    Max is max(Max0, MX).

max_y_of_pred(_Key-Items, Max0, Max) :-
    max_y_used(Items, MY),
    Max is max(Max0, MY).

%% collect_program_preds(+RootKey, +RootItems, -PredItems)
%  PredItems = [Module:Pred/Arity-Items, ...] in discovery order (root first).
%  Each callee is resolved from the calling predicate's module via
%  predicate_property/2 implementation_module/1, then compiled as IM:P/A
%  (further callees resolve from IM).
collect_program_preds(RootKey, RootItems, PredItems) :-
    collect_preds_bfs([RootKey], [RootKey-RootItems], [], PredItems).

collect_preds_bfs([], Acc, _, PredItems) :-
    reverse(Acc, PredItems).
collect_preds_bfs([Key|Queue], Acc, Seen0, PredItems) :-
    memberchk(Key-Items, Acc),
    key_module(Key, CallerMod),
    findall(CalleeKey,
            ( item_callee(Items, PA),
              resolve_callee_key(CallerMod, PA, CalleeKey),
              \+ memberchk(CalleeKey, Seen0),
              \+ memberchk(CalleeKey, [Key|Queue]),
              \+ memberchk(CalleeKey-_, Acc)
            ),
            New0),
    list_to_set(New0, New),
    maplist(compile_callee_items, New, NewPairs),
    append(New, Queue, Queue1),
    append(NewPairs, Acc, Acc1),
    collect_preds_bfs(Queue1, Acc1, [Key|Seen0], PredItems).

compile_callee_items(IM:Name/Arity, (IM:Name/Arity)-Items) :-
    PI = IM:Name/Arity,
    compile_predicate_to_wam_items(PI, [], Items0),
    strip_entry_label(Items0, Items),
    (   choice_point_item(Item), member(Item, Items)
    ->  throw_unsupported(Item, PI)
    ;   true
    ),
    check_items(Items, PI).

item_callee(Items, Callee) :-
    member(Item, Items),
    (   Item = call(Tok, _)
    ;   Item = execute(Tok)
    ),
    pred_token(Tok, Callee).

assign_entries([], _, [], []).
assign_entries([Key-Items|Rest], Addr0, [Key-Addr0|Entries], [Items|Chunks]) :-
    count_code_items(Items, N),
    Addr1 is Addr0 + N,
    assign_entries(Rest, Addr1, Entries, Chunks).

count_code_items(Items, N) :-
    include(is_code_item, Items, CodeItems),
    length(CodeItems, N).

is_code_item(label(_)) :- !, fail.
is_code_item(_).

%% encode_program(+PredItems, +RegSize, +MaxX, +MaxY, +Entries,
%%                -Op, -A1, -A2, -Consts, -MaxImm)
%  Encode each predicate chunk in discovery order; call/execute targets
%  are resolved from that chunk's module.
encode_program(PredItems, RegSize, MaxX, MaxY, Entries,
               Ops, A1s, A2s, Consts, MaxImm) :-
    encode_program_chunks(PredItems, RegSize, MaxX, MaxY, Entries,
                          [], [], [], [], Ops, A1s, A2s, Consts),
    flatten_imms(Ops, A1s, A2s, Imms),
    (   Imms == [] -> MaxImm = 0 ; max_list(Imms, MaxImm) ).

encode_program_chunks([], _, _, _, _, Op, A1, A2, C, Op, A1, A2, C).
encode_program_chunks([Key-Items|Rest], R, MX, MY, E,
                      Op0, A10, A20, C0, Op, A1, A2, C) :-
    key_module(Key, CallerMod),
    encode_items(Items, CallerMod, R, MX, MY, E,
                 [], [], [], C0, OpChunk, A1Chunk, A2Chunk, C1),
    append(Op0, OpChunk, Op1),
    append(A10, A1Chunk, A11),
    append(A20, A2Chunk, A21),
    encode_program_chunks(Rest, R, MX, MY, E,
                          Op1, A11, A21, C1, Op, A1, A2, C).

flatten_imms(Ops, A1s, A2s, Imms) :-
    append(Ops, A1s, T0),
    append(T0, A2s, Imms).

%% encode_items(+Items, +CallerMod, +RegSize, +MaxX, +MaxY, +Entries, ...)
encode_items([], _CallerMod, _, _, _, _, Op, A1, A2, C, OpR, A1R, A2R, C) :-
    reverse(Op, OpR), reverse(A1, A1R), reverse(A2, A2R).
encode_items([label(_)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    encode_items(Rest, CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C).
encode_items([proceed|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    cir_op_proceed(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [0|A10], [0|A20], C0, Op, A1, A2, C).
encode_items([allocate|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    cir_op_allocate(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [0|A10], [0|A20], C0, Op, A1, A2, C).
encode_items([deallocate|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    cir_op_deallocate(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [0|A10], [0|A20], C0, Op, A1, A2, C).
encode_items([call(Tok, ArityTok)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    pred_token(Tok, PA),
    resolve_callee_key(CM, PA, Key),
    entry_addr(E, Key, Addr),
    (   atom_number(ArityTok, N) -> true
    ;   ( string(ArityTok), number_string(N, ArityTok) ) -> true
    ;   N = 0
    ),
    cir_op_call(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Addr|A10], [N|A20], C0, Op, A1, A2, C).
encode_items([execute(Tok)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    pred_token(Tok, PA),
    resolve_callee_key(CM, PA, Key),
    entry_addr(E, Key, Addr),
    cir_op_execute(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Addr|A10], [0|A20], C0, Op, A1, A2, C).
encode_items([get_constant(CText, Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    register_enc(Reg, Ai),
    check_reg_enc(Ai, R, MX, MY),
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C1),
    cir_op_get_constant(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Id|A10], [Ai|A20], C1, Op, A1, A2, C).
encode_items([get_variable(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_get_variable(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, Op, A1, A2, C).
encode_items([get_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_get_value(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, Op, A1, A2, C).
encode_items([put_variable(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_put_variable(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, Op, A1, A2, C).
encode_items([put_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_put_value(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, Op, A1, A2, C).
encode_items([put_unsafe_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    encode_items([put_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C).
encode_items([put_constant(CText, Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    register_enc(Reg, Ai),
    check_reg_enc(Ai, R, MX, MY),
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C1),
    cir_op_put_constant(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Id|A10], [Ai|A20], C1, Op, A1, A2, C).
encode_items([unify_value(XText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, Op, A1, A2, C) :- !,
    register_enc(XText, Vn),
    check_reg_enc(Vn, R, MX, MY),
    cir_op_unify_value(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Vn|A10], [0|A20], C0, Op, A1, A2, C).
encode_items([Item|_], _, _, _, _, _, _, _, _, _, _, _, _, _) :-
    throw_unsupported(Item, unknown).

entry_addr(Entries, PA, Addr) :-
    (   memberchk(PA-Addr, Entries)
    ->  true
    ;   throw_unsupported(unresolved_entry(PA), PA)
    ).

check_reg_enc(Enc, RA, RX, MaxY) :-
    cir_decode_reg(Enc, Class, Idx),
    (   Class == a
    ->  ( integer(Idx), Idx >= 0, Idx < RA
        -> true
        ;  domain_error(a_register_index(0, RA), Idx)
        )
    ;   Class == x
    ->  ( integer(Idx), Idx >= 0, Idx < RX
        -> true
        ;  domain_error(x_register_index(0, RX), Idx)
        )
    ;   ( integer(Idx), Idx >= 0, Idx < MaxY
        -> true
        ;  domain_error(y_register_index(0, MaxY), Idx)
        )
    ).

%% constant_term(+Text, -Constant) is det.
%  WAM items carry constants as text written by
%  wam_target:quote_wam_constant/2. This is its exact inverse; nothing is
%  parsed as a Prolog term, so bare text such as (red) or foo(x) stays the
%  atom it names:
%    'text'   a single-quoted atom; \\ and \' are unescaped
%    "text"   a string; \\ and \" are unescaped
%    []       the empty list (the atom '[]' is always quoted)
%    number   text that reads as a number (an atom with such text is
%             always quoted, by the same number_string/2 test)
%    other    the atom with exactly that text (red, A, _, (red), ...)
constant_term(Text, Const) :-
    number(Text), !,
    Const = Text.
constant_term(Text, Const) :-
    (   string(Text) -> S = Text
    ;   atom_string(Text, S)
    ),
    string_chars(S, Chars),
    (   Chars = ['\''|Rest], append(Inner, ['\''], Rest)
    ->  unescape_wam_chars(Inner, Plain),
        atom_chars(Const, Plain)
    ;   Chars = ['"'|Rest], append(Inner, ['"'], Rest)
    ->  unescape_wam_chars(Inner, Plain),
        string_chars(Const, Plain)
    ;   S == "[]"
    ->  Const = []
    ;   catch(number_string(N, S), _, fail)
    ->  Const = N
    ;   atom_string(Const, S)
    ).

%% unescape_wam_chars(+Escaped, -Plain)
%  Inverse of wam_target's escape_for_wam_quoting/2 and
%  escape_for_wam_dquoting/2: a backslash escapes the next character.
unescape_wam_chars([], []).
unescape_wam_chars(['\\', C|Cs], [C|Ps]) :- !,
    unescape_wam_chars(Cs, Ps).
unescape_wam_chars([C|Cs], [C|Ps]) :-
    unescape_wam_chars(Cs, Ps).

%% intern_constant(+Const, +Table0, -Id, -Table) is det.
%  Ids start at 1. Atoms and numbers are distinct keys (a \== '1' \== 1).
intern_constant(Const, Table0, Id, Table0) :-
    member(C-Id, Table0),
    C == Const, !.
intern_constant(Const, Table0, Id, Table) :-
    length(Table0, N),
    Id is N + 1,
    append(Table0, [Const-Id], Table).

% ---------------------------------------------------------------------------
% Running a circuit on a query (exact reference evaluator)
% ---------------------------------------------------------------------------

%% wam_circuit_run(+Circuit, +Args, -Status, -Answer) is det.
%  Builds the argument registers from Args, evaluates the circuit (step
%  loop or straight-line ops), and reports Status (ok | fail | incomplete).
%  Answer is a copy of Args with variables bound to the constants the
%  circuit bound them to. Query variables that alias the same unbound
%  heap cell are read back as the same Prolog variable (X == Y).
%  Arguments must be atomic or unbound; compound arguments raise a
%  domain_error until a later milestone.
wam_circuit_run(Circuit, Args, Status, Answer) :-
    _/Arity = Circuit.pred,
    length(Args, Arity),
    Decls = Circuit.decls,
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    (   Arity > Circuit.config.heap_size
    ->  domain_error(heap_size_at_least(Arity), Circuit.config.heap_size)
    ;   true
    ),
    copy_term(Args, Answer0),
    load_args(Answer0, 0, 0, [], Circuit.constants, Consts, S1, S2, Cells),
    K = Circuit.config.deref_k,
    S2k = S2.put(deref_k, K),
    (   Circuit.mode == step
    ->  install_code(Circuit, S2k, S3),
        MaxSteps = Circuit.max_steps,
        (   get_dict(compiled_ops, Circuit, Compiled)
        ->  true
        ;   cir_compile_ops(Decls, Circuit.ops, Compiled)
        ),
        cir_run_steps_ops(Decls, Compiled, S3, MaxSteps, S4),
        cir_get_status(S4, Status)
    ;   cir_eval(Decls, Circuit.ops, S2k, S4),
        cir_get_status(S4, Status)
    ),
    (   Status == ok
    ->  read_back(Answer0, Cells, Consts, S4, Answer)
    ;   Answer = Answer0
    ).

install_code(Circuit, S0, S) :-
    cir_set_table(S0, code_op, Circuit.code_op, S1),
    cir_set_table(S1, code_a1, Circuit.code_a1, S2),
    cir_set_table(S2, code_a2, Circuit.code_a2, S3),
    cir_set_wire(S3, p, 0, S4),
    cir_set_wire(S4, done, 0, S5),
    CodeLen = Circuit.code_len,
    MaxEnv = Circuit.config.max_env,
    cir_set_wire(S5, cp, CodeLen, S6),
    cir_set_wire(S6, e, MaxEnv, S7),
    cir_set_wire(S7, env_top, 0, S).

%% load_args(+Args, +Reg, +HeapTop, +VarMap, +Consts0, -Consts, +S0, -S, -Cells)
%  Register i points to the heap cell for argument i. A variable that
%  occurs more than once in the query shares one cell (VarMap tracks
%  Var-Addr), so pair(X, X) is not treated like pair(X, Y). Constants and
%  first occurrences of variables get a new cell at HeapTop.
load_args([], _, _, _, Consts, Consts, S, S, []).
load_args([A|As], Reg, HT0, Map0, Consts0, Consts, S0, S, [Addr|Cells]) :-
    (   var(A), member(V-Addr0, Map0), V == A
    ->  Addr = Addr0, HT1 = HT0, Map1 = Map0, Consts1 = Consts0, S2 = S0
    ;   Addr = HT0,
        (   var(A)
        ->  cir_tag_ref(Tag), Val = Addr, Consts1 = Consts0, Map1 = [A-Addr|Map0]
        ;   atomic(A)
        ->  cir_tag_con(Tag), intern_constant(A, Consts0, Val, Consts1), Map1 = Map0
        ;   domain_error(atomic_or_unbound_argument, A)
        ),
        set_cell(S0, Addr, Tag, Val, S1),
        HT1 is HT0 + 1,
        cir_set_wire(S1, heap_top, HT1, S2)
    ),
    set_reg_addr(S2, Reg, Addr, S3),
    Reg1 is Reg + 1,
    load_args(As, Reg1, HT1, Map1, Consts1, Consts, S3, S, Cells).

set_cell(S0, Addr, Tag, Val, S) :-
    cir_get_table(S0, heap_tag, Ts0),
    cir_get_table(S0, heap_val, Vs0),
    replace_nth0(Ts0, Addr, Tag, Ts),
    replace_nth0(Vs0, Addr, Val, Vs),
    cir_set_table(S0, heap_tag, Ts, S1),
    cir_set_table(S1, heap_val, Vs, S).

set_reg_addr(S0, Reg, Addr, S) :-
    cir_get_table(S0, reg_tag, Ts0),
    cir_get_table(S0, reg_val, Vs0),
    cir_tag_ref(REF),
    replace_nth0(Ts0, Reg, REF, Ts),
    replace_nth0(Vs0, Reg, Addr, Vs),
    cir_set_table(S0, reg_tag, Ts, S1),
    cir_set_table(S1, reg_val, Vs, S).

replace_nth0(List0, I, X, List) :-
    nth0(I, List0, _, Rest),
    nth0(I, List, X, Rest).

%% Read back variable arguments by dereferencing their heap cell.
%% Unbound cells that alias share one Prolog variable (Addr -> Var map).
read_back(Args, Cells, Consts, S, Answer) :-
    read_back_(Args, Cells, Consts, S, [], Answer).

read_back_([], [], _, _, _, []).
read_back_([A|As], [Cell|Cells], Consts, S, Map0, [B|Bs]) :-
    (   var(A)
    ->  deref_cell(S, Cell, FinalAddr, Tag, Val),
        (   cir_tag_con(Tag)
        ->  member(B0-Val, Consts), !,
            B = B0, Map1 = Map0
        ;   (   member(FinalAddr-Existing, Map0)
            ->  B = Existing, Map1 = Map0
            ;   B = A, Map1 = [FinalAddr-A|Map0]
            )
        )
    ;   B = A, Map1 = Map0
    ),
    read_back_(As, Cells, Consts, S, Map1, Bs).

deref_cell(S, Addr, FinalAddr, Tag, Val) :-
    cir_get_table(S, heap_tag, Ts),
    cir_get_table(S, heap_val, Vs),
    nth0(Addr, Ts, T),
    nth0(Addr, Vs, V),
    (   cir_tag_ref(T), V =\= Addr
    ->  deref_cell(S, V, FinalAddr, Tag, Val)
    ;   FinalAddr = Addr, Tag = T, Val = V
    ).
