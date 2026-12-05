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
% Scope (registration step, before milestone 2):
%   Supported instructions: get_constant/2, put_variable/2, unify_value/1,
%   and proceed/0 as the final instruction. Registers A<n> and X<n> share
%   one register file (A<n> = X<n>, index n-1). Anything else, including
%   Y registers, labels other than the entry label, control flow
%   (call/execute/allocate), choice points (try_me_else, switch_on_*) and
%   the other get/put/unify instructions, raises
%       error(wam_circuit_unsupported(Instr, PredIndicator), _)
%   rather than producing a partial circuit. In practice this compiles
%   single-clause facts whose arguments are constants, such as color(red)
%   or pair(a, b). Milestone 2 (step circuit with instruction fetch at P,
%   control flow, compound terms, trail and choice points) widens this.
%
% Circuit term:
%   wam_circuit{
%       pred:         Pred/Arity,
%       config:       config{decls, deref_k, heap_size, reg_size},
%       decls:        Decls (see wam_circuit_ir:cir_default_decls/3),
%       constants:    list of Constant-Id (interned atomic constants),
%       instructions: the accepted WAM items, in order,
%       ops:          Circuit IR ops (macros unexpanded; cir_eval/4 expands)
%   }
%
% Options:
%   heap_size(H)  heap cells (default 32)
%   reg_size(R)   registers (default: max(arity, highest register used))
%   deref_k(K)    deref unroll bound (default 8)
%   module(M)     module holding the predicate (default user)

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
wam_circuit_supported_instruction(put_variable/2).
wam_circuit_supported_instruction(unify_value/1).
wam_circuit_supported_instruction(proceed/0).

% ---------------------------------------------------------------------------
% Items -> circuit
% ---------------------------------------------------------------------------

%% compile_wam_items_to_circuit(+PredIndicator, +Items, +Options, -Circuit)
compile_wam_items_to_circuit(PredIndicator, Items0, Options, Circuit) :-
    pred_arity(PredIndicator, PA),
    strip_entry_label(Items0, Items),
    check_items(Items, PredIndicator),
    max_register_used(Items, MaxReg),
    PA = _/Arity,
    option(reg_size(R), Options, 0),
    RegSize is max(R, max(Arity, MaxReg)),
    option(heap_size(H), Options, 32),
    option(deref_k(K), Options, 8),
    must_be(positive_integer, H),
    must_be(positive_integer, K),
    RegSize1 is max(1, RegSize),
    cir_default_decls(H, RegSize1, Decls),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: RegSize1},
    foldl(lower_item(PredIndicator, Config), Items, ([]-[]), (RevOps-Consts)),
    reverse(RevOps, OpLists),
    append(OpLists, Ops),
    Circuit = wam_circuit{
        pred: PA,
        config: Config,
        decls: Decls,
        constants: Consts,
        instructions: Items,
        ops: Ops
    }.

pred_arity(_:P/A, P/A) :- !.
pred_arity(P/A, P/A) :- !.
pred_arity(PI, _) :-
    domain_error(predicate_indicator, PI).

strip_entry_label([label(_)|Items], Items) :- !.
strip_entry_label(Items, Items).

%% Every item must be supported, and proceed (if present) must be last.
check_items(Items, PI) :-
    check_items_(Items, PI).

check_items_([], _).
check_items_([proceed], _) :- !.
check_items_([proceed|_], PI) :- !,
    throw_unsupported(proceed_not_last, PI).
check_items_([Item|Rest], PI) :-
    (   supported_item(Item)
    ->  true
    ;   throw_unsupported(Item, PI)
    ),
    check_items_(Rest, PI).

supported_item(get_constant(_, Reg))  :- register_index(Reg, _).
supported_item(put_variable(X, A))    :- register_index(X, _), register_index(A, _).
supported_item(unify_value(X))        :- register_index(X, _).

throw_unsupported(Item, PI) :-
    throw(error(wam_circuit_unsupported(Item, PI),
                context(wam_circuit_target:compile_predicate/3,
                        'supported: get_constant/2, put_variable/2, unify_value/1, proceed/0 (last); A/X registers only'))).

%% register_index(+RegText, -Index) is semidet.
%  "A1"/"X1" (string or atom) -> 0. Y registers are not accepted.
register_index(Reg, Index) :-
    (   string(Reg) -> string_chars(Reg, Chars)
    ;   atom(Reg)   -> atom_chars(Reg, Chars)
    ),
    Chars = [Bank|Digits],
    memberchk(Bank, ['A', 'X']),
    Digits \== [],
    number_chars(N, Digits),
    integer(N),
    N >= 1,
    Index is N - 1.

max_register_used(Items, Max) :-
    findall(N,
            ( member(Item, Items),
              item_register(Item, Reg),
              register_index(Reg, I),
              N is I + 1
            ),
            Ns),
    max_list([0|Ns], Max).

item_register(get_constant(_, R), R).
item_register(put_variable(X, _), X).
item_register(put_variable(_, A), A).
item_register(unify_value(X), X).

% ---------------------------------------------------------------------------
% Lowering one item
% ---------------------------------------------------------------------------

lower_item(_PI, _Config, proceed, Ops0-C0, Ops0-C0) :- !.
lower_item(_PI, Config, get_constant(CText, Reg), Ops0-C0, [Ops|Ops0]-C) :- !,
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C),
    register_index(Reg, Ai),
    cir_lower_get_constant(Id, Ai, Config, Ops).
lower_item(_PI, Config, put_variable(XText, AText), Ops0-C0, [Ops|Ops0]-C0) :- !,
    register_index(XText, Xn),
    register_index(AText, Ai),
    cir_lower_put_variable(Xn, Ai, Config, Ops).
lower_item(_PI, Config, unify_value(XText), Ops0-C0, [Ops|Ops0]-C0) :- !,
    register_index(XText, Vn),
    cir_lower_unify_value(Vn, Config, Ops).
lower_item(PI, _Config, Item, _, _) :-
    throw_unsupported(Item, PI).

%% constant_term(+Text, -Constant) is det.
%  WAM items carry constants as text, written by
%  wam_target:quote_wam_constant/2 so that each type has its own spelling:
%    42, 1.5             numbers
%    "hi"                the string "hi"
%    '"hi"', '[]', '42'  quoted atoms (the atom '"hi"', the atom '[]', ...)
%    []                  the empty list
%    red, A, _           bare atoms (bare text that would read as a
%                        variable, such as A or _, is still an atom)
%  Reading the text as a Prolog term recovers the exact constant. Strings
%  are read as strings regardless of the module's double_quotes flag.
constant_term(Text, Const) :-
    (   string(Text) -> S = Text
    ;   atom(Text)   -> atom_string(Text, S)
    ;   number(Text) -> number_string(Text, S)
    ),
    (   catch(term_string(T, S, [double_quotes(string)]), _, fail),
        atomic(T)
    ->  Const = T
    ;   atom_string(Const, S)
    ).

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
%  Builds the argument registers from Args, evaluates the circuit's ops with
%  the exact evaluator, and reports Status (ok | fail | incomplete). Answer
%  is a copy of Args with variables bound to the constants the circuit bound
%  them to (unbound variables stay unbound). Arguments must be atomic or
%  unbound; compound arguments raise a domain_error until milestone 2.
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
    cir_eval(Decls, Circuit.ops, S2, S3),
    cir_get_status(S3, Status),
    (   Status == ok
    ->  read_back(Answer0, Cells, Consts, S3, Answer)
    ;   Answer = Answer0
    ).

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
read_back([], [], _, _, []).
read_back([A|As], [Cell|Cells], Consts, S, [B|Bs]) :-
    (   var(A)
    ->  deref_cell(S, Cell, Tag, Val),
        (   cir_tag_con(Tag)
        ->  member(B0-Val, Consts), !, B = B0
        ;   B = A
        )
    ;   B = A
    ),
    read_back(As, Cells, Consts, S, Bs).

deref_cell(S, Addr, Tag, Val) :-
    cir_get_table(S, heap_tag, Ts),
    cir_get_table(S, heap_val, Vs),
    nth0(Addr, Ts, T),
    nth0(Addr, Vs, V),
    (   cir_tag_ref(T), V =\= Addr
    ->  deref_cell(S, V, Tag, Val)
    ;   Tag = T, Val = V
    ).
