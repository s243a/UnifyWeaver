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
% Scope (M2a step + M2b control + M2c compound terms / general unify):
%   Supported instructions: get_constant/2, get_variable/2, get_value/2,
%   put_variable/2, put_value/2, put_constant/2, put_unsafe_value/2
%   (as put_value), unify_value/1, proceed/0, call/2, execute/1,
%   allocate/0, deallocate/0, plus compound-term ops:
%   get_structure/2, get_list/1, put_structure/2, put_list/1,
%   unify_variable/1, unify_constant/1, set_variable/1, set_value/1,
%   set_constant/1. get/put_structure with '[|]'/2 only are rewritten to
%   get/put_list when building the code table (modern SWI list functor;
%   literal '.'/2 compounds stay structures).
%   Registers A/X/Y use M2b encoding (A = index 0..127, X = 128+index,
%   Y = 256+index). An operand that would leave its bank is a
%   compile-time error, not a silent change of register class.
%   Default compilation builds a program code table for the queried
%   predicate and every predicate it calls transitively, resolving
%   call/execute to entry addresses. Predicates with more than one
%   clause (choice points) still raise wam_circuit_unsupported/2.
%   Option circuit_mode(straight_line) keeps the M1 concatenated
%   lowering for the M1 instruction subset (no control flow / compounds).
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
%       functors:     list of Name/Arity-Id (step mode),
%       functor_arity: list of arity by functor id (step mode; id 0 unused),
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
%   max_steps(N)              step runner budget (default CodeLen+MaxPdl+8)
%   max_env(N)                environment stack frames (default 8)
%   max_pdl(N)                unification PDL capacity (default 4;
%                             raised automatically only when the option
%                             is given; MaxPdl=0 when the program cannot
%                             push general unify)
%   max_functors(N)           functor_arity table size floor (default 16)
%   max_y(N)                  Y-register bank size (default: max Y used).
%                             A Y operand with index >= N is rejected.
%   module(M)                 module holding the predicate (default user)

:- module(wam_circuit_target, [
    compile_predicate/3,                  % +Pred/Arity, +Options, -Circuit
    compile_predicate_to_circuit/3,       % +Pred/Arity, +Options, -Circuit
    compile_wam_items_to_circuit/4,       % +Pred/Arity, +Items, +Options, -Circuit
    wam_circuit_supported_instruction/1,  % ?Name/Arity
    wam_circuit_run/4,                    % +Circuit, +Args, -Status, -Answer
    flatten_wam_items/2                   % +Items, -Flat (nested → flat WAM order)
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
wam_circuit_supported_instruction(get_structure/2).
wam_circuit_supported_instruction(get_list/1).
wam_circuit_supported_instruction(put_structure/2).
wam_circuit_supported_instruction(put_list/1).
wam_circuit_supported_instruction(unify_variable/1).
wam_circuit_supported_instruction(unify_constant/1).
wam_circuit_supported_instruction(set_variable/1).
wam_circuit_supported_instruction(set_value/1).
wam_circuit_supported_instruction(set_constant/1).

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
    option(max_pdl(MaxPdl0), Options, 4),
    option(max_functors(MaxFun0), Options, 16),
    option(circuit_mode(Mode0), Options, step),
    must_be(positive_integer, H),
    must_be(positive_integer, K),
    must_be(positive_integer, MaxEnv0),
    must_be(positive_integer, MaxPdl0),
    must_be(positive_integer, MaxFun0),
    RegSize1 is max(1, RegSize),
    MaxX is max(1, MaxX0),
    MaxY is max(1, MaxY0),
    (   Mode0 == straight_line
    ->  check_straight_line_items(Items, PredIndicator),
        compile_straight_line(PA, Items, H, RegSize1, K, Circuit)
    ;   Mode0 == step
    ->  compile_step_circuit(RootKey, Items, H, RegSize1, MaxX, K, MaxEnv0, MaxY,
                             MaxPdl0, MaxFun0, Options, Circuit)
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
supported_item(get_structure(_, Reg)) :- register_enc(Reg, _).
supported_item(get_list(Reg))         :- register_enc(Reg, _).
supported_item(put_structure(_, Reg)) :- register_enc(Reg, _).
supported_item(put_list(Reg))         :- register_enc(Reg, _).
supported_item(unify_variable(X))     :- register_enc(X, _).
supported_item(unify_constant(_)).
supported_item(set_variable(X))       :- register_enc(X, _).
supported_item(set_value(X))          :- register_enc(X, _).
supported_item(set_constant(_)).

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
                        'supported: get/put/unify/set/structure/list + call/execute/allocate/deallocate; single-clause predicates; A/X/Y registers'))).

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
item_register(get_structure(_, R), R).
item_register(get_list(R), R).
item_register(put_structure(_, R), R).
item_register(put_list(R), R).
item_register(unify_variable(X), X).
item_register(set_variable(X), X).
item_register(set_value(X), X).
item_register(lv(_, _, R, _), R).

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
                     MaxPdl0, MaxFun0, Options, Circuit) :-
    option(max_y(MaxYCap), Options, 0),
    (   MaxYCap == 0
    ->  true
    ;   must_be(positive_integer, MaxYCap)
    ),
    build_program_table(RootKey, Items, RegSize0, MaxX0, MaxY0, MaxYCap,
                        CodeOp, CodeA1, CodeA2, Consts, Functors, Entries,
                        RegSize, MaxX, MaxY, MaxImm, FlatRootItems),
    length(CodeOp, CodeLen0),
    CodeLen is max(1, CodeLen0),
    (   CodeLen0 =:= 0
    ->  CodeOp1 = [0], CodeA11 = [0], CodeA21 = [0]
    ;   CodeOp1 = CodeOp, CodeA11 = CodeA1, CodeA21 = CodeA2
    ),
    length(Functors, NFun),
    % Headroom for query-only functors interned at run time.
    MaxFunctors is max(MaxFun0, max(1, NFun + 8)),
    % Only wire compound opcode branches when the program uses them.
    % Drop PDL entirely for programs that cannot push general unify
    % (no get_value / unify_value / compound ops) so M1-style fact
    % parity loops stay fast.
    (   code_uses_compound_opcodes(CodeOp1)
    ->  Compounds = 1
    ;   Compounds = 0
    ),
    (   Compounds =:= 1
    ->  MaxPdl = MaxPdl0
    ;   code_needs_pdl(CodeOp1)
    ->  MaxPdl = MaxPdl0
    ;   MaxPdl = 0
    ),
    build_functor_arity_table(Functors, MaxFunctors, FunctorArity),
    cir_reg_y_base(YBase),
    ImmHi0 is max(MaxImm, YBase + MaxY),
    ImmHi1 is max(ImmHi0, CodeLen),
    ImmHi2 is max(ImmHi1, MaxFunctors),
    cir_step_decls(H, RegSize, MaxX, CodeLen, ImmHi2, MaxEnv, MaxY,
                   MaxFunctors, MaxPdl, Decls),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: RegSize,
                    xreg_size: MaxX, max_env: MaxEnv, max_y: MaxY,
                    code_len: CodeLen, max_pdl: MaxPdl,
                    max_functors: MaxFunctors, compounds: Compounds},
    cir_lower_step(Config, CodeLen, Ops),
    cir_compile_ops(Decls, Ops, CompiledOps),
    option(max_steps(MaxSteps), Options, 0),
    (   MaxSteps =:= 0
    ->  MaxSteps1 is CodeLen + MaxPdl + 8
    ;   MaxSteps1 = MaxSteps
    ),
    circuit_pred_arity(RootKey, Pred, Arity),
    Circuit = wam_circuit{
        pred: Pred/Arity,
        mode: step,
        config: Config,
        decls: Decls,
        constants: Consts,
        functors: Functors,
        functor_arity: FunctorArity,
        instructions: FlatRootItems,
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

%% code_uses_compound_opcodes(+CodeOp) is semidet.
code_uses_compound_opcodes(CodeOp) :-
    cir_op_get_structure(OGS),
    cir_op_get_list(OGL),
    cir_op_unify_variable(OUVar),
    cir_op_unify_constant(OUCon),
    cir_op_put_structure(OPS),
    cir_op_put_list(OPL),
    cir_op_set_variable(OSVar),
    cir_op_set_value(OSVal),
    cir_op_set_constant(OSCon),
    member(Op, CodeOp),
    memberchk(Op, [OGS, OGL, OUVar, OUCon, OPS, OPL, OSVar, OSVal, OSCon]),
    !.

%% code_needs_pdl(+CodeOp) is semidet.
%  get_value / unify_value may push STR/LIS pairs when query args are
%  compounds (e.g. same/2).
code_needs_pdl(CodeOp) :-
    cir_op_get_value(OGUE),
    cir_op_unify_value(OUV),
    member(Op, CodeOp),
    memberchk(Op, [OGUE, OUV]),
    !.

%% build_functor_arity_table(+Functors, +Size, -ArityList) is det.
%  Functors = [Name/Arity-Id, ...]. ArityList[Id] = Arity; slot 0 is 0.
build_functor_arity_table(Functors, Size, ArityList) :-
    length(ArityList0, Size),
    maplist(=(0), ArityList0),
    foldl(install_functor_arity, Functors, ArityList0, ArityList).

install_functor_arity((_Name/Arity)-Id, List0, List) :-
    length(List0, Size),
    (   integer(Id), Id >= 0, Id < Size
    ->  replace_nth0(List0, Id, Arity, List)
    ;   List = List0
    ).

%% build_program_table(+RootKey, +RootItems, +RegSize0, +MaxX0, +MaxY0,
%%                     +MaxYCap, -Op, -A1, -A2, -Consts, -Functors, -Entries,
%%                     -RegSize, -MaxX, -MaxY, -MaxImm)
%  RootKey is Module:Pred/Arity. Entries are keyed the same way so two
%  modules' identical Pred/Arity never collide. RegSize / MaxX / MaxY
%  cover the whole reachable program. MaxYCap > 0 is a hard Y-bank size
%  (a Y operand at or past it is rejected); 0 sizes MaxY from the code.
build_program_table(RootKey, RootItems, RegSize0, MaxX0, MaxY0, MaxYCap,
                    Ops, A1s, A2s, Consts, Functors, Entries,
                    RegSize, MaxX, MaxY, MaxImm, FlatRootItems) :-
    collect_program_preds(RootKey, RootItems, PredItems0),
    maplist(canonicalize_pred_items, PredItems0, PredItems1),
    maplist(flatten_pred_items, PredItems1, PredItems),
    PredItems = [RootKey-FlatRootItems|_],
    foldl(max_a_of_pred, PredItems, RegSize0, RegSize1),
    foldl(max_x_of_pred, PredItems, MaxX0, MaxX1),
    foldl(max_y_of_pred, PredItems, MaxY0, MaxY1),
    RegSize is max(1, RegSize1),
    MaxX is max(1, MaxX1),
    (   integer(MaxYCap), MaxYCap > 0
    ->  MaxY = MaxYCap
    ;   MaxY is max(1, MaxY1)
    ),
    assign_entries(PredItems, 0, Entries, _Chunks),
    encode_program(PredItems, RegSize, MaxX, MaxY, Entries,
                   Ops, A1s, A2s, Consts, Functors, MaxImm).

flatten_pred_items(Key-Items0, Key-Items) :-
    flatten_wam_items(Items0, Items).

canonicalize_pred_items(Key-Items0, Key-Items) :-
    canonicalize_items(Items0, Items).

%% flatten_wam_items(+Items, -Flat) is det.
%  Register operands are canonicalized first, with the same parser the
%  encoder uses (X02 and X2 are one register). Every later step —
%  logical-variable repair, renaming, the reaching check, and the bank
%  guard — sees only that form.
%
%  Nested get/put_structure|list are rewritten to classic flat WAM
%  order: all of a structure's argument unify_*/set_* first, then each
%  nested block, recursively. No register is renamed during that reorder.
%
%  Logical-variable identity is tagged on the original order, scoped to
%  each head or body-goal group. After flattening, repair adjusts only
%  unify_/set_ forms so each lvar's first flat occurrence is *_variable.
%
%  A Y operand is legal only while a frame is live: after allocate and
%  before the matching deallocate, in this instruction order. A Y use
%  before allocate or after deallocate is wam_circuit_unsupported/2
%  naming that instruction and register.
%
%  Then one check walks the original order and the repaired flat order
%  as a single straight-line pass. It consults instr_effects/2 for every
%  instruction. X, A and Y definitions persist across allocate and
%  deallocate. call(P/N) and execute(P/N) first read A1..AN, where N is
%  the arity declared by that P/N, then opaque-write every X and A
%  register, the same way in both orders. call's second operand must be
%  that same N; a different count is wam_circuit_unsupported/2 naming
%  the call and both counts, and the read check does not use it.
%  Argument registers are fixed by the calling convention: if flatten
%  changes which write supplies one of those reads, that is
%  wam_circuit_unsupported/2 naming the call and the register, not a
%  rename. Nothing else resets the map. A non-lvar read must see the
%  same write instruction in both orders. An lvar read must still reach
%  that same logical variable after the reorder. Where an X read does
%  not, that lifetime moves to the lowest X register whose live range
%  does not overlap it. An A or Y read that does not is rejected with
%  wam_circuit_unsupported/2. Flat code that is not reordered keeps its
%  registers. If no X register is free, that is a compile-time error;
%  the 128-register X bank is not widened.
flatten_wam_items(Items, Flat) :-
    flatten_aligned(Items, _Orig, Fixed),
    maplist(iid_core, Fixed, _, FixedCores),
    untag_logical_vars(FixedCores, Flat).

%% flatten_aligned(+Items, -Orig, -Fixed) is det.
%  Orig is compiler order with instruction ids and logical-variable tags.
%  Fixed is that order flattened, lvar-repaired, and reaching-aligned.
%  segment_conflicts(Orig, Fixed, Conflicts) is the reaching-definition
%  check: every register read in Fixed sees the same write as in Orig.
flatten_aligned(Items0, Orig, Fixed) :-
    canonicalize_items(Items0, Items),
    require_y_frame(Items),
    stamp_item_ids(Items, Stamped),
    maplist(iid_core, Stamped, Ids, Cores),
    tag_logical_vars(Cores, Tagged),
    maplist(zip_iid, Ids, Tagged, Orig),
    max_x_used(Items, MaxX0),
    flatten_wam_items_(Orig, MaxX0, _MaxX, Flat0),
    maplist(iid_core, Flat0, FlatIds, FlatCores),
    repair_logical_var_forms(FlatCores, RepairedCores),
    maplist(zip_iid, FlatIds, RepairedCores, Repaired),
    align_reaching(Orig, Repaired, Fixed).

stamp_item_ids(Items, Out) :-
    stamp_item_ids(Items, 1, Out).

stamp_item_ids([], _, []).
stamp_item_ids([Item|Items], N, [iid(N, Item)|Out]) :-
    N1 is N + 1,
    stamp_item_ids(Items, N1, Out).

iid_core(iid(Id, Core), Id, Core).

zip_iid(Id, Core, iid(Id, Core)).

item_core(iid(_, Core), Core) :- !.
item_core(Core, Core).

rewrap_core(iid(Id, _), Core, iid(Id, Core)) :- !.
rewrap_core(_, Core, Core).

%% tag_logical_vars(+Items, -Tagged) is det.
%  Walk compiler order *within each head or body-goal group*. A group is
%  the instructions for one head unification or one goal's argument
%  setup. Boundaries: label/allocate (start head), the first put_*/set_*
%  after head (start body), and deallocate/call/execute (next goal).
%  Register→lvar maps (and VF) reset at each boundary so X/Y reuse across
%  groups does not merge distinct logical variables. InitRegs tracks
%  registers already written (get/put_variable, unify/set_variable, and
%  structure targets) across head→body so a body set_value of a head
%  register stays *_value (not flipped to *_variable). X InitRegs clear
%  at call/execute. Tags are lv(Kind, Form, Reg, LVar).
tag_logical_vars(Items, Tagged) :-
    tag_logical_vars_(Items, head, [], [], [], 0,
                      _Mode, _Map, _VF, _Init, _Next, Tagged).

%% Map = [Reg-LVar, ...]. VF = lvars first seen as *_value inside this
%% group (shared-compiler body-order quirk: set_value before set_variable).
%% Init = registers known written. sticky(R) marks a value of an already
%% initialized register (repair must not convert it to *_variable).
tag_logical_vars_([], Mode, Map, VF, Init, Next,
                   Mode, Map, VF, Init, Next, []).
tag_logical_vars_([Instr|Rest], Mode0, Map0, VF0, Init0, Next0,
                   Mode, Map, VF, Init, Next, [Tagged|TaggedRest]) :-
    lvar_group_reset(Instr, Mode0, Mode1, Map0, VF0, Init0, Map1, VF1, Init1),
    tag_one_instr(Instr, Map1, VF1, Init1, Next0, Map2, VF2, Init2, Next1, Tagged),
    tag_logical_vars_(Rest, Mode1, Map2, VF2, Init2, Next1,
                      Mode, Map, VF, Init, Next, TaggedRest).

%% Explicit control boundaries and head↔body transitions.
%% Map/VF always clear at boundaries; Init persists across head→body,
%% but X registers are dropped at call/execute (temps reused).
lvar_group_reset(label(_), _, head, _, _, Init, [], [], Init) :- !.
lvar_group_reset(allocate, _, head, _, _, Init, [], [], Init) :- !.
lvar_group_reset(deallocate, _, body, _, _, Init, [], [], Init) :- !.
lvar_group_reset(call(_, _), _, body, _, _, Init0, [], [], Init) :- !,
    clear_x_init_regs(Init0, Init).
lvar_group_reset(call(_), _, body, _, _, Init0, [], [], Init) :- !,
    clear_x_init_regs(Init0, Init).
lvar_group_reset(execute(_), _, body, _, _, Init0, [], [], Init) :- !,
    clear_x_init_regs(Init0, Init).
lvar_group_reset(Instr, head, body, _, _, Init, [], [], Init) :-
    body_group_instr(Instr), !.
lvar_group_reset(Instr, body, head, _, _, Init, [], [], Init) :-
    head_group_instr(Instr), !.
lvar_group_reset(_, Mode, Mode, Map, VF, Init, Map, VF, Init).

body_group_instr(put_structure(_, _)).
body_group_instr(put_list(_)).
body_group_instr(put_variable(_, _)).
body_group_instr(put_value(_, _)).
body_group_instr(put_constant(_, _)).
body_group_instr(put_unsafe_value(_, _)).
body_group_instr(set_variable(_)).
body_group_instr(set_value(_)).
body_group_instr(set_constant(_)).

head_group_instr(get_structure(_, _)).
head_group_instr(get_list(_)).
head_group_instr(get_variable(_, _)).
head_group_instr(get_value(_, _)).
head_group_instr(get_constant(_, _)).
head_group_instr(unify_variable(_)).
head_group_instr(unify_value(_)).
head_group_instr(unify_constant(_)).

tag_one_instr(unify_variable(R), Map0, VF0, Init0, Next0, Map, VF, Init, Next,
              lv(unify, variable, R, L)) :- !,
    tag_variable_occ(R, Map0, VF0, Init0, Next0, Map, VF, Init, Next, L).
tag_one_instr(set_variable(R), Map0, VF0, Init0, Next0, Map, VF, Init, Next,
              lv(set, variable, R, L)) :- !,
    tag_variable_occ(R, Map0, VF0, Init0, Next0, Map, VF, Init, Next, L).
tag_one_instr(unify_value(R), Map0, VF0, Init0, Next0, Map, VF, Init, Next,
              lv(unify, value, R, L)) :- !,
    tag_value_occ(R, Map0, VF0, Init0, Next0, Map, VF, Init, Next, L).
tag_one_instr(set_value(R), Map0, VF0, Init0, Next0, Map, VF, Init, Next,
              lv(set, value, R, L)) :- !,
    tag_value_occ(R, Map0, VF0, Init0, Next0, Map, VF, Init, Next, L).
tag_one_instr(get_variable(R, A), Map, VF, Init0, Next, Map, VF, Init, Next,
              get_variable(R, A)) :- !,
    mark_reg_init(Init0, R, Init1),
    mark_reg_init(Init1, A, Init).
tag_one_instr(put_variable(R, A), Map, VF, Init0, Next, Map, VF, Init, Next,
              put_variable(R, A)) :- !,
    mark_reg_init(Init0, R, Init1),
    mark_reg_init(Init1, A, Init).
tag_one_instr(get_structure(F, R), Map, VF, Init0, Next, Map, VF, Init, Next,
              get_structure(F, R)) :- !,
    mark_reg_init(Init0, R, Init).
tag_one_instr(put_structure(F, R), Map, VF, Init0, Next, Map, VF, Init, Next,
              put_structure(F, R)) :- !,
    mark_reg_init(Init0, R, Init).
tag_one_instr(get_list(R), Map, VF, Init0, Next, Map, VF, Init, Next,
              get_list(R)) :- !,
    mark_reg_init(Init0, R, Init).
tag_one_instr(put_list(R), Map, VF, Init0, Next, Map, VF, Init, Next,
              put_list(R)) :- !,
    mark_reg_init(Init0, R, Init).
tag_one_instr(Instr, Map, VF, Init, Next, Map, VF, Init, Next, Instr).

tag_variable_occ(R, Map0, VF0, Init0, Next0, Map, VF, Init, Next, L) :-
    (   reg_map_get(Map0, R, L0),
        select(L0, VF0, VF1)
    ->  % Prior orphan value for R: same logical variable.
        L = L0, Map = Map0, VF = VF1, Next = Next0,
        mark_reg_init(Init0, R, Init)
    ;   L = Next0, Next is Next0 + 1,
        reg_map_put(Map0, R, L, Map),
        VF = VF0,
        mark_reg_init(Init0, R, Init)
    ).

tag_value_occ(R, Map0, VF0, Init0, Next0, Map, VF, Init, Next, L) :-
    (   reg_map_get(Map0, R, L)
    ->  Map = Map0, VF = VF0, Init = Init0, Next = Next0
    ;   reg_is_init(Init0, R)
    ->  % Already written in an earlier group/instr (e.g. wrap/2 head→body).
        L = sticky(R), Map = Map0, VF = VF0, Init = Init0, Next = Next0
    ;   % Value before any variable for R (e.g. mk/1 body from wam_target).
        L = Next0, Next is Next0 + 1,
        reg_map_put(Map0, R, L, Map),
        VF = [L|VF0],
        Init = Init0
    ).

reg_map_get([R0-L|_], R, L) :- same_reg_text(R0, R), !.
reg_map_get([_|Map], R, L) :- reg_map_get(Map, R, L).

reg_map_put(Map0, R, L, [R-L|Map1]) :-
    exclude_reg(Map0, R, Map1).

exclude_reg([], _, []).
exclude_reg([R0-_|Map], R, Map1) :-
    same_reg_text(R0, R), !,
    exclude_reg(Map, R, Map1).
exclude_reg([E|Map], R, [E|Map1]) :-
    exclude_reg(Map, R, Map1).

mark_reg_init(Init0, R, Init) :-
    (   reg_is_init(Init0, R)
    ->  Init = Init0
    ;   Init = [R|Init0]
    ).

reg_is_init([R0|_], R) :- same_reg_text(R0, R), !.
reg_is_init([_|Init], R) :- reg_is_init(Init, R).

clear_x_init_regs([], []).
clear_x_init_regs([R|Rs], Out) :-
    (   is_x_reg_name(R)
    ->  clear_x_init_regs(Rs, Out)
    ;   clear_x_init_regs(Rs, Out1),
        Out = [R|Out1]
    ).

is_x_reg_name(R) :-
    (atom(R) ; string(R)),
    atom_string(R, S),
    string_chars(S, ['X'|_]), !.

%% repair_logical_var_forms(+Tagged, -TaggedOut) is det.
%  Per logical variable id: first occurrence in flat order → Form=variable;
%  later occurrences → Form=value. sticky(R) values stay *_value (register
%  was initialized outside the unify/set pair). Kind and Reg unchanged.
repair_logical_var_forms(Tagged, Out) :-
    repair_logical_var_forms_(Tagged, [], Out).

repair_logical_var_forms_([], _, []).
repair_logical_var_forms_([lv(Kind, _Form, R, sticky(S))|Rest], Seen,
                          [lv(Kind, value, R, sticky(S))|Out]) :- !,
    repair_logical_var_forms_(Rest, Seen, Out).
repair_logical_var_forms_([lv(Kind, _Form, R, L)|Rest], Seen0, [lv(Kind, Form, R, L)|Out]) :- !,
    (   memberchk(L, Seen0)
    ->  Form = value,
        Seen1 = Seen0
    ;   Form = variable,
        Seen1 = [L|Seen0]
    ),
    repair_logical_var_forms_(Rest, Seen1, Out).
repair_logical_var_forms_([Instr|Rest], Seen, [Instr|Out]) :-
    repair_logical_var_forms_(Rest, Seen, Out).

untag_logical_vars([], []).
untag_logical_vars([lv(unify, variable, R, _)|Rest], [unify_variable(R)|Out]) :- !,
    untag_logical_vars(Rest, Out).
untag_logical_vars([lv(unify, value, R, _)|Rest], [unify_value(R)|Out]) :- !,
    untag_logical_vars(Rest, Out).
untag_logical_vars([lv(set, variable, R, _)|Rest], [set_variable(R)|Out]) :- !,
    untag_logical_vars(Rest, Out).
untag_logical_vars([lv(set, value, R, _)|Rest], [set_value(R)|Out]) :- !,
    untag_logical_vars(Rest, Out).
untag_logical_vars([Instr|Rest], [Instr|Out]) :-
    untag_logical_vars(Rest, Out).

flatten_wam_items_([], MaxX, MaxX, []).
flatten_wam_items_([Wrapped0|Rest], MaxX0, MaxX, Flat) :-
    item_core(Wrapped0, Item0),
    canonicalize_list_head(Item0, Item),
    rewrap_core(Wrapped0, Item, Wrapped),
    (   structure_head_arity(Item, Arity)
    ->  take_structure_args(Arity, Rest, Args, Nests, After),
        flatten_nests_no_repair(Nests, MaxX0, MaxX2, FlatNestLists),
        append(FlatNestLists, FlatNests),
        append(Args, FlatNests, Body),
        flatten_wam_items_(After, MaxX2, MaxX, FlatRest),
        append([Wrapped|Body], FlatRest, Flat)
    ;   flatten_wam_items_(Rest, MaxX0, MaxX, FlatRest),
        Flat = [Wrapped|FlatRest]
    ).

%% Nested blocks: flatten structure order only; lvar repair runs once
%% on the top-level tagged flat list. The fresh-X counter is the same
%% predicate-wide counter the parent is using — a per-subtree
%% max_x_used/2 would hand sibling nests the same fresh register.
flatten_nests_no_repair([], MaxX, MaxX, []).
flatten_nests_no_repair([Nest|Nests], MaxX0, MaxX, [Flat|Flats]) :-
    flatten_nest_no_repair(Nest, MaxX0, MaxX1, Flat),
    flatten_nests_no_repair(Nests, MaxX1, MaxX, Flats).

flatten_nest_no_repair(Nest, MaxX0, MaxX, Flat) :-
    flatten_wam_items_(Nest, MaxX0, MaxX, Flat).

%% canonicalize_list_head(+Item0, -Item)
%  Only '[|]'/2 → get_list/put_list (modern SWI). Literal '.'/2 stays
%  get/put_structure.
canonicalize_list_head(get_structure(F, R), get_list(R)) :-
    functor_term(F, Name/Arity),
    is_list_functor(Name, Arity), !.
canonicalize_list_head(put_structure(F, R), put_list(R)) :-
    functor_term(F, Name/Arity),
    is_list_functor(Name, Arity), !.
canonicalize_list_head(Item, Item).

%% structure_head_arity(+Item, -Arity) is semidet.
structure_head_arity(get_structure(FText, _), Arity) :-
    functor_term(FText, _/Arity).
structure_head_arity(put_structure(FText, _), Arity) :-
    functor_term(FText, _/Arity).
structure_head_arity(get_list(_), 2).
structure_head_arity(put_list(_), 2).

%% take_structure_args(+Arity, +Items, -Args, -Nests, -Rest)
%  Each nest is the nested head+body still in compiler (nested) order,
%  suitable for a recursive flatten_wam_items/2.
take_structure_args(0, Rest, [], [], Rest) :- !.
take_structure_args(N, [Wrapped|Rest0], [Wrapped|Args], [Nest|Nests], Rest) :-
    N > 0,
    N1 is N - 1,
    item_core(Wrapped, Instr),
    (   arg_introduces_nest(Instr, Reg),
        Rest0 = [NestHeadW|NestBody0],
        item_core(NestHeadW, NestHead),
        nest_head_for_reg(NestHead, Reg)
    ->  structure_head_arity(NestHead, NestArity),
        take_structure_args(NestArity, NestBody0, NestArgs, NestNests, AfterNest),
        rebuild_nested_items(NestHeadW, NestArgs, NestNests, Nest),
        take_structure_args(N1, AfterNest, Args, Nests, Rest)
    ;   is_structure_arg_instr(Instr)
    ->  Nest = [],
        take_structure_args(N1, Rest0, Args, Nests, Rest)
    ;   throw_unsupported(structure_arg_expected(Instr), unknown)
    ).

%% rebuild_nested_items(+Head, +Args, +Nests, -Items)
%  Restore compiler nested order: each arg followed by its nest block.
rebuild_nested_items(Head, Args, Nests, [Head|Items]) :-
    rebuild_arg_seq(Args, Nests, Items).

rebuild_arg_seq([], [], []).
rebuild_arg_seq([A|Args], [Nest|Nests], Items) :-
    append([A|Nest], Rest, Items),
    rebuild_arg_seq(Args, Nests, Rest).

is_structure_arg_instr(lv(unify, _, _, _)).
is_structure_arg_instr(lv(set, _, _, _)).
is_structure_arg_instr(unify_variable(_)).
is_structure_arg_instr(unify_value(_)).
is_structure_arg_instr(unify_constant(_)).
is_structure_arg_instr(set_variable(_)).
is_structure_arg_instr(set_value(_)).
is_structure_arg_instr(set_constant(_)).

arg_introduces_nest(lv(unify, variable, Reg, _), Reg).
arg_introduces_nest(lv(set, variable, Reg, _), Reg).
arg_introduces_nest(unify_variable(Reg), Reg).
arg_introduces_nest(set_variable(Reg), Reg).

nest_head_for_reg(Item0, Reg) :-
    canonicalize_list_head(Item0, Item),
    nest_head_reg(Item, NestReg),
    same_reg_text(NestReg, Reg).

nest_head_reg(get_structure(_, Reg), Reg).
nest_head_reg(put_structure(_, Reg), Reg).
nest_head_reg(get_list(Reg), Reg).
nest_head_reg(put_list(Reg), Reg).

same_reg_text(A, B) :-
    (   register_bank_index(A, Bank, Index),
        register_bank_index(B, Bank, Index)
    ->  true
    ;   (   string(A) -> atom_string(AA, A) ; AA = A ),
        (   string(B) -> atom_string(BB, B) ; BB = B ),
        AA == BB
    ).

%% canonicalize_items(+Items, -Canon) is det.
%  Every register operand becomes BankLetter + 1-based index, using
%  register_bank_index/3 (the encoder's parser). "X02" and "X2" both
%  become "X2". Constants are not rewritten.
canonicalize_items([], []).
canonicalize_items([Item|Items], [Canon|Rest]) :-
    canonicalize_item(Item, Canon),
    canonicalize_items(Items, Rest).

canonicalize_item(get_constant(C, R), get_constant(C, R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(put_constant(C, R), put_constant(C, R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(get_variable(X, A), get_variable(X1, A1)) :- !,
    canonicalize_reg(X, X1), canonicalize_reg(A, A1).
canonicalize_item(get_value(X, A), get_value(X1, A1)) :- !,
    canonicalize_reg(X, X1), canonicalize_reg(A, A1).
canonicalize_item(put_variable(X, A), put_variable(X1, A1)) :- !,
    canonicalize_reg(X, X1), canonicalize_reg(A, A1).
canonicalize_item(put_value(X, A), put_value(X1, A1)) :- !,
    canonicalize_reg(X, X1), canonicalize_reg(A, A1).
canonicalize_item(put_unsafe_value(X, A), put_unsafe_value(X1, A1)) :- !,
    canonicalize_reg(X, X1), canonicalize_reg(A, A1).
canonicalize_item(unify_variable(R), unify_variable(R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(unify_value(R), unify_value(R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(set_variable(R), set_variable(R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(set_value(R), set_value(R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(get_structure(F, R), get_structure(F, R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(put_structure(F, R), put_structure(F, R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(get_list(R), get_list(R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(put_list(R), put_list(R1)) :- !,
    canonicalize_reg(R, R1).
canonicalize_item(Item, Item).

canonicalize_reg(Reg, Canon) :-
    (   register_bank_index(Reg, Bank, Index)
    ->  upcase_atom(Bank, Letter),
        N is Index + 1,
        format(string(Canon), '~w~d', [Letter, N])
    ;   Canon = Reg
    ).

fresh_x_reg(Index1Based, Reg) :-
    format(string(Reg), 'X~w', [Index1Based]).

%% align_reaching(+Orig, +Flat0, -Flat) is det.
%  Orig and Flat0 are iid(Id, Instr) lists. Orig is tagged compiler
%  order. Flat0 is flattened and lvar-repaired. A plain or sticky read
%  must see the same write instruction in both. An lvar read in the flat
%  order must reach that same logical variable (the tag records the
%  original-order identity; repair may swap which instruction writes it).
%  The walk is the whole clause. allocate and deallocate do not reset
%  X, A or Y. call and execute read A1..AN and then opaque-write every
%  X and A. The reads and writes come from instr_effects/2.
align_reaching(Orig, Flat0, Flat) :-
    length(Flat0, N),
    Cap is N + 2,
    align_reaching(Orig, Flat0, 0, Cap, Flat).

align_reaching(_, _, N, Cap, _) :-
    N >= Cap, !,
    throw(error(wam_circuit_unsupported(reaching_unresolved, flat),
                context(wam_circuit_target:flatten_wam_items/2,
                        'reaching-definition repair did not settle'))).
align_reaching(Orig, Flat0, N, Cap, Flat) :-
    segment_conflicts(Orig, Flat0, Conflicts),
    (   Conflicts == []
    ->  Flat = Flat0
    ;   first_ay(Conflicts, Instr, Reg)
    ->  throw(error(wam_circuit_unsupported(Instr, Reg),
                    context(wam_circuit_target:flatten_wam_items/2,
                            'flatten reordered a read of an A or Y register')))
    ;   Conflicts = [x(Kind, Reg, ReadId, Surface)|_],
        rename_conflict(Orig, Flat0, Kind, Reg, ReadId, Surface, Flat1),
        N1 is N + 1,
        align_reaching(Orig, Flat1, N1, Cap, Flat)
    ).

first_ay([ay(Instr, Reg)|_], Instr, Reg) :- !.
first_ay([_|Cs], Instr, Reg) :-
    first_ay(Cs, Instr, Reg).

%% No control instruction ends the reaching walk. allocate, deallocate,
%% label and proceed leave X, A and Y definitions in place. call and
%% execute read A1..AN first (instr_effects/2), then opaque-write every
%% X and A register (see opaque_xa/3). That is not a map reset.
segment_boundary(_) :- !, fail.

item_id(iid(Id, _), Id) :- !.
item_id(_, 0).

segment_conflicts(Orig, Flat, Conflicts) :-
    segment_conflicts(Orig, Flat, Conflicts, []).

segment_conflicts([], [], Tail, Tail) :- !.
segment_conflicts([], _, _, _) :- !,
    throw(error(wam_circuit_unsupported(segment_mismatch(empty, remaining), empty),
                context(wam_circuit_target:flatten_wam_items/2,
                        'straight-line segments diverged'))).
segment_conflicts(_, [], _, _) :- !,
    throw(error(wam_circuit_unsupported(segment_mismatch(remaining, empty), remaining),
                context(wam_circuit_target:flatten_wam_items/2,
                        'straight-line segments diverged'))).
segment_conflicts(Orig, Flat, Conflicts, Tail) :-
    take_piece(Orig, PieceO, Orig1),
    take_piece(Flat, PieceF, Flat1),
    piece_conflicts(PieceO, PieceF, Conflicts, Mid),
    segment_conflicts(Orig1, Flat1, Mid, Tail).

take_piece([Item|Rest], boundary(Item), Rest) :-
    item_core(Item, Body),
    segment_boundary(Body), !.
take_piece(Items, segment(Seg), Rest) :-
    take_until_boundary(Items, Seg, Rest).

take_until_boundary([Item|Rest], [Item|Seg], RestOut) :-
    item_core(Item, Body),
    \+ segment_boundary(Body), !,
    take_until_boundary(Rest, Seg, RestOut).
take_until_boundary(Rest, [], Rest).

piece_conflicts(boundary(A), boundary(B), Tail, Tail) :- !,
    item_core(A, CA),
    item_core(B, CB),
    (   CA == CB
    ->  true
    ;   throw(error(wam_circuit_unsupported(segment_mismatch(CA, CB), CA),
                    context(wam_circuit_target:flatten_wam_items/2,
                            'straight-line segments diverged')))
    ).
piece_conflicts(segment(SO), segment(SF), Conflicts, Tail) :- !,
    seg_reads(SO, RO),
    seg_reads(SF, RF),
    plain_conflicts(SO, SF, RO, RF, Conflicts, Mid1),
    flat_only_plain(SO, SF, RF, RO, Mid1, Mid2),
    lvar_conflicts(SF, RF, Mid2, Tail).
piece_conflicts(A, B, _, _) :-
    throw(error(wam_circuit_unsupported(segment_mismatch(A, B), A),
                context(wam_circuit_target:flatten_wam_items/2,
                        'straight-line segments diverged'))).

seg_reads(Seg, Reads) :-
    seg_reads(Seg, [], Reads).

seg_reads([], _, []).
seg_reads([Item|Rest], Map, Reads) :-
    item_core(Item, Body),
    item_id(Item, Id),
    operand_slots(Body, Slots),
    slot_reads(Slots, Id, Body, Map, These),
    apply_writes(Slots, Id, Body, Map, Map1),
    after_control_writes(Body, Id, Map1, Map2),
    seg_reads(Rest, Map2, More),
    append(These, More, Reads).

%% call/execute clobber every X and A after their argument reads. The
%% write id is the call instruction, so both orders record the same
%% write. Y is left alone.
after_control_writes(Body, Id, Map0, Map) :-
    (   instr_effects(Body, Effects),
        memberchk(clobber_xa, Effects)
    ->  opaque_xa(Map0, Id, Map)
    ;   Map = Map0
    ).

opaque_xa(Map0, Id, [xa_opaque(Id)|Kept]) :-
    drop_xa(Map0, Kept).

drop_xa([], []).
drop_xa([xa_opaque(_)|Map], Out) :- !,
    drop_xa(Map, Out).
drop_xa([R-_|Map], Out) :-
    register_bank_index(R, Bank, _),
    (Bank == x ; Bank == a), !,
    drop_xa(Map, Out).
drop_xa([E|Map], [E|Out]) :-
    drop_xa(Map, Out).

slot_reads([], _, _, _, []).
slot_reads([op(Pos, read, Reg)|Slots], Id, Body, Map, [rd(Id, Pos, Reg, WId, WLvar, Kind)|Rs]) :- !,
    (   reach_get(Map, Reg, write(WId, WLvar))
    ->  true
    ;   WId = none,
        WLvar = none
    ),
    read_kind(Body, Kind),
    slot_reads(Slots, Id, Body, Map, Rs).
slot_reads([_|Slots], Id, Body, Map, Rs) :-
    slot_reads(Slots, Id, Body, Map, Rs).

apply_writes([], _, _, Map, Map).
apply_writes([op(_, write, Reg)|Slots], Id, Body, Map0, Map) :- !,
    write_lvar(Body, LVar),
    reach_put(Map0, Reg, write(Id, LVar), Map1),
    apply_writes(Slots, Id, Body, Map1, Map).
apply_writes([_|Slots], Id, Body, Map0, Map) :-
    apply_writes(Slots, Id, Body, Map0, Map).

write_lvar(lv(_, variable, _, L), L) :- !.
write_lvar(_, none).

read_kind(lv(_, value, _, sticky(_)), sticky) :- !.
read_kind(lv(_, value, _, L), lvar(L)) :- !.
read_kind(_, plain).

reach_get([xa_opaque(Id)|_], R, write(Id, none)) :-
    register_bank_index(R, Bank, _),
    (Bank == x ; Bank == a), !.
reach_get([xa_opaque(_)|Map], R, Ver) :- !,
    reach_get(Map, R, Ver).
reach_get([R0-Ver|_], R, Ver) :- same_reg_text(R0, R), !.
reach_get([_|Map], R, Ver) :- reach_get(Map, R, Ver).

reach_put(Map0, R, Ver, [R-Ver|Map1]) :-
    reach_drop(Map0, R, Map1).

reach_drop([], _, []).
reach_drop([R0-_|Map], R, Map1) :-
    same_reg_text(R0, R), !,
    reach_drop(Map, R, Map1).
reach_drop([E|Map], R, [E|Map1]) :-
    reach_drop(Map, R, Map1).

plain_conflicts(_, _, [], _, Tail, Tail) :- !.
plain_conflicts(SO, SF, [rd(Id, Pos, Reg, WOrig, _, Kind)|RO], RF, Cs, Tail) :-
    (   Kind == plain ; Kind == sticky ), !,
    (   rd_lookup(RF, Id, Pos, WFlat)
    ->  (   WOrig == WFlat
        ->  plain_conflicts(SO, SF, RO, RF, Cs, Tail)
        ;   class_conf(SO, SF, Id, by_id(WOrig, WFlat), Reg, Cs, Mid),
            plain_conflicts(SO, SF, RO, RF, Mid, Tail)
        )
    ;   class_conf(SO, SF, Id, by_id(WOrig, unproven), Reg, Cs, Mid),
        plain_conflicts(SO, SF, RO, RF, Mid, Tail)
    ).
plain_conflicts(SO, SF, [_|RO], RF, Cs, Tail) :-
    plain_conflicts(SO, SF, RO, RF, Cs, Tail).

flat_only_plain(_, _, [], _, Tail, Tail) :- !.
flat_only_plain(SO, SF, [rd(Id, Pos, Reg, WFlat, _, Kind)|RF], RO, Cs, Tail) :-
    (   Kind == plain ; Kind == sticky ), !,
    (   rd_lookup(RO, Id, Pos, _)
    ->  flat_only_plain(SO, SF, RF, RO, Cs, Tail)
    ;   class_conf(SO, SF, Id, by_id(unproven, WFlat), Reg, Cs, Mid),
        flat_only_plain(SO, SF, RF, RO, Mid, Tail)
    ).
flat_only_plain(SO, SF, [_|RF], RO, Cs, Tail) :-
    flat_only_plain(SO, SF, RF, RO, Cs, Tail).

lvar_conflicts(_, [], Tail, Tail) :- !.
lvar_conflicts(SF, [rd(Id, _, Reg, _, WLvar, lvar(L))|RF], Cs, Tail) :- !,
    (   WLvar == L
    ->  lvar_conflicts(SF, RF, Cs, Tail)
    ;   class_conf([], SF, Id, by_lvar(L), Reg, Cs, Mid),
        lvar_conflicts(SF, RF, Mid, Tail)
    ).
lvar_conflicts(SF, [_|RF], Cs, Tail) :-
    lvar_conflicts(SF, RF, Cs, Tail).

rd_lookup([rd(Id, Pos, _, WId, _, _)|_], Id, Pos, WId) :- !.
rd_lookup([_|Rs], Id, Pos, WId) :-
    rd_lookup(Rs, Id, Pos, WId).

class_conf(SO, SF, Id, Kind, Reg, [Conf|Tail], Tail) :-
    surface_at(SO, SF, Id, Surface),
    (   register_bank_index(Reg, x, _)
    ->  Conf = x(Kind, Reg, Id, Surface)
    ;   register_bank_index(Reg, Bank, _),
        (Bank == a ; Bank == y)
    ->  Conf = ay(Surface, Reg)
    ;   throw(error(wam_circuit_unsupported(Surface, Reg),
                    context(wam_circuit_target:flatten_wam_items/2,
                            'register read has no A/X/Y bank')))
    ).

surface_at(SO, SF, Id, Surface) :-
    (   find_core(SF, Id, Body)
    ->  true
    ;   find_core(SO, Id, Body)
    ), !,
    surface_instr(Body, Surface).

find_core([Item|_], Id, Body) :-
    item_id(Item, Id), !,
    item_core(Item, Body).
find_core([_|Items], Id, Body) :-
    find_core(Items, Id, Body).

surface_instr(lv(unify, variable, R, _), unify_variable(R)) :- !.
surface_instr(lv(unify, value, R, _), unify_value(R)) :- !.
surface_instr(lv(set, variable, R, _), set_variable(R)) :- !.
surface_instr(lv(set, value, R, _), set_value(R)) :- !.
surface_instr(Instr, Instr).

rename_conflict(Orig, Flat, Kind, Reg, ReadId, Surface, FlatOut) :-
    segment_containing(Flat, ReadId, Seg),
    seg_intervals(Seg, Ivs),
    lifetime_ids(Kind, Orig, Flat, Reg, Ids),
    (   lifetime_span(Seg, Ids, Lo, Hi)
    ->  true
    ;   throw(error(wam_circuit_unsupported(Surface, Reg),
                    context(wam_circuit_target:flatten_wam_items/2,
                            'reaching conflict has no lifetime to rename')))
    ),
    (   lowest_x(Ivs, Lo, Hi, Reg, New)
    ->  rename_lifetime(Flat, Ids, Reg, New, FlatOut)
    ;   x_bank_limit(Limit),
        throw(error(wam_circuit_unsupported(bank_limit(Surface, Reg, Limit), Reg),
                    context(wam_circuit_target:flatten_wam_items/2,
                            'no free X register in the bank')))
    ).

segment_containing([], _, _) :- !, fail.
segment_containing(Items, Id, Seg) :-
    take_piece(Items, Piece, Rest), !,
    (   Piece = segment(Cand),
        seg_has_id(Cand, Id)
    ->  Seg = Cand
    ;   segment_containing(Rest, Id, Seg)
    ).

seg_has_id([Item|_], Id) :-
    item_id(Item, Id), !.
seg_has_id([_|Items], Id) :-
    seg_has_id(Items, Id).

lifetime_ids(by_lvar(L), _Orig, Flat, _Reg, Ids) :- !,
    findall(Id,
            ( member(Item, Flat),
              item_id(Item, Id),
              item_core(Item, Body),
              body_lvar(Body, L)
            ),
            Ids).
lifetime_ids(by_id(WOrig, WFlat), Orig, _Flat, Reg, Ids) :-
    (   WOrig \== none, WOrig \== unproven
    ->  WriteId = WOrig
    ;   WFlat \== none, WFlat \== unproven
    ->  WriteId = WFlat
    ;   WriteId = none
    ),
    (   WriteId == none
    ->  Ids = []
    ;   orig_read_ids(Orig, WriteId, Reg, ReadIds),
        Ids = [WriteId|ReadIds]
    ).

body_lvar(lv(_, _, _, L0), L) :- L0 == L.

orig_read_ids(Orig, WriteId, Reg, Ids) :-
    all_reads(Orig, Reads),
    findall(Id,
            ( member(rd(Id, _, R, W, _, _), Reads),
              W == WriteId,
              same_reg_text(R, Reg)
            ),
            Ids).

all_reads(Items, Reads) :-
    all_reads_(Items, Reads, []).

all_reads_([], Tail, Tail) :- !.
all_reads_(Items, Reads, Tail) :-
    take_piece(Items, Piece, Rest), !,
    (   Piece = segment(Seg)
    ->  seg_reads(Seg, SegReads),
        append(SegReads, Mid, Reads)
    ;   Mid = Reads
    ),
    all_reads_(Rest, Mid, Tail).

lifetime_span(Seg, Ids, Lo, Hi) :-
    findall(P,
            ( nth1(P, Seg, Item),
              item_id(Item, Id),
              memberchk_id(Id, Ids)
            ),
            Ps),
    Ps \== [],
    min_list(Ps, Lo),
    max_list(Ps, Hi).

memberchk_id(Id, [Id|_]) :- !.
memberchk_id(Id, [_|Ids]) :-
    memberchk_id(Id, Ids).

x_bank_limit(Limit) :-
    cir_reg_x_base(XBase),
    cir_reg_y_base(YBase),
    Limit is YBase - XBase.

lowest_x(Ivs, Lo, Hi, Old, New) :-
    x_bank_limit(Limit),
    between(1, Limit, N),
    fresh_x_reg(N, Cand),
    \+ same_reg_text(Cand, Old),
    \+ iv_hit(Ivs, Cand, Lo, Hi),
    !,
    New = Cand.

iv_hit([iv(R, _, Lo2, Hi2)|_], Reg, Lo, Hi) :-
    same_reg_text(R, Reg),
    Lo =< Hi2,
    Lo2 =< Hi, !.
iv_hit([_|Ivs], Reg, Lo, Hi) :-
    iv_hit(Ivs, Reg, Lo, Hi).

seg_intervals(Seg, Ivs) :-
    seg_intervals(Seg, 1, [], [], Ivs).

seg_intervals([], _, _, Acc, Acc).
seg_intervals([Item|Rest], P, Map, Acc0, Ivs) :-
    item_core(Item, Body),
    item_id(Item, Id),
    operand_slots(Body, Slots),
    extend_reads(Slots, P, Map, Acc0, Acc1),
    write_ivs(Slots, Id, P, Body, Map, Acc1, Map1, Acc2),
    after_control_writes(Body, Id, Map1, Map2),
    P1 is P + 1,
    seg_intervals(Rest, P1, Map2, Acc2, Ivs).

extend_reads([], _, _, Acc, Acc).
extend_reads([op(_, read, Reg)|Slots], P, Map, Acc0, Acc) :- !,
    (   reach_get(Map, Reg, write(WId, _))
    ->  bump_iv(Acc0, Reg, WId, P, Acc1)
    ;   Acc1 = Acc0
    ),
    extend_reads(Slots, P, Map, Acc1, Acc).
extend_reads([_|Slots], P, Map, Acc0, Acc) :-
    extend_reads(Slots, P, Map, Acc0, Acc).

write_ivs([], _, _, _, Map, Acc, Map, Acc).
write_ivs([op(_, write, Reg)|Slots], Id, P, Body, Map0, Acc0, Map, Acc) :- !,
    write_lvar(Body, LVar),
    reach_put(Map0, Reg, write(Id, LVar), Map1),
    write_ivs(Slots, Id, P, Body, Map1, [iv(Reg, Id, P, P)|Acc0], Map, Acc).
write_ivs([_|Slots], Id, P, Body, Map0, Acc0, Map, Acc) :-
    write_ivs(Slots, Id, P, Body, Map0, Acc0, Map, Acc).

bump_iv([iv(R, W, Lo, Hi)|Rest], Reg, WId, P, [iv(R, W, Lo, Hi2)|Rest]) :-
    W == WId,
    same_reg_text(R, Reg), !,
    Hi2 is max(Hi, P).
bump_iv([Iv|Rest], Reg, WId, P, [Iv|Out]) :-
    bump_iv(Rest, Reg, WId, P, Out).
bump_iv([], _, _, _, []).

rename_lifetime([], _, _, _, []).
rename_lifetime([Item|Items], Ids, Old, New, [Out|Outs]) :-
    item_id(Item, Id),
    (   memberchk_id(Id, Ids)
    ->  item_core(Item, Body),
        rename_reg_slots(Body, Old, New, Body2),
        rewrap_core(Item, Body2, Out)
    ;   Out = Item
    ),
    rename_lifetime(Items, Ids, Old, New, Outs).

rename_reg_slots(Body, Old, New, Body2) :-
    operand_slots(Body, Slots),
    foldl(rename_one_slot(Old, New), Slots, Body, Body2).

rename_one_slot(Old, New, op(Pos, _, Reg), Body0, Body) :-
    (   same_reg_text(Reg, Old)
    ->  set_operand(Body0, Pos, New, Body)
    ;   Body = Body0
    ).

%% operand_slots(+Instr, -Slots) is det.
%  Explicit register operands, in instr_effects/2 order. Implicit
%  effects (call arguments, the X/A clobber, frame depth) are applied
%  by the reaching walk and the frame check, not here.
operand_slots(Instr, Slots) :-
    instr_effects(Instr, Effects), !,
    effects_to_slots(Effects, Slots).
operand_slots(Instr, _) :-
    throw(error(wam_circuit_unsupported(no_def_use(Instr), Instr),
                context(wam_circuit_target:instr_effects/2,
                        'supported instruction has no def/use entry'))).

%% instr_effects(+Instr, -Effects) is det.
%  One def/use table for every supported instruction. Effects are
%  applied in order: register reads, then register writes, then
%  clobber_xa. frame(Delta) is the environment-depth change (allocate
%  +1, deallocate -1); a Y operand is legal only while that depth is
%  positive. put_structure/put_list into an X or Y register read the
%  old cell (bind-through) and write the new structure. Into an A
%  register they only write. call(P/N) and execute(P/N) read A1..AN,
%  N taken from that P/N, and then clobber every X and A register.
%  call's second operand is checked against N and is not the read count.
instr_effects(proceed, []).
instr_effects(allocate, [frame(1)]).
instr_effects(deallocate, [frame(-1)]).
instr_effects(label(_), []).
instr_effects(get_constant(_, R), [read(1, R)]).
instr_effects(put_constant(_, R), [write(1, R)]).
instr_effects(get_variable(X, A), [read(2, A), write(1, X)]).
instr_effects(get_value(X, A), [read(1, X), read(2, A)]).
instr_effects(put_variable(X, A), [write(1, X), write(2, A)]).
instr_effects(put_value(X, A), [read(1, X), write(2, A)]).
instr_effects(put_unsafe_value(X, A), [read(1, X), write(2, A)]).
instr_effects(unify_variable(R), [write(1, R)]).
instr_effects(unify_value(R), [read(1, R)]).
instr_effects(unify_constant(_), []).
instr_effects(set_variable(R), [write(1, R)]).
instr_effects(set_value(R), [read(1, R)]).
instr_effects(set_constant(_), []).
instr_effects(get_structure(_, R), [read(1, R)]).
instr_effects(get_list(R), [read(1, R)]).
instr_effects(put_structure(_, R), Effects) :-
    put_slot_effects(R, Effects).
instr_effects(put_list(R), Effects) :-
    put_slot_effects(R, Effects).
instr_effects(call(Tok, ArityTok), [read_call_args(N), clobber_xa]) :-
    call_effect_arity(call(Tok, ArityTok), N).
instr_effects(call(Tok), [read_call_args(N), clobber_xa]) :-
    call_effect_arity(call(Tok), N).
instr_effects(execute(Tok), [read_call_args(N), clobber_xa]) :-
    call_effect_arity(execute(Tok), N).
instr_effects(lv(_, variable, R, _), [write(1, R)]).
instr_effects(lv(_, value, R, _), [read(1, R)]).

%% X and Y: bind-through reads the old cell, then the register is written.
%% A: the previous argument cell is not read.
put_slot_effects(R, [read(1, R), write(1, R)]) :-
    register_bank_index(R, Bank, _),
    (Bank == x ; Bank == y), !.
put_slot_effects(R, [write(1, R)]).

%% N is the arity in the P/N operand. That is how many argument
%% registers the call reads. call/2's second operand must be the same
%% count; the read check does not follow it when the two differ.
call_effect_arity(call(Tok, ArityTok), N) :-
    pred_token(Tok, _/N),
    (   effect_arity_token(ArityTok, M)
    ->  (   M =:= N
        ->  true
        ;   call_arity_mismatch(call(Tok, ArityTok), N, M)
        )
    ;   call_arity_mismatch(call(Tok, ArityTok), N, ArityTok)
    ), !.
call_effect_arity(call(Tok), N) :-
    pred_token(Tok, _/N), !.
call_effect_arity(execute(Tok), N) :-
    pred_token(Tok, _/N), !.

call_arity_mismatch(Call, Declared, Operand) :-
    throw(error(wam_circuit_unsupported(Call, arity(Declared, Operand)),
                context(wam_circuit_target:call_effect_arity/2,
                        'call arity operand differs from the callee'))).

effect_arity_token(N, N) :-
    integer(N), N >= 0, !.
effect_arity_token(Tok, N) :-
    (   string(Tok) -> number_string(N, Tok)
    ;   atom(Tok), atom_number(Tok, N)
    ),
    integer(N), N >= 0, !.

effects_to_slots([], []).
effects_to_slots([read(Pos, R)|Es], [op(Pos, read, R)|Ss]) :- !,
    effects_to_slots(Es, Ss).
effects_to_slots([write(Pos, R)|Es], [op(Pos, write, R)|Ss]) :- !,
    effects_to_slots(Es, Ss).
effects_to_slots([read_call_args(N)|Es], Slots) :- !,
    call_arg_ops(1, N, ArgOps),
    effects_to_slots(Es, Rest),
    append(ArgOps, Rest, Slots).
effects_to_slots([_|Es], Ss) :-
    effects_to_slots(Es, Ss).

call_arg_ops(I, N, []) :- I > N, !.
call_arg_ops(I, N, [op(I, read, Reg)|Rest]) :-
    format(string(Reg), 'A~d', [I]),
    I1 is I + 1,
    call_arg_ops(I1, N, Rest).

set_operand(lv(K, F, _, L), 1, New, lv(K, F, New, L)) :- !.
set_operand(unify_variable(_), 1, New, unify_variable(New)) :- !.
set_operand(unify_value(_), 1, New, unify_value(New)) :- !.
set_operand(set_variable(_), 1, New, set_variable(New)) :- !.
set_operand(set_value(_), 1, New, set_value(New)) :- !.
set_operand(get_constant(C, _), 1, New, get_constant(C, New)) :- !.
set_operand(put_constant(C, _), 1, New, put_constant(C, New)) :- !.
set_operand(get_structure(F, _), 1, New, get_structure(F, New)) :- !.
set_operand(put_structure(F, _), 1, New, put_structure(F, New)) :- !.
set_operand(get_list(_), 1, New, get_list(New)) :- !.
set_operand(put_list(_), 1, New, put_list(New)) :- !.
set_operand(get_variable(_, A), 1, New, get_variable(New, A)) :- !.
set_operand(get_variable(X, _), 2, New, get_variable(X, New)) :- !.
set_operand(get_value(_, A), 1, New, get_value(New, A)) :- !.
set_operand(get_value(X, _), 2, New, get_value(X, New)) :- !.
set_operand(put_variable(_, A), 1, New, put_variable(New, A)) :- !.
set_operand(put_variable(X, _), 2, New, put_variable(X, New)) :- !.
set_operand(put_value(_, A), 1, New, put_value(New, A)) :- !.
set_operand(put_value(X, _), 2, New, put_value(X, New)) :- !.
set_operand(put_unsafe_value(_, A), 1, New, put_unsafe_value(New, A)) :- !.
set_operand(put_unsafe_value(X, _), 2, New, put_unsafe_value(X, New)) :- !.
set_operand(Instr, Pos, _, _) :-
    throw(error(wam_circuit_unsupported(set_operand(Instr, Pos), Instr),
                context(wam_circuit_target:flatten_wam_items/2,
                        'no operand slot'))).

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
%%                -Op, -A1, -A2, -Consts, -Functors, -MaxImm)
%  Encode each predicate chunk in discovery order; call/execute targets
%  are resolved from that chunk's module.
encode_program(PredItems, RegSize, MaxX, MaxY, Entries,
               Ops, A1s, A2s, Consts, Functors, MaxImm) :-
    encode_program_chunks(PredItems, RegSize, MaxX, MaxY, Entries,
                          [], [], [], [], [],
                          Ops, A1s, A2s, Consts, Functors),
    flatten_imms(Ops, A1s, A2s, Imms),
    (   Imms == [] -> MaxImm = 0 ; max_list(Imms, MaxImm) ).

encode_program_chunks([], _, _, _, _, Op, A1, A2, C, F, Op, A1, A2, C, F).
encode_program_chunks([Key-Items|Rest], R, MX, MY, E,
                      Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :-
    maplist(guard_item_banks(MY), Items),
    key_module(Key, CallerMod),
    encode_items(Items, CallerMod, R, MX, MY, E,
                 [], [], [], C0, F0, OpChunk, A1Chunk, A2Chunk, C1, F1),
    append(Op0, OpChunk, Op1),
    append(A10, A1Chunk, A11),
    append(A20, A2Chunk, A21),
    encode_program_chunks(Rest, R, MX, MY, E,
                          Op1, A11, A21, C1, F1, Op, A1, A2, C, F).

flatten_imms(Ops, A1s, A2s, Imms) :-
    append(Ops, A1s, T0),
    append(T0, A2s, Imms).

%% encode_items(+Items, +CallerMod, +RegSize, +MaxX, +MaxY, +Entries, ...)
%  Threads Consts (C) and Functors (F). List-functor get/put_structure
%  are rewritten to get/put_list.
encode_items([], _CallerMod, _, _, _, _, Op, A1, A2, C, F, OpR, A1R, A2R, C, F) :-
    reverse(Op, OpR), reverse(A1, A1R), reverse(A2, A2R).
encode_items([label(_)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    encode_items(Rest, CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F).
encode_items([proceed|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    cir_op_proceed(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [0|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([allocate|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    cir_op_allocate(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [0|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([deallocate|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    cir_op_deallocate(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [0|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([call(Tok, ArityTok)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    pred_token(Tok, PA),
    resolve_callee_key(CM, PA, Key),
    entry_addr(E, Key, Addr),
    (   atom_number(ArityTok, N) -> true
    ;   ( string(ArityTok), number_string(N, ArityTok) ) -> true
    ;   N = 0
    ),
    cir_op_call(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Addr|A10], [N|A20], C0, F0, Op, A1, A2, C, F).
encode_items([execute(Tok)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    pred_token(Tok, PA),
    resolve_callee_key(CM, PA, Key),
    entry_addr(E, Key, Addr),
    cir_op_execute(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Addr|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([get_constant(CText, Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(Reg, Ai),
    check_reg_enc(Ai, R, MX, MY),
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C1),
    cir_op_get_constant(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Id|A10], [Ai|A20], C1, F0, Op, A1, A2, C, F).
encode_items([get_variable(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_get_variable(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, F0, Op, A1, A2, C, F).
encode_items([get_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_get_value(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, F0, Op, A1, A2, C, F).
encode_items([put_variable(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_put_variable(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, F0, Op, A1, A2, C, F).
encode_items([put_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Xn),
    register_enc(AText, Ai),
    check_reg_enc(Xn, R, MX, MY),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_put_value(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Xn|A10], [Ai|A20], C0, F0, Op, A1, A2, C, F).
encode_items([put_unsafe_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    encode_items([put_value(XText, AText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F).
encode_items([put_constant(CText, Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(Reg, Ai),
    check_reg_enc(Ai, R, MX, MY),
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C1),
    cir_op_put_constant(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Id|A10], [Ai|A20], C1, F0, Op, A1, A2, C, F).
encode_items([unify_value(XText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Vn),
    check_reg_enc(Vn, R, MX, MY),
    cir_op_unify_value(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Vn|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([get_structure(FText, Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    (   functor_term(FText, Name/Arity),
        is_list_functor(Name, Arity)
    ->  encode_items([get_list(Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F)
    ;   register_enc(Reg, Ai),
        check_reg_enc(Ai, R, MX, MY),
        functor_term(FText, FA),
        intern_functor(FA, F0, Fid, F1),
        cir_op_get_structure(O),
        encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Fid|A10], [Ai|A20], C0, F1, Op, A1, A2, C, F)
    ).
encode_items([put_structure(FText, Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    (   functor_term(FText, Name/Arity),
        is_list_functor(Name, Arity)
    ->  encode_items([put_list(Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F)
    ;   register_enc(Reg, Ai),
        check_reg_enc(Ai, R, MX, MY),
        functor_term(FText, FA),
        intern_functor(FA, F0, Fid, F1),
        cir_op_put_structure(O),
        encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Fid|A10], [Ai|A20], C0, F1, Op, A1, A2, C, F)
    ).
encode_items([get_list(Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(Reg, Ai),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_get_list(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Ai|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([put_list(Reg)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(Reg, Ai),
    check_reg_enc(Ai, R, MX, MY),
    cir_op_put_list(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Ai|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([unify_variable(XText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Vn),
    check_reg_enc(Vn, R, MX, MY),
    cir_op_unify_variable(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Vn|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([unify_constant(CText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C1),
    cir_op_unify_constant(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Id|A10], [0|A20], C1, F0, Op, A1, A2, C, F).
encode_items([set_variable(XText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Vn),
    check_reg_enc(Vn, R, MX, MY),
    cir_op_set_variable(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Vn|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([set_value(XText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    register_enc(XText, Vn),
    check_reg_enc(Vn, R, MX, MY),
    cir_op_set_value(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Vn|A10], [0|A20], C0, F0, Op, A1, A2, C, F).
encode_items([set_constant(CText)|Rest], CM, R, MX, MY, E, Op0, A10, A20, C0, F0, Op, A1, A2, C, F) :- !,
    constant_term(CText, Const),
    intern_constant(Const, C0, Id, C1),
    cir_op_set_constant(O),
    encode_items(Rest, CM, R, MX, MY, E, [O|Op0], [Id|A10], [0|A20], C1, F0, Op, A1, A2, C, F).
encode_items([Item|_], _, _, _, _, _, _, _, _, _, _, _, _, _, _, _) :-
    throw_unsupported(Item, unknown).

%% functor_term(+Text, -Name/Arity) is det.
%  Accepts Name/Arity terms, or WAM text like "f/1" / '[|]'/2.
functor_term(Name/Arity, Name/Arity) :-
    atom(Name), integer(Arity), Arity >= 0, !.
functor_term(Text, Name/Arity) :-
    (   string(Text) -> atom_string(A, Text)
    ;   atom(Text) -> A = Text
    ),
    atomic_list_concat(Parts, '/', A),
    Parts = [NamePart, ArityPart],
    atom_number(ArityPart, Arity),
    integer(Arity), Arity >= 0,
    Name = NamePart.

%% is_list_functor(+Name, +Arity) is semidet.
%  Modern SWI list constructor only. Literal '.'/2 is a normal structure.
is_list_functor('[|]', 2).

%% intern_functor(+Name/Arity, +Table0, -Id, -Table) is det.
%  Ids start at 1 (slot 0 unused in functor_arity).
intern_functor(FA, Table0, Id, Table0) :-
    member(F-Id, Table0),
    F == FA, !.
intern_functor(FA, Table0, Id, Table) :-
    length(Table0, N),
    Id is N + 1,
    append(Table0, [FA-Id], Table).

entry_addr(Entries, PA, Addr) :-
    (   memberchk(PA-Addr, Entries)
    ->  true
    ;   throw_unsupported(unresolved_entry(PA), PA)
    ).

%% require_y_frame(+Items) is det.
%  Depth starts at 0. instr_effects/2 says allocate opens a frame and
%  deallocate closes one. Every Y read or write must sit at depth > 0.
require_y_frame(Items) :-
    require_y_frame(Items, 0).

require_y_frame([], _) :- !.
require_y_frame([Item|Rest], Depth) :-
    instr_effects(Item, Effects),
    (   Depth =< 0,
        effect_y_reg(Effects, Reg)
    ->  throw(error(wam_circuit_unsupported(Item, Reg),
                    context(wam_circuit_target:require_y_frame/2,
                            'Y register used with no live frame')))
    ;   true
    ),
    frame_delta(Effects, Depth, Depth1),
    require_y_frame(Rest, Depth1).

frame_delta(Effects, Depth0, Depth) :-
    (   memberchk(frame(Delta), Effects)
    ->  Depth is Depth0 + Delta
    ;   Depth = Depth0
    ).

effect_y_reg(Effects, Reg) :-
    member(Effect, Effects),
    (   Effect = read(_, Reg)
    ;   Effect = write(_, Reg)
    ),
    register_bank_index(Reg, y, _),
    !.

%% guard_item_banks(+MaxY, +Item) is det.
%  Source bank, before encoding. A1..A128 are indexes 0..127. X1..X128
%  encode as 128..255. A Y index must be < MaxY. Crossing a limit is a
%  compile-time error; encode would otherwise alias A129 to X1 and X129 to Y1.
guard_item_banks(MaxY, Item) :-
    forall(item_register(Item, Reg), guard_operand(Item, Reg, MaxY)).

guard_operand(Item, Reg, MaxY) :-
    (   register_bank_index(Reg, Bank, Index)
    ->  bank_limit(Bank, MaxY, Limit),
        (   Index >= Limit
        ->  throw(error(wam_circuit_unsupported(bank_limit(Item, Reg, Limit), Reg),
                        context(wam_circuit_target:compile_wam_items_to_circuit/4,
                                'register operand exceeds its bank')))
        ;   true
        )
    ;   true
    ).

bank_limit(a, _, Limit) :-
    cir_reg_x_base(Limit).
bank_limit(x, _, Limit) :-
    x_bank_limit(Limit).
bank_limit(y, MaxY, MaxY).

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
%  Answer is a copy of Args with variables bound to the values the
%  circuit bound them to (atoms, compounds, lists). Query variables that
%  alias the same unbound heap cell are read back as the same Prolog
%  variable (X == Y). Compound and list arguments are built on the heap.
%  Cyclic results yield incomplete (never an infinite loop).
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
    circuit_functors(Circuit, Functors0),
    load_args(Answer0, 0, 0, [], Circuit.constants, Consts0, Functors0, Functors,
              Circuit.config.heap_size, S1, S2, Cells),
    K = Circuit.config.deref_k,
    S2k = S2.put(deref_k, K),
    (   Circuit.mode == step
    ->  install_code(Circuit, Functors, S2k, S3),
        MaxSteps = Circuit.max_steps,
        (   get_dict(compiled_ops, Circuit, Compiled)
        ->  true
        ;   cir_compile_ops(Decls, Circuit.ops, Compiled)
        ),
        cir_run_steps_ops(Decls, Compiled, S3, MaxSteps, S4),
        cir_get_status(S4, Status0)
    ;   cir_eval(Decls, Circuit.ops, S2k, S4),
        cir_get_status(S4, Status0)
    ),
    (   Status0 == ok
    ->  (   read_back(Answer0, Cells, Consts0, Functors, S4, Answer)
        ->  Status = ok
        ;   Status = incomplete,
            Answer = Answer0
        )
    ;   Status = Status0,
        Answer = Answer0
    ).

circuit_functors(Circuit, Functors) :-
    (   get_dict(functors, Circuit, Functors0)
    ->  Functors = Functors0
    ;   Functors = []
    ).

install_code(Circuit, Functors, S0, S) :-
    cir_set_table(S0, code_op, Circuit.code_op, S1),
    cir_set_table(S1, code_a1, Circuit.code_a1, S2),
    cir_set_table(S2, code_a2, Circuit.code_a2, S3),
    % Always rebuild functor_arity from the post-load Functors table so
    % query-only functors (e.g. same/2 unifying f/2 args) get non-zero
    % arity slots. Stale Circuit.functor_arity is all-zero when the
    % compiled code itself mentions no structures.
    (   cir_decl_table(Circuit.decls, functor_arity, MaxF, _)
    ->  build_functor_arity_table(Functors, MaxF, FA),
        cir_set_table(S3, functor_arity, FA, S3b)
    ;   S3b = S3
    ),
    cir_set_wire(S3b, p, 0, S4),
    cir_set_wire(S4, done, 0, S5),
    CodeLen = Circuit.code_len,
    MaxEnv = Circuit.config.max_env,
    cir_set_wire(S5, cp, CodeLen, S6),
    cir_set_wire(S6, e, MaxEnv, S7),
    cir_set_wire(S7, env_top, 0, S).

%% load_args(+Args, +Reg, +HeapTop, +VarMap, +Consts0, -Consts,
%%           +Functors0, -Functors, +HeapCap, +S0, -S, -Cells)
%  Register i points to the heap cell for argument i. Shared variables
%  share one cell. Compounds and lists are allocated on the heap.
load_args([], _, _, _, Consts, Consts, Functors, Functors, _, S, S, []).
load_args([A|As], Reg, HT0, Map0, Consts0, Consts, Functors0, Functors,
          Cap, S0, S, [Addr|Cells]) :-
    load_term(A, HT0, Map0, Consts0, Functors0, Cap, S0,
              Addr, HT1, Map1, Consts1, Functors1, S1),
    set_reg_addr(S1, Reg, Addr, S2),
    Reg1 is Reg + 1,
    load_args(As, Reg1, HT1, Map1, Consts1, Consts, Functors1, Functors,
              Cap, S2, S, Cells).

%% load_term(+Term, +HT0, +Map0, +Consts0, +Functors0, +Cap, +S0,
%%           -Addr, -HT, -Map, -Consts, -Functors, -S)
%  Allocates a new root cell at HT0 and returns its address. List layout
%  is LIS at L, head cell at L+1, tail cell at L+2; nested payloads grow
%  from L+3 via store_term_cell/13.
load_term(A, HT0, Map0, Consts0, Functors0, _Cap, S0,
          Addr, HT0, Map0, Consts0, Functors0, S0) :-
    var(A),
    member(V-Addr0, Map0),
    V == A, !,
    Addr = Addr0.
load_term(A, HT0, Map0, Consts0, Functors0, Cap, S0,
          Addr, HT, Map, Consts, Functors, S) :-
    require_heap(HT0, 1, Cap),
    Addr = HT0,
    HT1 is HT0 + 1,
    cir_set_wire(S0, heap_top, HT1, S1),
    store_term_cell(A, Addr, HT1, Map0, Consts0, Functors0, Cap, S1,
                    HT, Map, Consts, Functors, S).

%% store_term_cell(+Term, +CellAddr, +HT0, ...)
%  Write Term into the existing heap cell CellAddr. New payload cells are
%  allocated at/after HT0. Shared vars reuse Map entries (REF to prior addr).
store_term_cell(A, CellAddr, HT0, Map0, Consts0, Functors0, _Cap, S0,
                HT0, Map0, Consts0, Functors0, S) :-
    var(A),
    member(V-Addr0, Map0),
    V == A, !,
    cir_tag_ref(REF),
    set_cell(S0, CellAddr, REF, Addr0, S).
store_term_cell(A, CellAddr, HT0, Map0, Consts0, Functors0, _Cap, S0,
                HT0, Map, Consts0, Functors0, S) :-
    var(A), !,
    cir_tag_ref(REF),
    set_cell(S0, CellAddr, REF, CellAddr, S),
    Map = [A-CellAddr|Map0].
store_term_cell(A, CellAddr, HT0, Map0, Consts0, Functors0, _Cap, S0,
                HT0, Map0, Consts, Functors0, S) :-
    atomic(A), !,
    cir_tag_con(CON),
    intern_constant(A, Consts0, Val, Consts),
    set_cell(S0, CellAddr, CON, Val, S).
store_term_cell(A, CellAddr, HT0, Map0, Consts0, Functors0, Cap, S0,
                HT, Map, Consts, Functors, S) :-
    is_list_pair(A, Head, Tail), !,
    require_heap(HT0, 2, Cap),
    HeadAddr = HT0,
    TailAddr is HT0 + 1,
    HT1 is HT0 + 2,
    cir_tag_lis(LIS),
    set_cell(S0, CellAddr, LIS, HeadAddr, S1),
    cir_set_wire(S1, heap_top, HT1, S2),
    store_term_cell(Head, HeadAddr, HT1, Map0, Consts0, Functors0, Cap, S2,
                    HT2, Map1, Consts1, Functors1, S3),
    store_term_cell(Tail, TailAddr, HT2, Map1, Consts1, Functors1, Cap, S3,
                    HT, Map, Consts, Functors, S4),
    cir_set_wire(S4, heap_top, HT, S).
store_term_cell(A, CellAddr, HT0, Map0, Consts0, Functors0, Cap, S0,
                HT, Map, Consts, Functors, S) :-
    compound(A), !,
    functor(A, Name, Arity),
    require_heap(HT0, 1 + Arity, Cap),
    FunAddr = HT0,
    cir_tag_str(STR),
    cir_tag_fun(FUN),
    intern_functor(Name/Arity, Functors0, Fid, Functors1),
    set_cell(S0, CellAddr, STR, FunAddr, S1),
    set_cell(S1, FunAddr, FUN, Fid, S2),
    HT1 is HT0 + 1 + Arity,
    cir_set_wire(S2, heap_top, HT1, S3),
    store_compound_args(1, Arity, A, FunAddr, HT1, Map0, Consts0, Functors1, Cap, S3,
                        HT, Map, Consts, Functors, S).
store_term_cell(A, _, _, _, _, _, _, _, _, _, _, _, _) :-
    domain_error(supported_query_argument, A).

%% is_list_pair(+Term, -H, -T) is semidet.
%  Prolog lists (`[H|T]` / `'[|]'(H,T)`) only — not literal '.'/2.
is_list_pair(Term, H, T) :-
    \+ var(Term),
    (   Term = [H|T]
    ->  true
    ;   compound(Term),
        functor(Term, '[|]', 2),
        arg(1, Term, H),
        arg(2, Term, T)
    ).

store_compound_args(I, Arity, _, _, HT, Map, Consts, Functors, _, S,
                    HT, Map, Consts, Functors, S) :-
    I > Arity, !.
store_compound_args(I, Arity, Term, FunAddr, HT0, Map0, Consts0, Functors0, Cap, S0,
                    HT, Map, Consts, Functors, S) :-
    ArgAddr is FunAddr + I,
    arg(I, Term, Arg),
    store_term_cell(Arg, ArgAddr, HT0, Map0, Consts0, Functors0, Cap, S0,
                    HT1, Map1, Consts1, Functors1, S1),
    I1 is I + 1,
    store_compound_args(I1, Arity, Term, FunAddr, HT1, Map1, Consts1, Functors1, Cap, S1,
                        HT, Map, Consts, Functors, S).

require_heap(HT, Need, Cap) :-
    HT + Need =< Cap, !.
require_heap(HT, Need, Cap) :-
    domain_error(heap_size_at_least(HT + Need), Cap).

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

%% Read back each argument by dereferencing its heap cell.
%% Always reconstruct from the heap so bindings made by general unify
%% (including nested vars inside compound/list args) appear in Answer.
%% Unbound cells that alias share one Prolog variable (Addr -> Var map).
%% Cycles fail (caller → incomplete).
read_back(Args, Cells, Consts, Functors, S, Answer) :-
    read_back_(Args, Cells, Consts, Functors, S, [], Answer).

read_back_([], [], _, _, _, _, []).
read_back_([_A|As], [Cell|Cells], Consts, Functors, S, Map0, [B|Bs]) :-
    read_heap_term(S, Cell, Consts, Functors, [], Map0, Map1, B),
    read_back_(As, Cells, Consts, Functors, S, Map1, Bs).

%% read_heap_term(+S, +Addr, +Consts, +Functors, +Seen, +Map0, -Map, -Term)
%  Fails on cyclic heap structure (Seen contains Addr).
read_heap_term(S, Addr0, Consts, Functors, Seen0, Map0, Map, Term) :-
    deref_cell(S, Addr0, Addr, Tag, Val),
    (   memberchk(Addr, Seen0)
    ->  fail
    ;   cir_tag_ref(Tag), Val =:= Addr
    ->  (   member(Addr-Existing, Map0)
        ->  Term = Existing, Map = Map0
        ;   Map = [Addr-Term|Map0]
        )
    ;   cir_tag_con(Tag)
    ->  member(Term0-Val, Consts), !,
        Term = Term0, Map = Map0
    ;   cir_tag_str(Tag)
    ->  FunAddr = Val,
        Seen1 = [Addr|Seen0],
        cir_get_table(S, heap_tag, Ts),
        cir_get_table(S, heap_val, Vs),
        nth0(FunAddr, Ts, FunTag),
        nth0(FunAddr, Vs, Fid),
        cir_tag_fun(FunTag),
        member(Name/Arity-Fid, Functors), !,
        functor(Term, Name, Arity),
        read_structure_args(1, Arity, FunAddr, S, Consts, Functors, Seen1,
                            Map0, Map, Term)
    ;   cir_tag_lis(Tag)
    ->  HeadAddr = Val,
        Seen1 = [Addr|Seen0],
        read_heap_term(S, HeadAddr, Consts, Functors, Seen1, Map0, Map1, H),
        TailAddr is HeadAddr + 1,
        read_heap_term(S, TailAddr, Consts, Functors, Seen1, Map1, Map, T),
        Term = [H|T]
    ;   fail
    ).

read_structure_args(I, Arity, _, _, _, _, _, Map, Map, _) :-
    I > Arity, !.
read_structure_args(I, Arity, FunAddr, S, Consts, Functors, Seen, Map0, Map, Term) :-
    ArgAddr is FunAddr + I,
    read_heap_term(S, ArgAddr, Consts, Functors, Seen, Map0, Map1, Arg),
    arg(I, Term, Arg),
    I1 is I + 1,
    read_structure_args(I1, Arity, FunAddr, S, Consts, Functors, Seen, Map1, Map, Term).

deref_cell(S, Addr, FinalAddr, Tag, Val) :-
    cir_get_table(S, heap_tag, Ts),
    cir_get_table(S, heap_val, Vs),
    nth0(Addr, Ts, T),
    nth0(Addr, Vs, V),
    (   cir_tag_ref(T), V =\= Addr
    ->  deref_cell(S, V, FinalAddr, Tag, Val)
    ;   FinalAddr = Addr, Tag = T, Val = V
    ).
