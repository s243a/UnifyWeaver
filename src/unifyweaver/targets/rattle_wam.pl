:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% rattle_wam.pl - Rattle target, stage 5 slice W1: the baseline WAM.
%
% Compiles a predicate's call closure with the shared WAM compiler
% (wam_target:compile_predicate_to_wam_items/3), checks every instruction
% against W1's pinned opcode set, resolves registers, constants, functors and
% labels, and emits one Rust dialect (.rs) program: the fixed runtime
% (templates/targets/rattle_wam/machine.rs), the program as a vec!, its atom
% and functor tables, and a driver main. No contract: the answers are checked
% against SWI, not proved. See docs/proposals/RATTLE_STAGE5_WAM_PLAN.md.

:- module(rattle_wam, [
    rattle_wam_program/3,       % +Pred/Arity, +Options, -Code
    rattle_wam_opcodes/1,       % -Opcodes (W1's pinned set, sorted)
    rattle_wam_builtins/1,      % -Builtins (Name/Arity, sorted)
    rattle_wam_closure/2,       % +Pred/Arity, -Preds (the call closure, query first)
    rattle_wam_listing/2        % +Pred/Arity, -Listing ([Pred/Arity-Opcodes], closure order)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(assoc)).
:- use_module(library(option)).
:- use_module(wam_target, [compile_predicate_to_wam_items/3]).

:- prolog_load_context(directory, Dir),
   atom_concat(Dir, '/../../../templates/targets/rattle_wam/machine.rs', F0),
   absolute_file_name(F0, F),
   retractall(rattle_wam_template_file(_)),
   assertz(rattle_wam_template_file(F)).
:- dynamic rattle_wam_template_file/1.

%% rattle_wam_opcodes(-Ops)
%  W1's opcode set, pinned from what the shared compiler emits for the W1
%  fixtures (tests/fixtures/rattle_wam/w1_opcodes.txt lists them per
%  predicate; the tests check that the fixtures use exactly this set).
%  Code generation refuses any other instruction.
rattle_wam_opcodes(Ops) :-
    msort([allocate, builtin_call, call, deallocate, execute,
           get_constant, get_list, get_structure, get_value, get_variable,
           proceed, put_constant, put_list, put_structure, put_value, put_variable,
           retry_me_else, set_constant, set_value, set_variable,
           switch_on_constant, switch_on_constant_a2,
           switch_on_constant_a2_fallthrough, switch_on_constant_fallthrough,
           switch_on_term, switch_on_term_a2,
           trust_me, try_me_else,
           unify_constant, unify_value, unify_variable], Ops).

%% rattle_wam_builtins(-Builtins): the builtin_call targets W1 runs.
rattle_wam_builtins(Bs) :-
    findall(N/A, builtin_code(N, A, _), Bs0),
    msort(Bs0, Bs).

builtin_code(is,      2, 'Builtin::Is').
builtin_code(<,       2, 'Builtin::Lt').
builtin_code(>,       2, 'Builtin::Gt').
builtin_code(=<,      2, 'Builtin::Le').
builtin_code(>=,      2, 'Builtin::Ge').
builtin_code(=:=,     2, 'Builtin::ArEq').
builtin_code(=\=,     2, 'Builtin::ArNe').
builtin_code(=,       2, 'Builtin::Unify').

%% ------------------------------------------------------------------
%% Call closure
%% ------------------------------------------------------------------

%% rattle_wam_closure(+PI, -Preds)
%  Every user predicate reachable by call/execute from PI, PI first, then in
%  the order they are first called. Each must have clauses in user and be
%  neither built in, foreign, nor imported; a module-qualified call is refused
%  (it would otherwise be bound to a same-named user predicate). A dynamic
%  predicate is compiled from its clauses now: a frozen snapshot.
rattle_wam_closure(PI, Preds) :-
    closure_items(PI, PredItems),
    pairs_keys(PredItems, Preds).

closure_items(PI, PredItems) :-
    wam_user_predicate(PI),
    closure_walk([PI], [], [], PredItems0),
    reverse(PredItems0, PredItems).

closure_walk([], _, Acc, Acc).
closure_walk([PI|Queue], Seen, Acc, Out) :-
    (   memberchk(PI, Seen)
    ->  closure_walk(Queue, Seen, Acc, Out)
    ;   source_callees(PI, SourceCallees),
        pred_items(PI, Items),
        findall(Callee, (member(I, Items), item_callee(I, Callee)), Callees0),
        list_to_set(Callees0, Callees),
        (   subtract(Callees, SourceCallees, [])
        ->  true
        ;   subtract(Callees, SourceCallees, Extra),
            refuse(domain_error(rattle_wam_call, PI-Extra),
                   'the WAM code calls a predicate its clauses do not call (a rebound call)')
        ),
        maplist(wam_user_predicate, Callees),
        append(Queue, Callees, Queue1),
        closure_walk(Queue1, [PI|Seen], [PI-Items|Acc], Out)
    ).

%% source_callees(+PI, -Callees)
%  The source preflight, before the shared compiler lowers PI (it strips a
%  module qualifier from a call, so the emitted code alone can't tell a call
%  to other_mod:p/1 from one to user's p/1). Walks the goal positions of every
%  clause body (conjunction, disjunction, if-then-else, soft-cut, negation,
%  user: qualification) and resolves each goal's identity: a W1 builtin, or a
%  user predicate with clauses (collected). Refused: a goal qualified with
%  another module, a variable goal, a goal that resolves to a predicate
%  imported from another module (domain_error(rattle_wam_call, M:N/A)), a
%  system builtin outside W1 (domain_error(rattle_wam_builtin, N/A)) and an
%  undefined predicate (existence_error(rattle_wam_procedure, N/A)). Colon
%  terms used as data (X = a:b) are not goals and are not looked at.
source_callees(Name/Arity, Callees) :-
    functor(Head, Name, Arity),
    findall(Body, clause(user:Head, Body), Bodies),
    foldl(goal_callees, Bodies, [], Callees0),
    reverse(Callees0, Callees1),
    list_to_set(Callees1, Callees).

goal_callees(G, Acc0, Acc) :-
    (   var(G)
    ->  refuse(domain_error(rattle_wam_call, variable_goal), 'a variable goal (a dynamic call) is not in this slice')
    ;   G = M:G1
    ->  (   M == user
        ->  goal_callees(G1, Acc0, Acc)
        ;   ( var(M) -> MT = variable_module ; MT = M ),
            ( callable(G1) -> functor(G1, N1, A1) ; N1 = G1, A1 = 0 ),
            refuse(domain_error(rattle_wam_call, MT:N1/A1), 'a call qualified with another module is not in this slice')
        )
    ;   control_goal(G, Parts)
    ->  foldl(goal_callees, Parts, Acc0, Acc)
    ;   memberchk(G, [true, !])
    ->  Acc = Acc0                  % ! reaches the lowering, which refuses it
    ;   callable(G)
    ->  functor(G, N, A),
        source_goal_identity(N, A, Acc0, Acc)
    ;   refuse(type_error(callable, G), 'a body goal that is not callable')
    ).

control_goal((A, B), [A, B]).
control_goal((A ; B), [A, B]).
control_goal((A -> B), [A, B]).
control_goal((A *-> B), [A, B]).
control_goal(\+ A, [A]).

source_goal_identity(N, A, Acc0, Acc) :-
    functor(H, N, A),
    (   builtin_code(N, A, _)
    ->  (   predicate_property(user:H, built_in)
        ->  Acc = Acc0
        ;   % user redefined it (redefine_system_predicate/1): the shared
            % compiler would still emit the system builtin.
            refuse(domain_error(rattle_wam_builtin, redefined(N/A)),
                   'a W1 builtin redefined in user is not run as the system builtin')
        )
    ;   predicate_property(user:H, built_in)
    ->  refuse(domain_error(rattle_wam_builtin, N/A), 'not a builtin W1 runs')
    ;   predicate_property(user:H, imported_from(M))
    ->  refuse(domain_error(rattle_wam_call, M:N/A),
               'the goal resolves to a predicate of another module')
    ;   predicate_property(user:H, defined),
        \+ predicate_property(user:H, foreign),
        once(clause(user:H, _))
    ->  Acc = [N/A|Acc0]
    ;   refuse(existence_error(rattle_wam_procedure, N/A),
               'no user clauses for this predicate (undefined, foreign, built in or imported)')
    ).

item_callee(call(P, _), PI) :- call_target(P, PI).
item_callee(execute(P), PI) :- call_target(P, PI).

call_target(Text, Name/Arity) :-
    text_to_string(Text, S),
    (   sub_string(S, _, _, _, ":")
    ->  refuse(domain_error(rattle_wam_call, S),
               'a module-qualified call is not in this slice')
    ;   true
    ),
    (   functor_text(S, Name, Arity)
    ->  true
    ;   refuse(domain_error(rattle_wam_call, S), 'not a Name/Arity call target')
    ).

wam_user_predicate(Name/Arity) :-
    (   atom(Name), integer(Arity), Arity >= 0,
        functor(H, Name, Arity),
        \+ predicate_property(user:H, built_in),
        \+ predicate_property(user:H, foreign),
        \+ predicate_property(user:H, imported_from(_)),
        predicate_property(user:H, defined),
        once(clause(user:H, _))
    ->  true
    ;   refuse(existence_error(rattle_wam_procedure, Name/Arity),
               'no user clauses for this predicate (undefined, foreign, built in or imported)')
    ).

pred_items(PI, Items) :-
    (   with_output_to(string(_),
            compile_predicate_to_wam_items(PI, [module(user)], Items))
    ->  true
    ;   refuse(domain_error(rattle_wam_compile, PI), 'the shared WAM compiler gave no code')
    ).

refuse(Formal, Msg) :-
    throw(error(Formal, context(rattle_wam:rattle_wam_program/3, Msg))).

%% rattle_wam_listing(+PI, -Listing)
%  Pred-Opcodes for each predicate of the closure: the sorted set of opcodes
%  the shared compiler emits for it (labels left out). Not checked against
%  the pinned set, so it lists what a refused predicate would need too.
rattle_wam_listing(PI, Listing) :-
    closure_items_unchecked(PI, PredItems),
    findall(P-Ops,
            (   member(P-Items, PredItems),
                findall(Op, (member(I, Items), I \= label(_), functor(I, Op, _)), Ops0),
                sort(Ops0, Ops)
            ),
            Listing).

% As closure_items/2 but without refusing unsupported callees.
closure_items_unchecked(PI, PredItems) :-
    walk_unchecked([PI], [], [], R),
    reverse(R, PredItems).

walk_unchecked([], _, Acc, Acc).
walk_unchecked([PI|Q], Seen, Acc, Out) :-
    (   memberchk(PI, Seen)
    ->  walk_unchecked(Q, Seen, Acc, Out)
    ;   pred_items(PI, Items),
        findall(C, (member(I, Items), catch(item_callee(I, C), _, fail),
                    catch(wam_user_predicate(C), _, fail)), Cs0),
        list_to_set(Cs0, Cs),
        append(Q, Cs, Q1),
        walk_unchecked(Q1, [PI|Seen], [PI-Items|Acc], Out)
    ).

%% ------------------------------------------------------------------
%% Program
%% ------------------------------------------------------------------

%% rattle_wam_program(+PI, +Options, -Code)
%  Options:
%    wam_query(Inputs, Outputs)  Inputs: list of Pos-Kind, Kind i64 or i64_list;
%                                Outputs: list of positions. Every other
%                                position gets a fresh variable. Default: no
%                                inputs, every position an output.
%    rattle_wam_fuel(N)          step fuel, default 100000000 (exit 5 when used up)
%    rattle_wam_heap(N)          heap cell limit, default 16000000 (exit 5)
rattle_wam_program(PI, Options, Code) :-
    (   PI = Name/Arity, atom(Name), integer(Arity), Arity >= 0
    ->  true
    ;   refuse(type_error(predicate_indicator, PI), 'expected Name/Arity')
    ),
    query_modes(Arity, Options, Inputs, Outputs),
    option(rattle_wam_fuel(Fuel), Options, 100000000),
    option(rattle_wam_heap(HeapLimit), Options, 16000000),
    must_be(positive_integer, Fuel),
    must_be(positive_integer, HeapLimit),
    closure_items(PI, PredItems),
    maplist(check_pred_items, PredItems),
    maplist([P-Is, P-As]>>bind_through_items(Is, As), PredItems, PredItemsBT),
    layout(PredItemsBT, Labels, Flat),
    empty_tables(T0),
    translate_all(Flat, PredItems, Labels, T0, T, RustInstrs),
    get_assoc(PI, Labels, Entry),
    reg_counts(Flat, PredItems, NA, NX),
    tables_text(T, AtomsText, FunctorsText),
    atomic_list_concat(RustInstrs, ',\n        ', InstrText),
    length(RustInstrs, NInstr),
    main_text(PI, Inputs, Outputs, Entry, NA, NX, Fuel, HeapLimit, MainText),
    rattle_wam_template_file(TF),
    setup_call_cleanup(open(TF, read, In, [encoding(utf8)]),
                      read_string(In, _, Runtime), close(In)),
    format(string(Code),
"// Generated by UnifyWeaver Rattle Target, baseline WAM (stage 5, W1).
// Rust dialect (.rs). Query: ~q. No contract: answers are checked against SWI.
~s
/// The program: ~d instructions, labels resolved to program counters.
fn program() -> Vec<Instr> {
    vec![
        ~s
    ]
}

/// Atom texts, as SWI's writeq/1 writes them; id 0 is [].
fn atom_texts() -> Vec<&'static str> {
    vec![~s]
}

/// Functors by id: name atom, arity, printed as an operator or special form.
/// Ids 0, 1 and 2 are +/2, -/2 and */2.
fn functor_table() -> Vec<FunctorInfo> {
    vec![
        ~s
    ]
}

~s", [PI, Runtime, NInstr, InstrText, AtomsText, FunctorsText, MainText]).

query_modes(Arity, Options, Inputs, Outputs) :-
    (   option(wam_query(Inputs, Outputs), Options)
    ->  true
    ;   Inputs = [],
        numlist_safe(1, Arity, Outputs)
    ),
    must_be(list, Inputs),
    must_be(list, Outputs),
    forall(member(P-K, Inputs),
           (   integer(P), P >= 1, P =< Arity, memberchk(K, [i64, i64_list])
           ->  true
           ;   refuse(domain_error(rattle_wam_query_input, P-K), 'Pos-i64 or Pos-i64_list, Pos an argument position')
           )),
    forall(member(P, Outputs),
           (   integer(P), P >= 1, P =< Arity, \+ memberchk(P-_, Inputs)
           ->  true
           ;   refuse(domain_error(rattle_wam_query_output, P), 'an argument position that is not an input')
           )),
    pairs_keys(Inputs, InPos),
    append(InPos, Outputs, All),
    (   is_set(All)
    ->  true
    ;   refuse(domain_error(rattle_wam_query, Inputs-Outputs), 'a position given twice')
    ).

numlist_safe(L, H, []) :- H < L, !.
numlist_safe(L, H, Ns) :- numlist(L, H, Ns).

%% bind_through_items(+Items, -Annotated)
%  put_structure F, R becomes put_structure(F, R, Through): Through is true
%  when R is a temporary or permanent register whose last write in the same
%  clause was a placeholder (set_variable or unify_variable). The shared
%  compiler builds nested arguments top down that way, and the runtime then
%  binds the placeholder to the new structure. Decided here, not at run time
%  from whatever the register holds: a stale value never gets bound. A call
%  or execute ends the temporaries' lives; a clause boundary ends all.
bind_through_items(Items, Annotated) :-
    empty_assoc(W0),
    foldl(bt_item, Items, Annotated, W0, _).

bt_item(I, I2, W0, W) :-
    (   I = put_structure(F, R)
    ->  text_to_string(R, RS),
        (   \+ reg_parts(RS, 'A', _), get_assoc(RS, W0, placeholder)
        ->  Through = true ; Through = false ),
        I2 = put_structure(F, R, Through),
        put_assoc(RS, W0, other, W)
    ;   I2 = I,
        bt_writes(I, W0, W)
    ).

bt_writes(I, _, W) :-
    (   I = label(_) ; memberchk(I, [trust_me]) ; I = try_me_else(_) ; I = retry_me_else(_) ),
    !,
    empty_assoc(W).
bt_writes(I, W0, W) :-
    ( I = call(_, _) ; I = execute(_) ),
    !,
    assoc_to_list(W0, L),
    include([K-_]>>( reg_parts(K, 'Y', _) ), L, Kept),
    list_to_assoc(Kept, W).
bt_writes(I, W0, W) :-
    (   ( I = unify_variable(R) ; I = set_variable(R) )
    ->  text_to_string(R, RS), put_assoc(RS, W0, placeholder, W)
    ;   I =.. [_|Args],
        include([X]>>( (string(X) ; atom(X)), reg_parts(X, _, _) ), Args, Regs),
        foldl([R2, A0, A1]>>( text_to_string(R2, R2S), put_assoc(R2S, A0, other, A1) ), Regs, W0, W)
    ).

check_pred_items(_PI-Items) :-
    rattle_wam_opcodes(Ops),
    forall(( member(I, Items), I \= label(_) ),
           (   functor(I, Op, _), memberchk(Op, Ops)
           ->  true
           ;   functor(I, Op, _),
               refuse(domain_error(rattle_wam_instruction, Op), 'not in the W1 opcode set')
           )).

%% layout(+PredItems, -Labels, -Flat)
%  Flat: Pred-Item for each instruction, in program order. Labels: label text
%  (and Name/Arity for each predicate's entry) to its program counter.
layout(PredItems, Labels, Flat) :-
    empty_assoc(L0),
    layout_preds(PredItems, 0, L0, Labels, Flat).

layout_preds([], _, L, L, []).
layout_preds([PI-Items|Rest], PC0, L0, L, Flat) :-
    put_label(PI, PC0, L0, L1),
    layout_items(Items, PI, PC0, PC1, L1, L2, Flat, FlatRest),
    layout_preds(Rest, PC1, L2, L, FlatRest).

layout_items([], _, PC, PC, L, L, F, F).
layout_items([label(T)|Is], PI, PC0, PC, L0, L, F0, F) :-
    !,
    text_to_string(T, S),
    (   PI = N/A, format(string(S), "~w/~w", [N, A])
    ->  L1 = L0                     % the entry label, already placed
    ;   put_label(S, PC0, L0, L1)
    ),
    layout_items(Is, PI, PC0, PC, L1, L, F0, F).
layout_items([I|Is], PI, PC0, PC, L0, L, [PI-I|F0], F) :-
    PC1 is PC0 + 1,
    layout_items(Is, PI, PC1, PC, L0, L, F0, F).

put_label(Key, PC, L0, L) :-
    (   get_assoc(Key, L0, _)
    ->  refuse(domain_error(rattle_wam_label, Key), 'a label defined twice')
    ;   put_assoc(Key, L0, PC, L)
    ).

label_pc(N/A, Labels, PC) :- !,
    (   get_assoc(N/A, Labels, PC)
    ->  true
    ;   refuse(existence_error(rattle_wam_label, N/A), 'a call to a predicate outside the closure')
    ).
label_pc(Text, Labels, PC) :-
    text_to_string(Text, S),
    (   get_assoc(S, Labels, PC)
    ->  true
    ;   refuse(existence_error(rattle_wam_label, S), 'a jump to an undefined label')
    ).

%% Atom and functor tables, interned in order of first use. Atom 0 is [];
%% functors 0, 1, 2 are +/2, -/2, */2 (the runtime's FUN_ADD/SUB/MUL).
empty_tables(t(A, 4, F, 3)) :-
    list_to_assoc([[]-0, (+)-1, (-)-2, (*)-3], A),
    list_to_assoc([f(+, 2)-0, f(-, 2)-1, f(*, 2)-2], F).

atom_id(Atom, t(A0, NA0, F, NF), t(A, NA, F, NF), Id) :-
    (   get_assoc(Atom, A0, Id)
    ->  A = A0, NA = NA0
    ;   Id = NA0, put_assoc(Atom, A0, Id, A), NA is NA0 + 1
    ).

functor_id(Name, Arity, T0, T, Id) :-
    atom_id(Name, T0, T1, _),
    T1 = t(A, NA, F0, NF0),
    (   get_assoc(f(Name, Arity), F0, Id)
    ->  T = T1
    ;   Id = NF0, put_assoc(f(Name, Arity), F0, Id, F), NF is NF0 + 1,
        T = t(A, NA, F, NF)
    ).

tables_text(t(A, _, F, _), AtomsText, FunctorsText) :-
    assoc_to_list(A, APairs),
    transpose_pairs(APairs, ById0),
    keysort(ById0, ById),
    findall(Lit, (member(_-Atom, ById), format(string(Q), "~q", [Atom]), rust_str(Q, Lit)), Lits),
    atomic_list_concat(Lits, ', ', AtomsText),
    assoc_to_list(F, FPairs),
    findall(Id-f(N, Ar), member(f(N, Ar)-Id, FPairs), FById0),
    keysort(FById0, FById),
    findall(Txt,
            (   member(_-f(N, Ar), FById),
                (   get_assoc(N, A, NId)
                ->  true
                ;   refuse(domain_error(rattle_wam_functor, N/Ar), 'a functor whose name was not interned')
                ),
                ( special_functor(N, Ar) -> Sp = true ; Sp = false ),
                format(string(Txt), "FunctorInfo { name: ~d, arity: ~d, special: ~w }", [NId, Ar, Sp])
            ),
            FTxts),
    atomic_list_concat(FTxts, ',\n        ', FunctorsText).

% SWI's print/1 writes these as operators or special forms; W1 refuses to
% print them (exit 6) rather than print them differently.
special_functor(N, 1) :- ( current_op(_, Type, N), memberchk(Type, [fx, fy, xf, yf]) ), !.
special_functor(N, 2) :- ( current_op(_, Type, N), memberchk(Type, [xfx, xfy, yfx]) ), !.
special_functor('{}', 1).
special_functor('$VAR', 1).

rust_str(Text, Lit) :-
    string_codes(Text, Cs),
    phrase(rust_escape(Cs), Esc),
    string_codes(Inner, Esc),
    format(string(Lit), "\"~s\"", [Inner]).

rust_escape([]) --> [].
rust_escape([C|Cs]) --> rust_escape_char(C), rust_escape(Cs).
rust_escape_char(0'\\) --> !, "\\\\".
rust_escape_char(0'") --> !, "\\\"".
rust_escape_char(0'\n) --> !, "\\n".
rust_escape_char(0'\t) --> !, "\\t".
rust_escape_char(0'\r) --> !, "\\r".
rust_escape_char(C) --> { C < 32 }, !, { format(codes(Cs), "\\u{~16r}", [C]) }, Cs.
rust_escape_char(C) --> [C].

%% ------------------------------------------------------------------
%% Instructions
%% ------------------------------------------------------------------

translate_all([], _, _, T, T, []).
translate_all([PI-I|Is], PredItems, Labels, T0, T, [R|Rs]) :-
    translate(I, PI, PredItems, Labels, T0, T1, R),
    translate_all(Is, PredItems, Labels, T1, T, Rs).

translate(get_variable(R, A), _, _, _, T, T, S) :- !, two_regs("GetVariable", R, A, S).
translate(get_value(R, A),    _, _, _, T, T, S) :- !, two_regs("GetValue", R, A, S).
translate(put_variable(R, A), _, _, _, T, T, S) :- !, two_regs("PutVariable", R, A, S).
translate(put_value(R, A),    _, _, _, T, T, S) :- !, two_regs("PutValue", R, A, S).
translate(get_constant(C, A), _, _, _, T0, T, S) :- !,
    const_cell(C, T0, T, Cell), arg_reg(A, RA),
    format(string(S), "Instr::GetConstant(~s, ~s)", [Cell, RA]).
translate(put_constant(C, A), _, _, _, T0, T, S) :- !,
    const_cell(C, T0, T, Cell), arg_reg(A, RA),
    format(string(S), "Instr::PutConstant(~s, ~s)", [Cell, RA]).
translate(unify_constant(C), _, _, _, T0, T, S) :- !,
    const_cell(C, T0, T, Cell), format(string(S), "Instr::UnifyConstant(~s)", [Cell]).
translate(set_constant(C), _, _, _, T0, T, S) :- !,
    const_cell(C, T0, T, Cell), format(string(S), "Instr::SetConstant(~s)", [Cell]).
translate(get_list(R), _, _, _, T, T, S) :- !,
    reg(R, RR), format(string(S), "Instr::GetList(~s)", [RR]).
translate(put_list(R), _, _, _, T, T, S) :- !,
    reg(R, RR), format(string(S), "Instr::PutList(~s)", [RR]).
translate(get_structure(F, R), _, _, _, T0, T, S) :- !,
    reg(R, RR), struct_functor(F, T0, T, Kind),
    (   Kind = cons -> format(string(S), "Instr::GetList(~s)", [RR])
    ;   Kind = fun(Id, N), format(string(S), "Instr::GetStructure(~d, ~d, ~s)", [Id, N, RR])
    ).
translate(put_structure(F, R, Through), _, _, _, T0, T, S) :- !,
    reg(R, RR), struct_functor(F, T0, T, Kind),
    (   Kind = cons -> format(string(S), "Instr::PutCons(~s, ~w)", [RR, Through])
    ;   Kind = fun(Id, N), format(string(S), "Instr::PutStructure(~d, ~d, ~s, ~w)", [Id, N, RR, Through])
    ).
translate(unify_variable(R), _, _, _, T, T, S) :- !, one_reg("UnifyVariable", R, S).
translate(unify_value(R),    _, _, _, T, T, S) :- !, one_reg("UnifyValue", R, S).
translate(set_variable(R),   _, _, _, T, T, S) :- !, one_reg("SetVariable", R, S).
translate(set_value(R),      _, _, _, T, T, S) :- !, one_reg("SetValue", R, S).
translate(allocate, PI, PredItems, _, T, T, S) :- !,
    memberchk(PI-Items, PredItems),
    max_y(Items, N),
    format(string(S), "Instr::Allocate(~d)", [N]).
translate(deallocate, _, _, _, T, T, "Instr::Deallocate") :- !.
translate(proceed,    _, _, _, T, T, "Instr::Proceed") :- !.
translate(trust_me,   _, _, _, T, T, "Instr::TrustMe") :- !.
translate(call(P, _), _, _, Labels, T, T, S) :- !,
    call_target(P, PI), label_pc(PI, Labels, PC),
    format(string(S), "Instr::Call(~d)", [PC]).
translate(execute(P), _, _, Labels, T, T, S) :- !,
    call_target(P, PI), label_pc(PI, Labels, PC),
    format(string(S), "Instr::Execute(~d)", [PC]).
translate(try_me_else(L), _/Ar, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC),
    format(string(S), "Instr::TryMeElse(~d, ~d)", [PC, Ar]).
translate(retry_me_else(L), _, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC),
    format(string(S), "Instr::RetryMeElse(~d)", [PC]).
translate(builtin_call(Op, _), _, _, _, T, T, S) :- !,
    text_to_string(Op, OpS),
    (   functor_text(OpS, N, A), builtin_code(N, A, Code)
    ->  format(string(S), "Instr::Builtin(~w)", [Code])
    ;   ( functor_text(OpS, N, A) -> Bad = N/A ; Bad = OpS ),
        refuse(domain_error(rattle_wam_builtin, Bad), 'not a builtin W1 runs')
    ).
translate(switch_on_constant(Es), _/Ar, _, Labels, T0, T, S) :- !,
    const_switch("A1", Es, "Target::Fail", Ar, Labels, T0, T, S).
translate(switch_on_constant_fallthrough(Es), _/Ar, _, Labels, T0, T, S) :- !,
    const_switch("A1", Es, "Target::Next", Ar, Labels, T0, T, S).
translate(switch_on_constant_a2(Es), _/Ar, _, Labels, T0, T, S) :- !,
    const_switch("A2", Es, "Target::Fail", Ar, Labels, T0, T, S).
translate(switch_on_constant_a2_fallthrough(Es), _/Ar, _, Labels, T0, T, S) :- !,
    const_switch("A2", Es, "Target::Next", Ar, Labels, T0, T, S).
translate(switch_on_term(Ts), _/Ar, _, Labels, T0, T, S) :- !,
    term_switch("A1", Ts, Ar, Labels, T0, T, S).
translate(switch_on_term_a2(Ts), _/Ar, _, Labels, T0, T, S) :- !,
    term_switch("A2", Ts, Ar, Labels, T0, T, S).
translate(I, _, _, _, _, _, _) :-
    functor(I, Op, _),
    refuse(domain_error(rattle_wam_instruction, Op), 'not in the W1 opcode set').

one_reg(Name, R, S) :-
    reg(R, RR), format(string(S), "Instr::~s(~s)", [Name, RR]).
two_regs(Name, R, A, S) :-
    reg(R, RR), arg_reg(A, RA), format(string(S), "Instr::~s(~s, ~s)", [Name, RR, RA]).

%% reg(+Text, -Rust): A<n>, X<n>, Y<n>, n >= 1 with no leading zero, to a
%% zero-based Reg. Anything else is refused.
reg(Text, Rust) :-
    (   reg_parts(Text, Bank, N)
    ->  N0 is N - 1, format(string(Rust), "Reg::~w(~d)", [Bank, N0])
    ;   refuse(domain_error(rattle_wam_register, Text), 'not an A, X or Y register')
    ).

arg_reg(Text, Rust) :-
    (   reg_parts(Text, 'A', _)
    ->  reg(Text, Rust)
    ;   refuse(domain_error(rattle_wam_register, Text), 'an argument register (A<n>) was expected')
    ).

reg_parts(Text, Bank, N) :-
    text_to_string(Text, S),
    string_codes(S, [B, D|Ds]),
    memberchk(B-Bank, [0'A-'A', 0'X-'X', 0'Y-'Y']),
    D >= 0'1, D =< 0'9,
    forall(member(C, Ds), (C >= 0'0, C =< 0'9)),
    length(Ds, L), L =< 5,
    number_codes(N, [D|Ds]).

max_y(Items, N) :-
    findall(K, (member(I, Items), I =.. [_|Args], member(Arg, Args),
                (string(Arg) ; atom(Arg)), reg_parts(Arg, 'Y', K)), Ks),
    max_list([0|Ks], N).

%% reg_counts: argument registers (the largest A index and every arity) and
%% temporaries (the largest X index).
reg_counts(Flat, PredItems, NA, NX) :-
    findall(K, (member(_-I, Flat), reg_arg(I, 'A', K)), As),
    findall(A, member(_/A-_, PredItems), Arities),
    append(As, Arities, AllA),
    max_list([2|AllA], NA),          % builtins read A1 and A2
    findall(K, (member(_-I, Flat), reg_arg(I, 'X', K)), Xs),
    max_list([1|Xs], NX).

reg_arg(I, Bank, K) :-
    I =.. [_|Args], member(Arg, Args), (string(Arg) ; atom(Arg)),
    reg_parts(Arg, Bank, K).

%% Constants: integers in i64 and atoms. Floats, strings and big integers
%% are refused at generation.
const_cell(Text, T0, T, Cell) :-
    text_to_string(Text, S),
    (   catch(term_string(V, S), _, fail)
    ->  true
    ;   refuse(domain_error(rattle_wam_constant, S), 'an unreadable constant')
    ),
    (   integer(V), V >= -9223372036854775808, V =< 9223372036854775807
    ->  T = T0, format(string(Cell), "Cell::Int(~d)", [V])
    ;   atom(V)
    ->  atom_id(V, T0, T, Id), format(string(Cell), "Cell::Atom(~d)", [Id])
    ;   V == []
    ->  atom_id([], T0, T, Id), format(string(Cell), "Cell::Atom(~d)", [Id])
    ;   refuse(domain_error(rattle_wam_constant, S), 'only i64 integers and atoms are W1 constants')
    ).

%% struct_functor(+Text, +T0, -T, -Kind): cons for '[|]'/2, else fun(Id, N).
struct_functor(Text, T0, T, Kind) :-
    text_to_string(Text, S),
    (   functor_text(S, Name, N), N >= 1, N =< 255
    ->  true
    ;   refuse(domain_error(rattle_wam_functor, S), 'Name/Arity with an arity from 1 to 255')
    ),
    (   Name == '[|]', N =:= 2
    ->  Kind = cons, T = T0
    ;   functor_id(Name, N, T0, T, Id), Kind = fun(Id, N)
    ).

%% functor_text(+S, -Name, -Arity): "name/N" split at the last /.
functor_text(S, Name, Arity) :-
    sub_string(S, B, 1, After, "/"),
    After > 0,
    sub_string(S, _, After, 0, AS),
    \+ sub_string(AS, _, _, _, "/"),
    !,
    number_string(Arity, AS), integer(Arity), Arity >= 0,
    sub_string(S, 0, B, _, NS),
    NS \== "",
    (   sub_string(NS, 0, 1, _, "'")
    ->  catch(term_string(Name, NS), _, fail), atom(Name)
    ;   atom_string(Name, NS)
    ).

%% Indexing. A constant entry is Key:Label, Label default (the next
%% instruction, clause 1 through the try chain) or a clause label.
const_switch(RegText, Es, Miss, Ar, Labels, T0, T, S) :-
    reg(RegText, R),
    const_entries(Es, Labels, T0, T, Entries),
    atomic_list_concat(Entries, ', ', ET),
    format(string(S), "Instr::SwitchOnConstant(~s, ~d, vec![~s], ~s)", [R, Ar, ET, Miss]).

const_entries([], _, T, T, []).
const_entries([E|Es], Labels, T0, T, [R|Rs]) :-
    split_entry(E, KeyS, LabelS),
    const_cell(KeyS, T0, T1, Cell),
    target(LabelS, Labels, Tgt),
    format(string(R), "(~s, ~s)", [Cell, Tgt]),
    const_entries(Es, Labels, T1, T, Rs).

fun_entries([], _, T, T, []).
fun_entries([E|Es], Labels, T0, T, [R|Rs]) :-
    split_entry(E, KeyS, LabelS),
    struct_functor(KeyS, T0, T1, Kind),
    (   Kind = fun(Id, _)
    ->  true
    ;   refuse(domain_error(rattle_wam_switch, E), 'a list functor in a structure table')
    ),
    target(LabelS, Labels, Tgt),
    format(string(R), "(~d, ~s)", [Id, Tgt]),
    fun_entries(Es, Labels, T1, T, Rs).

split_entry(E, Key, Label) :-
    text_to_string(E, S),
    (   sub_string(S, B, 1, A, ":"),
        sub_string(S, _, A, 0, Label),
        \+ sub_string(Label, _, _, _, ":")
    ->  sub_string(S, 0, B, _, Key)
    ;   refuse(domain_error(rattle_wam_switch, S), 'an index entry is Key:Label')
    ).

target(LabelS, Labels, Tgt) :-
    (   LabelS == "default"
    ->  Tgt = "Target::Next"
    ;   label_pc(LabelS, Labels, PC),
        format(string(Tgt), "Target::Pc(~d)", [PC])
    ).

%% switch_on_term N1 Consts... N2 Funs... ListLabel (none: no list clause).
term_switch(RegText, Ts0, Ar, Labels, T0, T, S) :-
    reg(RegText, R),
    maplist(text_to_string, Ts0, Ts),
    (   Ts = [CN|R1], number_string(NC, CN), length(CEs, NC), append(CEs, [SN|R2], R1),
        number_string(NS, SN), length(SEs, NS), append(SEs, [LL], R2)
    ->  true
    ;   atomic_list_concat(Ts, ' ', J),
        refuse(domain_error(rattle_wam_switch, J), 'switch_on_term N Consts N Functors ListLabel')
    ),
    const_entries(CEs, Labels, T0, T1, CR),
    fun_entries(SEs, Labels, T1, T, FR),
    (   LL == "none" -> LT = "Target::Fail" ; target(LL, Labels, LT) ),
    atomic_list_concat(CR, ', ', CT),
    atomic_list_concat(FR, ', ', FT),
    format(string(S), "Instr::SwitchOnTerm(~s, ~d, vec![~s], vec![~s], ~s)", [R, Ar, CT, FT, LT]).

%% ------------------------------------------------------------------
%% Driver main
%% ------------------------------------------------------------------

main_text(Name/Arity, Inputs, Outputs, Entry, NA, NX, Fuel, Heap, Text) :-
    length(Inputs, NIn),
    NArgs is NIn + 1,
    usage_text(Inputs, Usage),
    numlist_safe(1, Arity, Positions),
    foldl(query_arg(Inputs), Positions, Parts, 1, _),
    atomic_list_concat(Parts, '', ArgCode),
    findall(I, (member(P, Outputs), I is P - 1), OutIdx),
    atomic_list_concat(OutIdx, ', ', OutText),
    format(string(Text),
"/// Driver for ~q: one argument per input, ~s.
/// Prints each output binding on its own line as SWI's print/1 writes it
/// (true. when there is none), or false. when the query fails. Exits 2 on a
/// bad input, 3 on overflow, 4 on an arithmetic error, 5 when fuel or the
/// heap runs out, 6 when an answer can't be printed, 7 on a machine error.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != ~d {
        eprintln!(\"usage: give ~d argument(s): ~s\");
        std::process::exit(2);
    }
    let prog = program();
    let mut m = Machine::new(~d, ~d, ~d, ~d, atom_texts(), functor_table());
    let mut query: Vec<Cell> = Vec::new();
~s    let outputs: Vec<usize> = vec![~s];
    let found = match m.run(&prog, ~d, &query) {
        Ok(found) => found,
        Err(stop) => {
            let (code, message) = stop_report(&stop);
            eprintln!(\"{}\", message);
            std::process::exit(code);
        }
    };
    if !found {
        println!(\"false.\");
        return;
    }
    let mut lines: Vec<String> = Vec::new();
    for &i in &outputs {
        match m.render(query[i]) {
            Ok(text) => lines.push(text),
            Err(stop) => {
                let (code, message) = stop_report(&stop);
                eprintln!(\"{}\", message);
                std::process::exit(code);
            }
        }
    }
    if lines.is_empty() {
        println!(\"true.\");
    }
    for line in &lines {
        println!(\"{}\", line);
    }
}
", [Name/Arity, Usage, NArgs, NIn, Usage, NA, NX, Fuel, Heap, ArgCode, OutText, Entry]).

usage_text([], "none") :- !.
usage_text(Inputs, Usage) :-
    findall(U, (member(P-K, Inputs), kind_usage(K, KU), format(string(U), "argument ~d ~s", [P, KU])), Us),
    atomic_list_concat(Us, ', ', Usage).

kind_usage(i64, "an i64").
kind_usage(i64_list, "a comma-separated list of i64 (empty for [])").

% Inputs take the command-line arguments in the order they are listed.
query_arg(Inputs, P, Code, K0, K) :-
    (   nth1(Idx, Inputs, P-Kind)
    ->  K is K0 + 1,
        input_code(Kind, Idx, Code)
    ;   K = K0,
        Code = "    match m.new_var() {
        Ok(v) => query.push(v),
        Err(stop) => {
            let (code, message) = stop_report(&stop);
            eprintln!(\"{}\", message);
            std::process::exit(code);
        }
    }
"
    ).

input_code(i64, Idx, Code) :-
    format(string(Code),
"    match parse_i64(&args[~d]) {
        Some(v) => query.push(Cell::Int(v)),
        None => {
            eprintln!(\"not an i64: {}\", args[~d]);
            std::process::exit(2);
        }
    }
", [Idx, Idx]).
input_code(i64_list, Idx, Code) :-
    format(string(Code),
"    match parse_i64_list(&args[~d]) {
        Some(items) => match m.int_list(&items) {
            Ok(list) => query.push(list),
            Err(stop) => {
                let (code, message) = stop_report(&stop);
                eprintln!(\"{}\", message);
                std::process::exit(code);
            }
        },
        None => {
            eprintln!(\"not a comma-separated list of i64: {}\", args[~d]);
            std::process::exit(2);
        }
    }
", [Idx, Idx]).
