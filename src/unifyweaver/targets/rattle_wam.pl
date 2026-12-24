:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% rattle_wam.pl - Rattle target, stage 5 slices W1 to W3: the baseline WAM.
%
% Compiles a predicate's call closure with the shared WAM compiler
% (wam_target:compile_clauses_to_wam_items/5, the clauses normalised first,
% with its get_level/cut if-then-else, ite_use_y_level(true)), checks every instruction against the
% pinned opcode set (W1's, plus W2's cut, if-then-else, negation and
% multi-clause dispatch), resolves registers, constants, functors and
% labels, and emits one Rust dialect (.rs) program: the fixed runtime
% (templates/targets/rattle_wam/machine.rs), the program as a vec!, its atom
% and functor tables, and a driver main that prints the first answer or (W3)
% every one. No contract: the answers are checked
% against SWI, not proved. See docs/proposals/RATTLE_STAGE5_WAM_PLAN.md.

:- module(rattle_wam, [
    rattle_wam_program/3,       % +Pred/Arity, +Options, -Code
    rattle_wam_opcodes/1,       % -Opcodes (the pinned set, W1 and W2, sorted)
    rattle_wam_w1_opcodes/1,    % -Opcodes (W1's pinned set, sorted)
    rattle_wam_builtins/1,      % -Builtins (Name/Arity, sorted)
    rattle_wam_closure/2,       % +Pred/Arity, -Preds (the call closure, query first)
    rattle_wam_listing/2        % +Pred/Arity, -Listing ([Pred/Arity-Opcodes], closure order)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(assoc)).
:- use_module(library(option)).
:- use_module(wam_target, [compile_clauses_to_wam_items/5]).

:- prolog_load_context(directory, Dir),
   atom_concat(Dir, '/../../../templates/targets/rattle_wam/machine.rs', F0),
   absolute_file_name(F0, F),
   retractall(rattle_wam_template_file(_)),
   assertz(rattle_wam_template_file(F)).
:- dynamic rattle_wam_template_file/1.

%% rattle_wam_opcodes(-Ops)
%  The opcode set, pinned from what the shared compiler emits for the W1 and
%  W2 fixtures (tests/fixtures/rattle_wam/w1_opcodes.txt and w2_opcodes.txt
%  list them per predicate; the tests check that the fixtures use exactly this
%  set). Code generation refuses any other instruction.
rattle_wam_opcodes(Ops) :-
    rattle_wam_w1_opcodes(W1),
    w2_opcodes(W2),
    append(W1, W2, Ops0),
    msort(Ops0, Ops).

%  W2: if-then-else and \+ as get_level/cut Yn (the shared compiler's M17
%  form), the clause's cut (builtin_call !/0, below), the jump out of a branch,
%  structure indexing on A1 and A2, and the try/retry/trust chains the compiler
%  emits when one key matches several clauses.
w2_opcodes([cut, get_level, jump, retry, switch_on_structure,
            switch_on_structure_a2, trust, try]).

%  W1's set, as W1 pinned it.
rattle_wam_w1_opcodes(Ops) :-
    msort([allocate, builtin_call, call, deallocate, execute,
           get_constant, get_list, get_structure, get_value, get_variable,
           proceed, put_constant, put_list, put_structure, put_value, put_variable,
           retry_me_else, set_constant, set_value, set_variable,
           switch_on_constant, switch_on_constant_a2,
           switch_on_constant_a2_fallthrough, switch_on_constant_fallthrough,
           switch_on_term, switch_on_term_a2,
           trust_me, try_me_else,
           unify_constant, unify_value, unify_variable], Ops).

%% rattle_wam_builtins(-Builtins): the builtin_call targets W1 and W2 run.
%  !/0 is W2's clause cut (Instr::Cut), not a Builtin.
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
builtin_code(true,    0, 'Builtin::True').
builtin_code(fail,    0, 'Builtin::Fail').
builtin_code(false,   0, 'Builtin::Fail').
builtin_code(!,       0, cut).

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
    ;   G = (_ *-> _)
    ->  refuse(domain_error(rattle_wam_control, (*->)/2),
               'the soft cut is not in this slice (the shared compiler calls it as a predicate)')
    ;   control_goal(G, Parts)
    ->  foldl(goal_callees, Parts, Acc0, Acc)
    ;   callable(G)
    ->  functor(G, N, A),
        source_goal_identity(N, A, Acc0, Acc)
    ;   refuse(type_error(callable, G), 'a body goal that is not callable')
    ).

control_goal((A, B), [A, B]).
control_goal((A ; B), [A, B]).
control_goal((A -> B), [A, B]).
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

%  ite_use_y_level(true): if-then-else and \+ come out as get_level/cut Yn,
%  whose barrier is the condition's own (the legacy form, \+ G as
%  ((G, !, fail) ; true), cuts to the clause's level and drops choice points
%  made before the negation). It changes no W1 fixture's code.
pred_items(Name/Arity, Items) :-
    PI = Name/Arity,
    functor(Head, Name, Arity),
    findall(Head-Body, ( clause(user:Head, Body0), normal_body(Head, Body0, Body) ), Clauses),
    (   with_output_to(string(_),
            compile_clauses_to_wam_items(Name, Arity, Clauses, [ite_use_y_level(true)], Items))
    ->  true
    ;   refuse(domain_error(rattle_wam_compile, PI), 'the shared WAM compiler gave no code')
    ).

%% normal_body(+Head, +Body0, -Body)
%  Rewrites a clause body, with SWI's answers unchanged, where the shared
%  compiler would lose them:
%  - Branch variables. A variable whose first occurrence is inside a
%    disjunction, an if-then-else or a negation, and which occurs after it
%    too, gets V = V before the construct:
%        p(X, Z) :- ( X > 0 -> true ; Y = 1 ), Z = f(Y).
%    The compiler gives Y a register per branch and goes on with the first
%    branch's, so after the other one Y read as a new variable (the binding
%    lost: a wrong answer) or an unset register (exit 7). V = V sets the one
%    register before the choice, and every branch then uses it.
%  - Nested cuts. A cut in a condition or a negation is local to it, also
%    inside a disjunction or a branch there: ( ( a ; b, ! ) -> c ; d ). The
%    compiler keeps a level for the condition only when it has a cut of its
%    own at the top; without one the nested cut was the clause's. A leading !,
%    which cuts nothing there, gives the condition that level.
%  - user: qualification. The source preflight lets user:G stand for G, and
%    the compiler unwraps it (user:! is a cut), so it is taken off every goal
%    first, repeated or not; otherwise the two rules above would not see the
%    cut or the construct in it. Colon terms in arguments are data and stay.
%  Bodies that need none of these come back as they were.
normal_body(Head, Body0, Body) :-
    term_variables(Head, Seen),
    normal_goal(Body0, Seen, [], Body).

% normal_goal(+Goal, +Seen, +After, -Normal): Seen are the variables that have
% occurred before Goal, After those that occur after it in the same scope.
normal_goal(G0, Seen, After, G) :-
    normal_conjuncts(G0, Gs0, []),
    normal_goals(Gs0, Seen, After, Gs),
    list_conjunction(Gs, G).

normal_conjuncts(G) --> { var(G) }, !, [G].
normal_conjuncts((A, B)) --> !, normal_conjuncts(A), normal_conjuncts(B).
normal_conjuncts(M:G) --> { M == user }, !, normal_conjuncts(G).
normal_conjuncts(G) --> [G].

normal_goals([], _, _, []).
normal_goals([G0|Gs0], Seen0, After, Gs) :-
    term_variables(G0, Vs),
    (   nonvar(G0), control_goal(G0, _)
    ->  term_variables(Gs0-After, Later),
        exclude(var_in(Seen0), Vs, New),
        include(var_in(Later), New, Shared),
        append(Seen0, Shared, Seen1),
        normal_control(G0, Seen1, G),
        maplist(self_unify, Shared, Inits),
        append(Inits, [G|Gs1], Gs)
    ;   Gs = [G0|Gs1]
    ),
    append(Seen0, Vs, Seen),
    normal_goals(Gs0, Seen, After, Gs1).

normal_control(G0, Seen, G) :-
    (   G0 = (C0 -> T0 ; E0)
    ->  normal_condition(C0, Seen, T0, C),
        append_vars(Seen, C0, SeenT),
        normal_goal(T0, SeenT, [], T),
        normal_goal(E0, Seen, [], E),
        G = (C -> T ; E)
    ;   G0 = (C0 -> T0)
    ->  normal_condition(C0, Seen, T0, C),
        append_vars(Seen, C0, SeenT),
        normal_goal(T0, SeenT, [], T),
        G = (C -> T)
    ;   G0 = (A0 ; B0)
    ->  normal_goal(A0, Seen, [], A),
        normal_goal(B0, Seen, [], B),
        G = (A ; B)
    ;   G0 = (\+ C0),
        normal_condition(C0, Seen, [], C),
        G = (\+ C)
    ).

normal_condition(C0, Seen, Then, C) :-
    term_variables(Then, After),
    normal_goal(C0, Seen, After, C1),
    normal_conjuncts(C1, Gs, []),
    (   \+ ( member(G, Gs), G == ! ),
        member(G, Gs), visible_cut(G)
    ->  C = (!, C1)
    ;   C = C1
    ).

% A cut in Goal that cuts the goal's own scope: in a conjunct, a disjunction
% or a branch, not in a condition or a negation there (local to those).
visible_cut(G) :-
    nonvar(G),
    (   G == !
    ;   G = (A, B), ( visible_cut(A) ; visible_cut(B) )
    ;   G = (_ -> T), visible_cut(T)
    ;   G = (A ; B), ( visible_cut(A) ; visible_cut(B) )
    ),
    !.

append_vars(Seen, T, All) :- term_variables(T, Vs), append(Seen, Vs, All).

self_unify(V, (V = V)).

var_in(Vars, V) :- member(W, Vars), W == V, !.

list_conjunction([G], G) :- !.
list_conjunction([G|Gs], (G, C)) :- list_conjunction(Gs, C).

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
%    rattle_wam_answers(Which)   first (default): the first answer only; all:
%                                every answer in SWI's order, duplicates
%                                included, each printed before the next is
%                                sought. Fuel covers the whole run, not one
%                                answer.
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
    option(rattle_wam_answers(Which), Options, first),
    (   Which == all -> All = true
    ;   Which == first -> All = false
    ;   refuse(domain_error(rattle_wam_answers, Which), 'all or first')
    ),
    closure_items(PI, PredItems0),
    maplist(check_pred_items, PredItems0),
    maplist(promote_live_temps, PredItems0, PredItems),
    maplist([P-Is, P-As]>>bind_through_items(Is, As), PredItems, PredItemsBT),
    maplist(control_pred_items, PredItemsBT, PredItemsC),
    layout(PredItemsC, Labels, Flat),
    empty_tables(T0),
    translate_all(Flat, PredItems, Labels, T0, T, RustInstrs),
    get_assoc(PI, Labels, Entry),
    reg_counts(Flat, PredItems, NA, NX),
    tables_text(T, AtomsText, FunctorsText),
    atomic_list_concat(RustInstrs, ',\n        ', InstrText),
    length(RustInstrs, NInstr),
    main_text(PI, Inputs, Outputs, Entry, NA, NX, Fuel, HeapLimit, All, MainText),
    rattle_wam_template_file(TF),
    setup_call_cleanup(open(TF, read, In, [encoding(utf8)]),
                      read_string(In, _, Runtime), close(In)),
    format(string(Code),
"// Generated by UnifyWeaver Rattle Target, baseline WAM (stage 5, W1 to W3).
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
    (   I = label(_) ; memberchk(I, [trust_me]) ; I = try_me_else(_) ; I = retry_me_else(_)
    ;   I = try(_) ; I = retry(_) ; I = trust(_) ; I = jump(_) ),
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

%% promote_live_temps(+PI-Items, -PI-Promoted)
%  The shared compiler can keep a variable in a temporary (X) register across
%  a call: in a negation or an if-then-else condition such as
%  \+ ( p(X), X > N ), X and N stay in X registers that are read after p/1
%  returns. A callee may overwrite any temporary, and backtracking into it
%  clears them, so such code is wrong on this machine (exit 7 at best).
%  Each clause's code is checked with one forward pass (jumps and the
%  alternatives of a clause-body choice merged in at their labels): a
%  temporary read on some path after a call with no write since is promoted,
%  in that clause, to a fresh permanent register (Y, one past the predicate's
%  largest), which a call leaves alone and backtracking restores. Registers
%  are found by opcode (instr_regs/2), never by spelling. The pass needs
%  forward control flow: a jump or a choice to a label that is not later in
%  the same clause is refused (domain_error(rattle_wam_control,
%  PI-back_edge(L))). A promoted register needs the clause's one environment
%  around every use, or the predicate is refused
%  (domain_error(rattle_wam_register, PI-live_across_call(X))).
promote_live_temps(PI-Items, PI-Promoted) :-
    max_y(Items, MaxY),
    clause_segments(Items, Segs),
    maplist(promote_segment(PI, MaxY), Segs, PSegs),
    append(PSegs, Promoted).

%  Clause segments: split before each label that starts a clause (a clause
%  chain, an index or a dispatch chain enters it), not one that starts a
%  clause-body alternative (it follows a jump).
clause_segments(Items, Segs) :-
    findall(L, ( nextto(jump(_), label(L0), Items), text_to_string(L0, L) ), BodyLabels),
    findall(L, ( member(I, Items), entry_label(I, L) ), Entries0),
    list_to_set(Entries0, Entries),
    split_segments(Items, Entries, BodyLabels, [], Segs).

split_segments([], _, _, Cur, Segs) :-
    ( Cur == [] -> Segs = [] ; reverse(Cur, Seg), Segs = [Seg] ).
split_segments([I|Is], Entries, BodyLabels, Cur, Segs) :-
    (   I = label(L0), text_to_string(L0, L),
        memberchk(L, Entries), \+ memberchk(L, BodyLabels), Cur \== []
    ->  reverse(Cur, Seg), Segs = [Seg|Rest],
        split_segments(Is, Entries, BodyLabels, [I], Rest)
    ;   split_segments(Is, Entries, BodyLabels, [I|Cur], Segs)
    ).

promote_segment(PI, MaxY, Seg, Out) :-
    check_forward(PI, Seg),
    findall(X, ( member(I, Seg), instr_reg(I, _, R), temp_reg(R, X) ), Xs0),
    sort(Xs0, Universe),
    empty_assoc(J0),
    live_pass(Seg, Universe, live([]), J0, [], Bad0),
    sort(Bad0, Bad),
    (   Bad == []
    ->  Out = Seg
    ;   promotion_map(Bad, MaxY, 1, Map),
        check_promotable(PI, Seg, Bad),
        maplist(rename_instr(Map), Seg, Out)
    ).

promotion_map([], _, _, []).
promotion_map([X|Xs], MaxY, K, [X-Y|Map]) :-
    N is MaxY + K, format(string(Y), "Y~d", [N]),
    K1 is K + 1,
    promotion_map(Xs, MaxY, K1, Map).

%  Every jump and clause-body choice in a clause goes to a label later in the
%  same clause (the shared compiler's if-then-else, disjunction and negation
%  shapes); anything else is refused rather than analysed in one pass.
check_forward(PI, Seg) :-
    forall(( nth1(K, Seg, I), ( I = jump(L0) ; I = try_me_else(L0), K > 1 ) ),
           (   text_to_string(L0, L),
               nth1(KL, Seg, label(LL)), text_to_string(LL, L), KL > K
           ->  true
           ;   text_to_string(L0, L),
               ( I = try_me_else(_), \+ ( member(label(LL), Seg), text_to_string(LL, L) ) )
           ->  true                    % a clause chain's try_me_else: the next clause
           ;   text_to_string(L0, L),
               refuse(domain_error(rattle_wam_control, PI-back_edge(L)),
                      'a jump or choice to a label that is not later in the same clause')
           )).

% live_pass(+Items, +Universe, +State, +Joins, +Bad0, -Bad)
% State: live(Dirty), the temporaries a call has passed since their last
% write on some path, or dead (after a jump, a proceed or an execute).
% Joins: label -> dirty sets that reach it (jumps and choices).
live_pass([], _, _, _, Bad, Bad).
live_pass([I|Is], U, St0, J0, Bad0, Bad) :-
    (   I = label(L0)
    ->  text_to_string(L0, L),
        ( get_assoc(L, J0, In) -> true ; In = [] ),
        ( St0 = live(D0) -> Ins = [D0|In] ; Ins = In ),
        ord_union(Ins, D1),
        live_pass(Is, U, live(D1), J0, Bad0, Bad)
    ;   St0 == dead
    ->  live_pass(Is, U, dead, J0, Bad0, Bad)
    ;   St0 = live(D0),
        temp_reads(I, Rs), temp_writes(I, Ws),
        ord_intersection(Rs, D0, NewBad),
        append(NewBad, Bad0, Bad1),
        ord_subtract(D0, Ws, D1),
        (   I = call(_, _)
        ->  live_pass(Is, U, live(U), J0, Bad1, Bad)
        ;   ( I = try_me_else(L0) ; I = jump(L0) )
        ->  text_to_string(L0, L),
            ( get_assoc(L, J0, Old) -> true ; Old = [] ),
            put_assoc(L, J0, [D1|Old], J1),
            ( I = jump(_) -> St = dead ; St = live(D1) ),
            live_pass(Is, U, St, J1, Bad1, Bad)
        ;   ( I == proceed ; I = execute(_) )
        ->  live_pass(Is, U, dead, J0, Bad1, Bad)
        ;   live_pass(Is, U, live(D1), J0, Bad1, Bad)
        )
    ).

%% instr_reg(+Instr, ?Role, -Reg): the register operands of each opcode in
%% the pinned set, by position (instr_reg_pos/3): Role is read, write or both (get_list and
%% get_structure read the register and, in write mode, set it; put_list and
%% put_structure set it and, binding through, read the placeholder there).
%% An opcode outside the table has no register operands.
instr_reg(I, Role, Reg) :-
    instr_reg_pos(I, Role, P),
    arg(P, I, Reg).

instr_reg_pos(get_variable(_, _), Role, P) :- member(Role-P, [write-1, read-2]).
instr_reg_pos(get_value(_, _), read, P) :- member(P, [1, 2]).
instr_reg_pos(put_variable(_, _), write, P) :- member(P, [1, 2]).
instr_reg_pos(put_value(_, _), Role, P) :- member(Role-P, [read-1, write-2]).
instr_reg_pos(get_constant(_, _), read, 2).
instr_reg_pos(put_constant(_, _), write, 2).
instr_reg_pos(get_list(_), both, 1).
instr_reg_pos(get_structure(_, _), both, 2).
instr_reg_pos(put_list(_), both, 1).
instr_reg_pos(put_structure(_, _), both, 2).
instr_reg_pos(unify_variable(_), write, 1).
instr_reg_pos(set_variable(_), write, 1).
instr_reg_pos(unify_value(_), read, 1).
instr_reg_pos(set_value(_), read, 1).
instr_reg_pos(get_level(_), write, 1).
instr_reg_pos(cut(_), read, 1).

temp_reg(R, X) :- reg_parts(R, 'X', _), text_to_string(R, X).

temp_reads(I, Rs) :-
    findall(X, ( instr_reg(I, Role, R), memberchk(Role, [read, both]), temp_reg(R, X) ), Rs0),
    sort(Rs0, Rs).
temp_writes(I, Ws) :-
    findall(X, ( instr_reg(I, Role, R), memberchk(Role, [write, both]), temp_reg(R, X) ), Ws0),
    sort(Ws0, Ws).

%  Every use of a promoted register lies after the clause's one allocate and
%  before its deallocate (if any).
check_promotable(PI, Seg, Bad) :-
    findall(K, nth1(K, Seg, allocate), As),
    findall(K, nth1(K, Seg, deallocate), Ds),
    forall(member(X, Bad),
           (   findall(K, ( nth1(K, Seg, I), mentions_reg(I, X) ), Uses),
               (   As = [KA], ( Ds = [] ; Ds = [KD], KD > KA ),
                   forall(member(KU, Uses), ( KU > KA, ( Ds = [KD] -> KU < KD ; true ) ))
               ->  true
               ;   refuse(domain_error(rattle_wam_register, PI-live_across_call(X)),
                          'a temporary live across a call outside the clause''s one environment')
               )
           )).

mentions_reg(I, X) :- instr_reg(I, _, R), temp_reg(R, X), !.

%  Renames the promoted registers in their register operands only.
rename_instr(Map, I, I2) :-
    I =.. [F|As],
    length(As, N),
    numlist_safe(1, N, Ps),
    findall(P, instr_reg_pos(I, _, P), RegPs0),
    sort(RegPs0, RegPs),
    maplist(rename_arg(Map, RegPs), Ps, As, Bs),
    I2 =.. [F|Bs].

rename_arg(Map, RegPs, P, A, B) :-
    (   memberchk(P, RegPs), temp_reg(A, X), memberchk(X-Y, Map)
    ->  B = Y
    ;   B = A
    ).

control_pred_items(PI-Items, PI-Annotated) :- control_items(PI, Items, Annotated).

%% control_items(+PI, +Items, -Annotated)
%  W2's control decisions, made from the code's structure, not at run time:
%  - try_me_else(L) becomes try_me_else(L, Body): Body is true for a choice
%    inside a clause body (an if-then-else, a disjunction or a negation),
%    whose label L follows the jump out of the first branch; the runtime then
%    saves the temporaries too. A clause boundary's L follows a proceed or an
%    execute.
%  - builtin_call !/0, the clause's cut, becomes clause_cut(FromFrame):
%    FromFrame is true when the clause allocated its environment (which saved
%    the cut level), false when it has none and has made no call (the cut
%    register still holds the level). A cut with neither is refused.
%  - get_level and cut Yn need the clause's environment, or are refused.
%  A clause starts at the predicate's entry and at every label a clause
%  chain, an index or a dispatch chain enters.
control_items(PI, Items, Annotated) :-
    findall(L, ( nextto(jump(_), label(L0), Items), text_to_string(L0, L) ), BodyLabels),
    findall(L, ( member(I, Items), entry_label(I, L) ), Entries0),
    list_to_set(Entries0, Entries),
    foldl(control_item(PI, BodyLabels, Entries), Items, Annotated, s(false, false), _).

entry_label(I, L) :-
    (   I = try_me_else(L0) ; I = retry_me_else(L0) ; I = try(L0) ; I = retry(L0) ; I = trust(L0) ),
    text_to_string(L0, L).
entry_label(I, L) :-
    (   I = switch_on_constant(Es) ; I = switch_on_constant_fallthrough(Es)
    ;   I = switch_on_constant_a2(Es) ; I = switch_on_constant_a2_fallthrough(Es)
    ;   I = switch_on_structure(Es) ; I = switch_on_structure_a2(Es)
    ;   I = switch_on_term(Es) ; I = switch_on_term_a2(Es) ),
    member(E, Es), text_to_string(E, S),
    (   sub_string(S, _, 1, A, ":"), sub_string(S, _, A, 0, L), \+ sub_string(L, _, _, _, ":")
    ->  true
    ;   L = S                       % switch_on_term's list target
    ).

% State s(Frame, Called): the clause has an environment; it has made a call.
control_item(PI, BodyLabels, Entries, I, I2, S0, S) :-
    (   I = label(L0)
    ->  I2 = I, text_to_string(L0, L),
        ( memberchk(L, Entries), \+ memberchk(L, BodyLabels) -> S = s(false, false) ; S = S0 )
    ;   I = try_me_else(L0)
    ->  text_to_string(L0, L),
        ( memberchk(L, BodyLabels) -> InBody = true ; InBody = false ),
        I2 = try_me_else(L0, InBody), S = S0
    ;   I = builtin_call(Op, _), text_to_string(Op, "!/0")
    ->  S = S0,
        (   S0 = s(true, _)
        ->  I2 = clause_cut(true)
        ;   S0 = s(false, false)
        ->  I2 = clause_cut(false)
        ;   refuse(domain_error(rattle_wam_cut, PI), 'a clause cut after a call in a clause with no environment')
        )
    ;   ( I = get_level(_) ; I = cut(_) )
    ->  I2 = I, S = S0,
        (   S0 = s(true, _)
        ->  true
        ;   functor(I, Op, _),
            refuse(domain_error(rattle_wam_cut, PI-Op), 'a cut level outside an environment')
        )
    ;   I2 = I,
        S0 = s(F, C),
        (   I == allocate -> S = s(true, C)
        ;   I == deallocate -> S = s(false, C)
        ;   I = call(_, _) -> S = s(F, true)
        ;   S = S0
        )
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
translate(try_me_else(L, InBody), _/Ar, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC),
    format(string(S), "Instr::TryMeElse(~d, ~d, ~w)", [PC, Ar, InBody]).
translate(try(L), _/Ar, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC),
    format(string(S), "Instr::Try(~d, ~d)", [PC, Ar]).
translate(retry(L), _, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC), format(string(S), "Instr::Retry(~d)", [PC]).
translate(trust(L), _, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC), format(string(S), "Instr::Trust(~d)", [PC]).
translate(jump(L), _, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC), format(string(S), "Instr::Jump(~d)", [PC]).
translate(get_level(R), _, _, _, T, T, S) :- !,
    y_reg(R, RR), format(string(S), "Instr::GetLevel(~s)", [RR]).
translate(cut(R), _, _, _, T, T, S) :- !,
    y_reg(R, RR), format(string(S), "Instr::CutTo(~s)", [RR]).
translate(clause_cut(FromFrame), _, _, _, T, T, S) :- !,
    format(string(S), "Instr::Cut(~w)", [FromFrame]).
translate(retry_me_else(L), _, _, Labels, T, T, S) :- !,
    label_pc(L, Labels, PC),
    format(string(S), "Instr::RetryMeElse(~d)", [PC]).
translate(builtin_call(Op, _), _, _, _, T, T, S) :- !,
    text_to_string(Op, OpS),
    (   functor_text(OpS, N, A), builtin_code(N, A, Code), Code \== cut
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
translate(switch_on_structure(Es), _/Ar, _, Labels, T0, T, S) :- !,
    struct_switch("A1", Es, Ar, Labels, T0, T, S).
translate(switch_on_structure_a2(Es), _/Ar, _, Labels, T0, T, S) :- !,
    struct_switch("A2", Es, Ar, Labels, T0, T, S).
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

y_reg(Text, Rust) :-
    (   reg_parts(Text, 'Y', _)
    ->  reg(Text, Rust)
    ;   refuse(domain_error(rattle_wam_register, Text), 'a permanent register (Y<n>) was expected for a cut level')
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

%% switch_on_structure Funs: switch_on_term with no constants and no list
%% target, so a constant or a list fails, as no clause matches it.
struct_switch(RegText, Es, Ar, Labels, T0, T, S) :-
    reg(RegText, R),
    fun_entries(Es, Labels, T0, T, FR),
    atomic_list_concat(FR, ', ', FT),
    format(string(S), "Instr::SwitchOnTerm(~s, ~d, vec![], vec![~s], Target::Fail)", [R, Ar, FT]).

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

main_text(Name/Arity, Inputs, Outputs, Entry, NA, NX, Fuel, Heap, All, Text) :-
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
/// For each answer, prints each output binding on its own line as SWI's
/// print/1 writes it (true. when there is none); false. when there is no
/// answer. Exits 2 on a bad input, 3 on overflow, 4 on an arithmetic error,
/// 5 when fuel or the heap runs out, 6 when an answer can't be printed, 7 on
/// a machine error; the answers found before a stop are already printed.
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
    // Every answer, or the first one only.
    let all: bool = ~w;
    let mut any = false;
    let mut found = m.run(&prog, ~d, &query);
    loop {
        match found {
            Ok(true) => any = true,
            Ok(false) => break,
            Err(stop) => {
                let (code, message) = stop_report(&stop);
                eprintln!(\"{}\", message);
                std::process::exit(code);
            }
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
        if !all {
            break;
        }
        found = m.redo(&prog);
    }
    if !any {
        println!(\"false.\");
    }
}
", [Name/Arity, Usage, NArgs, NIn, Usage, NA, NX, Fuel, Heap, ArgCode, OutText, All, Entry]).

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
