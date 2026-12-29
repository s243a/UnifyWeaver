:- encoding(utf8).
% Usage: swipl -g run_random_tests -t halt tests/test_rattle_wam_random.pl
%
% A bounded, seeded comparison for the Rattle target's baseline WAM (stage 5,
% W3): small random programs, all answers, against two oracles. It leans on
% what fixed fixtures reach least: nested disjunctions, if-then-else, negations
% and cuts, with variables shared between branches.
%
% The verdict comes from an interpreter over the clause terms (interp_goal/2
% below), whose answers the WAM must give in full and in order, or up to the
% same arithmetic error. SWI-Prolog running the same clauses is the second
% oracle. Where SWI differs from the interpreter the program is still checked,
% and the difference is printed with SWI's version: SWI 9.0.4 has a fault of its
% own (swi_fault/1 below), and another version may have others or none.
% Programs that are skipped (a limit reached, a cyclic answer) are counted.
:- set_prolog_flag(encoding, utf8).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- consult('test_rattle_wam').

% random_batch(Seed, Count): one Rust build of Count programs from Seed. These
% two seeds were chosen because each also catches the unified branch maps that
% W3 fixed in wam_target.pl. They now exercise its branch initialisers directly.
random_batch(3, 150).
random_batch(6, 150).

random_fuel(3000000).
interp_limit(3000000).      % inferences, so a skip doesn't depend on the clock

%% ------------------------------------------------------------------
%% The generator. Its own generator of random numbers, so a seed gives the
%% same programs on every SWI version.
%% ------------------------------------------------------------------

seed_random(S) :- S1 is (S * 7919 + 17) mod 2147483648, nb_setval(rwr_state, S1).

rnd(N, K) :-
    nb_getval(rwr_state, S0),
    S is (S0 * 1103515245 + 12345) mod 2147483648,
    nb_setval(rwr_state, S),
    K is (S >> 12) mod N.

pick(L, X) :- length(L, N), rnd(N, K), nth0(K, L, X).

% Program P: predicates rwP_0 (facts) to rwP_3, each calling lower ones only.
program_name(P, Level, Name) :- format(atom(Name), 'rw~d_~d', [P, Level]).

random_program(P, Clauses) :-
    pick([2, 3, 4], NF),
    findall(C, ( between(1, NF, _), random_fact(P, C) ), Facts),
    findall(C, ( member(L, [1, 2, 3]), pick([1, 2, 3], N), between(1, N, _), random_rule(P, L, C) ), Rules),
    append(Facts, Rules, Clauses).

random_fact(P, (H :- true)) :-
    Vs = v(X, Y, _, _, _),
    pick([a, b, 1, 2, [], f(a), [a], X, f(X), [X|_]], A),
    pick([a, b, 1, X, f(b), [], Y], B),
    program_name(P, 0, N), H =.. [N, A, B],
    Vs = v(_, _, _, _, _).

random_rule(P, L, (H :- B)) :-
    Vs = v(_, _, _, _, _),
    random_term(1, Vs, A1), random_term(1, Vs, A2),
    program_name(P, L, N), H =.. [N, A1, A2],
    random_body(P, L, 3, Vs, B).

random_var(Vs, V) :- rnd(5, K), I is K + 1, arg(I, Vs, V).

random_term(D, Vs, T) :-
    rnd(100, R),
    (   R < 60 -> random_var(Vs, T)
    ;   ( R < 85 ; D =:= 0 ) -> pick([a, b, [], 1, 2], T)
    ;   D1 is D - 1, random_term(D1, Vs, T1), arg(1, Vs, X), arg(5, Vs, U),
        pick([f(T1), [T1], [T1|U], g(T1, X)], T)
    ).

random_body(P, L, D, Vs, B) :-
    pick([1, 1, 2, 2, 3], N),
    random_conjunction(N, P, L, D, Vs, B).

random_conjunction(1, P, L, D, Vs, G) :- !, random_goal(P, L, D, Vs, G).
random_conjunction(N, P, L, D, Vs, (G, C)) :-
    random_goal(P, L, D, Vs, G),
    N1 is N - 1, random_conjunction(N1, P, L, D, Vs, C).

random_goal(P, L, D, Vs, G) :-
    rnd(100, R),
    D1 is D - 1,
    (   D > 0, R < 13
    ->  random_body(P, L, D1, Vs, A), random_body(P, L, D1, Vs, B), random_body(P, L, D1, Vs, C), G = (A -> B ; C)
    ;   D > 0, R < 16
    ->  random_body(P, L, D1, Vs, A), random_body(P, L, D1, Vs, B), G = (A -> B)
    ;   D > 0, R < 30
    ->  random_body(P, L, D1, Vs, A), random_body(P, L, D1, Vs, B), G = (A ; B)
    ;   D > 0, R < 36
    ->  random_body(P, L, D1, Vs, A), G = (\+ A)
    ;   R < 40 -> G = !
    ;   R < 43 -> G = user:!
    ;   R < 45 -> pick([true, fail], G)
    ;   R < 47 -> random_compare(Vs, G)
    ;   R < 62 -> random_var(Vs, X), random_term(1, Vs, T), G = (X = T)
    ;   ( R < 80 ; L =:= 1 )
    ->  random_var(Vs, X), random_term(1, Vs, T), program_name(P, 0, N), G =.. [N, X, T]
    ;   L1 is L - 1, rnd(L1, K), Low is K + 1,
        random_var(Vs, X), random_term(1, Vs, T), program_name(P, Low, N), G =.. [N, X, T]
    ).

random_compare(Vs, G) :-
    random_var(Vs, X), random_var(Vs, Y),
    pick([X < 2, X =:= Y, X =\= 1, X >= Y, Y is X + 1], G).

%% ------------------------------------------------------------------
%% The interpreter. interp_body(G, R): R is true, or cut when backtracking
%% reaches a cut of G's own scope, which ends that scope.
%% ------------------------------------------------------------------

interp_goal(P, X-Y) :- program_name(P, 3, N), G =.. [N, X, Y], interp_call(G).

interp_call(H) :-
    clause(user:H, B),
    interp_body(B, R),
    ( R == cut -> !, fail ; true ).

interp_scope(G) :- interp_body(G, R), ( R == cut -> !, fail ; true ).

interp_body(user:G, R) :- !, interp_body(G, R).
interp_body(!, R) :- !, ( R = true ; R = cut ).
interp_body((A, B), R) :- !, interp_body(A, RA), ( RA == cut -> R = cut ; interp_body(B, R) ).
interp_body((C -> T ; E), R) :- !, ( interp_scope(C) -> interp_body(T, R) ; interp_body(E, R) ).
interp_body((A ; B), R) :- !, ( interp_body(A, R) ; interp_body(B, R) ).
interp_body((C -> T), R) :- !, ( interp_scope(C) -> interp_body(T, R) ).
interp_body(\+ C, true) :- !, \+ interp_scope(C).
interp_body(G, true) :- builtin_goal(G, Operands), !, maplist(no_list_operand, Operands), call(G).
interp_body(G, true) :- interp_call(G).

builtin_goal(true, []).
builtin_goal(fail, []).
builtin_goal(_ = _, []).
builtin_goal(X < Y, [X, Y]).
builtin_goal(X >= Y, [X, Y]).
builtin_goal(X =:= Y, [X, Y]).
builtin_goal(X =\= Y, [X, Y]).
builtin_goal(_ is X + _, [X]).     % the one form random_compare/2 makes

% The documented difference: SWI evaluates [X] as X, the WAM stops (exit 4).
no_list_operand(X) :-
    (   nonvar(X), X = [_|_]
    ->  throw(error(type_error(evaluable, '[|]'/2), context(system:(is)/2, _)))
    ;   true
    ).

%% ------------------------------------------------------------------
%% Comparison
%% ------------------------------------------------------------------

% oracle(+Goal, +X, +Y, -Result): answers(Texts, none | arith) or skip(Why).
oracle(Goal, X, Y, Result) :-
    Acc = acc([]),
    interp_limit(Max),
    catch(call_with_inference_limit(
              forall(Goal,
                     (   ( acyclic_term(X-Y) -> true ; throw(cyclic_answer) ),
                         format(string(T0), "~p~n~p", [X, Y]),
                         normalise_vars(T0, T),
                         arg(1, Acc, Ts), nb_setarg(1, Acc, [T|Ts])
                     )),
              Max, Lim),
          Error, true),
    arg(1, Acc, Rev), reverse(Rev, Answers),
    (   nonvar(Error)
    ->  (   Error = error(F, context(_, _)), ( F = type_error(_, _) ; F == instantiation_error )
        ->  Result = answers(Answers, arith)
        ;   Error == cyclic_answer -> Result = skip(cyclic_answer)
        ;   Result = answers(Answers, Error)
        )
    ;   Lim == inference_limit_exceeded -> Result = skip(limit)
    ;   Result = answers(Answers, none)
    ).

wam_result(Bin, P, Result) :-
    setenv('RW_CASE', P),
    run(Bin, [], Status, Out, _),
    Q = wam_query([], [1, 2]),
    (   Out == "" -> As = [] ; Out == "false." -> As = none
    ;   split_string(Out, "\n", "", Ls), answer_chunks(2, Ls, As)
    ),
    Q = wam_query(_, _),
    (   Status == exit(0), As == none -> Result = answers([], none)
    ;   Status == exit(0), As \== [] -> Result = answers(As, none)
    ;   Status == exit(4), As \== none -> Result = answers(As, arith)
    ;   Result = stopped(Status, As)
    ).

%% One Rust program per batch: the runtime once, and a module per random
%% program with its code, tables and main; RW_CASE picks one.
batch_source(Ps, Source) :-
    rattle_wam:rattle_wam_template_file(TF),
    read_file_to_string(TF, Runtime, []),
    maplist(program_module(Runtime), Ps, Mods),
    findall(Arm, ( member(P, Ps), format(string(Arm), "        \"~d\" => rw~d::main(),", [P, P]) ), Arms),
    atomic_list_concat(Mods, '\n', ModText),
    atomic_list_concat(Arms, '\n', ArmText),
    format(string(Source), "~s~n~w~nfn main() {~n    match std::env::var(\"RW_CASE\").unwrap().as_str() {~n~w~n        _ => {}~n    }~n}~n",
           [Runtime, ModText, ArmText]).

program_module(Runtime, P, Mod) :-
    program_name(P, 3, N), random_fuel(Fuel),
    wam_code(N/2, [wam_query([], [1, 2]), rattle_wam_answers(all), rattle_wam_fuel(Fuel)], Code),
    string_length(Runtime, RL),
    once(sub_string(Code, B, RL, _, Runtime)),
    S is B + RL, sub_string(Code, S, _, 0, Rest),
    once(sub_string(Rest, MB, _, MA, "\nfn main()")),
    sub_string(Rest, 0, MB, _, Pre), sub_string(Rest, _, MA, 0, Post),
    format(string(Mod), "mod rw~d {~nuse super::*;~n~s~npub fn main()~s~n}", [P, Pre, Post]).

define_program(P, Clauses) :-
    forall(between(0, 3, L), ( program_name(P, L, N), dynamic(user:N/2), functor(H, N, 2), retractall(user:H) )),
    forall(member(C, Clauses), assertz(user:C)).

run_batch(Seed, Count) :-
    format(atom(T), 'W3 random: the WAM gives every answer of ~d programs (seed ~d)', [Count, Seed]),
    seed_random(Seed),
    First is Seed * 1000, Last is First + Count - 1,
    numlist(First, Last, Ps),
    forall(member(P, Ps), ( random_program(P, Cs), define_program(P, Cs) )),
    batch_source(Ps, Source),
    checked_flags(CF),
    (   build(Source, ['-A', 'warnings'|CF], Bin)
    ->  findall(P-Kind, ( member(P, Ps), compare_program(Bin, P, Kind) ), Kinds),
        pairs_keys(Kinds, Judged),      % one verdict per program: none may drop out by failing
        findall(P, member(P-wrong, Kinds), Wrong),
        aggregate_all(count, member(_-many, Kinds), Many),
        aggregate_all(count, member(_-skipped, Kinds), Skipped),
        format('  seed ~d: ~d programs with two or more answers, ~d skipped~n', [Seed, Many, Skipped]),
        % The comparison must stay worth something: few skips, many lists.
        (   Judged == Ps, Wrong == [], Skipped * 20 =< Count, Many * 5 >= Count
        ->  pass(T) ; subtract(Ps, Judged, Missing), fail_test(T, wrong(Wrong)-no_verdict(Missing)-many(Many)-skipped(Skipped)) )
    ;   fail_test(T, rustc_failed)
    ).

compare_program(Bin, P, Kind) :-
    oracle(interp_goal(P, X-Y), X, Y, Want),
    (   Want = skip(Why)
    ->  format('  [SKIP] program ~d: ~w~n', [P, Why]), Kind = skipped
    ;   label_swi(P, Want),
        wam_result(Bin, P, Got),
        (   Got == Want
        ->  Want = answers(As, _), ( As = [_, _|_] -> Kind = many ; Kind = few )
        ;   format('  program ~d: want ~q~n    got ~q~n', [P, Want, Got]),
            forall(( between(0, 3, L), program_name(P, L, N), functor(H, N, 2), clause(user:H, B) ),
                   portray_clause((H :- B))),
            Kind = wrong
        )
    ).

label_swi(P, Want) :-
    program_name(P, 3, N), G =.. [N, X, Y],
    oracle(user:G, X, Y, Swi),
    (   Swi == Want -> true
    ;   current_prolog_flag(version, V),
        format('  [SWI DIFFERS] program ~d, SWI-Prolog version ~d: SWI ~q, interpreter ~q~n', [P, V, Swi, Want])
    ).

%% SWI-Prolog 9.0.4's own fault, in its smallest form: D is unset after the
%% branch that doesn't mention it, and the call succeeds, though q(D, D) can't
%% unify with q(0, 2). Compiled with this file, so SWI compiles it as usual.
%% The WAM and the interpreter must fail; what this SWI does is reported.
:- dynamic rw_fault_q/2.
rw_fault_q(0, 2).
swi_fault(_) :- ( D = 1 ; true ), rw_fault_q(D, D).
:- dynamic rw_fault/1.
rw_fault(_) :- ( D = 1 ; true ), rw_fault_q(D, D).

test_swi_fault :-
    T = 'W3 random: p(_) :- ( D = 1 ; true ), q(D, D) with q(0, 2) has no answer',
    current_prolog_flag(version, V),
    ( ( swi_fault(a) ; rw_fault(a) ) -> Swi = 'succeeds (its fault)' ; Swi = fails ),
    format('  SWI-Prolog version ~d ~w~n', [V, Swi]),
    wam_code(rw_fault/1, [wam_query([], []), rattle_wam_answers(all)], Code),
    checked_flags(CF),
    (   build(Code, CF, B), run(B, [], S, Out, _),
        S == exit(0), Out == "false.", \+ interp_call(rw_fault(a))
    ->  pass(T) ; fail_test(T, wrong) ).

run_random_tests :-
    retractall(wam_failed),
    test_swi_fault,
    forall(random_batch(Seed, Count), run_batch(Seed, Count)),
    ( wam_failed -> halt(1) ; true ).
