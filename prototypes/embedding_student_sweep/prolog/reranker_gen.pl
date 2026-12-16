% reranker_gen.pl - generate backend expressions from a re-ranker spec.
%
% Input: the clause list of reranker_spec.pl. Output: the source of a
% Python module for JAX or for PyTorch with
%   SPEC_HASH, BACKEND, LEAK, READOUT, PRIOR, SETTINGS, PARAMS,
%   COMBINE, STANDARDIZE, HOP_TEMPERATURE, OBJECTIVE, LEARNING_RATE
%   normalize_edge_mean(s), normalize_leak_mean(s)
%   edge_weight(s, n_u, n_v, mean_sq)
%   leak_weight_<kind>(s, n, k)          one per declared kind
%   readout_<kind>(s, v, g)              one per declared kind
%   prior(s, n)
% where s is the settings dict (run-time, so it can be differentiated),
% n are degrees, k item counts, v voltages and g leaks, as arrays.
%
% Only what depends on the spec is generated. The solve itself is the
% fixed kernel in reranker_runtime.py. Unsupported constructs raise
% errors.
%
%   swipl -q -g "main(jax)" -t halt reranker_gen.pl -- spec.pl > module.py

:- module(reranker_gen, [rr_gen_compile/3, main/1]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(yall)).
:- use_module(library(sha)).
:- use_module(reranker_reference, [rr_read_spec/2, rr_apply_variant/3]).

main(Backend) :-
    current_prolog_flag(argv, Argv),
    (   append(_, [File | Changes0], Argv), \+ sub_atom(File, 0, 1, _, '-'),
        exists_file(File)
    ->  true
    ;   domain_error(spec_file_argument, Argv)
    ),
    maplist([A, T]>>term_to_atom(T, A), Changes0, Changes),
    rr_read_spec(File, Cs0),
    rr_apply_variant(Cs0, Changes, Cs),
    rr_gen_compile(Cs, Backend, Source),
    write(Source).

%% rr_gen_compile(+Clauses, +Backend, -Source) is det.
rr_gen_compile(Clauses, Backend, Source) :-
    must_be(oneof([jax, torch]), Backend),
    (   member(reranker(solve(leaky_laplacian), leak(LK), readout(RK, Prior)), Clauses) -> true
    ;   existence_error(declaration, reranker/3)
    ),
    findall(N-V, member(setting(N, V), Clauses), Fixed),
    findall(p(N, V, C), ( member(param(N, C), Clauses), memberchk(init(N, V), Clauses) ), Params),
    findall(N-V, member(p(N, V, _), Params), Fitted),
    append(Fixed, Fitted, Settings),                  % a rule reads either with setting/2
    maplist([N-V]>>( atom(N), must_be(number, V) ), Settings),
    extras(Clauses, Params, Extras),
    rule(Clauses, edge_weight(U, V0, W), [degree(U)-n_u, degree(V0)-n_v, msq-mean_sq], W, Backend,
         Settings, EdgeExpr),
    findall(K-E, ( member((leak_weight(K, F, G) :- B), Clauses),
                   body_expr(B, [degree(F)-n, items(F)-k], G, Backend, Settings, E) ),
            Leaks),
    findall(K-E, ( member((readout(K, Vv, Gg, S) :- B), Clauses),
                   body_expr(B, [var(Vv)-v, var(Gg)-g], S, Backend, Settings, E) ),
            Readouts),
    rule(Clauses, prior(F2, P), [degree(F2)-n], P, Backend, Settings, PriorExpr),
    (   memberchk(LK-_, Leaks) -> true ; existence_error(leak_kind, LK) ),
    (   memberchk(RK-_, Readouts) -> true ; existence_error(readout_kind, RK) ),
    memberchk(normalize(edge_weight, mean(EM)), Clauses),
    memberchk(normalize(leak_weight, mean(LM)), Clauses),
    mean_text(EM, EMT), mean_text(LM, LMT),
    spec_hash(Clauses, Hash),
    with_output_to(string(Source),
        emit(Backend, Hash, LK, RK, Prior, Fixed, Params, Extras, EMT, LMT, EdgeExpr, Leaks, Readouts,
             PriorExpr)).

mean_text(setting(N), T) :- !, format(atom(T), 's["~w"]', [N]).
mean_text(V, T) :- number(V), F is float(V), format(atom(T), '~w', [F]).

spec_hash(Clauses, Hash) :-
    copy_term(Clauses, Cs), numbervars(Cs, 0, _),
    format(atom(Text), '~q', [Cs]),
    sha_hash(Text, Bytes, [algorithm(sha256)]),
    hash_atom(Bytes, Hash).

rule(Clauses, Head, Inputs, Out, Backend, Settings, Expr) :-
    functor(Head, Name, Arity),
    findall(Head-B, member((Head :- B), Clauses), HBs),
    (   HBs = [Head-Body] -> true ; domain_error(exactly_one_clause(Name/Arity), HBs) ),
    body_expr(Body, Inputs, Out, Backend, Settings, Expr).

% Inputs: what each supported body goal binds, as Key-PythonName.
body_expr(Body, Inputs, Out, Backend, Settings, Expr) :-
    conj_list(Body, Goals),
    (   append(Pre, [Last], Goals), Last = (O is E), O == Out -> true
    ;   domain_error(last_goal_is(Out), Body)
    ),
    var_inputs(Inputs, Env0),
    foldl(goal(Inputs, Settings), Pre, Env0, Env),
    translate(E, Env, Backend, Expr).

% Not findall/3: it would copy the variables.
var_inputs([], []).
var_inputs([var(X)-Py | T], [X-Py | R]) :- !, var_inputs(T, R).
var_inputs([_ | T], R) :- var_inputs(T, R).

conj_list((A, B), Gs) :- !, conj_list(A, Ga), conj_list(B, Gb), append(Ga, Gb, Gs).
conj_list(true, []) :- !.
conj_list(G, [G]).

goal(Inputs, _, degree(X, N), Env, [N-Py | Env]) :- !,
    (   member(degree(X0)-Py, Inputs), X0 == X -> true
    ;   domain_error(degree_of_a_head_variable, degree(X, N))
    ),
    fresh(N, Env).
goal(Inputs, _, item_count(X, K), Env, [K-Py | Env]) :- !,
    (   member(items(X0)-Py, Inputs), X0 == X -> true
    ;   domain_error(item_count_of_a_head_variable, item_count(X, K))
    ),
    fresh(K, Env).
goal(Inputs, _, mean_square_degree(M), Env, [M-Py | Env]) :- !,
    (   memberchk(msq-Py, Inputs) -> true ; domain_error(mean_square_degree_allowed_here, M) ),
    fresh(M, Env).
goal(_, Settings, setting(N, V), Env, [V-Py | Env]) :- !,
    (   atom(N), memberchk(N-_, Settings) -> true ; existence_error(setting, N) ),
    fresh(V, Env),
    format(atom(Py), 's["~w"]', [N]).
goal(_, _, G, _, _) :-
    domain_error(supported_body_goal, G).

fresh(X, Env) :-
    (   var(X), \+ ( member(Y-_, Env), Y == X ) -> true
    ;   domain_error(fresh_output_variable, X)
    ).

translate(E, Env, _, Py) :- var(E), !,
    (   member(V-P, Env), V == E -> Py = P
    ;   domain_error(expression_variable_bound_by_goal, E)
    ).
translate(E, _, _, Py) :- number(E), !,
    F is float(E), format(atom(Py), '~w', [F]).
translate(A + B, Env, Bk, Py) :- !, bin(A, '+', B, Env, Bk, Py).
translate(A - B, Env, Bk, Py) :- !, bin(A, '-', B, Env, Bk, Py).
translate(A * B, Env, Bk, Py) :- !, bin(A, '*', B, Env, Bk, Py).
translate(A / B, Env, Bk, Py) :- !, bin(A, '/', B, Env, Bk, Py).
translate(A ** B, Env, Bk, Py) :- !, bin(A, '**', B, Env, Bk, Py).
translate(-A, Env, Bk, Py) :- !,
    translate(A, Env, Bk, PA), format(atom(Py), '(-~w)', [PA]).
translate(E, Env, Bk, Py) :-
    E =.. [F, A], memberchk(F, [exp, log, sqrt]), !,
    translate(A, Env, Bk, PA), backend_prefix(Bk, Pre),
    format(atom(Py), '~w.~w(~w)', [Pre, F, PA]).
translate(E, _, _, _) :-
    domain_error(supported_expression, E).

bin(A, Op, B, Env, Bk, Py) :-
    translate(A, Env, Bk, PA), translate(B, Env, Bk, PB),
    format(atom(Py), '(~w ~w ~w)', [PA, Op, PB]).

backend_prefix(jax, jnp).
backend_prefix(torch, torch).

% Declarations that are passed through as data.
extras(Clauses, Params, extras(Combine, Std, HopT, Objective, LR)) :-
    (   member(C, Clauses), functor(C, combine, _) -> true ; existence_error(declaration, combine) ),
    combine_text(C, Params, Combine),
    findall(T, ( member(standardize(F, Mu, Sd), Clauses), number(Mu), number(Sd),
                 M1 is float(Mu), S1 is float(Sd),
                 format(atom(T), '"~w": (~w, ~w)', [F, M1, S1]) ), Ts),
    atomic_list_concat(Ts, ', ', Std),
    (   memberchk(hop(temperature(T0)), Clauses) -> HopT is float(T0) ; HopT = 'None' ),
    (   memberchk(objective(margin(top(N), margin(Mg))), Clauses), integer(N), number(Mg)
    ->  Mf is float(Mg), format(atom(Objective), '("margin", ~d, ~w)', [N, Mf])
    ;   memberchk(objective(cross_entropy), Clauses) -> Objective = '("cross_entropy",)'
    ;   memberchk(objective(O), Clauses) -> domain_error(supported_objective, O)
    ;   Objective = 'None'
    ),
    (   memberchk(optimizer(sgd, [learning_rate(L0)]), Clauses), number(L0), L0 > 0 -> LR is float(L0)
    ;   memberchk(optimizer(A, B), Clauses) -> domain_error(supported_optimizer, optimizer(A, B))
    ;   LR = 'None'
    ).

combine_text(combine(laplace), _, '"laplace"') :- !.
combine_text(combine(hop), _, '"hop"') :- !.
combine_text(combine(softmax, Pairs), Params, Text) :- !,
    maplist({Params}/[F-W, T]>>(   memberchk(F, [student, hop, laplace, prior]),
                                   memberchk(p(W, _, _), Params)
                               ->  format(atom(T), '("~w", "~w")', [F, W])
                               ;   domain_error(softmax_feature_weight, F-W)
                               ), Pairs, Ts),
    atomic_list_concat(Ts, ', ', Inner),
    format(atom(Text), '[~w]', [Inner]).
combine_text(C, _, _) :- domain_error(combine, C).

emit(Backend, Hash, LK, RK, Prior, Fixed, Params, extras(Combine, Std, HopT, Objective, LR), EMT, LMT,
     EdgeExpr, Leaks, Readouts, PriorExpr) :-
    format('# Generated by reranker_gen.pl from a declared Prolog spec.~n'),
    format('# Do not edit: change the spec and regenerate.~n'),
    (   Backend == jax -> format('import jax.numpy as jnp~n~n')
    ;   format('import torch~n~n')
    ),
    format('SPEC_HASH = "~w"~nBACKEND = "~w"~n', [Hash, Backend]),
    (   Prior == with_prior -> PriorPy = 'True' ; PriorPy = 'False' ),
    format('LEAK = "~w"~nREADOUT = "~w"~nPRIOR = ~w~n', [LK, RK, PriorPy]),
    format('COMBINE = ~w~nSTANDARDIZE = {~w}~nHOP_TEMPERATURE = ~w~n', [Combine, Std, HopT]),
    format('OBJECTIVE = ~w~nLEARNING_RATE = ~w~n', [Objective, LR]),
    format('# fixed numbers~nSETTINGS = {~n'),
    forall(member(N-V, Fixed), ( F is float(V), format('    "~w": ~w,~n', [N, F]) )),
    format('}~n# numbers that may be fitted: (name, init, constraint)~nPARAMS = [~n'),
    forall(member(p(N, V, C), Params), ( F is float(V), format('    ("~w", ~w, "~w"),~n', [N, F, C]) )),
    format(']~n~n~n'),
    format('def normalize_edge_mean(s):~n    return ~w~n~n~n', [EMT]),
    format('def normalize_leak_mean(s):~n    return ~w~n~n~n', [LMT]),
    format('def edge_weight(s, n_u, n_v, mean_sq):~n    return ~w~n~n~n', [EdgeExpr]),
    forall(member(K-E, Leaks),
           format('def leak_weight_~w(s, n, k):~n    return ~w + 0.0 * n~n~n~n', [K, E])),
    forall(member(K-E, Readouts),
           format('def readout_~w(s, v, g):~n    return ~w~n~n~n', [K, E])),
    format('def prior(s, n):~n    return ~w~n', [PriorExpr]).
