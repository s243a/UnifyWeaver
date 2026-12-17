% array_gen.pl - lower the rules of a model spec to Python.
%
% Every rule becomes one function; every body goal becomes one line.
% The Python text is in template files (templates/array_*, loaded by
% gen_templates.pl); this file checks the spec, names the variables and
% resolves each goal to the ground term a template case matches.
% The generated module is the same for JAX and for PyTorch: each array
% goal is a call on a context K whose table of operations is chosen by
% the backend (array_runtime.py). Unsupported goals raise errors.
%
%   swipl -q -g main -t halt array_gen.pl -- model_spec.pl > model_gen.py
%
% Conventions of a spec rule: the last head argument is the result; the
% other variable arguments are inputs; an atom in the head (leak(uniform,
% G)) selects a clause and becomes part of the function's name.

:- module(array_gen, [ag_compile/2, ag_compile/3, ag_rule_name/2, ag_rule_text/3, main/0]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(yall)).
:- use_module(library(sha)).
:- use_module(gen_templates, [gt_render/3, gt_part/4, gt_stache/3]).

main :-
    current_prolog_flag(argv, Argv),
    (   append(_, [File], Argv), exists_file(File) -> true
    ;   domain_error(spec_file_argument, Argv)
    ),
    setup_call_cleanup(open(File, read, In), read_all(In, Cs), close(In)),
    ag_compile(Cs, Source),
    write(Source).

read_all(In, Cs) :-
    read_term(In, T, []),
    (   T == end_of_file -> Cs = [] ; Cs = [T | R], read_all(In, R) ).

ag_compile(Clauses, Source) :- ag_compile(Clauses, Clauses, Source).

%% ag_compile(+Spec, +Clauses, -Source)
%  Lowers Clauses; SPEC_HASH is of Spec. They differ only when some rules
%  of the spec are not lowered here (array_routes.pl).
ag_compile(Spec, Clauses, Source) :-
    findall(H-B, member((H :- B), Clauses), Rules),
    maplist([H-_, N]>>rule_name(H, N), Rules, Names),
    (   sort(Names, Sorted), length(Names, L), length(Sorted, L) -> true
    ;   domain_error(one_clause_per_rule_name, Names)
    ),
    check_shapes(Clauses, Rules, Shapes),
    copy_term(Spec, Cs), numbervars(Cs, 0, _),
    format(atom(Text), '~q', [Cs]),
    sha_hash(Text, Bytes, [algorithm(sha256)]), hash_atom(Bytes, Hash),
    % the module's lists, one line each from the parts library
    findall(T, ( member(setting(N, V), Clauses), F is float(V),
                 gt_part(array_parts, entry, [name=N, value=F], T) ), Settings),
    findall(T, ( member(param(N, Shape, C), Clauses),
                 must_be(oneof([signed, nonneg, unit_rows]), C), shape_text(Shape, Axes),
                 gt_part(array_parts, param, [name=N, axes=Axes, constraint=C], T) ), Params),
    findall(T, ( member(learning_rate(N, R), Clauses), F is float(R),
                 gt_part(array_parts, entry, [name=N, value=F], T) ), Rates),
    findall(T, ( member(N-S, Shapes), shape_text(S, St),
                 gt_part(array_parts, entry, [name=N, value=St], T) ), ShapeLines),
    (   memberchk(optimizer(O), Clauses) -> must_be(oneof([adam, sgd]), O) ; O = false ),
    (   memberchk(train(Tr), Clauses) -> true ; Tr = false ),
    findall(N-P, ( member(precision(N, P), Clauses), must_be(oneof([float32, float64]), P),
                   (   member(H-_, Rules), rule_name(H, N) -> true ; existence_error(rule_for_precision, N) ) ),
            Precisions),
    b_setval(ag_precisions, Precisions),
    maplist(rule_text(Rules), Rules, Functions),
    maplist([Ls, Joined]>>atomics_to_string(Ls, Joined),
            [Settings, Params, Rates, ShapeLines, Functions], [SettingsT, ParamsT, RatesT, ShapesT, FunctionsT]),
    gt_render(array_module,
              [spec_hash=Hash, settings=SettingsT, params=ParamsT, optimizer=O, learning_rates=RatesT,
               train=Tr, shapes=ShapesT, functions=FunctionsT], Source).

% leak(uniform, G) -> leak_uniform
rule_name(Head, Name) :-
    Head =.. [F | Args],
    include(atomic, Args, Atoms),
    atomic_list_concat([F | Atoms], '_', Name).

ag_rule_name(Head, Name) :- rule_name(Head, Name).

%% ag_rule_text(+Rules, +Rule, -Text): one rule (Head-Body) lowered, or the error that refuses it.
ag_rule_text(Rules, Rule, Text) :- rule_text(Rules, Rule, Text).

% One rule: its inputs are named a0, a1, ...; each body goal is resolved
% to a ground goal over Python names (resolve/5 below) and rendered as
% one statement by one of the templates/array_*.py.stache files.
rule_text(Rules, Head-Body, Text) :-
    rule_name(Head, Name),
    Head =.. [_ | Args],
    exclude(atomic, Args, Vars),
    (   append(Ins, [Out], Vars) -> true ; domain_error(rule_with_a_result, Head) ),
    foldl([V, E0-I0, [V-P | E0]-I1]>>( format(atom(P), 'a~d', [I0]), I1 is I0 + 1 ), Ins, []-0, Env0-_),
    reverse(Env0, InEnv),
    maplist([_-P, P]>>true, InEnv, InNames),
    atomic_list_concat(['K' | InNames], ', ', Sig),
    conj_list(Body, Goals),
    foldl(statement(Rules), Goals, Lines, Env0-0, Env-_),
    atomics_to_string(Lines, BodyText),
    lookup(Out, Env, OutPy),
    (   nb_current(ag_precisions, Ps), memberchk(Name-Precision, Ps)
    ->  gt_part(array_parts, function_at_precision,
                [name=Name, signature=Sig, result=OutPy, precision=Precision, body=BodyText], Text)
    ;   gt_part(array_parts, function, [name=Name, signature=Sig, result=OutPy, body=BodyText], Text)
    ).

statement(Rules, Goal, Line, S0, S) :-
    resolve(Rules, Goal, S0, S, Resolved),
    functor(Resolved, Kind, _),
    statement_template(Kind, Template),
    gt_stache(Template, [goal=Resolved], Line).

% The statement templates are split by kind of goal, a few cases each.
% (They read as one table, but a .stache file's rendering time grows
% steeply with its number of cases: 20 cases cost 8 ms a statement, 5
% cases 0.2 ms.)
statement_template(Kind, array_read)    :- memberchk(Kind, [setting, param, data, ones]), !.
statement_template(Kind, array_index)   :- memberchk(Kind, [gather, segment_sum, reduce, top_k]), !.
statement_template(Kind, array_call)    :- memberchk(Kind, [ew, array_op, kernel, rule]), !.
statement_template(Kind, array_control) :- memberchk(Kind, [sweep, pack, unpack, iterate, linear_solve, solve_cg]), !.

conj_list((A, B), Gs) :- !, conj_list(A, Ga), conj_list(B, Gb), append(Ga, Gb, Gs).
conj_list(G, [G]).

lookup(V, Env, Py) :-
    (   member(X-Py, Env), X == V -> true
    ;   domain_error(variable_bound_by_an_earlier_goal, V)
    ).

fresh(V, Env0-I0, [V-P | Env0]-I1, P) :-
    (   var(V), \+ ( member(X-_, Env0), X == V ) -> true
    ;   domain_error(fresh_result_variable, V)
    ),
    format(atom(P), 'v~d', [I0]), I1 is I0 + 1.

kernel_arg(index(N), _, Py) :- atom(N), !, format(atom(Py), '"~w"', [N]).
kernel_arg(A, Env, Py) :- arg_py(A, Env, Py).

% a scalar argument: a number, or a variable bound earlier
arg_py(A, _, Py) :- number(A), !, F is float(A), format(atom(Py), '~w', [F]).
arg_py(A, Env, Py) :- lookup(A, Env, Py).

args_py(Args, Env, Text) :-
    maplist({Env}/[A, P]>>arg_py(A, Env, P), Args, Ps), atomic_list_concat(Ps, ', ', Text).

known_rule(Rules, Role, Rule) :-
    (   atom(Rule), member(H-_, Rules), rule_name(H, Rule) -> true ; existence_error(Role, Rule) ).

%% resolve(+Rules, +Goal, +State0, -State, -Resolved)
%  Checks a body goal, names its results, and returns it ground: every
%  variable replaced by its Python name, every number by its text, every
%  argument list by its joined text. What Python each resolved goal
%  becomes is not said here; it is in the templates/array_*.py.stache files.
%  Short fragments (an elementwise expression, a quoted index name, one
%  sweep datum) are built here, where the term they come from is.
resolve(_, setting(N, V), S0, S, setting(N, P)) :- !, atom(N), fresh(V, S0, S, P).
resolve(_, param(N, V), S0, S, param(N, P)) :- !, atom(N), fresh(V, S0, S, P).
resolve(_, data(N, V), S0, S, data(N, P)) :- !, atom(N), fresh(V, S0, S, P).
resolve(_, ones(Axis, V), S0, S, ones(Axis, P)) :- !, atom(Axis), fresh(V, S0, S, P).
resolve(_, ew(Out, Expr), Env-I, S, ew(P, Py)) :- !,
    expr(Expr, Env, Py),
    fresh(Out, Env-I, S, P).
resolve(_, top_k(A, K, Vs, Is), Env-I, S, top_k(PA, PK, PV, PI)) :- !,
    lookup(A, Env, PA), arg_py(K, Env, PK),
    fresh(Vs, Env-I, S1, PV), fresh(Is, S1, S, PI).    % an unused result still gets a name
resolve(_, gather(A, index(N), Out), Env-I, S, gather(PA, index(N), P)) :- !, atom(N),
    lookup(A, Env, PA), fresh(Out, Env-I, S, P).
resolve(_, segment_sum(A, index(N), Out), Env-I, S, segment_sum(PA, index(N), P)) :- !, atom(N),
    lookup(A, Env, PA), fresh(Out, Env-I, S, P).
resolve(_, reduce(Op, A, Out), Env-I, S, reduce(Op, PA, P)) :- !,
    must_be(oneof([sum, mean, max, min, norm, logsumexp]), Op),
    lookup(A, Env, PA), fresh(Out, Env-I, S, P).
resolve(Rules, G, Env-I, S, sweep(Sweep, PS, Txt, Rule, P)) :-
    G =.. [Sweep, State, Data, Rule, Out], memberchk(Sweep, [sweep_up, sweep_down]), !,
    known_rule(Rules, sweep_rule, Rule),
    lookup(State, Env, PS),
    maplist({Env}/[D, Q]>>(   nonvar(D), D = node(X) -> lookup(X, Env, PX), format(atom(Q), '("node", ~w)', [PX])
                          ;   nonvar(D), D = edge(X) -> lookup(X, Env, PX), format(atom(Q), '("edge", ~w)', [PX])
                          ;   arg_py(D, Env, PX), format(atom(Q), '("value", ~w)', [PX])
                          ), Data, Ps),
    atomic_list_concat(Ps, ', ', Txt),
    fresh(Out, Env-I, S, P).
resolve(_, pack(List, Out), Env-I, S, pack(Txt, P)) :- !,
    maplist({Env}/[A, Q]>>lookup(A, Env, Q), List, Ps),
    atomic_list_concat(Ps, ', ', Txt),
    fresh(Out, Env-I, S, P).
resolve(_, unpack(St, List), Env-I, S, unpack(PS, Txt)) :- !,
    lookup(St, Env, PS),
    foldl([V, P, S0, S1]>>fresh(V, S0, S1, P), List, Ps, Env-I, S),
    atomic_list_concat(Ps, ', ', Txt).
resolve(Rules, iterate(Step, S0, Args, until(Stop, StopArgs), Max, Out), Env-I, S,
        iterate(Step, PS, T1, until(Stop, T2), Max, P)) :- !,
    known_rule(Rules, loop_rule, Step), known_rule(Rules, loop_rule, Stop),
    must_be(positive_integer, Max),
    lookup(S0, Env, PS),
    args_py(Args, Env, T1), args_py(StopArgs, Env, T2),
    fresh(Out, Env-I, S, P).
resolve(Rules, linear_solve(Op, OpArgs, Solver, B, Out), Env-I, S, linear_solve(Op, Txt, Solver, PB, P)) :- !,
    known_rule(Rules, solve_rule, Op), known_rule(Rules, solve_rule, Solver),
    args_py(OpArgs, Env, Txt),
    lookup(B, Env, PB),
    fresh(Out, Env-I, S, P).
resolve(Rules, solve_cg(Rule, Args, Diag, B, Out), Env-I, S, solve_cg(Rule, Txt, PD, PB, P)) :- !,
    known_rule(Rules, operator_rule, Rule),
    args_py(Args, Env, Txt),
    lookup(Diag, Env, PD), lookup(B, Env, PB),
    fresh(Out, Env-I, S, P).
resolve(_, kernel(Call, Out), Env-I, S, kernel(Name, Txt, P)) :- !,
    Call =.. [Name | Args],
    must_be(oneof([solve_leaky, hop, solve_leaky_graph]), Name),
    maplist({Env}/[A, Q]>>kernel_arg(A, Env, Q), Args, Ps),
    atomic_list_concat(Ps, ', ', Txt),
    fresh(Out, Env-I, S, P).
resolve(_, G, Env-I, S, array_op(F, Txt, P)) :-    % the remaining array goals: inputs, then one result
    G =.. [F | Args], length(Args, N),
    memberchk(F/N, [matmul_t/3, softmax/2, log_softmax/2, gather_rows/3, mix/3, take/3, mask_out/4,
                     strict_upper/2]), !,
    append(Ins, [Out], Args),
    args_py(Ins, Env, Txt),
    fresh(Out, Env-I, S, P).
resolve(Rules, G, Env-I, S, rule(Name, Txt, P)) :- % a call to another rule of the spec
    rule_name(G, Name),
    member(H-_, Rules), rule_name(H, Name), functor(H, _, A), functor(G, _, A), !,
    G =.. [_ | Args], exclude(atomic, Args, Vars),
    append(Ins, [Out], Vars),
    maplist({Env}/[V, Q]>>lookup(V, Env, Q), Ins, Ps),
    atomic_list_concat(['K' | Ps], ', ', Txt),
    fresh(Out, Env-I, S, P).
resolve(_, G, _, _, _) :-
    domain_error(supported_array_goal, G).

% An elementwise expression is a short nested fragment: it stays here,
% beside the term it is read from.
expr(E, Env, Py) :- var(E), !, lookup(E, Env, Py).
expr(E, _, Py) :- number(E), !, F is float(E), format(atom(Py), '~w', [F]).
expr(col(E), Env, Py) :- !, expr(E, Env, P), format(atom(Py), 'K.col(~w)', [P]).
expr(-A, Env, Py) :- !, expr(A, Env, P), format(atom(Py), '(-~w)', [P]).
expr(E, Env, Py) :- E =.. [F, A], memberchk(F, [exp, log, sqrt, positive]), !,
    expr(A, Env, P), format(atom(Py), 'K.~w(~w)', [F, P]).
expr(E, Env, Py) :- E =.. [F, A, B], memberchk(F-Fn, [max-maximum, min-minimum]), !,
    expr(A, Env, PA), expr(B, Env, PB), format(atom(Py), 'K.~w(~w, ~w)', [Fn, PA, PB]).
expr(E, Env, Py) :- E =.. [Op, A, B], memberchk(Op, [+, -, *, /, **]), !,
    expr(A, Env, PA), expr(B, Env, PB), format(atom(Py), '(~w ~w ~w)', [PA, Op, PB]).
expr(E, _, _) :- domain_error(elementwise_expression, E).

shape_text(Shape, T) :-
    maplist([A, Q]>>format(atom(Q), '"~w"', [A]), Shape, Qs),
    atomic_list_concat(Qs, ', ', Inner), format(atom(T), '[~w]', [Inner]).

% ---------------------------------------------------------------------------
% Static shapes
% ---------------------------------------------------------------------------
% A shape is a list of axis names ([] for a number). Two shapes combine
% as in the backends: aligned from the right, each pair equal or one of
% them the unit axis '1' (which col/1 adds). Every rule with a
% signature/2 is checked; rules it calls are checked with the shapes
% they are called with.

check_shapes(Clauses, Rules, Shapes) :-
    findall(N-S, ( member(signature(N, Ins), Clauses),
                   (   member(H-B, Rules), rule_name(H, N) -> true
                   ;   existence_error(rule_for_signature, N)
                   ),
                   rule_shape(Clauses, Rules, H, B, Ins, S) ),
            Shapes).

rule_shape(Clauses, Rules, Head, Body, InShapes, OutShape) :-
    copy_term(Head-Body, H-B),
    H =.. [_ | Args], exclude(atomic, Args, Vars),
    append(Ins, [Out], Vars),
    rule_name(H, Name),
    (   same_length(Ins, InShapes) -> true ; domain_error(signature_arity(Name), InShapes) ),
    maplist([V, S, V-S]>>true, Ins, InShapes, Env0),
    conj_list(B, Goals),
    foldl(goal_shape(Clauses, Rules, Name), Goals, Env0, Env),
    sh(Out, Env, OutShape).

sh(V, Env, S) :- ( member(X-S0, Env), X == V -> S = S0 ; domain_error(shape_of_bound_variable, V) ).

bad(Rule, Goal, Why) :-
    copy_term(Goal, G), numbervars(G, 0, _),
    format(atom(Msg), 'in ~w, goal ~q: ~w', [Rule, G, Why]),
    throw(error(shape_error(Msg), _)).

goal_shape(Cl, _, _, setting(N, V), E, [V-[] | E]) :- !, ( memberchk(setting(N, _), Cl) -> true ; existence_error(setting, N) ).
goal_shape(Cl, _, _, param(N, V), E, [V-S | E]) :- !, ( memberchk(param(N, S, _), Cl) -> true ; existence_error(param, N) ).
goal_shape(Cl, _, _, data(N, V), E, [V-S | E]) :- !, ( memberchk(data_shape(N, S), Cl) -> true ; existence_error(data_shape, N) ).
goal_shape(_, _, _, ones(A, V), E, [V-[A] | E]) :- !.
goal_shape(_, _, R, ew(Out, Expr), E, [Out-S | E]) :- !,
    catch(expr_shape(Expr, E, S), shape(Why), bad(R, ew(Out, Expr), Why)).
goal_shape(_, _, R, G, E, [C-S | E]) :- G = matmul_t(A, B, C), !,
    sh(A, E, SA), sh(B, E, SB),
    (   append(PA, [RA, D], SA), append(PB, [RB, D], SB), ( PA == PB ; PB == [] ) -> append(PA, [RA, RB], S)
    ;   bad(R, G, shapes_do_not_multiply(SA, SB))
    ).
goal_shape(_, _, R, G, E, [O-S | E]) :- G = reduce(_, A, O), !,
    sh(A, E, SA), ( append(S, [_], SA) -> true ; bad(R, G, nothing_to_reduce(SA)) ).
goal_shape(_, _, _, softmax(A, O), E, [O-S | E]) :- !, sh(A, E, S).
goal_shape(_, _, _, log_softmax(A, O), E, [O-S | E]) :- !, sh(A, E, S).
goal_shape(_, _, R, G, E, [Vs-S, Is-S | E]) :- G = top_k(A, _, Vs, Is), !,
    sh(A, E, SA), ( append(P, [_], SA) -> append(P, [k], S) ; bad(R, G, nothing_to_rank(SA)) ).
goal_shape(_, _, R, G, E, [O-S | E]) :- G = gather_rows(T, I, O), !,
    sh(T, E, ST), sh(I, E, SI),
    ( ST = [_, D] -> append(SI, [D], S) ; bad(R, G, table_must_have_two_axes(ST)) ).
goal_shape(_, _, R, G, E, [O-S | E]) :- G = mix(W, T, O), !,
    sh(W, E, SW), sh(T, E, ST),
    ( append(SW, [D], ST), append(P, [_], SW) -> append(P, [D], S) ; bad(R, G, weights_and_rows(SW, ST)) ).
goal_shape(_, _, R, G, E, [O-[B] | E]) :- G = take(A, I, O), !,
    sh(A, E, SA), sh(I, E, SI), ( SA = [B, _], SI = [B] -> true ; bad(R, G, one_index_per_row(SA, SI)) ).
goal_shape(_, _, R, G, E, [O-SA | E]) :- G = mask_out(A, I, _, O), !,
    sh(A, E, SA), sh(I, E, SI), ( SA = [B, _], SI = [B] -> true ; bad(R, G, one_index_per_row(SA, SI)) ).
goal_shape(_, _, R, G, E, [O-SA | E]) :- G = strict_upper(A, O), !,
    sh(A, E, SA), ( append(_, [N, N], SA) -> true ; bad(R, G, square_matrices(SA)) ).
goal_shape(Cl, _, R, G, E, [O-S | E]) :- G = gather(A, index(N), O), !,
    sh(A, E, SA), ( memberchk(index(N, From, To, _), Cl) -> true ; existence_error(index, N) ),
    ( append(P, [To], SA) -> append(P, [From], S) ; bad(R, G, last_axis_must_be(To, SA)) ).
goal_shape(Cl, _, R, G, E, [O-S | E]) :- G = segment_sum(A, index(N), O), !,
    sh(A, E, SA), ( memberchk(index(N, From, To, _), Cl) -> true ; existence_error(index, N) ),
    ( append(P, [From], SA) -> append(P, [To], S) ; bad(R, G, last_axis_must_be(From, SA)) ).
goal_shape(Cl, _, R, G, E, [O-SQ | E]) :- G = kernel(solve_leaky(C, L, Q), O), !,
    sh(C, E, SC), sh(L, E, SL), sh(Q, E, SQ),
    (   memberchk(tree(EA, CI, _), Cl), memberchk(index(CI, EA, FA, _), Cl),
        SC == [EA], SL == [FA], append(_, [FA], SQ) -> true
    ;   bad(R, G, kernel_shapes(SC, SL, SQ))
    ).
goal_shape(Cl, _, R, G, E, [O-SW | E]) :- G = kernel(hop(W, Rr), O), !,
    sh(W, E, SW), ( number(Rr) -> true ; sh(Rr, E, []) -> true ; bad(R, G, decay_must_be_a_number) ),
    (   memberchk(tree(EA, CI, _), Cl), memberchk(index(CI, EA, FA, _), Cl), append(_, [FA], SW) -> true
    ;   bad(R, G, kernel_shapes(SW))
    ).
goal_shape(Cl, _, R, G, E, [O-SQ | E]) :- G = kernel(solve_leaky_graph(C, L, Q, index(U), index(V)), O), !,
    sh(C, E, SC), sh(L, E, SL), sh(Q, E, SQ),
    (   memberchk(index(U, EA, FA, _), Cl), memberchk(index(V, EA, FA, _), Cl),
        SC == [EA], SL == [FA], append(_, [FA], SQ) -> true
    ;   bad(R, G, kernel_shapes(SC, SL, SQ))
    ).
goal_shape(Cl, Rules, R, G, E, [Out-SS | E]) :-
    G =.. [Sweep, State, Data, Rule, Out], memberchk(Sweep, [sweep_up, sweep_down]), !,
    sh(State, E, SS),
    (   memberchk(tree(EA, CI, _), Cl), memberchk(index(CI, EA, FA, _), Cl), append(Pre, [FA], SS) -> true
    ;   bad(R, G, state_must_end_in_the_folder_axis(SS))
    ),
    append(Pre, [level], SL),
    maplist({E, R, G, FA, EA}/[D, Sd]>>(
                (   nonvar(D), D = node(X) -> sh(X, E, SX), ( append(P1, [FA], SX) -> append(P1, [level], Sd)
                                                   ; bad(R, G, node_data_over_folders(SX)) )
                ;   nonvar(D), D = edge(X) -> sh(X, E, SX), ( append(P1, [EA], SX) -> append(P1, [level], Sd)
                                                   ; bad(R, G, edge_data_over_edges(SX)) )
                ;   number(D) -> Sd = []
                ;   sh(D, E, Sd)
                ) ), Data, DataShapes),
    (   member(H-B, Rules), rule_name(H, Rule) -> true ; existence_error(sweep_rule, Rule) ),
    rule_shape(Cl, Rules, H, B, [SL | DataShapes], SR),
    (   catch(broadcast(SL, SR, SL), _, fail) -> true ; bad(R, G, step_result_does_not_fit(SR, SL)) ).
goal_shape(_, _, _, pack(List, Out), E, [Out-packed(Ss) | E]) :- !,
    maplist({E}/[A, Sa]>>sh(A, E, Sa), List, Ss).
goal_shape(_, _, R, G, E, E1) :- G = unpack(St, List), !,
    sh(St, E, SS),
    (   SS = packed(Ss), same_length(Ss, List) -> true ; bad(R, G, not_a_packed_state_of_that_length(SS)) ),
    foldl([V, Sv, E0, [V-Sv | E0]]>>true, List, Ss, E, E1).
goal_shape(Cl, Rules, R, G, E, [Out-SS | E]) :-
    G = iterate(Step, S0, Args, until(Stop, StopArgs), _, Out), !,
    sh(S0, E, SS),
    arg_shapes(Args, E, As), arg_shapes(StopArgs, E, Bs),
    ( member(H1-B1, Rules), rule_name(H1, Step) -> true ; existence_error(loop_rule, Step) ),
    ( member(H2-B2, Rules), rule_name(H2, Stop) -> true ; existence_error(loop_rule, Stop) ),
    rule_shape(Cl, Rules, H1, B1, [SS | As], S1),
    (   S1 == SS -> true ; bad(R, G, step_must_return_the_shape_of_its_state(S1, SS)) ),
    rule_shape(Cl, Rules, H2, B2, [SS | Bs], S2),
    (   S2 == [] -> true ; bad(R, G, stop_rule_must_return_a_number(S2)) ).
goal_shape(Cl, Rules, R, G, E, [Out-SB | E]) :- G = linear_solve(Op, OpArgs, Solver, B, Out), !,
    sh(B, E, SB), arg_shapes(OpArgs, E, As),
    ( member(H1-B1, Rules), rule_name(H1, Op) -> true ; existence_error(solve_rule, Op) ),
    ( member(H2-B2, Rules), rule_name(H2, Solver) -> true ; existence_error(solve_rule, Solver) ),
    rule_shape(Cl, Rules, H1, B1, [SB | As], SY),
    (   SY == SB -> true ; bad(R, G, operator_result_must_match_its_input(SY, SB)) ),
    append(As, [SB], SolverIn),
    rule_shape(Cl, Rules, H2, B2, SolverIn, SX),
    (   SX == SB -> true ; bad(R, G, solver_result_must_match_the_right_hand_side(SX, SB)) ).
goal_shape(Cl, Rules, R, G, E, [Out-SB | E]) :- G = solve_cg(Rule, Args, Diag, B, Out), !,
    sh(B, E, SB), sh(Diag, E, SD),
    maplist({E}/[A, Sa]>>( number(A) -> Sa = [] ; sh(A, E, Sa) ), Args, ArgShapes),
    (   member(H-Bd, Rules), rule_name(H, Rule) -> true ; existence_error(operator_rule, Rule) ),
    rule_shape(Cl, Rules, H, Bd, [SB | ArgShapes], SY),
    (   SY == SB -> true ; bad(R, G, operator_result_must_match_its_input(SY, SB)) ),
    (   catch(broadcast(SB, SD, SB), _, fail) -> true ; bad(R, G, diagonal_does_not_fit(SD, SB)) ).
goal_shape(Cl, Rules, _, G, E, [Out-S | E]) :-          % a call to another rule
    rule_name(G, Name),
    member(H-B, Rules), rule_name(H, Name), functor(H, _, Ar), functor(G, _, Ar), !,
    G =.. [_ | Args], exclude(atomic, Args, Vars), append(Ins, [Out], Vars),
    maplist({E}/[V, Sv]>>sh(V, E, Sv), Ins, InShapes),
    rule_shape(Cl, Rules, H, B, InShapes, S).
goal_shape(_, _, R, G, _, _) :- bad(R, G, unsupported_goal).

arg_shapes(Args, E, Shapes) :-
    maplist({E}/[A, Sa]>>( number(A) -> Sa = [] ; sh(A, E, Sa) ), Args, Shapes).

expr_shape(X, E, S) :- var(X), !, sh(X, E, S).
expr_shape(X, _, []) :- number(X), !.
expr_shape(col(X), E, S) :- !, expr_shape(X, E, S0), append(S0, ['1'], S).
expr_shape(X, E, S) :- X =.. [_, A], !, expr_shape(A, E, S).
expr_shape(X, E, S) :- X =.. [_, A, B], !, expr_shape(A, E, SA), expr_shape(B, E, SB), broadcast(SA, SB, S).

broadcast(SA, SB, S) :-
    reverse(SA, RA), reverse(SB, RB),
    (   bc(RA, RB, RS) -> reverse(RS, S)
    ;   throw(shape(shapes_do_not_broadcast(SA, SB, 'a per-row vector must be written col(V)')))
    ).

bc([], B, B) :- !.
bc(A, [], A) :- !.
bc([X | A], [Y | B], [Z | C]) :- ( X == Y -> Z = X ; X == '1' -> Z = Y ; Y == '1' -> Z = X ), bc(A, B, C).
