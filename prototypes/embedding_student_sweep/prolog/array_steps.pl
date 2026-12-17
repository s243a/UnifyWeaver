% array_steps.pl - the array goals a model spec may call, evaluated in
% SWI-Prolog, and the loader that makes a spec runnable.
%
% Tier 2 of the lowering (see the README): each goal has one meaning
% here and one call in each backend (array_runtime.py). A model is a
% rule whose body is a chain of these goals; array_gen.pl lowers the
% same clause to Python.
%
% Arrays are nested lists of floats; the last axis is the one acted on.
%
%   as_load(+SpecFile, +DataModule, -Module)
%       DataModule supplies the axis predicates named by axis/2 and
%       param_value(Name, V), data_value(Name, V).
%   as_call(+Module, +Goal)             run a spec rule
%   as_export(+Module, +JsonFile)       axes, index relations and trees,
%                                       for the Python side to read
%
% Declarations in a spec:
%   axis(Name, Pred/Arity)              members in the order the data gives them
%   index(Name, FromAxis, ToAxis, arg(K))   From's members are pairs (Arity 2)
%   tree(EdgeAxis, ChildIndex, ParentIndex) names a tree for the kernels
%   setting(Name, Number)
%   param(Name, Shape, Constraint)      Shape is a list of axes; values are checked against it

:- module(array_steps, [
    as_load/3, as_call/2, as_export/2,
    ew/2, matmul_t/3, reduce/3, softmax/2, log_softmax/2, top_k/4,
    gather_rows/3, mix/3, take/3, mask_out/4, gather/3, segment_sum/3, strict_upper/2,
    sweep_up/4, sweep_down/4, solve_cg/5, pack/2, unpack/2, iterate/6, linear_solve/5,
    kernel/2, param/2, data/2, ones/2
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(library(yall)).
:- use_module(library(assoc)).

% ---------------------------------------------------------------------------
% Loading a spec
% ---------------------------------------------------------------------------

:- dynamic as_counter/1.
as_counter(0).

as_load(File, Data, M) :-
    setup_call_cleanup(open(File, read, In), read_all(In, Clauses), close(In)),
    retract(as_counter(I)), I1 is I + 1, assertz(as_counter(I1)),
    format(atom(M), 'as_spec_~d', [I1]),
    add_import_module(M, array_steps, start),
    forall(member(C, Clauses), assertz(M:C)),
    assertz(M:as_data_module(Data)),
    forall(M:axis(Name, P/A),
           ( axis_members(Data, P/A, Ms), assertz(M:as_axis(Name, Ms)) )),
    forall(M:index(Name, From, To, arg(K)),
           ( M:as_axis(From, Fs), M:as_axis(To, Ts),
             numlist_from(Ts, Ps), pairs_keys_values(TPs, Ts, Ps),
             list_to_assoc(TPs, Lookup),
             maplist({K, Lookup, Name}/[Pair, Pos]>>( pair_arg(K, Pair, X),
                                                     (   get_assoc(X, Lookup, Pos) -> true
                                                     ;   existence_error(index_target(Name), X)
                                                     ) ), Fs, Positions),
             assertz(M:as_index(Name, From, To, Positions)) )),
    forall(M:tree(EdgeAxis, ChildIx, ParentIx), build_tree(M, EdgeAxis, ChildIx, ParentIx)).

read_all(In, Cs) :-
    read_term(In, T, []),
    (   T == end_of_file -> Cs = []
    ;   T = (:- _) -> domain_error(spec_clause_not_directive, T)
    ;   Cs = [T | R], read_all(In, R)
    ).

axis_members(Data, P/1, Ms) :- !, G =.. [P, X], findall(X, Data:G, Ms).
axis_members(Data, P/2, Ms) :- !, G =.. [P, X, Y], findall(X-Y, Data:G, Ms).
axis_members(_, PA, _) :- domain_error(axis_predicate_arity_1_or_2, PA).

numlist_from(Ts, Ps) :- length(Ts, N), N1 is N - 1, numlist(0, N1, Ps).
pair_arg(1, X-_, X).
pair_arg(2, _-Y, Y).

% A tree for the kernels: 1-based child and parent positions per edge,
% the root, and the edges ordered deepest child first.
build_tree(M, EdgeAxis, ChildIx, ParentIx) :-
    M:as_index(ChildIx, EdgeAxis, FolderAxis, Cs),
    M:as_index(ParentIx, EdgeAxis, FolderAxis, Ps),
    M:as_axis(FolderAxis, Fs), length(Fs, N),
    length(Cs, NE),
    (   NE =:= N - 1 -> true ; domain_error(tree_edge_count(N), NE) ),
    functor(Par, p, N),
    forall(between(1, N, I), nb_setarg(I, Par, 0)),
    numlist(1, NE, Es),
    maplist([C0, P0, E, e(C, P, E)]>>( C is C0 + 1, P is P0 + 1 ), Cs, Ps, Es, Edges),
    forall(member(e(C, P, E), Edges), nb_setarg(C, Par, P-E)),
    findall(R, ( between(1, N, R), arg(R, Par, 0) ), Roots),
    (   Roots = [Root] -> true ; domain_error(one_root, Roots) ),
    findall(D-e(C, P, E), ( member(e(C, P, E), Edges), depth(Par, C, 0, D) ), DEs),
    msort(DEs, Shallow), pairs_values(Shallow, ShallowFirst),
    reverse(ShallowFirst, DeepFirst),
    assertz(M:as_tree(N, Root, DeepFirst, ShallowFirst)),
    % the level schedule of the sweeps: edges grouped by the child's depth, deepest first
    msort(DEs, ByDepth), group_levels(ByDepth, Levels0), reverse(Levels0, Levels),
    assertz(M:as_levels(EdgeAxis, Levels)).

group_levels([], []).
group_levels([D-E | T], [[E | Same] | Rest]) :-
    take_depth(T, D, Same, Other),
    group_levels(Other, Rest).

take_depth([D1-E | T], D, [E | Same], Other) :- D1 =:= D, !, take_depth(T, D, Same, Other).
take_depth(Other, _, [], Other).

depth(Par, C, D0, D) :-
    arg(C, Par, X),
    (   X == 0 -> D = D0
    ;   X = P-_, D1 is D0 + 1,
        (   D1 > 1000000 -> domain_error(acyclic_tree, C) ; true ),
        depth(Par, P, D1, D)
    ).

%% as_call(+M, +Goal) is det.
as_call(M, Goal) :-
    b_setval(as_module, M),
    once(M:Goal).

current(M) :- b_getval(as_module, M).

%% as_export(+M, +File) is det.
%  The order of every axis and the positions of every index relation, as
%  JSON. The Python side reads this and builds no ordering of its own.
as_export(M, File) :-
    setup_call_cleanup(open(File, write, Out),
        (   format(Out, '{"axes": {', []),
            findall(N-L, ( M:as_axis(N, Ms), length(Ms, L) ), NLs),
            write_items(Out, NLs, [N-L]>>format(Out, '"~w": ~d', [N, L])),
            format(Out, '}, "members": {', []),
            findall(N-Ms, ( M:axis(N, _/1), M:as_axis(N, Ms) ), NMs),
            write_items(Out, NMs, [N-Ms]>>( maplist([X, Y]>>(   number(X) -> Y = X
                                                           ;   format(atom(Y), '"~w"', [X]) ), Ms, Qs),
                                            atomic_list_concat(Qs, ', ', Txt),
                                            format(Out, '"~w": [~w]', [N, Txt]) )),
            format(Out, '}, "index": {', []),
            findall(i(N, F, T, Ps), M:as_index(N, F, T, Ps), Is),
            write_items(Out, Is, [i(N, F, T, Ps)]>>(
                atomic_list_concat(Ps, ', ', Txt),
                format(Out, '"~w": {"from": "~w", "to": "~w", "positions": [~w]}', [N, F, T, Txt]) )),
            format(Out, '}, "trees": [', []),
            findall(t(E, C, P), M:tree(E, C, P), Ts),
            write_items(Out, Ts, [t(E, C, P)]>>(
                M:as_levels(E, Levels),
                maplist([Lv, T1]>>( maplist([e(_, _, Ep), E0]>>(E0 is Ep - 1), Lv, E0s),
                                    atomic_list_concat(E0s, ', ', T0), format(atom(T1), '[~w]', [T0]) ),
                        Levels, LTs),
                atomic_list_concat(LTs, ', ', LevelsTxt),
                format(Out, '{"edge_axis": "~w", "child": "~w", "parent": "~w", "levels": [~w]}',
                       [E, C, P, LevelsTxt]) )),
            format(Out, '], "settings": {', []),
            findall(N-V, M:setting(N, V), NVs),
            write_items(Out, NVs, [N-V]>>( V1 is float(V), format(Out, '"~w": ~w', [N, V1]) )),
            format(Out, '}}~n', [])
        ),
        close(Out)).

write_items(_, [], _) :- !.
write_items(_, [X], G) :- !, call(G, X).
write_items(Out, [X | Xs], G) :- call(G, X), format(Out, ', ', []), write_items(Out, Xs, G).

% ---------------------------------------------------------------------------
% Where values come from
% ---------------------------------------------------------------------------

param(Name, V) :- current(M), M:as_data_module(D),
    (   D:param_value(Name, V) -> true ; existence_error(param_value, Name) ),
    (   catch(M:param(Name, Shape, _), _, fail)
    ->  shape_of(V, Dims), length(Shape, Rank), length(Dims, Got),
        (   Rank =:= Got -> true ; domain_error(param_rank(Name, Shape), Dims) ),
        forall(( nth0(I, Shape, Axis), nth0(I, Dims, Size), M:as_axis(Axis, Ms) ),
               ( length(Ms, Size) -> true ; domain_error(param_axis(Name, Axis), Size) ))
    ;   true
    ).

shape_of(X, []) :- number(X), !.
shape_of([X | Xs], [N | Rest]) :- length([X | Xs], N), shape_of(X, Rest).
data(Name, V) :- current(M), M:as_data_module(D),
    (   D:data_value(Name, V) -> true ; existence_error(data_value, Name) ).
ones(Axis, V) :- current(M), M:as_axis(Axis, Ms), maplist([_, 1.0]>>true, Ms, V).

% ---------------------------------------------------------------------------
% Elementwise
% ---------------------------------------------------------------------------

%% ew(-Out, +Expr) is det.
%  Arithmetic over arrays and numbers. A number broadcasts over anything;
%  a vector broadcasts over the rows of a matrix; col(V) is one number
%  per row.
ew(Out, Expr) :- ev(Expr, V), ( V = col(L) -> Out = L ; Out = V ).

ev(X, _) :- var(X), !, instantiation_error(X).
ev(X, X) :- number(X), !.
ev(X, X) :- is_list(X), !.
ev(col(E), col(V)) :- !, ev(E, V).
ev(-A, V) :- !, ev(A, VA), un(neg, VA, V).
ev(E, V) :- E =.. [F, A], memberchk(F, [exp, log, sqrt, positive]), !, ev(A, VA), un(F, VA, V).
ev(E, V) :- E =.. [F, A, B], memberchk(F, [+, -, *, /, **, max, min]), !,
    ev(A, VA), ev(B, VB), bin(F, VA, VB, V).
ev(E, _) :- domain_error(elementwise_expression, E).

un(F, X, Y) :- number(X), !, un1(F, X, Y).
un(F, col(X), col(Y)) :- !, un(F, X, Y).
un(F, X, Y) :- maplist(un(F), X, Y).

un1(neg, X, Y) :- Y is -X.
un1(exp, X, Y) :- Y is exp(X).
un1(log, X, Y) :- Y is log(X).
un1(sqrt, X, Y) :- Y is sqrt(X).
un1(positive, X, Y) :- ( X > 0 -> Y = 1.0 ; Y = 0.0 ).     % a 0/1 mask; no gradient

bin(F, A, B, C) :- number(A), number(B), !, bin1(F, A, B, C).
bin(F, col(A), col(B), col(C)) :- !, bin(F, A, B, C).
bin(F, col(A), B, C) :- !,                       % one number per row of B
    (   number(B) -> bin(F, A, B, C0), C = col(C0)
    ;   is_vector(A) -> maplist({F}/[S, Row, Out]>>bin(F, S, Row, Out), A, B, C)
    ;   maplist({F}/[SubA, Sub, Out]>>bin(F, col(SubA), Sub, Out), A, B, C)
    ).
bin(F, A, col(B), C) :- !,
    (   number(A) -> bin(F, A, B, C0), C = col(C0)
    ;   is_vector(B) -> maplist({F}/[Row, S, Out]>>bin(F, Row, S, Out), A, B, C)
    ;   maplist({F}/[Sub, SubB, Out]>>bin(F, Sub, col(SubB), Out), A, B, C)   % deeper: recurse
    ).
bin(F, A, B, C) :- number(A), !, maplist({F, A}/[Y, Z]>>bin(F, A, Y, Z), B, C).
bin(F, A, B, C) :- number(B), !, maplist({F, B}/[X, Z]>>bin(F, X, B, Z), A, C).
bin(F, A, B, C) :-
    A = [A1 | _], B = [B1 | _],
    (   is_list(A1), number(B1) -> maplist({F, B}/[Row, Out]>>bin(F, Row, B, Out), A, C)
    ;   number(A1), is_list(B1) -> maplist({F, A}/[Row, Out]>>bin(F, A, Row, Out), B, C)
    ;   same_length(A, B)      -> maplist(bin(F), A, B, C)
    ;   domain_error(broadcastable_shapes, F)
    ).

bin1(+, A, B, C) :- C is A + B.
bin1(-, A, B, C) :- C is A - B.
bin1(*, A, B, C) :- C is A * B.
bin1(/, A, B, C) :- C is A / B.
bin1(**, A, B, C) :- C is float(A) ** float(B).
bin1(max, A, B, C) :- C is max(A, B).
bin1(min, A, B, C) :- C is min(A, B).

% ---------------------------------------------------------------------------
% Whole-array steps
% ---------------------------------------------------------------------------

is_vector([X | _]) :- number(X).

%% matmul_t(+A, +B, -C): every row of A dotted with every row of B.
%  With a third, leading axis on both, item by item.
matmul_t(A, B, C) :-
    A = [A1 | _],
    (   is_vector(A1)
    ->  maplist({B}/[Ra, Rc]>>maplist({Ra}/[Rb, X]>>dot(Ra, Rb, X), B, Rc), A, C)
    ;   maplist(matmul_t, A, B, C)
    ).

%% strict_upper(+A, -Out): square matrices with the diagonal and everything below it set to 0.
strict_upper(A, Out) :-
    A = [A1 | _],
    (   is_vector(A1)
    ->  length(A, N), N1 is N - 1, numlist(0, N1, Is),
        maplist([Row, I, New]>>( length(Row, L), L1 is L - 1, numlist(0, L1, Js),
                                 maplist({I}/[X, J, Y]>>( J > I -> Y = X ; Y = 0.0 ), Row, Js, New) ),
                A, Is, Out)
    ;   maplist(strict_upper, A, Out)
    ).

dot(A, B, X) :- foldl([P, Q, S0, S]>>(S is S0 + P * Q), A, B, 0.0, X).

%% reduce(+Op, +A, -R): along the last axis.
reduce(Op, A, R) :-
    (   is_vector(A) -> reduce1(Op, A, R)
    ;   maplist(reduce(Op), A, R)
    ).

reduce1(sum, A, R) :- foldl([X, S0, S]>>(S is S0 + X), A, 0.0, R).
reduce1(mean, A, R) :- reduce1(sum, A, S), length(A, N), R is S / N.
reduce1(max, A, R) :- max_list(A, R).
reduce1(min, A, R) :- min_list(A, R).
reduce1(norm, A, R) :- foldl([X, S0, S]>>(S is S0 + X * X), A, 0.0, SS), R is sqrt(SS).
reduce1(logsumexp, A, R) :-
    max_list(A, M),
    foldl({M}/[X, S0, S]>>(S is S0 + exp(X - M)), A, 0.0, Sum),
    R is M + log(Sum).

softmax(A, S) :-
    (   is_vector(A)
    ->  reduce1(logsumexp, A, L), maplist({L}/[X, Y]>>(Y is exp(X - L)), A, S)
    ;   maplist(softmax, A, S)
    ).

log_softmax(A, S) :-
    (   is_vector(A)
    ->  reduce1(logsumexp, A, L), maplist({L}/[X, Y]>>(Y is X - L), A, S)
    ;   maplist(log_softmax, A, S)
    ).

%% top_k(+A, +K, -Values, -Indices): the K largest; ties to the lower index.
top_k(A, K0, Vs, Is) :-
    K is integer(K0),
    (   is_vector(A)
    ->  length(A, N), N1 is N - 1, numlist(0, N1, Ix),
        maplist([X, I, key(NX, I)-(X-I)]>>(NX is -X), A, Ix, Keyed),
        keysort(Keyed, Sorted),
        length(Top, K), append(Top, _, Sorted),
        pairs_values(Top, VIs), pairs_keys_values(VIs, Vs, Is)
    ;   maplist({K}/[Row, V, I]>>top_k(Row, K, V, I), A, Vs, Is)
    ).

%% gather_rows(+Table, +Indices, -Out): rows of Table picked by Indices.
gather_rows(Table, Idx, Out) :-
    T =.. [t | Table],
    pick_rows(T, Idx, Out).

pick_rows(T, I, Row) :- integer(I), !, J is I + 1, arg(J, T, Row).
pick_rows(T, Is, Out) :- maplist(pick_rows(T), Is, Out).

%% mix(+W, +T, -Out): per item, the sum over k of W[k] * T[k] (rows).
mix(W, T, Out) :-
    (   is_vector(W)
    ->  T = [R0 | _], maplist([_, 0.0]>>true, R0, Zero),
        foldl([Wk, Row, Acc0, Acc]>>maplist({Wk}/[X, A0, A1]>>(A1 is A0 + Wk * X), Row, Acc0, Acc),
              W, T, Zero, Out)
    ;   maplist(mix, W, T, Out)
    ).

%% take(+A, +I, -Out): one element per row.
take(A, I, Out) :- maplist([Row, J, X]>>nth0(J, Row, X), A, I, Out).

%% mask_out(+A, +I, +Value, -Out): row by row, element I replaced.
mask_out(A, I, V, Out) :-
    maplist({V}/[Row, J, New]>>( length(Pre, J), append(Pre, [_ | Post], Row),
                                 append(Pre, [V | Post], New) ), A, I, Out).

%% gather(+A, index(+Name), -Out): Out[..., e] = A[..., pos[e]].
gather(A, index(Name), Out) :-
    current(M), M:as_index(Name, _, _, Ps),
    gather_(A, Ps, Out).

gather_(A, Ps, Out) :-
    (   is_vector(A) -> T =.. [t | A], maplist({T}/[P, X]>>( J is P + 1, arg(J, T, X) ), Ps, Out)
    ;   maplist({Ps}/[Row, O]>>gather_(Row, Ps, O), A, Out)
    ).

%% segment_sum(+A, index(+Name), -Out): Out[..., t] = sum of A[..., e] with pos[e] = t.
segment_sum(A, index(Name), Out) :-
    current(M), M:as_index(Name, _, To, Ps), M:as_axis(To, Ts), length(Ts, N),
    segment_(A, Ps, N, Out).

segment_(A, Ps, N, Out) :-
    (   is_vector(A)
    ->  functor(Acc, s, N),
        forall(between(1, N, I), nb_setarg(I, Acc, 0.0)),
        pairs_keys_values(XPs, A, Ps),
        forall(member(X-P, XPs),
               ( J is P + 1, arg(J, Acc, S0), S is S0 + X, nb_setarg(J, Acc, S) )),
        Acc =.. [_ | Out]
    ;   maplist({Ps, N}/[Row, O]>>segment_(Row, Ps, N, O), A, Out)
    ).

% ---------------------------------------------------------------------------
% Sweeps over the levels of the declared tree
% ---------------------------------------------------------------------------
% sweep_up(+State0, +Data, +Rule, -State): deepest level first; for the
%   edges of a level, State[parent] += Rule(State[child], Data...).
% sweep_down(+State0, +Data, +Rule, -State): shallowest level first;
%   State[child] = Rule(State[parent], Data...).
% Data is a list of node(X) (over folders, taken at the level's
% children), edge(C) (over the tree's edges, taken at the level's edges)
% or a number. Rule is a rule of the spec, elementwise over one level.
% The state, and any node or edge array, may carry a leading item axis.

sweep_up(S0, Data, Rule, S) :- sweep(up, S0, Data, Rule, S).
sweep_down(S0, Data, Rule, S) :- sweep(down, S0, Data, Rule, S).

sweep(Dir, S0, Data, Rule, S) :-
    current(M), M:as_levels(_, Deep),
    (   Dir == up -> Levels = Deep ; reverse(Deep, Levels) ),
    (   is_vector(S0) -> maplist(as_term, Data, Terms), sweep1(Dir, M, Levels, Rule, Terms, S0, S)
    ;   length(S0, B), numlist(1, B, Is),
        maplist({Dir, M, Levels, Rule, Data}/[I, Row, Out]>>(
                    maplist(item_data(I), Data, Terms),
                    sweep1(Dir, M, Levels, Rule, Terms, Row, Out) ), Is, S0, S)
    ).

as_term(node(X), node(T)) :- !, T =.. [x | X].
as_term(edge(X), edge(T)) :- !, T =.. [x | X].
as_term(X, X) :- number(X).

item_data(I, node(X), node(T)) :- !, ( is_vector(X) -> R = X ; nth1(I, X, R) ), T =.. [x | R].
item_data(I, edge(X), edge(T)) :- !, ( is_vector(X) -> R = X ; nth1(I, X, R) ), T =.. [x | R].
item_data(_, X, X) :- number(X).

sweep1(Dir, M, Levels, Rule, Terms, S0, S) :-
    T =.. [s | S0],
    forall(member(Level, Levels),
           (   maplist([e(C, _, _), C]>>true, Level, Cs),
               maplist([e(_, P, _), P]>>true, Level, Ps),
               maplist([e(_, _, E), E]>>true, Level, Es),
               (   Dir == up -> From = Cs ; From = Ps ),
               maplist({T}/[I, X]>>arg(I, T, X), From, State),
               maplist(level_arg(Cs, Es), Terms, Args),
               append([State | Args], [Result], All), G =.. [Rule | All],
               once(M:G),
               (   number(Result) -> maplist({Result}/[_, R]>>(R = Result), Cs, Rs) ; Rs = Result ),
               (   Dir == up
               ->  forall(( nth1(K, Ps, P), nth1(K, Rs, R) ), ( arg(P, T, X0), X is X0 + R, nb_setarg(P, T, X) ))
               ;   forall(( nth1(K, Cs, C), nth1(K, Rs, R) ), nb_setarg(C, T, R))
               )
           )),
    T =.. [_ | S].

level_arg(Cs, _, node(T), Xs) :- !, maplist({T}/[I, X]>>arg(I, T, X), Cs, Xs).
level_arg(_, Es, edge(T), Xs) :- !, maplist({T}/[I, X]>>arg(I, T, X), Es, Xs).
level_arg(_, _, X, X).

% ---------------------------------------------------------------------------
% A declared loop, and a declared linear solve
% ---------------------------------------------------------------------------
%% pack(+Arrays, -State), unpack(+State, -Arrays): several arrays as one loop state.
pack(List, packed(List)) :- is_list(List).
unpack(packed(List), List).

%% iterate(+Step, +State0, +Args, until(+Stop, +StopArgs), +Max, -State)
%  State := Step(State, Args...) until Stop(State, StopArgs...) =< 0, at
%  most Max times. Step and Stop are rules of the spec.
iterate(Step, S0, Args, until(Stop, StopArgs), Max, S) :-
    current(M), iterate_(0, Max, M, Step, Args, Stop, StopArgs, S0, S).

iterate_(K, Max, M, Step, Args, Stop, StopArgs, S0, S) :-
    append([S0 | StopArgs], [Excess], SA), SG =.. [Stop | SA], once(M:SG),
    (   ( Excess =< 0 ; K >= Max ) -> S = S0
    ;   append([S0 | Args], [S1], TA), TG =.. [Step | TA], once(M:TG),
        K1 is K + 1,
        iterate_(K1, Max, M, Step, Args, Stop, StopArgs, S1, S)
    ).

%% linear_solve(+Operator, +OpArgs, +Solver, +B, -X)
%  X is what Solver(OpArgs..., B, X) computes, declared to solve
%  Operator(X, OpArgs...) = B for a symmetric operator. Here it only
%  runs the solver; the backends take the gradient from the declaration.
linear_solve(_Operator, OpArgs, Solver, B, X) :-
    current(M),
    append(OpArgs, [B, X], All), G =.. [Solver | All], once(M:G).

% ---------------------------------------------------------------------------
% Conjugate gradients over an operator given as a spec rule
% ---------------------------------------------------------------------------
%% solve_cg(+Rule, +Args, +Diagonal, +B, -X): X with Rule(X, Args..., Y), Y = B.
%  The operator must be symmetric positive definite; Diagonal is its
%  diagonal (the Jacobi preconditioner). B is one vector or a list of
%  them. Stops at a relative residual of 1e-13 or after 5000 steps.
solve_cg(Rule, Args, Diag, B, X) :-
    current(M),
    (   is_vector(B) -> cg_one(M, Rule, Args, Diag, B, X)
    ;   maplist(cg_one(M, Rule, Args, Diag), B, X)
    ).

cg_one(M, Rule, Args, Diag, B, X) :-
    maplist([_, 0.0]>>true, B, X0),
    maplist([Bi, Di, Zi]>>(Zi is Bi / Di), B, Diag, Z0),
    dot(B, Z0, RZ0), dot(B, B, BB),
    Tol is 1.0e-26 * BB,
    cg_loop(0, M, Rule, Args, Diag, Tol, X0, B, Z0, RZ0, X).

cg_loop(K, M, Rule, Args, Diag, Tol, X0, R0, P0, RZ0, X) :-
    dot(R0, R0, RR),
    (   ( RR =< Tol ; K >= 5000 ) -> X = X0
    ;   append([P0 | Args], [AP], All), G =.. [Rule | All], once(M:G),
        dot(P0, AP, PAP), Alpha is RZ0 / PAP,
        maplist({Alpha}/[Xi, Pi, Yi]>>(Yi is Xi + Alpha * Pi), X0, P0, X1),
        maplist({Alpha}/[Ri, Ai, Si]>>(Si is Ri - Alpha * Ai), R0, AP, R1),
        maplist([Ri, Di, Zi]>>(Zi is Ri / Di), R1, Diag, Z1),
        dot(R1, Z1, RZ1), Beta is RZ1 / RZ0,
        maplist({Beta}/[Zi, Pi, Qi]>>(Qi is Zi + Beta * Pi), Z1, P0, P1),
        K1 is K + 1,
        cg_loop(K1, M, Rule, Args, Diag, Tol, X1, R1, P1, RZ1, X)
    ).

% ---------------------------------------------------------------------------
% Named kernels (trees)
% ---------------------------------------------------------------------------

%% kernel(solve_leaky(+Cond, +Leak, +Q), -V): (L(Cond) + diag(Leak)) V = Q.
%  Cond over the tree's edge axis, Leak over its folder axis, Q one
%  vector or a list of them.
kernel(solve_leaky(Cond, Leak, Q), V) :- !,
    current(M), M:as_tree(N, Root, Deep, Shallow),
    CT =.. [c | Cond],
    functor(Inc, i, N), LT =.. [l | Leak],
    forall(between(1, N, I), ( arg(I, LT, G), nb_setarg(I, Inc, G) )),
    forall(member(e(C, P, E), Deep),
           ( arg(E, CT, W), arg(C, Inc, X0), X is X0 + W, nb_setarg(C, Inc, X),
             arg(P, Inc, Y0), Y is Y0 + W, nb_setarg(P, Inc, Y) )),
    (   is_vector(Q) -> solve_one(N, Root, Deep, Shallow, CT, Inc, Q, V)
    ;   maplist(solve_one(N, Root, Deep, Shallow, CT, Inc), Q, V)
    ).
%% kernel(hop(+W, +R), -H): H[f] = sum over x of W[x] R^hops(x, f).
kernel(hop(W, R), H) :- !,
    current(M), M:as_tree(N, _, Deep, Shallow),
    (   is_vector(W) -> hop_one(N, Deep, Shallow, R, W, H)
    ;   maplist(hop_one(N, Deep, Shallow, R), W, H)
    ).
%% kernel(solve_leaky_graph(+Cond, +Leak, +Q, index(+U), index(+V)), -X):
%  the same system on any graph given by an edge axis and its two index
%  relations. Dense elimination: exact, cubic, small graphs only.
kernel(solve_leaky_graph(Cond, Leak, Q, index(UN), index(VN)), X) :- !,
    current(M), M:as_index(UN, _, _, Us), M:as_index(VN, _, _, Vs),
    length(Leak, N),
    (   N =< 600 -> true ; resource_error(dense_reference_solve(N)) ),
    (   is_vector(Q) -> dense_one(N, Us, Vs, Cond, Leak, Q, X)
    ;   maplist(dense_one(N, Us, Vs, Cond, Leak), Q, X)
    ).
kernel(K, _) :- domain_error(named_kernel, K).

dense_one(N, Us, Vs, Cond, Leak, Q, X) :-
    N1 is N + 1,
    length(Rows, N),
    maplist({N1}/[Row]>>( functor(Row, r, N1), forall(between(1, N1, J), nb_setarg(J, Row, 0.0)) ), Rows),
    Mat =.. [m | Rows],
    numlist(1, N, Is),
    maplist({Mat, N1}/[I, G, B]>>( arg(I, Mat, Row), nb_setarg(I, Row, G), nb_setarg(N1, Row, B) ),
            Is, Leak, Q),
    maplist({Mat}/[U0, V0, C]>>( I is U0 + 1, J is V0 + 1, MC is -C,
                                 add_to(Mat, I, I, C), add_to(Mat, J, J, C),
                                 add_to(Mat, I, J, MC), add_to(Mat, J, I, MC) ), Us, Vs, Cond),
    forall(between(1, N, K),
           ( arg(K, Mat, RK), arg(K, RK, Pivot), K1 is K + 1,
             forall(between(K1, N, I),
                    ( arg(I, Mat, RI), arg(K, RI, Y),
                      (   Y =:= 0.0 -> true
                      ;   Fac is Y / Pivot,
                          forall(between(K, N1, J),
                                 ( arg(J, RK, A), arg(J, RI, B0), B is B0 - Fac * A, nb_setarg(J, RI, B) ))
                      ) )) )),
    functor(Sol, s, N),
    forall(between(1, N, K0),
           ( K is N + 1 - K0, arg(K, Mat, RK), arg(N1, RK, Rhs), K1 is K + 1,
             (   K1 > N -> Tail = 0.0
             ;   numlist(K1, N, Js),
                 foldl({RK, Sol}/[J, S0, S]>>( arg(J, RK, A), arg(J, Sol, Z), S is S0 + A * Z ), Js, 0.0, Tail)
             ),
             arg(K, RK, Pivot), Z1 is (Rhs - Tail) / Pivot, nb_setarg(K, Sol, Z1) )),
    Sol =.. [_ | X].

add_to(Mat, I, J, D) :-
    arg(I, Mat, Row), arg(J, Row, X0), X is X0 + D, nb_setarg(J, Row, X).

solve_one(N, Root, Deep, Shallow, CT, Inc, Q, V) :-
    duplicate_term(Inc, A), B =.. [b | Q],
    forall(member(e(C, P, E), Deep),
           ( arg(E, CT, W), arg(C, A, AC), arg(C, B, BC),
             arg(P, A, AP0), AP is AP0 - W * W / AC, nb_setarg(P, A, AP),
             arg(P, B, BP0), BP is BP0 + W * BC / AC, nb_setarg(P, B, BP) )),
    functor(VT, v, N),
    arg(Root, A, AR), arg(Root, B, BR), X0 is BR / AR, nb_setarg(Root, VT, X0),
    forall(member(e(C, P, E), Shallow),
           ( arg(E, CT, W), arg(C, A, AC), arg(C, B, BC), arg(P, VT, VP),
             X is (BC + W * VP) / AC, nb_setarg(C, VT, X) )),
    VT =.. [_ | V].

hop_one(N, Deep, Shallow, R, W, H) :-
    D =.. [d | W],
    forall(member(e(C, P, _), Deep),
           ( arg(C, D, X), arg(P, D, Y0), Y is Y0 + R * X, nb_setarg(P, D, Y) )),
    duplicate_term(D, T),
    forall(member(e(C, P, _), Shallow),
           ( arg(C, D, DC), arg(P, T, TP), X is DC + R * (TP - R * DC), nb_setarg(C, T, X) )),
    functor(T, _, N),
    T =.. [_ | H].
