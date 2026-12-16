% reranker_reference.pl - evaluate a re-ranker spec exactly in SWI-Prolog.
%
% The reference side of reranker_spec.pl, in the manner of
% src/unifyweaver/targets/declarative_model_spec.pl: the spec is read as
% a clause list, checked, asserted into a fresh module next to the data,
% and evaluated. Violations raise errors; nothing is repaired.
%
%   rr_read_spec(+File, -Clauses)
%   rr_apply_variant(+Clauses0, +Changes, -Clauses)
%       Changes: setting(Name, Value)   a setting, or a parameter's init
%                leak(Kind), readout(Kind, Prior), combine(...), hop(...),
%                standardize(Feature, Mean, Sd), objective(...)
%   rr_instantiate(+Clauses, +DataModule, -Module)
%       DataModule supplies parent/2, item_count/2 and optionally
%       extra_edge/2.
%   rr_network(+Module, -Network)       conductances and leaks, normalized
%   rr_logits(+Module, +Network, +Q, -Logits)
%       Q and Logits are lists in folder order (rr_folders/2). Rank by
%       Logits.
%   rr_loss(+Module, +Network, +Qs, +Targets, -Loss)
%
% Solves: on a tree, one pass up and one pass down (exact). With
% extra_edge/2 facts, dense elimination (exact, small graphs only).

:- module(reranker_reference, [
    rr_read_spec/2,
    rr_apply_variant/3,
    rr_instantiate/3,
    rr_folders/2,
    rr_network/2,
    rr_logits/4,
    rr_loss/5
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(library(assoc)).
:- use_module(library(yall)).
:- use_module(library(ordsets)).

% ---------------------------------------------------------------------------
% Reading and changing a spec
% ---------------------------------------------------------------------------

rr_read_spec(File, Clauses) :-
    setup_call_cleanup(open(File, read, In), read_clauses(In, Clauses), close(In)).

read_clauses(In, Clauses) :-
    read_term(In, T, []),
    (   T == end_of_file -> Clauses = []
    ;   T = (:- _)       -> domain_error(spec_clause_not_directive, T)
    ;   Clauses = [T | Rest], read_clauses(In, Rest)
    ).

rr_apply_variant(Cs0, Changes, Cs) :-
    foldl(apply_change, Changes, Cs0, Cs).

apply_change(setting(N, V), Cs0, Cs) :- !,
    must_be(number, V),
    (   selectchk(setting(N, _), Cs0, setting(N, V), Cs) -> true
    ;   selectchk(init(N, _), Cs0, init(N, V), Cs)       -> true
    ;   existence_error(setting_or_param, N)
    ).
apply_change(leak(K), Cs0, Cs) :- !,
    selectchk(reranker(S, leak(_), R), Cs0, reranker(S, leak(K), R), Cs).
apply_change(readout(K, P), Cs0, Cs) :- !,
    selectchk(reranker(S, L, readout(_, _)), Cs0, reranker(S, L, readout(K, P)), Cs).
apply_change(standardize(F, Mu, Sd), Cs0, Cs) :- !,
    selectchk(standardize(F, _, _), Cs0, standardize(F, Mu, Sd), Cs).
apply_change(C, Cs0, Cs) :-
    functor(C, Name, Arity), memberchk(Name/Arity, [combine/1, combine/2, hop/1, objective/1]), !,
    exclude({Name}/[X]>>( functor(X, Name, _) ), Cs0, Cs1),
    append(Cs1, [C], Cs).
apply_change(C, _, _) :-
    domain_error(spec_change, C).

% ---------------------------------------------------------------------------
% Instantiating
% ---------------------------------------------------------------------------

:- dynamic rr_counter/1.
rr_counter(0).

rr_instantiate(Clauses, Data, M) :-
    check_spec(Clauses),
    retract(rr_counter(I)), I1 is I + 1, assertz(rr_counter(I1)),
    format(atom(M), 'rr_spec_~d', [I1]),
    add_import_module(M, Data, start),
    graph_tables(Data, M),
    forall(member(C, Clauses), assertz(M:C)),
    member(Combine, Clauses), functor(Combine, combine, _), !,
    assertz(M:rr_combine(Combine)),
    % a parameter is read by setting/2 at its init value
    forall(member(param(N, _), Clauses),
           ( memberchk(init(N, V), Clauses), assertz(M:setting(N, V)) )).

check_spec(Clauses) :-
    findall(S-L-R, member(reranker(S, L, R), Clauses), Rs),
    (   Rs = [solve(leaky_laplacian)-leak(K)-readout(RK, P)] -> true
    ;   domain_error(one_reranker_declaration, Rs)
    ),
    (   member((leak_weight(K0, _, _) :- _), Clauses), K0 == K -> true
    ;   existence_error(leak_kind, K)
    ),
    (   member((readout(RK0, _, _, _) :- _), Clauses), RK0 == RK -> true
    ;   existence_error(readout_kind, RK)
    ),
    must_be(oneof([with_prior, no_prior]), P),
    (   memberchk(normalize(edge_weight, mean(_)), Clauses),
        memberchk(normalize(leak_weight, mean(_)), Clauses)
    ->  true
    ;   existence_error(declaration, normalize/2)
    ),
    forall(member(param(N, C), Clauses),
           (   must_be(oneof([nonneg, positive, signed]), C),
               (   memberchk(init(N, V), Clauses), number(V) -> true
               ;   existence_error(init, N)
               ),
               (   C == nonneg, V < 0 -> domain_error(nonneg(N), V)
               ;   C == positive, V =< 0 -> domain_error(positive(N), V)
               ;   true
               )
           )),
    findall(Cb, ( member(Cb, Clauses), functor(Cb, combine, _) ), Cbs),
    (   Cbs = [Combine] -> true ; domain_error(one_combine_declaration, Cbs) ),
    check_combine(Combine, Clauses).

check_combine(combine(laplace), _) :- !.
check_combine(combine(hop), Clauses) :- !, check_hop(Clauses).
check_combine(combine(softmax, Pairs), Clauses) :- !,
    must_be(list, Pairs),
    forall(member(Pr, Pairs),
           (   Pr = F-W, memberchk(F, [student, hop, laplace, prior]),
               memberchk(param(W, _), Clauses),
               memberchk(standardize(F, Mu, Sd), Clauses), number(Mu), number(Sd), Sd > 0
           ->  true
           ;   domain_error(softmax_feature_weight, Pr)
           )),
    (   memberchk(hop-_, Pairs) -> check_hop(Clauses) ; true ).
check_combine(C, _) :- domain_error(combine, C).

check_hop(Clauses) :-
    (   memberchk(hop(temperature(T)), Clauses), number(T), T > 0 -> true
    ;   existence_error(declaration, hop/1)
    ).

% degree/2, mean_square_degree/1, the processing order and the edge
% list are built once from the data and stored in the spec module.
graph_tables(Data, M) :-
    findall(C-P, Data:parent(C, P), CPs),
    (   CPs == [] -> existence_error(data, parent/2) ; true ),
    (   predicate_property(Data:extra_edge(_, _), defined)
    ->  findall(U-V, Data:extra_edge(U, V), Extra)
    ;   Extra = []
    ),
    pairs_keys_values(CPs, Cs, Ps),
    append(Cs, Ps, All), sort(All, Folders),
    sort(Cs, Children),
    ord_subtract(Folders, Children, Roots),
    (   Roots = [Root] -> true ; domain_error(one_root, Roots) ),
    length(Cs, NC), length(Children, NU),
    (   NC =:= NU -> true ; domain_error(one_parent_per_folder, CPs) ),
    forall(member(U-V, Extra),
           (   memberchk(U, Folders), memberchk(V, Folders), U \== V -> true
           ;   domain_error(extra_edge_between_folders, U-V)
           )),
    pairs_keys_values(Extra, EUs, EVs),
    append([All, EUs, EVs], Ends),
    msort(Ends, Sorted), clumped_(Sorted, Counts),           % occurrences = neighbours
    forall(member(F-N, Counts), assertz(M:degree(F, N))),
    foldl([_-N, S0, S]>>(S is S0 + N * N), Counts, 0, SS),
    length(Folders, NF),
    MSq is SS / NF,
    assertz(M:mean_square_degree(MSq)),
    list_to_assoc(CPs, ParentOf),
    maplist(depth_of(ParentOf), Folders, Depths),
    pairs_keys_values(DFs, Depths, Folders),
    msort(DFs, Shallow),                                     % root first
    pairs_values(Shallow, Order),
    (   Order = [Root | _] -> true ; domain_error(connected_tree, Order) ),
    assertz(M:rr_order(Order)),
    assertz(M:rr_folder_list(Folders)),
    append(CPs, Extra, Edges),
    assertz(M:rr_edges(Edges)),
    (   Extra == [] -> assertz(M:rr_is_tree(true)) ; assertz(M:rr_is_tree(false)) ).

clumped_([], []).
clumped_([K | T], [K-N | R]) :-
    take_same(T, K, 1, N, Rest),
    clumped_(Rest, R).

take_same([K1 | T], K, N0, N, Rest) :- K1 == K, !, N1 is N0 + 1, take_same(T, K, N1, N, Rest).
take_same(Rest, _, N, N, Rest).

depth_of(ParentOf, F, D) :- depth_of(ParentOf, F, 0, D).
depth_of(ParentOf, F, D0, D) :-
    (   get_assoc(F, ParentOf, P)
    ->  D1 is D0 + 1,
        (   D1 > 100000 -> domain_error(acyclic_tree, F) ; true ),
        depth_of(ParentOf, P, D1, D)
    ;   D = D0
    ).

rr_folders(M, Folders) :- M:rr_folder_list(Folders).

% ---------------------------------------------------------------------------
% The network: normalized conductances and leaks
% ---------------------------------------------------------------------------

%% rr_network(+M, -network(Cond, Leak)) is det.
%  Cond: list of edge(U, V, Conductance), tree edges first as
%        edge(Child, Parent, C). Leak: assoc Folder -> leak.
rr_network(M, network(Cond, Leak)) :-
    M:reranker(_, leak(Kind), _),
    M:rr_edges(Edges),
    findall(U-V-W, ( member(U-V, Edges), once(M:edge_weight(U, V, W)),
                     finite_pos(edge_weight(U, V), W) ),
            UVWs),
    M:normalize(edge_weight, mean(EM0)), target(M, EM0, EM),
    foldl([_-_-W, S0, S]>>(S is S0 + W), UVWs, 0.0, Sum),
    length(UVWs, NE),
    Factor is EM * NE / Sum,
    maplist({Factor}/[U-V-W, edge(U, V, W1)]>>(W1 is W * Factor), UVWs, Cond),
    rr_folders(M, Fs),
    findall(F-G, ( member(F, Fs), once(M:leak_weight(Kind, F, G)),
                   finite_pos(leak_weight(Kind, F), G) ),
            FGs),
    length(Fs, NF), length(FGs, NG),
    (   NF =:= NG -> true ; domain_error(leak_for_every_folder(Kind), NG/NF) ),
    M:normalize(leak_weight, mean(LM0)), target(M, LM0, LM),
    scale_to_mean(FGs, LM, FGn),
    list_to_assoc(FGn, Leak).

target(M, setting(N), V) :- !,
    (   M:setting(N, V) -> true ; existence_error(setting, N) ).
target(_, V, V) :- finite_pos(normalize_mean, V).

finite_pos(What, W) :-
    (   number(W), W > 0, W =:= W, W < inf -> true
    ;   domain_error(positive_finite(What), W)
    ).

scale_to_mean(KVs, Mean, Out) :-
    foldl([_-V, S0, S]>>(S is S0 + V), KVs, 0.0, Sum),
    length(KVs, N),
    Factor is Mean * N / Sum,
    maplist({Factor}/[K-V, K-V1]>>(V1 is V * Factor), KVs, Out).

% ---------------------------------------------------------------------------
% The solve
% ---------------------------------------------------------------------------

rr_voltages(M, Net, QA, VA) :-
    (   M:rr_is_tree(true) -> tree_voltages(M, Net, QA, VA)
    ;   dense_voltages(M, Net, QA, VA)
    ).

% On a tree, (L + diag(g)) V = q by eliminating leaves first:
%   a_f = g_f + sum of incident conductances - sum over children c_k^2 / a_k
%   b_f = q_f + sum over children c_k b_k / a_k
% then from the root down  V_f = (b_f + c_f V_parent) / a_f.
tree_voltages(M, network(Edges, Leak), QA, VA) :-
    M:rr_order(Order),
    reverse(Order, Deepest),
    findall(C-W, member(edge(C, _, W), Edges), CWs), list_to_assoc(CWs, Cond),
    findall(F-0.0, member(F, Order), Zero), list_to_assoc(Zero, Zeros),
    foldl(add_incident, Edges, Zeros, Inc),
    foldl({Leak, Inc}/[F, A0, A]>>( get_assoc(F, Leak, G), get_assoc(F, Inc, I),
                                    X is G + I, put_assoc(F, A0, X, A) ),
          Order, Zeros, A1),
    foldl(eliminate(M, Cond), Deepest, A1-QA, A2-B2),
    foldl(back_substitute(M, Cond, A2, B2), Order, Zeros, VA).

add_incident(edge(U, V, C), I0, I) :-
    get_assoc(U, I0, X0), X is X0 + C, put_assoc(U, I0, X, I1),
    get_assoc(V, I1, Y0), Y is Y0 + C, put_assoc(V, I1, Y, I).

eliminate(M, Cond, F, A0-B0, A-B) :-
    (   M:parent(F, P)
    ->  get_assoc(F, Cond, C), get_assoc(F, A0, AF), get_assoc(F, B0, BF),
        get_assoc(P, A0, AP0), AP is AP0 - C * C / AF, put_assoc(P, A0, AP, A),
        get_assoc(P, B0, BP0), BP is BP0 + C * BF / AF, put_assoc(P, B0, BP, B)
    ;   A = A0, B = B0
    ).

back_substitute(M, Cond, A, B, F, V0, V) :-
    get_assoc(F, A, AF), get_assoc(F, B, BF),
    (   M:parent(F, P)
    ->  get_assoc(F, Cond, C), get_assoc(P, V0, VP),
        X is (BF + C * VP) / AF
    ;   X is BF / AF
    ),
    put_assoc(F, V0, X, V).

% Any graph: dense Gaussian elimination without pivoting (the matrix is
% symmetric positive definite). Cubic, for small graphs only.
dense_voltages(M, network(Edges, Leak), QA, VA) :-
    rr_folders(M, Fs),
    length(Fs, N),
    (   N =< 600 -> true ; resource_error(dense_reference_solve(N)) ),
    numlist(1, N, Is), pairs_keys_values(FIs, Fs, Is), list_to_assoc(FIs, Index),
    N1 is N + 1,
    length(Rows, N),
    maplist({N1}/[Row]>>( functor(Row, r, N1), forall(between(1, N1, J), nb_setarg(J, Row, 0.0)) ),
            Rows),
    Mat =.. [m | Rows],
    forall(member(F, Fs),
           ( get_assoc(F, Index, I), get_assoc(F, Leak, G), get_assoc(F, QA, Q),
             arg(I, Mat, Row), nb_setarg(I, Row, G), nb_setarg(N1, Row, Q) )),
    forall(member(edge(U, V, C), Edges),
           ( get_assoc(U, Index, I), get_assoc(V, Index, J),
             add_to(Mat, I, I, C), add_to(Mat, J, J, C),
             MC is -C, add_to(Mat, I, J, MC), add_to(Mat, J, I, MC) )),
    forall(between(1, N, K),
           ( arg(K, Mat, RK), arg(K, RK, Pivot),
             K1 is K + 1,
             forall(between(K1, N, I),
                    ( arg(I, Mat, RI), arg(K, RI, X),
                      (   X =:= 0.0 -> true
                      ;   Fac is X / Pivot,
                          forall(between(K, N1, J),
                                 ( arg(J, RK, A), arg(J, RI, B0), B is B0 - Fac * A,
                                   nb_setarg(J, RI, B) ))
                      ) )) )),
    functor(Sol, s, N),
    forall(between(1, N, K0),
           ( K is N + 1 - K0, arg(K, Mat, RK), arg(N1, RK, Rhs),
             K1 is K + 1,
             aggregate_sum(K1, N, RK, Sol, Tail),
             arg(K, RK, Pivot), X is (Rhs - Tail) / Pivot, nb_setarg(K, Sol, X) )),
    findall(F-X, ( member(F, Fs), get_assoc(F, Index, I), arg(I, Sol, X) ), FXs),
    list_to_assoc(FXs, VA).

add_to(Mat, I, J, D) :-
    arg(I, Mat, Row), arg(J, Row, X0), X is X0 + D, nb_setarg(J, Row, X).

aggregate_sum(Lo, Hi, Row, Sol, Sum) :-
    (   Lo > Hi -> Sum = 0.0
    ;   numlist(Lo, Hi, Js),
        foldl({Row, Sol}/[J, S0, S]>>( arg(J, Row, A), arg(J, Sol, X), S is S0 + A * X ), Js, 0.0, Sum)
    ).

% ---------------------------------------------------------------------------
% The hop kernel (trees only)
% ---------------------------------------------------------------------------
% total(F) = sum over X of w(X) r^hops(X, F), by one pass up and one down.

tree_sum(M, R, WA, TA) :-
    M:rr_order(Order), reverse(Order, Deepest),
    foldl({M, R}/[F, D0, D]>>(   M:parent(F, P)
                             ->  get_assoc(F, D0, X), get_assoc(P, D0, Y0),
                                 Y is Y0 + R * X, put_assoc(P, D0, Y, D)
                             ;   D = D0
                             ), Deepest, WA, Down),
    foldl({M, R, Down}/[F, T0, T]>>( get_assoc(F, Down, DF),
                                     (   M:parent(F, P)
                                     ->  get_assoc(P, T0, TP),
                                         X is DF + R * (TP - R * DF)
                                     ;   X = DF
                                     ),
                                     put_assoc(F, T0, X, T) ), Order, Down, TA).

hop_scores(M, QA, HA) :-
    (   M:rr_is_tree(true) -> true ; domain_error(tree_for_the_hop_kernel, extra_edges) ),
    M:hop(temperature(T)),
    R is exp(-1 / T),
    rr_folders(M, Fs),
    findall(F-1.0, member(F, Fs), Ones), list_to_assoc(Ones, OA),
    tree_sum(M, R, OA, ZA),
    findall(F-W, ( member(F, Fs), get_assoc(F, QA, Q), get_assoc(F, ZA, Z), W is Q / Z ), FWs),
    list_to_assoc(FWs, WA),
    tree_sum(M, R, WA, HA).

% ---------------------------------------------------------------------------
% Scores, logits and the loss
% ---------------------------------------------------------------------------

laplace_scores(M, network(Edges, Leak), QA, LA) :-
    rr_voltages(M, network(Edges, Leak), QA, VA),
    M:reranker(_, _, readout(RK, Prior)),
    rr_folders(M, Fs),
    findall(F-S, ( member(F, Fs), get_assoc(F, VA, V), get_assoc(F, Leak, G),
                   once(M:readout(RK, V, G, S0)),
                   (   Prior == with_prior -> once(M:prior(F, P)), S is S0 * P ; S = S0 ) ),
            FSs),
    list_to_assoc(FSs, LA).

%% rr_logits(+M, +Network, +Q, -Logits) is det.
rr_logits(M, Net, Q, Logits) :-
    rr_folders(M, Fs),
    (   same_length(Fs, Q) -> true ; domain_error(one_score_per_folder, Q) ),
    pairs_keys_values(FQ, Fs, Q), list_to_assoc(FQ, QA),
    M:rr_combine(Combine),
    logits(Combine, M, Net, QA, Fs, Logits).

logits(combine(laplace), M, Net, QA, Fs, Logits) :-
    laplace_scores(M, Net, QA, LA),
    maplist({LA}/[F, L]>>( get_assoc(F, LA, S), safe_log(S, L) ), Fs, Logits).
logits(combine(hop), M, _, QA, Fs, Logits) :-
    hop_scores(M, QA, HA),
    maplist({HA}/[F, L]>>( get_assoc(F, HA, S), safe_log(S, L) ), Fs, Logits).
logits(combine(softmax, Pairs), M, Net, QA, Fs, Logits) :-
    maplist(feature(M, Net, QA, Fs), Pairs, Columns),
    maplist([_, 0.0]>>true, Fs, Zero),
    foldl([Col, Acc0, Acc]>>maplist([X, A0, A]>>(A is A0 + X), Col, Acc0, Acc),
          Columns, Zero, Logits).

% One weighted, standardized column per feature.
feature(M, Net, QA, Fs, Name-WName, Column) :-
    M:setting(WName, W),
    M:standardize(Name, Mu, Sd),
    feature_values(Name, M, Net, QA, Fs, Xs),
    maplist({W, Mu, Sd}/[X, Y]>>( safe_log(X, L), Y is W * (L - Mu) / Sd ), Xs, Column).

feature_values(student, _, _, QA, Fs, Xs) :-
    maplist({QA}/[F, X]>>get_assoc(F, QA, X), Fs, Xs).
feature_values(hop, M, _, QA, Fs, Xs) :-
    hop_scores(M, QA, HA), maplist({HA}/[F, X]>>get_assoc(F, HA, X), Fs, Xs).
feature_values(laplace, M, Net, QA, Fs, Xs) :-
    laplace_scores(M, Net, QA, LA), maplist({LA}/[F, X]>>get_assoc(F, LA, X), Fs, Xs).
feature_values(prior, M, _, _, Fs, Xs) :-
    maplist({M}/[F, X]>>once(M:prior(F, X)), Fs, Xs).

safe_log(S, L) :- L is log(max(S, 1.0e-30)).

%% rr_loss(+M, +Network, +Qs, +Targets, -Loss) is det.
%  Qs: one score list per item. Targets: the true folder of each item.
rr_loss(M, Net, Qs, Targets, Loss) :-
    M:objective(Objective),
    rr_folders(M, Fs),
    maplist({M, Net, Fs, Objective}/[Q, T, L]>>( rr_logits(M, Net, Q, Zs),
                                               item_loss(Objective, Fs, Zs, T, L) ),
            Qs, Targets, Ls),
    sum_list(Ls, Sum), length(Ls, N),
    Loss is Sum / N.

item_loss(margin(top(N), margin(Mg)), Fs, Zs, T, L) :-
    pairs_keys_values(FZ, Fs, Zs),
    selectchk(T-Own, FZ, Others),
    pairs_values(Others, Os),
    msort(Os, Asc), reverse(Asc, Desc),
    nth1(N, Desc, Nth),
    L is max(0.0, Mg + Nth - Own).
item_loss(cross_entropy, Fs, Zs, T, L) :-
    pairs_keys_values(FZ, Fs, Zs),
    memberchk(T-Own, FZ),
    max_list(Zs, Mx),
    foldl({Mx}/[Z, S0, S]>>(S is S0 + exp(Z - Mx)), Zs, 0.0, Sum),
    L is Mx + log(Sum) - Own.
