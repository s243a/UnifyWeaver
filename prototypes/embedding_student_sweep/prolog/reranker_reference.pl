% reranker_reference.pl - evaluate a re-ranker spec exactly in SWI-Prolog.
%
% The reference side of reranker_spec.pl, in the manner of
% src/unifyweaver/targets/declarative_model_spec.pl: the spec is read as
% a clause list, checked, asserted into a fresh module next to the data,
% and evaluated. Violations raise errors; nothing is repaired.
%
%   rr_read_spec(+File, -Clauses)
%   rr_apply_variant(+Clauses0, +Changes, -Clauses)
%       Changes: setting(Name, Value), leak(Kind), readout(Kind, Prior)
%   rr_instantiate(+Clauses, +DataModule, -Module)
%       DataModule supplies parent/2 and item_count/2.
%   rr_network(+Module, -Network)       conductances and leaks, normalized
%   rr_scores(+Module, +Network, +Q, -Scores)
%       Q and Scores are lists in folder order (rr_folders/2).

:- module(reranker_reference, [
    rr_read_spec/2,
    rr_apply_variant/3,
    rr_instantiate/3,
    rr_folders/2,
    rr_network/2,
    rr_voltages/4,
    rr_scores/4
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
    ;   existence_error(setting, N)
    ).
apply_change(leak(K), Cs0, Cs) :- !,
    selectchk(reranker(S, leak(_), R), Cs0, reranker(S, leak(K), R), Cs).
apply_change(readout(K, P), Cs0, Cs) :- !,
    selectchk(reranker(S, L, readout(_, _)), Cs0, reranker(S, L, readout(K, P)), Cs).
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
    tree_tables(Data, M),
    forall(member(C, Clauses), assertz(M:C)).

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
    ).

% degree/2 and mean_square_degree/1, and the processing order, are built
% once from parent/2 and stored in the spec module.
tree_tables(Data, M) :-
    findall(C-P, Data:parent(C, P), CPs),
    (   CPs == [] -> existence_error(data, parent/2) ; true ),
    pairs_keys_values(CPs, Cs, Ps),
    append(Cs, Ps, All), sort(All, Folders),
    sort(Cs, Children),
    ord_subtract(Folders, Children, Roots),
    (   Roots = [Root] -> true ; domain_error(one_root, Roots) ),
    length(Cs, NC), length(Children, NU),
    (   NC =:= NU -> true ; domain_error(one_parent_per_folder, CPs) ),
    msort(All, Sorted), clumped_counts(Sorted, Counts),      % occurrences = neighbours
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
    assertz(M:rr_folder_list(Folders)).

clumped_counts(Sorted, Counts) :-
    clumped_(Sorted, Counts).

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
%  Cond: assoc Child -> conductance of the edge to its parent.
%  Leak: assoc Folder -> leak.
rr_network(M, network(Cond, Leak)) :-
    M:reranker(_, leak(Kind), _),
    findall(C-W, ( M:parent(C, P), once(M:edge_weight(C, P, W)), finite_pos(edge_weight(C, P), W) ),
            CWs),
    M:normalize(edge_weight, mean(EM0)), target(M, EM0, EM),
    scale_to_mean(CWs, EM, CWn),
    list_to_assoc(CWn, Cond),
    rr_folders(M, Fs),
    findall(F-G, ( member(F, Fs), once(M:leak_weight(Kind, F, G)), finite_pos(leak_weight(Kind, F), G) ),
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
% The exact solve on the tree
% ---------------------------------------------------------------------------
% (L + diag(g)) V = q. Eliminating leaves first:
%   a_f = g_f + sum of incident conductances - sum over children c_k^2 / a_k
%   b_f = q_f + sum over children c_k b_k / a_k
% then from the root down  V_f = (b_f + c_f V_parent) / a_f.

%% rr_voltages(+M, +network(Cond, Leak), +Q-as-assoc, -V-as-assoc) is det.
rr_voltages(M, network(Cond, Leak), QA, VA) :-
    M:rr_order(Order),
    reverse(Order, Deepest),
    % a starts at leak + incident conductances; b at q
    findall(F-0.0, member(F, Order), Zero), list_to_assoc(Zero, Inc0),
    foldl(add_incident(M, Cond), Order, Inc0, Inc),
    foldl({Leak, Inc}/[F, A0, A]>>( get_assoc(F, Leak, G), get_assoc(F, Inc, I),
                                    X is G + I, put_assoc(F, A0, X, A) ),
          Order, Inc0, A1),
    foldl(eliminate(M, Cond), Deepest, A1-QA, A2-B2),
    foldl(back_substitute(M, Cond, A2, B2), Order, Inc0, VA).

add_incident(M, Cond, F, I0, I) :-
    (   M:parent(F, P)
    ->  get_assoc(F, Cond, C),
        get_assoc(F, I0, X0), X is X0 + C, put_assoc(F, I0, X, I1),
        get_assoc(P, I1, Y0), Y is Y0 + C, put_assoc(P, I1, Y, I)
    ;   I = I0
    ).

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

% ---------------------------------------------------------------------------
% Scores
% ---------------------------------------------------------------------------

%% rr_scores(+M, +Network, +Q, -Scores) is det.
%  Q and Scores are lists in the order of rr_folders/2.
rr_scores(M, network(Cond, Leak), Q, Scores) :-
    rr_folders(M, Fs),
    (   same_length(Fs, Q) -> true ; domain_error(one_score_per_folder, Q) ),
    pairs_keys_values(FQ, Fs, Q), list_to_assoc(FQ, QA),
    rr_voltages(M, network(Cond, Leak), QA, VA),
    M:reranker(_, _, readout(RK, Prior)),
    maplist(score(M, RK, Prior, Leak, VA), Fs, Scores).

score(M, RK, Prior, Leak, VA, F, S) :-
    get_assoc(F, VA, V), get_assoc(F, Leak, G),
    once(M:readout(RK, V, G, S0)),
    (   Prior == with_prior -> once(M:prior(F, P)), S is S0 * P ; S = S0 ).
