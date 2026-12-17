% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Exact checks of the soft-ancestry identity (src/unifyweaver/targets/
% soft_ancestry.pl), before any training.
%
%   swipl -q -g run_tests -t halt tests/test_soft_ancestry.pl
%   swipl -q -g "consult('tests/test_soft_ancestry.pl'), sa_report, halt."
%
% For a distribution p over nodes and mu = sum_v p_v M[v]:
%   E_p[dist(v, c)] - |M[c] - mu|^2 = sum_v p_v |M[v] - mu|^2
% for every candidate c, exactly (rational arithmetic). So the
% least-expected-distance pick and the nearest-to-mu pick are the same
% candidate under the same tie rule (least score, lowest ID). A forced
% one-hot p gives mu = M[v], whose distances are #4449's count-to-dot
% distances: checked against the counting spec and against the lowered
% tree_dist circuits (table and rowsum).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(aggregate)).
:- use_module(library(yall)).   % before the modules: catches undeclared lambda free variables
:- use_module('../src/unifyweaver/targets/soft_ancestry').
:- use_module('../src/unifyweaver/targets/wam_circuit_ancestry').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').

% ---------------------------------------------------------------------------
% Forests and distributions
% ---------------------------------------------------------------------------

%  hand: 1 <- 2 <- 4 <- 7, 1 <- 3, 5 <- 6 (two trees).
sa_forest(hand, F)    :- anc_forest_from_parents([0, 1, 1, 2, 0, 5, 4], F).
sa_forest(flat, F)    :- anc_gen_forest(6, 6, 0, 11, F).        % depth 0
sa_forest(uniform, F) :- anc_gen_forest(30, 2, 5, 3, uniform, F).
sa_forest(broom, F)   :- anc_gen_forest(25, 3, 6, 5, broom, F).
sa_forest(nearmax, F) :- anc_gen_forest(25, 1, 7, 9, nearmax, F).

sa_forest_names([hand, flat, uniform, broom, nearmax]).

lcg(S0, S) :- S is (1103515245 * S0 + 12345) mod 2147483648.

% Weights 0..9 from the high bits of the generator; Seed picks the draw.
weights([], S, S, []).
weights([V | Vs], S0, S, [V-W | Ws]) :-
    lcg(S0, S1),
    W is (S1 >> 16) mod 10,
    weights(Vs, S1, S, Ws).

normalize(VWs0, P) :-
    exclude([_-0]>>true, VWs0, VWs),
    (   VWs == []
    ->  VWs0 = [V | _], V = V0-_, P = [V0-1]
    ;   pairs_values(VWs, Ws),
        sum_list(Ws, T),
        maplist({T}/[V-W, V-Pv]>>(Pv is W rdiv T), VWs, P)
    ).

%% dist_case(+F, +Kind, +Seed, -P): an exact distribution over nodes.
%    soft    random weights on every node
%    sparse  random weights on three nodes
%    uniform 1/N on every node
%    pair    1/2 on each of two distinct nodes (a tie)
dist_case(F, soft, Seed, P) :-
    nodes(F, Vs), weights(Vs, Seed, _, VWs), normalize(VWs, P).
dist_case(F, sparse, Seed, P) :-
    nodes(F, Vs), length(Vs, N),
    lcg(Seed, S1), lcg(S1, S2), lcg(S2, S3),
    maplist({N, Vs}/[S, V]>>(I is (S >> 16) mod N, nth0(I, Vs, V)), [S1, S2, S3], Picked),
    sort(Picked, Some),
    weights(Some, S3, _, VWs0),
    maplist([V-W, V-W1]>>(W1 is W + 1), VWs0, VWs),
    normalize(VWs, P).
dist_case(F, uniform, _, P) :-
    nodes(F, Vs), length(Vs, N),
    maplist({N}/[V, V-Pv]>>(Pv is 1 rdiv N), Vs, P).
dist_case(F, pair, Seed, P) :-
    nodes(F, Vs), length(Vs, N), N >= 2,
    lcg(Seed, S1), lcg(S1, S2),
    I is (S1 >> 16) mod N,
    J0 is (S2 >> 16) mod (N - 1),
    ( J0 >= I -> J is J0 + 1 ; J = J0 ),
    nth0(I, Vs, A), nth0(J, Vs, B),
    msort([A-(1r2), B-(1r2)], P).

nodes(F, Vs) :- anc_forest_info(F, N, _, _), numlist(1, N, Vs).

% ---------------------------------------------------------------------------
% The identity, for one distribution
% ---------------------------------------------------------------------------

%% identity_case(+F, +P, -Result) is det.
%  Result = ok(NCandidates) or bad(Why).
identity_case(F, P, Result) :-
    sa_mu(F, P, Mu),
    sa_spread(F, P, Spread),
    nodes(F, Cs),
    findall(C-E-D,
            ( member(C, Cs),
              sa_expected_dist(F, P, C, E),
              sa_mu_sqdist(F, Mu, C, D) ),
            Rows),
    (   member(C-E-D, Rows), E - D =\= Spread
    ->  Result = bad(offset(C, E, D, Spread))
    ;   findall(C-E, member(C-E-_, Rows), CE),
        findall(C-D, member(C-_-D, Rows), CD),
        sa_pick(CE, PickE),
        sa_pick(CD, PickD),
        minimizers(CE, ME),
        minimizers(CD, MD),
        (   PickE =\= PickD -> Result = bad(pick(PickE, PickD))
        ;   ME \== MD      -> Result = bad(minimizers(ME, MD))
        ;   length(Cs, NC), Result = ok(NC)
        )
    ).

minimizers(CS, Ms) :-
    pairs_values(CS, Ss), min_list(Ss, Min),
    findall(C, member(C-Min, CS), Ms0), sort(Ms0, Ms).

% ---------------------------------------------------------------------------
% One-hot against #4449
% ---------------------------------------------------------------------------

circuit(Strategy, F, ctx(Decls, Compiled, State0)) :-
    anc_build_tables(F, Tables, _),
    anc_lower(Strategy, F, Decls, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    anc_init_state(Decls, Tables, State0).

run_dist(ctx(Decls, Compiled, State0), A, B, Out) :-
    anc_set_query(State0, B, 0, A, S1),
    anc_eval(Decls, Compiled, S1, S2),
    cir_get_status(S2, ok),
    anc_out(S2, Out).

%% one_hot_mismatches(+F, -Bad, -Checked)
%  For every node v and candidate c: mu of the one-hot p at v is M[v],
%  and |M[c] - mu|^2 = E = the counting spec = the table and rowsum
%  tree_dist circuits. Every one of the N^2 pairs yields a row: a pair
%  whose computation fails (e.g. a circuit call that does not end ok) is
%  a `failed` row and counts as a mismatch, so it can't silently vanish.
one_hot_mismatches(F, Bad, Checked) :-
    circuit(tree_dist(table), F, CT),
    circuit(tree_dist(rowsum), F, CR),
    nodes(F, Vs),
    findall(V-C-Ds,
            ( member(V, Vs), member(C, Vs), one_hot_row(F, CT, CR, V, C, Ds) ),
            Rows),
    length(Rows, Checked),
    include(bad_row, Rows, Bad).

one_hot_row(F, CT, CR, V, C, Ds) :-
    (   sa_mu(F, [V-1], Mu),
        sa_mu_sqdist(F, Mu, C, D),
        sa_expected_dist(F, [V-1], C, E),
        anc_spec_dist(F, V, C, S),
        run_dist(CT, C, V, T),
        run_dist(CR, C, V, R)
    ->  Ds = [D, E, S, T, R]
    ;   Ds = failed
    ).

bad_row(_-_-failed) :- !.
bad_row(_-_-[X | Xs]) :- member(Y, Xs), Y =\= X, !.

% ---------------------------------------------------------------------------
:- begin_tests(soft_ancestry_identity).
% ---------------------------------------------------------------------------

test(rows_are_sqdist_of_spec) :-
    forall(( sa_forest_names(Ns), member(Name, Ns), sa_forest(Name, F),
             nodes(F, Vs), member(A, Vs), member(B, Vs) ),
           ( sa_mu(F, [A-1], MuA),
             sa_mu_sqdist(F, MuA, B, D),
             anc_spec_dist(F, A, B, S),
             assertion(D =:= S) )).

test(identity_all_cases) :-
    forall(( sa_forest_names(Ns), member(Name, Ns), sa_forest(Name, F),
             member(Kind, [soft, sparse, uniform, pair]),
             between(1, 8, Seed) ),
           ( dist_case(F, Kind, Seed, P),
             identity_case(F, P, R),
             assertion(R = ok(_)) )).

test(one_hot_matches_count_to_dot) :-
    forall(( sa_forest_names(Ns), member(Name, Ns), sa_forest(Name, F) ),
           ( nodes(F, Vs), length(Vs, N),
             one_hot_mismatches(F, Bad, Checked),
             assertion(Checked =:= N * N),
             assertion(Bad == []) )).

% A pair whose computation failed is a mismatch, never a silent drop.
test(failed_pair_counts_as_mismatch) :-
    assertion(bad_row(1-2-failed)),
    assertion(\+ bad_row(1-2-[3, 3, 3, 3, 3])),
    assertion(bad_row(1-2-[3, 3, 3, 4, 3])).

% A tie (1/2 on each of two distinct nodes) is not an exact row: mu has
% 1/2 wherever the two rows differ, and the spread is dist(a, b) / 4.
test(pair_is_not_a_row) :-
    sa_forest(hand, F),
    sa_mu(F, [3-(1r2), 7-(1r2)], Mu),
    assertion(memberchk(1r2, Mu)),
    sa_spread(F, [3-(1r2), 7-(1r2)], S),
    anc_spec_dist(F, 3, 7, D),
    assertion(S =:= D rdiv 4).

test(hand_values) :-
    sa_forest(hand, F),
    sa_row(F, 7, R7), assertion(R7 == [0, 1, 2, 4, 7]),
    sa_row(F, 6, R6), assertion(R6 == [0, 5, 6]),
    P = [2-(1r4), 6-(3r4)],
    sa_expected_dist(F, P, 4, E),       % dist(2,4) = 1, dist(6,4) = 5
    assertion(E =:= 1r4 * 1 + 3r4 * 5).

test(sum_not_one, [throws(error(domain_error(probabilities_sum_to_1, 3r4), _))]) :-
    sa_forest(hand, F), sa_mu(F, [1-(1r2), 2-(1r4)], _).

test(duplicate_node, [throws(error(domain_error(unique_nodes, _), _))]) :-
    sa_forest(hand, F), sa_mu(F, [1-(1r2), 1-(1r2)], _).

test(float_probability, [throws(error(domain_error(nonnegative_rational, 0.5), _))]) :-
    sa_forest(hand, F), sa_mu(F, [1-0.5, 2-(1r2)], _).

test(none_is_not_a_node, [throws(error(domain_error(node_1_to_n, 0), _))]) :-
    sa_forest(hand, F), sa_row(F, 0, _).

test(pick_tie_rule) :-
    sa_pick([5-2, 3-1, 4-1, 9-7], C), assertion(C == 3).

:- end_tests(soft_ancestry_identity).

% ---------------------------------------------------------------------------
% Counts for the benchmark note
% ---------------------------------------------------------------------------

sa_report :-
    sa_forest_names(Ns),
    forall(member(Name, Ns),
           ( sa_forest(Name, F),
             anc_forest_info(F, N, D, _),
             aggregate_all(count,
                           ( member(Kind, [soft, sparse, uniform, pair]),
                             between(1, 8, Seed),
                             dist_case(F, Kind, Seed, P),
                             identity_case(F, P, ok(_)) ),
                           OkDists),
             aggregate_all(sum(NC),
                           ( member(Kind, [soft, sparse, uniform, pair]),
                             between(1, 8, Seed),
                             dist_case(F, Kind, Seed, P),
                             identity_case(F, P, ok(NC)) ),
                           Cands),
             one_hot_mismatches(F, Bad, Checked),
             length(Bad, NB),
             format("~w: N=~w depth=~w  identity ~w/32 distributions (~w candidate checks)  one-hot ~w pairs x 4 sources, ~w mismatches~n",
                    [Name, N, D, OkDists, Cands, Checked, NB]) )).
