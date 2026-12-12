:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Exact parity + benchmark for the A15 ancestry kernels
% (src/unifyweaver/targets/wam_circuit_ancestry.pl). Every lowering is
% checked against the plain Prolog parent walk (anc_walk/4), including
% zero hops, roots, NONE, a depth-zero forest and hops past the jump
% table's range. category_ancestor/4 is not used or changed.
%
% Count-to-dot: the declarative counting spec (anc_spec_*) is checked
% against the LCA formula and BFS over the parent edges, and the
% count_dot/tree_dist lowerings are checked against the spec on every pair
% of nodes 0..N (NONE included) of every test forest.
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_ancestry.pl
%   swipl -q -g "consult('tests/test_wam_circuit_ancestry.pl'), \
%                run_ancestry_benchmark, halt." -t halt
%   swipl -q -g "consult('tests/test_wam_circuit_ancestry.pl'), \
%                dump_ancestry_numpy('/tmp/ancestry_cases.jsonl'), halt." -t halt
%   python3 benchmarks/wam_circuit_ancestry_numpy.py /tmp/ancestry_cases.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module('../src/unifyweaver/targets/wam_circuit_ancestry').
:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(aggregate)).

% =====================================================================
% Fixtures
% =====================================================================

%% test_forest(?Name, -Forest)
%  rand6: D=6, L=3 (hops 7 = inside the jump range but past D; 8 = past it)
%  seven: D=7, L=3 (2^L = D+1: the first hop past the range is D+1)
%  pow8:  D=8, L=4
%  flat:  depth-zero forest (every node a root, L=0, no jump tables)
%  hand:  1 <- 2 <- 4 <- 7, 1 <- 3, 5 <- 6   (D=3, L=2)
%  single: a single-node graph (N=1, D=0)
%  broom6: uneven depths (almost every node at depth 1, one spine to 6)
%  near6:  almost every node within 3 of the maximum depth 6
test_forest(rand6, F) :- anc_gen_forest(60, 3, 6, 11, F).
test_forest(seven, F) :- anc_gen_forest(40, 2, 7, 3, F).
test_forest(pow8, F)  :- anc_gen_forest(50, 2, 8, 5, F).
test_forest(flat, F)  :- anc_gen_forest(8, 1, 0, 1, F).
test_forest(hand, F)  :- anc_forest_from_parents([0, 1, 1, 2, 0, 5, 4], F).
test_forest(single, F) :- anc_forest_from_parents([0], F).
test_forest(broom6, F) :- anc_gen_forest(40, 3, 6, 5, broom, F).
test_forest(near6, F)  :- anc_gen_forest(40, 2, 6, 9, nearmax, F).

test_forest_names([rand6, seven, pow8, flat, hand, single, broom6, near6]).

%% test_hops(+Forest, -Hops): 0..D+2 plus the jump-range edges and two
%  far requests (2^24 is the largest exact-mode hop).
test_hops(F, Hops) :-
    anc_forest_info(F, _, D, L),
    DMax is D + 2,
    numlist(0, DMax, H0),
    R is 1 << L, R1 is R - 1, R2 is R + 1,
    anc_hop_grid_max(Far),
    append(H0, [R1, R, R2, 1000, Far], H1),
    sort(H1, Hops).

%% circuit(+Strategy, +Forest, -Ctx): lower, compile, load tables once.
circuit(Strategy, F, ctx(Decls, Compiled, State0)) :-
    anc_build_tables(F, Tables, _),
    anc_lower(Strategy, F, Decls, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    anc_init_state(Decls, Tables, State0).

run_circuit(ctx(Decls, Compiled, State0), Node, Hops, A, Out, Status) :-
    anc_set_query(State0, Node, Hops, A, S1),
    anc_eval(Decls, Compiled, S1, S2),
    anc_out(S2, Out),
    cir_get_status(S2, Status).

%% hop_mismatches(+Strategy, +Forest, -Bad): (node, hop) pairs where the
%  runtime-hop circuit disagrees with the walk or does not finish ok.
hop_mismatches(Strategy, F, Bad) :-
    circuit(Strategy, F, Ctx),
    anc_forest_info(F, N, _, _),
    test_hops(F, Hops),
    findall(V-I-Out-Expected-Status,
            (   between(0, N, V), member(I, Hops),
                run_circuit(Ctx, V, I, 0, Out, Status),
                anc_walk(F, V, I, Expected),
                ( Out =\= Expected ; Status \== ok )
            ),
            Bad).

%% fixed_mismatches(+Kind, +Forest, -Bad): Kind(I) compiled per hop.
fixed_mismatches(Kind, F, Bad) :-
    anc_forest_info(F, N, _, _),
    test_hops(F, Hops),
    findall(I-V-Out-Expected-Status,
            (   member(I, Hops),
                Strategy =.. [Kind, I],
                circuit(Strategy, F, Ctx),
                between(0, N, V),
                run_circuit(Ctx, V, 0, 0, Out, Status),
                anc_walk(F, V, I, Expected),
                ( Out =\= Expected ; Status \== ok )
            ),
            Bad).

%% pair_mismatches(+Strategy, +Forest, -Bad): every (A, V) in 0..N.
pair_mismatches(Strategy, F, Bad) :-
    circuit(Strategy, F, Ctx),
    anc_forest_info(F, N, _, _),
    findall(A-V-Out-Expected-Status,
            (   between(0, N, A), between(0, N, V),
                run_circuit(Ctx, V, 0, A, Out, Status),
                ( anc_walk_is_ancestor(F, A, V) -> Expected = 1 ; Expected = 0 ),
                ( Out =\= Expected ; Status \== ok )
            ),
            Bad).

metrics(Strategy, F, M) :-
    anc_lower(Strategy, F, Decls, Ops),
    anc_circuit_metrics(Decls, Ops, M).

popcount(0, 0) :- !.
popcount(X, C) :- X1 is X /\ (X - 1), popcount(X1, C0), C is C0 + 1.

% =====================================================================
% Tests
% =====================================================================

:- begin_tests(ancestry_oracle).

test(hand_forest_shape) :-
    test_forest(hand, F),
    anc_forest_info(F, N, D, L),
    assertion(N-D-L == 7-3-2).

test(zero_hops_is_self) :-
    test_forest(hand, F),
    forall(between(0, 7, V), (anc_walk(F, V, 0, A), assertion(A =:= V))).

test(chain_up_to_root_then_none) :-
    test_forest(hand, F),
    findall(A, (between(0, 5, I), anc_walk(F, 7, I, A)), As),
    assertion(As == [7, 4, 2, 1, 0, 0]).

test(roots_have_none_parent) :-
    test_forest(hand, F),
    forall(member(R, [1, 5]), (anc_walk(F, R, 1, A), assertion(A =:= 0))).

test(none_stays_none) :-
    test_forest(hand, F),
    anc_hop_grid_max(Far),
    forall(member(I, [1, 2, 3, Far]), (anc_walk(F, 0, I, A), assertion(A =:= 0))).

test(is_ancestor_or_self_never_none) :-
    test_forest(hand, F),
    assertion(anc_walk_is_ancestor(F, 1, 7)),
    assertion(anc_walk_is_ancestor(F, 7, 7)),
    assertion(\+ anc_walk_is_ancestor(F, 3, 7)),
    assertion(\+ anc_walk_is_ancestor(F, 5, 7)),
    assertion(\+ anc_walk_is_ancestor(F, 0, 7)),
    assertion(\+ anc_walk_is_ancestor(F, 7, 0)),
    assertion(\+ anc_walk_is_ancestor(F, 0, 0)).

test(non_topological_ids_rejected, [throws(error(domain_error(topological_parent(2), 3), _))]) :-
    anc_forest_from_parents([0, 3, 0], _).

%% An empty forest would leave the packed CSR array with no entries while
%  the CSR lookup for NONE still reads packed index 0, so it is rejected
%  rather than allowed to raise incomplete.
test(empty_forest_rejected, [throws(error(domain_error(nonempty_forest, []), _))]) :-
    anc_forest_from_parents([], _).

test(empty_generated_forest_rejected, [throws(error(domain_error(nonempty_forest, []), _))]) :-
    anc_gen_forest(0, 1, 3, 1, _).

:- end_tests(ancestry_oracle).

:- begin_tests(ancestry_tables).

test(table_sizes) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               anc_forest_info(F, N, D, L),
               anc_build_tables(F, T, _),
               length(T.chain, NC),
               length(T.jumps, NJ),
               assertion(NC =:= (N + 1) * (D + 1)),
               length(T.csr_off, NO), length(T.csr_chain, NK),
               anc_csr_size(F, NK0),
               assertion(NO =:= N + 2),
               assertion(NK =:= NK0),
               last(T.csr_off, LastOff), assertion(LastOff =:= NK),
               assertion(NJ =:= L),
               T.tin = [Tin0 | _], T.tout = [Tout0 | _],
               assertion(Tin0-Tout0 == 0-0)
           )).

test(depth_zero_forest_has_no_jump_tables) :-
    test_forest(flat, F),
    anc_forest_info(F, N, D, L),
    assertion(D-L == 0-0),
    anc_build_tables(F, T, _),
    assertion(T.jumps == []),
    numlist(0, N, Ids),
    assertion(T.chain == Ids).

test(host_lookups_match_walk) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               anc_build_tables(F, T, _),
               anc_host_tables(F, T, H),
               anc_forest_info(F, N, _, _),
               test_hops(F, Hops),
               forall(( between(0, N, V), member(I, Hops) ),
                      (   anc_walk(F, V, I, E),
                          anc_host_chain(H, V, I, C),
                          anc_host_lift(H, V, I, J),
                          anc_host_csr(H, V, I, K),
                          assertion(C-J-K == E-E-E)
                      )),
               forall(( between(0, N, A), between(0, N, V) ),
                      (   ( anc_walk_is_ancestor(F, A, V) -> E = y ; E = n ),
                          ( anc_host_interval(H, A, V) -> G = y ; G = n ),
                          assertion(G == E)
                      ))
           )).

:- end_tests(ancestry_tables).

:- begin_tests(ancestry_circuit_parity).

test(walk_runtime) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), hop_mismatches(walk_runtime, F, Bad),
             assertion(Name-Bad == Name-[]) )).

test(chain_runtime) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), hop_mismatches(chain_runtime, F, Bad),
             assertion(Name-Bad == Name-[]) )).

test(lift_runtime) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), hop_mismatches(lift_runtime, F, Bad),
             assertion(Name-Bad == Name-[]) )).

test(csr_runtime) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), hop_mismatches(csr_runtime, F, Bad),
             assertion(Name-Bad == Name-[]) )).

test(csr_fixed) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), fixed_mismatches(csr, F, Bad),
             assertion(Name-Bad == Name-[]) )).

%% CSR has no NONE padding: past a node's own depth the explicit check
%  must return NONE even though the packed array continues with the next
%  node's chain.
test(csr_past_node_depth_is_none) :-
    test_forest(hand, F),            % node 3 has depth 1; node 4 follows it
    circuit(csr_runtime, F, Ctx),
    run_circuit(Ctx, 3, 1, 0, A1, ok), assertion(A1 =:= 1),
    run_circuit(Ctx, 3, 2, 0, A2, ok), assertion(A2 =:= 0),
    run_circuit(Ctx, 7, 3, 0, A3, ok), assertion(A3 =:= 1),
    run_circuit(Ctx, 7, 4, 0, A4, ok), assertion(A4 =:= 0).

test(walk_fixed) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), fixed_mismatches(walk, F, Bad),
             assertion(Name-Bad == Name-[]) )).

test(chain_fixed) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), fixed_mismatches(chain, F, Bad),
             assertion(Name-Bad == Name-[]) )).

test(lift_fixed) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), fixed_mismatches(lift, F, Bad),
             assertion(Name-Bad == Name-[]) )).

%% The guard is what makes hop 2^L correct: its low L bits are all zero,
%  so without it every node would "reach" itself.
test(lift_guard_at_jump_range) :-
    forall(member(Name, [rand6, seven, pow8, hand, flat]),
           (   test_forest(Name, F),
               anc_forest_info(F, N, _, L),
               R is 1 << L,
               circuit(lift_runtime, F, Ctx),
               forall(between(1, N, V),
                      (   run_circuit(Ctx, V, R, 0, Out, ok),
                          assertion(Name-V-Out == Name-V-0)
                      ))
           )).

test(depth_zero_forest_all_strategies) :-
    test_forest(flat, F),
    anc_forest_info(F, N, _, _),
    forall(member(S, [walk_runtime, chain_runtime, csr_runtime, lift_runtime]),
           (   circuit(S, F, Ctx),
               forall(between(0, N, V),
                      (   run_circuit(Ctx, V, 0, 0, O0, ok),
                          run_circuit(Ctx, V, 1, 0, O1, ok),
                          assertion(S-O0-O1 == S-V-0)
                      ))
           )).

test(interval_is_ancestor) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), pair_mismatches(interval, F, Bad),
             assertion(Name-Bad == Name-[]) )).

test(walk_is_ancestor) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           ( test_forest(Name, F), pair_mismatches(walk_is_ancestor, F, Bad),
             assertion(Name-Bad == Name-[]) )).

:- end_tests(ancestry_circuit_parity).

:- begin_tests(ancestry_metrics).

test(dependent_reads_match_cost_table) :-
    test_forest(pow8, F),          % D = 8, L = 4
    forall(member(I, [0, 1, 5, 8, 9, 12, 15]),
           (   metrics(walk(I), F, MW),
               ER is min(I, 9),
               assertion(I-MW.dependent_reads == I-ER),
               metrics(lift(I), F, ML),
               popcount(I, PC),
               assertion(I-ML.dependent_reads == I-PC)
           )),
    metrics(chain(5), F, MC), assertion(MC.dependent_reads == 1),
    metrics(csr(5), F, MS), assertion(MS.reads-MS.dependent_reads == 3-2),
    metrics(csr(9), F, MS9), assertion(MS9.reads == 0),
    metrics(csr_runtime, F, MSR), assertion(MSR.dependent_reads == 2),
    metrics(chain(9), F, MC9), assertion(MC9.reads == 0),
    metrics(lift(16), F, ML16), assertion(ML16.reads == 0),
    metrics(walk_runtime, F, MWR), assertion(MWR.dependent_reads == 8),
    metrics(chain_runtime, F, MCR), assertion(MCR.dependent_reads == 1),
    metrics(lift_runtime, F, MLR), assertion(MLR.dependent_reads == 4),
    metrics(interval, F, MI),
    assertion(MI.reads-MI.dependent_reads == 3-1),
    metrics(walk_is_ancestor, F, MWA), assertion(MWA.dependent_reads == 8).

test(fixed_hop_13_is_three_reads) :-
    anc_gen_forest(40, 1, 13, 2, F),
    anc_forest_info(F, _, D, _),
    assertion(D == 13),
    metrics(lift(13), F, M),
    assertion(M.dependent_reads == 3).

:- end_tests(ancestry_metrics).


% =====================================================================
% Count-to-dot
% =====================================================================

%% ref_depth(+F, +V, -Depth): walk to the root; NONE is -1.
ref_depth(_, 0, -1) :- !.
ref_depth(F, V, Dp) :- anc_parent(F, V, P), ref_depth(F, P, DP), Dp is DP + 1.

%% ref_chain(+F, +V, -Chain): nearest-first [V, parent(V), ..., root].
ref_chain(_, 0, []) :- !.
ref_chain(F, V, [V | Cs]) :- anc_parent(F, V, P), ref_chain(F, P, Cs).

%% ref_lca_dist(+F, +A, +B, -Dist): depth(A) + depth(B) - 2 depth(LCA),
%  with no common ancestor (different trees, or NONE) giving the virtual
%  super-root at depth -1.
ref_lca_dist(F, A, B, Dist) :-
    ref_chain(F, A, CA), ref_chain(F, B, CB),
    (   member(L, CA), memberchk(L, CB) -> ref_depth(F, L, DL) ; DL = -1 ),
    ref_depth(F, A, DA), ref_depth(F, B, DB),
    Dist is DA + DB - 2 * DL.

%% bfs_dists(+F, +Src, -Assoc): hop distances over the undirected edges
%  V - parent(V), where a root's parent is NONE (0): NONE is the virtual
%  super-root.
bfs_dists(F, Src, Dists) :-
    anc_forest_info(F, N, _, _),
    findall(V-P, (between(1, N, V), anc_parent(F, V, P)), Es),
    findall(X-Y, (member(X-Y, Es) ; member(Y-X, Es)), Dir),
    msort(Dir, Sorted),
    group_pairs_by_key(Sorted, Adj0),
    list_to_assoc(Adj0, Adj),
    list_to_assoc([Src-0], D0),
    bfs([Src], Adj, D0, Dists).

bfs([], _, D, D).
bfs([V | Q], Adj, D0, D) :-
    get_assoc(V, D0, DV),
    ( get_assoc(V, Adj, Ns) -> true ; Ns = [] ),
    DN is DV + 1,
    foldl(bfs_visit(DN), Ns, D0-[], D1-New),
    reverse(New, NewR),
    append(Q, NewR, Q1),
    bfs(Q1, Adj, D1, D).

bfs_visit(DN, W, D0-New0, D-New) :-
    (   get_assoc(W, D0, _) -> D = D0, New = New0
    ;   put_assoc(W, D0, DN, D), New = [W | New0]
    ).

%% spec_rows(+Name, -Rows): spec_pairs/2 for a named test forest, computed
%  once per run (the spec enumerates every X for every pair).
:- table spec_rows/2.
spec_rows(Name, Rows) :- test_forest(Name, F), spec_pairs(F, Rows).

%% spec_pairs(+F, -Rows): A-B-Shared-Dist from the counting spec, all pairs.
spec_pairs(F, Rows) :-
    anc_forest_info(F, N, _, _),
    findall(A-B-C-Dist,
            (   between(0, N, A), between(0, N, B),
                anc_spec_shared(F, A, B, C),
                anc_spec_dist(F, A, B, Dist)
            ),
            Rows).

count_mismatches(Strategy, F, Rows, Bad) :-
    circuit(Strategy, F, Ctx),
    findall(A-B-Out-Exp-Status,
            (   member(A-B-C-Dist, Rows),
                run_circuit(Ctx, A, 0, B, Out, Status),
                ( Strategy = count_dot(_) -> Exp = C ; Exp = Dist ),
                ( Out =\= Exp ; Status \== ok )
            ),
            Bad).

:- begin_tests(ancestry_count_spec).

test(hand_forest_values) :-
    test_forest(hand, F),            % 1 <- 2 <- 4 <- 7, 1 <- 3, 5 <- 6
    anc_spec_shared(F, 7, 3, C73), assertion(C73 =:= 1),
    anc_spec_shared(F, 7, 4, C74), assertion(C74 =:= 3),
    anc_spec_shared(F, 7, 6, C76), assertion(C76 =:= 0),
    anc_spec_depth(F, 7, D7), assertion(D7 =:= 3),
    anc_spec_depth(F, 0, DN), assertion(DN =:= -1),
    anc_spec_dist(F, 7, 3, X73), assertion(X73 =:= 4),
    anc_spec_dist(F, 7, 7, X77), assertion(X77 =:= 0),
    anc_spec_dist(F, 7, 6, X76), assertion(X76 =:= 6),   % 3 + 1 + 2
    anc_spec_dist(F, 0, 7, X07), assertion(X07 =:= 4),   % up to the super-root
    anc_spec_dist(F, 0, 0, X00), assertion(X00 =:= 0).

test(spec_matches_lca_formula_and_bfs) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               anc_forest_info(F, N, _, _),
               spec_rows(Name, Rows),
               findall(A-B, ( member(A-B-_-Dist, Rows),
                              ref_lca_dist(F, A, B, R), R =\= Dist ), BadL),
               assertion(Name-BadL == Name-[]),
               findall(A-B, ( between(0, N, A), bfs_dists(F, A, DM),
                              between(0, N, B), get_assoc(B, DM, R),
                              memberchk(A-B-_-Dist, Rows), R =\= Dist ), BadB),
               assertion(Name-BadB == Name-[])
           )).

test(shared_is_lca_depth_plus_one) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               spec_rows(Name, Rows),
               forall(member(A-B-C-_, Rows),
                      (   ref_chain(F, A, CA), ref_chain(F, B, CB),
                          ( member(L, CA), memberchk(L, CB)
                          -> ref_depth(F, L, DL) ; DL = -1 ),
                          E is DL + 1,
                          assertion(Name-A-B-C == Name-A-B-E)
                      ))
           )).

:- end_tests(ancestry_count_spec).

:- begin_tests(ancestry_count_to_dot).

%% Shared count and distance are symmetric, so each unordered pair is
%  checked once (A =< B); the hand forest is checked in both orders.
test(circuit_matches_spec_all_pairs) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               spec_rows(Name, Rows0),
               (   Name == hand -> Rows = Rows0
               ;   include([A-B-_-_]>>(A =< B), Rows0, Rows)
               ),
               forall(member(S, [count_dot(table), count_dot(rowsum),
                                 tree_dist(table), tree_dist(rowsum)]),
                      (   count_mismatches(S, F, Rows, Bad),
                          assertion(Name-S-Bad == Name-S-[])
                      ))
           )).

test(host_shared_matches_spec) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               anc_build_tables(F, T, _),
               anc_host_tables(F, T, H),
               spec_rows(Name, Rows),
               forall(member(A-B-C-_, Rows),
                      (   anc_host_shared(H, A, B, X),
                          assertion(Name-A-B-X == Name-A-B-C)
                      ))
           )).

%% anc_count is the row sum of the chain table: #anc(x) = M[x] . 1.
test(anc_count_is_chain_row_sum) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               anc_forest_info(F, N, D, _),
               anc_build_tables(F, T, _),
               W is D + 1,
               forall(between(0, N, V),
                      (   nth0(V, T.anc_count, K),
                          Lo is V * W, Hi is Lo + D,
                          aggregate_all(count,
                                        ( between(Lo, Hi, I), nth0(I, T.chain, X), X > 0 ),
                                        RS),
                          anc_spec_depth(F, V, Dp),
                          assertion(Name-V-K-RS == Name-V-RS-RS),
                          assertion(K =:= Dp + 1)
                      ))
           )).

%% No all-pairs table and no dense V x V matrix: only the chain table
%  (and the per-node anc_count column for the table variant) is declared.
test(no_dense_pair_table) :-
    forall(( test_forest_names(Ns), member(Name, Ns) ),
           (   test_forest(Name, F),
               anc_forest_info(F, N, D, _),
               forall(member(S-Want, [count_dot(table)-[anc_count, chain],
                                      count_dot(rowsum)-[chain],
                                      tree_dist(table)-[anc_count, chain],
                                      tree_dist(rowsum)-[chain]]),
                      (   anc_lower(S, F, decls(TDs, _), _),
                          findall(Nm-Sz, member(state_table(Nm, size(Sz), _), TDs), NS),
                          pairs_keys(NS, Names), msort(Names, Sorted),
                          assertion(Name-S-Sorted == Name-S-Want),
                          ChainSz is (N + 1) * (D + 1),
                          assertion(memberchk(chain-ChainSz, NS))
                      ))
           )).

%% Without the k > depth(x) guard, the masked index 0 would read x itself
%  and count it as a shared ancestor at every unused depth.
test(guard_needed_for_shallow_nodes) :-
    test_forest(hand, F),
    circuit(count_dot(table), F, Ctx),
    run_circuit(Ctx, 1, 0, 1, C11, ok), assertion(C11 =:= 1),
    run_circuit(Ctx, 7, 0, 1, C71, ok), assertion(C71 =:= 1),
    run_circuit(Ctx, 3, 0, 4, C34, ok), assertion(C34 =:= 1),
    run_circuit(Ctx, 0, 0, 7, C07, ok), assertion(C07 =:= 0).

%% Two dependent reads (count, then chain) whatever the depth; the
%  per-depth reads all sit at the same SSA level, so SSA depth does not
%  grow with D.
test(metrics_do_not_grow_with_depth) :-
    forall(member(Cnt, [table, rowsum]),
           (   findall(Dp, ( member(Name, [flat, hand, rand6, seven, pow8]),
                             test_forest(Name, F),
                             anc_forest_info(F, _, D, _),
                             metrics(count_dot(Cnt), F, M),
                             get_dict(dependent_reads, M, DR),
                             get_dict(reads, M, R),
                             get_dict(depth, M, Dp),
                             assertion(Name-DR == Name-2),
                             ( Cnt == (table) -> ER is 2 + 2 * (D + 1)
                             ; ER is 4 * (D + 1) ),
                             assertion(Name-R == Name-ER) ), Depths),
               sort(Depths, U),
               length(U, LU),
               assertion(Cnt-LU == Cnt-1)
           )).

:- end_tests(ancestry_count_to_dot).

% =====================================================================
% Benchmark
% =====================================================================

bench_config(wide, F) :- anc_gen_forest(2000, 16, 12, 42, F).
bench_config(deep, F) :- anc_gen_forest(2000, 4, 48, 43, F).
bench_config(flat, F) :- anc_gen_forest(2000, 1, 0, 44, F).
bench_config(broom, F) :- anc_gen_forest(2000, 4, 48, 45, broom, F).
bench_config(nearmax, F) :- anc_gen_forest(2000, 4, 48, 46, nearmax, F).

bench_queries(300).

%% bench_hop_queries(+F, +Q, +Seed, -Queries): Node-Hop pairs. Nodes are
%  uniform over 0..N (NONE included); hops are uniform over 0..D+2 with
%  every tenth query past the jump range.
bench_hop_queries(F, Q, Seed, Qs) :-
    anc_forest_info(F, N, D, L),
    HMax is D + 3,
    Past is (1 << L) + 1,
    numlist(1, Q, Ks),
    foldl([K, V-I, S0, S]>>(
              lcg2(S0, S1), lcg2(S1, S),
              V is S1 mod (N + 1),
              (   K mod 10 =:= 0 -> I = Past ; I is S mod HMax )
          ), Ks, Qs, Seed, _).

%% bench_pair_queries(+F, +Q, +Seed, -Queries): A-V pairs, half of them
%  true ancestors (A = ancestor_at(V, h) for a random h), half random.
bench_pair_queries(F, Q, Seed, Qs) :-
    anc_forest_info(F, N, D, _),
    numlist(1, Q, Ks),
    foldl([K, A-V, S0, S]>>(
              lcg2(S0, S1), lcg2(S1, S2), lcg2(S2, S),
              V is 1 + S1 mod max(1, N),
              (   K mod 2 =:= 0
              ->  H is S2 mod (D + 1), anc_walk(F, V, H, A)
              ;   A is S mod (N + 1)
              )
          ), Ks, Qs, Seed, _).

lcg2(S0, S) :- S is (1103515245 * S0 + 12345) mod 2147483648.

median(Xs, M) :-
    msort(Xs, S), length(S, Len), Mid is Len // 2, nth0(Mid, S, M).

micros(Seconds, Us) :- Us is Seconds * 1.0e6.

%% host_latency(+Goal, +Queries, -MedianSeconds, -Throughput)
host_latency(Goal, Qs, Med, Tput) :-
    forall(member(Q, Qs), ignore(call(Goal, Q))),          % warm-up
    findall(T, (member(Q, Qs), get_time(T0), ignore(call(Goal, Q)),
                get_time(T1), T is T1 - T0), Ts),
    median(Ts, Med),
    length(Qs, Len),
    get_time(B0),
    forall(member(Q, Qs), ignore(call(Goal, Q))),
    get_time(B1),
    Tput is Len / max(1.0e-9, B1 - B0).

%% circuit_latency(+Ctx, +Queries, +Kind, -PrepMed, -EvalMed, -Throughput, -Bad)
%  Prep = host writes of the query wires; Eval = cir_eval_compiled only.
circuit_latency(F, ctx(Decls, C, S0), Qs, Kind, PrepMed, EvalMed, Tput, Bad) :-
    forall(member(Q, Qs), circuit_once(Decls, C, S0, Kind, Q, _, _, _)),
    findall(P-E, (member(Q, Qs), circuit_once(Decls, C, S0, Kind, Q, P, E, _)), PEs),
    pairs_keys_values(PEs, Ps, Es),
    median(Ps, PrepMed), median(Es, EvalMed),
    length(Qs, Len),
    get_time(B0),
    forall(member(Q, Qs), circuit_once(Decls, C, S0, Kind, Q, _, _, _)),
    get_time(B1),
    Tput is Len / max(1.0e-9, B1 - B0),
    aggregate_all(count,
                  ( member(Q, Qs),
                    circuit_once(Decls, C, S0, Kind, Q, _, _, Out),
                    expected(F, Kind, Q, Exp), Out =\= Exp ),
                  Bad).

circuit_once(Decls, C, S0, Kind, Q, Prep, Eval, Out) :-
    get_time(T0),
    (   Kind == hop -> Q = V-I, anc_set_query(S0, V, I, 0, S1)
    ;   Q = A-V, anc_set_query(S0, V, 0, A, S1)
    ),
    get_time(T1),
    anc_eval(Decls, C, S1, S2),
    get_time(T2),
    anc_out(S2, Out),
    Prep is T1 - T0, Eval is T2 - T1.

%% host_q(+Method, +Forest, +Host, +Query): a plain goal rather than a
%  yall lambda, so the forest and tables are not copied on every call.
host_q(walk, F, _, V-I) :- anc_walk(F, V, I, _).
host_q(chain, _, H, V-I) :- anc_host_chain(H, V, I, _).
host_q(lift, _, H, V-I) :- anc_host_lift(H, V, I, _).
host_q(csr, _, H, V-I) :- anc_host_csr(H, V, I, _).
host_q(walk_is_ancestor, F, _, A-V) :- anc_walk_is_ancestor(F, A, V).
host_q(interval, _, H, A-V) :- anc_host_interval(H, A, V).
host_q(count_dot, _, H, A-B) :- anc_host_shared(H, A, B, _).
host_q(lca_walk, F, _, A-B) :- ref_lca_dist(F, A, B, _).

%% ref_shared(+F, +A, +B, -C): depth(LCA) + 1 by walking (0 if none).
ref_shared(F, A, B, C) :-
    ref_chain(F, A, CA), ref_chain(F, B, CB),
    (   member(L, CA), memberchk(L, CB) -> ref_depth(F, L, DL) ; DL = -1 ),
    C is DL + 1.

%% bench_node_pairs(+F, +Q, +Seed, -Pairs): A-B uniform over 0..N.
bench_node_pairs(F, Q, Seed, Qs) :-
    anc_forest_info(F, N, _, _),
    numlist(1, Q, Ks),
    foldl([_, A-B, S0, S]>>(
              lcg2(S0, S1), lcg2(S1, S),
              A is S1 mod (N + 1), B is S mod (N + 1)
          ), Ks, Qs, Seed, _).

count_to_dot_strategies([count_dot(table)-shared, count_dot(rowsum)-shared,
                         tree_dist(table)-dist, tree_dist(rowsum)-dist]).

expected(F, hop, V-I, E) :- anc_walk(F, V, I, E).
expected(F, shared, A-B, E) :- ref_shared(F, A, B, E).
expected(F, dist, A-B, E) :- ref_lca_dist(F, A, B, E).
expected(F, pair, A-V, E) :- ( anc_walk_is_ancestor(F, A, V) -> E = 1 ; E = 0 ).

run_ancestry_benchmark :-
    bench_queries(Q),
    format("~n## Host table build (Prolog, fp32 = 4 bytes/entry)~n~n"),
    format("| Forest | N | D | L | Table | Entries | KiB | Build ms |~n"),
    format("|---|---:|---:|---:|---|---:|---:|---:|~n"),
    forall(bench_config(Name, F),
           (   anc_forest_info(F, N, D, L),
               anc_build_tables(F, _, Info),
               forall(member(table(T, E, S), Info),
                      (   KiB is E * 4 / 1024, Ms is S * 1000,
                          format("| ~w | ~d | ~d | ~d | ~w | ~d | ~1f | ~2f |~n",
                                 [Name, N, D, L, T, E, KiB, Ms])
                      ))
           )),
    format("~n## Chain storage: padded vs. CSR~n~n"),
    format("| Forest | N | D | Mean depth | Padded (N+1)(D+1) | CSR offsets | CSR packed | CSR total | CSR / padded |~n"),
    format("|---|---:|---:|---:|---:|---:|---:|---:|---:|~n"),
    forall(bench_config(Name, F),
           (   anc_forest_info(F, N, D, _),
               anc_csr_size(F, Packed),
               Padded is (N + 1) * (D + 1),
               Off is N + 2,
               Tot is Off + Packed,
               Mean is (Packed - N) / max(1, N),
               Ratio is Tot / Padded,
               format("| ~w | ~d | ~d | ~2f | ~d | ~d | ~d | ~d | ~3f |~n",
                      [Name, N, D, Mean, Padded, Off, Packed, Tot, Ratio])
           )),
    format("~n## Lowered circuits (compiled ops, SSA depth, index reads)~n~n"),
    format("| Forest | Strategy | Reads | Dependent reads | Ops | SSA depth | Width |~n"),
    format("|---|---|---:|---:|---:|---:|---:|~n"),
    forall(bench_config(Name, F),
           (   anc_forest_info(F, _, D, _),
               I is min(13, D),
               forall(member(S, [walk(I), chain(I), csr(I), lift(I), walk_runtime,
                                 chain_runtime, csr_runtime, lift_runtime,
                                 walk_is_ancestor, interval]),
                      (   anc_lower(S, F, Decls, Ops),
                          anc_circuit_metrics(Decls, Ops, M),
                          format("| ~w | ~w | ~d | ~d | ~d | ~d | ~d |~n",
                                 [Name, S, M.reads, M.dependent_reads, M.ops,
                                  M.depth, M.width])
                      ))
           )),
    format("~n## Count-to-dot: shared ancestors and tree distance~n~n"),
    format("| Forest | N | D | Strategy | Reads | Dependent reads | Ops | SSA depth | Width | Table entries | All-pairs (N+1)^2 |~n"),
    format("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|~n"),
    forall(bench_config(Name, F),
           (   anc_forest_info(F, N, D, _),
               AllPairs is (N + 1) * (N + 1),
               count_to_dot_strategies(Ss),
               forall(member(S-_, Ss),
                      (   anc_lower(S, F, Decls, Ops),
                          Decls = decls(TDs, _),
                          aggregate_all(sum(Sz), member(state_table(_, size(Sz), _), TDs), Ent),
                          anc_circuit_metrics(Decls, Ops, M),
                          format("| ~w | ~d | ~d | ~w | ~d | ~d | ~d | ~d | ~d | ~d | ~d |~n",
                                 [Name, N, D, S, M.reads, M.dependent_reads, M.ops,
                                  M.depth, M.width, Ent, AllPairs])
                      ))
           )),
    format("~nHost lookups, ~d random node pairs (NONE included):~n~n", [Q]),
    format("| Forest | Method | Lookup us | Batch q/s |~n"),
    format("|---|---|---:|---:|~n"),
    forall(bench_config(Name, F),
           (   anc_build_tables(F, T, _),
               anc_host_tables(F, T, H),
               bench_node_pairs(F, Q, 13, NQs),
               forall(member(Label-Method, ['host count-to-dot (shared)'-count_dot,
                                            'host LCA walk (dist)'-lca_walk]),
                      (   host_latency(host_q(Method, F, H), NQs, Med, Tput),
                          micros(Med, Us),
                          format("| ~w | ~w | ~2f | ~0f |~n", [Name, Label, Us, Tput])
                      ))
           )),
    format("~nCircuit timings for count-to-dot come from the NumPy replay~n"),
    format("(dump_ancestry_numpy/1): the Prolog reference evaluator reads tables~n"),
    format("as lists, so its cost here would track table size, not the circuit.~n"),
    format("~n## Warm latency and batch throughput (~d queries)~n~n", [Q]),
    format("Host = pure Prolog lookup on host tables. Circuit = Prolog reference evaluator:~n"),
    format("prep is writing the query wires, eval is cir_eval_compiled only.~n~n"),
    format("| Forest | Question | Method | Prep us | Lookup/eval us | Batch q/s | Mismatches |~n"),
    format("|---|---|---|---:|---:|---:|---:|~n"),
    forall(bench_config(Name, F), bench_latency(Name, F, Q)).

bench_latency(Name, F, Q) :-
    anc_build_tables(F, T, _),
    anc_host_tables(F, T, H),
    bench_hop_queries(F, Q, 7, HQs),
    bench_pair_queries(F, Q, 9, PQs),
    forall(member(Label-Method, ['host walk'-walk, 'host chain'-chain,
                                 'host csr'-csr, 'host lift'-lift]),
           (   host_latency(host_q(Method, F, H), HQs, Med, Tput),
               micros(Med, Us),
               format("| ~w | ancestor_at | ~w | - | ~2f | ~0f | - |~n",
                      [Name, Label, Us, Tput])
           )),
    forall(member(S, [walk_runtime, chain_runtime, csr_runtime, lift_runtime]),
           (   anc_lower(S, F, Decls, Ops),
               cir_compile_ops(Decls, Ops, C),
               anc_init_state(Decls, T, S0),
               circuit_latency(F, ctx(Decls, C, S0), HQs, hop, P, E, Tput, Bad),
               micros(P, PUs), micros(E, EUs),
               format("| ~w | ancestor_at | circuit ~w | ~2f | ~2f | ~0f | ~d |~n",
                      [Name, S, PUs, EUs, Tput, Bad])
           )),
    forall(member(Label-Method, ['host walk'-walk_is_ancestor,
                                 'host interval'-interval]),
           (   host_latency(host_q(Method, F, H), PQs, Med, Tput),
               micros(Med, Us),
               format("| ~w | is_ancestor | ~w | - | ~2f | ~0f | - |~n",
                      [Name, Label, Us, Tput])
           )),
    forall(member(S, [walk_is_ancestor, interval]),
           (   anc_lower(S, F, Decls, Ops),
               cir_compile_ops(Decls, Ops, C),
               anc_init_state(Decls, T, S0),
               circuit_latency(F, ctx(Decls, C, S0), PQs, pair, P, E, Tput, Bad),
               micros(P, PUs), micros(E, EUs),
               format("| ~w | is_ancestor | circuit ~w | ~2f | ~2f | ~0f | ~d |~n",
                      [Name, S, PUs, EUs, Tput, Bad])
           )).

% =====================================================================
% NumPy export (the existing NumPy evaluator, via wam_circuit_json)
% =====================================================================

%% dump_ancestry_numpy(+File): one JSON line per forest x strategy with
%  decls, state0 (tables loaded), compiled ops and [node, hop, anc,
%  expected] queries. benchmarks/wam_circuit_ancestry_numpy.py replays it.
dump_ancestry_numpy(File) :-
    bench_queries(Q),
    setup_call_cleanup(
        open(File, write, Out),
        forall(( bench_config(Name, F),
                 count_to_dot_strategies(CS),
                 append([walk_runtime-hop, chain_runtime-hop,
                         csr_runtime-hop, lift_runtime-hop, walk_is_ancestor-pair,
                         interval-pair], CS, All),
                 member(S-Kind, All) ),
               dump_case(Out, Name, F, S, Kind, Q)),
        close(Out)).

dump_case(Out, Name, F, S, Kind, Q) :-
    anc_build_tables(F, T, _),
    anc_lower(S, F, Decls, Ops),
    cir_compile_ops(Decls, Ops, C),
    anc_init_state(Decls, T, S0),
    anc_circuit_metrics(Decls, Ops, M),
    (   Kind == hop
    ->  bench_hop_queries(F, Q, 7, Qs),
        findall([V, I, 0, E], (member(V-I, Qs), expected(F, hop, V-I, E)), Rows)
    ;   Kind == pair
    ->  bench_pair_queries(F, Q, 9, Qs),
        findall([V, 0, A, E], (member(A-V, Qs), expected(F, pair, A-V, E)), Rows)
    ;   bench_node_pairs(F, Q, 13, Qs),
        findall([A, 0, B, E], (member(A-B, Qs), expected(F, Kind, A-B, E)), Rows)
    ),
    cir_decls_to_json(Decls, DJ),
    cir_state_to_json(S0, SJ),
    cir_ops_to_json(C, OJ),
    format(atom(SName), '~w', [S]),
    cir_write_json_line(Out, _{forest: Name, strategy: SName,
                               metrics: _{reads: M.reads,
                                          dependent_reads: M.dependent_reads,
                                          ops: M.ops, depth: M.depth,
                                          width: M.width},
                               decls: DJ, state0: SJ, ops: OJ,
                               queries: Rows}).
