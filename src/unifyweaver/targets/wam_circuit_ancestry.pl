:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% wam_circuit_ancestry.pl - exact ancestry kernels for the A15 benchmark.
%
% Executable form of "Worked Example: Ancestry as an Exact Graph Kernel" in
% docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md. Standalone: it does
% not touch category_ancestor/4 (examples/benchmark/effective_distance.pl),
% the WAM lowering or any learned component. Synthetic principal-parent
% forests with known node IDs only.
%
% Encoding
%   Node IDs 1..N, N >= 1 (an empty forest is rejected). NONE = 0 with
%   parent(0) = 0: an absorbing row, so every lookup stays in range
%   (index_read never raises incomplete, A4).
%   IDs are topologically ordered (parent ID < child ID); the generator and
%   anc_forest_from_parents/2 enforce it so tables build in one pass.
%   D = maximum depth (roots have depth 0). L = bit length of D (0 if D = 0).
%
% Questions
%   ancestor_at(Node, I) -> Ancestor or NONE    (anc_walk/4 is the oracle)
%   is_ancestor(A, Node) -> yes/no, ancestor-or-self, A and Node not NONE
%                                               (anc_walk_is_ancestor/3)
%
% Strategies (anc_lower/4)
%   walk(I)            unrolled parent walk, I fixed at compile time
%   walk_runtime       parent walk, I read from wire q_hop
%   chain(I)           precomputed chain table, padded to (N+1)(D+1), one read
%   chain_runtime
%   csr(I)             the same chains stored as CSR: offsets (N+2) plus
%   csr_runtime        packed chains (depth+1 per node); offset reads, then
%                      one chain read, with an explicit I > depth check
%   lift(I)            binary lifting, popcount(I) reads
%   lift_runtime       binary lifting, L rounds, explicit I >= 2^L guard
%   interval           DFS interval labels for is_ancestor
%   walk_is_ancestor   parent walk + OR of equality hits, for comparison
%
% Count-to-dot (docs/proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md, §5 and
% §6 "Order of work", step 1). The declarative spec, as Prolog clauses
% (anc_spec_*): with anc/2 reflexive,
%   shared(A, B) = #{X : anc(A, X), anc(B, X)}
%   depth(A)     = #{X : anc(A, X)} - 1          (NONE: -1)
%   dist(A, B)   = depth(A) + depth(B) - 2 (shared(A, B) - 1)
% Count over a conjunction is a 0/1 dot product: shared = M[A] . M[B],
% #anc = M[A] . 1, dist = |M[A] - M[B]|^2, where M is the reflexive
% ancestor matrix (rows = the chain table). The lowering never builds M or
% an all-pairs table: it reads the depth-k ancestor of each node for
% k = 0..D from the nearest-first chain table (entry depth(x) - k, guarded
% for k > depth(x)) and counts equal, non-NONE pairs. In a tree two chains
% agree from the root down to the LCA and never again, so the count is
% depth(LCA) + 1. Inputs: q_node = A, q_anc = B.
%   count_dot(Cnt)     out = shared(A, B)
%   tree_dist(Cnt)     out = dist(A, B), NONE as a virtual super-root
%   Cnt = table        #anc(x) = depth(x) + 1 read from table anc_count
%   Cnt = rowsum       #anc(x) computed in the circuit as the row sum
%                      M[x] . 1 (count of non-NONE chain entries)
%
% All lowerings use existing Circuit IR ops only (affine, boolean, select,
% reglu, index_read). A guard whose else-branch is NONE is one
% reglu(Out, Ok, X), since Ok*X = select(Ok, X, 0) for Ok in {0,1}.
% Inputs: wires q_node, q_hop, q_anc. Output: wire out.

:- module(wam_circuit_ancestry, [
    anc_gen_forest/5,          % +N, +Roots, +MaxDepth, +Seed, -Forest
    anc_gen_forest/6,          % +N, +Roots, +MaxDepth, +Seed, +Shape, -Forest
    anc_csr_size/2,            % +Forest, -PackedEntries
    anc_forest_from_parents/2, % +ParentsOf1toN, -Forest
    anc_forest_info/4,         % +Forest, -N, -D, -L
    anc_parent/3,              % +Forest, +Node, -Parent
    anc_walk/4,                % +Forest, +Node, +Hops, -Ancestor
    anc_walk_is_ancestor/3,    % +Forest, +A, +Node            (semidet)
    anc_build_tables/3,        % +Forest, -Tables, -BuildInfo
    anc_host_tables/3,         % +Forest, +Tables, -Host
    anc_host_chain/4,          % +Host, +Node, +Hops, -Ancestor
    anc_host_csr/4,            % +Host, +Node, +Hops, -Ancestor
    anc_host_lift/4,           % +Host, +Node, +Hops, -Ancestor
    anc_host_interval/3,       % +Host, +A, +Node               (semidet)
    anc_host_shared/4,         % +Host, +A, +B, -SharedCount
    anc_spec_shared/4,         % +Forest, +A, +B, -SharedCount  (counting spec)
    anc_spec_depth/3,          % +Forest, +A, -Depth            (counting spec)
    anc_spec_dist/4,           % +Forest, +A, +B, -Dist         (counting spec)
    anc_lower/4,               % +Strategy, +Forest, -Decls, -Ops
    anc_lower_rows/4,          % +Strategy, +Forest, -Decls, -Ops (row interface)
    anc_init_state/3,          % +Decls, +Tables, -State
    anc_set_query/5,           % +State0, +Node, +Hops, +A, -State
    anc_eval/4,                % +Decls, +Compiled, +State0, -State
    anc_out/2,                 % +State, -Out
    anc_circuit_metrics/3,     % +Decls, +Ops, -Metrics
    anc_hop_grid_max/1         % -Max
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(assoc)).
:- use_module(library(pairs)).
:- use_module(library(aggregate)).
:- use_module(wam_circuit_ir).
:- use_module(wam_circuit_bundle, [bundle_circuit_metrics/4]).

% ---------------------------------------------------------------------------
% Forests
% ---------------------------------------------------------------------------
%
% Forest = anc_forest(N, D, L, Parents, Depths)
%   Parents = p(P0, P1, ..., PN) with P0 = 0 (arg(V+1, Parents, P)).
%   Depths  = d(0, D1, ..., DN)  (NONE reported as depth 0; never queried).

%% anc_gen_forest(+N, +Roots, +MaxDepth, +Seed, -Forest) is det.
%  Deterministic synthetic forest. Nodes 1..Roots are roots. When
%  MaxDepth > 0 the next MaxDepth nodes form a spine under node 1, so the
%  forest reaches depth MaxDepth when N >= Roots + MaxDepth. Every later
%  node picks a pseudo-random earlier node as parent (its parent instead
%  if that node is already at MaxDepth). MaxDepth = 0 gives a depth-zero
%  forest: every node is a root.
anc_gen_forest(N, Roots, MaxDepth, Seed, Forest) :-
    anc_gen_forest(N, Roots, MaxDepth, Seed, uniform, Forest).

%% anc_gen_forest(+N, +Roots, +MaxDepth, +Seed, +Shape, -Forest) is det.
%  Shape decides where the nodes after the spine attach:
%    uniform  a pseudo-random earlier node (as anc_gen_forest/5)
%    broom    a pseudo-random root, so almost every node has depth 1:
%             very uneven depths, one deep spine
%    nearmax  a spine node at depth MaxDepth-4 .. MaxDepth-1, so almost
%             every node sits within 3 of the maximum depth
anc_gen_forest(N, Roots, MaxDepth, Seed, Shape, Forest) :-
    must_be(oneof([uniform, broom, nearmax]), Shape),
    must_be(nonneg, N),
    must_be(positive_integer, Roots),
    must_be(nonneg, MaxDepth),
    must_be(integer, Seed),
    empty_assoc(P0),
    put_assoc(0, P0, 0, P1),
    put_assoc(0, P1, 0, D1),          % NONE depth placeholder
    gen_nodes(1, N, Shape, Roots, MaxDepth, Seed, P1, D1, PFinal),
    findall(P, (between(1, N, V), get_assoc(V, PFinal, P)), Parents),
    anc_forest_from_parents(Parents, Forest).

gen_nodes(V, N, _, _, _, _, P, _, P) :- V > N, !.
gen_nodes(V, N, Shape, Roots, MaxDepth, S0, P0, D0, P) :-
    lcg(S0, S1),
    (   ( V =< Roots ; MaxDepth =:= 0 )
    ->  Par = 0, Dep = 0
    ;   V =< Roots + MaxDepth
    ->  ( V =:= Roots + 1 -> Par = 1 ; Par is V - 1 ),
        get_assoc(Par, D0, DP), Dep is DP + 1
    ;   attach(Shape, V, Roots, MaxDepth, S1, P0, D0, Par),
        get_assoc(Par, D0, DP), Dep is DP + 1
    ),
    put_assoc(V, P0, Par, P1),
    put_assoc(V, D0, Dep, D1),
    V1 is V + 1,
    gen_nodes(V1, N, Shape, Roots, MaxDepth, S1, P1, D1, P).

attach(uniform, V, _, MaxDepth, S, P0, D0, Par) :-
    U is 1 + S mod (V - 1),
    get_assoc(U, D0, DU),
    (   DU < MaxDepth
    ->  Par = U
    ;   get_assoc(U, P0, Par)
    ).
attach(broom, _, Roots, _, S, _, _, Par) :-
    Par is 1 + S mod Roots.
attach(nearmax, _, Roots, MaxDepth, S, _, _, Par) :-
    % spine node Roots+K has depth K; K = 0 means root 1
    J is 1 + S mod min(4, MaxDepth),
    K is MaxDepth - J,
    (   K =:= 0 -> Par = 1 ; Par is Roots + K ).

lcg(S0, S) :- S is (1103515245 * S0 + 12345) mod 2147483648.

%% anc_forest_from_parents(+Parents, -Forest) is det.
%  Parents lists parent(V) for V = 1..N in order; 0 marks a root.
%  Requires 0 =< parent(V) < V (topological IDs) and N >= 1. An empty
%  forest is rejected: its packed CSR chain array would have no entries,
%  yet the CSR lookup for NONE still reads packed index 0 (masked
%  afterwards), which would raise incomplete.
anc_forest_from_parents(Parents, anc_forest(N, D, L, PT, DT)) :-
    must_be(list(nonneg), Parents),
    length(Parents, N),
    (   N >= 1 -> true ; domain_error(nonempty_forest, Parents) ),
    check_topological(Parents, 1),
    PT =.. [p, 0 | Parents],
    Arity is N + 1,
    functor(DT, d, Arity),
    nb_setarg(1, DT, 0),
    fill_depths(Parents, 2, PT, DT),
    DT =.. [d | DepthList],
    max_list([0 | DepthList], D),
    bit_length(D, L).

check_topological([], _).
check_topological([P | Ps], V) :-
    (   P < V
    ->  true
    ;   domain_error(topological_parent(V), P)
    ),
    V1 is V + 1,
    check_topological(Ps, V1).

fill_depths([], _, _, _).
fill_depths([P | Ps], Arg, PT, DT) :-
    (   P =:= 0
    ->  Dep = 0
    ;   argi(P, DT, DP), Dep is DP + 1
    ),
    nb_setarg(Arg, DT, Dep),
    Arg1 is Arg + 1,
    fill_depths(Ps, Arg1, PT, DT).

argi(I, T, X) :- A is I + 1, arg(A, T, X).
setargi(I, T, X) :- A is I + 1, nb_setarg(A, T, X).

bit_length(0, 0) :- !.
bit_length(X, L) :- L is msb(X) + 1.

anc_forest_info(anc_forest(N, D, L, _, _), N, D, L).

anc_parent(anc_forest(_, _, _, PT, _), V, P) :-
    Arg is V + 1,
    arg(Arg, PT, P).

% ---------------------------------------------------------------------------
% Oracle: plain Prolog parent walk
% ---------------------------------------------------------------------------

%% anc_walk(+Forest, +Node, +Hops, -Ancestor) is det.
%  ancestor_at(Node, Hops). Zero hops is the node itself; walking past a
%  root, or starting at NONE, gives NONE (0).
anc_walk(_, V, I, A) :- I =:= 0, !, A = V.
anc_walk(_, V, _, A) :- V =:= 0, !, A = 0.
anc_walk(F, V, I, A) :-
    anc_parent(F, V, P),
    I1 is I - 1,
    anc_walk(F, P, I1, A).

%% anc_walk_is_ancestor(+Forest, +A, +Node) is semidet.
%  Ancestor-or-self. False when A or Node is NONE.
anc_walk_is_ancestor(F, A, V) :-
    A =\= 0,
    walk_up_hit(F, A, V).

walk_up_hit(_, _, V) :- V =:= 0, !, fail.
walk_up_hit(_, A, V) :- V =:= A, !.
walk_up_hit(F, A, V) :-
    anc_parent(F, V, P),
    walk_up_hit(F, A, P).

% ---------------------------------------------------------------------------
% Host-built tables
% ---------------------------------------------------------------------------
%
% Tables = anc_tables{parent:, chain:, csr_off:, csr_chain:,
%                     jumps:[J0..J(L-1)], tin:, tout:}
% (lists, index 0 = NONE). BuildInfo = [table(Name, Entries, Seconds), ...].

% ---------------------------------------------------------------------------
% Declarative counting spec (the source the count-to-dot lowering compiles)
% ---------------------------------------------------------------------------
%
% spec_anc(F, A, X): X is an ancestor of A or A itself (reflexive). NONE
% has no ancestors and is nobody's ancestor.

spec_anc(F, A, X) :-
    anc_forest_info(F, N, _, _),
    between(1, N, X),
    anc_walk_is_ancestor(F, X, A).

%% anc_spec_shared(+Forest, +A, +B, -C): C = #{X : anc(A, X), anc(B, X)}.
anc_spec_shared(F, A, B, C) :-
    aggregate_all(count, ( spec_anc(F, A, X), spec_anc(F, B, X) ), C).

%% anc_spec_depth(+Forest, +A, -Depth): #{X : anc(A, X)} - 1; NONE is -1.
anc_spec_depth(F, A, Dp) :-
    aggregate_all(count, spec_anc(F, A, _), K),
    Dp is K - 1.

%% anc_spec_dist(+Forest, +A, +B, -Dist): depth(A) + depth(B) - 2(C - 1).
anc_spec_dist(F, A, B, Dist) :-
    anc_spec_depth(F, A, DA),
    anc_spec_depth(F, B, DB),
    anc_spec_shared(F, A, B, C),
    Dist is DA + DB - 2 * (C - 1).

%% anc_build_tables(+Forest, -Tables, -BuildInfo) is det.
anc_build_tables(F, Tables, Info) :-
    F = anc_forest(N, D, L, PT, _),
    timed(( PT =.. [_ | ParentList] ), TP),
    timed(build_chain(F, Chain), TC),
    timed(build_csr(F, CsrOff, CsrChain), TS),
    timed(build_jumps(PT, N, L, Jumps), TJ),
    timed(build_intervals(F, Tin, Tout), TI),
    timed(build_anc_count(F, AncCount), TA),
    Tables = anc_tables{parent: ParentList, chain: Chain,
                        csr_off: CsrOff, csr_chain: CsrChain,
                        jumps: Jumps, tin: Tin, tout: Tout,
                        anc_count: AncCount},
    length(ParentList, NP),
    length(Chain, NC),
    NJ is L * (N + 1),
    NI is 2 * (N + 1),
    length(CsrOff, NO), length(CsrChain, NK),
    NS is NO + NK,
    anc_csr_size(F, NK0),
    assertion(NO =:= N + 2),
    assertion(NK =:= NK0),
    Info = [ table(parent, NP, TP),
             table(chain, NC, TC),
             table(csr, NS, TS),
             table(jumps, NJ, TJ),
             table(intervals, NI, TI),
             table(anc_count, NP, TA) ],
    assertion(NC =:= (N + 1) * (D + 1)).

timed(Goal, Seconds) :-
    get_time(T0),
    call(Goal),
    get_time(T1),
    Seconds is T1 - T0.

%% anc_count[V] = #{X : anc(V, X)} = depth(V) + 1; NONE has 0.
build_anc_count(anc_forest(_, _, _, _, DT), [0 | Counts]) :-
    DT =.. [d, _ | Depths],
    maplist([Dp, K]>>(K is Dp + 1), Depths, Counts).

%% chain[V*(D+1) + I] = ancestor_at(V, I) for 0 =< I =< D.
%  Row(V) = [V | first D entries of Row(parent(V))]; Row(0) = zeros.
build_chain(anc_forest(N, D, _, PT, _), Chain) :-
    W is D + 1,
    length(Zero, W), maplist(=(0), Zero),
    Arity is N + 1,
    functor(Rows, rows, Arity),
    nb_setarg(1, Rows, Zero),
    forall(between(1, N, V),
           (   argi(V, PT, P),
               argi(P, Rows, PRow),
               take(D, PRow, Prefix),
               setargi(V, Rows, [V | Prefix])
           )),
    Rows =.. [_ | RowList],
    append(RowList, Chain).

take(0, _, []) :- !.
take(K, [X | Xs], [X | Ys]) :- K1 is K - 1, take(K1, Xs, Ys).

%% CSR chains. Row(V) = [V | Row(parent(V))] unpadded (depth(V)+1
%  entries), Row(NONE) = []. csr_off has N+2 entries: csr_off[V] is where
%  Row(V) starts in csr_chain and csr_off[V+1] where it ends.
build_csr(anc_forest(N, _, _, PT, _), Offsets, Packed) :-
    Arity is N + 1,
    functor(Rows, rows, Arity),
    nb_setarg(1, Rows, []),
    forall(between(1, N, V),
           (   argi(V, PT, P),
               argi(P, Rows, PRow),
               setargi(V, Rows, [V | PRow])
           )),
    Rows =.. [_ | RowList],
    foldl([Row, O0-[O0 | T], O-T]>>(length(Row, Len), O is O0 + Len),
          RowList, 0-Offsets, Total-[Total]),
    append(RowList, Packed).

%% anc_csr_size(+Forest, -Entries): packed chain entries = N + sum of depths.
anc_csr_size(anc_forest(N, _, _, _, DT), Entries) :-
    DT =.. [_ | Depths],
    sum_list(Depths, S),
    Entries is N + S.

%% J0 = parent, J(k+1)[V] = Jk[Jk[V]].
build_jumps(_, _, 0, []) :- !.
build_jumps(PT, N, L, [J0 | Rest]) :-
    PT =.. [_ | J0],
    build_jumps_from(PT, N, 1, L, Rest).

build_jumps_from(_, _, K, L, []) :- K >= L, !.
build_jumps_from(JT, N, K, L, [JNext | Rest]) :-
    findall(X, (between(0, N, V),
                argi(V, JT, Y),
                argi(Y, JT, X)),
            JNext),
    JNextT =.. [j | JNext],
    K1 is K + 1,
    build_jumps_from(JNextT, N, K1, L, Rest).

%% DFS interval labels. tin numbered from 1; tout = tin + subtree size;
%  tin[0] = tout[0] = 0 so NONE is never inside any interval and no
%  interval is inside NONE's.
build_intervals(anc_forest(N, _, _, PT, _), Tin, Tout) :-
    findall(P-V, (between(1, N, V), argi(V, PT, P)), Pairs0),
    keysort(Pairs0, Pairs),
    group_pairs_by_key(Pairs, Groups),
    list_to_assoc(Groups, Children),
    Arity is N + 1,
    functor(TinT, tin, Arity),
    functor(ToutT, tout, Arity),
    nb_setarg(1, TinT, 0),
    nb_setarg(1, ToutT, 0),
    kids(Children, 0, Roots),
    foldl(dfs(Children, TinT, ToutT), Roots, 1, _),
    TinT =.. [_ | Tin],
    ToutT =.. [_ | Tout].

kids(Children, V, Ks) :-
    (   get_assoc(V, Children, Ks0) -> Ks = Ks0 ; Ks = [] ).

dfs(Children, TinT, ToutT, V, C0, C) :-
    setargi(V, TinT, C0),
    C1 is C0 + 1,
    kids(Children, V, Ks),
    foldl(dfs(Children, TinT, ToutT), Ks, C1, C),
    setargi(V, ToutT, C).

% ---------------------------------------------------------------------------
% Host lookups (pure Prolog, for the host-side comparison)
% ---------------------------------------------------------------------------

%% anc_host_tables(+Forest, +Tables, -Host) is det.
anc_host_tables(anc_forest(_, D, L, _, _), Tables,
                anc_host(D, L, CT, JTs, TinT, ToutT, OffT, PackT, CntT)) :-
    CntT =.. [n | Tables.anc_count],
    CT =.. [c | Tables.chain],
    OffT =.. [o | Tables.csr_off],
    PackT =.. [k | Tables.csr_chain],
    maplist([J, JT]>>(JT =.. [j | J]), Tables.jumps, JTs),
    TinT =.. [t | Tables.tin],
    ToutT =.. [u | Tables.tout].

anc_host_chain(anc_host(D, _, CT, _, _, _, _, _, _), V, I, A) :-
    (   I > D
    ->  A = 0
    ;   Arg is V * (D + 1) + I + 1,
        arg(Arg, CT, A)
    ).

anc_host_lift(anc_host(_, L, _, JTs, _, _, _, _, _), V, I, A) :-
    (   I >= 1 << L
    ->  A = 0
    ;   lift_host(JTs, 0, I, V, A)
    ).

lift_host([], _, _, A, A).
lift_host([JT | JTs], K, I, V, A) :-
    (   I /\ (1 << K) =\= 0
    ->  argi(V, JT, V1)
    ;   V1 = V
    ),
    K1 is K + 1,
    lift_host(JTs, K1, I, V1, A).

anc_host_csr(anc_host(_, _, _, _, _, _, OffT, PackT, _), V, I, A) :-
    argi(V, OffT, Start),
    V1 is V + 1,
    argi(V1, OffT, End),
    (   I < End - Start
    ->  Addr is Start + I,
        argi(Addr, PackT, A)
    ;   A = 0
    ).

anc_host_interval(anc_host(_, _, _, _, TinT, ToutT, _, _, _), A, V) :-
    argi(A, TinT, TA),
    argi(A, ToutT, UA),
    argi(V, TinT, TV),
    TA =< TV, TV < UA.

%% anc_host_shared(+Host, +A, +B, -C): the count-to-dot algorithm on host
%  tables, for timing: compare depth-aligned chain entries for k = 0..D.
anc_host_shared(anc_host(D, _, CT, _, _, _, _, _, CntT), A, B, C) :-
    argi(A, CntT, CA),
    argi(B, CntT, CB),
    W is D + 1,
    K is min(CA, CB) - 1,
    host_shared(0, K, A, B, CA, CB, W, CT, 0, C).

host_shared(Kd, K, _, _, _, _, _, _, C, C) :- Kd > K, !.
host_shared(Kd, K, A, B, CA, CB, W, CT, C0, C) :-
    IA is A * W + CA - 1 - Kd + 1, arg(IA, CT, XA),
    IB is B * W + CB - 1 - Kd + 1, arg(IB, CT, XB),
    (   XA =:= XB
    ->  C1 is C0 + 1,
        Kd1 is Kd + 1,
        host_shared(Kd1, K, A, B, CA, CB, W, CT, C1, C)
    ;   C = C0      % chains never agree again below the first split
    ).

% ---------------------------------------------------------------------------
% Circuit lowerings
% ---------------------------------------------------------------------------

anc_hop_grid_max(Max) :- cir_fp32_exact_int_max(Max).

%% anc_lower(+Strategy, +Forest, -Decls, -Ops) is det.
anc_lower(Strategy, F, Decls, Ops) :-
    F = anc_forest(N, D, L, _, _),
    strategy_tables(Strategy, L, TableNames),
    maplist(table_decl(F), TableNames, TDecls),
    anc_hop_grid_max(HopMax),
    out_max(Strategy, N, D, OutMax),
    Wires = [ state_wire(q_node, grid(0, N)),
              state_wire(q_hop, grid(0, HopMax)),
              state_wire(q_anc, grid(0, N)),
              state_wire(out, grid(0, OutMax)),
              state_wire(fail, grid(0, 1)),
              state_wire(incomplete, grid(0, 1)) ],
    Decls = decls(TDecls, Wires),
    lower(Strategy, N, D, L, Ops).

%% anc_lower_rows(+Strategy, +Forest, -Decls, -Ops) is det.
%  The same lowering on the row interface of the PTX row kernel
%  (ptx_codegen.emit_row_ptx, #4498): input wires a and b (raw IDs, any
%  exact integer), outputs dist and bad. Only tree_dist(Cnt) so far.
%
%  IDs are checked before any read, as in #4498's op: bad = 1 when A is
%  not a node 1..N, 2 when only B is not; an unknown ID is replaced by
%  NONE (0) for every read, which the tables answer as an absorbing row,
%  and dist is 0 on a bad row. A good row gets
%  dist = #anc(A) + #anc(B) - 2 shared(A, B) from count_dot_ops/6, the
%  same ops anc_lower(tree_dist(Cnt), ...) emits.
anc_lower_rows(tree_dist(Cnt), F, Decls, Ops) :- !,
    F = anc_forest(N, D, _, _, _),
    strategy_tables(tree_dist(Cnt), _, TableNames),
    maplist(table_decl(F), TableNames, TDecls),
    cir_fp32_exact_int_max(M),
    M1 is -M,
    DMax is 2 * D,
    Wires = [ state_wire(a, grid(M1, M)),
              state_wire(b, grid(M1, M)),
              state_wire(dist, grid(0, DMax)),
              state_wire(bad, grid(0, 2)),
              state_wire(fail, grid(0, 1)),
              state_wire(incomplete, grid(0, 1)) ],
    Decls = decls(TDecls, Wires),
    InA = and(ge(a, 1), le(a, N)),
    InB = and(ge(b, 1), le(b, N)),
    count_dot_ops(Cnt, D, CA, CB, C, CountOps),
    append([ [ boolean(row_va, InA),
               boolean(row_vb, InB),
               boolean(row_both, and(InA, InB)),
               boolean(row_bad_a, not(InA)),
               boolean(row_bad_b, and(InA, not(InB))),
               affine(bad, 0, [1 * row_bad_a, 2 * row_bad_b]),
               reglu(q_node, row_va, a),      % NONE unless A is a node
               reglu(q_anc, row_vb, b) ],     % NONE unless B is a node
             CountOps,
             [ affine(row_raw, 0, [1 * CA, 1 * CB, -2 * C]),
               reglu(dist, row_both, row_raw) ] ], Ops).
anc_lower_rows(Strategy, _, _, _) :-
    domain_error(ancestry_row_strategy, Strategy).

out_max(tree_dist(_), N, D, Max) :- !, Max is max(1, max(N, 2 * D + 2)).
out_max(_, N, _, Max) :- Max is max(1, N).

strategy_tables(walk(_), _, [parent]).
strategy_tables(walk_runtime, _, [parent]).
strategy_tables(walk_is_ancestor, _, [parent]).
strategy_tables(chain(_), _, [chain]).
strategy_tables(chain_runtime, _, [chain]).
strategy_tables(csr(_), _, [csr_off, csr_chain]).
strategy_tables(csr_runtime, _, [csr_off, csr_chain]).
strategy_tables(lift(_), L, Js) :- jump_names(L, Js).
strategy_tables(lift_runtime, L, Js) :- jump_names(L, Js).
strategy_tables(interval, _, [tin, tout]).
strategy_tables(count_dot(table), _, [chain, anc_count]).
strategy_tables(count_dot(rowsum), _, [chain]).
strategy_tables(tree_dist(table), _, [chain, anc_count]).
strategy_tables(tree_dist(rowsum), _, [chain]).

jump_names(L, Names) :-
    Lm is L - 1,
    findall(Name, (between(0, Lm, K), jump_name(K, Name)), Names).

jump_name(K, Name) :- format(atom(Name), 'jump~d', [K]).

table_decl(F, Name, Decl) :-
    F = anc_forest(N, D, _, _, _),
    table_decl(Name, F, N, D, Decl).

table_decl(parent, _, N, _, state_table(parent, size(S), grid(0, N))) :- !, S is N + 1.
table_decl(chain, _, N, D, state_table(chain, size(S), grid(0, N))) :- !,
    S is (N + 1) * (D + 1),
    exact_size(chain, S).
table_decl(csr_off, F, N, _, state_table(csr_off, size(S), grid(0, Total))) :- !,
    S is N + 2,
    anc_csr_size(F, Total),
    exact_size(csr_chain, Total).
table_decl(csr_chain, F, N, _, state_table(csr_chain, size(Total), grid(0, N))) :- !,
    anc_csr_size(F, Total).
table_decl(anc_count, _, N, D, state_table(anc_count, size(S), grid(0, Hi))) :- !,
    S is N + 1, Hi is D + 1.
table_decl(tin, _, N, _, state_table(tin, size(S), grid(0, Hi))) :- !, S is N + 1, Hi is N + 1.
table_decl(tout, _, N, _, state_table(tout, size(S), grid(0, Hi))) :- !, S is N + 1, Hi is N + 1.
table_decl(Name, _, N, _, state_table(Name, size(S), grid(0, N))) :-
    atom_concat(jump, _, Name), S is N + 1.

exact_size(Name, S) :-
    cir_fp32_exact_int_max(Max),
    (   S =< Max -> true ; domain_error(fp32_exact_address(Name), S) ).

w(Prefix, K, Name) :- format(atom(Name), '~w_~d', [Prefix, K]).

const_out(V, [affine(out, V, [])]).
copy_node([affine(out, 0, [1 * q_node])]).

% --- parent walk, fixed I: min(I, D+1) dependent reads (after D+1 reads
% every start has reached NONE, so more reads cannot change the answer).
lower(walk(I), _, D, _, Ops) :- !,
    must_be(nonneg, I),
    (   I =:= 0
    ->  copy_node(Ops)
    ;   R is min(I, D + 1),
        read_chain(R, parent, walk, q_node, Ops)
    ).
% --- parent walk, runtime I: D masked rounds, then the I > D guard.
lower(walk_runtime, _, D, _, Ops) :- !,
    walk_rounds(0, D, q_node, Last, Rounds),
    append(Rounds,
           [ boolean(wr_ok, le(q_hop, D)),
             reglu(out, wr_ok, Last) ],
           Ops).
% --- parent walk + OR of hits, for is_ancestor (D reads).
lower(walk_is_ancestor, _, D, _, Ops) :- !,
    walk_path(1, D, q_node, PathOps, Names),
    AllNames = [q_node | Names],
    or_hits(AllNames, Expr),
    append(PathOps, [boolean(out, and(gt(q_anc, 0), Expr))], Ops).
% --- chain table, fixed I.
lower(chain(I), _, D, _, Ops) :- !,
    must_be(nonneg, I),
    (   I > D
    ->  const_out(0, Ops)
    ;   W is D + 1,
        Ops = [ affine(ch_addr, I, [W * q_node]),
                index_read(out, chain, ch_addr) ]
    ).
% --- chain table, runtime I: mask the hop before the address so the
% affine never leaves the exact range (a hop up to 2^24 would otherwise
% overflow it), read once, then apply the guard.
lower(chain_runtime, _, D, _, Ops) :- !,
    W is D + 1,
    Ops = [ boolean(ch_in, le(q_hop, D)),
            reglu(ch_hop, ch_in, q_hop),
            affine(ch_addr, 0, [W * q_node, 1 * ch_hop]),
            index_read(ch_val, chain, ch_addr),
            reglu(out, ch_in, ch_val) ].
% --- CSR chains, runtime I: the two offsets are independent reads; their
% difference is depth+1, so I < depth+1 is the in-range check that replaces
% the dense table's NONE padding. The hop is masked before the address,
% so an out-of-range read never happens and the affine stays exact.
lower(csr_runtime, _, _, _, Ops) :- !,
    Ops = [ affine(cs_v1, 1, [1 * q_node]),
            index_read(cs_start, csr_off, q_node),
            index_read(cs_end, csr_off, cs_v1),
            affine(cs_len, 0, [1 * cs_end, -1 * cs_start]),
            boolean(cs_in, lt(q_hop, cs_len)),
            reglu(cs_hop, cs_in, q_hop),
            affine(cs_addr, 0, [1 * cs_start, 1 * cs_hop]),
            index_read(cs_val, csr_chain, cs_addr),
            reglu(out, cs_in, cs_val) ].
% --- CSR chains, fixed I: I > D is NONE at compile time; otherwise the
% same offset reads and per-node check, with I folded into the address.
lower(csr(I), _, D, _, Ops) :- !,
    must_be(nonneg, I),
    (   I > D
    ->  const_out(0, Ops)
    ;   Ops = [ affine(cs_v1, 1, [1 * q_node]),
                index_read(cs_start, csr_off, q_node),
                index_read(cs_end, csr_off, cs_v1),
                affine(cs_len, 0, [1 * cs_end, -1 * cs_start]),
                boolean(cs_in, gt(cs_len, I)),
                affine(cs_addr, 0, [1 * cs_start, I * cs_in]),
                index_read(cs_val, csr_chain, cs_addr),
                reglu(out, cs_in, cs_val) ]
    ).
% --- binary lifting, fixed I: one read per set bit; I >= 2^L is NONE.
lower(lift(I), _, _, L, Ops) :- !,
    must_be(nonneg, I),
    (   I >= 1 << L
    ->  const_out(0, Ops)
    ;   I =:= 0
    ->  copy_node(Ops)
    ;   Lm is L - 1,
        findall(K, (between(0, Lm, K0), K is Lm - K0, I /\ (1 << K) =\= 0), Bits),
        lift_fixed(Bits, q_node, Ops)
    ).
% --- binary lifting, runtime I: L rounds, largest jump first
% (compare, read, select, subtract), then the explicit I >= 2^L guard.
lower(lift_runtime, _, _, L, Ops) :- !,
    Top is L - 1,
    lift_rounds(Top, q_node, q_hop, Last, Rounds),
    Range is 1 << L,
    append(Rounds,
           [ boolean(lr_ok, lt(q_hop, Range)),
             reglu(out, lr_ok, Last) ],
           Ops).
% --- DFS interval labels: three independent reads, two compares.
lower(interval, _, _, _, Ops) :- !,
    Ops = [ index_read(iv_tin_a, tin, q_anc),
            index_read(iv_tout_a, tout, q_anc),
            index_read(iv_tin_v, tin, q_node),
            boolean(out, and(le(iv_tin_a, iv_tin_v), lt(iv_tin_v, iv_tout_a))) ].
% --- count-to-dot: shared(A, B) = M[A] . M[B] without materializing M.
% For each side, #anc(x) comes from the anc_count table (one read) or the
% chain row sum (D+1 independent reads). Then, for k = 0..D, the depth-k
% ancestor is chain entry #anc(x) - 1 - k (nearest-first storage), masked
% to index 0 and to NONE when k >= #anc(x). Equal non-NONE pairs count.
lower(count_dot(Cnt), _, D, _, Ops) :- !,
    count_dot_ops(Cnt, D, _, _, C, Ops0),
    append(Ops0, [affine(out, 0, [1 * C])], Ops).
% --- tree distance: dist = #anc(A) + #anc(B) - 2 shared(A, B)
% = |M[A] - M[B]|^2, which is depth(A) + depth(B) - 2 (shared - 1).
lower(tree_dist(Cnt), _, D, _, Ops) :- !,
    count_dot_ops(Cnt, D, CA, CB, C, Ops0),
    append(Ops0, [affine(out, 0, [1 * CA, 1 * CB, -2 * C])], Ops).
lower(Strategy, _, _, _, _) :-
    domain_error(ancestry_strategy, Strategy).

count_dot_ops(Cnt, D, CA, CB, cd_shared, Ops) :-
    must_be(oneof([table, rowsum]), Cnt),
    side_count(Cnt, a, q_node, D, CA, OpsA),
    side_count(Cnt, b, q_anc, D, CB, OpsB),
    numlist(0, D, Ks),
    W is D + 1,
    foldl(aligned_read(a, q_node, CA, W), Ks, OpsAl, []),
    foldl(aligned_read(b, q_anc, CB, W), Ks, OpsBl, []),
    maplist(hit_op, Ks, Hits, HitOps),
    findall(1 * H, member(H, Hits), Terms),
    append([OpsA, OpsB, OpsAl, OpsBl, HitOps,
            [affine(cd_shared, 0, Terms)]], Ops).

cd_name(Side, Tag, K, Name) :- format(atom(Name), 'cd_~w_~w_~d', [Side, Tag, K]).

side_count(table, Side, In, _, Cnt, [index_read(Cnt, anc_count, In)]) :-
    format(atom(Cnt), 'cd_~w_cnt', [Side]).
side_count(rowsum, Side, In, D, Cnt, Ops) :-
    format(atom(Cnt), 'cd_~w_cnt', [Side]),
    W is D + 1,
    numlist(0, D, Is),
    foldl(row_entry(Side, In, W), Is, Ops0, []),
    findall(1 * Nz, (member(I, Is), cd_name(Side, nz, I, Nz)), Terms),
    append(Ops0, [affine(Cnt, 0, Terms)], Ops).

row_entry(Side, In, W, I) -->
    { cd_name(Side, ra, I, Addr), cd_name(Side, rv, I, Val),
      cd_name(Side, nz, I, Nz) },
    [ affine(Addr, I, [W * In]),
      index_read(Val, chain, Addr),
      boolean(Nz, gt(Val, 0)) ].

aligned_read(Side, In, Cnt, W, K) -->
    { cd_name(Side, ok, K, Ok), cd_name(Side, raw, K, Raw),
      cd_name(Side, idx, K, Idx), cd_name(Side, addr, K, Addr),
      cd_name(Side, val, K, Val), cd_name(Side, anc, K, Anc),
      Bias is -1 - K },
    [ boolean(Ok, gt(Cnt, K)),                 % k =< depth(x)
      affine(Raw, Bias, [1 * Cnt]),            % depth(x) - k, maybe < 0
      reglu(Idx, Ok, Raw),                     % masked to 0 when out
      affine(Addr, 0, [W * In, 1 * Idx]),
      index_read(Val, chain, Addr),
      reglu(Anc, Ok, Val) ].                   % NONE when out

hit_op(K, Hit, boolean(Hit, and(gt(A, 0), eq(A, B)))) :-
    cd_name(a, anc, K, A),
    cd_name(b, anc, K, B),
    cd_name(hit, k, K, Hit).

read_chain(R, Table, Prefix, In, Ops) :-
    read_chain_(1, R, Table, Prefix, In, Ops).

read_chain_(K, R, Table, _, In, [index_read(out, Table, In)]) :- K =:= R, !.
read_chain_(K, R, Table, Prefix, In, [index_read(Name, Table, In) | Ops]) :-
    w(Prefix, K, Name),
    K1 is K + 1,
    read_chain_(K1, R, Table, Prefix, Name, Ops).

walk_rounds(K, D, A, A, []) :- K >= D, !.
walk_rounds(K, D, A, Last, Ops) :-
    w(wr_p, K, P), w(wr_c, K, C), w(wr_a, K, A1),
    Ops = [ index_read(P, parent, A),
            boolean(C, gt(q_hop, K)),
            select(A1, C, P, A)
          | Rest ],
    K1 is K + 1,
    walk_rounds(K1, D, A1, Last, Rest).

walk_path(K, D, _, [], []) :- K > D, !.
walk_path(K, D, Prev, [index_read(Name, parent, Prev) | Ops], [Name | Names]) :-
    w(wi_a, K, Name),
    K1 is K + 1,
    walk_path(K1, D, Name, Ops, Names).

or_hits([X], eq(X, q_anc)) :- !.
or_hits([X | Xs], or(eq(X, q_anc), E)) :- or_hits(Xs, E).

lift_fixed([K], In, [index_read(out, T, In)]) :- !, jump_name(K, T).
lift_fixed([K | Ks], In, [index_read(Name, T, In) | Ops]) :-
    jump_name(K, T),
    w(lf_a, K, Name),
    lift_fixed(Ks, Name, Ops).

lift_rounds(K, A, _R, A, []) :- K < 0, !.
lift_rounds(K, A, R, Last, Ops) :-
    jump_name(K, T),
    Step is 1 << K,
    Neg is -Step,
    w(lr_t, K, Take), w(lr_j, K, J), w(lr_a, K, A1), w(lr_r, K, R1),
    Ops = [ boolean(Take, ge(R, Step)),
            index_read(J, T, A),
            select(A1, Take, J, A),
            affine(R1, 0, [1 * R, Neg * Take])
          | Rest ],
    K1 is K - 1,
    lift_rounds(K1, A1, R1, Last, Rest).

% ---------------------------------------------------------------------------
% Evaluation helpers (host prep vs circuit evaluation kept separate)
% ---------------------------------------------------------------------------

%% anc_init_state(+Decls, +Tables, -State) is det.
%  Host work: load only the tables this lowering declares.
anc_init_state(Decls, Tables, State) :-
    Decls = decls(TDecls, _),
    cir_init_state(Decls, S0),
    foldl(load_table(Tables), TDecls, S0, State).

load_table(Tables, state_table(Name, _, _), S0, S) :-
    table_values(Name, Tables, Values),
    cir_set_table(S0, Name, Values, S).

table_values(parent, T, T.parent) :- !.
table_values(chain, T, T.chain) :- !.
table_values(csr_off, T, T.csr_off) :- !.
table_values(csr_chain, T, T.csr_chain) :- !.
table_values(tin, T, T.tin) :- !.
table_values(tout, T, T.tout) :- !.
table_values(anc_count, T, T.anc_count) :- !.
table_values(Name, T, Values) :-
    atom_concat(jump, KA, Name),
    atom_number(KA, K),
    nth0(K, T.jumps, Values).

%% anc_set_query(+State0, +Node, +Hops, +A, -State) is det.
%  Host work: write the query wires and clear the halt wires.
anc_set_query(S0, Node, Hops, A, S) :-
    cir_set_wire(S0, q_node, Node, S1),
    cir_set_wire(S1, q_hop, Hops, S2),
    cir_set_wire(S2, q_anc, A, S3),
    cir_set_wire(S3, fail, 0, S4),
    cir_set_wire(S4, incomplete, 0, S5),
    S = S5.put(status, ok).

%% anc_eval(+Decls, +Compiled, +State0, -State) is det.
%  Circuit work only.
anc_eval(Decls, Compiled, S0, S) :-
    cir_eval_compiled(Decls, Compiled, S0, S).

anc_out(State, Out) :-
    cir_get_wire(State, out, Out0),
    Out is integer(Out0).

% ---------------------------------------------------------------------------
% Metrics
% ---------------------------------------------------------------------------

%% anc_circuit_metrics(+Decls, +Ops, -Metrics) is det.
%  Metrics = metrics{ops:, depth:, reads:, dependent_reads:} where ops and
%  depth are the compiled (macro-expanded) op count and SSA critical path
%  from bundle_circuit_metrics/4, reads counts index_read ops and
%  dependent_reads is the largest number of index_reads on one dependency
%  path. width is the largest number of ops at one SSA level.
anc_circuit_metrics(Decls, Ops, metrics{ops: OpCount, depth: Depth,
                                        width: Width, reads: Reads,
                                        dependent_reads: DepReads}) :-
    bundle_circuit_metrics(Decls, Ops, OpCount, Depth),
    cir_compile_ops(Decls, Ops, Compiled),
    include([Op]>>(Op = index_read(_, _, _)), Compiled, ReadOps),
    length(ReadOps, Reads),
    empty_assoc(E),
    foldl(read_depth_op, Compiled, E-0, _-DepReads),
    foldl(level_op, Compiled, E-[], _-Levels),
    msort(Levels, Sorted),
    clumped_counts(Sorted, Counts),
    max_list([0 | Counts], Width),
    assertion(max_list([0 | Levels], Depth)).

%% SSA level of each op (1 + deepest input), the rule bundle_circuit_metrics/4
%  uses for depth. Width = most ops sharing one level.
level_op(Op, M0-Ls0, M-[Lvl | Ls0]) :-
    op_out_deps(Op, Out, Deps),
    maplist(dep_read_depth(M0), Deps, Ds),
    max_list([0 | Ds], DIn),
    Lvl is DIn + 1,
    put_assoc(Out, M0, Lvl, M).

clumped_counts(Sorted, Counts) :-
    clumped(Sorted, Pairs),
    pairs_values(Pairs, Counts).

read_depth_op(Op, M0-Max0, M-Max) :-
    (   op_out_deps(Op, Out, Deps)
    ->  maplist(dep_read_depth(M0), Deps, Ds),
        max_list([0 | Ds], DIn),
        ( Op = index_read(_, _, _) -> DOut is DIn + 1 ; DOut = DIn ),
        put_assoc(Out, M0, DOut, M),
        Max is max(Max0, DOut)
    ;   M = M0, Max = Max0
    ).

dep_read_depth(M, W, D) :- ( get_assoc(W, M, D0) -> D = D0 ; D = 0 ).

op_out_deps(affine(O, _, Ts), O, Ds) :- !,
    findall(W, (member(_ * W, Ts), atom(W)), Ds).
op_out_deps(reglu(O, A, B), O, Ds) :- !, include(atom, [A, B], Ds).
op_out_deps(index_read(O, _, I), O, Ds) :- !, include(atom, [I], Ds).
op_out_deps(boolean(O, E), O, Ds) :- !, expr_atoms(E, Ds).

expr_atoms(E, Ds) :-
    (   atom(E) -> Ds = [E]
    ;   compound(E)
    ->  E =.. [_ | Args],
        maplist(expr_atoms, Args, Dss),
        append(Dss, Ds)
    ;   Ds = []
    ).
