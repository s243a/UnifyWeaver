% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% soft_ancestry_dump.pl - write a seeded synthetic forest and its exact
% all-pairs tree distances as JSON, for benchmarks/soft_ancestry_resolver.py.
%
%   swipl benchmarks/soft_ancestry_dump.pl N ROOTS MAXDEPTH SEED OUT.json
%
% The forest is #4446's generator (anc_gen_forest/6, uniform shape); the
% distances come from #4449's host count-to-dot tables (anc_host_shared/4),
% node pairs 1..N, and 2,000 seeded pairs are rechecked against the
% counting spec (anc_spec_dist/4), which is too slow for all pairs.

:- use_module(library(main)).
:- use_module(library(http/json)).
:- use_module(library(apply)).
:- use_module(library(yall)).
:- use_module('../src/unifyweaver/targets/wam_circuit_ancestry').

:- initialization(main, main).

main([NA, RA, DA, SA, Out]) :-
    maplist(atom_number, [NA, RA, DA, SA], [N, R, D, S]),
    anc_gen_forest(N, R, D, S, uniform, F),
    anc_forest_info(F, N, Depth, _),
    numlist(1, N, Vs),
    maplist({F}/[V, P]>>anc_parent(F, V, P), Vs, Parents),
    anc_build_tables(F, Tables, _),
    anc_host_tables(F, Tables, Host),
    maplist({F}/[V, Dv]>>anc_spec_depth(F, V, Dv), Vs, Depths),
    pairs_keys_values(VD, Vs, Depths),
    maplist({VD, Host}/[A, Row]>>( memberchk(A-DA0, VD),
                        maplist({Host, A, DA0}/[B-DB0, X]>>( anc_host_shared(Host, A, B, C),
                                              X is DA0 + DB0 - 2 * (C - 1) ),
                                VD, Row) ),
            Vs, Dist),
    spot_check(F, N, Dist),
    setup_call_cleanup(
        open(Out, write, St),
        json_write_dict(St, _{n: N, roots: R, max_depth: Depth, seed: S,
                              parents: Parents, dist: Dist}, [width(0)]),
        close(St)).

spot_check(F, N, Dist) :-
    forall(( between(1, 2000, I),
             A is 1 + (I * 7919) mod N, B is 1 + (I * 104729 + 13) mod N ),
           ( nth1(A, Dist, Row), nth1(B, Row, X),
             anc_spec_dist(F, A, B, S),
             (   X =:= S -> true
             ;   domain_error(count_to_dot_matches_spec(A, B), X-S)
             ) )).
