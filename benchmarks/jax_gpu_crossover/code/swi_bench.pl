% SPDX-License-Identifier: MIT OR Apache-2.0
% Scratch (NOT PR code). #4468 distance_batch/4 as reference and SWI baseline.
% swipl swi_bench.pl ref|time < input.json
% The #4469 example directory: UW_DEMO_DIR, or examples/declarative_phase_distance_demo in this repo.
:- prolog_load_context(directory, Dir),
   (   getenv('UW_DEMO_DIR', Demo) -> true
   ;   atomic_list_concat([Dir, '/../../../examples/declarative_phase_distance_demo'], Demo)
   ),
   atomic_list_concat([Demo, '/tree_distance_phases'], Module),
   use_module(Module).
:- use_module(library(http/json)).
:- use_module(library(main)).
:- initialization(main, main).

parents(_{kind:"kary", n:N, k:K}, [0|Ps]) :- !,
    numlist(2, N, Is), maplist([I,P]>>(P is (I-2)//K + 1), Is, Ps).
parents(_{kind:"broom", n:N, h:H}, [0|Ps]) :-
    H1 is H+1, numlist(2, N, Is),
    maplist([I,P]>>(I =< H1 -> P is I-1 ; P = H1), Is, Ps).

load(In, Tree, Pairs, PrepMs) :-
    parents(In.shape, Parents),
    get_time(T0), prepare_tree(Parents, Tree), get_time(T1),
    PrepMs is (T1-T0)*1000,
    maplist([[A,B],A-B]>>true, In.pairs, Pairs).

main([ref]) :-
    json_read_dict(user_input, In, [value_string_as(string)]),
    load(In, Tree, Pairs, _),
    distance_batch(Tree, integer, Pairs, I), distance_batch(Tree, decoded, Pairs, D),
    maplist(term_string, I, IT), maplist(term_string, D, DT),
    json_write_dict(current_output, _{integer:IT, phase:DT}).
main([time]) :-
    json_read_dict(user_input, In, [value_string_as(string)]),
    load(In, Tree, Pairs, PrepMs),
    findall(_{size:S, mode:M, ms:Ms},
            ( member(S, In.sizes), length(Batch, S), append(Batch, _, Pairs),
              member(M, [integer, decoded]),
              distance_batch(Tree, M, Batch, _),          % warm-up
              findall(T, ( between(1, In.reps, _), garbage_collect,
                           get_time(A), distance_batch(Tree, M, Batch, _), get_time(B),
                           T is (B-A)*1000 ), Ms) ),
            Rows),
    json_write_dict(current_output, _{prepare_ms:PrepMs, rows:Rows}).
