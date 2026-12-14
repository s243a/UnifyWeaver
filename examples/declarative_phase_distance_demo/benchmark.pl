:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Sequential SWI-Prolog reference. All arms run in this process.
:- module(phase_distance_benchmark, []).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(terms), [term_size/2]).
:- use_module(library(plunit)).
:- use_module(tree_distance_phases).
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry').
:- use_module('../../src/unifyweaver/targets/wam_circuit_ir',
              [cir_compile_ops/3, cir_get_status/2]).
:- ensure_loaded(test_tree_distance_phases).
:- initialization(main, main).

main :-
    run_tests(tree_distance_phases),
    current_prolog_flag(version_data, Version),
    current_prolog_flag(arch, Arch),
    format('CPU ~w ~w, sequential, no transfers~n', [Version, Arch]),
    workload(Parents, Pairs),
    prepare(native, prepare_tree(Parents, Tree), Tree),
    prepare(circuit, build_circuit(Parents, Forest, Kernel), Kernel),
    maplist(reference(Forest), Pairs, Expected),
    Arms = [integer, single_phase, single_decoded, phase, decoded, circuit],
    Sizes = [1, 16, 64, 256],
    forall(member(Size, Sizes),
           preflight(Size, Pairs, Expected, Arms, Tree, Kernel)),
    format('Parity OK: 256 pairs, all arms and sizes against anc_spec_dist/4~n'),
    format('batch,arm,median_us_per_batch,pairs_per_second~n'),
    forall(member(Size, Sizes),
           ( batches(Pairs, Size, Batches),
             forall(member(Arm, Arms),
                    measure(Size, Arm, Tree, Kernel, Batches)) )).

% Complete binary tree. Include duplicates, self, root, sibling and deep LCA.
workload([0|Rest], Pairs) :-
    findall(P, (between(2, 255, I), P is I // 2), Rest),
    findall(A-B, (between(0, 249, J),
                  A is 1 + (37*J + 11) mod 255,
                  B is 1 + (J*J + 53*J + 7) mod 255), Tail),
    Pairs = [1-1, 1-255, 128-129, 255-128, 63-254, 128-129|Tail].

prepare(Name, Goal, Prepared) :-
    get_time(Start),
    call(Goal),
    get_time(End),
    Ms is (End - Start) * 1000,
    term_size(Prepared, Words),
    current_prolog_flag(address_bits, Bits),
    Bytes is Words * (Bits // 8),
    format('~w preparation: ~3f ms, prepared term: ~d bytes~n', [Name, Ms, Bytes]).

% Separate #4449 baseline, using the same evaluator as its SWI tests.
build_circuit(Parents, Forest, kernel(Decls, Compiled, Initial)) :-
    anc_forest_from_parents(Parents, Forest),
    anc_build_tables(Forest, Tables, _),
    anc_lower(tree_dist(table), Forest, Decls, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    anc_init_state(Decls, Tables, Initial).

circuit_pair(kernel(Decls, Compiled, Initial), A-B, D) :-
    anc_set_query(Initial, A, 0, B, Query),
    anc_eval(Decls, Compiled, Query, Done),
    cir_get_status(Done, ok),
    anc_out(Done, D).

reference(Forest, A-B, D) :- anc_spec_dist(Forest, A, B, D).

% Each size partitions exactly the same ordered stream, including size 1.
batches([], _, []).
batches([P|Ps], Size, [Batch|More]) :-
    length(Batch, Size),
    append(Batch, Rest, [P|Ps]),
    batches(Rest, Size, More).

run_batch(circuit, _, Kernel, Pairs, Results) :- !,
    maplist(circuit_pair(Kernel), Pairs, Results).
run_batch(Mode, Tree, _, Pairs, Results) :-
    distance_batch(Tree, Mode, Pairs, Results).

preflight(Size, Pairs, Expected, Arms, Tree, Kernel) :-
    batches(Pairs, Size, Batches),
    forall(member(Arm, Arms),
           (   maplist(run_batch(Arm, Tree, Kernel), Batches, Rows),
               append(Rows, Outputs),
               maplist(as_integer(Arm), Outputs, Actual),
               Actual == Expected
           ->  true
           ;   throw(error(parity_failed(Arm, Size), _))
           )).

as_integer(integer, D, D).
as_integer(circuit, D, D).
as_integer(single_phase, Code, D) :- decode_single(Code, value(D)).
as_integer(single_decoded, value(D), D).
as_integer(phase, Code, D) :- decode_distance(Code, value(D)).
as_integer(decoded, value(D), D).

% SWI evaluates each result eagerly. Discard each batch before the next.
sweep(Arm, Tree, Kernel, Batches) :-
    forall(member(Batch, Batches), run_batch(Arm, Tree, Kernel, Batch, _)).

measure(Size, Arm, Tree, Kernel, Batches) :-
    length(Batches, Count),
    Run = sweep(Arm, Tree, Kernel, Batches),
    call(Run),
    findall(Seconds,
            ( between(1, 7, _),
              get_time(Start),
              forall(between(1, 2, _), call(Run)),
              get_time(End),
              Seconds is (End - Start) / (2 * Count)
            ), Samples),
    msort(Samples, [_, _, _, Median, _, _, _]),
    Us is Median * 1.0e6,
    Rate is Size / Median,
    format('~d,~w,~3f,~0f~n', [Size, Arm, Us, Rate]).
