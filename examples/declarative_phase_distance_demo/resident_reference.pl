:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Host-only codec generation and independent test oracle. No serving calls.
:- use_module(tree_distance_phases).
:- use_module('../../src/unifyweaver/targets/declarative_number_codec').
:- use_module(library(http/json)).
:- use_module(library(main)).
:- initialization(main, main).

main([codec]) :-
    dnc_generate_python(tree_distance_phases, dist, Source),
    write(Source).
main([reference]) :-
    json_read_dict(current_input, Input),
    prepare_tree(Input.parents, Tree),
    maplist(pair, Input.pairs, Pairs),
    distance_batch(Tree, integer, Pairs, Integers),
    distance_batch(Tree, decoded, Pairs, Decoded),
    maplist(term_string, Integers, ScalarText),
    maplist(term_string, Decoded, PhaseText),
    json_write_dict(current_output, _{integer:ScalarText, phase:PhaseText}).
main([encoded]) :-
    % SWI's own encoding of each pair's integer distance, null for bad IDs.
    json_read_dict(current_input, Input),
    prepare_tree(Input.parents, Tree),
    maplist(encoded_row(Tree), Input.pairs, Rows),
    json_write(current_output, Rows).
main([decode]) :-
    json_read(current_input, Rows),
    maplist(decode_row, Rows, Results),
    json_write(current_output, Results).

pair([A, B], A-B).

decode_row(Row, Text) :-
    maplist(pair, Row, Code),
    decode_distance(Code, Result),
    term_string(Result, Text).

encoded_row(Tree, [A, B], Row) :-
    (   catch(distance_integer(Tree, A, B, D), _, fail)
    ->  dnc_encode(tree_distance_phases, dist, D, Pairs),
        findall([C, S], member(C-S, Pairs), Row)
    ;   Row = @(null)
    ).
