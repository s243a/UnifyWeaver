% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
%   swipl -q -g main -t halt roles.pl < sentences.txt
% One JSON line per sentence: the grammar's status and, for each reading, who did what to whom as word positions.
:- use_module('../../src/unifyweaver/grammar/bounded_grammar').
:- use_module(library(http/json)).
:- use_module(library(readutil)).

main :- set_stream(user_input, encoding(utf8)),
    repeat, read_line_to_string(user_input, L),
    ( L == end_of_file -> ! ; answer(L), fail ).

answer(L) :-
    parse_sentence(L, result(Status0, _, _, Parses)), term_string(Status0, Status),
    findall(R, ( member(parse(H, _, Fs), Parses), reading(H, Fs, R) ), Rs),
    json_write_dict(current_output, _{text: L, status: Status, readings: Rs}, [width(0)]), nl.

% Each event with its verb's place, and each role with its noun's place.
reading(H, Fs, Rows) :-
    findall([VP, Role, NP],
            ( member(role(H, E, Role, X), Fs), member(unit(H, _, E, span(VP, _), _, _), Fs),
              ( member(np(H, X, _, head(NP), _), Fs) -> true ; member(unit(H, _, X, span(NP, _), _, _), Fs) ) ),
            Rows0),
    sort(Rows0, Rows).
