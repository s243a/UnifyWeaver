:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The sentences of tests/test_nested_grammar.pl as JSON, for
% tests/test_grammar_nested.py:
%
%   swipl tests/nested_grammar_cases.pl > cases.json
%
%   {"answers": [..], "short": [..], "random": [..]}, each a list of sentences

:- use_module(library(http/json)).
:- consult(test_nested_grammar).

:- initialization(write_nested_cases, main).

write_nested_cases :-
    findall(T, answer(T, _, _, _), Answers),
    short_nested_sentences(S), maplist(joined, S, Short),
    random_nested_sentences(6000, R), maplist(joined, R, Random),
    json_write_dict(user_output, _{answers:Answers, short:Short, random:Random}, [width(0)]),
    nl.

joined(Words, Text) :- atomic_list_concat(Words, ' ', Atom), atom_string(Atom, Text).
