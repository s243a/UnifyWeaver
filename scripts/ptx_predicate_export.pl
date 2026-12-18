:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Export a ptx_predicate/2 declaration, with its table facts, as JSON.
%
%   swipl scripts/ptx_predicate_export.pl -- FILE NAME/ARITY
%
% The -- is needed: without it swipl loads FILE itself as a script.
%
% FILE holds the declaration and the facts of its tables.
:- use_module('../src/unifyweaver/targets/ptx_predicate').
:- use_module(library(http/json)).
:- use_module(library(main)).
:- initialization(main, main).

main([File, PIText]) :-
    !,
    load_files(user:File, []),
    term_to_atom(PI, PIText),
    ptx_predicate_export(PI, Dict),
    json_write_dict(current_output, Dict, [width(0)]),
    nl.
main(_) :-
    format(user_error, "usage: swipl scripts/ptx_predicate_export.pl -- FILE NAME/ARITY~n", []),
    halt(2).
