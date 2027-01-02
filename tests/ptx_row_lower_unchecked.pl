:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_row_lower_unchecked.pl - test helper: lower a predicate with the row
% lowering's own clause chain, without asking the classifier first.
%
%   swipl tests/ptx_row_lower_unchecked.pl < in.json > export.json
%
% The classifier (ptx_body_shape.pl) refuses clauses it can't prove
% exclusive, so through ptx_row_lower/5 a clause that collected a list and
% then failed is never followed by one that succeeds for the same input.
% The lowering's chain ( B1 -> true ; B2 -> true ; fail ) does not rely on
% that proof, and list packing (PTX_PREDICATE_BODIES.md §10.7) must not
% either ([dot]). tests/test_ptx_rows.py pins it with overlapping clauses.
%
% in.json: {"program_text": "...", "facts": "...", "predicate": "p/3",
%           "tables": ["wit/2"], "mode": "p(+, +, -)", "ids": 5,
%           "list_pack": "store"}.

:- use_module(library(http/json)).
:- use_module(library(main)).
:- use_module('../src/unifyweaver/targets/ptx_row_lower').
:- use_module('../src/unifyweaver/targets/ptx_body_shape', [ptx_shape_context/2]).

:- initialization(main, main).

main :-
    json_read_dict(user_input, In),
    terms(In.program_text, Program),
    terms(In.facts, Facts),
    term_string(PI, In.predicate),
    term_string(Mode, In.mode),
    atom_string(Pack, In.list_pack),
    findall(TI-Rows,
            ( member(TS, In.tables), term_string(TI, TS), TI = N/A,
              findall(F, ( member(F, Facts), functor(F, N, A) ), Rows) ),
            Tables),
    ( memberchk((:- ptx_id_inputs(PI, IdPos)), Program) -> true ; IdPos = [] ),
    ptx_shape_context(Program, Shape),
    Ctx = ctx{program:Program, shape:Shape, tables:Tables, n:In.ids, checked:[], named:[],
              options:[list_pack(Pack)], id_inputs:IdPos, loop:none,
              list_outputs:[], widths:[]},
    ptx_row_lower:compile_top(PI, Mode, Ctx, E0),
    json_write_dict(user_output, E0.put(_{checked:[], ids:In.ids, id_inputs:IdPos}),
                    [width(0)]),
    nl.

terms(Text, Terms) :-
    setup_call_cleanup(open_string(Text, S), read_all(S, Terms), close(S)).

read_all(S, Terms) :-
    read_term(S, T, []),
    (   T == end_of_file -> Terms = []
    ;   Terms = [T|Rest], read_all(S, Rest)
    ).
