% declarative_number_codec_parity.pl - SWI side of
% tests/test_declarative_number_codec_parity.py.
%
%   swipl tests/declarative_number_codec_parity.pl generate SPEC CLASS
%       writes the generated Python codec for CLASS in spec file SPEC;
%   swipl tests/declarative_number_codec_parity.pl decode SPEC CLASS
%       reads a JSON list of codes on stdin and writes SWI's dnc_decode/4
%       result for each, as a Prolog term string.
%
% In a code, a JSON array of two items becomes a C-S pair; any other array
% stays a list and a string stays a string, so malformed Python pairs
% reach dnc_decode/4 as malformed terms.

:- use_module(library(http/json)).
:- use_module(library(main)).
:- use_module(library(apply)).
:- use_module('../src/unifyweaver/targets/declarative_number_codec').
:- initialization(main, main).

main([generate, Spec, Class]) :- !,
    spec:consult(Spec),
    dnc_generate_python(spec, Class, Code),
    write(Code).
main([decode, Spec, Class]) :- !,
    spec:consult(Spec),
    json_read_dict(current_input, Codes),
    maplist(decode_text(Class), Codes, Texts),
    json_write(current_output, Texts, [width(0)]).
main(Args) :-
    format(user_error, "usage: generate|decode SPEC CLASS~n got ~q~n", [Args]),
    halt(2).

decode_text(Class, Code, Text) :-
    (   is_list(Code) -> maplist(to_pair, Code, Pairs) ; Pairs = Code ),
    dnc_decode(spec, Class, Pairs, Result),
    term_string(Result, Text).

to_pair([C, S], C-S) :- !.
to_pair(X, X).
