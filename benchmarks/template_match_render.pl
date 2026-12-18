:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
%
% template_match_render.pl - render time of a {{match}} block against its
% number of cases, for both template engines.
%
%   swipl -q -g main -t halt benchmarks/template_match_render.pl
%
% Each row renders one statement-sized case from a block of N cases:
%   stache file    pattern_stache, a .stache file loaded once, then rendered
%   stache string  pattern_stache, the same text given as a string each time
%   mustache       template_system render_template/3, literal cases
% The first and the last case are both timed: a scan that stops at the
% chosen case would show there.

:- use_module('../src/unifyweaver/core/pattern_stache').
:- use_module('../src/unifyweaver/core/template_system').
:- use_module(library(lists)).
:- use_module(library(apply)).

main :-
    format("| Cases | Chosen | stache file (ms) | stache string (ms) | mustache (ms) |~n"),
    format("| --- | --- | --- | --- | --- |~n"),
    forall(member(N, [2, 5, 10, 20, 40]),
           forall(member(Which, [first, last]), row(N, Which))).

row(N, Which) :-
    ( Which == first -> I = 1 ; I = N ),
    stache_text(N, Stache), mustache_text(N, Mustache),
    format(atom(F), 'f~d', [I]), Goal =.. [F, v1, v2],
    tmp_file_stream(Path0, S0, [extension(stache)]),
    format(S0, "{{! dialect(pattern_stache, 1) }}~n~s", [Stache]), close(S0),
    load_stache_file(Path0, Loaded),
    G1 = render_stache(Loaded, [goal=Goal], R1),
    G2 = render_stache(Stache, [goal=Goal], R2),
    G3 = render_template(Mustache, [part=F, 'A'=v1, 'Out'=v2], R3),
    time_ms(G1, T1), time_ms(G2, T2), time_ms(G3, T3),      % timing leaves the results unbound
    call(G1), call(G2), call(G3),
    delete_file(Path0),
    format(string(Want), "    v2 = K.f~d(v1)~n", [I]),
    ( R1 == Want, R2 == Want, R3 == Want -> true ; throw(wrong_output(N, Which, R1, R2, R3)) ),
    format("| ~d | ~w | ~3f | ~3f | ~3f |~n", [N, Which, T1, T2, T3]).

stache_text(N, T) :-
    numlist(1, N, L),
    maplist([I, S]>>format(string(S), "{{case f~d(A, Out)}}    {{Out}} = K.f~d({{A}})~n", [I, I]), L, Ss),
    atomics_to_string(["{{match goal}}\n" | Ss], B), string_concat(B, "{{/match}}", T).

mustache_text(N, T) :-
    numlist(1, N, L),
    maplist([I, S]>>format(string(S), "{{case f~d}}    {{Out}} = K.f~d({{A}})~n", [I, I]), L, Ss),
    atomics_to_string(["{{match part}}\n" | Ss], B), string_concat(B, "{{/match}}", T).

% milliseconds a call, over enough calls to take about a fifth of a second
time_ms(Goal, Ms) :-
    time_n(Goal, 3, T0),
    Reps is max(3, min(20000, round(0.2 / max(T0 / 3, 1.0e-7)))),
    time_n(Goal, Reps, T),
    Ms is 1000 * T / Reps.

time_n(Goal, N, T) :-
    statistics(cputime, A),
    forall(between(1, N, _), \+ \+ call(Goal)),
    statistics(cputime, B),
    T is B - A.
