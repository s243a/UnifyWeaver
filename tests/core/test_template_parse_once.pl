:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
%
% test_template_parse_once.pl - a {{match}} block is parsed once, not on
% every render, in both template engines.
%
% Run: swipl -q -g run_tests -t halt tests/core/test_template_parse_once.pl
%
%   pattern_stache   load_stache_file/2 stores the parsed template; a
%                    loaded template must render exactly what the same
%                    text renders through the scanning renderer (which
%                    a template given as a string still uses).
%   template_system  parse_match_cases/3 keeps its answer per block text.
%
% Tests marked nondet go through the scanning renderer, which leaves a
% choice point (as it did before this change).
%
% The cost tests count inferences, not time, so they do not depend on
% the machine: before the change a 40-case block cost about 200 times a
% 5-case one to render; the bound here is 6 times.

:- use_module('../../src/unifyweaver/core/pattern_stache').
:- use_module('../../src/unifyweaver/core/template_system').
:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).

header("{{! dialect(pattern_stache, 1) }}\n").

loaded(Body, Template) :-
    tmp_file(parse_once_test, Base), atom_concat(Base, '.stache', Path),
    header(H),
    setup_call_cleanup(open(Path, write, S), ( write(S, H), write(S, Body) ), close(S)),
    setup_call_cleanup(true, load_stache_file(Path, Template), delete_file(Path)).

% N statement-shaped cases f1(A, Out) .. fN(A, Out)
block(N, Text) :-
    numlist(1, N, L),
    maplist([I, S]>>format(string(S), "{{case f~d(A, Out)}}    {{Out}} = K.f~d({{A}})~n", [I, I]), L, Ss),
    atomics_to_string(["{{match goal}}\n" | Ss], B), string_concat(B, "{{/match}}", Text).

literal_block(N, Text) :-
    numlist(1, N, L),
    maplist([I, S]>>format(string(S), "{{case f~d}}    {{Out}} = K.f~d({{A}})~n", [I, I]), L, Ss),
    atomics_to_string(["{{match part}}\n" | Ss], B), string_concat(B, "{{/match}}", Text).

inferences(Goal, N) :-
    statistics(inferences, A), \+ \+ call(Goal), statistics(inferences, B), N is B - A.

both(Body, Dict, Result) :-
    loaded(Body, T),
    render_stache(T, Dict, Result),
    render_stache(Body, Dict, FromString),
    assertion(Result == FromString).

:- begin_tests(stache_parse_once).

test(every_case_of_a_large_block) :-
    block(25, Body), loaded(Body, T),
    forall(between(1, 25, I),
           ( format(atom(F), 'f~d', [I]), G =.. [F, x, y],
             render_stache(T, [goal=G], R),
             format(string(Want), "    y = K.f~d(x)~n", [I]),
             assertion(R == Want),
             render_stache(Body, [goal=G], S), assertion(S == R) )).

test(no_case_and_no_key_render_the_default) :-
    Body = "<{{match k}}{{case a}}A{{default}}D {{X}}{{/match}}>",
    both(Body, [k=zzz, 'X'=1], R1), assertion(R1 == "<D 1>"),
    both(Body, ['X'=1], R2), assertion(R2 == "<D 1>"),
    both("<{{match k}}{{case a}}A{{/match}}>", [k=zzz], R3), assertion(R3 == "<>").

test(bindings_shadow_inside_the_case_only) :-
    both("{{X}}|{{match k}}{{case f(X)}}{{X}}{{/match}}|{{X}}", [k=f(inner), 'X'=outer], R),
    assertion(R == "outer|inner|outer").

test(quoted_and_plain_interpolation) :-
    both("{{match k}}{{case f(X)}}{{X}} {{q:X}}{{/match}}", [k=f('a b')], R),
    assertion(R == "a b 'a b'").

test(unknown_key_stays_verbatim) :-
    both("{{nope}} {{match k}}{{case a}}{{q:nope}}{{/match}}", [k=a], R),
    assertion(R == "{{nope}} {{q:nope}}").

test(an_inserted_value_is_not_scanned_again) :-
    both("{{match k}}{{case f(X)}}{{X}}{{/match}}", [k=f('{{Y}}'), 'Y'=leak], R),
    assertion(R == "{{Y}}").

test(nested_blocks) :-
    Body = "{{match k}}{{case f(X)}}[{{match g}}{{case g(Y)}}{{X}}{{Y}}{{default}}none{{/match}}]{{/match}}",
    both(Body, [k=f(a), g=g(b)], R1), assertion(R1 == "[ab]"),
    both(Body, [k=f(a), g=other], R2), assertion(R2 == "[none]").

test(two_blocks_in_sequence, [nondet]) :-
    both("{{match k}}{{case a}}A{{/match}}-{{match g}}{{case b}}B{{/match}}", [k=a, g=b], R),
    assertion(R == "A-B").

test(first_match_still_wins, [nondet]) :-
    both("{{match k}}{{case p(a, _)}}one{{case p(_, b)}}two{{/match}}", [k=p(a, b)], R),
    assertion(R == "one").

test(nonground_dispatch_still_refused, [throws(error(pattern_stache(nonground_dispatch(k, _)), _))]) :-
    loaded("{{match k}}{{case f(X)}}{{X}}{{/match}}", T),
    render_stache(T, [k=f(_)], _).

test(the_dict_is_not_bound_by_rendering, [nondet]) :-
    loaded("{{match k}}{{case f(X)}}{{X}}{{/match}}", T),
    render_stache(T, [k=f(a)], R1), render_stache(T, [k=f(b)], R2),
    assertion(R1 == "a"), assertion(R2 == "b").

test(the_loaded_template_is_still_its_text) :-
    Body = "{{match k}}{{case a}}A{{/match}}",
    loaded(Body, T),
    assertion(T == stache(1, Body)).

test(the_same_text_from_two_files_and_a_changed_file, [nondet]) :-
    loaded("{{match k}}{{case a}}one{{/match}}", T1),
    loaded("{{match k}}{{case a}}one{{/match}}", T2),
    loaded("{{match k}}{{case a}}two{{/match}}", T3),
    render_stache(T1, [k=a], R1), render_stache(T2, [k=a], R2), render_stache(T3, [k=a], R3),
    assertion(R1 == "one"), assertion(R2 == "one"), assertion(R3 == "two").

test(a_term_built_by_hand_is_scanned_as_before, [nondet]) :-
    % not loaded, so not checked: the bad case in the branch not taken goes unnoticed
    render_stache(stache(1, "{{match k}}{{case a}}A{{case b}}{{match g}}{{case f(}}x{{/match}}{{/match}}"), [k=a], R),
    assertion(R == "A").

% A loaded template renders deterministically. plunit only warns about a
% leftover choicepoint, which the C++ template suite's CI step counts as a
% failure; this makes the cause show up here. (fill_segment/3 once took
% the dict first, so both of its clauses matched every call.)
test(a_loaded_template_renders_without_a_choicepoint) :-
    Body = "<{{match k}}{{case a(X)}}A {{X}} {{q:X}}{{default}}D{{/match}}> {{Y}} {{missing}}",
    loaded(Body, T),
    forall(member(Dict, [[k=a(1), 'Y'=2], [k=b, 'Y'=2], ['Y'=2]]),
           ( call_cleanup(render_stache(T, Dict, _), Det = true),
             assertion(Det == true) )).

test(cost_does_not_grow_with_the_number_of_cases) :-
    block(5, B5), block(40, B40), loaded(B5, T5), loaded(B40, T40),
    inferences(render_stache(T5, [goal=f5(x, y)], _), N5),
    inferences(render_stache(T40, [goal=f40(x, y)], _), N40),
    assertion(N40 < 6 * N5).

:- end_tests(stache_parse_once).

:- begin_tests(mustache_parse_once).

test(a_second_render_is_the_same) :-
    literal_block(12, T),
    render_template(T, [part=f7, 'A'=x, 'Out'=y], R1),
    render_template(T, [part=f7, 'A'=x, 'Out'=y], R2),
    render_template(T, [part=f3, 'A'=x, 'Out'=y], R3),
    assertion(R1 == "    y = K.f7(x)\n"), assertion(R2 == R1), assertion(R3 == "    y = K.f3(x)\n").

test(blocks_that_differ_only_in_a_body_are_kept_apart) :-
    render_template("{{match p}}{{case a}}one{{case b}}B{{/match}}", [p=a], R1),
    render_template("{{match p}}{{case a}}two{{case b}}B{{/match}}", [p=a], R2),
    render_template("{{match p}}{{case a}}one{{case b}}B{{/match}}", [p=a], R3),
    assertion(R1 == "one"), assertion(R2 == "two"), assertion(R3 == "one").

test(the_same_block_under_another_key_and_in_other_text) :-
    render_template("<{{match p}}{{case a}}A{{default}}D{{/match}}>", [p=a], R1),
    render_template("[{{match q}}{{case a}}A{{default}}D{{/match}}]", [q=zz], R2),
    assertion(R1 == "<A>"), assertion(R2 == "[D]").

test(nested_blocks_and_sections) :-
    T = "{{match o}}{{case a}}[{{match i}}{{case x}}AX{{case y}}AY{{/match}}]{{#f}}F{{/f}}{{case b}}B{{/match}}",
    render_template(T, [o=a, i=y, f=true], R1), render_template(T, [o=a, i=x], R2), render_template(T, [o=b], R3),
    assertion(R1 == "[AY]F"), assertion(R2 == "[AX]"), assertion(R3 == "B").

test(cost_does_not_grow_with_the_number_of_cases) :-
    literal_block(5, T5), literal_block(40, T40),
    D5 = [part=f5, 'A'=x, 'Out'=y], D40 = [part=f40, 'A'=x, 'Out'=y],
    render_template(T5, D5, _), render_template(T40, D40, _),          % the first render parses
    inferences(render_template(T5, D5, _), N5),
    inferences(render_template(T40, D40, _), N40),
    assertion(N40 < 6 * N5).

:- end_tests(mustache_parse_once).
