% test_declarative_number_codec.pl - SWI reference of the number codec
% (docs/proposals/DECLARATIVE_NUMBER_REPRESENTATION_PROPOSAL.md, first
% slice).
%
%   swipl -q -g run_tests -t halt tests/test_declarative_number_codec.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module('../src/unifyweaver/targets/declarative_number_codec').

:- dynamic
    tspec:number_class/2, tspec:number_repr/2,
    tspec:pinned_layout/2, tspec:decode_policy/2.

% The demo's declaration (examples/declarative_number_codec_demo/codec_spec.pl).
base_spec :-
    retractall(tspec:number_class(_, _)),
    retractall(tspec:number_repr(_, _)),
    retractall(tspec:pinned_layout(_, _)),
    retractall(tspec:decode_policy(_, _)),
    assertz(tspec:number_class(dist, grid(0, 999))),
    assertz(tspec:number_repr(dist, phase([layout(residue), moduli([7, 11, 13]),
                                           check_moduli(1), overflow(trap)]))),
    assertz(tspec:pinned_layout(dist, residue([7, 11, 13], [17]))),
    assertz(tspec:decode_policy(dist, [snap_margin(0.125), min_radius(0.5)])).

pin(Layout) :-
    retractall(tspec:pinned_layout(_, _)),
    assertz(tspec:pinned_layout(dist, Layout)).

level_pair(P, R, C-S) :- A is 2 * pi * R / P, C is cos(A), S is sin(A).

five_tail(T) :- dnc_encode(tspec, dist, 5, [_ | T]).

:- begin_tests(dnc_resolution, [setup(base_spec), cleanup(base_spec)]).

test(pinned_layout_resolves) :-
    dnc_resolved_layout(tspec, dist, L),
    L == residue([7, 11, 13], [17]).

% check_moduli(1) is a count: 16 meets the same rules as 17.
test(count_does_not_select_17, [cleanup(base_spec)]) :-
    pin(residue([7, 11, 13], [16])),
    dnc_resolved_layout(tspec, dist, residue(_, [16])).

test(two_check_moduli_for_count_1,
     [error(domain_error(check_moduli_count(1), [17, 19])), cleanup(base_spec)]) :-
    pin(residue([7, 11, 13], [17, 19])),
    dnc_resolved_layout(tspec, dist, _).

test(detection_rule, [error(domain_error(detects_one_bad_residue(1000), _)),
                      cleanup(base_spec)]) :-
    pin(residue([7, 11, 13], [2])),
    dnc_resolved_layout(tspec, dist, _).

test(moduli_must_cover, [error(domain_error(declared_moduli([7, 11, 13]), [9, 10, 11])),
                         cleanup(base_spec)]) :-
    pin(residue([9, 10, 11], [17])),
    dnc_resolved_layout(tspec, dist, _).

test(not_coprime, [error(domain_error(pairwise_coprime, _)), cleanup(base_spec)]) :-
    retractall(tspec:number_repr(_, _)),
    assertz(tspec:number_repr(dist, phase([layout(residue), moduli(auto),
                                           check_moduli(1), overflow(trap)]))),
    pin(residue([7, 11, 13], [14])),
    dnc_resolved_layout(tspec, dist, _).

test(no_pinned_layout, [error(existence_error(declaration, _)), cleanup(base_spec)]) :-
    retractall(tspec:pinned_layout(_, _)),
    dnc_resolved_layout(tspec, dist, _).

test(no_number_repr, [error(existence_error(declaration, _)), cleanup(base_spec)]) :-
    retractall(tspec:number_repr(_, _)),
    dnc_resolved_layout(tspec, dist, _).

test(no_decode_policy, [error(existence_error(declaration, _)), cleanup(base_spec)]) :-
    retractall(tspec:decode_policy(_, _)),
    dnc_encode(tspec, dist, 5, P),
    dnc_decode(tspec, dist, P, _).

test(wrap_not_in_first_slice, [error(domain_error(overflow(trap), _)), cleanup(base_spec)]) :-
    retractall(tspec:number_repr(_, _)),
    assertz(tspec:number_repr(dist, phase([layout(residue), moduli([7, 11, 13]),
                                           check_moduli(1), overflow(wrap(1001))]))),
    dnc_resolved_layout(tspec, dist, _).

:- end_tests(dnc_resolution).

:- begin_tests(dnc_codec, [setup(base_spec)]).

test(round_trip) :-
    forall(between(0, 999, X),
           ( dnc_encode(tspec, dist, X, P), dnc_decode(tspec, dist, P, value(X)) )).

test(overflow_low, [error(domain_error(in_grid(dist, 0, 999), -1))]) :-
    dnc_encode(tspec, dist, -1, _).

test(overflow_high, [error(domain_error(in_grid(dist, 0, 999), 1000))]) :-
    dnc_encode(tspec, dist, 1000, _).

test(all_single_substitutions_refused) :-
    Periods = [7, 11, 13, 17],
    aggregate_all(count,
        ( between(0, 999, X), dnc_encode(tspec, dist, X, P0),
          nth1(I, Periods, P), P1 is P - 1, between(0, P1, R), R =\= X mod P,
          level_pair(P, R, NP), nth1(I, P0, _, Rest), nth1(I, P2, NP, Rest),
          dnc_decode(tspec, dist, P2, refused(check_mismatch(_))) ),
        N),
    N =:= 44000.

test(two_errors_can_go_undetected) :-
    dnc_encode(tspec, dist, 0, [A7, A11, _, _]),
    R13 is 77 mod 13, R17 is 77 mod 17,
    level_pair(13, R13, P13), level_pair(17, R17, P17),
    dnc_decode(tspec, dist, [A7, A11, P13, P17], value(77)).

test(empty_list) :-
    dnc_decode(tspec, dist, [], refused(pair_count(4))).

test(too_few_pairs) :-
    five_tail(T), dnc_decode(tspec, dist, T, refused(pair_count(4))).

test(too_many_pairs) :-
    dnc_encode(tspec, dist, 5, P0), append(P0, [1.0-0.0], P),
    dnc_decode(tspec, dist, P, refused(pair_count(4))).

test(not_a_list) :-
    dnc_decode(tspec, dist, foo, refused(pair_count(4))).

test(nan_component) :-
    five_tail(T), N is nan,
    dnc_decode(tspec, dist, [N-0.0 | T], refused(not_finite(7))).

test(infinite_component) :-
    five_tail(T), I is inf,
    dnc_decode(tspec, dist, [I-0.0 | T], refused(not_finite(7))).

test(zero_pair) :-
    five_tail(T), dnc_decode(tspec, dist, [0.0-0.0 | T], refused(small_radius(7))).

test(small_pair) :-
    five_tail(T), dnc_decode(tspec, dist, [0.3-0.3 | T], refused(small_radius(7))).

test(exact_half_bin_tie) :-
    five_tail(T), A is 2 * pi * 0.5 / 7, C is cos(A), S is sin(A),
    dnc_decode(tspec, dist, [C-S | T], refused(near_half_bin(7))).

test(within_snap_margin_of_half_bin) :-
    five_tail(T), A is 2 * pi * 0.4 / 7, C is cos(A), S is sin(A),
    dnc_decode(tspec, dist, [C-S | T], refused(near_half_bin(7))).

test(inside_the_bin_snaps) :-
    dnc_encode(tspec, dist, 5, [_ | T]),
    A is 2 * pi * (5 + 0.3) / 7, C is cos(A), S is sin(A),
    dnc_decode(tspec, dist, [C-S | T], value(5)).

% Malformed pairs: a pair is exactly two numbers, C-S.
test(three_coordinate_pair) :-
    five_tail(T),
    dnc_decode(tspec, dist, [[1.0, 0.0, 123] | T], refused(not_finite(7))).

test(string_coordinates) :-
    five_tail(T),
    dnc_decode(tspec, dist, ["1.0"-"0.0" | T], refused(not_finite(7))),
    dnc_decode(tspec, dist, ["1.0"-0.0 | T], refused(not_finite(7))).

:- end_tests(dnc_codec).

% dot's note on #4456: the radius check must not square the components.
:- begin_tests(dnc_stable_norm, [setup(base_spec)]).

test(naive_norm_overflows, [error(evaluation_error(float_overflow))]) :-
    X is 1.5e308, _ is sqrt(X * X + X * X).

test(radius_of_huge_components) :-
    dnc_radius_at_least(1.5e308, 1.5e308, 0.5),
    dnc_radius_at_least(1.0e308, -1.0e308, 0.5),
    \+ dnc_radius_at_least(0.0, 0.0, 0.5),
    \+ dnc_radius_at_least(0.3, 0.3, 0.5),
    dnc_radius_at_least(0.5, 0.0, 0.5).

test(huge_scaled_code_decodes) :-
    dnc_encode(tspec, dist, 5, [C0-S0 | T]),
    C is C0 * 1.5e308, S is S0 * 1.5e308,
    dnc_decode(tspec, dist, [C-S | T], value(5)).

:- end_tests(dnc_stable_norm).

:- begin_tests(dnc_generated, [setup(base_spec)]).

test(generated_constants_and_table) :-
    dnc_generate_python(tspec, dist, Code),
    forall(member(Line, ["MODULI = (7, 11, 13)", "CHECK_MODULI = (17,)",
                         "SNAP_MARGIN = 0.125", "MIN_RADIUS = 0.5"]),
           sub_string(Code, _, _, _, Line)),
    aggregate_all(count, sub_string(Code, _, _, _, "\n    (("), Rows),
    Rows =:= 1000.

test(generated_reads_the_pinned_layout, [cleanup(base_spec)]) :-
    pin(residue([7, 11, 13], [16])),
    dnc_generate_python(tspec, dist, Code),
    once(sub_string(Code, _, _, _, "CHECK_MODULI = (16,)")).

policy(Policy) :-
    retractall(tspec:decode_policy(_, _)),
    assertz(tspec:decode_policy(dist, Policy)).

% Rationals are written as the float SWI uses for them, never as 1r8.
test(rational_policy_written_as_python_floats, [cleanup(base_spec)]) :-
    policy([snap_margin(1r8), min_radius(1r2)]),
    dnc_generate_python(tspec, dist, Code),
    once(sub_string(Code, _, _, _, "SNAP_MARGIN = 0.125\n")),
    once(sub_string(Code, _, _, _, "MIN_RADIUS = 0.5\n")),
    \+ sub_string(Code, _, _, _, "1r").

test(rational_policy_decodes_like_its_float, [cleanup(base_spec)]) :-
    dnc_encode(tspec, dist, 5, [C0-S0 | T]),
    C is C0 * 0.5, S is S0 * 0.5,
    policy([snap_margin(1r8), min_radius(1r2)]),
    dnc_decode(tspec, dist, [C-S | T], value(5)).

% SWI accepts an infinite min_radius (every code refused); Python cannot
% spell it as a literal, so generation rejects it up front.
test(non_finite_policy_value_rejected,
     [error(domain_error(python_finite_number, _)), cleanup(base_spec)]) :-
    R is inf,
    policy([snap_margin(0.125), min_radius(R)]),
    dnc_generate_python(tspec, dist, _).

% One component: the table row is a one-element tuple.
test(one_component_layout, [cleanup(base_spec)]) :-
    retractall(tspec:number_class(_, _)),
    retractall(tspec:number_repr(_, _)),
    assertz(tspec:number_class(dist, grid(4, 4))),
    assertz(tspec:number_repr(dist, phase([layout(residue), moduli([3]),
                                           check_moduli(0), overflow(trap)]))),
    pin(residue([3], [])),
    dnc_encode(tspec, dist, 4, Pairs),
    dnc_decode(tspec, dist, Pairs, value(4)),
    dnc_generate_python(tspec, dist, Code),
    once(sub_string(Code, _, _, _, "MODULI = (3,)")),
    once(sub_string(Code, _, _, _, "CHECK_MODULI = ()")),
    once(sub_string(Code, _, _, _, "\n    ((1.0, 0.0),),\n")).

:- end_tests(dnc_generated).
