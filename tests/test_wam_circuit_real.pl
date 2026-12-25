:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Real circuits (wam_circuit_real): float32 rounding, the static checks, the
% lowering of arithmetic expressions, the reference evaluator's status and
% validity rules, and the separation from exact circuits. Backend parity is
% in tests/test_wam_circuit_real_parity.py.
%
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_real.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).
:- use_module('../src/unifyweaver/targets/wam_circuit_real').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').

:- begin_tests(real_float32).

test(round_known, true(Fs == [1.0, 0.10000000149011612, 16777216.0, 16777220.0, 0.0, 0.0, -2.5])) :-
    % 2^24 + 1 and 2^24 + 3 are ties, and go to even.
    maplist(f32_round, [1, 0.1, 16777217, 16777219, 0, 1.0e-39, -2.5], Fs).
test(round_overflow, true(A-B-C == 3.4028234663852886e38-inf-neg_inf)) :-
    % 2^128 - 2^103 is halfway between the largest float32 and 2^128.
    Half is 2 ** 128 - 2 ** 103, Below is Half - 1, Neg is -Half,
    f32_round(Below, A), f32_round(Half, B), f32_round(Neg, C).
test(round_flush, true(A-B == 1.1754943508222875e-38-0.0)) :-
    Tiny is 2.0 ** -126, f32_round(Tiny, A),
    Sub is Tiny * 0.75, f32_round(Sub, B).
% The tie next to the smallest normal: decided on 24 bits, before the
% exponent limit, so 2^-126 - 2^-150 flushes.
test(round_at_smallest_normal, true(Fs == [0.0, 0.0, T, T, T, U])) :-
    T is 2.0 ** -126, U is T * (1 + 2.0 ** -23),
    maplist([D, F]>>( X is (1 + D) * (1 rdiv 2 ** 126), f32_round(X, F) ),
            [-1 rdiv 2 ** 23, -1 rdiv 2 ** 24, -1 rdiv 2 ** 26, 0, 1 rdiv 2 ** 25, 1 rdiv 2 ** 23], Fs).
test(bits_round_trip) :-
    set_random(seed(1)),
    forall(between(1, 2000, _),
           ( random_between(0x00800000, 0x7f7fffff, M), random_member(S, [0, 0x80000000]),
             B is M \/ S, f32_bits(F, B), f32_bits(F, B1), assertion(B1 =:= B) )).

:- end_tests(real_float32).

:- begin_tests(real_check).

c(Ops, real_circuit([real(x), real(v, 3), real(w, 2), bit(g), bit(m, 3)], Ops, [out(y, tol(0, 0))])).
check(Ops) :- c(Ops, C), cir_real_check(C).

test(ok) :- check([real(y, exp, [v], m)]).
test(vector_active_over_scalar) :- check([real(y, exp, [x], m)]).
test(unknown_fn, error(domain_error(real_fn, sin))) :- check([real(y, sin, [x], 1)]).
test(reduction_is_no_elementwise_fn, error(domain_error(real_fn, _))) :-
    check([real(y, logsumexp, [v, m], 1)]).
test(arity, error(domain_error(real_args(exp, 1), _))) :- check([real(y, exp, [x, x], 1)]).
test(unknown_wire, error(existence_error(real_wire, q))) :- check([real(y, exp, [q], 1)]).
test(kind, error(type_error(wire(real), g-bit))) :- check([real(y, exp, [g], 1)]).
test(guard_kind, error(type_error(wire(bit), x-real))) :- check([real(y, exp, [x], x)]).
test(sizes, error(domain_error(shapes(y, _), _))) :- check([real(y, add, [v, w], 1)]).
test(redefined, error(permission_error(redefine, real_wire, x))) :-
    check([real(x, exp, [x], 1), real(y, exp, [x], 1)]).
test(scalar_members, error(type_error(real_vector, x))) :- check([logsumexp(y, x, 1, 1, finite)]).
test(vector_active_on_reduction, error(domain_error(scalar_active(y), m))) :-
    check([logsumexp(y, v, 1, m, finite)]).
test(constant_overflow, error(domain_error(float32, 1.0e39))) :- check([real(y, add, [x, 1.0e39], 1)]).
test(extended_is_output_only, error(type_error(wire(real), e-extended))) :-
    check([logsumexp(e, v, m, 1, extended(neg_inf)), real(y, neg, [e], 1)]).
test(no_nan_option, error(domain_error(logsumexp_range, extended(nan)))) :-
    check([logsumexp(y, v, m, 1, extended(nan))]).
test(scalar_sum, error(type_error(real_vector, x))) :- check([sum(y, x, 1, 1)]).
test(mask_size_of_sum, error(domain_error(mask_of(w), m))) :- check([sum(y, w, m, 1)]).
test(named_sizes) :-
    cir_real_check(real_circuit([real(x, n), bit(m, n)], [sum(y, x, m, 1)], [out(y, tol(0, 0))])).
test(named_sizes_differ, error(domain_error(shapes(y, _), _))) :-
    cir_real_check(real_circuit([real(x, n), real(z, k)], [real(y, add, [x, z], 1)],
                                [out(y, tol(0, 0))])).
% The same names are refused in tests/test_wam_circuit_real_parity.py.
test(bad_size_names) :-
    forall(member(S, ['3', '_n', 'N', '', 'n-1', 'n m', 'é', 'nN']),
           ( catch(cir_real_check(real_circuit([real(x, S)], [sum(y, x, 1, 1)], [out(y, tol(0, 0))])),
                   error(E, _), true),
             assertion(E == domain_error(lane_count, S)) )).
test(size_names) :-
    forall(member(S, [n, n_1, k2]),
           cir_real_check(real_circuit([real(x, S)], [sum(y, x, 1, 1)], [out(y, tol(0, 0))]))).
test(too_many_members, error(resource_error(real_circuit_members))) :-
    cir_real_check(real_circuit([real(x, 16777217)], [sum(y, x, 1, 1)], [out(y, tol(0, 0))])).
test(exact_op, error(domain_error(real_op, _))) :- check([affine(y, 0, [1 * x])]).
test(output_is_an_input, error(existence_error(real_op_result, x))) :-
    cir_real_check(real_circuit([real(x)], [], [out(x, tol(0, 0))])).
test(bit_needs_band, error(domain_error(output_tolerance(y, bit), _))) :-
    check([compare(y, >, x, 0, 1)]).
test(fast) :-
    check([fast(real(a, exp, [x], 1)), fast(logsumexp(b, v, m, 1, finite)), fast(real(y, sigmoid, [a], 1))]).
test(fast_result_as_output) :- check([fast(real(y, exp, [x], 1))]).
test(no_fast_form) :-
    forall(( member(Op, [real(y, log1p, [x], 1), real(y, mul, [x, x], 1), sum(y, v, m, 1),
                         compare(y, >, x, 0, 1), fast(real(y, exp, [x], 1))]) ),
           ( catch(check([fast(Op)]), error(E, _), true),
             assertion(subsumes_term(domain_error(fast_real_op, _), E)) )).

:- end_tests(real_check).

:- begin_tests(real_lower).

test(sigmoid_gate, true(Ops == [real(y_1, sub, [k, kmin], 1), real(y_2, add, [y_1, 0.5], 1),
                                real(y_3, div, [y_2, tau], 1), real(y, sigmoid, [y_3], 1)])) :-
    cir_real_lower(y, sigmoid((k - kmin + 0.5) / tau), Ops).
test(conditional, true(Ops == [compare(y_1, >, x, 0, 1), bit_op(y_2, not, [y_1]),
                               real(y_3, log, [x], y_1), real_select(y, y_1, y_3, 0, 1)])) :-
    cir_real_lower(y, ( x > 0 -> log(x) ; 0 ), Ops).
test(members_run_under_the_mask, true(Ops == [real(y_1, div, [x, t], m),
                                              logsumexp(y, y_1, m, 1, finite)])) :-
    cir_real_lower(y, logsumexp(x / t, m), Ops).
test(sum_of_members, true(Ops == [bit_op(y_1, not, [g]), bit_op(y_2, and, [g, m]),
                                  real(y_3, mul, [x, x], y_2), sum(y_4, y_3, m, g),
                                  real_select(y, g, y_4, 0.0, 1)])) :-
    cir_real_lower(y, ( g -> sum(x * x, m) ; 0.0 ), Ops).
test(bare_wire, true(Ops == [real(y, add, [x, 0.0], 1)])) :- cir_real_lower(y, x, Ops).
test(fast_marks_what_has_a_fast_form, true(Ops == [real(y_1, div, [x, t], m),
        fast(logsumexp(y_2, y_1, m, 1, finite)), real(y_3, log1p, [z], 1),
        fast(real(y_4, exp, [y_3], 1)), real(y_5, add, [y_2, y_4], 1), real(y, mul, [t, y_5], 1)])) :-
    cir_real_lower(y, t * fast(logsumexp(x / t, m) + exp(log1p(z))), Ops).
test(fast_whole_expression, true(Ops == [fast(real(y, exp, [x], 1))])) :-
    cir_real_lower(y, fast(exp(x)), Ops).
test(fast_wire, true(Ops == [real(y, add, [x, 0.0], 1)])) :- cir_real_lower(y, fast(x), Ops).
test(no_primitive, error(no_primitive(sin/1))) :- cir_real_lower(y, sin(x), _).
test(bad_condition, error(domain_error(real_condition, _))) :-
    cir_real_lower(y, ( x =:= 0 -> 1 ; x ), _).
% A nested conditional: the inner branches run only inside the outer one.
test(nested, true(Vs == [-1.0, 0.0, 0.6931471824645996])) :-
    cir_real_lower(y, ( x > 0 -> ( x > 1 -> log(x) ; 0 * log(x) ) ; -1 ), Ops),
    cir_real_eval(real_circuit([real(x, 3)], Ops, [out(y, tol(0, 1.0e-6))]),
                  [x = [0.0, 0.5, 2.0]], [y = Vs0], ok),
    maplist([A, B]>>( B is A + 0.0 ), Vs0, Vs).

:- end_tests(real_lower).

:- begin_tests(real_eval).

one(Fn, X, S, V) :-
    cir_real_eval(real_circuit([real(x)], [real(y, Fn, [x], 1)], [out(y, tol(0, 0))]),
                  [x = X], Out, S),
    ( Out = [y = V] -> true ; V = none ).

% Section 2.5's table, under the float32 contract.
test(domain_table) :-
    f32_bits(Sub, 1),
    forall(member(Fn-X-S, [ log-0.0-eval_error(0, domain), log-(-1.0)-eval_error(0, domain),
                            log-Sub-eval_error(0, domain),
                            exp-1000.0-eval_error(0, overflow), exp-(-1000.0)-ok,
                            exp-nan-eval_error(0, non_finite), abs-inf-eval_error(0, non_finite),
                            logit-1.0-eval_error(0, domain), log1p-(-1.0)-eval_error(0, domain) ]),
           ( one(Fn, X, S1, _), assertion(S1 == S) )).
test(exp_limit) :-
    forall(real_limit(Fn, Max),
           ( f32_bits(Max, B), B1 is B + 1, f32_bits(Above, B1),
             one(Fn, Max, S0, V), one(Fn, Above, S1, _),
             assertion(S0 == ok), assertion(V > 3.4e38),
             assertion(S1 == eval_error(0, overflow)) )).
test(underflow_flushes, true(V == 0.0)) :- one(exp, -88.0, ok, V).
test(mirror) :-
    % sigmoid(-x) = 1 - sigmoid(x), logit(1 - p) = -logit(p).
    forall(member(X, [0.0, 0.5, 3.0, 10.0]),
           ( real_ref(sigmoid, [X], S), Y is -X, real_ref(sigmoid, [Y], T),
             assertion(abs(S + T - 1.0) < 1.0e-15),
             real_ref(logit, [T], L), assertion(abs(L + X) < 1.0e-11) )).
test(host_value_must_be_float32, error(domain_error(float32(x), 0.1))) :- one(exp, 0.1, _, _).
% Just below 2^-126 but no float32: a cast would round it up, past the flush.
test(host_subnormal_must_be_float32, error(domain_error(float32(x), _))) :-
    X is 2.0 ** -126 * (1 - 2.0 ** -30), one(log, X, _, _).
test(host_subnormal, true(S == eval_error(0, domain))) :-
    X is 2.0 ** -126 - 2.0 ** -149, one(log, X, S, _).
% fast changes the limit on the error, not the definition or the status.
test(fast_is_the_same_function) :-
    real_limit(exp, Max), f32_bits(Max, B), B1 is B + 1, f32_bits(Above, B1),
    forall(( member(X, [0.5, -200.0, nan, Max, Above]), member(Op, [exp, sigmoid]) ),
           ( one(Op, X, S, V),
             cir_real_eval(real_circuit([real(x)], [fast(real(y, Op, [x], 1))], [out(y, tol(0, 0))]),
                           [x = X], Out, S1),
             assertion(S == S1), assertion(( V == none ; Out == [y = V] )) )).
test(fast_forms_are_ops) :-
    forall(real_fast(Fn, _), assertion(real_fn(Fn, _, _, _))).
test(fast_json, true(As == ["fast", none])) :-
    cir_real_to_json(real_circuit([real(x)], [fast(real(a, exp, [x], 1)), real(y, log1p, [a], 1)],
                                  [out(y, tol(0, 0))]), J),
    maplist([O, A]>>( get_dict(accuracy, O, A) -> true ; A = none ), J.ops, As).
test(bit_input, error(domain_error(bit(g), 2))) :-
    cir_real_eval(real_circuit([bit(g)], [real(y, exp, [0], g)], [out(y, tol(0, 0))]), [g = 2], _, _).
test(inactive_has_no_value, true(Out-S == [y = [none, 1.0]]-ok)) :-
    cir_real_eval(real_circuit([real(x, 2), bit(g, 2)], [real(y, exp, [x], g)], [out(y, tol(0, 0))]),
                  [x = [nan, 0.0], g = [0, 1]], Out, S).

test(named_size_from_inputs, true(Out-S == [y = 3.0]-ok)) :-
    cir_real_eval(real_circuit([real(x, n), bit(m, n)], [sum(y, x, m, 1)], [out(y, tol(0, 0))]),
                  [x = [1.0, nan, 2.0], m = [1, 0, 1]], Out, S).
test(named_size_mismatch, error(domain_error(size(n, 2), m-3))) :-
    cir_real_eval(real_circuit([real(x, n), bit(m, n)], [sum(y, x, m, 1)], [out(y, tol(0, 0))]),
                  [x = [1.0, 2.0], m = [1, 0, 1]], _, _).
% The bound's proof, at and around each power of 2 up to the member limit: the
% limit and N times it are float32 values, and the latter is below 2^127.
test(sum_limit) :-
    member_limit(Max),
    forall(( between(0, 24, E), member(D, [-1, 0, 1]), N is 2 ** E + D, N >= 1, N =< Max ),
           ( sum_limit(N, L), T is N * L, f32_round(L, F), f32_round(T, G),
             assertion(F =:= L), assertion(G =:= T), assertion(T < 2 ** 127) )).

:- end_tests(real_eval).

:- begin_tests(real_separation).

test(exact_evaluator_refuses, error(domain_error(circuit_op, _))) :-
    cir_default_decls(1, 1, Decls),
    cir_init_state(Decls, S0),
    cir_eval(Decls, [real(y, exp, [fail], 1)], S0, _).

:- end_tests(real_separation).
