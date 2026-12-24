:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump real circuits (wam_circuit_real) as JSONL for NumPy and JAX parity.
%
% Lines, by kind:
%   spec      the op table: arity, tolerance and overflow limit of each fn
%   sweep     one op over a vector of valid operands, with the float64
%             reference (raw) and the reference evaluator's float32 result
%   status    one op, one scalar input set per case, on both sides of every
%             domain and overflow boundary, plus non-finite and subnormal
%             operands
%   composed  small circuits whose outputs declare their own tolerance here,
%             before any backend is measured
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_real_parity_dump.pl > /tmp/real.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_real').
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).
:- use_module(library(http/json)).

main :-
    set_random(seed(4569)),
    spec_line,
    forall(( real_fn(Fn, A, K, _), K \== reduction ), sweep_line(Fn, A)),
    forall(member(Fn, [logsumexp, sum]), member_sweeps(Fn)),
    forall(( real_fn(Fn, A, K, _), K \== reduction ), status_line(Fn, A)),
    forall(composed(Name, Circuit, Cases), composed_line(Name, Circuit, Cases)),
    halt.

% ---------------------------------------------------------------------------
% Spec
% ---------------------------------------------------------------------------

spec_line :-
    findall(_{fn: FS, arity: A, kind: KS, ulp: U, per_member: P, scale: S, limit: L, fast: Fast},
            ( real_fn(Fn, A, K, Tol), atom_string(Fn, FS), atom_string(K, KS),
              tolerance(Tol, U, P, S),
              ( real_limit(Fn, L0) -> L = L0 ; L = null ),
              ( real_fast(Fn, FT) -> fast_tolerance(FT, Fast) ; Fast = null ) ),
            Fns),
    write_line(_{kind: "spec", fns: Fns}).

tolerance(ulp(U), U, 0, "result").
tolerance(ulp_operands(U + 'N'), U, 1, "operands") :- !.
tolerance(ulp_operands(U), U, 0, "operands").
tolerance(ulp_sum('N'), 0, 1, "members").

% per_x: ulps for each unit of |x|. near_1: the absolute limit on [1/2, 2].
fast_tolerance(ulp(U, K), _{ulp: U, per_member: 0, scale: "result", per_x: K, near_1: null}) :- !.
fast_tolerance(ulp_near_1(U, A), _{ulp: U, per_member: 0, scale: "result", per_x: 0, near_1: A}) :- !.
fast_tolerance(T, _{ulp: U, per_member: P, scale: S, per_x: 0, near_1: null}) :- tolerance(T, U, P, S).

% ---------------------------------------------------------------------------
% Sweeps
% ---------------------------------------------------------------------------

sweep_line(Fn, A) :-
    findall(Args, sweep_args(Fn, A, Args), Rows0),
    include(valid(Fn), Rows0, Rows),
    length(Rows, N),
    Circuit = real_circuit(Ins, [real(y, Fn, Names, 1)], [out(y, tol(0, 0))]),
    (   A =:= 1
    ->  Names = [a], Ins = [real(a, N)],
        maplist([[X], X]>>true, Rows, Xs), Inputs = [a = Xs]
    ;   Names = [a, b], Ins = [real(a, N), real(b, N)],
        maplist([[X, Y], X, Y]>>true, Rows, Xs, Ys), Inputs = [a = Xs, b = Ys]
    ),
    maplist({Fn}/[R, V]>>real_ref(Fn, R, V), Rows, Raw),
    case(Circuit, Inputs, Case),
    line(sweep, Fn, Circuit, [Case.put(raw, Raw)]).

% Keep operands for which the op is defined and does not overflow.
valid(Fn, Row) :-
    length(Row, A),
    unit(Fn, A, Circuit, Names),
    maplist([N, X, N = X]>>true, Names, Row, Inputs),
    cir_real_eval(Circuit, Inputs, _, ok).

unit(Fn, 1, real_circuit([real(a)], [real(y, Fn, [a], 1)], [out(y, tol(0, 0))]), [a]).
unit(Fn, 2, real_circuit([real(a), real(b)], [real(y, Fn, [a, b], 1)], [out(y, tol(0, 0))]), [a, b]).

sweep_args(Fn, 1, [X]) :- operand(Fn, X).
sweep_args(Fn, 2, [X, Y]) :- pair(Fn, X, Y).

uniform(N, Lo, Hi, X) :-
    between(1, N, _), random(R), f32_round(Lo + R * (Hi - Lo), X).

% Any normal float32 with exponent field in ELo .. EHi.
bits(N, Signs, ELo, EHi, X) :-
    between(1, N, _),
    random_member(S, Signs), random_between(ELo, EHi, E), random_between(0, 0x7fffff, F),
    B is (S << 31) \/ (E << 23) \/ F,
    f32_bits(X, B).

near(P, K, X) :- f32_bits(P, B), Lo is -K, between(Lo, K, D), B1 is B + D, f32_bits(X, B1).

operand(exp, X) :- exponent(X, -90.0, 88.75, 88.72283172607422).
operand(expm1, X) :- exponent(X, -90.0, 88.75, 88.72283172607422).
operand(exp2, X) :- exponent(X, -127.0, 128.0, 127.99999237060547).
operand(log, X) :- positive(X).
operand(log2, X) :- positive(X).
operand(log1p, X) :-
    (   uniform(500, -1.0, 1.0, X) ; bits(500, [0], 1, 254, X) ; bits(500, [0, 1], 60, 126, X)
    ;   member(P, [-1.0, 1.0]), near(P, 8, X) ; X = 0.0 ).
operand(sigmoid, X) :- real_line(X).
operand(softplus, X) :- real_line(X).
operand(logit, P) :-
    (   uniform(700, 0.0, 1.0, P) ; bits(400, [0], 1, 126, P)
    ;   member(C, [0.25, 0.5]), near(C, 20, P)
    ;   between(1, 40, K), P is 1.0 - K * 2.0 ** -24 ).
operand(neg, X) :- real_line(X).
operand(abs, X) :- real_line(X).
operand(floor, X) :- real_line(X) ; uniform(200, -3.0, 3.0, X) ; member(P, [1.0, 2.0, -1.0]), near(P, 2, X).

exponent(X, Lo, Hi, Max) :-
    (   uniform(1000, Lo, Hi, X) ; bits(400, [0, 1], 60, 126, X)
    ;   near(Max, 8, X) ; member(X, [0.0, 1.0, -1.0, -87.5, -100.0, -1000.0]) ).

positive(X) :-
    (   bits(1000, [0], 1, 254, X) ; uniform(400, 0.5, 2.0, X) ; near(1.0, 20, X)
    ;   member(B, [0x00800000, 0x7f7fffff]), f32_bits(X, B) ).

real_line(X) :-
    (   uniform(1000, -110.0, 110.0, X) ; bits(400, [0, 1], 1, 254, X)
    ;   near(1.0, 4, X) ; member(X, [0.0, -87.25, -87.5, 16.625, 16.65625]) ).

pair(logaddexp, X, Y) :-
    (   between(1, 700, _), uniform(1, -100.0, 100.0, X), uniform(1, -100.0, 100.0, Y)
    ;   between(1, 700, _), uniform(1, -5.0, 5.0, X), uniform(1, -5.0, 5.0, Y)
    ;   between(1, 200, _), bits(1, [0, 1], 1, 253, X), bits(1, [0, 1], 1, 253, Y)
    ;   f32_round(-log(2.0), X), near(X, 4, Y)
    ;   uniform(20, -10.0, 10.0, X), Y = X ).
pair(Fn, X, Y) :-
    Fn \== logaddexp,
    (   between(1, 700, _), bits(1, [0, 1], 90, 160, X), bits(1, [0, 1], 90, 160, Y)
    ;   between(1, 300, _), bits(1, [0, 1], 1, 254, X), bits(1, [0, 1], 1, 254, Y)
    ;   between(1, 200, _), uniform(1, 1.0, 2.0, X), uniform(1, 1.0, 2.0, Y)
    ;   between(1, 600, _), next_to_flush(Fn, X, Y)
    ;   uniform(20, -10.0, 10.0, X), Y = X
    ;   member(X, [0.0, 1.0, -1.0]), member(Y, [0.0, 1.0, -1.0]) ).

% Results around 2^-126, where the flush is decided.
next_to_flush(mul, X, Y) :- !,
    random_between(2, 125, E), Lo is 126 - E, Hi is 128 - E,
    bits(1, [0, 1], E, E, X), F1 is max(1, Lo), bits(1, [0, 1], F1, Hi, Y).
next_to_flush(div, X, Y) :- !,
    random_between(1, 126, E), Lo is E + 125, Hi is E + 127,
    bits(1, [0, 1], E, E, X), bits(1, [0, 1], Lo, Hi, Y).
next_to_flush(_, X, Y) :-
    bits(1, [0, 1], 1, 3, X), bits(1, [0, 1], 1, 3, Y).

member_sweeps(Fn) :-
    forall(member(N, [1, 2, 7, 64, 1000]),
           (   ( Fn == sum -> Op = sum(y, x, m, 1) ; Op = logsumexp(y, x, m, 1, finite) ),
               Circuit = real_circuit([real(x, N), bit(m, N)], [Op], [out(y, tol(0, 0))]),
               findall(Case,
                       ( between(1, 12, K), member_input(K, N, Xs, Ms),
                         case(Circuit, [x = Xs, m = Ms], Case) ),
                       Cases),
               line(sweep, Fn, Circuit, Cases) )).

% Masked members hold NaN: they must not reach the result.
member_input(K, N, Xs, Ms) :-
    random_member(Scale, [0.01, 1.0, 20.0, 1000.0]),
    Lo is -Scale, Shift is (K mod 3 - 1) * Scale,
    findall(X-M,
            ( between(1, N, I), uniform(1, Lo, Scale, X0),
              ( ( K =< 4 ; I =:= 1 ; maybe(0.6) )
              ->  f32_round(X0 + Shift, X), M = 1 ; X = nan, M = 0 ) ),
            Ps),
    pairs_keys_values(Ps, Xs, Ms).

% ---------------------------------------------------------------------------
% Status at the boundaries
% ---------------------------------------------------------------------------

status_line(Fn, A) :-
    unit(Fn, A, Circuit, Names),
    findall(Case,
            ( edge_args(Fn, A, Row), maplist([N, X, N = X]>>true, Names, Row, Inputs),
              case(Circuit, Inputs, Case) ),
            Cases),
    line(status, Fn, Circuit, Cases).

edge_args(_, 1, [X]) :- edge(X).
edge_args(Fn, 1, [X]) :- real_limit(Fn, Max), near(Max, 2, X).
edge_args(_, 2, [X, Y]) :-
    f32_bits(S, 0x000ae398),
    member(X, [0.0, 1.0, -1.0, S, 3.4028234663852886e38, -3.4028234663852886e38, nan, inf]),
    member(Y, [0.0, 1.0, -1.0, S, 0.5, 2.0, 3.4028234663852886e38, nan, neg_inf]).

% Subnormals (among them the least one and the two neighbours of the smallest normal), the
% neighbours of 0, 1 and -1, the extremes and the non-finite values.
edge(X) :- member(B, [0x000ae398, 0x800ae398, 1]), f32_bits(X, B).
edge(X) :- member(X, [nan, inf, neg_inf, 0.0, 100.0, -100.0, 1000.0, -1000.0, -104.0]).
edge(X) :- member(B0, [0x00800000, 0x3f800000, 0x3f000000]), member(D, [-1, 0, 1]),
           member(S, [0, 0x80000000]), B is (B0 + D) \/ S, f32_bits(X, B).
edge(X) :- member(B, [0x7f7fffff, 0xff7fffff]), f32_bits(X, B).

% ---------------------------------------------------------------------------
% Composed circuits: composed(Name, Circuit, Cases)
% ---------------------------------------------------------------------------

composed(Name, real_circuit(Ins, Ops, Outs), Cases) :-
    program(Name, Ins, Defs, Outs, Goal, Inputs),
    maplist([Out := E, Os]>>( E = ops(Os) -> true ; cir_real_lower(Out, E, Os) ), Defs, Lists),
    append(Lists, Ops),
    findall(Inputs, Goal, Cases).

:- op(700, xfx, :=).

rounded(L, F) :- maplist(f32_round, L, F).

bound_member(same, L, _, _, _, L, 1).
bound_member(mixed, L, _, _, I, X, 1) :- X is L * (1 - 2 * (I mod 2)).
bound_member(past, L, Past, N, I, X, 1) :- ( I =:= N -> X is -Past ; X = L ).
bound_member(masked, L, Past, N, I, X, M) :- ( I =:= N -> X = Past, M = 0 ; X = L, M = 1 ).

% The relaxed table gate: the half-count margin over a temperature, 0 where
% the table holds a sentinel (no K qualifies).
program(relaxed_table_gate,
        [real(k, 6), real(kmin, 6), bit(has, 6), real(tau)],
        [ y := ( has -> sigmoid((k - kmin + 0.5) / tau) ; 0.0 ) ],
        [out(y, tol(1.0e-6, 1.0e-5))],
        member(Tau, [1.0, 0.25, 4.0]),
        [k = [0, 3, 9, 10, 20, 2000], kmin = [1, 4, 9, 11, 2001, 1000], has = [1, 1, 1, 1, 0, 1], tau = Tau]).
% Evidence summed in bits, and back to a probability with a base-2 logistic.
program(evidence_bits,
        [real(p, 4), real(prior)],
        [ bits := prior + logit(p) / 0.6931471824645996,
          back := 1.0 / (1.0 + exp2(-bits)) ],
        [out(bits, tol(1.0e-5, 1.0e-6)), out(back, tol(1.0e-6, 1.0e-5))],
        member(Prior, [0.0, -11.1875, 7.75]),
        [p = Ps, prior = Prior]) :-
    rounded([0.5, 0.9, 1.0e-4, 0.999], Ps).
% The temperature-scaled log-partition with a mask and NaN padding.
program(log_partition,
        [real(x, 5), bit(m, 5), real(tau)],
        [ y := tau * logsumexp(x / tau, m) ],
        [out(y, tol(1.0e-5, 1.0e-6))],
        member(Tau-Ms, [1.0-[1, 1, 1, 0, 1], 0.125-[1, 0, 1, 0, 0], 8.0-[0, 0, 0, 0, 1]]),
        [x = [1.0, 2.5, -3.0, nan, 2.25], m = Ms, tau = Tau]).
% log where it is defined and a fallback elsewhere: the lanes not taken
% must not raise an error, even at log(0) and log(-1).
program(guarded_log,
        [real(x, 7)],
        [ y := ( x > 0 -> log(x) ; -100.0 ) ],
        [out(y, tol(1.0e-6, 1.0e-6))],
        true,
        [x = Xs]) :-
    f32_bits(Sub, 0x000ae398),
    rounded([-1.0e30, 1.0e30], Big),
    append([0.0, -1.0, 1.0, 2.0, Sub], Big, Xs).
% The flush rule at 2^-126 decides which branch runs. The products are
% 2^-126 times 1 - 2^-24 (0 here, 2^-126 with gradual underflow), 1 - 2^-23,
% 1, 1 - 2^-26 (rounds up to 1) and 1 + 2^-23.
program(guarded_log_at_flush,
        [real(x, 5), real(c, 5)],
        [ y := ( x * c > 0 -> log(x * c) ; 1.0 ) ],
        [out(y, tol(0, 1.0e-6))],
        true,
        [x = Xs, c = Cs]) :-
    T is 2.0 ** -126,
    maplist([D, X]>>( X is T * (1 + D) ), [0, 0, 0, 2.0 ** -13, 2.0 ** -23], Xs),
    maplist([D, C]>>( C is 1.0 - D ), [2.0 ** -24, 2.0 ** -23, 0, 2.0 ** -13, 0], Cs).
% The same product, unguarded, and a quotient: op 1 fails, or not.
program(log_at_flush, [real(x), real(c)],
        [ p := x * c, y := log(p) ],
        [out(y, tol(0, 1.0e-6))],
        member(D, [2.0 ** -24, 2.0 ** -23, 0]),
        [x = T, c = C]) :-
    T is 2.0 ** -126, freeze(D, C is 1.0 - D).
program(log_of_quotient_at_flush, [real(x), real(c)],
        [ p := x / c, y := log(p) ],
        [out(y, tol(0, 1.0e-6))],
        member(D, [2.0 ** -23, 0, -(2.0 ** -24)]),
        [x = T, c = C]) :-
    T is 2.0 ** -126, freeze(D, C is 1.0 + D).
% The first two again at accuracy(fast), with limits of their own. An exp member
% far below the largest has a larger error and next to no weight.
program(fast_table_gate,
        [real(k, 6), real(kmin, 6), bit(has, 6), real(tau)],
        [ y := ( has -> fast(sigmoid((k - kmin + 0.5) / tau)) ; 0.0 ) ],
        [out(y, tol(2.0e-6, 2.0e-5))],
        member(Tau, [1.0, 0.25, 4.0]),
        [k = [0, 3, 9, 10, 20, 2000], kmin = [1, 4, 9, 11, 2001, 1000], has = [1, 1, 1, 1, 0, 1], tau = Tau]).
program(fast_log_partition,
        [real(x, 5), bit(m, 5), real(tau)],
        [ y := tau * fast(logsumexp(x / tau, m)) ],
        [out(y, tol(3.0e-5, 3.0e-6))],
        member(Tau-Ms, [1.0-[1, 1, 1, 0, 1], 0.125-[1, 0, 1, 0, 0], 8.0-[0, 0, 0, 0, 1]]),
        [x = [1.0, 2.5, -3.0, nan, 2.25], m = Ms, tau = Tau]).
% log sigma(x) by -softplus(-x) keeps what log(sigmoid(x)) loses.
program(log_sigmoid,
        [real(x, 5)],
        [ y := -softplus(-x) ],
        [out(y, tol(1.0e-6, 2.0e-6))],
        true,
        [x = [-200.0, -1.0, 0.0, 20.0, 80.0]]).
% ... and here sigmoid has flushed to 0, so log fails: op 1, domain.
program(log_of_flushed_sigmoid,
        [real(x)],
        [ s := sigmoid(x), y := log(s) ],
        [out(y, tol(1.0e-6, 1.0e-5))],
        member(X, [-50.0, 3.0, -95.0, -1000.0]),
        [x = X]).
% A decision on a real value, with its ambiguity band. The third lane sits
% on the threshold.
program(decision,
        [real(x, 5)],
        [ s := sigmoid(x),
          d := ops([compare(d, >=, s, 0.5, 1)]) ],
        [out(s, tol(1.0e-6, 1.0e-6)), out(d, band(1.0e-6))],
        true,
        [x = [-1.0, -0.0009765625, 0.0, 0.0009765625, 1.0]]).
% An empty logsumexp: an error, unless extended or inactive.
program(empty_error, [real(x, 3), bit(m, 3)],
        [ y := logsumexp(x, m) ],
        [out(y, tol(1.0e-6, 1.0e-6))],
        member(Ms, [[0, 0, 0], [0, 1, 0]]),
        [x = [1.0, 2.0, nan], m = Ms]).
program(empty_extended, [real(x, 3), bit(m, 3)],
        [ y := ops([logsumexp(y, x, m, 1, extended(neg_inf))]) ],
        [out(y, tol(1.0e-6, 1.0e-6))],
        member(Ms, [[0, 0, 0], [0, 1, 0], [1, 0, 1]]),
        [x = [1.0, 2.0, nan], m = Ms]).
program(empty_inactive, [real(x, 3), bit(m, 3), bit(g)],
        [ y := ops([logsumexp(y, x, m, g, finite)]) ],
        [out(y, tol(1.0e-6, 1.0e-6))],
        member(G-Ms, [0-[0, 0, 0], 0-[0, 0, 1], 1-[0, 0, 1], 1-[1, 1, 0]]),
        [x = [1.0, 2.0, nan], m = Ms, g = G]).
program(no_members, [real(x, 0)],
        [ y := ops([logsumexp(y, x, 1, 1, extended(neg_inf))]) ],
        [out(y, tol(0, 0))], true, [x = []]).
% A sum: 0 with no members, an error for a member that is not finite or past
% sum_limit/2 (2^125 for three lanes), and neither from a masked member. The
% size is the inputs' own.
program(member_sum, [real(x, n), bit(m, n), bit(g)],
        [ y := ops([sum(y, x, m, g)]) ],
        [out(y, tol(0, 1.0e-6))],
        member(Xs-Ms-G, [ []-[]-1, [nan]-[0]-1, [1.5, 2.0, nan]-[1, 1, 0]-1, [L, L, L]-[1, 1, 1]-1,
                          [L, L, A]-[1, 1, 0]-1, [L, A, B]-[1, 1, 1]-1, [0.0, B, 0.0]-[1, 1, 1]-1,
                          [B, nan, 0.0]-[1, 1, 1]-1, [B, nan, 0.0]-[1, 1, 1]-0 ]),
        [x = Xs, m = Ms, g = G]) :-
    sum_limit(3, L), f32_bits(L, Bits), Bits1 is Bits + 1, f32_bits(A, Bits1), B is -A.
% Around powers of 2: every member at the limit, with one sign or alternating
% signs; one member a float32 past it; and the same member masked.
program(sum_bound, [real(x, n), bit(m, n)],
        [ y := ops([sum(y, x, m, 1)]) ],
        [out(y, tol(0, 1.0e-6))],
        ( member(N, [1, 2, 3, 4, 5, 7, 8, 9, 255, 256, 257]), sum_limit(N, L),
          f32_bits(L, B), B1 is B + 1, f32_bits(Past, B1), numlist(1, N, Is),
          member(Kind, [same, mixed, past, masked]),
          maplist(bound_member(Kind, L, Past, N), Is, Xs, Ms) ),
        [x = Xs, m = Ms]).
% The mean of the unmasked members, guarded against an empty mask.
program(masked_mean, [real(x, n), bit(m, n)],
        [ count := sum(( m -> 1.0 ; 0.0 )),
          y := ( count > 0 -> sum(x, m) / count ; -1.0 ) ],
        [out(count, tol(0, 0)), out(y, tol(1.0e-6, 1.0e-6))],
        member(Xs-Ms, [ [1.0, nan, 2.0]-[1, 0, 1], [nan, nan]-[0, 0], [0.25]-[1], []-[] ]),
        [x = Xs, m = Ms]).
% Reading an inactive lane is an error, not a silent 0. A bit that decides
% an "and" hides it; a guard that depends on it does not.
program(inactive_read, [real(x, 2), bit(g, 2), bit(h, 2)],
        [ a := ops([real(a, exp, [x], g)]),
          y := ops([real(y, neg, [a], h)]) ],
        [out(a, tol(1.0e-6, 1.0e-6)), out(y, tol(1.0e-6, 1.0e-6))],
        member(G-H, [[1, 1]-[1, 1], [1, 0]-[1, 0], [1, 0]-[0, 1], [0, 0]-[0, 0]]),
        [x = [1.0, nan], g = G, h = H]).
program(invalid_guard, [real(x, 2), bit(g, 2), bit(h, 2)],
        [ c := ops([compare(c, >, x, 0.0, g)]),
          n := ops([bit_op(n, not, [c])]),
          o := ops([bit_op(o, or, [n, h])]),
          e := ops([bit_op(e, and, [o, h])]),
          y := ops([real(y, exp, [x], e)]),
          z := ops([real(z, exp, [x], n)]) ],
        [out(c, band(0)), out(y, tol(1.0e-6, 1.0e-6)), out(z, tol(1.0e-6, 1.0e-6))],
        member(G-H, [[1, 1]-[1, 1], [1, 0]-[1, 1], [1, 0]-[1, 0], [0, 0]-[0, 0]]),
        [x = [1.0, -1.0], g = G, h = H]).
% An op without lanes can't fail, whatever its scalar operands hold: a NaN, a
% divisor or a log of 0, or an operand without a value (w, inactive). With one
% lane each of them does. v comes from an always-active op.
program(Name, [real(x, n), real(s), bit(g)],
        [ v := ops([real(v, neg, [x], 1)]), w := ops([real(w, neg, [3.0], g)]) | Defs ],
        [out(v, tol(0, 0))|Outs],
        member(Xs-S-G, [ []-nan-1, []-0.0-1, []-inf-0, [1.0]-nan-1, [1.0]-0.0-1, [1.0]-2.0-0, [1.0]-2.0-1 ]),
        [x = Xs, s = S, g = G]) :-
    member(Name-Defs-Outs,
           [ no_lanes_add-[y := ops([real(y, add, [v, s], 1)])]-[out(y, tol(0, 0))],
             no_lanes_div-[y := ops([real(y, div, [v, s], 1)])]-[out(y, tol(0, 0))],
             no_lanes_compare-[y := ops([compare(y, <, v, s, 1)])]-[out(y, band(0))],
             no_lanes_select-[ c := ops([compare(c, >, v, 0.0, 1)]),
                               y := ops([real_select(y, c, v, s, 1)]) ]-[out(y, tol(0, 0))],
             no_lanes_invalid-[y := ops([real(y, add, [v, w], 1)])]-[out(y, tol(0, 0))],
             no_lanes_invalid_compare-[y := ops([compare(y, <, v, w, 1)])]-[out(y, band(0))],
             no_lanes_invalid_select-[ c := ops([compare(c, >, v, 0.0, 1)]),
                                       y := ops([real_select(y, c, v, w, 1)]) ]-[out(y, tol(0, 0))],
             no_lanes_reduction-[ a := ops([real(a, add, [v, s], 1)]),
                                  y := ops([sum(y, a, 1, 1)]) ]-[out(y, tol(0, 0))] ]).
% Truth tables of the bit ops, read through what each one activates. In the
% second case the compare has no answer in the last three lanes, and only a
% deciding operand keeps "and" and "or" usable there.
program(bit_tables, [real(x), real(v, 4), bit(g, 4), bit(h, 4), bit(k, 4), bit(j, 4)],
        [ c := ops([compare(c, >, v, 0.0, g)]),
          a := ops([bit_op(a, and, [c, h])]),
          o := ops([bit_op(o, or, [c, k])]),
          n := ops([bit_op(n, not, [j])]),
          ya := ops([real(ya, exp, [x], a)]),
          yo := ops([real(yo, exp, [x], o)]),
          yn := ops([real(yn, exp, [x], n)]) ],
        [out(ya, tol(1.0e-6, 1.0e-6)), out(yo, tol(1.0e-6, 1.0e-6)), out(yn, tol(1.0e-6, 1.0e-6))],
        member(G-H-K, [[1, 1, 1, 1]-[1, 0, 1, 0]-[1, 0, 1, 0], [1, 0, 0, 0]-[1, 0, 0, 0]-[0, 1, 1, 1]]),
        [x = 1.0, v = [1.0, 1.0, -1.0, -1.0], g = G, h = H, k = K, j = [0, 1, 0, 1]]).
% The first failing op wins, and the first cause in the table within it.
program(first_error, [real(x, 3)],
        [ a := ops([real(a, log, [x], 1)]),
          y := ops([real(y, exp, [x], 1)]) ],
        [out(a, tol(1.0e-6, 1.0e-6)), out(y, tol(1.0e-6, 1.0e-6))],
        member(Xs, [[1.0, 2.0, 3.0], [1.0, 200.0, 3.0], [200.0, -1.0, 1.0], [-1.0, nan, 200.0]]),
        [x = Xs]).

composed_line(Name, Circuit, Inputs) :-
    maplist(case(Circuit), Inputs, Cases),
    line(composed, Name, Circuit, Cases).

% ---------------------------------------------------------------------------

% json_write_dict writes the atoms null, true and false as JSON constants.
write_line(Dict) :-
    json_write_dict(user_output, Dict, [width(0)]),
    nl(user_output).

case(Circuit, Inputs, _{inputs: IJ, expected: EJ}) :-
    cir_real_eval(Circuit, Inputs, Outputs, Status),
    maplist([N = V, N-J]>>cir_real_values_json(V, J), Inputs, Pairs),
    dict_create(IJ, json, Pairs),
    cir_real_result_json(Outputs, Status, EJ).

line(Kind, Name, Circuit, Cases) :-
    cir_real_to_json(Circuit, CJ),
    atom_string(Kind, KS), atom_string(Name, NS),
    write_line(_{kind: KS, name: NS, circuit: CJ, cases: Cases}).
