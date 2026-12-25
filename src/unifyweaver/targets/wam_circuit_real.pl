:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR: real-valued circuits with exp and log (step 2 of
% docs/proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md, sections 2 and 4).
%
% A real circuit is a term of its own, not an exact circuit with more ops:
%
%   real_circuit(Inputs, Ops, Outputs)
%
%   Inputs   real(Name) | real(Name, N) | bit(Name) | bit(Name, N)
%            N is a number of lanes, or a name such as n (a lower-case letter,
%            then letters a-z, digits or _) for a size that the inputs fix
%            when the circuit runs
%   Ops      real(Out, Fn, Args, Active)        elementwise, Fn in real_fn/4
%            logsumexp(Out, X, Mask, Active, finite | extended(neg_inf))
%            sum(Out, X, Mask, Active)          0 with no members
%            compare(Out, Rel, A, B, Active)    Rel: < =< > >=, gives a bit
%            real_select(Out, Bit, A, B, Active)
%            bit_op(Out, and | or | not, Args)
%            fast(Op)                           Op at accuracy(fast), for a real
%            op with a row in real_fast/2 and for logsumexp
%   Outputs  out(Name, tol(Abs, Rel)) for a real wire
%            out(Name, band(Eps))     for a bit made by a compare
%
% Exact circuits are untouched: their evaluators know none of these ops and
% refuse them, and nothing here reads or writes an exact circuit's wires. An
% exact integer (within 2^24) can be given to a real circuit as an input,
% since float32 holds it exactly. The other direction has no op, so a real
% value can't reach the hard gate's presence bit.
%
% Values. Wires are scalars or vectors of a declared size; a scalar operand
% goes with every lane. The device computes in float32. The reference here
% computes in float64 and carries float64 between ops, and only its outputs
% are rounded to float32. What an op's status depends on is always the
% operand rounded to float32, so for one op on float32 inputs the status is
% an exact function of the inputs. (In a composed circuit a computed operand
% can differ between backends in its last bits; a circuit that works close
% to a boundary has to guard it.)
%
% The arithmetic is float32_ftz, not IEEE float32 with its subnormals: a
% subnormal operand counts as 0, and so does a result below 2^-126. That is
% decided after rounding to 24 bits with no lower limit on the exponent, so
% 2^-126 * (1 - 2^-24) is 0 (gradual underflow would round it to 2^-126) and
% 2^-126 * (1 - 2^-26) is 2^-126. log of a subnormal is therefore a domain
% error everywhere, and exp gives 0 below about -87.34.
%
% Status: ok, or eval_error(Op, Cause) with the 0-based number of the first
% op that failed. When lanes of one op fail differently, the cause listed
% first here is reported:
%   invalid_operand  the operand's lane was inactive, so it has no value
%   non_finite       NaN or an infinity (only a host input can hold one)
%   domain           log, log2: x > 0; log1p: x > -1; logit: 0 < p < 1;
%                    div: divisor not 0
%   overflow         the float32 result would overflow; for sum, a member is
%                    past sum_limit/2, so that the order of adding can't matter
%   empty            logsumexp with every member masked, without extended
%
% Only active lanes can fail. Active is 1 or a bit wire. An inactive lane
% carries value 0 and validity 0, on separate wires: 0 is never read as
% "no value", and using an inactive lane in an active one is an error, not
% a silent 0. Bits have validity too (a compare on an inactive lane gives no
% answer): and/or pass a deciding operand through as in strong Kleene logic.
%
% extended(neg_inf) lets a logsumexp with no members give -inf, its
% identity. That wire may only be an output.
%
% Tolerances (real_fn/4) are targets fixed before any backend was measured;
% they come from the stated error of the primitives, not from a fit.
% NumPy documents at most 4 ulp for its float32 loops, so each primitive is
% allowed 4. A composite adds its parts (an error of k ulp in an
% intermediate can be 2k ulp of the result, because the size of an ulp
% relative to its value varies by a factor of 2):
%   sigmoid    2*4 (t) + 2 roundings of up to 2           = 12
%   softplus   2*4 (t) + 4 (log1p) + up to 2 roundings    = 16
%   logaddexp  as softplus, in ulps of the largest operand
%   logit      up to 4 (the exact-difference quotient) + 4 = 8
%   logsumexp  16 + N, in ulps of max(1, |x|): N for a sequential sum
% + - * / are correctly rounded and min, max, abs, neg exact, so they are
% allowed 0, as is floor. The other bounds also have 2^-126 absolute, for the
% flush. sum is allowed N ulps of the sum of |x|, the bound for adding in any
% order (N - 1 roundings), and 2^-126 per member.
%
% Accuracy. An op is accuracy(full) unless it stands in fast(Op). Fast only
% lets a backend use the GPU's exp2 and log2 instructions, whose error is
% larger (real_fast/2). The definition, the domain, the overflow limit and so
% the status stay those of the full op. NumPy, JAX and the reference have
% nothing faster to use and run a fast op at full accuracy.

:- module(wam_circuit_real, [
    real_fn/4,                  % ?Fn, ?Arity, ?Kind, ?Tolerance
    real_fast/2,                % ?Fn, ?Tolerance of the fast form
    real_limit/2,               % ?Fn, ?Largest float32 input that does not overflow
    member_limit/1,             % -Most lanes of a reduction
    sum_limit/2,                % +N, -Largest |member| of a sum of N
    real_ref/3,                 % +Fn, +Args, -Float64
    f32_round/2,                % +Number, -Float32 | inf | neg_inf (flushes)
    f32_bits/2,                 % ?Float32, ?Bits
    cir_real_check/1,           % +Circuit (throws)
    cir_real_lower/3,           % +Out, +Expr, -Ops
    cir_real_eval/4,            % +Circuit, +Inputs, -Outputs, -Status
    cir_real_to_json/2,         % +Circuit, -Dict
    cir_real_values_json/2,     % +Values, -Json
    cir_real_result_json/3      % +Outputs, +Status, -Dict
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(library(pairs)).

% ---------------------------------------------------------------------------
% The op table
% ---------------------------------------------------------------------------

%% real_fn(?Fn, ?Arity, ?Kind, ?Tolerance)
%  Tolerance: ulp(N) in ulps of the reference value, ulp_operands(N) in ulps
%  of the largest of 1, the operands and the reference value, or ulp_sum(N) in
%  ulps of the sum of the members' sizes.
real_fn(add,       2, arithmetic, ulp(0)).
real_fn(sub,       2, arithmetic, ulp(0)).
real_fn(mul,       2, arithmetic, ulp(0)).
real_fn(div,       2, arithmetic, ulp(0)).
real_fn(min,       2, arithmetic, ulp(0)).
real_fn(max,       2, arithmetic, ulp(0)).
real_fn(neg,       1, arithmetic, ulp(0)).
real_fn(abs,       1, arithmetic, ulp(0)).
real_fn(floor,     1, arithmetic, ulp(0)).
real_fn(exp,       1, primitive,  ulp(4)).
real_fn(log,       1, primitive,  ulp(4)).
real_fn(exp2,      1, primitive,  ulp(4)).
real_fn(log2,      1, primitive,  ulp(4)).
real_fn(log1p,     1, primitive,  ulp(4)).
real_fn(expm1,     1, primitive,  ulp(4)).
real_fn(sigmoid,   1, composite,  ulp(12)).
real_fn(softplus,  1, composite,  ulp(16)).
real_fn(logit,     1, composite,  ulp(8)).
real_fn(logaddexp, 2, composite,  ulp_operands(16)).
real_fn(logsumexp, 2, reduction,  ulp_operands(16 + 'N')).
real_fn(sum,       2, reduction,  ulp_sum('N')).

%% real_fast(?Fn, ?Tolerance)
%  The functions with a fast form, and its tolerance:
%    ulp(N)            as in real_fn/4
%    ulp(N, K)         N + K * |x| ulps at the operand x
%    ulp_near_1(N, A)  N ulps, but A absolute for x in [1/2, 2]
%    ulp_operands(N)   as in real_fn/4
%  Fixed before any GPU was measured, from the bounds NVIDIA states for the
%  CUDA library's versions, which are the same instructions with a scaling
%  (CUDA C Programming Guide v8.0, single-precision intrinsics): exp2f 2 ulp,
%  __expf 2 + floor(1.16 |x|) ulp, __logf 2^-21.41 on [1/2, 2] and else 3 ulp,
%  __log2f 2^-22 there and else 2 ulp. Those are statements about a library
%  and not about these instructions, so the numbers here leave some room.
%  sigmoid doubles exp's error (as in the full form) and adds four roundings;
%  softplus adds its log1p, which stays full. In logaddexp and logsumexp a
%  member with exp error 2 + 1.16 d ulp has weight e^-d, so N members can add
%  at most about 2 + 1.16 log(N + 1), and the full limits still hold.
%  log1p, expm1 and logit have none: the instructions lose what they are for.
real_fast(exp,       ulp(4, 1.2)).
real_fast(exp2,      ulp(4)).
real_fast(log,       ulp_near_1(4, 4.76837158203125e-7)).
real_fast(log2,      ulp_near_1(4, 4.76837158203125e-7)).
real_fast(sigmoid,   ulp(12, 2.4)).
real_fast(softplus,  ulp(16, 2.4)).
real_fast(logaddexp, ulp_operands(16)).
real_fast(logsumexp, ulp_operands(16 + 'N')).

% The op under an accuracy mark.
plain_op(fast(Op), Op) :- !.
plain_op(Op, Op).

may_be_fast(real(_, Fn, _, _)) :- atom(Fn), real_fast(Fn, _), !.
may_be_fast(logsumexp(_, _, _, _, _)).

%% real_limit(?Fn, ?Max)
%  The overflow boundary, as a float32 input: Max is fine, the next float32
%  above it is an overflow.
real_limit(exp,   88.72283172607422).
real_limit(expm1, 88.72283172607422).
real_limit(exp2,  127.99999237060547).

%% member_limit(-N) is det.
%  Most lanes of a logsumexp or a sum. Counts up to here are exact in float32,
%  and sum_limit/2 rests on it.
member_limit(16777216).

%% sum_limit(+N, -Max) is det.
%  Every member of a sum over N lanes must be at most Max in size, for N up to
%  member_limit/1. Max is a power of 2 and N * Max is below 2^127. In any order
%  of adding, each partial sum of members of the largest size and one sign is
%  k * Max with k at most 2^24, which float32 holds exactly; a sum of smaller or
%  mixed members is no larger, since rounding keeps order. So nothing overflows
%  and the status is the same on every backend. The rule is stricter than it
%  must be where members cancel. N counts masked lanes too. This is about the
%  status only: the sum's value still depends on the order in its last bits, so
%  a later guard on a sum that cancels can differ between backends.
sum_limit(N, Max) :- Max is 2.0 ** (126 - msb(max(N, 1))).

%% real_ref(+Fn, +Args, -Value) is det.
%  Float64 definitions. SWI 9.0.4 has exp/1 and log/1 only; the rest is this
%  library. log1p and expm1 use Kahan's correction, which stays accurate for
%  small x.
real_ref(add, [A, B], V) :- V is float(A + B).
real_ref(sub, [A, B], V) :- V is float(A - B).
real_ref(mul, [A, B], V) :- V is float(A * B).
real_ref(div, [A, B], V) :- V is float(A) / float(B).
real_ref(min, [A, B], V) :- V is float(min(A, B)).
real_ref(max, [A, B], V) :- V is float(max(A, B)).
real_ref(neg, [A], V) :- V is float(-A).
real_ref(abs, [A], V) :- V is float(abs(A)).
real_ref(floor, [A], V) :- V is float(floor(A)).
real_ref(exp, [X], V) :- V is exp(X).
real_ref(log, [X], V) :- V is log(X).
real_ref(exp2, [X], V) :- V is exp(X * log(2.0)).
real_ref(log2, [X], V) :- V is log(X) / log(2.0).
real_ref(log1p, [X], V) :-
    U is 1.0 + X,
    (   U =:= 1.0 -> V is float(X) ; V is log(U) * X / (U - 1.0) ).
real_ref(expm1, [X], V) :-
    U is exp(X),
    M is U - 1.0,
    (   U =:= 1.0 -> V is float(X)
    ;   M =:= -1.0 -> V = M
    ;   V is M * X / log(U)
    ).
real_ref(sigmoid, [X], V) :-
    T is exp(-abs(X)),
    (   X >= 0 -> V is 1.0 / (1.0 + T) ; V is T / (1.0 + T) ).
real_ref(softplus, [X], V) :-
    T is exp(-abs(X)),
    real_ref(log1p, [T], L),
    V is max(X, 0.0) + L.
real_ref(logit, [P], V) :-
    % log(p/(1-p)) with the difference taken before the division, so it
    % stays accurate near p = 1/2, where the result goes through 0.
    (   P >= 0.5
    ->  Z is (2.0 * P - 1.0) / (1.0 - P), real_ref(log1p, [Z], V)
    ;   Z is (1.0 - 2.0 * P) / P, real_ref(log1p, [Z], V0), V is -V0
    ).
real_ref(logaddexp, [A, B], V) :-
    D is -abs(A - B),
    T is exp(D),
    real_ref(log1p, [T], L),
    V is max(A, B) + L.

lse_ref(Xs, V) :-
    max_list(Xs, M),
    foldl([X, S0, S]>>( S is S0 + exp(X - M) ), Xs, 0.0, Sum),
    V is M + log(Sum).

% Exact, then one rounding to float64.
sum_ref(Xs, V) :-
    foldl([X, S0, S]>>( S is S0 + rational(X) ), Xs, 0, Sum),
    V is float(Sum).

% ---------------------------------------------------------------------------
% Float32
% ---------------------------------------------------------------------------

%% f32_round(+Number, -F) is det.
%  Nearest 24-bit value, ties to even; then 0.0 if that is below 2^-126, and
%  the atom inf or neg_inf if it is past the largest float32.
f32_round(X, F) :-
    R is rational(X),
    (   R =:= 0
    ->  F = 0.0
    ;   N is abs(numerator(R)), D is denominator(R),
        E0 is msb(N) - msb(D),
        % 2^E =< |R| < 2^(E+1); msb(D) is one too low unless D is a power of 2.
        (   abs(R) < 2 ** E0 -> E is E0 - 1 ; E = E0 ),
        Shift is 23 - E,
        (   Shift >= 0
        ->  Num is N << Shift, Den = D
        ;   Num = N, Den is D << (-Shift)
        ),
        half_even(Num, Den, M),
        f32_scale(M, E, Mag),
        (   Mag == inf
        ->  ( R > 0 -> F = inf ; F = neg_inf )
        ;   R > 0 -> F = Mag
        ;   Mag =:= 0.0 -> F = 0.0
        ;   F is -Mag
        )
    ).

half_even(Num, Den, M) :-
    Q is Num // Den, T is 2 * (Num - Q * Den),
    (   T < Den -> M = Q
    ;   T > Den -> M is Q + 1
    ;   M is Q + (Q /\ 1)
    ).

f32_scale(M, E, F) :-
    ( M =:= 1 << 24 -> E1 is E + 1 ; E1 = E ),
    (   E1 > 127 -> F = inf
    ;   E1 < -126 -> F = 0.0
    ;   F is float(M) * 2.0 ** (E - 23)
    ).

%% f32_bits(?F, ?Bits) is det.
%  Finite float32 values as their 32-bit pattern (subnormals included).
f32_bits(F, Bits) :-
    integer(Bits), !,
    Mag is Bits /\ 0x7fffffff,
    Ex is Mag >> 23, Fr is Mag /\ 0x7fffff,
    Ex < 255,
    (   Ex =:= 0 -> A is float(Fr) * 2.0 ** -149
    ;   A is float(Fr + 0x800000) * 2.0 ** (Ex - 150)
    ),
    (   Bits =:= Mag -> F = A ; F is -A ).
f32_bits(F, Bits) :-
    f32_round(F, G),
    (   G =:= F -> true ; type_error(normal_float32, F) ),
    (   F =:= 0.0
    ->  Bits = 0
    ;   R is rational(abs(F)),
        E is msb(numerator(R)) - msb(denominator(R)),
        Fr is integer(R * 2 ** (23 - E)) - 0x800000,
        B0 is ((E + 127) << 23) \/ Fr,
        ( F < 0 -> Bits is B0 \/ 0x80000000 ; Bits = B0 )
    ).

% ---------------------------------------------------------------------------
% Static checks
% ---------------------------------------------------------------------------

%% cir_real_check(+Circuit) is det.
%  Every name is defined once and before it is used, kinds and sizes agree,
%  constants are numbers that float32 can hold, and outputs are op results
%  with a declared tolerance.
cir_real_check(Circuit) :-
    circuit_types(Circuit, _).

circuit_types(real_circuit(Inputs, Ops, Outs), Types) :- !,
    foldl(declare_input, Inputs, [], T0),
    foldl(check_op, Ops, T0, Types),
    foldl(check_output(Ops, Types), Outs, [], _).
circuit_types(C, _) :-
    type_error(real_circuit, C).

declare_input(real(N), T0, T) :- !, declare(N, real, 1, T0, T).
declare_input(real(N, S), T0, T) :- !, lane_count(S), declare(N, real, vec(S), T0, T).
declare_input(bit(N), T0, T) :- !, declare(N, bit, 1, T0, T).
declare_input(bit(N, S), T0, T) :- !, lane_count(S), declare(N, bit, vec(S), T0, T).
declare_input(D, _, _) :- domain_error(real_input, D).

% A number, or a name [a-z][a-z0-9_]*, the same in real_circuit.py.
lane_count(S) :- atom(S), !,
    atom_codes(S, Cs),
    (   Cs = [C|T], between(0'a, 0'z, C), maplist(name_code, T) -> true
    ;   domain_error(lane_count, S)
    ).
lane_count(S) :- must_be(nonneg, S).

name_code(C) :- ( between(0'a, 0'z, C) ; between(0'0, 0'9, C) ; C =:= 0'_ ), !.

declare(Name, Kind, Shape, T0, [Name-t(Kind, Shape)|T0]) :-
    must_be(atom, Name),
    (   memberchk(Name-_, T0)
    ->  permission_error(redefine, real_wire, Name)
    ;   true
    ).

check_op(fast(Op), T0, T) :- !,
    ( may_be_fast(Op) -> check_op(Op, T0, T) ; domain_error(fast_real_op, Op) ).
check_op(real(Out, Fn, Args, Active), T0, T) :- !,
    (   real_fn(Fn, Arity, Kind, _), Kind \== reduction
    ->  true
    ;   domain_error(real_fn, Fn)
    ),
    must_be(list, Args),
    (   length(Args, Arity) -> true ; domain_error(real_args(Fn, Arity), Args) ),
    maplist(operand_shape(T0, real), Args, Shapes),
    foldl(join_shape(Out), Shapes, 1, Shape0),
    active_shape(Out, Active, Shape0, T0, Shape),
    declare(Out, real, Shape, T0, T).
check_op(sum(Out, X, Mask, Active), T0, T) :- !,
    check_members(Out, X, Mask, Active, T0),
    declare(Out, real, 1, T0, T).
check_op(logsumexp(Out, X, Mask, Active, Range), T0, T) :- !,
    check_members(Out, X, Mask, Active, T0),
    (   Range == finite -> declare(Out, real, 1, T0, T)
    ;   Range = extended(R), R == neg_inf -> declare(Out, extended, 1, T0, T)
    ;   domain_error(logsumexp_range, Range)
    ).
check_op(compare(Out, Rel, A, B, Active), T0, T) :- !,
    (   memberchk(Rel, [<, =<, >, >=]) -> true ; domain_error(real_comparison, Rel) ),
    maplist(operand_shape(T0, real), [A, B], Shapes),
    foldl(join_shape(Out), Shapes, 1, Shape0),
    active_shape(Out, Active, Shape0, T0, Shape),
    declare(Out, bit, Shape, T0, T).
check_op(real_select(Out, Bit, A, B, Active), T0, T) :- !,
    operand_shape(T0, bit, Bit, S0),
    maplist(operand_shape(T0, real), [A, B], Shapes),
    foldl(join_shape(Out), Shapes, S0, Shape0),
    active_shape(Out, Active, Shape0, T0, Shape),
    declare(Out, real, Shape, T0, T).
check_op(bit_op(Out, Fn, Args), T0, T) :- !,
    (   memberchk(Fn-Arity, [and-2, or-2, not-1]), is_list(Args), length(Args, Arity)
    ->  true
    ;   domain_error(bit_op, Fn/Args)
    ),
    maplist(operand_shape(T0, bit), Args, Shapes),
    foldl(join_shape(Out), Shapes, 1, Shape),
    declare(Out, bit, Shape, T0, T).
check_op(Op, _, _) :-
    domain_error(real_op, Op).

check_members(Out, X, Mask, Active, T0) :-
    operand_shape(T0, real, X, S),
    (   S = vec(N) -> true ; type_error(real_vector, X) ),
    (   integer(N) -> few_members(N) ; true ),
    (   Mask == 1 -> true
    ;   operand_shape(T0, bit, Mask, S) -> true
    ;   domain_error(mask_of(X), Mask)
    ),
    (   Active == 1 -> true
    ;   operand_shape(T0, bit, Active, 1) -> true
    ;   domain_error(scalar_active(Out), Active)
    ).

operand_shape(_, real, N, 1) :-
    number(N), !,
    f32_round(N, F),
    (   number(F) -> true ; domain_error(float32, N) ).
operand_shape(T, Kind, Name, Shape) :-
    atom(Name), !,
    (   memberchk(Name-t(K, Shape0), T) -> true ; existence_error(real_wire, Name) ),
    (   K == Kind -> Shape = Shape0 ; type_error(wire(Kind), Name-K) ).
operand_shape(_, Kind, X, _) :-
    type_error(wire(Kind), X).

join_shape(_, 1, S, S) :- !.
join_shape(_, S, 1, S) :- !.
join_shape(_, S, S, S) :- !.
join_shape(Out, S1, S2, _) :- domain_error(shapes(Out, S2), S1).

% A vector Active gives a vector result, also over scalar operands.
active_shape(_, 1, Shape, _, Shape) :- !.
active_shape(Out, A, Shape0, T, Shape) :-
    operand_shape(T, bit, A, S),
    join_shape(Out, S, Shape0, Shape).

check_output(Ops, Types, out(Name, Tol), Seen, [Name|Seen]) :-
    must_be(atom, Name),
    (   memberchk(Name, Seen) -> permission_error(repeat, real_output, Name) ; true ),
    (   member(Op0, Ops), plain_op(Op0, Op), arg(1, Op, Name) -> true ; existence_error(real_op_result, Name) ),
    memberchk(Name-t(Kind, _), Types),
    (   Kind \== bit, Tol = tol(A, R), number(A), number(R), A >= 0, R >= 0 -> true
    ;   Kind == bit, Op = compare(_, _, _, _, _), Tol = band(E), number(E), E >= 0 -> true
    ;   domain_error(output_tolerance(Name, Kind), Tol)
    ), !.
check_output(_, _, O, _, _) :-
    domain_error(real_output, O).

% ---------------------------------------------------------------------------
% Lowering arithmetic expressions
% ---------------------------------------------------------------------------

%% cir_real_lower(+Out, +Expr, -Ops) is det.
%  Expr is what stands right of is/2, over wire names and numbers: + - * /,
%  min, max, abs, floor, the functions of real_fn/4, logsumexp and sum as
%  F(X) or F(X, Mask), and the conditional ( Cond -> E1 ; E2 ), whose Cond is
%  a comparison or a bit wire. Both branches are computed, each active only
%  where it is taken, so the branch not taken can't raise an error. fast(E)
%  is E with every op in it that has a fast form marked fast.
cir_real_lower(Out, Expr, Ops) :-
    must_be(atom, Out),
    lower(Expr, Out, 1, R, 0-Out, _, Ops0, []),
    (   R == Out
    ->  Ops = Ops0
    ;   % A bare wire or number: copy it so Out exists.
        append(Ops0, [real(Out, add, [R, 0.0], 1)], Ops)
    ).

% lower(+Expr, +Want, +Active, -Result, +St0, -St)//: Want names the result
% if an op makes it, or is unbound for a fresh name.
lower(E, _, _, E, S, S) --> { ( atom(E) ; number(E) ), ! }.
lower(fast(E), Want, G, Out, S0, S, Ops, Rest) :- !,
    phrase(lower(E, Want, G, Out, S0, S), Ops0),
    maplist(mark_fast, Ops0, Ops1),
    append(Ops1, Rest, Ops).
lower((C -> A ; B), Want, G, Out, S0, S) --> !,
    lower_cond(C, G, Bit, S0, S1),
    { fresh(Neg, S1, S2) }, [bit_op(Neg, not, [Bit])],
    guard(G, Bit, GT, S2, S3),
    guard(G, Neg, GE, S3, S4),
    lower(A, _, GT, RA, S4, S5),
    lower(B, _, GE, RB, S5, S6),
    { result(Want, Out, S6, S) },
    [real_select(Out, Bit, RA, RB, G)].
lower(E, Want, G, Out, S0, S) -->
    { reduction(E, F, X, Mask) }, !,
    % The members are computed only where the mask selects them.
    member_guard(G, Mask, GM, S0, S1),
    lower(X, _, GM, RX, S1, S2),
    { result(Want, Out, S2, S) },
    (   { F == sum } -> [sum(Out, RX, Mask, G)]
    ;   [logsumexp(Out, RX, Mask, G, finite)]
    ).
lower(E, Want, G, Out, S0, S) -->
    { compound(E), E =.. [F|Args], length(Args, N), lower_fn(F, N, Fn) }, !,
    lower_args(Args, G, Rs, S0, S1),
    { result(Want, Out, S1, S) },
    [real(Out, Fn, Rs, G)].
lower(E, _, _, _, _, _) -->
    { ( callable(E) -> functor(E, F, N), throw(error(no_primitive(F/N), _)) ; type_error(real_expression, E) ) }.

mark_fast(Op, Fast) :- ( may_be_fast(Op) -> Fast = fast(Op) ; Fast = Op ).

lower_args([], _, [], S, S) --> [].
lower_args([A|As], G, [R|Rs], S0, S) -->
    lower(A, _, G, R, S0, S1),
    lower_args(As, G, Rs, S1, S).

lower_cond(C, _, C, S, S) --> { atom(C), ! }.
lower_cond(C, G, Bit, S0, S) -->
    { compound(C), C =.. [Rel, A, B], memberchk(Rel, [<, =<, >, >=]) }, !,
    lower(A, _, G, RA, S0, S1),
    lower(B, _, G, RB, S1, S2),
    { fresh(Bit, S2, S) },
    [compare(Bit, Rel, RA, RB, G)].
lower_cond(C, _, _, _, _) --> { domain_error(real_condition, C) }.

guard(1, Bit, Bit, S, S) --> !.
guard(G, Bit, New, S0, S) --> { fresh(New, S0, S) }, [bit_op(New, and, [G, Bit])].

member_guard(G, 1, G, S, S) --> !.
member_guard(G, Mask, GM, S0, S) --> guard(G, Mask, GM, S0, S).

reduction(logsumexp(X), logsumexp, X, 1).
reduction(logsumexp(X, M), logsumexp, X, M).
reduction(sum(X), sum, X, 1).
reduction(sum(X, M), sum, X, M).

result(Want, Out, S0, S) :-
    ( atom(Want) -> Out = Want, S = S0 ; fresh(Out, S0, S) ).

fresh(Name, I0-P, I-P) :-
    I is I0 + 1,
    atomic_list_concat([P, '_', I], Name).

lower_fn(+, 2, add).
lower_fn(-, 2, sub).
lower_fn(*, 2, mul).
lower_fn(/, 2, div).
lower_fn(-, 1, neg).
lower_fn(Fn, N, Fn) :-
    real_fn(Fn, N, Kind, _),
    Kind \== reduction,
    \+ memberchk(Fn, [add, sub, mul, div, neg]).

% ---------------------------------------------------------------------------
% Reference evaluator
% ---------------------------------------------------------------------------

%% cir_real_eval(+Circuit, +Inputs, -Outputs, -Status) is det.
%  Inputs: Name = Number | Name = List. An element may also be nan, inf or
%  neg_inf (a host value; it is only an error when an active lane reads it).
%  Outputs: Name = Lane | Name = Lanes, each Lane one of
%    Float32          a real result (neg_inf from an extended logsumexp)
%    bit(B, Margin)   a compare, with the float64 difference A - B
%    none             an inactive lane
%  Outputs is [] when Status is an eval_error: no value may be used then.
cir_real_eval(Circuit, Inputs, Outputs, Status) :-
    circuit_types(Circuit, _),
    Circuit = real_circuit(Decls, Ops, Outs),
    maplist(load_input(Inputs), Decls, Env0),
    foldl(same_size(Env0), Decls, [], _),
    eval_ops(Ops, 0, Env0, Env, Status),
    (   Status == ok
    ->  maplist(read_output(Env), Outs, Outputs)
    ;   Outputs = []
    ).

load_input(Inputs, Decl, Name-W) :-
    Decl =.. [Kind, Name|Size],
    (   memberchk(Name = V, Inputs) -> true ; existence_error(real_input, Name) ),
    (   Size = [N]
    ->  must_be(list, V),
        length(V, L0),
        (   ( atom(N) ; N =:= L0 ) -> true ; domain_error(size(Name, N), V) ),
        maplist(load_lane(Kind, Name), V, Ls),
        W = vec(Ls)
    ;   load_lane(Kind, Name, V, L), W = one(L)
    ).

few_members(N) :-
    member_limit(Max),
    ( N =< Max -> true ; resource_error(real_circuit_members) ).

% Inputs that name the same size have the same number of lanes.
same_size(Env, Decl, Seen0, Seen) :-
    (   Decl =.. [_, Name, S], atom(S)
    ->  memberchk(Name-vec(Ls), Env), length(Ls, L),
        (   memberchk(S-L0, Seen0)
        ->  ( L =:= L0 -> Seen = Seen0 ; domain_error(size(S, L0), Name-L) )
        ;   Seen = [S-L|Seen0]
        )
    ;   Seen = Seen0
    ).

% A lane is Value-Valid, or v(Bit, Margin)-Valid for a compare's result.
load_lane(bit, Name, B, B-1) :- !,
    (   ( B == 0 ; B == 1 ) -> true ; domain_error(bit(Name), B) ).
load_lane(real, _, X, X-1) :- memberchk(X, [nan, inf, neg_inf]), !.
load_lane(real, Name, X, F-1) :-
    must_be(number, X),
    % A host value must already be a float32, so that every backend gets the
    % same operand. Below 2^-126 those are the multiples of 2^-149.
    F is float(X),
    R is rational(X),
    (   abs(R) < 1 rdiv 2 ** 126, Steps is R * 2 ** 149, integer(Steps) -> true
    ;   f32_round(X, G), number(G), G =:= X -> true
    ;   domain_error(float32(Name), X)
    ).

eval_ops([], _, Env, Env, ok).
eval_ops([Op|Ops], I, Env0, Env, Status) :-
    eval_op(Op, Env0, W, Codes),
    (   Codes == []
    ->  plain_op(Op, Plain), arg(1, Plain, Out),
        I1 is I + 1,
        eval_ops(Ops, I1, [Out-W|Env0], Env, Status)
    ;   min_member(Code, Codes),
        real_cause(Code, Cause),
        Env = Env0,
        Status = eval_error(I, Cause)
    ).

real_cause(1, invalid_operand).
real_cause(2, non_finite).
real_cause(3, domain).
real_cause(4, overflow).
real_cause(5, empty).

wire(_, N, one(F-1)) :- number(N), !, f32_round(N, F).
wire(Env, Name, W) :- memberchk(Name-W, Env).

% Bring operands to lanes: one shared lane list per operand.
lanes(Ws, Shape, Lists) :-
    (   member(vec(L), Ws)
    ->  length(L, N), Shape = vec
    ;   N = 1, Shape = one
    ),
    maplist({N}/[W, Ls]>>
                (   W = vec(Ls0) -> Ls = Ls0
                ;   W = one(X), length(Ls, N), maplist(=(X), Ls)
                ), Ws, Lists).

wrap(one, [L], one(L)) :- !.
wrap(vec, Ls, vec(Ls)).

transpose_lanes(Lists, Rows) :-
    (   member([], Lists) -> Rows = []
    ;   maplist([[H|T], H, T]>>true, Lists, Row, Rest),
        Rows = [Row|Rows1],
        transpose_lanes(Rest, Rows1)
    ).

map_lanes(Goal, Env, Names, W, Codes) :-
    maplist(wire(Env), Names, Ws),
    lanes(Ws, Shape, Lists),
    transpose_lanes(Lists, Rows),
    maplist(Goal, Rows, Results),
    partition([R]>>integer(R), Results, Codes, _),
    (   Codes == [] -> wrap(Shape, Results, W) ; true ).

eval_op(fast(Op), Env, W, Codes) :- !, eval_op(Op, Env, W, Codes).
eval_op(real(_, Fn, Args, Active), Env, W, Codes) :- !,
    map_lanes(real_lane(Fn), Env, [Active|Args], W, Codes).
eval_op(compare(_, Rel, A, B, Active), Env, W, Codes) :- !,
    map_lanes(compare_lane(Rel), Env, [Active, A, B], W, Codes).
eval_op(real_select(_, Bit, A, B, Active), Env, W, Codes) :- !,
    map_lanes(select_lane, Env, [Active, Bit, A, B], W, Codes).
eval_op(bit_op(_, Fn, Args), Env, W, Codes) :- !,
    map_lanes(bit_lane(Fn), Env, Args, W, Codes).
eval_op(logsumexp(_, X, Mask, Active, Range), Env, one(L), Codes) :- !,
    members(Env, X, Mask, Active, none, On, Vs, Codes0),
    (   ( On == 0 ; Codes0 \== [] ) -> L = 0.0-0, Codes = Codes0
    ;   Vs \== [] -> lse_ref(Vs, V), Codes = [], L = V-1
    ;   Range == finite -> Codes = [5]
    ;   Codes = [], L = neg_inf-1
    ).
eval_op(sum(_, X, Mask, Active), Env, one(L), Codes) :-
    wire(Env, X, vec(Xs)), length(Xs, N), sum_limit(N, Max),
    members(Env, X, Mask, Active, Max, On, Vs, Codes),
    (   ( On == 0 ; Codes \== [] ) -> L = 0.0-0
    ;   sum_ref(Vs, V), f32_round(V, F), flushed(V, F, V1), L = V1-1
    ).

% The active members' values, and the codes of the lanes that fail.
members(Env, X, Mask, Active, Max, On, Vs, Codes) :-
    wire(Env, Active, one(AL)),
    wire(Env, X, vec(Xs)), length(Xs, N), few_members(N),
    (   Mask == 1 -> maplist([_, 1-1]>>true, Xs, Ms) ; wire(Env, Mask, vec(Ms)) ),
    active(AL, On),
    (   On == 0 -> Vs = [], Codes = []
    ;   On == bad -> Vs = [], Codes = [1]
    ;   maplist(member_lane(Max), Xs, Ms, Rs),
        partition([R]>>integer(R), Rs, Codes, Rest),
        findall(V, member(v(V), Rest), Vs)
    ).

member_lane(Max, X-Valid, M, R) :-
    active(M, On),
    (   On == 0 -> R = skip
    ;   On == bad -> R = 1
    ;   Valid =:= 0 -> R = 1
    ;   finite(X, F)
    ->  (   number(Max), abs(F) > Max -> R = 4
        ;   flushed(X, F, Y), R = v(Y)
        )
    ;   R = 2
    ).

active(V-Valid, On) :-
    (   Valid =:= 0 -> On = bad ; bit_value(V, On) ).

bit_value(v(B, _), B) :- !.
bit_value(1.0, 1) :- !.     % the literal Active = 1
bit_value(B, B).

finite(X, F) :- number(X), f32_round(X, F), number(F).

real_lane(Fn, [A|Args], R) :-
    active(A, On),
    (   On == 0 -> R = 0.0-0
    ;   On == bad -> R = 1
    ;   memberchk(_-0, Args) -> R = 1
    ;   pairs_keys(Args, Xs),
        (   maplist(finite, Xs, Fs)
        ->  (   \+ in_domain(Fn, Fs) -> R = 3
            ;   real_limit(Fn, Max), Fs = [F], F > Max -> R = 4
            ;   maplist(flushed, Xs, Fs, Ys),
                real_ref(Fn, Ys, V),
                f32_round(V, VF),
                (   atom(VF) -> R = 4
                ;   VF =:= 0.0 -> R = 0.0-1
                ;   R = V-1
                )
            )
        ;   R = 2
        )
    ).

flushed(X, F, Y) :- ( F =:= 0.0 -> Y = 0.0 ; Y = X ).

in_domain(Fn, [X|Xs]) :-
    (   memberchk(Fn, [log, log2]) -> X > 0
    ;   Fn == log1p -> X > -1
    ;   Fn == logit -> X > 0, X < 1
    ;   Fn == div -> Xs = [Y], Y =\= 0
    ;   true
    ).

compare_lane(Rel, [A, X-VX, Y-VY], R) :-
    active(A, On),
    (   On == 0 -> R = v(0, 0.0)-0
    ;   ( On == bad ; VX =:= 0 ; VY =:= 0 ) -> R = 1
    ;   finite(X, FX), finite(Y, FY)
    ->  flushed(X, FX, X1), flushed(Y, FY, Y1),
        ( call(Rel, FX, FY) -> B = 1 ; B = 0 ),
        Margin is float(X1 - Y1),
        R = v(B, Margin)-1
    ;   R = 2
    ).

select_lane([A, C, X-VX, Y-VY], R) :-
    active(A, On), active(C, Bit),
    (   On == 0 -> R = 0.0-0
    ;   ( On == bad ; Bit == bad ) -> R = 1
    ;   ( Bit =:= 1 -> Z = X, VZ = VX ; Z = Y, VZ = VY ),
        (   VZ =:= 0 -> R = 1
        ;   finite(Z, F) -> flushed(Z, F, Z1), R = Z1-1
        ;   R = 2
        )
    ).

bit_lane(not, [A], R) :-
    active(A, B),
    (   B == bad -> R = 0-0 ; V is 1 - B, R = V-1 ).
bit_lane(and, [A, B], R) :- decide(0, A, B, R).
bit_lane(or,  [A, B], R) :- decide(1, A, B, R).

decide(D, A, B, R) :-
    active(A, X), active(B, Y),
    (   ( X == D ; Y == D ) -> R = D-1
    ;   ( X == bad ; Y == bad ) -> R = 0-0
    ;   V is 1 - D, R = V-1
    ).

read_output(Env, out(Name, _), Name = V) :-
    wire(Env, Name, W),
    (   W = one(L) -> out_lane(L, V)
    ;   W = vec(Ls), maplist(out_lane, Ls, V)
    ).

out_lane(_-0, none) :- !.
out_lane(v(B, M)-1, bit(B, M)) :- !.
out_lane(neg_inf-1, neg_inf) :- !.
out_lane(X-1, F) :- f32_round(X, F).

% ---------------------------------------------------------------------------
% JSON
% ---------------------------------------------------------------------------

%% cir_real_to_json(+Circuit, -Dict) is det.
%  Constants are written as the float32 the reference uses. A fast op has
%  accuracy "fast"; without the key an op is full.
cir_real_to_json(Circuit, _{mode: "real", arithmetic: "float32_ftz", inputs: Is, ops: Os, outputs: Outs}) :-
    circuit_types(Circuit, _),
    Circuit = real_circuit(Decls, Ops, Outs0),
    maplist(input_json, Decls, Is),
    maplist(op_json, Ops, Os),
    maplist(output_json, Outs0, Outs).

input_json(D, J) :-
    D =.. [Kind, Name|Size],
    atom_string(Kind, K), atom_string(Name, N),
    (   Size = [S0]
    ->  ( atom(S0) -> atom_string(S0, S) ; S = S0 ),
        J = _{name: N, kind: K, size: S}
    ;   J = _{name: N, kind: K, size: null}
    ).

op_json(fast(Op), J) :- op_json(Op, J0), J = J0.put(accuracy, "fast").
op_json(real(O, F, As, G), _{op: "real", out: OJ, fn: FJ, args: AJ, active: GJ}) :-
    maplist(name_json, [O, F, G], [OJ, FJ, GJ]), maplist(name_json, As, AJ).
op_json(logsumexp(O, X, M, G, R), _{op: "logsumexp", out: OJ, x: XJ, mask: MJ, active: GJ, extended: E}) :-
    maplist(name_json, [O, X, M, G], [OJ, XJ, MJ, GJ]),
    ( R == finite -> E = false ; E = true ).
op_json(sum(O, X, M, G), _{op: "sum", out: OJ, x: XJ, mask: MJ, active: GJ}) :-
    maplist(name_json, [O, X, M, G], [OJ, XJ, MJ, GJ]).
op_json(compare(O, R, A, B, G), _{op: "compare", out: OJ, rel: RJ, args: [AJ, BJ], active: GJ}) :-
    maplist(name_json, [O, A, B, G], [OJ, AJ, BJ, GJ]),
    memberchk(R-RJ, [(<)-"lt", (=<)-"le", (>)-"gt", (>=)-"ge"]).
op_json(real_select(O, C, A, B, G), _{op: "real_select", out: OJ, cond: CJ, args: [AJ, BJ], active: GJ}) :-
    maplist(name_json, [O, C, A, B, G], [OJ, CJ, AJ, BJ, GJ]).
op_json(bit_op(O, F, As), _{op: "bit_op", out: OJ, fn: FJ, args: AJ}) :-
    maplist(name_json, [O, F], [OJ, FJ]), maplist(name_json, As, AJ).

name_json(1, 1) :- !.
name_json(N, F) :- number(N), !, f32_round(N, F).
name_json(A, S) :- atom_string(A, S).

output_json(out(Name, tol(A, R)), _{name: N, abs: A, rel: R}) :- !, atom_string(Name, N).
output_json(out(Name, band(E)), _{name: N, band: E}) :- atom_string(Name, N).

%% cir_real_values_json(+Values, -Json) is det.
%  A number, or nan / inf / neg_inf as a string, or a list of them.
cir_real_values_json(V, J) :-
    (   is_list(V) -> maplist(cir_real_values_json, V, J)
    ;   number(V) -> J = V
    ;   V == none -> J = null
    ;   V = bit(B, M) -> J = _{bit: B, margin: M}
    ;   atom_string(V, J)
    ).

%% cir_real_result_json(+Outputs, +Status, -Dict) is det.
cir_real_result_json(Outputs, Status, _{status: S, op: Op, cause: Cause, outputs: Js}) :-
    (   Status = eval_error(I, C)
    ->  S = "eval_error", Op = I, atom_string(C, Cause), Js = null
    ;   S = "ok", Op = null, Cause = null,
        maplist([N = V, N-J]>>cir_real_values_json(V, J), Outputs, Pairs),
        dict_create(Js, json, Pairs)
    ).
