% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% declarative_number_codec.pl - the first slice of
% docs/proposals/DECLARATIVE_NUMBER_REPRESENTATION_PROPOSAL.md (#4456).
%
% A value class is declared in a spec module with
%   number_class(Class, grid(Lo, Hi))
%   number_repr(Class, phase(Options))      % number_encoding/1 options
%   pinned_layout(Class, residue(Moduli, CheckModuli))
%   decode_policy(Class, [snap_margin(M), min_radius(R)])
%
% This module is the SWI reference for that declaration:
%   - dnc_resolved_layout/3 checks the pinned layout against the declared
%     options and the grid (it never chooses moduli);
%   - dnc_encode/4 gives one Cos-Sin pair per component;
%   - dnc_decode/4 gives value(X) or refused(Reason), never a guess;
%   - dnc_generate_python/3 writes the generated codec (encode table and
%     decoder) for the same declaration.
%
% First slice only: residue layouts with a pinned layout, integer grids,
% overflow(trap). No digit phases, automatic sizing, learned cleanup or
% training. Anything else is an error, not an approximation.

:- module(declarative_number_codec, [
    dnc_resolved_layout/3,     % +M, +Class, -Layout
    dnc_encode/4,              % +M, +Class, +X, -Pairs
    dnc_decode/4,              % +M, +Class, +Pairs, -Result
    dnc_radius_at_least/3,     % +C, +S, +R0
    dnc_generate_python/3      % +M, +Class, -Code
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).

%% decl(+M, +Goal) is det.
%  Goal (a spec declaration) must have exactly one answer in M.
decl(M, Goal) :-
    findall(Goal, M:Goal, Answers),
    functor(Goal, Name, Arity),
    (   Answers = [Goal] -> true
    ;   Answers = []     -> existence_error(declaration, M:Name/Arity-Goal)
    ;   domain_error(one_declaration(Name/Arity), Answers)
    ).

%% dnc_resolved_layout(+M, +Class, -Layout) is det.
%  The pinned layout of Class, checked against the declared options and
%  the grid. check_moduli(N) is a count: the pinned check moduli must be
%  N of them, and they are never chosen here.
dnc_resolved_layout(M, Class, residue(Ms, Cs)) :-
    decl(M, number_class(Class, grid(Lo, Hi))),
    must_be(integer, Lo), must_be(integer, Hi),
    (   Lo =< Hi -> true ; domain_error(grid(Lo, Hi), Class) ),
    decl(M, number_repr(Class, Repr)),
    (   Repr = phase(Opts) -> true ; domain_error(phase_repr(Class), Repr) ),
    decl(M, pinned_layout(Class, Layout)),
    (   Layout = residue(Ms, Cs) -> true ; domain_error(residue_layout(Class), Layout) ),
    (   memberchk(layout(residue), Opts) -> true
    ;   domain_error(layout(residue), Opts)
    ),
    (   memberchk(overflow(trap), Opts) -> true
    ;   domain_error(overflow(trap), Opts)
    ),
    (   memberchk(moduli(Ms0), Opts), Ms0 \== auto, Ms0 \== Ms
    ->  domain_error(declared_moduli(Ms0), Ms)
    ;   true
    ),
    (   memberchk(check_moduli(NC), Opts) -> true
    ;   existence_error(option, check_moduli(Class))
    ),
    (   length(Cs, NC) -> true ; domain_error(check_moduli_count(NC), Cs) ),
    append(Ms, Cs, All),
    (   All \== [], maplist([X]>>(integer(X), X >= 2), All) -> true
    ;   domain_error(moduli_at_least_2, All)
    ),
    Span is Hi - Lo + 1,
    prod(Ms, PM),
    (   PM >= Span -> true ; domain_error(moduli_cover(Span), Ms) ),
    (   pairwise_coprime(All) -> true ; domain_error(pairwise_coprime, All) ),
    % Detection rule: dropping any one modulus still covers the grid, so
    % two in-range values differ in at least two residues.
    (   forall(select(_, All, Rest), ( prod(Rest, PR), PR >= Span ))
    ->  true
    ;   domain_error(detects_one_bad_residue(Span), All)
    ).

prod(Ms, P) :- foldl([X, A0, A]>>(A is A0 * X), Ms, 1, P).

pairwise_coprime(Ms) :-
    forall(( select(A, Ms, R), member(B, R) ), gcd(A, B) =:= 1).

policy(M, Class, Margin, R0) :-
    decl(M, decode_policy(Class, Policy)),
    (   memberchk(snap_margin(Margin), Policy), number(Margin),
        Margin >= 0, Margin < 0.5
    ->  true
    ;   domain_error(snap_margin_in_0_to_half, Policy)
    ),
    (   memberchk(min_radius(R0), Policy), number(R0), R0 > 0
    ->  true
    ;   domain_error(positive_min_radius, Policy)
    ).

%% dnc_encode(+M, +Class, +X, -Pairs) is det.
%  One Cos-Sin pair per component, moduli first, then check moduli.
%  X outside the grid is an error (overflow(trap)).
dnc_encode(M, Class, X, Pairs) :-
    dnc_resolved_layout(M, Class, residue(Ms, Cs)),
    decl(M, number_class(Class, grid(Lo, Hi))),
    must_be(integer, X),
    (   between(Lo, Hi, X) -> true
    ;   domain_error(in_grid(Class, Lo, Hi), X)
    ),
    V is X - Lo,
    append(Ms, Cs, Ps),
    maplist(pair(V), Ps, Pairs).

pair(V, P, C-S) :- A is 2 * pi * V / P, C is cos(A), S is sin(A).

%% dnc_decode(+M, +Class, +Pairs, -Result) is det.
%  Result is value(X), or refused(Reason) for: the wrong number of pairs,
%  a non-finite component, a pair below min_radius, a pair within
%  snap_margin of a half-bin (an exact tie included), a check-residue
%  mismatch, or a value above the grid.
dnc_decode(M, Class, Pairs, Result) :-
    dnc_resolved_layout(M, Class, residue(Ms, Cs)),
    decl(M, number_class(Class, grid(Lo, Hi))),
    policy(M, Class, Margin, R0),
    append(Ms, Cs, Ps),
    length(Ps, N),
    (   \+ ( is_list(Pairs), length(Pairs, N) )
    ->  Result = refused(pair_count(N))
    ;   maplist(snap(Margin, R0), Ps, Pairs, Snaps),
        (   member(refused(Why), Snaps)
        ->  Result = refused(Why)
        ;   maplist([level(R), R]>>true, Snaps, Rs),
            length(Ms, NM), length(RM, NM), append(RM, RC, Rs),
            foldl(crt_step, RM, Ms, 0-1, V-_),
            X is V + Lo,
            (   \+ checks_agree(RC, Cs, V)
            ->  Result = refused(check_mismatch(Rs))
            ;   X > Hi
            ->  Result = refused(out_of_grid(X))
            ;   Result = value(X)
            )
        )
    ).

% snap(Margin, R0, P, Pair, Snap): level(R), the nearest of P levels, or
% refused(Why). The radius test never squares a component, so very large
% finite components can't overflow (dnc_radius_at_least/3).
snap(Margin, R0, P, Pair, Snap) :-
    (   Pair = C-S, finite_number(C), finite_number(S)
    ->  (   \+ dnc_radius_at_least(C, S, R0)
        ->  Snap = refused(small_radius(P))
        ;   T is atan2(S, C) * P / (2 * pi),     % angle in units of levels
            L is round(T),
            (   abs(T - L) >= 0.5 - Margin
            ->  Snap = refused(near_half_bin(P))
            ;   Lv is L mod P,
                Snap = level(Lv)
            )
        )
    ;   Snap = refused(not_finite(P))
    ).

% checks_agree(CheckResidues, CheckModuli, V): every check residue is
% V's residue.
checks_agree([], [], _).
checks_agree([R | Rs], [P | Ps], V) :-
    R =:= V mod P,
    checks_agree(Rs, Ps, V).

finite_number(X) :-
    number(X),
    \+ ( float(X), float_class(X, Cl), memberchk(Cl, [nan, infinite]) ).

%% dnc_radius_at_least(+C, +S, +R0) is semidet.
%  sqrt(C^2 + S^2) >= R0, computed without squaring C or S: with
%  Mx = max(|C|, |S|) and Q = min/max in [0, 1], the radius is
%  Mx * sqrt(1 + Q^2), and the test is Mx >= R0 / sqrt(1 + Q^2).
dnc_radius_at_least(C, S, R0) :-
    A is abs(C), B is abs(S),
    Mx is max(A, B),
    Mx > 0,
    Mn is min(A, B),
    Q is Mn / Mx,
    Mx >= R0 / sqrt(1 + Q * Q).

% crt_step: extend V0 (mod N0) by residue R (mod P). P is small, so a
% search over 0..P-1 is enough for a reference.
crt_step(R, P, V0-N0, V-N) :-
    P1 is P - 1,
    once(( between(0, P1, T), (V0 + N0 * T) mod P =:= R )),
    V is V0 + N0 * T,
    N is N0 * P.

% ---------------------------------------------------------------------
% Generated codec
% ---------------------------------------------------------------------

%% dnc_generate_python(+M, +Class, -Code) is det.
%  Python source for Class's codec: the constants of the resolved layout
%  and decode policy, the encode table written from dnc_encode/4 (one
%  row per grid value, printed so that each float reads back exactly),
%  and a decoder with the same refusals as dnc_decode/4.
dnc_generate_python(M, Class, Code) :-
    dnc_resolved_layout(M, Class, residue(Ms, Cs)),
    decl(M, number_class(Class, grid(Lo, Hi))),
    policy(M, Class, Margin, R0),
    findall(Row, ( between(Lo, Hi, X),
                   dnc_encode(M, Class, X, Pairs),
                   py_row(Pairs, Row) ), Rows),
    atomic_list_concat(Rows, ',\n    ', RowsText),
    py_tuple(Ms, MsT),
    py_tuple(Cs, CsT),
    py_number(Margin, MarginT),
    py_number(R0, R0T),
    format(string(Header),
"# Generated by declarative_number_codec.pl. Do not edit.
# Class ~q: residue(~w, ~w) on grid(~w, ~w), overflow(trap).
import math
import numbers

CLASS = \"~w\"
LO = ~w
HI = ~w
MODULI = ~w
CHECK_MODULI = ~w
PERIODS = MODULI + CHECK_MODULI
SNAP_MARGIN = ~w
MIN_RADIUS = ~w

# TABLE[x - LO][k] is the (cos, sin) pair of component k, from SWI's
# dnc_encode/4.
TABLE = [
    ~w,
]
",
        [Class, Ms, Cs, Lo, Hi, Class, Lo, Hi, MsT, CsT, MarginT, R0T, RowsText]),
    py_body(Body),
    string_concat(Header, Body, Code).

py_row(Pairs, Row) :-
    maplist([C-S, T]>>format(atom(T), '(~w, ~w)', [C, S]), Pairs, Ts),
    py_tuple(Ts, Row).

% py_number(+X, -Text): X as a Python literal that reads back as the value
% SWI's arithmetic uses. An integer prints as itself; a rational (1r8) as
% its correctly rounded float, which is what SWI converts it to when it
% meets a float (0.5 - Margin, R0 / sqrt(...)); a finite float with ~w,
% which round-trips. Anything else is an error, not invalid Python.
py_number(X, T) :- integer(X), !, format(atom(T), '~d', [X]).
py_number(X, T) :- rational(X), !, F is float(X), py_number(F, T).
py_number(X, T) :-
    float(X), \+ ( float_class(X, Cl), memberchk(Cl, [nan, infinite]) ), !,
    format(atom(T), '~w', [X]).
py_number(X, _) :- domain_error(python_finite_number, X).

py_tuple([X], T) :- !, format(atom(T), '(~w,)', [X]).
py_tuple(Xs, T) :- atomic_list_concat(Xs, ', ', I), format(atom(T), '(~w)', [I]).

py_body(
"

def encode(x):
    \"\"\"The pairs for integer x; x outside the grid is an error.\"\"\"
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(\"integer expected: %r\" % (x,))
    if not LO <= x <= HI:
        raise ValueError(\"in_grid(%s, %d, %d): %d\" % (CLASS, LO, HI, x))
    return TABLE[x - LO]


def _finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def radius_at_least(c, s, r0):
    \"\"\"sqrt(c*c + s*s) >= r0 without squaring c or s.\"\"\"
    a, b = abs(c), abs(s)
    mx = max(a, b)
    if mx == 0:
        return False
    q = min(a, b) / mx
    return mx >= r0 / math.sqrt(1 + q * q)


def _coordinate(v):
    # SWI accepts numbers only: no strings, and booleans are not numbers.
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _snap(p, pair):
    # A pair is exactly two numeric coordinates, as SWI's C-S.
    if not (isinstance(pair, (list, tuple)) and len(pair) == 2
            and _coordinate(pair[0]) and _coordinate(pair[1])):
        return (\"refused\", \"not_finite(%d)\" % p)
    c, s = float(pair[0]), float(pair[1])
    if not (_finite(c) and _finite(s)):
        return (\"refused\", \"not_finite(%d)\" % p)
    if not radius_at_least(c, s, MIN_RADIUS):
        return (\"refused\", \"small_radius(%d)\" % p)
    t = math.atan2(s, c) * p / (2 * math.pi)
    lv = _round_half_away(t)
    if abs(t - lv) >= 0.5 - SNAP_MARGIN:
        return (\"refused\", \"near_half_bin(%d)\" % p)
    return (\"level\", lv % p)


def _round_half_away(t):
    # SWI's round/1 rounds half away from zero; Python's round() doesn't.
    return int(math.floor(t + 0.5)) if t >= 0 else -int(math.floor(-t + 0.5))


def decode(pairs):
    \"\"\"('value', x) or ('refused', reason), with the reasons of SWI's
    dnc_decode/4 written as Prolog terms.\"\"\"
    if not isinstance(pairs, (list, tuple)) or len(pairs) != len(PERIODS):
        return (\"refused\", \"pair_count(%d)\" % len(PERIODS))
    levels = []
    for p, pair in zip(PERIODS, pairs):
        kind, val = _snap(p, pair)
        if kind == \"refused\":
            return (kind, val)
        levels.append(val)
    v, n = 0, 1
    for r, m in zip(levels, MODULI):
        t = next(t for t in range(m) if (v + n * t) % m == r)
        v, n = v + n * t, n * m
    if any(v % m != r for r, m in zip(levels[len(MODULI):], CHECK_MODULI)):
        return (\"refused\", \"check_mismatch([%s])\" % \",\".join(map(str, levels)))
    x = v + LO
    if x > HI:
        return (\"refused\", \"out_of_grid(%d)\" % x)
    return (\"value\", x)
").
