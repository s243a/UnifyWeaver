:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR: the relaxed (trainable) three-valued logic of A7 as real
% circuits (step 4 of docs/proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md).
%
% The rules are written once, here, as Prolog arithmetic, and lowered with
% cir_real_lower/3. wam_circuit_py/relaxed_circuits.py holds no arithmetic of
% its own: it runs the circuits exported from this file
% (wam_circuit_py/relaxed_rules.json, checked against a fresh export in CI).
% relaxed_logic.py is the same logic in hand-written JAX, still the default for
% training; the tests hold the two together. What the rules mean, and their
% error against the exact circuits as the temperature goes to 0, is described
% there.
%
%   relaxed_rule/2    one circuit per rule, for any number of members n
%   relaxed_quant/4   one circuit for a whole quantified formula
%
% Encodings: K3 is one value in [0, 1] (false 0, unknown 1/2, true 1); Belnap
% is a pair (for, against), each in [0, 1].
%
% Empty domains and padding. Members have a mask bit, and a masked member is
% never computed with, so it may hold NaN. A quantifier over no members gives
% its identity (`empty`), because the logsumexp is not active there.
%
% Hard evidence. The presence bit is a bit wire: an input, or a compare on
% exact hard scores. No learned value can change it, and where it is set the
% soft operands are not read, so their gradient is exactly 0.
%
% Tolerances. Every output has a value tolerance (in the circuit) and every
% output-input pair a gradient tolerance (relaxed_grad_tol/4), on the operand
% ranges of relaxed_domain/3. Both were written down before any backend was
% measured, from the per-op tolerances of wam_circuit_real, with u = 2^-24:
%
%   connective   logaddexp is allowed 16 ulp of its largest operand, which is
%                32u max(1, 1/T), times T; plus 3 roundings       3e-6
%   soft max     logsumexp of 128 is allowed 144 ulp, 288u        2.5e-5
%   counts       16 members of size 1 in any order: 16u * 16 = 1.5e-5 in L
%                and U; the sigmoid divides by the count temperature (at
%                least 1/4) and has slope at most 1/4; plus the sigmoid's
%                own 12 ulp and 3 roundings                       2.5e-5
%   body         a connective in the body moves L and U by at most
%                16 * 2 * 3e-6                                    1e-4 each
%   gate         3 products (1e-6), then a connective             5e-6
%   mixing       z = logits / T is at most 128, so exp(z - logsumexp) is off
%                by 256u or so relative                           3e-5
%
% A gradient tolerance is a polynomial in 1/T, T being the smallest
% temperature of the call, since dividing by T magnifies the rounding of the
% operands by exactly that. Each coefficient is the same count of roundings
% taken through the derivative: a softmax weight exp(x/T - top)/sum has
% 3u/T + (N + 16)u, and so on. They are bounds to test against, not fits.

:- module(wam_circuit_relaxed, [
    relaxed_rule/2,             % ?Name, -Circuit
    relaxed_quant/4,            % +Encoding, +Quant, +Body, -Circuit
    relaxed_domain/3,           % ?Rule, -MaxN, -Ranges
    relaxed_grad_tol/4,         % ?Rule, ?Output, ?Input, -Coefficients
    relaxed_quant_grad_tol/4,   % +Quant, +Body, ?InputKind, -Coefficients
    relaxed_body_depth/2,       % +Body, -BinaryConnectivesOnTheDeepestPath
    relaxed_rules_write/1       % +Stream
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(library(http/json)).
:- use_module(wam_circuit_real).

:- op(700, xfx, :=).

% ---------------------------------------------------------------------------
% The rules, as arithmetic
% ---------------------------------------------------------------------------

%% Two-argument connectives: log-mean-exp, in [min, max].
soft_or(A, B, T, T * (logaddexp(A / T, B / T) - Ln2)) :- Ln2 is log(2.0).
soft_and(A, B, T, -(T * (logaddexp(-A / T, -B / T) - Ln2))) :- Ln2 is log(2.0).
soft_not(A, 1.0 - A).

%% Many members: log-mean-exp over the unmasked ones; Empty if there are none.
%  Count is the wire that holds their number.
soft_max(X, M, Count, T, Empty,
         ( Count > 0 -> T * (logsumexp(X / T, M) - log(Count)) ; Empty )).
soft_min(X, M, Count, T, Empty,
         ( Count > 0 -> -(T * (logsumexp(-X / T, M) - log(Count))) ; Empty )).

count(M, sum(( M -> 1.0 ; 0.0 ))).

%% Counting: L members told true, U not told false, of D. The comparison
%  L >= K on whole counts becomes a sigmoid with the half-count margin.
told_true(X, max(2.0 * X - 1.0, 0.0)).
told_false(X, max(1.0 - 2.0 * X, 0.0)).

at_least(L, U, K, Tc, sigmoid((L - K + 0.5) / Tc), sigmoid((K - 0.5 - U) / Tc)).
at_most(L, U, K, Tc, sigmoid((K + 0.5 - U) / Tc), sigmoid((L - K - 0.5) / Tc)).

% More than half of D, as a count.
majority(D, floor(D / 2.0) + 1.0).

% Definitions of the wires t and f (told true, told false).
count_sides(at_least(K), L, U, _, _, Tc, [t := A, f := B]) :- at_least(L, U, K, Tc, A, B).
count_sides(at_most(K), L, U, _, _, Tc, [t := A, f := B]) :- at_most(L, U, K, Tc, A, B).
count_sides(most, L, U, D, _, Tc, [k := K, t := A, f := B]) :-
    majority(D, K), at_least(L, U, k, Tc, A, B).
count_sides(exactly(K), L, U, _, T, Tc,
            [t_ge := A1, f_ge := B1, t_le := A2, f_le := B2, t := A, f := B]) :-
    at_least(L, U, K, Tc, A1, B1),
    at_most(L, U, K, Tc, A2, B2),
    soft_and(t_ge, t_le, T, A),
    soft_or(f_ge, f_le, T, B).

% [true] + [not false], halved onto [0, 1].
k3_join(T, F, 0.5 * (T + (1.0 - F))).

%% The staged gate. P is the presence bit. Hard scores are read only where it
%  is set and the weighted, vetoed defaults only where it is not, so the two
%  are disjoint and the max is exact.
gate(P, [ h_for := ( P -> hf ; 0.0 ),
          h_against := ( P -> ha ; 0.0 ),
          s_for := ( P -> 0.0 ; (1.0 - v) * wf * sf ),
          s_against := ( P -> 0.0 ; (1.0 - v) * wa * sa ),
          for := max(h_for, s_for),
          against := max(h_against, s_against),
          show := Show,
          keep := 1.0 - Drop,
          hard_conflict := Hard,
          soft_conflict := Soft,
          present := ( P -> 1.0 ; 0.0 ) ]) :-
    soft_and(for, 1.0 - against, tau, Show),
    soft_and(against, 1.0 - for, tau, Drop),
    soft_and(h_for, h_against, tau, Hard),
    soft_and(s_for, s_against, tau, Soft).

gate_reals([hf, ha, sf, sa, wf, wa, v]).
gate_outputs([out(s_for, tol(1.0e-6, 0)), out(s_against, tol(1.0e-6, 0)),
              out(for, tol(1.0e-6, 0)), out(against, tol(1.0e-6, 0)),
              out(show, tol(5.0e-6, 0)), out(keep, tol(5.0e-6, 0)),
              out(hard_conflict, tol(5.0e-6, 0)), out(soft_conflict, tol(5.0e-6, 0)),
              out(present, tol(0, 0))]).

% Presence from exact hard scores: some evidence above eps.
found(Active, [strength := max(hf, ha), p := cmp(>, strength, eps, Active)]).

% Every definition under the mask, 0 in the padding.
masked(M, Name := E, Name := ( M -> E ; 0.0 )) :- E \= cmp(_, _, _, _).
masked(_, Name := cmp(R, A, B, G), Name := cmp(R, A, B, G)).

% ---------------------------------------------------------------------------
% One circuit per rule
% ---------------------------------------------------------------------------

%% relaxed_rule(?Name, -Circuit) is nondet.
%  Vectors have the size n, which the inputs fix when the circuit runs.
relaxed_rule(Name, Circuit) :-
    rule(Name, Inputs, Defs, Outputs),
    build(Inputs, Defs, Outputs, Circuit).

build(Inputs, Defs, Outputs, Circuit) :-
    maplist(def_ops, Defs, Lists),
    append(Lists, Ops),
    Circuit = real_circuit(Inputs, Ops, Outputs),
    cir_real_check(Circuit).

def_ops(Out := cmp(Rel, A, B, Active), [compare(Out, Rel, A, B, Active)]) :- !.
def_ops(Out := E, Ops) :- cir_real_lower(Out, E, Ops).

rule(soft_or, [real(a), real(b), real(tau)], [y := E], [out(y, tol(3.0e-6, 0))]) :-
    soft_or(a, b, tau, E).
rule(soft_and, [real(a), real(b), real(tau)], [y := E], [out(y, tol(3.0e-6, 0))]) :-
    soft_and(a, b, tau, E).
rule(soft_not, [real(a)], [y := E], [out(y, tol(1.0e-7, 0))]) :-
    soft_not(a, E).
rule(soft_max, [real(x, n), bit(m, n), real(tau), real(empty)], [count := C, y := E],
     [out(y, tol(2.5e-5, 0))]) :-
    count(m, C), soft_max(x, m, count, tau, empty, E).
rule(soft_min, [real(x, n), bit(m, n), real(tau), real(empty)], [count := C, y := E],
     [out(y, tol(2.5e-5, 0))]) :-
    count(m, C), soft_min(x, m, count, tau, empty, E).
rule(k3_tally, [real(x, n), bit(m, n)],
     [l := sum(T, m), d := C, u := d - sum(F, m)], Outs) :-
    count(m, C), told_true(x, T), told_false(x, F), tally_outputs(Outs).
rule(belnap_tally, [real(for, n), real(against, n), bit(m, n)],
     [l := sum(for, m), d := C, u := d - sum(against, m)], Outs) :-
    count(m, C), tally_outputs(Outs).
rule(at_least, [real(l), real(u), real(k), real(tau_c)], Defs, Outs) :-
    count_sides(at_least(k), l, u, none, none, tau_c, Defs), side_outputs(Outs).
rule(at_most, [real(l), real(u), real(k), real(tau_c)], Defs, Outs) :-
    count_sides(at_most(k), l, u, none, none, tau_c, Defs), side_outputs(Outs).
rule(exactly, [real(l), real(u), real(k), real(tau_c), real(tau)], Defs, Outs) :-
    count_sides(exactly(k), l, u, none, tau, tau_c, Defs), side_outputs(Outs).
rule(most, [real(l), real(u), real(d), real(tau_c)], Defs, Outs) :-
    count_sides(most, l, u, d, none, tau_c, Defs), side_outputs(Outs).
rule(k3_join, [real(t), real(f)], [y := E], [out(y, tol(2.0e-7, 0))]) :-
    k3_join(t, f, E).
rule(sigmoid_veto, [real(h), real(theta), real(tau)], [y := sigmoid((h - theta) / tau)],
     [out(y, tol(3.0e-6, 0))]).
rule(hard_veto, [real(h), real(theta)],
     [above := cmp(>, h, theta, 1), y := ( above -> 1.0 ; 0.0 )], [out(y, tol(0, 0))]).
rule(presence, [real(hf), real(ha), real(eps)], Defs, [out(y, tol(0, 0))]) :-
    found(1, Found), append(Found, [y := ( p -> 1.0 ; 0.0 )], Defs).
% The gate with the hard path's own presence bit, and with the bit found from
% exact hard scores.
rule(gate, Ins, Defs, Outs) :-
    gate_reals(Rs), maplist([R, real(R)]>>true, Rs, Is),
    append(Is, [bit(p), real(tau)], Ins),
    gate(p, Defs), gate_outputs(Outs).
rule(gate_exact_hard, Ins, Defs, Outs) :-
    gate_reals(Rs), maplist([R, real(R)]>>true, Rs, Is),
    append(Is, [real(eps), real(tau)], Ins),
    found(1, Found), gate(p, Gate), append(Found, Gate, Defs), gate_outputs(Outs).
% One gate per candidate, the gated scores and the counts.
rule(keep_mask, Ins, Defs, Outs) :-
    gate_reals(Rs), maplist([R, real(R, n)]>>true, [score|Rs], Is),
    append(Is, [bit(p, n), bit(m, n), real(tau)], Ins),
    keep_mask_defs([], Defs), keep_mask_outputs(Outs).
rule(keep_mask_exact_hard, Ins, Defs, Outs) :-
    gate_reals(Rs), maplist([R, real(R, n)]>>true, [score|Rs], Is),
    append(Is, [bit(m, n), real(eps), real(tau)], Ins),
    found(m, Found), keep_mask_defs(Found, Defs), keep_mask_outputs(Outs).
% softmax(logits / tau), then the weighted sums of the contexts' answers. The
% weights are divided by their sum: the rounding of the logsumexp is the same
% factor in each of them, so it cancels. The rounding of logits / tau does not:
% the tolerances hold for logits within relaxed_domain/3, and a large common
% shift can lose the gaps ([16777216, 16777218] / 3 has the gap 1/2, not 2/3).
rule(context_mix, [real(logits, n), real(for_c, n), real(against_c, n), real(tau)],
     [ z := logits / tau,
       e := exp(z - logsumexp(z)),
       pi := e / sum(e),
       for := sum(pi * for_c),
       against := sum(pi * against_c) ],
     [ out(pi, tol(3.0e-5, 0)), out(for, tol(5.0e-5, 0)), out(against, tol(5.0e-5, 0)) ]).

tally_outputs([out(l, tol(2.0e-5, 0)), out(u, tol(2.0e-5, 0)), out(d, tol(0, 0))]).
side_outputs([out(t, tol(6.0e-6, 0)), out(f, tol(6.0e-6, 0))]).

keep_mask_defs(Found0, Defs) :-
    gate(p, Gate),
    append(Gate, [gated := keep * score], Rows0),
    append(Found0, Rows0, Rows1),
    maplist(masked(m), Rows1, Rows),
    append(Rows, [ kept := sum(keep), shown := sum(show),
                   hard_conflicts := sum(hard_conflict),
                   soft_conflicts := sum(soft_conflict) ], Defs).

keep_mask_outputs(Outs) :-
    gate_outputs(Gate),
    append(Gate, [ out(gated, tol(5.0e-5, 0)),
                   out(kept, tol(1.0e-4, 0)), out(shown, tol(1.0e-4, 0)),
                   out(hard_conflicts, tol(1.0e-4, 0)),
                   out(soft_conflicts, tol(1.0e-4, 0)) ], Outs).

% ---------------------------------------------------------------------------
% One circuit for a whole quantified formula
% ---------------------------------------------------------------------------

%% relaxed_quant(+Encoding, +Quant, +Body, -Circuit) is det.
%  Encoding: k3 | belnap. Quant: forall | exists | at_least(K) | at_most(K) |
%  exactly(K) | most. Body: atoms, not/1, and/2, or/2, implies/2.
%  Inputs: for an atom p, real(x_p, n) in K3, or real(for_p, n) and
%  real(against_p, n); bit(m, n); real(tau); and real(tau_c) for a count.
%  Outputs: y in K3, t and f (for and against) in Belnap.
relaxed_quant(Enc, Quant, Body, Circuit) :-
    must_be(oneof([k3, belnap]), Enc),
    body_atoms(Body, Atoms),
    findall(real(I, n), ( member(A, Atoms), atom_input(Enc, A, I) ), Is),
    ( counting(Quant) -> Ts = [real(tau), real(tau_c)] ; Ts = [real(tau)] ),
    append([Is, [bit(m, n)], Ts], Inputs),
    count(m, C),
    quant_defs(Enc, Quant, Body, Defs),
    relaxed_body_depth(Body, Depth),
    quant_tol(Quant, Depth, Tol),
    ( Enc == k3 -> Outs = [out(y, Tol)] ; Outs = [out(t, Tol), out(f, Tol)] ),
    build(Inputs, [d := C|Defs], Outs, Circuit).

counting(Q) :- memberchk(Q, [at_least(_), at_most(_), exactly(_), most]).

% Prefixed, so that no atom can take the name of another wire.
atom_input(k3, A, I) :- atom_concat(x_, A, I).
atom_input(belnap, A, I) :- member(P, [for_, against_]), atom_concat(P, A, I).

body_atoms(Body, Atoms) :-
    findall(A, body_atom(Body, A), As),
    sort(As, Atoms).

body_atom(A, A) :- atom(A), !.
body_atom(B, A) :- connective(B, Args), !, member(X, Args), body_atom(X, A).
body_atom(B, _) :- domain_error(relaxed_body, B).

connective(not(A), [A]).
connective(and(A, B), [A, B]).
connective(or(A, B), [A, B]).
connective(implies(A, B), [A, B]).

%% relaxed_body_depth(+Body, -Depth): binary connectives on the deepest path.
relaxed_body_depth(A, 0) :- atom(A), !.
relaxed_body_depth(not(A), D) :- !, relaxed_body_depth(A, D).
relaxed_body_depth(B, D) :-
    connective(B, [X, Y]),
    relaxed_body_depth(X, DX), relaxed_body_depth(Y, DY),
    D is 1 + max(DX, DY).

k3_body(A, I) :- atom(A), !, atom_input(k3, A, I).
k3_body(not(B), E) :- k3_body(B, E0), soft_not(E0, E).
k3_body(implies(A, B), E) :- k3_body(or(not(A), B), E).
k3_body(and(A, B), E) :- k3_body(A, X), k3_body(B, Y), soft_and(X, Y, tau, E).
k3_body(or(A, B), E) :- k3_body(A, X), k3_body(B, Y), soft_or(X, Y, tau, E).

belnap_body(A, F, G) :- atom(A), !, findall(I, atom_input(belnap, A, I), [F, G]).
belnap_body(not(B), G, F) :- belnap_body(B, F, G).
belnap_body(implies(A, B), F, G) :- belnap_body(or(not(A), B), F, G).
belnap_body(and(A, B), F, G) :-
    belnap_body(A, F1, G1), belnap_body(B, F2, G2),
    soft_and(F1, F2, tau, F), soft_or(G1, G2, tau, G).
belnap_body(or(A, B), F, G) :-
    belnap_body(A, F1, G1), belnap_body(B, F2, G2),
    soft_or(F1, F2, tau, F), soft_and(G1, G2, tau, G).

quant_defs(k3, Quant, Body, [v := ( m -> V ; 0.0 )|Defs]) :-
    k3_body(Body, V),
    (   Quant == forall -> soft_min(v, m, d, tau, 1.0, E), Defs = [y := E]
    ;   Quant == exists -> soft_max(v, m, d, tau, 0.0, E), Defs = [y := E]
    ;   told_true(v, T), told_false(v, F),
        quant_sides(Quant, Sides),
        k3_join(t, f, J),
        append([[l := sum(T, m), u := d - sum(F, m)], Sides, [y := J]], Defs)
    ).
quant_defs(belnap, Quant, Body, [vf := ( m -> F ; 0.0 ), va := ( m -> G ; 0.0 )|Defs]) :-
    belnap_body(Body, F, G),
    (   Quant == forall
    ->  soft_min(vf, m, d, tau, 1.0, E1), soft_max(va, m, d, tau, 0.0, E2),
        Defs = [t := E1, f := E2]
    ;   Quant == exists
    ->  soft_max(vf, m, d, tau, 0.0, E1), soft_min(va, m, d, tau, 1.0, E2),
        Defs = [t := E1, f := E2]
    ;   quant_sides(Quant, Sides),
        append([l := sum(vf, m), u := d - sum(va, m)], Sides, Defs)
    ).

quant_sides(Quant, Sides) :-
    (   counting(Quant), count_sides(Quant, l, u, d, tau, tau_c, Sides) -> true
    ;   domain_error(relaxed_quantifier, Quant)
    ).

quant_tol(Quant, Depth, tol(Abs, 0)) :-
    (   counting(Quant) -> Abs is 3.0e-5 + 1.0e-4 * Depth
    ;   Abs is 2.5e-5 + 3.0e-6 * Depth
    ).

% ---------------------------------------------------------------------------
% Where the tolerances hold, and the gradient tolerances
% ---------------------------------------------------------------------------

%% relaxed_domain(?Rule, -MaxN, -Ranges) is nondet.
%  Ranges: Input-r(Lo, Hi) or Input-scale(Lo, Hi) for a real input,
%  Input-whole(Lo, Hi) for a count.
%  relaxed_quant circuits use the rules quant and count. Ranges with r are
%  sampled evenly, those with scale evenly in the logarithm.
relaxed_domain(Rule, 1, [a-r(0, 1), b-r(0, 1), tau-T]) :-
    member(Rule, [soft_or, soft_and]), tau_range(T).
relaxed_domain(soft_not, 1, [a-r(0, 1)]).
relaxed_domain(Rule, 128, [x-r(0, 1), tau-T, empty-r(0, 1)]) :-
    member(Rule, [soft_max, soft_min]), tau_range(T).
relaxed_domain(k3_tally, 16, [x-r(0, 1)]).
relaxed_domain(belnap_tally, 16, [for-r(0, 1), against-r(0, 1)]).
relaxed_domain(Rule, 1, [l-r(0, 16), u-r(0, 16), k-whole(0, 16), tau_c-scale(0.25, 4)]) :-
    member(Rule, [at_least, at_most]).
relaxed_domain(exactly, 1, [l-r(0, 16), u-r(0, 16), k-whole(0, 16), tau_c-scale(0.25, 4),
                            tau-T]) :- tau_range(T).
relaxed_domain(most, 1, [l-r(0, 16), u-r(0, 16), d-whole(0, 16), tau_c-scale(0.25, 4)]).
relaxed_domain(k3_join, 1, [t-r(0, 1), f-r(0, 1)]).
relaxed_domain(sigmoid_veto, 1, [h-r(0, 1), theta-r(0, 1), tau-T]) :- tau_range(T).
relaxed_domain(hard_veto, 1, [h-r(0, 1), theta-r(0, 1)]).
relaxed_domain(presence, 1, [hf-r(0, 1), ha-r(0, 1), eps-r(0, 0)]).
relaxed_domain(Rule, N, Ranges) :-
    member(Rule-N-Extra, [ gate-1-[], gate_exact_hard-1-[eps-r(0, 0)],
                           keep_mask-16-[score-r(0, 8)],
                           keep_mask_exact_hard-16-[score-r(0, 8), eps-r(0, 0)] ]),
    gate_reals(Rs), maplist([R, R-r(0, 1)]>>true, Rs, Gs),
    append([Gs, Extra, [tau-T]], Ranges), tau_range(T).
relaxed_domain(context_mix, 16, [logits-r(-8, 8), for_c-r(0, 1), against_c-r(0, 1),
                                 tau-scale(0.0625, 1)]).
relaxed_domain(quant, 128, [atom-r(0, 1), tau-T]) :- tau_range(T).
relaxed_domain(count, 16, [atom-r(0, 1), tau-T, tau_c-scale(0.25, 4)]) :- tau_range(T).

tau_range(scale(0.0009765625, 1)).

%% relaxed_grad_tol(?Rule, ?Output, ?Input, -Coefficients) is nondet.
%  The absolute error allowed in d Output / d Input is C0 + C1/T + C2/T^2 ...,
%  T the smallest of tau and tau_c in the call (1 without either).
relaxed_grad_tol(Rule, Out, In, Cs) :-
    relaxed_rule(Rule, real_circuit(Ins, _, Outs)),
    member(out(Out, _), Outs),
    member(I, Ins), I =.. [real, In|_],
    once(grad_tol(Rule, Out, In, Cs)).

temperature(tau).
temperature(tau_c).

grad_tol(R, _, In, Cs) :-
    memberchk(R, [soft_or, soft_and]), !,
    ( temperature(In) -> Cs = [2.0e-6, 4.0e-6, 2.0e-7] ; Cs = [2.0e-6, 2.0e-7] ).
grad_tol(R, _, In, Cs) :-
    memberchk(R, [soft_max, soft_min]), !,
    ( temperature(In) -> Cs = [5.0e-6, 3.5e-5, 4.0e-7] ; Cs = [1.0e-5, 2.0e-7] ).
grad_tol(R, _, _, [1.0e-6]) :- memberchk(R, [soft_not, k3_tally, belnap_tally, k3_join]).
grad_tol(R, _, _, [0]) :- memberchk(R, [hard_veto, presence]).
grad_tol(sigmoid_veto, _, _, [0, 3.0e-6, 1.0e-6]).
grad_tol(R, _, _, [0, 5.0e-6, 3.0e-6]) :- memberchk(R, [at_least, at_most, most]).
grad_tol(exactly, _, _, [2.0e-6, 1.0e-5, 8.0e-6]).
grad_tol(R, Out, In, Cs) :-
    memberchk(R, [gate, gate_exact_hard]), gate_grad(Out, In, 1, Cs).
grad_tol(R, Out, In, Cs) :-
    memberchk(R, [keep_mask, keep_mask_exact_hard]),
    (   Out == gated -> gate_grad(keep, In, 8, Cs)
    ;   memberchk(Out, [kept, shown, hard_conflicts, soft_conflicts])
    ->  ( In == tau -> gate_grad(keep, In, 16, Cs) ; gate_grad(keep, In, 1, Cs) )
    ;   gate_grad(Out, In, 1, Cs)
    ).
grad_tol(context_mix, _, In, Cs) :-
    (   In == logits -> Cs = [0, 1.0e-5, 5.0e-6]
    ;   In == tau -> Cs = [0, 0, 8.0e-5, 4.0e-5]
    ;   Cs = [3.0e-5]
    ).

gate_grad(Out, _, K, [C]) :-
    memberchk(Out, [s_for, s_against, for, against, present]), !, C is K * 1.0e-6.
gate_grad(_, tau, K, Cs) :- !, maplist({K}/[A, B]>>( B is K * A ), [5.0e-6, 1.0e-5, 2.0e-6], Cs).
gate_grad(_, _, K, Cs) :- maplist({K}/[A, B]>>( B is K * A ), [5.0e-6, 2.0e-6], Cs).

%% relaxed_quant_grad_tol(+Quant, +Body, ?InputKind, -Coefficients) is nondet.
%  InputKind: atom | tau | tau_c. For a whole formula: the rule's tolerance,
%  plus for each connective on the deepest path the shift that its value error
%  gives the next softmax weight or sigmoid, times the atom's occurrences.
relaxed_quant_grad_tol(Quant, Body, Kind, Cs) :-
    relaxed_body_depth(Body, D),
    findall(A, body_atom(Body, A), As), length(As, Occ),
    (   counting(Quant)
    ->  member(Kind, [atom, tau, tau_c]),
        ( Kind == atom -> W = Occ ; W is 16 * Occ ),
        maplist({W, D}/[A, B]>>( B is W * (1 + D) * A ), [2.0e-6, 1.0e-5, 1.2e-5], Cs)
    ;   member(Kind, [atom, tau]),
        (   Kind == atom
        ->  maplist({Occ, D}/[A, B]>>( B is Occ * (1 + D) * A ), [1.0e-5, 4.0e-6], Cs)
        ;   maplist({Occ, D}/[A, B]>>( B is Occ * (1 + D) * A ), [5.0e-6, 3.5e-5, 4.0e-6], Cs)
        )
    ).

% ---------------------------------------------------------------------------
% Export
% ---------------------------------------------------------------------------

%% relaxed_rules_write(+Stream) is det.
%  All rules as one JSON object, a rule to a line. Writes the file that
%  relaxed_circuits.py runs:
%    swipl -q -g "relaxed_rules_write(user_output)" -t halt \
%      src/unifyweaver/targets/wam_circuit_relaxed.pl \
%      > src/unifyweaver/targets/wam_circuit_py/relaxed_rules.json
relaxed_rules_write(S) :-
    findall(N-J, ( relaxed_rule(N, C), cir_real_to_json(C, J) ), Rules),
    length(Rules, Len),
    format(S, '{~n', []),
    forall(nth1(I, Rules, N-J),
           (   format(S, '"~w": ', [N]),
               json_write_dict(S, J, [width(0)]),
               ( I < Len -> format(S, ',~n', []) ; format(S, '~n}~n', []) )
           )).
