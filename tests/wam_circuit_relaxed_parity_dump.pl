:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump the relaxed A7 rules (wam_circuit_relaxed) as JSONL for the value,
% status and gradient checks in tests/test_wam_circuit_relaxed_circuits.py.
%
% Lines, by kind:
%   rule   one library rule: operand ranges, gradient tolerances, and cases
%          with the float64 reference evaluator's result
%   quant  a whole quantified formula as one circuit, the same way
%
% Masked members hold NaN: they must not reach a result.
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_relaxed_parity_dump.pl > /tmp/relaxed.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_real').
:- use_module('../src/unifyweaver/targets/wam_circuit_relaxed').
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).
:- use_module(library(http/json)).

main :-
    set_random(seed(4600)),
    forall(relaxed_rule(Name, Circuit), rule_line(Name, Circuit)),
    forall(formula(Enc, Quant, Body), quant_line(Enc, Quant, Body)),
    halt.

formula(Enc, Quant, Body) :-
    member(Enc, [k3, belnap]),
    member(Quant, [forall, exists, at_least(2), at_most(1), exactly(2), most]),
    member(Body, [p, not(p), and(p, q), implies(p, or(q, not(p)))]).

rule_line(Name, Circuit) :-
    relaxed_domain(Name, MaxN, Ranges),
    findall(_{out: OS, in: IS, tol: Cs},
            ( relaxed_grad_tol(Name, O, I, Cs), atom_string(O, OS), atom_string(I, IS) ),
            Grads),
    cases(Circuit, MaxN, Ranges, Cases),
    atom_string(Name, NS),
    ranges_json(Ranges, RJ),
    write_line(_{kind: "rule", name: NS, max_n: MaxN, ranges: RJ, grads: Grads, cases: Cases}).

quant_line(Enc, Quant, Body) :-
    relaxed_quant(Enc, Quant, Body, Circuit),
    Circuit = real_circuit(Ins, _, _),
    ( memberchk(real(tau_c), Ins) -> Rule = count ; Rule = quant ),
    relaxed_domain(Rule, MaxN, Ranges0),
    selectchk(atom-A, Ranges0, Temps),
    findall(I-A, member(real(I, n), Ins), As),
    append(As, Temps, Ranges),
    findall(KS-Cs, ( relaxed_quant_grad_tol(Quant, Body, K, Cs), atom_string(K, KS) ), Gs),
    dict_create(Grads, json, Gs),
    cases(Circuit, MaxN, Ranges, Cases),
    maplist(term_to_string, [Enc, Quant, Body], [ES, QS, BS]),
    ranges_json(Ranges, RJ),
    cir_real_to_json(Circuit, CJ),
    relaxed_body_depth(Body, Depth),
    write_line(_{kind: "quant", encoding: ES, quant: QS, body: BS, depth: Depth, circuit: CJ,
                 max_n: MaxN, ranges: RJ, grads: Grads, cases: Cases}).

term_to_string(T, S) :- format(string(S), '~w', [T]).

ranges_json(Ranges, J) :-
    maplist([N-R, N-_{kind: K, lo: Lo, hi: Hi}]>>( R =.. [K0, Lo, Hi], atom_string(K0, K) ),
            Ranges, Ps),
    dict_create(J, json, Ps).

% Random cases at several sizes, then an all-masked one, a zero temperature
% and a NaN that is read.
cases(Circuit, MaxN, Ranges, Cases) :-
    Circuit = real_circuit(Ins, _, _),
    findall(I, ( member(Size, [1, 2, 3, 5, 8, max]), size(Size, MaxN, N), sample(Ins, Ranges, N, some, I) ), R1),
    findall(I, ( memberchk(bit(m, n), Ins), sample(Ins, Ranges, 3, none, I) ), R2),
    findall(I, ( member(real(T), Ins), memberchk(T, [tau, tau_c]),
                 sample(Ins, Ranges, 2, all, I0), put(I0, T, 0.0, I) ), R3),
    findall(I, ( Ins = [First|_], sample(Ins, Ranges, 2, all, I0),
                 ( First = real(X) -> put(I0, X, nan, I) ; First = real(X, _), put(I0, X, [0.5, nan], I) ) ), R4),
    append([R1, R2, R3, R4], Rows),
    maplist(case(Circuit), Rows, Cases).

size(max, MaxN, MaxN) :- !.
size(N, MaxN, N) :- N =< MaxN.

put(Row, Name, V, Out) :- maplist([K = V0, K = V1]>>( K == Name -> V1 = V ; V1 = V0 ), Row, Out).

sample(Ins, Ranges, N, Which, Row) :-
    numlist_(N, Is),
    maplist({Which}/[I, B]>>mask_bit(Which, I, B), Is, Ms),
    maplist(input_value(Ranges, Ms), Ins, Row).

numlist_(0, []) :- !.
numlist_(N, L) :- numlist(1, N, L).

mask_bit(all, _, 1).
mask_bit(none, _, 0).
mask_bit(some, I, B) :- ( ( I =:= 1 ; maybe(0.7) ) -> B = 1 ; B = 0 ).

input_value(_, Ms, bit(m, n), m = Ms) :- !.
input_value(_, Ms, bit(B, n), B = Vs) :- !, maplist([_, V]>>random_member(V, [0, 1]), Ms, Vs).
input_value(_, _, bit(B), B = V) :- !, random_member(V, [0, 1]).
input_value(Rs, _, real(X), X = V) :- !, memberchk(X-R, Rs), draw(X, R, V).
% context_mix has no mask, so Ms only gives its size.
input_value(Rs, Ms, real(X, n), X = Vs) :-
    memberchk(X-R, Rs),
    (   memberchk(X, [logits, for_c, against_c]) -> maplist([_, V]>>draw(X, R, V), Ms, Vs)
    ;   maplist([M, V]>>( M =:= 1 -> draw(X, R, V) ; V = nan ), Ms, Vs)
    ).

% Hard scores are exactly 0 half of the time, so that both sides of the
% presence bit occur.
draw(X, _, 0.0) :- memberchk(X, [hf, ha]), maybe(0.5), !.
draw(_, whole(Lo, Hi), V) :- !, random_between(Lo, Hi, I), V is float(I).
draw(_, scale(Lo, Hi), V) :- !, random(U), f32_round(Lo * exp(U * log(Hi / Lo)), V).
draw(_, r(Lo, Hi), V) :- random(U), f32_round(Lo + U * (Hi - Lo), V).

case(Circuit, Inputs, _{inputs: IJ, expected: EJ}) :-
    cir_real_eval(Circuit, Inputs, Outputs, Status),
    maplist([N = V, N-J]>>cir_real_values_json(V, J), Inputs, Pairs),
    dict_create(IJ, json, Pairs),
    cir_real_result_json(Outputs, Status, EJ).

write_line(Dict) :-
    json_write_dict(user_output, Dict, [width(0)]),
    nl(user_output).
