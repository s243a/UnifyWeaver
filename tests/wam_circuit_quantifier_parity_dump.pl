:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Dump the A7 three-valued quantifier trees (wam_circuit_quantifiers) as
% JSONL for NumPy / JAX backend parity.
%
% One line per circuit: an encoding (k3 or belnap), a quantifier, a body
% and a domain size N. The circuit (decls + compiled ops) is lowered once;
% every line then carries many assignments of member values. Each
% assignment has
%   state0    - the input tables filled in, all wires zero
%   expected  - the Prolog exact evaluator's final state (full snapshot)
%   reference - the answer of the reference fold, which does not use the
%               circuit (k3_ref_quant/4 or belnap_ref_quant/4)
%   circuit   - the answer the Prolog circuit run decodes
% so a backend can be checked against both the Prolog circuit and the
% intended semantics.
%
% Coverage mirrors tests/test_wam_circuit_quantifiers.pl: every K3 input
% for seven bodies on domains of 0 to 3 members (both encodings), one atom
% on 4 to 6 members, every Belnap input (with conflicts) for five bodies on
% 0 to 2 members, the stated-answer fixtures, and seeded random inputs on
% larger domains (8 to 128 members) so the trees are several layers deep.
%
% main_counting/0 dumps the counting quantifiers (at_least(K),
% at_most(K), exactly(K), most) the same way, as a separate JSONL: every
% K3 input for one atom on 0 to 4 members and for implies(p, q) on 0 to 2
% (both encodings), every Belnap input with conflicts for one atom on 0 to
% 3 and for and(p, q) on 0 to 2, the stated-answer fixtures, and inputs on
% 8 to 128 members built to sit on each side of the threshold, plus
% seeded random inputs skewed towards true or false.
%
% Usage (from repo root):
%   swipl -q -g main -t halt tests/wam_circuit_quantifier_parity_dump.pl \
%     > /tmp/quant.jsonl
%   swipl -q -g main_counting -t halt \
%     tests/wam_circuit_quantifier_parity_dump.pl > /tmp/count.jsonl

:- use_module('../src/unifyweaver/targets/wam_circuit_quantifiers').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_json').
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(aggregate)).

main :-
    set_random(seed(4517)),
    dump_all(user_output),
    halt.

main_counting :-
    set_random(seed(4531)),
    dump_counting(user_output),
    halt.

k3_values([false, unknown, true]).
belnap_values([false, unknown, true, both]).

bodies([ p,
         not(p),
         and(p, q),
         or(p, q),
         implies(p, q),
         and(p, not(q)),
         or(not(p), and(p, q)) ]).

conflict_bodies([p, not(p), and(p, q), or(p, q), implies(p, q)]).

deep_bodies([p, implies(p, q), or(not(p), and(p, q))]).
deep_sizes([8, 17, 64, 128]).
deep_samples(6).

dump_all(Out) :-
    k3_values(KV),
    belnap_values(BV),
    bodies(Bodies),
    % Every K3 input on 0..3 members, in both encodings (Belnap reads a
    % K3 value as evidence: true (1,0), false (0,1), unknown (0,0)).
    forall(( member(Enc, [k3, belnap]),
             member(Body, Bodies),
             between(0, 3, N),
             member(Q, [forall, exists]) ),
           ( all_rows(N, Body, KV, RowsList),
             emit(Out, exhaustive, Enc, Q, Body, N, RowsList) )),
    % One atom, every K3 input on 4..6 members.
    forall(( member(Enc, [k3, belnap]),
             between(4, 6, N),
             member(Q, [forall, exists]) ),
           ( all_rows(N, p, KV, RowsList),
             emit(Out, single_atom, Enc, Q, p, N, RowsList) )),
    % Belnap inputs, conflicts (both) included.
    conflict_bodies(CB),
    forall(( member(Body, CB),
             between(0, 2, N),
             member(Q, [forall, exists]) ),
           ( all_rows(N, Body, BV, RowsList),
             emit(Out, conflicts, belnap, Q, Body, N, RowsList) )),
    % Stated-answer fixtures (same inputs and answers as the plunit file).
    forall(fixture(Id, Enc, Q, Body, Rows, Want),
           ( length(Rows, N),
             emit_fixture(Out, Id, Enc, Q, Body, N, Rows, Want) )),
    % Deeper trees: seeded random inputs.
    deep_bodies(DB),
    deep_sizes(DS),
    deep_samples(K),
    forall(( member(Body, DB),
             member(N, DS),
             member(Enc-Vals, [k3-KV, belnap-BV]),
             member(Q, [forall, exists]) ),
           ( random_rows(K, N, Body, Vals, RowsList),
             emit(Out, deep, Enc, Q, Body, N, RowsList) )).

% ---------------------------------------------------------------------
% Inputs
% ---------------------------------------------------------------------

all_rows(N, Body, Vals, RowsList) :-
    quant_body_atoms(Body, Atoms),
    findall(Rows, rows(N, Atoms, Vals, Rows), RowsList).

rows(N, Atoms, Vals, Rows) :-
    length(Rows, N),
    maplist(row(Atoms, Vals), Rows).
row(Atoms, Vals, Row) :-
    maplist([A, A-V]>>member(V, Vals), Atoms, Row).

% K random assignments. The first two pin the edge cases a random draw on
% a large domain would almost never hit: every member true, every member
% false (where forall and exists turn on a single tree path).
random_rows(K, N, Body, Vals, [AllT, AllF | Rand]) :-
    quant_body_atoms(Body, Atoms),
    length(AllT, N), maplist(const_row(Atoms, true), AllT),
    length(AllF, N), maplist(const_row(Atoms, false), AllF),
    K2 is K - 2,
    length(Rand, K2),
    maplist(random_assignment(N, Atoms, Vals), Rand).

const_row(Atoms, V, Row) :- maplist([A, A-V]>>true, Atoms, Row).

random_assignment(N, Atoms, Vals, Rows) :-
    length(Rows, N),
    maplist(random_row(Atoms, Vals), Rows).
random_row(Atoms, Vals, Row) :-
    maplist([A, A-V]>>random_member(V, Vals), Atoms, Row).

% fixture(Id, Encoding, Quant, Body, Rows, StatedAnswer).
fixture(forall_open_world, k3, forall, feathers,
        [[feathers-true], [feathers-true], [feathers-unknown]], unknown).
fixture(forall_counterexample, k3, forall, feathers,
        [[feathers-unknown], [feathers-false], [feathers-true]], false).
fixture(exists_witness, k3, exists, flies,
        [[flies-false], [flies-unknown], [flies-true]], true).
fixture(exists_all_false, k3, exists, flies,
        [[flies-false], [flies-false]], false).
fixture(exists_unknown, k3, exists, flies,
        [[flies-false], [flies-unknown]], unknown).
fixture(empty_forall_k3, k3, forall, p, [], true).
fixture(empty_exists_k3, k3, exists, p, [], false).
fixture(empty_forall_belnap, belnap, forall, p, [], true).
fixture(empty_exists_belnap, belnap, exists, p, [], false).
fixture(implication, k3, forall, implies(flies, wings),
        [[flies-true, wings-true], [flies-false, wings-unknown]], true).
fixture(belnap_conflict, belnap, forall, p, [[p-true], [p-both]], both).
fixture(belnap_conflict_and_counterexample, belnap, forall, p,
        [[p-both], [p-false]], false).

% ---------------------------------------------------------------------
% Circuits
% ---------------------------------------------------------------------

% Lower one circuit, then evaluate it on every assignment.
emit(Out, Group, Enc, Q, Body, N, RowsList) :-
    lower(Enc, Q, Body, N, Decls, Compiled, Outputs),
    maplist(assignment(Enc, Q, Body, Decls, Compiled), RowsList, Cases),
    format(atom(Name), '~w_~w_~w_~q_n~w', [Group, Enc, Q, Body, N]),
    write_circuit(Out, Name, Group, Enc, Q, Body, N, Decls, Compiled, Outputs, Cases).

emit_fixture(Out, Id, Enc, Q, Body, N, Rows, Want) :-
    lower(Enc, Q, Body, N, Decls, Compiled, Outputs),
    assignment(Enc, Q, Body, Decls, Compiled, Rows, Case0),
    term_string(Want, WantS),
    Case = Case0.put(stated, WantS),
    (   Case.reference == WantS, Case.circuit == WantS
    ->  true
    ;   throw(error(fixture_disagrees(Id, Want, Case.reference, Case.circuit), _))
    ),
    format(atom(Name), 'fixture_~w', [Id]),
    write_circuit(Out, Name, fixture, Enc, Q, Body, N, Decls, Compiled, Outputs, [Case]).

lower(k3, Q, Body, N, Decls, Compiled, ["q_out"]) :-
    quant_body_atoms(Body, Atoms),
    cir_quant_decls(k3, Atoms, N, Decls),
    cir_lower_k3_quant(Q, Body, N, q_out, Ops),
    cir_compile_ops(Decls, Ops, Compiled).
lower(belnap, Q, Body, N, Decls, Compiled, ["q_for", "q_against"]) :-
    quant_body_atoms(Body, Atoms),
    cir_quant_decls(belnap, Atoms, N, Decls),
    cir_lower_belnap_quant(Q, Body, N, q_for, q_against, Ops),
    cir_compile_ops(Decls, Ops, Compiled).

assignment(Enc, Q, Body, Decls, Compiled, Rows, Case) :-
    quant_body_atoms(Body, Atoms),
    cir_init_state(Decls, S0a),
    foldl(set_tables(Enc, Rows), Atoms, S0a, S0),
    cir_eval_compiled(Decls, Compiled, S0, S),
    cir_get_status(S, Status),
    (   Status == ok
    ->  true
    ;   throw(error(circuit_status(Status), _))
    ),
    decode(Enc, S, Got),
    reference(Enc, Q, Body, Rows, Ref),
    cir_state_to_json(S0, S0J),
    cir_state_to_json(S, SJ),
    term_string(Ref, RefS),
    term_string(Got, GotS),
    Case = _{state0: S0J, expected: SJ, reference: RefS, circuit: GotS}.

set_tables(k3, Rows, Atom, S0, S) :-
    atom_concat(k3_, Atom, T),
    maplist(row_value(Atom), Rows, Truths),
    maplist([Tr, C]>>k3_code(Tr, C), Truths, Codes),
    cir_set_table(S0, T, Codes, S).
set_tables(belnap, Rows, Atom, S0, S) :-
    atom_concat(bf_, Atom, TF),
    atom_concat(ba_, Atom, TA),
    maplist(row_value(Atom), Rows, Truths),
    maplist([Tr, F, A]>>belnap_code(Tr, F, A), Truths, Fs, As),
    cir_set_table(S0, TF, Fs, S1),
    cir_set_table(S1, TA, As, S).

row_value(Atom, Row, Truth) :- memberchk(Atom-Truth, Row).

decode(k3, S, Got) :-
    cir_get_wire(S, q_out, C0),
    C is round(C0),
    once(k3_code(Got, C)).
decode(belnap, S, Got) :-
    cir_get_wire(S, q_for, F0),
    cir_get_wire(S, q_against, A0),
    F is round(F0), A is round(A0),
    once(belnap_code(Got, F, A)).

% The Belnap reference folds K3 inputs too: a K3 value is Belnap evidence.
reference(k3, Q, Body, Rows, Ref) :- k3_ref_quant(Q, Body, Rows, Ref).
reference(belnap, Q, Body, Rows, Ref) :- belnap_ref_quant(Q, Body, Rows, Ref).

write_circuit(Out, Name, Group, Enc, Q, Body, N, Decls, Compiled, Outputs, Cases) :-
    cir_decls_to_json(Decls, DeclsJ),
    cir_ops_to_json(Compiled, OpsJ),
    term_string(Body, BodyS),
    atom_string(Name, NameS),
    atom_string(Group, GroupS),
    atom_string(Enc, EncS),
    term_string(Q, QS),
    cir_reduce_depth(N, Depth),
    length(Compiled, NOps),
    Line = _{ name: NameS, group: GroupS, encoding: EncS, quant: QS,
              body: BodyS, n: N, depth: Depth, op_count: NOps,
              outputs: Outputs, decls: DeclsJ, ops: OpsJ,
              assignments: Cases },
    cir_write_json_line(Out, Line).

% ---------------------------------------------------------------------
% Counting quantifiers
% ---------------------------------------------------------------------

% Every counting quantifier worth trying on N members (K = N + 1 is out
% of reach), and most.
count_quant(N, Q) :-
    N1 is N + 1,
    (   member(F, [at_least, at_most, exactly]),
        between(0, N1, K),
        Q =.. [F, K]
    ;   Q = most
    ).

% A few per deep domain: the forall and exists ends, the middle, and most.
deep_count_quant(N, Q) :-
    H is N // 2,
    T is N // 3,
    member(Q, [at_least(1), at_least(N), at_least(H), at_most(T),
               exactly(H), most]).

count_deep_bodies([p, implies(p, q)]).
count_deep_samples(6).

dump_counting(Out) :-
    k3_values(KV),
    belnap_values(BV),
    forall(( member(Enc, [k3, belnap]),
             member(Body-MaxN, [p-4, implies(p, q)-2]),
             between(0, MaxN, N),
             count_quant(N, Q) ),
           ( all_rows(N, Body, KV, RowsList),
             emit(Out, exhaustive, Enc, Q, Body, N, RowsList) )),
    forall(( member(Body-MaxN, [p-3, and(p, q)-2]),
             between(0, MaxN, N),
             count_quant(N, Q) ),
           ( all_rows(N, Body, BV, RowsList),
             emit(Out, conflicts, belnap, Q, Body, N, RowsList) )),
    forall(count_fixture(Id, Enc, Q, Body, Rows, Want),
           ( length(Rows, N),
             emit_fixture(Out, Id, Enc, Q, Body, N, Rows, Want) )),
    count_deep_bodies(DB),
    deep_sizes(DS),
    count_deep_samples(K),
    forall(( member(Body, DB),
             member(N, DS),
             member(Enc-Vals, [k3-KV, belnap-BV]),
             deep_count_quant(N, Q) ),
           ( boundary_rows(Q, N, Body, Edge),
             skewed_rows(K, N, Body, Vals, Rand),
             append(Edge, Rand, RowsList),
             emit(Out, deep, Enc, Q, Body, N, RowsList) )).

% Inputs on each side of the threshold K: K - 1, K and K + 1 members true
% and the rest false (where those counts fit), and K - 1 true with one
% open member. The body is made true or false member by member through
% its atoms.
boundary_rows(Q, N, Body, RowsList) :-
    (   Q == most -> K is N // 2 + 1 ; arg(1, Q, K) ),
    quant_body_atoms(Body, Atoms),
    K0 is K - 1, K1 is K + 1,
    findall(Rows,
            (   member(C, [K0, K, K1]), C >= 0, C =< N,
                counted_rows(Atoms, N, C, 0, Rows)
            ;   K0 >= 0, K0 + 1 =< N,
                counted_rows(Atoms, N, K0, 1, Rows)
            ),
            RowsList).

% C members true, U unknown, the rest false.
counted_rows(Atoms, N, C, U, Rows) :-
    F is N - C - U,
    length(Ts, C), maplist(const_body_row(Atoms, true), Ts),
    length(Us, U), maplist(const_row(Atoms, unknown), Us),
    length(Fs, F), maplist(const_body_row(Atoms, false), Fs),
    append([Ts, Us, Fs], Rows).

% A row that makes the deep bodies (p, implies(p, q)) take value V.
const_body_row(Atoms, true, Row) :- const_row(Atoms, true, Row).
const_body_row([p], false, [p-false]).
const_body_row([p, q], false, [p-true, q-false]).

% K random inputs, each skewed towards true or false, so most member
% counts land on both sides of the thresholds.
skewed_rows(K, N, Body, Vals, RowsList) :-
    quant_body_atoms(Body, Atoms),
    length(RowsList, K),
    maplist(skewed_assignment(N, Atoms, Vals), RowsList).

skewed_assignment(N, Atoms, Vals, Rows) :-
    random_member(PTrue, [0.95, 0.75, 0.5, 0.25, 0.05]),
    length(Rows, N),
    maplist(skewed_row(Atoms, Vals, PTrue), Rows).

skewed_row(Atoms, Vals, PTrue, Row) :-
    maplist([A, A-V]>>skewed_value(Vals, PTrue, V), Atoms, Row).

% One value in ten is drawn uniformly (so unknown and both appear); the
% rest are true with probability PTrue, else false.
skewed_value(Vals, PTrue, V) :-
    random(R0),
    (   R0 < 0.1
    ->  random_member(V, Vals)
    ;   random(R),
        ( R < PTrue -> V = true ; V = false )
    ).

% count_fixture(Id, Encoding, Quant, Body, Rows, StatedAnswer): the
% counting fixtures of tests/test_wam_circuit_quantifiers.pl.
count_fixture(at_least_two, k3, at_least(2), flies,
              [[flies-true], [flies-unknown], [flies-true]], true).
count_fixture(at_least_two_open, k3, at_least(2), flies,
              [[flies-true], [flies-unknown], [flies-false]], unknown).
count_fixture(at_most_one_broken, k3, at_most(1), flies,
              [[flies-true], [flies-true], [flies-unknown]], false).
count_fixture(most_open, k3, most, flies,
              [[flies-true], [flies-true], [flies-unknown], [flies-false]], unknown).
count_fixture(most_settled, k3, most, flies,
              [[flies-true], [flies-true], [flies-true], [flies-unknown]], true).
count_fixture(most_half, k3, most, flies,
              [[flies-true], [flies-true], [flies-false], [flies-false]], false).
count_fixture(exactly_zero_empty, k3, exactly(0), p, [], true).
count_fixture(most_empty, k3, most, p, [], false).
count_fixture(at_least_one_empty_belnap, belnap, at_least(1), p, [], false).
count_fixture(counting_conflict, belnap, exactly(1), p,
              [[p-both], [p-false]], both).
% dot, on #4530: K past the exact grid, decided at compile time.
count_fixture(at_least_huge_k3, k3, at_least(16777217), p, [[p-true]], false).
count_fixture(at_least_huge_belnap, belnap, at_least(16777217), p, [[p-both]], false).
count_fixture(at_most_huge_belnap, belnap, at_most(16777217), p, [[p-both]], true).
