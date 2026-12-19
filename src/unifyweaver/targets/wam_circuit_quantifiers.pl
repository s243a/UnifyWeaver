:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR: three-valued quantifiers as min/max trees (proposal A7).
%
% Lowers a domain-restricted universal or existential quantifier over a
% bounded table of N members into Circuit IR, in two encodings:
%
%   K3 (strong Kleene), one wire per statement. A7 writes false, unknown
%   and true as 0, 1/2 and 1. The exact evaluator only takes integers
%   (A4/A13), so this module scales by 2: false = 0, unknown = 1,
%   true = 2. Then and = min, or = max, not = 2 - x, forall = min tree,
%   exists = max tree.
%
%   Belnap (two channels), one wire for evidence *for* and one for
%   evidence *against*, each 0 or 1: true = (1,0), false = (0,1),
%   unknown = (0,0), both = (1,1). and = (min of fors, max of againsts),
%   or is the dual, not swaps the channels, forall = (min tree over fors,
%   max tree over againsts), exists is the dual.
%
% min and max are affine + ReLU, exact on integers:
%   max(a,b) = a + relu(b - a),   min(a,b) = a - relu(a - b),
% with relu(d) written as reglu(Out, d, 1).
%
% Each reduction is a balanced tree: N - 1 min (or max) nodes, ceil(log2 N)
% layers deep. An empty domain gives the identity: forall = true,
% exists = false.
%
% The body of a quantifier is a formula over per-member atoms:
%   Body ::= Atom | not(Body) | and(Body, Body) | or(Body, Body)
%          | implies(Body, Body)
% Each Atom names a table holding that atom's value for every member, so
% the circuit evaluates the body once per member and then reduces.
%
% The reference folds (k3_ref_quant/4, belnap_ref_quant/4) state the
% intended semantics independently of the circuit, for parity tests.

:- module(wam_circuit_quantifiers, [
    k3_code/2,                  % ?Truth, ?Code   (false 0, unknown 1, true 2)
    belnap_code/3,              % ?Truth, ?For, ?Against
    k3_to_belnap/2,             % +K3Truth, -BelnapTruth
    cir_lower_min2/4,           % +Out, +A, +B, -Ops
    cir_lower_max2/4,           % +Out, +A, +B, -Ops
    cir_lower_reduce/5,         % +min|max, +Identity, +InWires, +Out, -Ops
    cir_reduce_depth/2,         % +N, -Depth  (ceil(log2 N); 0 for N =< 1)
    cir_quant_decls/4,          % +k3|belnap, +Atoms, +N, -Decls
    cir_lower_k3_quant/5,       % +forall|exists, +Body, +N, +Out, -Ops
    cir_lower_belnap_quant/6,   % +forall|exists, +Body, +N, +OutF, +OutA, -Ops
    cir_run_k3_quant/4,         % +Quant, +Body, +Rows, -Truth
    cir_run_belnap_quant/4,     % +Quant, +Body, +Rows, -Truth
    quant_body_atoms/2,         % +Body, -Atoms (sorted, unique)
    k3_ref_quant/4,             % +Quant, +Body, +Rows, -Truth
    belnap_ref_quant/4          % +Quant, +Body, +Rows, -Truth
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(wam_circuit_ir).

% ---------------------------------------------------------------------------
% Encodings
% ---------------------------------------------------------------------------

k3_code(false,   0).
k3_code(unknown, 1).
k3_code(true,    2).

k3_top(2).

belnap_code(true,    1, 0).
belnap_code(false,   0, 1).
belnap_code(unknown, 0, 0).
belnap_code(both,    1, 1).

%% k3_to_belnap(+K3, -Belnap): a K3 value read as Belnap evidence.
k3_to_belnap(true,    true).
k3_to_belnap(false,   false).
k3_to_belnap(unknown, unknown).

% ---------------------------------------------------------------------------
% min / max as affine + ReLU
% ---------------------------------------------------------------------------

% Scratch wires come from a fresh gensym namespace under the reserved
% prefix cirq_, never from the caller's names, so a scratch wire can't
% overwrite an input before it is read. Caller-supplied inputs and outputs
% may not use that prefix, so later circuit blocks can't claim a scratch
% name either.
cir_lower_min2(Out, A, B, Ops) :-
    check_inputs([Out, A, B]),
    min2(Out, A, B, Ops).

cir_lower_max2(Out, A, B, Ops) :-
    check_inputs([Out, A, B]),
    max2(Out, A, B, Ops).

min2(Out, A, B, [
        affine(D, 0, [1 * A, -1 * B]),
        reglu(R, D, 1),
        affine(Out, 0, [1 * A, -1 * R])
    ]) :-
    scratch(D),
    scratch(R).

max2(Out, A, B, [
        affine(D, 0, [1 * B, -1 * A]),
        reglu(R, D, 1),
        affine(Out, 0, [1 * A, 1 * R])
    ]) :-
    scratch(D),
    scratch(R).

scratch(W) :- gensym(cirq_, W).

check_inputs(Ws) :-
    (   member(W, Ws), atom(W), sub_atom(W, 0, _, _, cirq_)
    ->  domain_error(wire_name_without_reserved_prefix_cirq_, W)
    ;   true
    ).

%% cir_lower_reduce(+Kind, +Identity, +InWires, +Out, -Ops) is det.
%  Balanced pairwise min/max tree over InWires. Adjacent wires are paired
%  at each layer; an odd wire out is carried up unchanged. With no inputs,
%  Out is the constant Identity.
cir_lower_reduce(Kind, Identity, Ins, Out, Ops) :-
    must_be(oneof([min, max]), Kind),
    check_inputs([Out | Ins]),
    reduce(Kind, Identity, Ins, Out, Ops).

reduce(_, Identity, [], Out, [affine(Out, Identity, [])]) :- !.
reduce(Kind, _Identity, Ins, Out, Ops) :-
    scratch(Pref),
    reduce_layers(Kind, Pref, 0, Ins, Root, Ops0),
    append(Ops0, [affine(Out, 0, [1 * Root])], Ops).

reduce_layers(_, _, _, [W], W, []) :- !.
reduce_layers(Kind, Pref, L, Ws, Root, Ops) :-
    reduce_pairs(Kind, Pref, L, 0, Ws, Next, LayerOps),
    L1 is L + 1,
    reduce_layers(Kind, Pref, L1, Next, Root, RestOps),
    append(LayerOps, RestOps, Ops).

reduce_pairs(_, _, _, _, [], [], []) :- !.
reduce_pairs(_, _, _, _, [W], [W], []) :- !.
reduce_pairs(Kind, Pref, L, J, [A, B | Ws], [N | Ns], Ops) :-
    atomic_list_concat([Pref, '_l', L, '_', J], N),
    (   Kind == min
    ->  min2(N, A, B, PairOps)
    ;   max2(N, A, B, PairOps)
    ),
    J1 is J + 1,
    reduce_pairs(Kind, Pref, L, J1, Ws, Ns, RestOps),
    append(PairOps, RestOps, Ops).

%% cir_reduce_depth(+N, -Depth): layers of a balanced tree over N inputs.
cir_reduce_depth(N, 0) :- N =< 1, !.
cir_reduce_depth(N, D) :-
    N1 is (N + 1) // 2,
    cir_reduce_depth(N1, D0),
    D is D0 + 1.

% ---------------------------------------------------------------------------
% Bodies
% ---------------------------------------------------------------------------

% The body must be ground and acyclic before it is walked: a variable
% would unify with not(_) and recurse without end, and so would a cyclic
% term such as B = not(B).
quant_body_atoms(Body, Atoms) :-
    (   acyclic_term(Body)
    ->  true
    ;   domain_error(acyclic_quantifier_body, cyclic)
    ),
    must_be(ground, Body),
    body_atoms(Body, As),
    sort(As, Atoms).

body_atoms(not(B), As) :- !, body_atoms(B, As).
body_atoms(and(A, B), As) :- !, body_atoms(A, X), body_atoms(B, Y), append(X, Y, As).
body_atoms(or(A, B), As) :- !, body_atoms(A, X), body_atoms(B, Y), append(X, Y, As).
body_atoms(implies(A, B), As) :- !, body_atoms(A, X), body_atoms(B, Y), append(X, Y, As).
body_atoms(Atom, [Atom]) :-
    must_be(atom, Atom).

k3_table(Atom, T) :- atom_concat(k3_, Atom, T).
belnap_for_table(Atom, T) :- atom_concat(bf_, Atom, T).
belnap_against_table(Atom, T) :- atom_concat(ba_, Atom, T).

% K3 body for member I. Names are Pref_<counter>; C0/C thread the counter.
k3_body(not(B), Pref, I, C0, C, W, Ops) :- !,
    k3_body(B, Pref, I, C0, C1, X, Ops0),
    fresh(Pref, C1, C, W),
    append(Ops0, [affine(W, 2, [-1 * X])], Ops).
k3_body(and(A, B), Pref, I, C0, C, W, Ops) :- !,
    k3_bin(min, A, B, Pref, I, C0, C, W, Ops).
k3_body(or(A, B), Pref, I, C0, C, W, Ops) :- !,
    k3_bin(max, A, B, Pref, I, C0, C, W, Ops).
k3_body(implies(A, B), Pref, I, C0, C, W, Ops) :- !,
    k3_body(or(not(A), B), Pref, I, C0, C, W, Ops).
k3_body(Atom, Pref, I, C0, C, W, [index_read(W, T, I)]) :-
    k3_table(Atom, T),
    fresh(Pref, C0, C, W).

k3_bin(Kind, A, B, Pref, I, C0, C, W, Ops) :-
    k3_body(A, Pref, I, C0, C1, X, OpsA),
    k3_body(B, Pref, I, C1, C2, Y, OpsB),
    fresh(Pref, C2, C, W),
    (   Kind == min -> min2(W, X, Y, M) ; max2(W, X, Y, M) ),
    append([OpsA, OpsB, M], Ops).

% Belnap body: a pair of wires F-A.
bel_body(not(B), Pref, I, C0, C, A-F, Ops) :- !,
    bel_body(B, Pref, I, C0, C, F-A, Ops).
bel_body(and(X, Y), Pref, I, C0, C, W, Ops) :- !,
    bel_bin(min, max, X, Y, Pref, I, C0, C, W, Ops).
bel_body(or(X, Y), Pref, I, C0, C, W, Ops) :- !,
    bel_bin(max, min, X, Y, Pref, I, C0, C, W, Ops).
bel_body(implies(X, Y), Pref, I, C0, C, W, Ops) :- !,
    bel_body(or(not(X), Y), Pref, I, C0, C, W, Ops).
bel_body(Atom, Pref, I, C0, C, F-A,
         [index_read(F, TF, I), index_read(A, TA, I)]) :-
    belnap_for_table(Atom, TF),
    belnap_against_table(Atom, TA),
    fresh(Pref, C0, C1, F),
    fresh(Pref, C1, C, A).

bel_bin(KF, KA, X, Y, Pref, I, C0, C, F-A, Ops) :-
    bel_body(X, Pref, I, C0, C1, XF-XA, OpsX),
    bel_body(Y, Pref, I, C1, C2, YF-YA, OpsY),
    fresh(Pref, C2, C3, F),
    fresh(Pref, C3, C, A),
    lower2(KF, F, XF, YF, OF),
    lower2(KA, A, XA, YA, OA),
    append([OpsX, OpsY, OF, OA], Ops).

lower2(min, O, X, Y, Ops) :- min2(O, X, Y, Ops).
lower2(max, O, X, Y, Ops) :- max2(O, X, Y, Ops).

fresh(Pref, C0, C, W) :-
    atomic_list_concat([Pref, '_w', C0], W),
    C is C0 + 1.

% ---------------------------------------------------------------------------
% Quantifiers
% ---------------------------------------------------------------------------

%% cir_quant_decls(+Encoding, +Atoms, +N, -Decls) is det.
%  One table per atom (two in Belnap), plus the status wires index_read
%  needs and the output wires q_out (K3) or q_for / q_against (Belnap).
cir_quant_decls(k3, Atoms, N, decls(Tables, Wires)) :-
    findall(state_table(T, size(N), grid(0, 2)),
            ( member(A, Atoms), k3_table(A, T) ), Tables),
    Wires = [ state_wire(fail, grid(0, 1)),
              state_wire(incomplete, grid(0, 1)),
              state_wire(q_out, grid(0, 2)) ].
cir_quant_decls(belnap, Atoms, N, decls(Tables, Wires)) :-
    findall(Tab,
            ( member(A, Atoms),
              ( belnap_for_table(A, T) ; belnap_against_table(A, T) ),
              Tab = state_table(T, size(N), grid(0, 1)) ),
            Tables),
    Wires = [ state_wire(fail, grid(0, 1)),
              state_wire(incomplete, grid(0, 1)),
              state_wire(q_for, grid(0, 1)),
              state_wire(q_against, grid(0, 1)) ].

%% cir_lower_k3_quant(+Quant, +Body, +N, +Out, -Ops) is det.
cir_lower_k3_quant(Quant, Body, N, Out, Ops) :-
    must_be(oneof([forall, exists]), Quant),
    must_be(atom, Out),
    check_inputs([Out]),
    must_be(nonneg, N),
    % Validate the body before the member loop, so an empty domain gives
    % the identity only for a well-formed body.
    quant_body_atoms(Body, _),
    Max is N - 1,
    findall(W-BOps,
            ( between(0, Max, I),
              scratch(Pref),
              k3_body(Body, Pref, I, 0, _, W, BOps) ),
            Pairs),
    pairs_keys_values(Pairs, Ws, BodyOps),
    k3_top(Top),
    (   Quant == forall
    ->  reduce(min, Top, Ws, Out, ROps)
    ;   reduce(max, 0, Ws, Out, ROps)
    ),
    append(BodyOps, Flat),
    append(Flat, ROps, Ops).

%% cir_lower_belnap_quant(+Quant, +Body, +N, +OutF, +OutA, -Ops) is det.
cir_lower_belnap_quant(Quant, Body, N, OutF, OutA, Ops) :-
    must_be(oneof([forall, exists]), Quant),
    must_be(atom, OutF),
    must_be(atom, OutA),
    check_inputs([OutF, OutA]),
    % One wire for both channels would let the against write overwrite
    % the for write.
    (   OutF == OutA
    ->  domain_error(distinct_belnap_output_wires, OutF-OutA)
    ;   true
    ),
    must_be(nonneg, N),
    quant_body_atoms(Body, _),
    Max is N - 1,
    findall(F-A-BOps,
            ( between(0, Max, I),
              scratch(Pref),
              bel_body(Body, Pref, I, 0, _, F-A, BOps) ),
            Triples),
    findall(F, member(F-_-_, Triples), Fs),
    findall(A, member(_-A-_, Triples), As),
    findall(B, member(_-_-B, Triples), BodyOps),
    (   Quant == forall
    ->  reduce(min, 1, Fs, OutF, FOps),
        reduce(max, 0, As, OutA, AOps)
    ;   reduce(max, 0, Fs, OutF, FOps),
        reduce(min, 1, As, OutA, AOps)
    ),
    append(BodyOps, Flat),
    append([Flat, FOps, AOps], Ops).

% ---------------------------------------------------------------------------
% Runners
%
% Rows is a list with one entry per domain member; each entry is a list of
% Atom-Truth pairs giving that member's atom values. K3 rows take
% true/false/unknown; Belnap rows also take both.
% ---------------------------------------------------------------------------

cir_run_k3_quant(Quant, Body, Rows, Truth) :-
    quant_body_atoms(Body, Atoms),
    length(Rows, N),
    cir_quant_decls(k3, Atoms, N, Decls),
    cir_init_state(Decls, S0),
    foldl(set_k3_table(Rows), Atoms, S0, S1),
    cir_lower_k3_quant(Quant, Body, N, q_out, Ops),
    cir_eval(Decls, Ops, S1, S),
    check_ok(S),
    cir_get_wire(S, q_out, Code),
    once(k3_code(Truth, Code)).

cir_run_belnap_quant(Quant, Body, Rows, Truth) :-
    quant_body_atoms(Body, Atoms),
    length(Rows, N),
    cir_quant_decls(belnap, Atoms, N, Decls),
    cir_init_state(Decls, S0),
    foldl(set_belnap_tables(Rows), Atoms, S0, S1),
    cir_lower_belnap_quant(Quant, Body, N, q_for, q_against, Ops),
    cir_eval(Decls, Ops, S1, S),
    check_ok(S),
    cir_get_wire(S, q_for, F),
    cir_get_wire(S, q_against, A),
    once(belnap_code(Truth, F, A)).

set_k3_table(Rows, Atom, S0, S) :-
    k3_table(Atom, T),
    maplist(row_value(Atom), Rows, Truths),
    maplist([Tr, C]>>k3_code(Tr, C), Truths, Codes),
    cir_set_table(S0, T, Codes, S).

set_belnap_tables(Rows, Atom, S0, S) :-
    belnap_for_table(Atom, TF),
    belnap_against_table(Atom, TA),
    maplist(row_value(Atom), Rows, Truths),
    maplist([Tr, F, A]>>belnap_code(Tr, F, A), Truths, Fs, As),
    cir_set_table(S0, TF, Fs, S1),
    cir_set_table(S1, TA, As, S).

row_value(Atom, Row, Truth) :-
    (   memberchk(Atom-Truth0, Row)
    ->  Truth = Truth0
    ;   existence_error(row_value, Atom)
    ).

check_ok(S) :-
    cir_get_status(S, Status),
    (   Status == ok
    ->  true
    ;   domain_error(circuit_status_ok, Status)
    ).

% ---------------------------------------------------------------------------
% Reference semantics (no circuit)
% ---------------------------------------------------------------------------

k3_ref_quant(Quant, Body, Rows, Truth) :-
    maplist(k3_ref_body(Body), Rows, Vs),
    (   Quant == forall
    ->  foldl(k3_and, Vs, true, Truth)
    ;   foldl(k3_or, Vs, false, Truth)
    ).

k3_ref_body(not(B), Row, V) :- !, k3_ref_body(B, Row, X), k3_not(X, V).
k3_ref_body(and(A, B), Row, V) :- !,
    k3_ref_body(A, Row, X), k3_ref_body(B, Row, Y), k3_and(X, Y, V).
k3_ref_body(or(A, B), Row, V) :- !,
    k3_ref_body(A, Row, X), k3_ref_body(B, Row, Y), k3_or(X, Y, V).
k3_ref_body(implies(A, B), Row, V) :- !,
    k3_ref_body(or(not(A), B), Row, V).
k3_ref_body(Atom, Row, V) :- row_value(Atom, Row, V).

% Strong Kleene tables, written out rather than computed from the codes.
k3_not(true, false).
k3_not(false, true).
k3_not(unknown, unknown).

k3_and(X, Y, Z) :-
    (   (X == false ; Y == false) -> Z = false
    ;   X == true, Y == true      -> Z = true
    ;   Z = unknown
    ).
k3_or(X, Y, Z) :-
    (   (X == true ; Y == true)   -> Z = true
    ;   X == false, Y == false    -> Z = false
    ;   Z = unknown
    ).

belnap_ref_quant(Quant, Body, Rows, Truth) :-
    maplist(bel_ref_body(Body), Rows, Vs),
    (   Quant == forall
    ->  foldl(bel_and, Vs, true, Truth)
    ;   foldl(bel_or, Vs, false, Truth)
    ).

bel_ref_body(not(B), Row, V) :- !, bel_ref_body(B, Row, X), bel_not(X, V).
bel_ref_body(and(A, B), Row, V) :- !,
    bel_ref_body(A, Row, X), bel_ref_body(B, Row, Y), bel_and(X, Y, V).
bel_ref_body(or(A, B), Row, V) :- !,
    bel_ref_body(A, Row, X), bel_ref_body(B, Row, Y), bel_or(X, Y, V).
bel_ref_body(implies(A, B), Row, V) :- !,
    bel_ref_body(or(not(A), B), Row, V).
bel_ref_body(Atom, Row, V) :- row_value(Atom, Row, V).

% Belnap's logic as a pair of told-true / told-false facts:
% X is told true when it has evidence for, told false when against.
bel_told(true,    yes, no).
bel_told(false,   no,  yes).
bel_told(unknown, no,  no).
bel_told(both,    yes, yes).

bel_not(X, Y) :- bel_told(X, T, F), bel_told(Y, F, T).
bel_and(X, Y, Z) :-
    bel_told(X, XT, XF), bel_told(Y, YT, YF),
    ( XT == yes, YT == yes -> ZT = yes ; ZT = no ),
    ( (XF == yes ; YF == yes) -> ZF = yes ; ZF = no ),
    bel_told(Z, ZT, ZF).
bel_or(X, Y, Z) :-
    bel_told(X, XT, XF), bel_told(Y, YT, YF),
    ( (XT == yes ; YT == yes) -> ZT = yes ; ZT = no ),
    ( XF == yes, YF == yes -> ZF = yes ; ZF = no ),
    bel_told(Z, ZT, ZF).
