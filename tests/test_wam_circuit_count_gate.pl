:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for wam_circuit_count_gate: canonical policies, the exact threshold
% generator against direct binomial sums and stated values, parity with
% PyroLogi soft verdicts dumped on synthetic counts, and the circuit on the
% exact (CPU) evaluator.
%
% Usage (from repo root):
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_count_gate.pl

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(random)).
:- use_module('../src/unifyweaver/targets/wam_circuit_count_gate').
:- use_module('../src/unifyweaver/targets/wam_circuit_gates').
:- use_module('../src/unifyweaver/targets/wam_circuit_quantifiers', [belnap_code/3]).
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').

:- dynamic fixture_file/1.
:- prolog_load_context(directory, Dir),
   atom_concat(Dir, '/fixtures/soft_verdict_thresholds.pl', File),
   assertz(fixture_file(File)).

% Policies used below: the default, an exact tie, a one-sided cut, strong
% and lopsided priors, a low mass.
options([]).
options([low(1/4), high(1/4), mass(3/4)]).
options([low(1/2), high(1/2), mass(1/2)]).
options([prior(2, 5)]).
options([prior(40, 1), low(1/10)]).
options([prior(1, 40), low(9/10), high(9/10)]).
options([low(1/5), high(3/5), mass(9/10), prior(3, 2)]).

verdict_of(K, Kmin, _, likely)   :- K >= Kmin, !.
verdict_of(K, _, Kmax, unlikely) :- K =< Kmax, !.
verdict_of(_, _, _, unknown).

% ---------------------------------------------------------------------------
% Policies
% ---------------------------------------------------------------------------

:- begin_tests(count_policy).

test(defaults) :-
    count_policy([], P),
    assertion(P == count_policy(1/4, 3/4, 19/20, prior(1, 1))),
    count_policy_key(P, Key),
    assertion(Key == l1_4_h3_4_m19_20_p1_1).

% One key per policy: equal fractions agree, option order doesn't matter
test(canonical) :-
    count_policy([mass(38/40), low(25/100), high(6/8)], P1),
    count_policy([prior(1, 1)], P2),
    X is 1 rdiv 4,
    count_policy([low(X)], P3),
    assertion(P1 == P2), assertion(P3 == P2).

% Every part of the policy, the prior included, is in the key
test(keys_distinct) :-
    findall(Key, ( options(O), count_policy(O, P), count_policy_key(P, Key) ), Keys),
    length(Keys, 7),
    assertion(is_set(Keys)).

test(float_refused, [throws(error(type_error(exact_fraction, 0.95), _))]) :-
    count_policy([mass(0.95)], _).
test(unknown_option, [throws(error(domain_error(count_policy_option, cap(3)), _))]) :-
    count_policy([cap(3)], _).
test(duplicate_option, [throws(error(domain_error(options_without_duplicates, _), _))]) :-
    count_policy([low(1/4), low(1/3)], _).
test(low_above_high, [throws(error(domain_error(_, _), _))]) :-
    count_policy([low(4/5)], _).
test(low_zero, [throws(error(domain_error(_, _), _))]) :-
    count_policy([low(0/5)], _).
test(high_one, [throws(error(domain_error(_, _), _))]) :-
    count_policy([high(3/3)], _).
test(mass_below_half, [throws(error(domain_error(_, _), _))]) :-
    count_policy([mass(49/100)], _).
test(mass_one, [throws(error(domain_error(_, _), _))]) :-
    count_policy([mass(1/1)], _).
test(prior_not_positive, [throws(error(type_error(_, 0), _))]) :-
    count_policy([prior(0, 1)], _).
test(non_canonical_policy_refused, [throws(error(type_error(canonical_count_policy, _), _))]) :-
    count_policy_key(count_policy(2/8, 3/4, 19/20, prior(1, 1)), _).

:- end_tests(count_policy).

% ---------------------------------------------------------------------------
% Generator
% ---------------------------------------------------------------------------

:- begin_tests(count_thresholds).

% The values in the proposal, section 3.2
test(stated_table) :-
    cir_count_table([], count_table(_, Cap, Kmins, Kmaxs)),
    assertion(Cap == 2000),
    length(Kmins, L1), length(Kmaxs, L2),
    assertion(L1-L2 == 2001-2001),
    forall(between(0, 9, N),
           ( nth0(N, Kmins, A), nth0(N, Kmaxs, B),
             S is N + 1, assertion(A-B == S-(-1)) )),
    forall(member(N-Lo-Hi, [10-10-0, 20-19-1, 100-83-17, 1000-773-227, 2000-1532-468]),
           ( nth0(N, Kmins, A), nth0(N, Kmaxs, B), assertion(A-B == Lo-Hi) )).

% Every (K, N) up to 40 under every policy, against one binomial sum each
test(exhaustive_against_reference) :-
    forall(options(O),
           ( count_policy(O, P),
             count_thresholds(P, 40, Kmins, Kmaxs),
             forall(( nth0(N, Kmins, Kmin), nth0(N, Kmaxs, Kmax), between(0, N, K) ),
                    ( verdict_of(K, Kmin, Kmax, Got),
                      count_verdict_ref(P, hits(K, N), Ref),
                      ( Got == Ref -> true
                      ; assertion(Got-O-K-N == Ref-O-K-N) ) )) )).

% At large N, on both sides of each threshold
test(threshold_neighbours_against_reference) :-
    forall(( options(O), member(N, [333, 1024, 1999, 2000]) ),
           ( count_policy(O, P),
             count_thresholds(P, N, Kmins, Kmaxs),
             last(Kmins, Kmin), last(Kmaxs, Kmax),
             forall(( member(C, [Kmin, Kmax]), member(D, [-1, 0, 1]),
                      K is C + D, between(0, N, K) ),
                    ( verdict_of(K, Kmin, Kmax, Got),
                      count_verdict_ref(P, hits(K, N), Ref),
                      assertion(Got-O-K-N == Ref-O-K-N) )) )).

% The strict "> Mass" at exact ties (proposal 3.2): Pr(p >= 1/4) = 3/4 with
% no data, and Pr(p >= 1/2) = Pr(p < 1/2) = 1/2
test(exact_tie_is_unknown) :-
    count_policy([low(1/4), high(1/4), mass(3/4)], P1),
    count_thresholds(P1, 0, A1, B1),
    assertion(A1-B1 == [1]-[-1]),
    count_verdict_ref(P1, hits(0, 0), V1), assertion(V1 == unknown),
    % one hair less mass and it is likely
    count_policy([low(1/4), high(1/4), mass(749999999/1000000000)], P2),
    count_thresholds(P2, 0, A2, _), assertion(A2 == [0]),
    count_policy([low(1/2), high(1/2), mass(1/2)], P3),
    count_thresholds(P3, 2, A3, B3),
    assertion(A3-B3 == [1, 1, 2]-[-1, 0, 0]),
    % the same strictness on the unlikely side: Pr(p < 3/4) = 3/4
    count_policy([low(3/4), high(3/4), mass(3/4)], P4),
    count_thresholds(P4, 0, A4, B4),
    assertion(A4-B4 == [1]-[-1]).

% A strong prior alone can decide, so N = 0 is not always unknown
test(prior_decides_without_data) :-
    count_policy([prior(40, 1), low(1/10)], P1),
    count_thresholds(P1, 1, A1, _), assertion(A1 = [0|_]),
    count_policy([prior(1, 40), low(9/10), high(9/10)], P2),
    count_thresholds(P2, 1, _, B2), assertion(B2 = [0, 1]).

test(cap_limit, [throws(error(domain_error(count_table_cap_at_most(2000), 2001), _))]) :-
    cir_count_table([], 2001, _).

:- end_tests(count_thresholds).

% ---------------------------------------------------------------------------
% The loading boundary: only what the generator builds gets in
% ---------------------------------------------------------------------------

load(Tables, S) :-
    cir_count_verdict_decls(Tables, Decls),
    cir_init_state(Decls, S0),
    cir_load_count_tables(Tables, S0, S).

% The default table to N = 12 with Kmin(12) one lower: in the grid, still
% monotone and disjoint, and wrong
forged(count_table(P, C, Kmins1, Kmaxs)) :-
    cir_count_table([], 12, count_table(P, C, Kmins, Kmaxs)),
    append(Init, [Last], Kmins),
    Last1 is Last - 1,
    append(Init, [Last1], Kmins1).

:- begin_tests(count_table_loading).

test(built_table_loads) :-
    cir_count_table([], 12, T),
    T = count_table(_, _, Kmins, Kmaxs),
    load([T, T], S),
    cir_count_table_names(T, A, B),
    cir_get_table(S, A, GotA), cir_get_table(S, B, GotB),
    assertion(GotA-GotB == Kmins-Kmaxs).

test(forged_threshold, [throws(error(domain_error(generated_count_thresholds, _-12), _))]) :-
    forged(T),
    load([T], _).

test(forged_threshold_in_runner,
     [throws(error(domain_error(generated_count_thresholds, _-12), _))]) :-
    forged(T),
    cir_run_count_verdict(T, hits(11, 12), _).

test(conflicting_same_key, [throws(error(domain_error(generated_count_thresholds, _-12), _))]) :-
    cir_count_table([], 12, Good),
    forged(Bad),
    load([Good, Bad], _).

% The payload of another policy under this policy's name
test(swapped_policy, [throws(error(domain_error(generated_count_thresholds, _-12), _))]) :-
    cir_count_table([], 12, count_table(P, C, _, _)),
    cir_count_table([prior(9, 1)], 12, count_table(_, _, A, B)),
    load([count_table(P, C, A, B)], _).

test(cap_beyond_limit, [throws(error(domain_error(count_table_cap_at_most(2000), 2001), _))]) :-
    count_policy([], P),
    count_thresholds(P, 2001, A, B),
    load([count_table(P, 2001, A, B)], _).

test(lowering_checks_cap,
     [throws(error(domain_error(count_table_cap_at_most(2000), 16777216), _))]) :-
    count_policy([], P),
    cir_lower_count_verdict(count_table(P, 16777216, [], []), counts(k, n),
                            verdict(f, a, b, o), _).

:- end_tests(count_table_loading).

% ---------------------------------------------------------------------------
% Parity with PyroLogi's soft_verdict/3 (verdicts only, no code)
% ---------------------------------------------------------------------------

:- begin_tests(soft_verdict_parity).

test(dumped_thresholds) :-
    fixture_file(File),
    setup_call_cleanup(open(File, read, In, [encoding(utf8)]),
                       read_all(In, Terms), close(In)),
    findall(Id-O, member(soft_policy(Id, O), Terms), Policies),
    assertion(Policies = [default-[], _, _, _]),
    forall(member(Id-O, Policies),
           ( findall(N-A-B, member(soft_row(Id, N, A, B), Terms), Rows),
             length(Rows, Len), Cap is Len - 1,
             ( Id == default -> assertion(Cap == 2000) ; assertion(Cap >= 300) ),
             count_policy(O, P),
             count_thresholds(P, Cap, Kmins, Kmaxs),
             findall(N-A-B, ( nth0(N, Kmins, A), nth0(N, Kmaxs, B) ), Ours),
             ( Ours == Rows -> true
             ; subtract(Ours, Rows, Diff), assertion(Id-Diff == Id-[]) ) )).

:- end_tests(soft_verdict_parity).

read_all(In, Terms) :-
    read_term(In, T, []),
    (   T == end_of_file -> Terms = []
    ;   Terms = [T|Ts], read_all(In, Ts)
    ).

% ---------------------------------------------------------------------------
% The circuit
% ---------------------------------------------------------------------------

want(Table, Counts, Want) :-
    Table = count_table(Policy, Cap, _, _),
    count_status_ref(Cap, Counts, Status),
    (   Status == ok -> count_verdict_ref(Policy, Counts, Want) ; Want = Status ).

:- begin_tests(count_verdict_circuit).

% Every K and N from below 0 to above the cap, malformed counts included
test(exhaustive_small_cap) :-
    forall(member(O, [[], [low(1/2), high(1/2), mass(1/2)]]),
           ( cir_count_table(O, 11, T),
             forall(( between(-2, 13, K), between(-2, 13, N) ),
                    ( cir_run_count_verdict(T, hits(K, N), Got),
                      want(T, hits(K, N), Want),
                      assertion(Got-K-N == Want-K-N) )) )).

test(cap_boundary) :-
    cir_count_table([], T),
    forall(member(C-Want, [ hits(1532, 2000)-likely, hits(1531, 2000)-unknown,
                            hits(468, 2000)-unlikely, hits(469, 2000)-unknown,
                            hits(2000, 2000)-likely, hits(0, 2000)-unlikely,
                            hits(2000, 2001)-incomplete, hits(0, 2001)-incomplete,
                            hits(2002, 2001)-bad, hits(-1, 2001)-bad ]),
           ( cir_run_count_verdict(T, C, Got), assertion(C-Got == C-Want) )).

% Counts that don't fit an exact wire keep their status
test(unrepresentable_counts) :-
    cir_count_table([], 5, T),
    forall(member(C-Want, [ hits(16777216, 16777216)-incomplete,
                            hits(3, 16777217)-incomplete,
                            hits(100000000, 100000001)-incomplete,
                            hits(100000001, 100000000)-bad,
                            hits(-16777217, 3)-bad, hits(-100000000, 16777217)-bad,
                            hits(1.0, 3)-bad, hits(1, 3.5)-bad, hits(a, 3)-bad ]),
           ( cir_run_count_verdict(T, C, Got), assertion(C-Got == C-Want),
             want(T, C, Ref), assertion(C-Ref == C-Want) )).

% The reads are at 0 whenever the counts are invalid, so a hostile N can
% neither latch incomplete nor pick up another row's verdict
test(bad_never_latches_incomplete) :-
    cir_count_table([prior(40, 1), low(1/10)], 5, T),      % row 0 says likely
    forall(member(C, [hits(3, -1), hits(9, 8), hits(-1, 100), hits(100, 6)]),
           ( cir_run_count_verdict(T, C, Got), assertion(C-Got == C-bad) )).

% An absorbed fail is not turned into incomplete (A4)
test(fail_absorbs) :-
    cir_count_table([], 5, T),
    cir_count_verdict_decls([T], Decls),
    cir_init_state(Decls, S0),
    cir_load_count_tables([T], S0, S1),
    foldl([W-V, Si, So]>>cir_set_wire(Si, W, V, So), [cg_k-1, cg_n-6, fail-1], S1, S2),
    cir_lower_count_verdict(T, counts(cg_k, cg_n),
                            verdict(cg_for, cg_against, cg_bad, cg_over), Ops),
    cir_eval(Decls, Ops, S2, S),
    cir_get_status(S, St), cir_get_wire(S, incomplete, Inc), cir_get_wire(S, cg_over, Over),
    assertion(St-Inc-Over == fail-0-1).

% Only today's primitives, and exactly two table reads per claim
test(primitives) :-
    cir_count_table([], 5, T),
    cir_count_verdict_decls([T], Decls),
    cir_lower_count_verdict(T, counts(cg_k, cg_n),
                            verdict(cg_for, cg_against, cg_bad, cg_over), Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    findall(N, ( member(Op, Compiled), functor(Op, N, _) ), Ns),
    sort(Ns, Kinds),
    assertion(subset(Kinds, [affine, boolean, index_read, reglu])),
    aggregate_all(count, member(index_read, Ns), Reads),
    assertion(Reads == 2).

% Two policies in one circuit: 9 of 10 is unknown by default and likely
% under a prior of its own. Same counts, separate tables.
test(two_policies_one_circuit) :-
    cir_count_table([], 20, T1),
    cir_count_table([prior(9, 1)], 20, T2),
    cir_count_table_decls([T1, T2, T1], STs),
    length(STs, 4),
    findall(state_wire(W, G),
            ( member(W, [k, n]), G = grid(-16777216, 16777216)
            ; member(W, [fail, incomplete, f1, a1, b1, o1, f2, a2, b2, o2]), G = grid(0, 1) ),
            Ws),
    Decls = decls(STs, Ws),
    cir_init_state(Decls, S0),
    cir_load_count_tables([T1, T2], S0, S1),
    cir_set_wire(S1, k, 9, S2), cir_set_wire(S2, n, 10, S3),
    cir_lower_count_verdict(T1, counts(k, n), verdict(f1, a1, b1, o1), Ops1),
    cir_lower_count_verdict(T2, counts(k, n), verdict(f2, a2, b2, o2), Ops2),
    append(Ops1, Ops2, Ops),
    cir_eval(Decls, Ops, S3, S),
    maplist(cir_get_wire(S), [f1, a1, f2, a2], Bits),
    assertion(Bits == [0, 0, 1, 0]).

test(output_aliases_input, [throws(error(domain_error(_, n), _))]) :-
    cir_count_table([], 1, T),
    cir_lower_count_verdict(T, counts(k, n), verdict(f, a, b, n), _).
test(output_is_status_wire, [throws(error(domain_error(_, incomplete), _))]) :-
    cir_count_table([], 1, T),
    cir_lower_count_verdict(T, counts(k, n), verdict(f, a, b, incomplete), _).
test(outputs_distinct, [throws(error(domain_error(_, _), _))]) :-
    cir_count_table([], 1, T),
    cir_lower_count_verdict(T, counts(k, n), verdict(f, f, b, o), _).
test(reserved_prefix, [throws(error(domain_error(_, cirk_1), _))]) :-
    cir_count_table([], 1, T),
    cir_lower_count_verdict(T, counts(cirk_1, n), verdict(f, a, b, o), _).

:- end_tests(count_verdict_circuit).

% ---------------------------------------------------------------------------
% Into the staged gate and the keep mask
% ---------------------------------------------------------------------------

soft_truth(likely, true).
soft_truth(unlikely, false).
soft_truth(unknown, unknown).
soft_truth(bad, unknown).
soft_truth(incomplete, unknown).

:- begin_tests(count_keep_mask).

% Hard evidence still overrides the table; bad and over-cap candidates are
% kept and flagged, never pruned
test(stated_example) :-
    cir_count_table([], T),
    Rows = [ row(unknown, hits(95, 100), 5),    % likely: shown
             row(unknown, hits(3, 100), 7),     % unlikely: pruned
             row(true, hits(3, 100), 3),        % hard for beats unlikely
             row(false, hits(95, 100), 6),      % hard against beats likely
             row(both, hits(3, 100), 2),        % hard conflict: kept
             row(unknown, hits(9, 9), 9),       % too few trials: kept
             row(unknown, hits(5, 4), 4),       % malformed: kept, flagged
             row(unknown, hits(0, 5000), 1) ],  % above the cap: kept, flagged
    cir_run_count_keep_mask(T, Rows, R),
    assertion(R == mask(incomplete, counts(6, 2, 1),
                        [1, 0, 1, 0, 1, 1, 1, 1], [5, 0, 3, 0, 2, 9, 4, 1],
                        [0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1])).

test(empty) :-
    cir_count_table([], 3, T),
    cir_run_count_keep_mask(T, [], R),
    assertion(R == mask(ok, counts(0, 0, 0), [], [], [], [])).

test(random_against_references) :-
    set_random(seed(4569)),
    cir_count_table([low(1/5), high(3/5), mass(9/10), prior(3, 2)], 30, T),
    forall(member(M, [1, 2, 7, 33]),
           ( length(Rows, M),
             maplist([row(H, hits(K, N), X)]>>
                         ( random_member(H, [true, false, unknown, unknown, unknown, both]),
                           random_between(-1, 33, N), random_between(-1, 33, K),
                           random_between(-9, 9, X) ), Rows),
             cir_run_count_keep_mask(T, Rows, mask(St, counts(Kept, Shown, _), Ks, Gs, Bs, Os)),
             maplist({T}/[row(H, C, _), Act, W]>>
                         ( want(T, C, W), soft_truth(W, S), gate_ref(H, S, gate(Act, _)) ),
                     Rows, Acts, Wants),
             maplist([A, K]>>( A == prune -> K = 0 ; K = 1 ), Acts, WKs),
             maplist([row(_, _, X), K, G]>>( G is K * X ), Rows, WKs, WGs),
             maplist([W, B]>>( W == bad -> B = 1 ; B = 0 ), Wants, WBs),
             maplist([W, O]>>( W == incomplete -> O = 1 ; O = 0 ), Wants, WOs),
             sum_list(WKs, WKept),
             aggregate_all(count, member(show, Acts), WShown),
             ( memberchk(1, WOs) -> WSt = incomplete ; WSt = ok ),
             assertion(St-Kept-Shown == WSt-WKept-WShown),
             assertion(Ks == WKs), assertion(Gs == WGs),
             assertion(Bs == WBs), assertion(Os == WOs) )).

:- end_tests(count_keep_mask).
