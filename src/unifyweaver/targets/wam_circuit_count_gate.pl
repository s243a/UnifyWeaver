:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR: the table gate for calibrated counts (step 1 of
% docs/proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md, section 3).
%
% A claim such as "the right folder is in the top 10" comes with held-out
% counts hits(K, N): K hits in N trials. Under a policy (Low, High, Mass
% and a Beta(A0, B0) prior) the soft verdict is
%   likely    more than Mass posterior probability that p >= High
%   unlikely  more than Mass posterior probability that p <  Low
%   unknown   neither
% For a fixed N the verdict is monotone in K, so it is two integers per N:
%   likely   iff K >= Kmin(N)     (Kmin(N) = N + 1 when no K qualifies)
%   unlikely iff K =< Kmax(N)     (Kmax(N) = -1    when no K qualifies)
% The circuit reads them with two index_reads and decides with two integer
% comparisons. No float, no new primitive.
%
% Exactness. Low, High and Mass are rationals and A0, B0 positive integers,
% so with n = N + A0 + B0 - 1, c = K + A0 - 1 and x = P/Q,
%   Pr(p >= x) = Pr(Binomial(n, x) =< c) = F(n, c) / Q^n,
%   F(n, c) = sum_{j =< c} C(n, j) P^j (Q - P)^(n - j)
% is a ratio of integers and "> Mass" is an integer comparison. These
% strict rational semantics are the oracle: at an exact tie the verdict is
% unknown. A floating-point verdict may round a tie either way. Floats are
% refused in a policy for the same reason: write 19/20, not 0.95.
%
% Generator. F falls as n grows and rises with c, so both thresholds are
% non-decreasing in N and one pointer per threshold sweeps the whole
% table, updating F and its last term T(n, c) exactly:
%   T(n, c+1) = T(n, c) * P * (n - c) / ((Q - P) * (c + 1))
%   T(n+1, c) = T(n, c) * (Q - P) * (n + 1) / (n + 1 - c)
%   F(n, c+1) = F(n, c) + T(n, c+1)
%   F(n+1, c) = Q * F(n, c) - P * T(n, c)
% count_verdict_ref/3 is the oracle without the sweep: one direct binomial
% sum per (K, N).
%
% Policy keys. A table belongs to its full canonical policy (fractions in
% lowest terms, prior included) and its cap, and the circuit's table names
% are built from both. Claims judged under different policies can't share a
% table by accident; claims with the same policy share one.
%
% Validity, checked before any read:
%   bad         malformed counts: not integers, K < 0 or K > N
%   incomplete  valid counts with N above the table's cap; the host may
%               decide those (count_verdict_ref/3)
% Both verdict bits are 0 in either case, and the reads use a safe index
% (Valid * N), so an invalid count can't alias a valid row or trip an
% out-of-range read. The IR has no bad status of its own (its statuses are
% ok, fail and incomplete), so bad is an output wire. A circuit status of ok
% means that evaluation completed, not that every count was valid: the host
% must read the status and the bad flags, and never take a malformed count
% as evidence against. An above-cap count also latches the circuit's sticky
% incomplete wire (A4), unless fail already holds.
%
% Loading. A table term is only data, and a wrong threshold inside the grid
% would give wrong verdicts under a correct name. cir_load_count_tables/3 is
% the trusted boundary: it rebuilds each distinct table from its policy and
% cap and refuses one that differs. State built any other way (a JSON export
% edited by hand, say) is not checked.
%
% Cost. The cap bounds N only. The integers also grow with the prior and
% with the fractions' denominators, so a policy with huge ones is still
% exact but can be slow to build.
%
% The two bits are soft evidence, for the soft inputs of the staged gate in
% wam_circuit_gates: hard evidence still overrides them.
% cir_lower_count_keep_mask/3 does that for a table of candidates. A
% candidate whose counts are bad or above the cap has no soft verdict, so
% without hard evidence it is kept, flagged, never pruned. Incomplete there
% means that some soft verdict was not computed: it is raised for any
% above-cap row, even one that hard evidence decides, and does not
% invalidate hard decisions or the other rows.

:- module(wam_circuit_count_gate, [
    count_policy/2,             % +Options, -Policy
    count_policy_key/2,         % +Policy, -Key
    count_thresholds/4,         % +Policy, +Cap, -Kmins, -Kmaxs
    count_status_ref/3,         % +Cap, +hits(K, N), -ok|bad|incomplete
    count_verdict_ref/3,        % +Policy, +hits(K, N), -Verdict
    cir_count_cap/1,            % -DefaultAndLargestCap (2000)
    cir_count_table/2,          % +Options, -Table        (cap 2000)
    cir_count_table/3,          % +Options, +Cap, -Table
    cir_count_table_names/3,    % +Table, -KminName, -KmaxName
    cir_count_table_decls/2,    % +Tables, -StateTables
    cir_load_count_tables/3,    % +Tables, +State0, -State
    cir_count_encode/2,         % +hits(K, N), -hits(K1, N1)
    cir_lower_count_verdict/4,  % +Table, +counts(K, N), +Out, -Ops
    cir_count_verdict_decls/2,  % +Tables, -Decls
    cir_run_count_verdict/3,    % +Table, +hits(K, N), -Result
    cir_count_mask_decls/3,     % +Table, +M, -Decls
    cir_lower_count_keep_mask/3, % +Table, +M, -Ops
    cir_count_mask_state0/3,    % +Table, +Rows, -State0
    cir_run_count_keep_mask/3   % +Table, +Rows, -Result
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(wam_circuit_ir).
:- use_module(wam_circuit_quantifiers, [belnap_code/3, cir_lower_reduce/5]).
:- use_module(wam_circuit_gates, [cir_keep_mask_decls/2, cir_lower_keep_mask/4]).

% ---------------------------------------------------------------------------
% Policies
% ---------------------------------------------------------------------------

%% count_policy(+Options, -Policy) is det.
%  Options: low(L), high(H), mass(M), prior(A0, B0), each at most once.
%  L, H and M are P/Q with integers P and Q, or SWI rationals.
%  Defaults: 1/4, 3/4, 19/20 and prior(1, 1).
%  Policy = count_policy(L, H, M, prior(A0, B0)), fractions as P/Q in
%  lowest terms.
count_policy(Options, count_policy(Low, High, Mass, prior(A0, B0))) :-
    must_be(list, Options),
    forall(member(O, Options), check_option(O)),
    check_no_duplicates(Options),
    fraction_option(low(L0), 1/4, Options, L0, Low),
    fraction_option(high(H0), 3/4, Options, H0, High),
    fraction_option(mass(M0), 19/20, Options, M0, Mass),
    (   memberchk(prior(A0, B0), Options) -> true ; A0 = 1, B0 = 1 ),
    must_be(positive_integer, A0),
    must_be(positive_integer, B0),
    (   frac_lt(0/1, Low), \+ frac_lt(High, Low), frac_lt(High, 1/1)
    ->  true
    ;   domain_error(thresholds_0_lt_low_le_high_lt_1, Low-High)
    ),
    (   \+ frac_lt(Mass, 1/2), frac_lt(Mass, 1/1)
    ->  true
    ;   domain_error(mass_in_half_open_1_2_to_1, Mass)
    ).

check_option(O) :-
    must_be(nonvar, O),
    (   functor(O, N, A), memberchk(N/A, [low/1, high/1, mass/1, prior/2])
    ->  true
    ;   domain_error(count_policy_option, O)
    ).

check_no_duplicates(Options) :-
    findall(N, ( member(O, Options), functor(O, N, _) ), Ns),
    (   is_set(Ns) -> true
    ;   domain_error(options_without_duplicates, Options)
    ).

fraction_option(Opt, Default, Options, V, Fraction) :-
    (   memberchk(Opt, Options) -> true ; V = Default ),
    fraction(V, Fraction).

fraction(V, _) :- var(V), !, instantiation_error(V).
fraction(P0/Q0, P/Q) :- !,
    must_be(integer, P0),
    must_be(positive_integer, Q0),
    G is gcd(P0, Q0),
    P is P0 // G,
    Q is Q0 // G.
fraction(R, P/Q) :-
    rational(R, P, Q), !.
fraction(V, _) :-
    type_error(exact_fraction, V).

frac_lt(P1/Q1, P2/Q2) :- P1 * Q2 < P2 * Q1.

% Policies are only accepted in the canonical form count_policy/2 builds.
check_policy(Policy) :-
    (   nonvar(Policy),
        Policy = count_policy(L, H, M, prior(A0, B0)),
        count_policy([low(L), high(H), mass(M), prior(A0, B0)], P2),
        P2 == Policy
    ->  true
    ;   type_error(canonical_count_policy, Policy)
    ).

%% count_policy_key(+Policy, -Key) is det.
%  An atom that names every part of the policy, for example
%  l1_4_h3_4_m19_20_p1_1.
count_policy_key(Policy, Key) :-
    check_policy(Policy),
    Policy = count_policy(LP/LQ, HP/HQ, MP/MQ, prior(A0, B0)),
    format(atom(Key), 'l~d_~d_h~d_~d_m~d_~d_p~d_~d',
           [LP, LQ, HP, HQ, MP, MQ, A0, B0]).

% ---------------------------------------------------------------------------
% Generator
% ---------------------------------------------------------------------------

%% count_thresholds(+Policy, +Cap, -Kmins, -Kmaxs) is det.
%  Kmin(N) and Kmax(N) for N = 0 .. Cap, by exact integer arithmetic.
count_thresholds(Policy, Cap, Kmins, Kmaxs) :-
    check_policy(Policy),
    must_be(nonneg, Cap),
    Policy = count_policy(Low, High, Mass, prior(A0, B0)),
    firsts(High, likely(Mass), A0, B0, Cap, Kmins),
    firsts(Low, not_unlikely(Mass), A0, B0, Cap, Firsts),
    maplist([F, K]>>( K is F - 1 ), Firsts, Kmaxs),
    % Low =< High and Mass >= 1/2 with strict tests: never both.
    forall(nth_pair(Kmins, Kmaxs, Kmin, Kmax),
           (   Kmax < Kmin -> true
           ;   domain_error(disjoint_count_thresholds, Kmin-Kmax)
           )).

nth_pair([A|_], [B|_], A, B).
nth_pair([_|As], [_|Bs], A, B) :- nth_pair(As, Bs, A, B).

% firsts(+X, +Test, +A0, +B0, +Cap, -Ks): for each N the smallest K in
% 0 .. N that passes Test, or N + 1. Both tests are monotone in K and, at a
% fixed K, get no easier as N grows, so K only moves up.
firsts(P/Q, Test, A0, B0, Cap, Ks) :-
    R is Q - P,
    N0 is A0 + B0 - 1,
    C0 is A0 - 1,
    binomial_cdf(N0, C0, P, R, F0, T0),
    QN0 is Q ** N0,
    sweep(0, Cap, sweep(P, Q, R, Test, A0, B0), 0, F0, T0, QN0, Ks).

sweep(N, Cap, _, _, _, _, _, []) :- N > Cap, !.
sweep(N, Cap, S, K0, F0, T0, QN, [K|Ks]) :-
    S = sweep(P, Q, R, _, A0, B0),
    Bn is N + A0 + B0 - 1,
    advance(N, Bn, S, K0, F0, T0, QN, K, F, T),
    C is K + A0 - 1,
    F1 is Q * F - P * T,
    T1 is T * R * (Bn + 1) // (Bn + 1 - C),
    QN1 is QN * Q,
    N1 is N + 1,
    sweep(N1, Cap, S, K, F1, T1, QN1, Ks).

advance(N, Bn, S, K0, F0, T0, QN, K, F, T) :-
    S = sweep(P, _, R, Test, A0, _),
    (   ( K0 > N ; passes(Test, F0, QN) )
    ->  K = K0, F = F0, T = T0
    ;   C is K0 + A0 - 1,
        T1 is T0 * P * (Bn - C) // (R * (C + 1)),
        F1 is F0 + T1,
        K1 is K0 + 1,
        advance(N, Bn, S, K1, F1, T1, QN, K, F, T)
    ).

% F / QN is Pr(p >= X).
passes(likely(MP/MQ), F, QN) :- F * MQ > MP * QN.
passes(not_unlikely(MP/MQ), F, QN) :- (QN - F) * MQ =< MP * QN.

% F = sum_{j =< C} C(N, j) P^j R^(N - j) and its last term T, 0 =< C =< N.
binomial_cdf(N, C, P, R, F, T) :-
    T0 is R ** N,
    binomial_cdf(0, C, N, P, R, T0, T0, F, T).

binomial_cdf(C, C, _, _, _, F, T, F, T) :- !.
binomial_cdf(J, C, N, P, R, F0, T0, F, T) :-
    J1 is J + 1,
    T1 is T0 * P * (N - J) // (R * J1),
    F1 is F0 + T1,
    binomial_cdf(J1, C, N, P, R, F1, T1, F, T).

% ---------------------------------------------------------------------------
% Reference semantics (no table, no circuit)
% ---------------------------------------------------------------------------

%% count_status_ref(+Cap, +hits(K, N), -Status) is det.
count_status_ref(Cap, hits(K, N), Status) :-
    (   integer(K), integer(N), 0 =< K, K =< N
    ->  (   N =< Cap -> Status = ok ; Status = incomplete )
    ;   Status = bad
    ).

%% count_verdict_ref(+Policy, +hits(K, N), -Verdict) is det.
%  likely, unlikely or unknown, by one exact binomial sum per threshold.
%  Has no cap, so the host can use it for counts above a table's cap.
count_verdict_ref(Policy, hits(K, N), Verdict) :-
    check_policy(Policy),
    must_be(nonneg, K),
    must_be(nonneg, N),
    (   K =< N -> true ; domain_error(hits_at_most_trials, hits(K, N)) ),
    Policy = count_policy(Low, High, Mass, prior(A0, B0)),
    Bn is N + A0 + B0 - 1,
    C is K + A0 - 1,
    High = HP/HQ, HR is HQ - HP,
    binomial_cdf(Bn, C, HP, HR, FH, _),
    Low = LP/LQ, LR is LQ - LP,
    binomial_cdf(Bn, C, LP, LR, FL, _),
    QH is HQ ** Bn,
    QL is LQ ** Bn,
    (   passes(likely(Mass), FH, QH) -> Verdict = likely
    ;   passes(not_unlikely(Mass), FL, QL) -> Verdict = unknown
    ;   Verdict = unlikely
    ).

% ---------------------------------------------------------------------------
% Circuit tables
% ---------------------------------------------------------------------------

%% cir_count_cap(-Cap): the default cap, and the largest one accepted here.
%  It is the range the table was checked on against soft verdicts.
cir_count_cap(2000).

%% cir_count_table(+Options, -Table) is det.
%% cir_count_table(+Options, +Cap, -Table) is det.
%  Table = count_table(Policy, Cap, Kmins, Kmaxs).
cir_count_table(Options, Table) :-
    cir_count_cap(Cap),
    cir_count_table(Options, Cap, Table).

cir_count_table(Options, Cap, count_table(Policy, Cap, Kmins, Kmaxs)) :-
    check_cap(Cap),
    count_policy(Options, Policy),
    count_thresholds(Policy, Cap, Kmins, Kmaxs).

check_cap(Cap) :-
    must_be(nonneg, Cap),
    cir_count_cap(Max),
    (   Cap =< Max -> true ; domain_error(count_table_cap_at_most(Max), Cap) ).

%% cir_count_table_names(+Table, -KminName, -KmaxName) is det.
%  Every use of a table goes through here, so the cap is checked here too.
cir_count_table_names(count_table(Policy, Cap, _, _), KminName, KmaxName) :-
    check_cap(Cap),
    count_policy_key(Policy, Key),
    format(atom(KminName), 'cgt_kmin_~w_c~d', [Key, Cap]),
    format(atom(KmaxName), 'cgt_kmax_~w_c~d', [Key, Cap]).

%% cir_count_table_decls(+Tables, -StateTables) is det.
%  One pair of state tables per distinct (policy, cap).
cir_count_table_decls(Tables, StateTables) :-
    maplist(table_decls, Tables, Nested),
    append(Nested, All),
    list_to_set(All, StateTables).

table_decls(Table, [ state_table(MinT, size(Size), grid(0, Size)),
                     state_table(MaxT, size(Size), grid(-1, Cap)) ]) :-
    Table = count_table(_, Cap, _, _),
    cir_count_table_names(Table, MinT, MaxT),
    Size is Cap + 1.

%% cir_load_count_tables(+Tables, +State0, -State) is det.
%  Loads each distinct table once, after checking it against the generator.
%  Two different payloads under one name can't both pass.
cir_load_count_tables(Tables, S0, S) :-
    list_to_set(Tables, Distinct),
    maplist(check_table, Distinct),
    foldl(load_table, Distinct, S0, S).

check_table(Table) :-
    (   Table = count_table(Policy, Cap, Kmins, Kmaxs)
    ->  true
    ;   type_error(count_table, Table)
    ),
    check_cap(Cap),
    count_thresholds(Policy, Cap, Kmins1, Kmaxs1),
    (   Kmins == Kmins1, Kmaxs == Kmaxs1
    ->  true
    ;   count_policy_key(Policy, Key),
        domain_error(generated_count_thresholds, Key-Cap)
    ).

load_table(Table, S0, S) :-
    Table = count_table(_, _, Kmins, Kmaxs),
    cir_count_table_names(Table, MinT, MaxT),
    cir_set_table(S0, MinT, Kmins, S1),
    cir_set_table(S1, MaxT, Kmaxs, S).

%% cir_count_encode(+hits(K, N), -hits(K1, N1)) is det.
%  Counts as they go on exact wires. Integers in +-2^24 go in unchanged.
%  Anything else can't be put on a wire, so it is replaced by counts with
%  the same status under every cap a table can have (cir_count_cap/1, 2000):
%  bad stays bad, as hits(-1, 0), and a valid N above 2^24 stays above the
%  cap, as hits(0, 2^24). These stand-ins only carry the status. They are
%  not measured counts, so the host keeps the original hits(K, N) for its
%  own fallback.
cir_count_encode(hits(K, N), hits(K1, N1)) :-
    cir_fp32_exact_int_max(Max),
    (   exact_count(Max, K), exact_count(Max, N)
    ->  K1 = K, N1 = N
    ;   count_status_ref(Max, hits(K, N), incomplete)
    ->  K1 = 0, N1 = Max
    ;   K1 = -1, N1 = 0
    ).

exact_count(Max, X) :- integer(X), abs(X) =< Max.

% ---------------------------------------------------------------------------
% Lowering: one claim
% ---------------------------------------------------------------------------

% Scratch wires use the reserved prefix cirk_, which callers may not use.
scratch(W) :- gensym(cirk_, W).

%% cir_lower_count_verdict(+Table, +counts(K, N), +Out, -Ops) is det.
%  K, N: wires holding the counts.
%  Out = verdict(For, Against, Bad, Over): 0/1 wires. For and Against go to
%  the soft inputs of cir_lower_gate/3. Bad and Over are the two statuses;
%  Over also latches incomplete.
cir_lower_count_verdict(Table, counts(K, N), verdict(F, A, Bad, Over), Ops) :-
    Outs = [F, A, Bad, Over],
    check_wires([K, N | Outs]),
    (   is_set(Outs) -> true ; domain_error(distinct_verdict_outputs, Outs) ),
    (   member(O, Outs), memberchk(O, [K, N, fail, incomplete])
    ->  domain_error(verdict_output_not_an_input_or_status, O)
    ;   true
    ),
    verdict_ops(Table, K, N, F, A, Bad, Over, VOps),
    latch_incomplete(Over, LOps),
    append(VOps, LOps, Ops).

check_wires(Ws) :-
    maplist(must_be(atom), Ws),
    (   member(W, Ws), sub_atom(W, 0, _, _, cirk_)
    ->  domain_error(wire_name_without_reserved_prefix_cirk_, W)
    ;   true
    ).

verdict_ops(Table, K, N, F, A, Bad, Over, Ops) :-
    Table = count_table(_, Cap, _, _),
    cir_count_table_names(Table, MinT, MaxT),
    scratch(Counts), scratch(Valid), scratch(SafeN), scratch(Kmin), scratch(Kmax),
    Ops = [ boolean(Counts, and(ge(K, 0), le(K, N))),    % 0 =< K =< N
            boolean(Bad, not(Counts)),
            boolean(Over, and(Counts, gt(N, Cap))),
            boolean(Valid, and(Counts, le(N, Cap))),
            reglu(SafeN, Valid, N),                      % 0 when not valid
            index_read(Kmin, MinT, SafeN),
            index_read(Kmax, MaxT, SafeN),
            boolean(F, and(Valid, ge(K, Kmin))),
            boolean(A, and(Valid, le(K, Kmax))) ].

% Sticky incomplete (A4): never raised once fail holds.
latch_incomplete(Cond, [ boolean(Inc, or(incomplete, and(not(fail), Cond))),
                         affine(incomplete, 0, [1 * Inc]) ]) :-
    scratch(Inc).

%% cir_count_verdict_decls(+Tables, -Decls) is det.
%  For one claim: wires cg_k, cg_n, cg_for, cg_against, cg_bad, cg_over.
cir_count_verdict_decls(Tables, decls(StateTables, Wires)) :-
    cir_count_table_decls(Tables, StateTables),
    cir_fp32_exact_int_max(Max),
    findall(state_wire(W, grid(Lo, Hi)),
            (   member(W, [cg_k, cg_n]), Lo is -Max, Hi = Max
            ;   member(W, [fail, incomplete, cg_for, cg_against, cg_bad, cg_over]),
                Lo = 0, Hi = 1
            ),
            Wires).

%% cir_run_count_verdict(+Table, +hits(K, N), -Result) is det.
%  Result: likely, unlikely, unknown, bad or incomplete.
cir_run_count_verdict(Table, Counts, Result) :-
    cir_count_verdict_decls([Table], Decls),
    cir_init_state(Decls, S0),
    cir_load_count_tables([Table], S0, S1),
    cir_count_encode(Counts, hits(K, N)),
    cir_set_wire(S1, cg_k, K, S2),
    cir_set_wire(S2, cg_n, N, S3),
    cir_lower_count_verdict(Table, counts(cg_k, cg_n),
                            verdict(cg_for, cg_against, cg_bad, cg_over), Ops),
    cir_eval(Decls, Ops, S3, S),
    maplist(cir_get_wire(S), [cg_for, cg_against, cg_bad, cg_over], [F, A, Bad, Over]),
    cir_get_status(S, Status),
    decode_verdict(Bad, Over, F, A, Result),
    (   ( Over =:= 1 -> Status == incomplete ; Status == ok )
    ->  true
    ;   domain_error(circuit_status_matches_over, Status)
    ).

decode_verdict(1, 0, 0, 0, bad).
decode_verdict(0, 1, 0, 0, incomplete).
decode_verdict(0, 0, 1, 0, likely).
decode_verdict(0, 0, 0, 1, unlikely).
decode_verdict(0, 0, 0, 0, unknown).

% ---------------------------------------------------------------------------
% Lowering: a table of candidates into the keep mask
% ---------------------------------------------------------------------------

%% cir_count_mask_decls(+Table, +M, -Decls) is det.
%  The keep mask's decls (cir_keep_mask_decls/2: hf, ha, sf, sa, score) plus
%  the counts cg_k and cg_n, the per-candidate flags cg_bad and cg_over, the
%  two flag totals and the threshold tables.
cir_count_mask_decls(Table, M, decls(Tables, Wires)) :-
    cir_keep_mask_decls(M, decls(MaskTables, MaskWires)),
    cir_count_table_decls([Table], CountTables),
    Size is max(M, 1),
    cir_fp32_exact_int_max(Max),
    Min is -Max,
    append([ MaskTables,
             [ state_table(cg_k, size(Size), grid(Min, Max)),
               state_table(cg_n, size(Size), grid(Min, Max)),
               state_table(cg_bad, size(Size), grid(0, 1)),
               state_table(cg_over, size(Size), grid(0, 1)) ],
             CountTables ], Tables),
    append(MaskWires,
           [ state_wire(cg_bad_count, grid(0, Max)),
             state_wire(cg_over_count, grid(0, Max)) ], Wires).

%% cir_lower_count_keep_mask(+Table, +M, -Ops) is det.
%  Per candidate i: the count verdict on cg_k[i], cg_n[i], written to
%  sf[i], sa[i], cg_bad[i] and cg_over[i]. Then the keep mask of
%  wam_circuit_gates on hf, ha, sf, sa and score, with its totals on kept
%  and shown. Any candidate above the cap latches incomplete, though every
%  other candidate's outputs still hold.
cir_lower_count_keep_mask(Table, M, Ops) :-
    must_be(nonneg, M),
    Last is M - 1,
    findall(B-O-MOps,
            ( between(0, Last, I), candidate_ops(Table, I, B, O, MOps) ),
            Rows),
    findall(B, member(B-_-_, Rows), Bs),
    findall(O, member(_-O-_, Rows), Os),
    findall(X, member(_-_-X, Rows), Nested),
    append(Nested, VerdictOps),
    cir_lower_reduce(sum, 0, Bs, cg_bad_count, BOps),
    cir_lower_reduce(sum, 0, Os, cg_over_count, OOps),
    latch_incomplete(gt(cg_over_count, 0), LOps),
    cir_lower_keep_mask(M, kept, shown, MaskOps),
    append([VerdictOps, BOps, OOps, LOps, MaskOps], Ops).

candidate_ops(Table, I, Bad, Over, Ops) :-
    maplist([_, W]>>scratch(W), [_, _, _, _], [K, N, F, A]),
    scratch(Bad), scratch(Over),
    verdict_ops(Table, K, N, F, A, Bad, Over, VOps),
    append([ [ index_read(K, cg_k, I), index_read(N, cg_n, I) ],
             VOps,
             [ slot_assign(sf, I, F), slot_assign(sa, I, A),
               slot_assign(cg_bad, I, Bad), slot_assign(cg_over, I, Over) ] ],
           Ops).

%% cir_count_mask_state0(+Table, +Rows, -State0) is det.
%  Rows: a list of row(HardTruth, hits(K, N), Score).
cir_count_mask_state0(Table, Rows, State0) :-
    length(Rows, M),
    cir_count_mask_decls(Table, M, Decls),
    cir_init_state(Decls, S0),
    cir_load_count_tables([Table], S0, S1),
    maplist(row_columns, Rows, Cols),
    maplist({Cols}/[J, Vs]>>maplist(arg(J), Cols, Vs), [1, 2, 3, 4, 5], [HFs, HAs, Ks, Ns, Xs]),
    (   M =:= 0
    ->  State0 = S1            % size-1 tables of zeros, never read
    ;   foldl([T-Vs, Si, So]>>cir_set_table(Si, T, Vs, So),
              [hf-HFs, ha-HAs, cg_k-Ks, cg_n-Ns, score-Xs], S1, State0)
    ).

row_columns(row(H, Counts, X), c(HF, HA, K, N, X)) :-
    belnap_code(H, HF, HA),
    cir_count_encode(Counts, hits(K, N)).

%% cir_run_count_keep_mask(+Table, +Rows, -Result) is det.
%  Result = mask(Status, counts(Kept, Shown, HardConflicts), Keeps, Gated,
%                BadFlags, OverFlags)
%  Status is the circuit's: incomplete when any candidate is above the cap.
cir_run_count_keep_mask(Table, Rows,
                        mask(Status, counts(Kept, Shown, HC), Keeps, Gated, Bads, Overs)) :-
    length(Rows, M),
    cir_count_mask_decls(Table, M, Decls),
    cir_count_mask_state0(Table, Rows, S0),
    cir_lower_count_keep_mask(Table, M, Ops),
    cir_eval(Decls, Ops, S0, S),
    cir_get_status(S, Status),
    maplist(cir_get_wire(S), [kept, shown, hard_conflicts], [Kept, Shown, HC]),
    Last is M - 1,
    findall(V, ( between(0, Last, I), atom_concat(kp_, I, W), cir_get_wire(S, W, V) ), Keeps),
    findall(V, ( between(0, Last, I), atom_concat(gs_, I, W), cir_get_wire(S, W, V) ), Gated),
    cir_get_table(S, cg_bad, Bads0),
    cir_get_table(S, cg_over, Overs0),
    length(Bads, M), append(Bads, _, Bads0),
    length(Overs, M), append(Overs, _, Overs0).
