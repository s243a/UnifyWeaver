:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_exact_floats.pl
%
% Two different numbers are different terms on the Rust WAM target. Unification
% took two floats less than 2.2e-16 apart for the same one, so 1.0e-17 = 0.0
% succeeded, and is/2 turned a result that close to a whole number into that
% number. See docs/reports/wam_rust_exact_floats.md.
%
% Every query xf_t_<Name>/0 runs on both machines: `value` (WamState) and
% `cells` (UW_WAM_CELLS=1: the heap-cell machine, CellWam). Whether it succeeds
% is compared with SWI-Prolog running the SAME clauses in this process.
%
%   swipl -q -g run_tests -t halt tests/test_wam_rust_exact_floats.pl

:- module(test_wam_rust_exact_floats, [test_wam_rust_exact_floats/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Programs.
% ---------------------------------------------------------------------

xf_clause(xf_f(tiny, 1.0e-17)).
xf_clause(xf_f(zero, 0.0)).
xf_clause(xf_f(mz, -0.0)).
xf_clause(xf_f(a, 0.3)).
xf_clause(xf_f(b, 0.30000000000000004)).
xf_clause(xf_f(one, 1.0)).
xf_clause(xf_f(oneu, 1.0000000000000002)).
xf_clause(xf_f(big, 1.0e300)).
xf_clause(xf_f(i, 1)).
xf_clause(xf_f(t2, 1.5e-17)).
xf_clause(xf_h(0.0)).
xf_clause(xf_hh(g(0.0, [0.0]))).
xf_clause(xf_eq(X, X)).
xf_clause((xf_u(A, B) :- xf_f(A, X), xf_f(B, Y), X = Y)).
xf_clause((xf_e(A, B) :- xf_f(A, X), xf_f(B, Y), X == Y)).
xf_clause((xf_n(A, B) :- xf_f(A, X), xf_f(B, Y), X =:= Y)).
xf_clause((xf_c(A, B, O) :- xf_f(A, X), xf_f(B, Y), compare(O, X, Y))).
xf_clause((xf_m(A, B) :- xf_f(A, X), xf_f(B, Y), member(X, [Y, z]))).
xf_clause((xf_mc(A, B) :- xf_f(A, X), xf_f(B, Y), memberchk(X, [z, Y]))).
xf_clause((xf_q(A, B) :- xf_f(A, X), xf_f(B, Y), xf_eq(X, Y))).
xf_clause((xf_k(A) :- xf_f(A, X), xf_h(X))).
xf_clause((xf_kk(A) :- xf_f(A, X), xf_hh(g(X, _)))).
xf_clause((xf_kl(A) :- xf_f(A, X), xf_hh(g(_, [X])))).
xf_clause((xf_kc(A) :- xf_f(A, X), X = 0.0)).
xf_clause((xf_d(A, B) :- xf_f(A, X), xf_f(B, Y), xf_dif(X, Y))).
xf_clause((xf_dif(X, Y) :- X \= Y)).
xf_clause((xf_h2(X) :- Y is inf, X = Y)).
xf_clause((xf_rec(0, A, A) :- !)).
xf_clause((xf_rec(N, A, R) :- N > 0, M is N - 1, B is A * 0.5, xf_rec(M, B, R))).

% Unification, also of terms, clause heads and constants.
xf_clause((xf_t_u1 :- xf_u(tiny, zero))).
xf_clause((xf_t_u2 :- xf_u(tiny, tiny))).
xf_clause((xf_t_u3 :- xf_u(a, b))).
xf_clause((xf_t_u4 :- xf_u(zero, mz))).
xf_clause((xf_t_u5 :- xf_u(one, oneu))).
xf_clause((xf_t_u6 :- xf_u(one, i))).
xf_clause((xf_t_u7 :- xf_u(big, big))).
xf_clause((xf_t_u8 :- xf_u(tiny, t2))).
xf_clause((xf_t_u9 :- xf_u(mz, mz))).
xf_clause((xf_t_q1 :- xf_q(tiny, zero))).
xf_clause((xf_t_q2 :- xf_q(a, a))).
xf_clause((xf_t_k1 :- xf_k(tiny))).
xf_clause((xf_t_k2 :- xf_k(zero))).
xf_clause((xf_t_k3 :- xf_k(mz))).
xf_clause((xf_t_kk1 :- xf_kk(tiny))).
xf_clause((xf_t_kk2 :- xf_kk(zero))).
xf_clause((xf_t_kl1 :- xf_kl(tiny))).
xf_clause((xf_t_kl2 :- xf_kl(zero))).
xf_clause((xf_t_kc1 :- xf_kc(tiny))).
xf_clause((xf_t_kc2 :- xf_kc(mz))).
xf_clause((xf_t_kc3 :- xf_kc(zero))).
xf_clause((xf_t_d1 :- xf_d(tiny, zero))).
xf_clause((xf_t_d2 :- xf_d(a, a))).

% Identity, arithmetic comparison and the standard order.
xf_clause((xf_t_e1 :- xf_e(tiny, zero))).
xf_clause((xf_t_e2 :- xf_e(a, b))).
xf_clause((xf_t_e3 :- xf_e(zero, mz))).
xf_clause((xf_t_e4 :- xf_e(tiny, tiny))).
xf_clause((xf_t_n1 :- xf_n(tiny, zero))).
xf_clause((xf_t_n2 :- xf_n(zero, mz))).
xf_clause((xf_t_n3 :- xf_n(a, b))).
xf_clause((xf_t_n4 :- xf_n(one, i))).
xf_clause((xf_t_c1 :- xf_c(tiny, zero, >))).
xf_clause((xf_t_c2 :- xf_c(a, b, <))).
xf_clause((xf_t_c3 :- xf_c(zero, mz, =))).
xf_clause((xf_t_c4 :- xf_c(mz, zero, <))).
xf_clause((xf_t_s1 :- xf_f(tiny, X), xf_f(zero, Y), sort([X, Y], L), length(L, 2))).
xf_clause((xf_t_s2 :- xf_f(zero, X), xf_f(mz, Y), sort([X, Y], L), length(L, 2))).

% Builtins that unify or compare.
xf_clause((xf_t_m1 :- xf_m(tiny, zero))).
xf_clause((xf_t_m2 :- xf_mc(tiny, zero))).
xf_clause((xf_t_m3 :- xf_m(zero, mz))).
xf_clause((xf_t_m4 :- xf_mc(a, b))).
xf_clause((xf_t_m5 :- xf_mc(a, a))).
xf_clause((xf_t_t1 :- xf_f(tiny, X), xf_f(zero, Y), T = g(X), T = g(Y))).
xf_clause((xf_t_t2 :- xf_f(tiny, X), xf_f(zero, Y), G = xf_eq(X, Y), call(G))).
xf_clause((xf_t_t3 :- xf_f(a, X), xf_f(b, Y), findall(Z, member(Z, [X]), [Y]))).
xf_clause((xf_t_t4 :- xf_f(a, X), xf_f(b, Y), G = findall(Z, member(Z, [X]), [Y]), call(G))).
xf_clause((xf_t_t5 :- xf_f(tiny, X), nth0(0, [X], 0.0))).
xf_clause((xf_t_t6 :- xf_f(tiny, X), append([X], _, [0.0, 1]))).
xf_clause((xf_t_t7 :- xf_f(tiny, X), copy_term(g(X), g(0.0)))).
xf_clause((xf_t_t8 :- xf_f(tiny, X), arg(1, g(X), 0.0))).
xf_clause((xf_t_t9 :- xf_f(tiny, X), functor(X, 0.0, 0))).
xf_clause((xf_t_l1 :- xf_f(tiny, X), last([1, X], 0.0))).
xf_clause((xf_t_l2 :- xf_f(tiny, X), reverse([X], [0.0]))).
xf_clause((xf_t_del :- xf_f(tiny, X), delete([X, 0.0], 0.0, L), length(L, 1))).
xf_clause((xf_t_sub :- xf_f(tiny, X), subtract([X], [0.0], L), L = [_])).

% is/2 and the special values.
xf_clause((xf_t_a1 :- X is 0.1 + 0.2, X = 0.3)).
xf_clause((xf_t_a2 :- X is 0.1 + 0.2, X = 0.30000000000000004)).
xf_clause((xf_t_a3 :- X is 1.0e-17, X = 0)).
xf_clause((xf_t_a4 :- X is 1.0e-17, X == 1.0e-17)).
xf_clause((xf_t_a6 :- 0.3 is 0.1 + 0.2)).
xf_clause((xf_t_a7 :- X is inf, Y is inf, X = Y)).
xf_clause((xf_t_a8 :- X is nan, X = X)).
xf_clause((xf_t_a9 :- X is nan, Y is nan, X = Y)).
xf_clause((xf_t_a10 :- X is nan, Y is nan, X == Y)).
xf_clause((xf_t_a11 :- X is inf, xf_h2(X))).
xf_clause((xf_t_r1 :- X is 0.9999999999999999, X == 0.9999999999999999)).
xf_clause((xf_t_r2 :- X is 4 / 2, X == 2)).
xf_clause((xf_t_r3 :- X is 1 - 1.0e-16, X \== 1)).
xf_clause((xf_t_r4 :- X is 2 ** 10, X =:= 1024, integer(X))).
xf_clause((xf_t_r5 :- X is 7 / 2, X == 3.5)).
xf_clause((xf_t_r6 :- X is 1.0e-17 + 1.0e-17, X > 0)).
xf_clause((xf_t_r7 :- X is 3 - 3, X == 0)).
xf_clause((xf_t_r8 :- X is 1.0e-17 * -1, X < 0)).
xf_clause((xf_t_r9 :- aggregate_all(sum(Y), member(Y, [1.0e-17]), X), X > 0)).
xf_clause((xf_t_r10 :- G = aggregate_all(sum(1.0e-17 * Y), member(Y, [1, 2]), X), call(G), X > 0)).
xf_clause((xf_t_r11 :- xf_f(tiny, Y), aggregate_all(max(Y * 1), member(_, [1]), X), X > 0)).
xf_clause((xf_t_r12 :- xf_rec(60, 1.0, X), X > 0)).
xf_clause((xf_t_r13 :- X is 10 mod 3, X == 1)).
xf_clause((xf_t_r14 :- X is 1.0e17, X =:= 1.0e17)).
xf_clause((xf_t_whole :- X is 2.0 * 1.5, X == 3.0)).

% Seven numbers in the standard order, compared pairwise: two of them are one
% term exactly when they are the same one, and compare/3 gives their order.
xf_clause(xf_i(nan, 1)).
xf_clause(xf_i(ninf, 2)).
xf_clause(xf_i(mz, 3)).
xf_clause(xf_i(zero, 4)).
xf_clause(xf_i(tiny, 5)).
xf_clause(xf_i(one, 6)).
xf_clause(xf_i(inf, 7)).
xf_clause((xf_v(nan, X) :- X is nan)).
xf_clause((xf_v(ninf, X) :- X is -inf)).
xf_clause((xf_v(inf, X) :- X is inf)).
xf_clause((xf_v(mz, X) :- xf_f(mz, X))).
xf_clause((xf_v(zero, X) :- xf_f(zero, X))).
xf_clause((xf_v(tiny, X) :- xf_f(tiny, X))).
xf_clause((xf_v(one, X) :- xf_f(one, X))).
xf_clause((xf_pair(I, J, X, Y) :- xf_i(A, I), xf_i(B, J), xf_v(A, X), xf_v(B, Y))).
xf_clause((xf_same(I, I, yes) :- !)).
xf_clause(xf_same(_, _, no)).
xf_clause((xf_unif(X, X, yes) :- !)).
xf_clause(xf_unif(_, _, no)).
xf_clause((xf_ident(X, Y, yes) :- X == Y, !)).
xf_clause(xf_ident(_, _, no)).
xf_clause((xf_var(X, Y, yes) :- X =@= Y, !)).
xf_clause(xf_var(_, _, no)).
xf_clause((xf_bad_unif :- xf_pair(I, J, X, Y), xf_same(I, J, S), xf_unif(g(0, [X]), g(0, [Y]), U), U \== S)).
xf_clause((xf_bad_ident :- xf_pair(I, J, X, Y), xf_same(I, J, S), xf_ident(g(0, [X]), g(0, [Y]), U), U \== S)).
xf_clause((xf_bad_var :- xf_pair(I, J, X, Y), xf_same(I, J, S), xf_var(g(0, [X]), g(0, [Y]), U), U \== S)).
xf_clause((xf_bad_order :- xf_pair(I, J, X, Y), compare(O, X, Y), compare(P, I, J), O \== P)).
xf_clause((xf_t_pairs :- findall(I, xf_pair(I, _, _, _), L), length(L, 49))).
xf_clause((xf_t_pairs_unify :- \+ xf_bad_unif)).
xf_clause((xf_t_pairs_ident :- \+ xf_bad_ident)).
xf_clause((xf_t_pairs_variant :- \+ xf_bad_var)).
xf_clause((xf_t_pairs_order :- \+ xf_bad_order)).
xf_clause((xf_named(k(X, N)) :- member(N, [one, zero, inf, tiny, nan, mz, ninf]), xf_v(N, X))).
xf_clause((xf_names([], []))).
xf_clause((xf_names([k(_, N)|T], [N|R]) :- xf_names(T, R))).
xf_clause((xf_sorted(L) :- xf_names(L, N), N == [nan, ninf, mz, zero, tiny, one, inf])).
xf_clause((xf_t_sort :- findall(K, xf_named(K), L), sort(L, S), xf_sorted(S))).
xf_clause((xf_t_msort :- findall(K, xf_named(K), L), msort(L, S), xf_sorted(S))).
xf_clause((xf_t_setof :- setof(K, xf_named(K), S), xf_sorted(S))).
xf_clause((xf_t_set :- aggregate_all(set(K), xf_named(K), S), xf_sorted(S))).
xf_clause((xf_twice(X) :- member(N, [zero, nan, mz, inf, nan, zero, inf, mz]), xf_v(N, X))).
xf_clause((xf_t_sort_dup :- findall(X, xf_twice(X), L), sort(L, S), length(S, 4))).
xf_clause((xf_t_setof_dup :- setof(X, xf_twice(X), S), length(S, 4))).

% A compound with such a number inside, against itself and against a copy.
xf_clause((xf_nest(N, h([X, k(X)], X)) :- xf_v(N, X))).
xf_clause((xf_t_shared_nan :- xf_nest(nan, T), T == T, T = T, T =@= T)).
xf_clause((xf_t_shared_inf :- xf_nest(inf, T), T == T, T = T, T =@= T)).
xf_clause((xf_t_copied_nan :- xf_nest(nan, T), copy_term(T, C), T == C, T = C, T =@= C, compare(=, T, C))).
xf_clause((xf_t_copied_inf :- xf_nest(inf, T), copy_term(T, C), T == C, T = C, T =@= C, compare(=, T, C))).
xf_clause((xf_t_copied_mz :- xf_nest(mz, T), xf_nest(zero, C), T \== C, T \= C, T \=@= C)).
xf_clause((xf_t_copied_var :- xf_v(nan, X), copy_term(g(X, _), C), C =@= g(X, _), C \=@= g(_, _))).

% is/2 with a number on the left: a float must be the same float.
xf_clause((xf_t_is_nan :- xf_v(nan, X), X is nan)).
xf_clause((xf_t_is_inf :- xf_v(inf, X), X is inf)).
xf_clause((xf_t_is_mz :- xf_f(zero, X), xf_f(mz, Y), X is Y)).
xf_clause((xf_t_is_mz2 :- xf_f(mz, X), X is -0.0)).
xf_clause((xf_t_is_half :- X = 0.5, X is 1 / 2)).
xf_clause((xf_t_is_int :- xf_f(i, X), X is 1)).
xf_clause((xf_t_nan_arith :- xf_v(nan, X), \+ X =:= X)).

% A whole result keeps its type (test_wam_rust_number_types.pl).
xf_clause((xf_t_is_type :- xf_f(one, X), X is 1)).
xf_clause((xf_t_is_type2 :- xf_f(i, X), X is 0.5 + 0.5)).
xf_clause((xf_t_is_big :- X is 1.0e300, X =:= 1.0e300)).

% Left as it is: compare/3 rounds an integer to f64. Pinned here, so that a
% change is seen.
xf_clause((xf_t_int_ident :- X = 9007199254740992, Y = 9007199254740993, X \== Y)).
xf_clause((xf_t_int_order :- compare(<, 9007199254740992, 9007199254740993))).
xf_wrong(xf_t_int_order).

% ---------------------------------------------------------------------
% Install, build and run.
% ---------------------------------------------------------------------

xf_preds(Ps) :-
    findall(user:N/A, ( xf_clause(C), ( C = (H :- _) -> true ; H = C ), functor(H, N, A) ), Ps0),
    sort(Ps0, Ps).

xf_queries(Qs) :-
    xf_preds(Ps),
    findall(N, ( member(user:N/0, Ps), sub_atom(N, 0, _, _, xf_t_) ), Qs).

xf_install :-
    xf_preds(Ps),
    forall(member(user:N/A, Ps), ( functor(H, N, A), retractall(user:H) )),
    forall(xf_clause(C), assertz(user:C)).

xf_machine(value, []).
xf_machine(cells, ['UW_WAM_CELLS'='1']).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(P)]),
            process_wait(P, exit(0)) ), _, fail).

xf_dir('output/test_wam_rust_exact_floats').

xf_main("use std::env;
use uw_xf::state::WamState;
use uw_xf::{shared_wam_program, setup_foreign_predicates};

// Runs each query named on the command line on a machine of its own. The first
// line names the engine, from the runtime's own switch.
fn main() {
    let cells = uw_xf::state::cell_wam::delegate_top_level();
    println!(\"engine={}\", if cells { \"cells\" } else { \"value\" });
    let (code, labels) = shared_wam_program();
    for key in env::args().skip(1) {
        let mut vm = WamState::new(code.clone(), labels.clone());
        setup_foreign_predicates(&mut vm);
        vm.step_limit = 5_000_000;
        vm.pc = *labels.get(&format!(\"{}/0\", key)).expect(\"unknown query\");
        println!(\"{}={}\", key, vm.run());
    }
}
").

:- dynamic xf_output/2.   % Machine, Lines

xf_build :-
    xf_dir(Dir),
    xf_clean,
    xf_preds(Ps),
    once(write_wam_rust_project(Ps, [module_name(uw_xf), no_kernels(true)], Dir)),
    atom_concat(Dir, '/src/main.rs', Main),
    xf_main(Src),
    setup_call_cleanup(open(Main, write, S), write(S, Src), close(S)),
    xf_process(cargo, [build, '--offline', '-q'], Dir, [], _, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_build_failed(Status, Err))
    ).

xf_clean :-
    xf_dir(Dir),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

xf_process(Exe, Args, Dir, Env, Out, Err, Status) :-
    tmp_file(xf_err, ErrFile),
    setup_call_cleanup(
        open(ErrFile, write, ES),
        ( process_create(path(Exe), Args,
                         [cwd(Dir), environment(Env), stdout(pipe(OS)),
                          stderr(stream(ES)), process(Pid)]),
          call_cleanup(read_string(OS, _, Out), close(OS)),
          process_wait(Pid, Status) ),
        close(ES)),
    read_file_to_string(ErrFile, Err, []),
    delete_file(ErrFile).

%% xf_answers(+Machine, -Lines): one line for each query.
xf_answers(Machine, Lines) :-
    xf_output(Machine, Lines), !.
xf_answers(Machine, Lines) :-
    xf_machine(Machine, Env),
    xf_dir(Dir),
    xf_queries(Qs),
    xf_process(cargo, [run, '--offline', '-q', '--bin', bench, '--'|Qs], Dir, Env, Out, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_run_failed(Machine, Status, Err))
    ),
    split_string(Out, "\n", "\n", Lines),
    format(string(Engine), "engine=~w", [Machine]),
    (   Lines = [Engine|_] -> true ; throw(wrong_engine(Machine, Lines)) ),
    assertz(xf_output(Machine, Lines)).

xf_swi(Q, R) :- ( catch(user:Q, _, fail) -> R = true ; R = false ).

test_wam_rust_exact_floats :-
    run_tests(wam_rust_exact_floats).

% A build that fails is reported here and fails every test: an error of the setup
% itself would leave the exit status of run_tests at 0.
:- begin_tests(wam_rust_exact_floats,
               [ condition(cargo_available),
                 setup(( retractall(xf_output(_, _)), xf_install, catch(xf_build, E, print_message(error, E)) )),
                 cleanup(xf_clean) ]).

test(answers_as_swi, [forall(( xf_machine(Machine, _), xf_queries(Qs), member(Q, Qs) )),
                      true(Got == Expected)]) :-
    xf_swi(Q, Swi),
    (   xf_wrong(Q) -> ( Swi == true -> R = false ; R = true ) ; R = Swi ),
    format(string(Expected), "~w=~w", [Q, R]),
    xf_answers(Machine, Lines),
    format(string(Prefix), "~w=", [Q]),
    (   member(Got, Lines), string_concat(Prefix, _, Got) -> true ; Got = none ).

:- end_tests(wam_rust_exact_floats).
