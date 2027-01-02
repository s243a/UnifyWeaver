:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_aggregate_result.pl
%
% The result of an aggregate is unified on the Rust WAM target: a result that
% is known in part, as in findall(X, p(X), [1|Rest]), gets the rest of its value
% from the answers. It was compared instead, so such a goal failed. See
% docs/reports/wam_rust_aggregate_result.md.
%
% The clauses below are compiled twice, plain and with
% parallel_aggregates(true), and each query rr_<Name>/0 runs on both machines:
% `value` (WamState) and `cells` (UW_WAM_CELLS=1: the heap-cell machine,
% CellWam). What a query writes, and whether it succeeds, are compared with
% SWI-Prolog running the SAME clauses in this process.
%
%   swipl -q -g run_tests -t halt tests/test_wam_rust_aggregate_result.pl

:- module(test_wam_rust_aggregate_result, [test_wam_rust_aggregate_result/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Predicates under test: the caller passes the result.
% ---------------------------------------------------------------------

rr_clause(rrp(1)).
rr_clause(rrp(2)).
rr_clause(rrp(3)).
rr_clause(rrq(f(1, a))).
rr_clause(rrq(f(2, b))).
rr_clause(rrf(g(_, 1))).
rr_clause(rrf(g(z, 2))).
rr_clause(rrs([a, b])).
rr_clause(rrs([c])).
rr_clause(rrk(1, x)).
rr_clause(rrk(2, y)).
rr_clause((rr_list(L) :- findall(X, rrp(X), L))).
rr_clause((rr_terms(L) :- findall(X, rrq(X), L))).
rr_clause((rr_vars(L) :- findall(X, rrf(X), L))).
rr_clause((rr_lists(L) :- findall(X, rrs(X), L))).
rr_clause((rr_bag(L) :- aggregate_all(bag(X), rrq(X), L))).
rr_clause((rr_set(L) :- aggregate_all(set(X), rrp(X), L))).
rr_clause((rr_count(N) :- aggregate_all(count, rrp(_), N))).
rr_clause((rr_sum(N) :- aggregate_all(sum(X), rrp(X), N))).
rr_clause((rr_max(N) :- aggregate_all(max(X), rrp(X), N))).
rr_clause((rr_bagof(L) :- bagof(X, rrp(X), L))).
rr_clause((rr_setof(L) :- setof(X, rrq(X), L))).
rr_clause((rr_from(L) :- rrp(X), X > 1, findall(Y, ( rrp(Y), Y >= X ), L))).
rr_clause((rr_nested(L) :- findall(k(X, M), ( rrk(X, _), findall(Y, rrk(X, Y), M) ), L))).
rr_clause(rr_tiny(1.0e-17)).
rr_clause((rr_floats(L) :- findall(X, rr_tiny(X), L))).
rr_clause(rr_minus(-0.0)).
rr_clause((rr_zeros(L) :- findall(X, rr_minus(X), L))).
rr_clause((rr_fsum(N) :- aggregate_all(sum(X), rr_tiny(X), N))).
rr_clause((rr_fmax(N) :- aggregate_all(max(X), rr_tiny(X), N))).
rr_clause((rr_twice(L) :- findall(X, rrf(X), L), findall(Y, rrf(Y), L))).
% An aggregate with alternatives before it.
rr_clause((rr_any(L) :- rrs(_), rr_list(L))).
% A goal before the aggregate: with parallel_aggregates(true) this one is a
% ParAggregate instruction (checked below).
rr_clause((rr_down(0, []))).
rr_clause((rr_down(N, [N|T]) :- N > 0, M is N - 1, rr_down(M, T))).
rr_clause((rr_open(0, z))).
rr_clause((rr_open(N, f(N, _)) :- N > 0, M is N - 1, rr_open(M, _))).
rr_clause((rr_ready(_))).
rr_clause(rr_step(_, 1.0e-17)).
rr_clause((rr_parf(L) :- rr_ready(1), findall(D, ( rrp(X), rr_down(X, _), rr_step(X, D) ), L))).
% The same shape with a goal that ends in an evaluation stays sequential. The
% third answer is past 64 bits, so there is no maximum.
rr_clause((rr_evalmax(N) :- rr_ready(1), aggregate_all(max(V), ( rrp(X), rr_down(X, _), V is X + 9223372036854775805 ), N))).
rr_clause((rr_evalsum(N) :- rr_ready(1), aggregate_all(sum(V), ( rrp(X), rr_down(X, _), V is X * 2 ), N))).
rr_clause((rr_par(L) :- rr_ready(1), findall(D, ( rrp(X), rr_down(X, D) ), L))).
rr_clause((rr_parv(L) :- rr_ready(1), findall(D, ( rrp(X), rr_open(X, D) ), L))).
% A constant template: the list has it once for each answer.
rr_clause((rr_fix(L) :- findall(x, rrp(_), L))).
rr_clause((rr_fix_num(L) :- findall(-3, rrp(_), L))).
rr_clause((rr_fix_float(L) :- findall(1.0e-17, rrp(_), L))).
% Each kind of constant comes back as itself.
rr_clause((rr_fix_space(L) :- findall('A b', rrp(_), L))).
rr_clause((rr_fix_comma(L) :- findall('a, b', rrp(_), L))).
rr_clause((rr_fix_quote(L) :- findall('it''s', rrp(_), L))).
rr_clause((rr_fix_empty(L) :- findall('', rrp(_), L))).
rr_clause((rr_fix_upper(L) :- findall('X', rrp(_), L))).
rr_clause((rr_fix_digit(L) :- findall('7', rrp(_), L))).
rr_clause((rr_fix_int(L) :- findall(7, rrp(_), L))).
rr_clause((rr_fix_nil(L) :- findall([], rrp(_), L))).
rr_clause((rr_fix_nil_atom(L) :- findall('[]', rrp(_), L))).
rr_clause((rr_fix_string(L) :- findall("s", rrp(_), L))).
rr_clause((rr_fix_bag(L) :- aggregate_all(bag(x), rrk(_, _), L))).
rr_clause((rr_fix_set(L) :- aggregate_all(set(x), rrk(_, _), L))).
rr_clause((rr_fix_sum(N) :- aggregate_all(sum(5), rrp(_), N))).
rr_clause((rr_fix_max(N) :- aggregate_all(max(5), rrp(_), N))).
rr_clause((rr_fix_min(N) :- aggregate_all(min(5), rrp(_), N))).
rr_clause((rr_fix_bagof(L) :- bagof(x, X^rrp(X), L))).
rr_clause((rr_fix_setof(L) :- setof(x, X^rrp(X), L))).
rr_clause((rr_fix_eval(L) :- findall(x, ( rrp(X), _ is X + 1 ), L))).
rr_clause((rr_fix_par(L) :- rr_ready(1), findall(x, ( rrp(X), rr_down(X, _) ), L))).
rr_clause((rr_fix_parsum(N) :- rr_ready(1), aggregate_all(sum(5), ( rrp(X), rr_down(X, _) ), N))).
% A name is evaluated, also where the goal could be split (whole body, and after
% another goal).
rr_clause((rr_fix_name(N) :- aggregate_all(max(a), rrp(_), N))).
rr_clause((rr_fix_name_body(N) :- aggregate_all(max(a), ( rrp(X), rr_down(X, _) ), N))).
rr_clause((rr_fix_name_in(N) :- rr_ready(1), aggregate_all(max(a), ( rrp(X), rr_down(X, _) ), N))).
rr_clause((rr_fix_pi_body(N) :- aggregate_all(sum(pi), ( rrp(X), rr_down(X, _) ), N))).
rr_clause((rr_fix_pi_in(N) :- rr_ready(1), aggregate_all(sum(pi), ( rrp(X), rr_down(X, _) ), N))).
rr_clause((rr_fix_pi_none(N) :- rr_ready(1), aggregate_all(sum(pi), ( rrp(X), X > 5, rr_down(X, _) ), N))).
rr_clause((rr_fix_sum_body(N) :- aggregate_all(sum(5), ( rrp(X), rr_down(X, _) ), N))).
rr_clause((rr_fix_sum_none(N) :- rr_ready(1), aggregate_all(sum(5), ( rrp(X), X > 5, rr_down(X, _) ), N))).
rr_clause((rr_fix_call(L) :- G = findall(x, rrp(_), L), call(G))).

% ---------------------------------------------------------------------
% Queries: rr_query(Name, Body).
% ---------------------------------------------------------------------

rr_query(open, (rr_list([X|T]), write(v(X, T)))).
rr_query(rest, (rr_list([1|T]), write(T))).
rr_query(middle, (rr_list([X, 2|T]), write(v(X, T)))).
rr_query(all, (rr_list([X, Y, Z]), write(v(X, Y, Z)))).
rr_query(same, (rr_list([1, 2, 3]))).
rr_query(shared, (L = [X, Y|_], Z = Y, rr_list(L), write(v(X, Z, L)))).
rr_query(later, (L = [_|T], rr_list(L), T = [A|_], write(A))).
rr_query(inline, (L = [X|T], findall(Y, rrp(Y), L), write(v(X, T)))).
rr_query(univ, (L =.. ['[|]', H, T], rr_list(L), write(v(H, T)))).
rr_query(terms, (rr_terms([f(A, B)|T]), write(v(A, B, T)))).
rr_query(inner, (rr_terms([f(1, B), f(C, b)]), write(v(B, C)))).
rr_query(lists, (rr_lists([[a|T]|R]), write(v(T, R)))).
rr_query(var_free, (rr_vars([g(A, B)|_]), var(A), write(B))).
rr_query(var_bound, (rr_vars([g(q, B), g(C, 2)]), write(v(B, C)))).
rr_query(twice, (rr_twice([g(A, B)|_]), var(A), write(B))).
rr_query(bag, (rr_bag([f(X, _)|T]), write(v(X, T)))).
rr_query(set, (rr_set([X|T]), write(v(X, T)))).
rr_query(bagof, (rr_bagof([X|T]), write(v(X, T)))).
rr_query(setof, (rr_setof([f(X, a)|T]), write(v(X, T)))).
rr_query(nested, (rr_nested([k(1, [A|B])|T]), write(v(A, B, T)))).
rr_query(redo, (rr_from([3|T]), write(T))).
rr_query(redo_two, (rr_from([X, Y]), write(v(X, Y)))).
rr_query(count, rr_count(3)).
rr_query(count_wrong, rr_count(4)).
rr_query(sum, rr_sum(6)).
rr_query(sum_float, rr_sum(6.0)).
rr_query(max, rr_max(3)).
rr_query(max_wrong, rr_max(2)).
rr_query(fix, (rr_fix(R), write(R))).
rr_query(fix_num, (rr_fix_num(R), write(R))).
rr_query(fix_float, (rr_fix_float(R), write(R))).
rr_query(fix_bag, (rr_fix_bag(R), write(R))).
rr_query(fix_set, (rr_fix_set(R), write(R))).
rr_query(fix_sum, (rr_fix_sum(R), write(R))).
rr_query(fix_max, (rr_fix_max(R), write(R))).
rr_query(fix_min, (rr_fix_min(R), write(R))).
rr_query(fix_bagof, (rr_fix_bagof(R), write(R))).
rr_query(fix_setof, (rr_fix_setof(R), write(R))).
rr_query(fix_eval, (rr_fix_eval(R), write(R))).
rr_query(fix_par, (rr_fix_par(R), write(R))).
rr_query(fix_parsum, (rr_fix_parsum(R), write(R))).
rr_query(fix_call, (rr_fix_call(R), write(R))).
rr_query(fix_space, (rr_fix_space([A, B, C]), A == 'A b', B == A, C == A, write(yes))).
rr_query(fix_comma, (rr_fix_comma([A, _, _]), A == 'a, b', write(yes))).
rr_query(fix_quote, (rr_fix_quote([A, _, _]), A == 'it''s', write(yes))).
rr_query(fix_empty, (rr_fix_empty([A, _, _]), A == '', write(yes))).
rr_query(fix_upper, (rr_fix_upper([A, _, _]), atom(A), A == 'X', write(yes))).
rr_query(fix_digit, (rr_fix_digit([A, _, _]), atom(A), A == '7', A \== 7, write(yes))).
rr_query(fix_int, (rr_fix_int([A, _, _]), integer(A), A == 7, A \== '7', write(yes))).
rr_query(fix_nil, (rr_fix_nil([A, _, _]), A == [], write(yes))).
% Rust has one constant for [] and '[]', and no strings, in any goal. So these
% two ask that the answer is what a plain X = '[]' or X = "s" gives.
rr_query(fix_nil_atom, (rr_fix_nil_atom([A, _, _]), B = '[]', A == B, write(yes))).
rr_query(fix_string, (rr_fix_string([A, _, _]), B = "s", A == B, write(yes))).
rr_query(fix_rest, (rr_fix([x|T]), write(T))).
rr_query(fix_wrong, rr_fix([1|_])).
% a is not a number: SWI-Prolog raises a type error.
rr_query(fix_name, catch(rr_fix_name(_), _, fail)).
rr_query(fix_name_body, catch(rr_fix_name_body(_), _, fail)).
rr_query(fix_name_in, catch(rr_fix_name_in(_), _, fail)).
% The sum is right where is/2 knows pi. Rust's does not, and the goal fails as
% X is pi does: never a wrong sum.
rr_query(fix_pi_body, (( catch(_ is pi, _, fail) -> rr_fix_pi_body(N), N > 9, N < 10 ; \+ catch(rr_fix_pi_body(_), _, fail) ), write(yes))).
rr_query(fix_pi_in, (( catch(_ is pi, _, fail) -> rr_fix_pi_in(N), N > 9, N < 10 ; \+ catch(rr_fix_pi_in(_), _, fail) ), write(yes))).
rr_query(fix_pi_none, (rr_fix_pi_none(N), N =:= 0, write(yes))).
rr_query(fix_sum_body, (rr_fix_sum_body(N), write(N))).
rr_query(fix_sum_none, (rr_fix_sum_none(N), write(N))).
rr_query(mismatch, rr_list([_, 7|_])).
rr_query(twice_same, rr_list([X, X|_])).
rr_query(functor, rr_terms([g(_, _)|_])).
rr_query(short, rr_list([_, _])).
rr_query(long, rr_list([_, _, _, _|_])).
rr_query(nil, rr_list([])).
rr_query(atom, rr_list(foo)).
rr_query(undo, (L = [X, 7|_], ( rr_list(L) -> write(yes) ; var(X), write(undone) ))).
rr_query(undo_next, (member(L, [[X, 7, Y], [Y, X, 3]]), rr_list(L), write(v(X, Y)))).
% Floats: 1.0e-17 is not 0.0, though it is closer than the epsilon of unify.
rr_query(float_sum, (rr_fsum(1.0e-17), write(yes))).
rr_query(float_sum_near, rr_fsum(0.0)).
rr_query(float_max_near, rr_fmax(0.0)).
rr_query(float_list, (rr_floats([1.0e-17]), write(yes))).
rr_query(float_near, rr_floats([0.0])).
rr_query(float_tail_near, rr_floats([0.0|_])).
rr_query(float_open, (rr_floats([X|T]), X == 1.0e-17, write(T))).
rr_query(float_twice, (rr_floats([X|_]), rr_floats([X|T]), write(T))).
rr_query(float_zero, rr_zeros([0.0])).
rr_query(float_minus_zero, (rr_zeros([-0.0]), write(yes))).
% A mismatch inside a goal that may fail: what was bound by then is undone, and
% the clause goes on.
rr_query(undo_naf, (L = [X, 7|_], \+ rr_list(L), var(X), write(undone))).
rr_query(undo_naf_meta, (L = [X, 7|_], G = rr_list(L), \+ call(G), var(X), write(undone))).
rr_query(undo_ignore, (L = [X, 7|_], G = rr_list(L), ignore(G), var(X), write(undone))).
rr_query(undo_once, (L = [X, 7|_], ( once(rr_list(L)) -> write(yes) ; var(X), write(undone) ))).
rr_query(undo_findall, (L = [X, 7|_], findall(L, rr_list(L), R), var(X), write(R))).
rr_query(undo_meta_findall, (L = [X, 7|_], G = findall(Y, rrp(Y), L), \+ call(G), var(X), write(undone))).
rr_query(undo_redo, (L = [X, 7|_], \+ rr_any(L), var(X), write(undone))).
rr_query(undo_then, (member(L, [[X, 7|_], [X|_]]), G = rr_list(L), call(G), write(X))).
rr_query(par_float, (rr_parf([X|_]), X == 1.0e-17, write(yes))).
rr_query(par_float_near, rr_parf([0.0|_])).
rr_query(eval_max_partial, rr_evalmax(9223372036854775807)).
rr_query(eval_sum, (rr_evalsum(S), write(S))).
rr_query(par_undo_naf, (L = [X, z|_], G = rr_par(L), \+ call(G), var(X), write(undone))).
rr_query(par_undo_then, (member(L, [[X, z|_], [X|_]]), G = rr_par(L), call(G), write(X))).
rr_query(par_open, (rr_par([X|T]), write(v(X, T)))).
rr_query(par_deep, (rr_par([_, [A|B]|_]), write(v(A, B)))).
rr_query(par_free, (rr_par(L), write(L))).
rr_query(par_vars, (rr_parv([f(A, B), f(C, q)|_]), var(B), write(v(A, C)))).
rr_query(par_mismatch, rr_par([_, [3|_]|_])).
rr_query(par_undo, (L = [X, z|_], ( rr_par(L) -> write(yes) ; var(X), write(undone) ))).

% Queries that fail with parallel_aggregates(true) for a reason of its own, also
% when the result is a free variable. Pinned here, so that a change is seen.
%   nested, fix_sum_body: a predicate that is nothing but a parallel aggregate becomes a
%     native function, which compiled code cannot call.
%   par_vars: two answers of a ParAggregate share their variables.
rr_wrong(parallel, nested).
rr_wrong(parallel, fix_sum_body).
rr_wrong(parallel, par_vars).

% ---------------------------------------------------------------------
% Install, build and run.
% ---------------------------------------------------------------------

rr_all_clauses(Cs) :-
    findall(C, ( rr_clause(C)
               ; rr_query(Name, Body), rr_key(Name, K), C = (K :- Body) ), Cs).

rr_key(Name, K) :- atom_concat(rr_q_, Name, K).

rr_preds(Ps) :-
    rr_all_clauses(Cs),
    findall(user:N/A, ( member(C, Cs), ( C = (H :- _) -> true ; H = C ), functor(H, N, A) ), Ps0),
    sort(Ps0, Ps).

rr_install :-
    rr_preds(Ps),
    forall(member(user:N/A, Ps), ( functor(H, N, A), retractall(user:H) )),
    rr_all_clauses(Cs),
    forall(member(C, Cs), assertz(user:C)).

rr_mode(plain, []).
rr_mode(parallel, [parallel_aggregates(true)]).

rr_machine(value, []).
rr_machine(cells, ['UW_WAM_CELLS'='1']).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(P)]),
            process_wait(P, exit(0)) ), _, fail).

rr_dir(Mode, Dir) :- atom_concat('output/test_wam_rust_aggregate_result_', Mode, Dir).

rr_main("use std::env;
use uw_rr::state::WamState;
use uw_rr::value::Value;
use uw_rr::{shared_wam_program, setup_foreign_predicates};

// Runs each query named on the command line on a machine of its own. The first
// line names the engine, from the runtime's own switch.
fn main() {
    let cells = uw_rr::state::cell_wam::delegate_top_level();
    println!(\"engine={}\", if cells { \"cells\" } else { \"value\" });
    let (code, labels) = shared_wam_program();
    for key in env::args().skip(1) {
        let mut vm = WamState::new(code.clone(), labels.clone());
        setup_foreign_predicates(&mut vm);
        vm.step_limit = 5_000_000;
        vm.pc = *labels.get(&key).expect(\"unknown query\");
        print!(\"{} [\", key);
        let ok = vm.run();
        println!(\"] {}\", ok);
    }
    for (label, open) in [(\"rr_list/1\", 7), (\"rr_list/1\", 2), (\"rr_par/1\", 7)] {
        direct(label, open);
    }
}

// A query that is called by its label, with [X, second, Z] as its argument, and
// what X and Z hold afterwards. Nothing is left to backtrack to on a failure.
fn direct(label: &str, second: i64) {
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels.clone());
    setup_foreign_predicates(&mut vm);
    let x = Value::Unbound(\"X\".to_string().into());
    let z = Value::Unbound(\"Z\".to_string().into());
    vm.set_reg_str(\"A1\", Value::list(vec![x.clone(), Value::Integer(second), z.clone()]));
    vm.pc = labels[label];
    let ok = vm.run();
    let free = |v: &Value| matches!(vm.deref_var(v), Value::Unbound(_));
    println!(\"direct {} {}: {} X free {} Z free {}\", label, second, ok, free(&x), free(&z));
}
").

:- dynamic rr_output/3.   % Mode, Machine, Lines

rr_build(Mode) :-
    rr_mode(Mode, Extra),
    rr_dir(Mode, Dir),
    rr_clean(Dir),
    rr_preds(Ps),
    once(write_wam_rust_project(Ps, [module_name(uw_rr), no_kernels(true)|Extra], Dir)),
    atom_concat(Dir, '/src/main.rs', Main),
    rr_main(Src),
    setup_call_cleanup(open(Main, write, S), write(S, Src), close(S)),
    rr_process(cargo, [build, '--offline', '-q'], Dir, [], _, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_build_failed(Mode, Status, Err))
    ).

rr_clean(Dir) :- ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

rr_process(Exe, Args, Dir, Env, Out, Err, Status) :-
    tmp_file(rr_err, ErrFile),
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

%% rr_answers(+Mode, +Machine, -Lines): one line for each query.
rr_answers(Mode, Machine, Lines) :-
    rr_output(Mode, Machine, Lines), !.
rr_answers(Mode, Machine, Lines) :-
    rr_machine(Machine, Env),
    rr_dir(Mode, Dir),
    findall(A, ( rr_query(Name, _), rr_key(Name, K), atom_concat(K, '/0', A) ), Keys),
    rr_process(cargo, [run, '--offline', '-q', '--bin', bench, '--'|Keys], Dir, Env, Out, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_run_failed(Mode, Machine, Status, Err))
    ),
    split_string(Out, " ", "", Parts),        % the runtime writes [1, 2], SWI [1,2]
    atomic_list_concat(Parts, Text),
    split_string(Text, "\n", "\n", Lines),
    format(string(Engine), "engine=~w", [Machine]),
    (   Lines = [Engine|_] -> true ; throw(wrong_engine(Machine, Lines)) ),
    assertz(rr_output(Mode, Machine, Lines)).

rr_swi(Name, Line) :-
    rr_key(Name, K),
    with_output_to(string(Out), ( catch(user:K, _, fail) -> R = true ; R = false )),
    format(string(Line), "~w/0[~w]~w", [K, Out, R]).

rr_expected(Mode, Name, Line) :-
    rr_wrong(Mode, Name), !,
    rr_key(Name, K),
    format(string(Line), "~w/0[]false", [K]).
rr_expected(_, Name, Line) :-
    rr_swi(Name, Line).

test_wam_rust_aggregate_result :-
    run_tests(wam_rust_aggregate_result).

:- begin_tests(wam_rust_aggregate_result,
               [ condition(cargo_available),
                 setup(( retractall(rr_output(_, _, _)), rr_install,
                         forall(rr_mode(M, _), rr_build(M)) )),
                 cleanup(forall(( rr_mode(M, _), rr_dir(M, D) ), rr_clean(D))) ]).

test(answers_as_swi, [forall(( rr_mode(Mode, _), rr_machine(Machine, _), rr_query(Name, _) )),
                      true(Got == Expected)]) :-
    rr_expected(Mode, Name, Expected),
    rr_answers(Mode, Machine, Lines),
    rr_key(Name, K),
    atom_concat(K, '/0[', Prefix),
    (   member(Got, Lines), string_concat(Prefix, _, Got) -> true ; Got = none ).

% A failed query leaves nothing bound, also when it has no choice point to go
% back to (the vm's own bindings, after a call by label).
test(direct_query, [forall(( rr_mode(Mode, _), rr_machine(Machine, _) )),
                    true(Got == [ "directrr_list/17:falseXfreetrueZfreetrue",
                                  "directrr_list/12:trueXfreefalseZfreefalse",
                                  "directrr_par/17:falseXfreetrueZfreetrue" ])]) :-
    rr_answers(Mode, Machine, Lines),
    findall(L, ( member(L, Lines), string_concat("direct", _, L) ), Got).

% The parallel project must run ParAggregate, the plain one must not.
test(parallel_instruction, true(Modes == [parallel])) :-
    findall(Mode, ( rr_mode(Mode, _), rr_dir(Mode, Dir),
                    atom_concat(Dir, '/src/lib.rs', Lib),
                    read_file_to_string(Lib, Src, []),
                    once(sub_string(Src, _, _, _, "Instruction::ParAggregate(")) ), Modes).

:- end_tests(wam_rust_aggregate_result).
