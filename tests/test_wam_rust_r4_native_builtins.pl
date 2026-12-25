% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_r4_native_builtins.pl
%
% SWI-Prolog comparison harness for R4 of the heap-cell rewrite (native hot
% builtins on cells, docs/reports/wam_rust_r4_native_builtins.md, ledger row
% D151). Each program exercises builtins that the heap-cell machine now
% answers natively (member/2 and its redo, memberchk/2, is/2 and the
% comparisons, ==/2, compare/3, the sort family, append/3, reverse/2,
% length/2, nth0/nth1, last/2, the sum_list family, the type tests,
% functor/3, arg/3, =../2, copy_term/2 and the text builtins), in cases where
% today's runtime agrees with SWI-Prolog. The programs are compiled with
% write_wam_rust_project/3 (interpreter mode) and each driver
%     bb_drv_<name> :- Setup, ( Query, write(Out), nl, fail ; true ).
% runs by its WAM label twice, on the Value machine and on the heap-cell
% machine (UW_WAM_CELLS=1); stdout and the success flag must equal SWI's.
% The machinery is the one of tests/test_wam_rust_bugfix_batch_1.pl.
%
%   LANG=C.UTF-8 swipl -q -g run_tests -t halt tests/test_wam_rust_r4_native_builtins.pl

:- module(test_wam_rust_r4_native_builtins,
          [test_wam_rust_r4_native_builtins/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(filesex), [make_directory_path/1,
                                 delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Programs. bb_program(Name, Item, Query, Out, Setup); clauses by program
% (bb_clause/2), all compiled into one crate.
% ---------------------------------------------------------------------

:- discontiguous bb_program/5, bb_clause/2.
:- dynamic bb_dynamic/1.

% member/2 with its redo, memberchk/2.
bb_program(mem_enum, member, mem_enum(L), L, true).
bb_clause(mem_enum, (mem_enum(L) :- findall(X, member(X, [c, a, b]), L))).
bb_program(mem_pat, member, mem_pat(V), V, true).
bb_clause(mem_pat, (mem_pat(V) :- member(k-V, [a-1, k-2, b-3, k-4]))).
bb_program(mem_back, member, mem_back(X), X, true).
bb_clause(mem_back, (mem_back(X) :- member(X, [1, 2, 3, 4]), X > 2)).
bb_program(mem_partial, member, mem_partial(R), R, true).
bb_clause(mem_partial, (mem_partial(R) :- ( member(z, [a, b]) -> R = yes ; R = no ))).
bb_program(memchk, memberchk, memchk(X), X, true).
bb_clause(memchk, (memchk(X) :- memberchk(X-1, [a-0, b-1, c-1]))).
bb_program(mem_cut, member, mem_cut(L), L, true).
bb_clause(mem_cut, (mem_cut(L) :- findall(X, (member(X, [p, q, r]), !), L))).

% Arithmetic (integer results and non-whole floats agree with SWI).
bb_program(arith, is, arith(L), L, true).
bb_clause(arith, (arith(L) :- A is 7 * 6, B is 7 / 2, C is 17 mod 5, D is -7 // 2,
                              E is 2 ** 3, F is abs(-4) + 1, G is -(3), H is 10 - 2 * 3,
                              I is -17 mod 5, L = [A, B, C, D, E, F, G, H, I])).
bb_program(arith_cmp, compare, arith_cmp(L), L, true).
bb_clause(arith_cmp, (arith_cmp(L) :- findall(X, (member(X, [1, 5, 3, 7]), X > 2, X =< 6, X =\= 4, X >= 3), L))).
bb_program(arith_eq, compare, arith_eq(R), R, true).
bb_clause(arith_eq, (arith_eq(R) :- ( 6 =:= 2 * 3, 1 < 2, \+ 2 < 1 -> R = yes ; R = no ))).
bb_program(arith_fail, is, arith_fail(R), R, true).
bb_clause(arith_fail, (arith_fail(R) :- ( 5 is 2 + 2 -> R = yes ; R = no ))).

% Identity and standard order.
bb_program(ident, identity, ident(L), L, true).
bb_clause(ident, (ident(L) :- X = f(a), findall(R, (member(Y, [f(a), f(b), g(a)]), ( Y == X -> R = same ; R = diff )), L))).
bb_program(order, order, order(L), L, true).
bb_clause(order, (order(L) :- findall(O, (member(A-B, [1-2, b-a, f(a)-f(b), f(a, b)-g(a), x-1, 2-2]), compare(O, A, B)), L))).
bb_program(order_ops, order, order_ops(R), R, true).
bb_clause(order_ops, (order_ops(R) :- ( a @< b, f(b) @> f(a), 1 @=< 1, z @>= y, a \== b -> R = ok ; R = bad ))).

% The sort family.
bb_program(sorts, sort, sorts(L), L, true).
bb_clause(sorts, (sorts([S, M, D, E]) :- sort([c, a, b, a], S), msort([c, a, b, a], M), sort(0, @>=, [1, 3, 2, 3], D), sort([], E))).
bb_program(keysorts, sort, keysorts(L), L, true).
bb_clause(keysorts, (keysorts([K, V]) :- keysort([b-1, a-2, b-0], S), pairs_keys_values(S, K, V))).
bb_program(sort4, sort, sort4(L), L, true).
bb_clause(sort4, (sort4([K1, K2]) :- sort(1, @<, [f(b, 1), f(a, 2), f(b, 3)], S1), findall(X, member(f(X, _), S1), K1),
                                    sort(2, @>=, [f(b, 1), f(a, 2), f(b, 3)], S2), findall(Y, member(f(_, Y), S2), K2))).
bb_program(to_set, sort, to_set(S), S, true).
bb_clause(to_set, (to_set(S) :- list_to_set([a, b, a, c, b], S))).

% A list among other compounds of arity 2: ordered by functor name ('[|]'),
% never equal to them, so sort/2 keeps every element.
bb_program(order_lists, compare, order_lists(L), L, true).
bb_clause(order_lists, (order_lists(L) :-
    T = [X|_],
    findall(O, (member(p(A, B), [p([a], h(a, 2)), p(h(a, 2), [a]), p([a], 'Z'(a, 2)), p('Z'(a, 2), [a]), p([a, b], h(a, 2)),
                                 p([a], f(a)), p([a], f(a, b, c)), p(T, h(a, 2)), p([a|b], h(a, 2)), p([a|b], [a]), p([[a]], [h(a, 2)]),
                                 p(k([a], 1), k(h(a, 2), 0)), p([], h(a, 2)), p([], [a]), p([a], [a])]),
                compare(O, A, B)), L),
    var(X))).
bb_program(order_lists_ops, compare, order_lists_ops(L), L, true).
bb_clause(order_lists_ops, (order_lists_ops(L) :-
    findall(N, (member(q(N, A, B), [q(1, [a], h(a, 2)), q(2, h(a, 2), [a]), q(3, [a], 'Z'(a, 2)), q(4, [a], [a])]), A @< B), L1),
    findall(N, (member(q(N, A, B), [q(1, [a], h(a, 2)), q(2, h(a, 2), [a]), q(3, [a], 'Z'(a, 2)), q(4, [a], [a])]), A @>= B), L2),
    L = [L1, L2])).
bb_program(sorts_lists, sort, sorts_lists(L), L, true).
bb_clause(sorts_lists, (sorts_lists([S, M, D, R]) :-
    Ts = [h(b, 1), [a], h(a, 2), 'Z'(a, 1), [a, b], z(a, 1), [a], f(x), t(1, 2, 3), [[a]], [h(a, 1)]],
    sort(Ts, S), msort(Ts, M), sort(0, @>=, Ts, D), predsort(compare, S, R))).
bb_program(sort_two, sort, sort_two(L), L, true).
bb_clause(sort_two, (sort_two([A, B, N]) :- sort([[a], h(a, 2)], A), sort([h(a, 2), [a]], B), length(A, N))).
bb_program(keyed_lists, sort, keyed_lists(L), L, true).
bb_clause(keyed_lists, (keyed_lists([V, K, U]) :-
    keysort([h(a, 2)-1, [b]-2, h(a, 2)-3, [a]-4, [b]-5, 'Z'(a, 2)-6], S), pairs_values(S, V),
    sort(1, @<, [r(h(a, 2), 1), r([b], 2), r(h(a, 2), 3), r([a], 4)], S1), findall(X, member(r(_, X), S1), K),
    list_to_set([[a], h(a, 2), [a]], U))).
bb_program(setof_lists, sort, setof_lists(L), L, true).
bb_clause(setof_lists, (setof_lists(L) :- setof(X, member(X, [h(b, 1), [a], h(a, 2), [a]]), L))).

% List builtins.
bb_program(apps, append, apps(L), L, true).
bb_clause(apps, (apps([A, B, C]) :- append([a], [b, c], A), append(B, [c], [a, b, c]), append([a], C, [a, b]))).
bb_program(revlen, reverse, revlen(L), L, true).
bb_clause(revlen, (revlen([R, N, M, K]) :- reverse([a, b, c], R), length([x, y, z], N), length(T, 2), T = [p, q], M = T, length([], K))).
bb_program(nths, nth, nths(L), L, true).
bb_clause(nths, (nths([A, B, Is, Ps]) :- nth0(1, [a, b, c], A), nth1(1, [a, b, c], B), findall(I, nth1(I, [a, b, a], a), Is),
                                        findall(P, nth0(P, [x, y], _), Ps))).
bb_program(lasts, last, lasts(L), L, true).
bb_clause(lasts, (lasts([A, S, Mx, Mn]) :- last([1, 2, 3], A), sum_list([1, 2, 3], S), max_list([4, 9, 2], Mx), min_list([4, 9, 2], Mn))).

% Type tests.
bb_program(types, type, types(L), L, true).
bb_clause(types, (types(L) :- findall(T-N, (member(T, [atom, integer, number, atomic, compound, is_list, var, nonvar]),
                                             aggregate_all(count, (member(X, [a, 1, f(x), [a], b, foo]), G =.. [T, X], call(G)), N)), Ps),
                              pairs_values(Ps, L))).

% Term construction and inspection.
bb_program(terms, functor, terms(L), L, true).
bb_clause(terms, (terms([N, A, X, U, T2, Z]) :- functor(f(a, b), N, A), arg(2, f(a, b), X), f(a, b) =.. U,
                                             functor(T, g, 2), arg(1, T, 1), arg(2, T, 2), T =.. T2,
                                             copy_term(f(P, Q, P), C), C = f(1, 2, Z), var(Q))).
bb_program(univ_build, functor, univ_build(T), T, true).
bb_clause(univ_build, (univ_build(T) :- T =.. [h, 1, 2])).

% Text builtins.
bb_program(texts, text, texts(L), L, true).
bb_clause(texts, (texts([C, N, Len, Cs, Ch, S]) :- atom_concat(abc, def, C), number_string(N, "42"), atom_length(hello, Len),
                                                atom_codes(hi, Cs), atom_chars(hi, Ch), atom_string(xyz, S))).
bb_program(concat_split, text, concat_split(L), L, true).
bb_clause(concat_split, (concat_split(L) :- findall(X, atom_concat(X, _, abc), L))).
bb_program(concat_suffix, text, concat_suffix(R), R, true).
bb_clause(concat_suffix, (concat_suffix(R) :- atom_concat('d:', R, 'd:1:2'))).
bb_program(splits, text, splits(P), P, true).
bb_clause(splits, (splits(P) :- split_string("a.b.c", ".", "", P))).

% A ball thrown inside a control construct of a meta-called goal reaches the
% catch/3 around it: the else branch, the right disjunct and the `\+` around
% it must not run, and no ball may stay pending after the recovery.
bb_program(throw_ite, throw, throw_ite(R), R, true).
bb_clause(throw_ite, (throw_ite(R) :- catch(call((throw(a) -> true ; R = else)), E, R = caught(E)))).
bb_program(throw_disj, throw, throw_disj(R), R, true).
bb_clause(throw_disj, (throw_disj(R) :- catch(call((throw(a) ; R = right)), E, R = caught(E)))).
bb_program(throw_not, throw, throw_not(R), R, true).
bb_clause(throw_not, (throw_not(R) :- catch((\+ throw(b)), E, true), ( var(E) -> R = none ; R = E ))).
bb_program(throw_pending, throw, throw_pending(L), L, true).
bb_clause(throw_pending, (throw_pending(L) :- findall(X, throw_pending_(X), L))).
bb_clause(throw_pending, (throw_pending_(X) :- catch(call((throw(a) ; true)), _, true), member(X, [1, 2, 3]))).
bb_clause(throw_pending, (throw_pending_(9))).

% ---------------------------------------------------------------------
% Installation
% ---------------------------------------------------------------------

bb_driver_name(Name, D) :- atom_concat(bb_drv_, Name, D).

bb_clause_head(Clause, F/A) :-
    ( Clause = (H :- _) -> true ; H = Clause ),
    functor(H, F, A).

bb_program_pis(PIs) :-
    findall(PI, (bb_clause(_, C), bb_clause_head(C, PI)), PIs0),
    findall(D/0, (bb_program(N, _, _, _, _), bb_driver_name(N, D)), PIs1),
    append(PIs0, PIs1, PIs2),
    sort(PIs2, PIs).

install_bb_programs :-
    bb_program_pis(PIs),
    forall(member(F/A, PIs),
           ( functor(H, F, A), catch(retractall(user:H), _, true) )),
    forall(bb_dynamic(F/A),
           ( functor(H, F, A),
             catch(retractall(user:H), _, true),
             dynamic(user:F/A) )),
    forall(bb_clause(_, C), assertz(user:C)),
    forall(bb_program(N, _, Q, Out, Setup),
           ( bb_driver_name(N, D),
             assertz(user:(D :- Setup, ( Q, write(Out), nl, fail ; true ))) )).


bb_rust_preds(Preds) :-
    bb_program_pis(PIs),
    findall(user:PI, member(PI, PIs), Preds).

% ---------------------------------------------------------------------
% SWI oracle
% ---------------------------------------------------------------------

bb_reset_dynamic :-
    forall(bb_dynamic(F/A),
           ( functor(H, F, A), catch(retractall(user:H), _, true) )).

%% swi_all(+Name, -Out, -Ok)
swi_all(Name, Out, Ok) :-
    bb_reset_dynamic,
    bb_driver_name(Name, D),
    with_output_to(string(Raw),
                   ( catch(user:D, _, fail) -> Ok = true ; Ok = false )),
    normalize_output(Raw, Out).

%% swi_once(+Name, -Out)
swi_once(Name, Out) :-
    bb_reset_dynamic,
    bb_program(Name, _, Q, O, Setup),
    with_output_to(string(Raw),
                   catch(( call(user:Setup), call(user:Q) -> write(O), nl ; true ),
                         _, true)),
    normalize_output(Raw, Out).

normalize_output(Raw, Out) :-
    split_string(Raw, "\n", "\r", Lines0),
    exclude(==(""), Lines0, Lines),
    atomic_list_concat(Lines, "\n", Joined),
    split_string(Joined, " \t", "", Parts),
    atomic_list_concat(Parts, '', Out).

% ---------------------------------------------------------------------
% Rust builds
% ---------------------------------------------------------------------

cargo_available :-
    catch(
        ( process_create(path(cargo), ['--version'],
                         [stdout(null), stderr(null), process(Pid)]),
          process_wait(Pid, exit(0)) ),
        _, fail).

%% bb_mode(?Mode, ?EmitOpts, ?CargoFeatureArgs, ?Dir)
%  functions_nodef shares the functions crate (same generated source) and
%  builds it into a second target dir without default features.
bb_mode(interpreter, [emit_mode(interpreter)], '',
        'output/rust_wam_r4_native_builtins').

bb_target_dir(_, 'target').

:- dynamic bb_built/1.
:- dynamic bb_generated/1.

bb_generate(Dir, EmitOpts) :-
    (   bb_generated(Dir)
    ->  true
    ;   ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
        make_directory_path(Dir),
        install_bb_programs,
        bb_rust_preds(Preds),
        append([module_name('bbprobe'), wam_fallback(true)], EmitOpts, Opts),
        write_wam_rust_project(Preds, Opts, Dir),
        write_bb_driver(Dir),
        assertz(bb_generated(Dir))
    ).

%% bb_ensure_built(+Mode)
bb_ensure_built(Mode) :-
    (   bb_built(Mode)
    ->  true
    ;   bb_mode(Mode, EmitOpts, Feats, Dir),
        bb_generate(Dir, EmitOpts),
        bb_target_dir(Mode, TD),
        format(atom(Cmd),
               'cd ~w && CARGO_TARGET_DIR=~w cargo build ~w --bin bb_probe 2>&1',
               [Dir, TD, Feats]),
        process_create(path(sh), ['-c', Cmd],
                       [stdout(pipe(Out)), stderr(std), process(Pid)]),
        read_string(Out, _, OutStr), close(Out),
        process_wait(Pid, Status),
        (   Status == exit(0)
        ->  assertz(bb_built(Mode))
        ;   format(user_error, "~n[cargo build output, ~w]~n~w~n", [Mode, OutStr]),
            throw(bb_build_failed(Mode, Status))
        )
    ).

bb_bin(Mode, Bin) :-
    bb_mode(Mode, _, _, Dir),
    bb_target_dir(Mode, TD),
    format(atom(Bin), '~w/~w/debug/bb_probe', [Dir, TD]).

write_bb_driver(Dir) :-
    atomic_list_concat([Dir, '/src/bin/bb_probe'], BinDir),
    make_directory_path(BinDir),
    atomic_list_concat([BinDir, '/main.rs'], Path),
    bb_driver_source(Head, Tail),
    ArmsText = '',
    setup_call_cleanup(open(Path, write, S),
                       format(S, '~w~w~w', [Head, ArmsText, Tail]),
                       close(S)).

bb_driver_source(
"// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (s243a)
//
// bb_probe: run a 0-arity driver predicate by its WAM label (program output
// comes from the compiled write/1), or call a LOWERED function directly with
// the query arguments (`--lowered fn arg..`, `_` = the output variable).
#![allow(unused_imports, dead_code, unused_mut, unused_variables)]
use bbprobe::state::WamState;
use bbprobe::value::Value;
use bbprobe::{setup_foreign_predicates, shared_wam_program};

const OUT: &str = \"_bb_out\";

fn parse_arg(s: &str) -> Value {
    if s == \"_\" {
        Value::Unbound(OUT.into())
    } else if let Ok(n) = s.parse::<i64>() {
        Value::Integer(n)
    } else if s == \"[]\" {
        Value::Atom(\"[]\".into())
    } else {
        Value::Atom(s.into())
    }
}

fn run_lowered(vm: &mut WamState, f: fn(&mut WamState) -> bool, args: &[String]) {
    vm.reset_query();
    vm.cp = 0;
    for (i, a) in args.iter().enumerate() {
        vm.set_reg(&format!(\"A{}\", i + 1), parse_arg(a));
    }
    let out_reg = args.iter().position(|a| a == \"_\").map(|i| format!(\"A{}\", i + 1));
    if f(vm) {
        match out_reg {
            None => println!(\"yes\"),
            Some(r) => {
                let bound = vm.deref_heap(&Value::Unbound(OUT.into()));
                let out = if bound.is_unbound() {
                    vm.get_reg(&r).map(|v| vm.deref_heap(&v)).unwrap_or(bound)
                } else {
                    bound
                };
                println!(\"{}\", out);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels);
    setup_foreign_predicates(&mut vm);

    if args.get(1).map(|s| s.as_str()) == Some(\"--lowered\") {
        let key = args.get(2).cloned().unwrap_or_default();
        let rest: Vec<String> = args.iter().skip(3).cloned().collect();
        match key.as_str() {
",
"            other => { eprintln!(\"NO_LOWERED {}\", other); std::process::exit(3); }
        }
        return;
    }

    let key = match args.get(1) {
        Some(k) => k.clone(),
        None => { eprintln!(\"usage: bb_probe <pred/arity>\"); std::process::exit(2); }
    };
    let target = match vm.labels.get(&key) {
        Some(pc) => *pc,
        None => { eprintln!(\"NO_LABEL {}\", key); std::process::exit(3); }
    };
    vm.reset_query();
    vm.cp = 0;
    vm.pc = target;
    let ok = vm.run();
    eprintln!(\"run={}\", ok);
}
").

%% bb_run(+Mode, +Machine, +Args, -Out, -Err)
%  Machine `cells` runs the driver on the heap-cell machine (UW_WAM_CELLS=1,
%  which delegates WamState::run to CellWam), `value` on the Value machine.
%  Each run is capped at 120 s.
bb_run(Mode, Machine, Args, Out, Err) :-
    bb_bin(Mode, Bin),
    (   Machine == cells
    ->  Env = ['UW_WAM_CELLS'='1']
    ;   Env = []
    ),
    process_create(path(timeout), ['120', Bin|Args],
                   [stdin(pipe(I)), stdout(pipe(O)), stderr(pipe(E)), process(Pid),
                    environment(Env)]),
    close(I),
    read_string(O, _, S1), read_string(E, _, S2),
    close(O), close(E),
    process_wait(Pid, _),
    normalize_output(S1, Out),
    Err = S2.

%% rust_all(+Machine, +Name, -Out, -Ok)
rust_all(Machine, Name, Out, Ok) :-
    bb_driver_name(Name, D),
    format(atom(Key), '~w/0', [D]),
    bb_run(interpreter, Machine, [Key], Out, Err),
    (   sub_string(Err, _, _, _, "run=true") -> Ok = true
    ;   sub_string(Err, _, _, _, "run=false") -> Ok = false
    ;   Ok = crashed(Err)
    ).

check_all(Machine, Name) :-
    bb_ensure_built(interpreter),
    swi_all(Name, SOut, SOk),
    rust_all(Machine, Name, ROut, ROk),
    (   SOut == ROut, SOk == ROk
    ->  true
    ;   format(user_error,
               'R4 DIVERGENCE [~w] ~w~n  swi : ~q run=~w~n  rust: ~q run=~w~n',
               [Machine, Name, SOut, SOk, ROut, ROk]),
        fail
    ).

test_wam_rust_r4_native_builtins :-
    run_tests(wam_rust_r4_native_builtins).

:- begin_tests(wam_rust_r4_native_builtins, [condition(cargo_available),
                                             setup(install_bb_programs)]).

test(all_solutions_match_swi,
     [forall(( member(Machine, [value, cells]), bb_program(Name, _, _, _, _) ))]) :-
    once(check_all(Machine, Name)).

:- end_tests(wam_rust_r4_native_builtins).
