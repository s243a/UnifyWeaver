% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_register_limits.pl
%
% D160 (docs/reports/wam_rust_register_limits.md): the register limits of the
% Rust WAM. The flat register file has X1..X100 on the heap-cell machine and
% X1..X500 on the `Value` machine, and A1..A200 on both. The generator must
%   * refuse a predicate that fits neither machine,
%   * send a program that only fits the `Value` machine there, also with
%     UW_WAM_CELLS=1, and
%   * keep a template's scratch registers clear of the clause's own.
%
% The crates are compiled with write_wam_rust_project/3 in both emit modes.
% `fits` uses X100 (the last cell register), `over` uses X500 (the last
% `Value` register). Every driver runs with and without UW_WAM_CELLS=1 and
% must print what SWI-Prolog prints.
%
%   LANG=C.UTF-8 swipl -q -g run_tests -t halt tests/test_wam_rust_register_limits.pl

:- module(test_wam_rust_register_limits, [test_wam_rust_register_limits/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(aggregate)).
:- use_module(library(filesex), [make_directory_path/1,
                                 delete_directory_and_contents/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam/3]).
:- use_module('../src/unifyweaver/targets/wam_rust_reg',
              [rust_wam_fit_registers/3, rust_wam_max_x/2]).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Terms
% ---------------------------------------------------------------------

%% nested(+N, -T): a list of N compounds. `V = T` needs X(2*N + 1).
nested(N, T) :- findall(f(I), between(1, N, I), T).

%% template(+N, +X, +Xs, -T, -G): N compounds, each with a variable of its
%% own, and a goal that binds X to a member of Xs after it has built N // 3
%% compounds. The clause then needs about X(5*N/3), next to 2*N scratch
%% registers for the template: the template's variables are in Y registers,
%% and the X registers are numbered above those.
template(N, X, Xs, [X|T], (V = L, member(X, Xs), V = [_|_])) :-
    numlist(1, N, Is),
    findall(f(I, _), member(I, Is), T),
    K is N // 3,
    nested(K, L).

%% wide(+N, -Args)
wide(N, Args) :- numlist(1, N, Args).

% ---------------------------------------------------------------------
% Programs. rl_program(Crate, Name, Clauses): the query is Name(R), all
% solutions printed.
% ---------------------------------------------------------------------

rl_program(fits, Name, Cs) :- rl_shape(49, Name, Cs).
rl_program(fits, x100, [(x100(T) :- T = g(L))]) :- nested(49, L).
rl_program(fits, tmpl_24, [(tmpl_24(R) :- findall(T, G, R))]) :-
    template(24, _, [1, 2], T, G).
rl_program(fits, args_100, Cs) :- rl_args(100, args_100, Cs).
% Between 100 and 200 arguments a clause fits while it leaves X1.. alone. The
% first clause fails on its last argument, so the choice point must save them.
rl_program(fits, args_150, [(args_150(R) :- Q, R = second), Q1, Q]) :-
    wide(150, Is), append(Is0, [_], Is), append(Is0, [none], Is1),
    Q =.. [args_150_q|Is], Q1 =.. [args_150_q|Is1].
rl_program(over, Name, Cs) :- rl_shape(50, Name, Cs).
rl_program(over, Name, Cs) :- rl_shape(120, Name, Cs).
rl_program(over, x500, [(x500(T) :- T = g(L))]) :- nested(249, L).
% The template's scratch registers used to meet the clause's X registers here
% (N = 45), or wrap round (N = 60).
rl_program(over, Name, [(H :- findall(T, G, R))]) :-
    member(N, [30, 45, 60, 120]),
    template(N, _, [1, 2], T, G),
    atom_concat(tmpl_, N, Name),
    H =.. [Name, R].
% The same, with a negation in the goal that runs another large clause.
rl_program(over, neg_120, [(neg_120(R) :- findall(T, (G, \+ \+ neg_big(X)), R)),
                           (neg_big(X) :- X > 0, V = L, length(V, 120))]) :-
    template(120, X, [1, 2], T, G),
    nested(120, L).

% findall/4, forall/2, bagof/3 and setof/3 called as goals exist on cells only
% (D158). After the fallback they must raise existence_error.
rl_program(Crate, Name, [(H :- catch(( G, R = V ), error(E, _), R = E))]) :-
    rl_meta(Crate, Name, G, V),
    H =.. [Name, R].

rl_meta(Crate, Name, G, V) :-
    member(Crate, [fits, over]),
    member(Base-G-V, [meta_findall4-call(findall, X, member(X, [a, b]), L, [c])-L,
                      meta_forall-call(forall, member(X, [1, 2]), X > 0)-yes,
                      meta_bagof-call(bagof, X, member(X, [b, a]), L)-L,
                      meta_setof-call(setof, X, member(X, [b, a, b]), L)-L]),
    format(atom(Name), '~w_~w', [Base, Crate]).

%% rl_shape(+N, -Name, -Clauses): the shapes a large term comes in.
rl_shape(N, Name, [(H :- T = L)]) :-
    nested(N, L), atom_concat(body_, N, Name), H =.. [Name, T].
rl_shape(N, Name, [H]) :-
    nested(N, L), atom_concat(head_, N, Name), H =.. [Name, L].
rl_shape(N, Name, [(H :- Q), (QH :- length(A, K), nth0(3, A, E), last(A, Z), R = r(K, E, Z))]) :-
    nested(N, L0), N1 is N - 1, length(L, N1), append(L, _, L0),
    atom_concat(call_, N, Name), atom_concat(callee_, N, Callee),
    H =.. [Name, R1], Q =.. [Callee, L, R1], QH =.. [Callee, A, R].
rl_shape(N, Name, [(H :- V = L, member(X, [1, 2, 3]), W = V)]) :-
    N1 is N - 5, nested(N1, L), atom_concat(redo_, N, Name),
    H =.. [Name, r(X, V, W)].
rl_shape(N, Name, [(H :- V = L, U = g(V), ( X = 1 ; X = 2 ), ( X > 1 -> W = U ; W = small ))]) :-
    N1 is N - 5, nested(N1, L), atom_concat(ite_, N, Name),
    H =.. [Name, r(X, W)].

rl_args(N, Name, [(H :- Q), QH]) :-
    wide(N, Is), atom_concat(Name, '_q', Callee),
    length(Vs, N), nth1(N, Vs, Last), nth1(1, Vs, First),
    append(Is0, [_], Is), length(Vs0, N), append(Vs1, [r(First, Mid, Prev)], Vs0),
    append(Vs1, _, Vs), N1 is N - 1, nth1(N1, Vs, Prev), nth1(50, Vs, Mid),
    Last = _,
    H =.. [Name, R], append(Is0, [R], As),
    Q =.. [Callee|As], QH =.. [Callee|Vs0].

rl_names(Crate, Names) :-
    findall(N, rl_program(Crate, N, _), Names).

rl_driver_name(Name, D) :- atom_concat(rl_drv_, Name, D).

% ---------------------------------------------------------------------
% SWI side
% ---------------------------------------------------------------------

rl_install(Crate, Preds) :-
    findall(PIs,
            ( rl_program(Crate, Name, Cs0),
              rl_driver_name(Name, D),
              G =.. [Name, R],
              Cs = [(D :- ( G, write(R), nl, fail ; true ))|Cs0],
              findall(F/A, ( member(C, Cs), ( C = (H :- _) -> true ; H = C ),
                             functor(H, F, A) ), PIs0),
              sort(PIs0, PIs),
              forall(member(F/A, PIs), ( functor(H, F, A), retractall(user:H) )),
              forall(member(C, Cs), assertz(user:C)) ),
            PIss),
    append(PIss, PIs1),
    findall(user:PI, member(PI, PIs1), Preds).

swi_output(Name, Out) :-
    rl_driver_name(Name, D),
    with_output_to(string(Raw), call(user:D)),
    normalize_output(Raw, Out).

%  The two sides print spaces and variable names differently. Variables are
%  numbered by first occurrence, so the output keeps which ones are the same.
normalize_output(Raw, Out) :-
    string_chars(Raw, Cs0),
    normalize_chars(Cs0, [], Parts),
    atomic_list_concat(Parts, S),
    atom_string(S, Out).

normalize_chars([], _, []).
normalize_chars(['_'|Cs0], Seen0, [V|Ps]) :-
    csym_run(Cs0, Name, Cs1), Name \== [], !,
    (   nth1(I, Seen0, Name0), Name0 == Name
    ->  Seen = Seen0
    ;   append(Seen0, [Name], Seen), length(Seen, I)
    ),
    format(atom(V), '_V~w', [I]),
    normalize_chars(Cs1, Seen, Ps).
normalize_chars([C|Cs0], Seen, Ps) :- memberchk(C, [' ', '\t', '\r']), !,
    normalize_chars(Cs0, Seen, Ps).
normalize_chars([C|Cs0], Seen, [Word|Ps]) :- csym_run([C|Cs0], Run, Cs1), Run \== [], !,
    atomic_list_concat(Run, Word),
    normalize_chars(Cs1, Seen, Ps).
normalize_chars([C|Cs0], Seen, [C|Ps]) :-
    normalize_chars(Cs0, Seen, Ps).

csym_run([C|Cs0], [C|Run], Cs) :- char_type(C, csym), !, csym_run(Cs0, Run, Cs).
csym_run(Cs, [], Cs).

% ---------------------------------------------------------------------
% Rust builds
% ---------------------------------------------------------------------

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ),
          _, fail).

:- dynamic rl_built/2.

rl_dir(Crate, Mode, Dir) :-
    format(atom(Dir), 'output/rust_wam_register_limits_~w_~w', [Crate, Mode]).

rl_ensure_built(Crate, Mode) :-
    (   rl_built(Crate, Mode)
    ->  true
    ;   rl_dir(Crate, Mode, Dir),
        ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
        make_directory_path(Dir),
        rl_install(Crate, Preds),
        write_wam_rust_project(Preds,
                               [module_name('rlprobe'), wam_fallback(true),
                                emit_mode(Mode)], Dir),
        rl_write_driver(Dir),
        format(atom(Cmd),
               'cd ~w && CARGO_TARGET_DIR=target cargo build --bin rl_probe 2>&1', [Dir]),
        process_create(path(sh), ['-c', Cmd],
                       [stdout(pipe(Out)), stderr(std), process(Pid)]),
        read_string(Out, _, OutStr), close(Out),
        process_wait(Pid, Status),
        (   Status == exit(0)
        ->  assertz(rl_built(Crate, Mode))
        ;   format(user_error, "~n[cargo build output, ~w ~w]~n~w~n",
                   [Crate, Mode, OutStr]),
            throw(rl_build_failed(Crate, Mode, Status))
        )
    ).

rl_write_driver(Dir) :-
    atomic_list_concat([Dir, '/src/bin/rl_probe'], BinDir),
    make_directory_path(BinDir),
    atomic_list_concat([BinDir, '/main.rs'], Path),
    rl_driver_source(Src),
    setup_call_cleanup(open(Path, write, S), write(S, Src), close(S)).

rl_driver_source(
"// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (s243a)
//
// rl_probe: run a 0-arity driver predicate by its WAM label.
use rlprobe::state::WamState;
use rlprobe::{setup_foreign_predicates, shared_wam_program};

fn main() {
    // Every key is run in turn, so one process has several top-level runs.
    let keys: Vec<String> = std::env::args().skip(1).collect();
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels);
    setup_foreign_predicates(&mut vm);
    for key in keys {
        let target = *vm.labels.get(&key).expect(\"label\");
        vm.reset_query();
        vm.cp = 0;
        vm.pc = target;
        let ok = vm.run();
        eprintln!(\"run={}\", ok);
    }
}
").

%% rl_run(+Crate, +Mode, +Machine, +Names, -Out, -Err, -Status)
rl_run(Crate, Mode, Machine, Names, Out, Err, Status) :-
    rl_dir(Crate, Mode, Dir),
    format(atom(Bin), '~w/target/debug/rl_probe', [Dir]),
    findall(Key, ( member(Name, Names), rl_driver_name(Name, D),
                   format(atom(Key), '~w/0', [D]) ), Keys),
    ( Machine == cells -> Env = ['UW_WAM_CELLS'='1'] ; Env = [] ),
    process_create(path(timeout), ['120', Bin|Keys],
                   [stdin(null), stdout(pipe(O)), stderr(pipe(E)),
                    process(Pid), environment(Env)]),
    read_string(O, _, S1), read_string(E, _, Err),
    close(O), close(E),
    process_wait(Pid, Status),
    normalize_output(S1, Out).

%% note_count(+Err, -N): how often stderr says that the program falls back.
note_count(Err, N) :-
    aggregate_all(count, sub_string(Err, _, _, _, "runs on the Value machine"), N).

check_program(Crate, Mode, Machine, Name) :-
    rl_ensure_built(Crate, Mode),
    (   rl_meta(Crate, Name, G, _),
        \+ Crate-Machine == fits-cells
    ->  G =.. [call, F|Args], length(Args, N),
        format(string(Want), "existence_error(procedure,/(~w,~w))\n", [F, N])
    ;   swi_output(Name, Want)
    ),
    rl_run(Crate, Mode, Machine, [Name], Out, Err, Status),
    note_count(Err, Notes),
    ( Crate-Machine == over-cells -> WantNotes = 1 ; WantNotes = 0 ),
    (   Status == exit(0), Out == Want, sub_string(Err, _, _, _, "run=true"),
        Notes == WantNotes
    ->  true
    ;   format(user_error,
               'REGISTER LIMIT DIVERGENCE [~w ~w ~w] ~w (~w)~n  swi : ~q~n  rust: ~q~n  stderr: ~q~n',
               [Crate, Mode, Machine, Name, Status, Want, Out, Err]),
        fail
    ).

crate_max_x(Crate, Mode, X) :-
    rl_ensure_built(Crate, Mode),
    rl_dir(Crate, Mode, Dir),
    atom_concat(Dir, '/src/lib.rs', Path),
    read_file_to_string(Path, S, []),
    Pre = "pub const PROGRAM_MAX_X: usize = ",
    sub_string(S, B, L, _, Pre), !,
    S0 is B + L,
    sub_string(S, S0, _, 0, Tail),
    split_string(Tail, ";", "", [XS|_]),
    number_string(X, XS).

% ---------------------------------------------------------------------
% Generator checks
% ---------------------------------------------------------------------

%% fit(+Clause, -Wam0, -Wam)
fit(Clause, Wam0, Wam) :-
    ( Clause = (H :- _) -> true ; H = Clause ),
    functor(H, F, A), functor(G, F, A),
    retractall(user:G),
    assertz(user:Clause),
    compile_predicate_to_wam(user:F/A, [], Wam0),
    rust_wam_fit_registers(F/A, Wam0, Wam).

fit_max_x(Clause, MaxX) :-
    fit(Clause, _, Wam),
    rust_wam_max_x(Wam, MaxX).

test_wam_rust_register_limits :-
    run_tests([wam_rust_register_limits_gen, wam_rust_register_limits]).

:- begin_tests(wam_rust_register_limits_gen).

test(last_cell_register, X == 100) :-
    nested(49, L), fit_max_x((rl_t(T) :- T = g(L)), X).
test(first_register_past_cells, X == 101) :-
    nested(50, L), fit_max_x((rl_t(T) :- T = L), X).
test(last_value_register, X == 500) :-
    nested(249, L), fit_max_x((rl_t(T) :- T = g(L)), X).
test(first_register_past_value, throws(error(representation_error(wam_rust_registers), _))) :-
    nested(250, L), fit((rl_t(T) :- T = L), _, _).
test(large_head, throws(error(representation_error(wam_rust_registers), _))) :-
    nested(251, L), H = rl_t(L), fit(H, _, _).

% Arguments: A101 and X1 are one slot; a clause that does not use X1 is fine.
test(args_100, true) :-
    length(Vs, 100), last(Vs, V), Vs = [V|_], H =.. [rl_a|Vs], fit(H, _, _).
test(args_101_shared_slot, throws(error(representation_error(wam_rust_registers), _))) :-
    length(Vs, 101), last(Vs, Last), Vs = [R|_], H =.. [rl_a|Vs],
    fit((H :- R = Last), _, _).
% Arguments that no instruction names count too: r/201 is called with the
% arguments its caller got.
test(args_201_passed_on, throws(error(representation_error(wam_rust_registers), _))) :-
    length(Vs, 201), H =.. [rl_a|Vs], G =.. [rl_r|Vs], fit((H :- G), _, _).
test(goal_arity_counts, [forall(member(Line, ["    execute rl_r/201", "    call rl_r/201, 201",
                                              "    builtin_call call/201, 201",
                                              "    call_foreign rl_r, 201"])),
                         throws(error(representation_error(wam_rust_registers), _))]) :-
    string_concat("rl_t/0:\n    allocate\n", Line, Wam),
    rust_wam_fit_registers(rl_t/0, Wam, _).
test(goal_arity_shares_slot, throws(error(representation_error(wam_rust_registers), _))) :-
    rust_wam_fit_registers(rl_t/0, "rl_t/0:\n    put_variable X1, A1\n    execute rl_r/101", _).
test(head_arity_counts, throws(error(representation_error(wam_rust_registers), _))) :-
    rust_wam_fit_registers(rl_t/201, "rl_t/201:\n    proceed", _).
test(args_200_constants, true) :-
    wide(200, Is), H =.. [rl_a|Is], fit(H, _, _).
test(args_201, throws(error(representation_error(wam_rust_registers), _))) :-
    wide(201, Is), H =.. [rl_a|Is], fit(H, _, _).

% Template scratch registers: left alone while they are clear of the
% clause's registers, moved above them otherwise.
test(scratch_unchanged, Wam == Wam0) :-
    template(25, _, [1], T, G), fit((rl_t(R) :- findall(T, G, R)), Wam0, Wam).
test(scratch_moved, [forall(member(N, [40, 60, 120])), true(Clash == [])]) :-
    template(N, _, [1], T, G),
    fit((rl_t(R) :- findall(T, G, R)), Wam0, Wam),
    Wam \== Wam0,
    \+ sub_string(Wam, _, _, _, "_XT"),
    findall(V, ( set_variable(Wam, V), \+ set_variable(Wam0, V) ), Moved),
    sort(Moved, Set), length(Moved, Len), length(Set, Len),
    findall(V, ( member(V, Set), string_concat(" ", V, S), string_concat(S, ",", S1),
                 sub_string(Wam0, _, _, _, S1) ), Clash).
test(scratch_too_many, throws(error(representation_error(wam_rust_registers), _))) :-
    template(170, _, [1], T, G), fit((rl_t(R) :- findall(T, G, R)), _, _).

% Atoms that read like registers are not registers.
test(register_like_atoms, true(X < 100)) :-
    fit_max_x((rl_t(R) :- findall('X700'(R, '_XT900'), member(_, ['X901', 'A902']), _)), X).

test(project_refused, throws(error(representation_error(wam_rust_registers), _))) :-
    nested(250, L),
    retractall(user:rl_big(_)),
    assertz(user:(rl_big(T) :- T = L)),
    write_wam_rust_project([user:rl_big/1],
                           [module_name('rlrefused'), wam_fallback(true)],
                           'output/rust_wam_register_limits_refused').

% A fact table has no WAM code, but its wrapper sets A1..A<arity>.
test(fact_table_refused, throws(error(representation_error(wam_rust_registers), _))) :-
    wide(201, Is), H =.. [rl_wide_fact|Is],
    functor(G, rl_wide_fact, 201), retractall(user:G), assertz(user:H),
    write_wam_rust_project([user:rl_wide_fact/201],
                           [module_name('rlrefused'), wam_fallback(true), t9_min_rows(1)],
                           'output/rust_wam_register_limits_refused').

set_variable(Wam, V) :-
    split_string(Wam, "\n", " ", Ls),
    member(L, Ls),
    string_concat("set_variable ", V, L).

:- end_tests(wam_rust_register_limits_gen).

:- begin_tests(wam_rust_register_limits, [condition(cargo_available)]).

test(program_max_x,
     [forall(member(Crate-Mode-Want, [fits-interpreter-100, over-interpreter-500,
                                      fits-functions-100, over-functions-500])),
      true(X == Want)]) :-
    crate_max_x(Crate, Mode, X).

% PROGRAM_MAX_X covers every register operand in the generated crate.
test(no_operand_above_max,
     [forall(( member(Crate, [fits, over]), member(Mode, [interpreter, functions]) )),
      true(Max =:= X)]) :-
    crate_max_x(Crate, Mode, X),
    rl_dir(Crate, Mode, Dir),
    atom_concat(Dir, '/src/lib.rs', Path),
    read_file_to_string(Path, S, []),
    atomic_list_concat([_|Parts], 'Reg::x(', S),
    aggregate_all(max(N), ( member(P, Parts), once(sub_atom(P, B, _, _, ')')),
                            sub_atom(P, 0, B, _, D), atom_number(D, N) ), Max).

% Several top-level runs in one process: one note.
test(one_note_per_process, [forall(member(Mode, [interpreter, functions])),
                            true(Status-N-Runs == exit(0)-1-4)]) :-
    rl_ensure_built(over, Mode),
    rl_run(over, Mode, cells, [body_50, x500, body_50, tmpl_45], _, Err, Status),
    note_count(Err, N),
    aggregate_all(count, sub_string(Err, _, _, _, "run=true"), Runs).

test(answers_match_swi,
     [forall(( member(Mode, [interpreter, functions]), member(Crate, [fits, over]),
               member(Machine, [value, cells]), rl_names(Crate, Names),
               member(Name, Names) ))]) :-
    once(check_program(Crate, Mode, Machine, Name)).

:- end_tests(wam_rust_register_limits).
