:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_unknown_procedure.pl
%
% D147: in the Rust WAM target a call to an undefined predicate raises
% error(existence_error(procedure, Name/Arity), context(_, _)) as SWI-Prolog
% does with its default `unknown` flag (error), instead of failing silently
% (gap G6 / phase D-S1 of docs/proposals/wam_rust_streams_lazy_lists_review.md).
%
% Every program is compiled through write_wam_rust_project/3 and its 0-arity
% driver is run by its WAM label; stdout, success and the uncaught ball are
% compared with SWI-Prolog running the SAME clauses in this process (the
% pattern of tests/test_wam_rust_baseline_fixes.pl).
%
%   * modes interpreter and functions (emit_mode/1), default policy (error);
%   * modes optout_interpreter and optout_functions: the same programs built
%     with the generator option unknown(fail), oracled by SWI with its
%     `unknown` flag set to fail (the silent failure is kept on request);
%   * the run-time override UW_WAM_UNKNOWN=fail|warning on the default build;
%   * uncaught errors: the ball's formal term equals SWI's, its context is
%     context(_, _), and SWI's message for it is printed for comparison;
%   * every check runs on both machines: `value` (the Value machine,
%     WamState) and `cells` (UW_WAM_CELLS=1: WamState::run delegates to the
%     heap-cell machine, CellWam), which must give the same answers (the
%     D147 port to cells; the rule-body caller, docs/reports/wam_rust_dyn_body_caller.md).
%
%   swipl -q -g run_tests -t halt tests/test_wam_rust_unknown_procedure.pl

:- module(test_wam_rust_unknown_procedure,
          [test_wam_rust_unknown_procedure/0]).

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
% Programs. up_program(Name): driver up_<Name>/0 is the first clause head.
% None of the up_nodef_* predicates is defined anywhere.
% ---------------------------------------------------------------------

:- discontiguous up_clause/2.

% a direct call (not the last goal: Call) and a tail call (Execute)
up_clause(direct, (up_direct :- write(before), nl, up_nodef_a(1), write(after), nl)).
up_clause(direct_tail, (up_direct_tail :- write(before), nl, up_nodef_a(2))).
% catch/3 with the ISO error term; the caller is a clause body
up_clause(catch_direct,
          (up_catch_direct :-
               catch(up_cd_inner,
                     error(existence_error(procedure, N/A), context(_, _)),
                     ( write(caught(N, A)), nl )))).
up_clause(catch_direct, (up_cd_inner :- up_nodef_b(1, _), true)).
% the context names the predicate holding the call (SWI: context(q/1, _))
up_clause(context,
          (up_context :-
               catch(up_ctx_inner(x),
                     error(existence_error(procedure, _), context(C, _)),
                     ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
               nl)).
up_clause(context, (up_ctx_inner(X) :- up_nodef_c(X, _), true)).
% call/1 and call/N meta-calls
up_clause(call1,
          (up_call1 :-
               G = up_nodef_d(x),
               catch(call(G), error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(callN,
          (up_callN :-
               catch(call(up_nodef_d, x, y),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
% \+ unknown: SWI throws, it does not succeed
up_clause(naf, (up_naf :- ( \+ up_nodef_e -> write(succeeded) ; write(failed) ), nl)).
up_clause(naf_caught,
          (up_naf_caught :-
               catch(( \+ up_nodef_e -> write(succeeded) ; write(failed) ),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(naf_meta,
          (up_naf_meta :-
               G = (\+ up_nodef_e),
               catch(( call(G) -> write(succeeded) ; write(failed) ),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
% ( unknown -> a ; b ): the else branch must not run
up_clause(ite, (up_ite :- ( up_nodef_f -> write(a) ; write(b) ), nl)).
up_clause(ite_caught,
          (up_ite_caught :-
               catch(( up_nodef_f -> write(a) ; write(b) ),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(ite_meta,
          (up_ite_meta :-
               G = (up_nodef_f -> write(a) ; write(b)),
               catch(G, error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
% findall over an unknown goal: inline (compiled aggregate) and meta-called
up_clause(findall,
          (up_findall :-
               catch(findall(X, up_nodef_g(X), L),
                     error(existence_error(procedure, N/A), _),
                     L = caught(N, A)),
               write(L), nl)).
up_clause(findall_conj,
          (up_findall_conj :-
               catch(findall(X, ( member(X, [1, 2]), up_nodef_g(X) ), L),
                     error(existence_error(procedure, N/A), _),
                     L = caught(N, A)),
               write(L), nl)).
up_clause(findall_meta,
          (up_findall_meta :-
               G = up_nodef_g(X),
               catch(findall(X, G, L),
                     error(existence_error(procedure, N/A), _),
                     L = caught(N, A)),
               write(L), nl)).
% the error propagates out of a callee, through its caller
up_clause(nested,
          (up_nested :-
               catch(up_nested_a, error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(nested, (up_nested_a :- up_nested_b(V), write(V))).
up_clause(nested, (up_nested_b(V) :- V = 1, up_nodef_h(V))).
% a callee that may be lowered in functions mode (tail call to an unknown)
up_clause(lowered,
          (up_lowered :-
               catch(up_low(1), error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(lowered, (up_low(X) :- X > 0, up_nodef_i(X))).
% a dynamic-declared predicate with no clauses fails, no error
up_clause(dyn_empty, (up_dyn_empty :- ( up_dyn(_) -> write(yes) ; write(no) ), nl)).
up_clause(dyn_empty_meta,
          (up_dyn_empty_meta :- G = up_dyn(_), ( call(G) -> write(yes) ; write(no) ), nl)).
% a dynamic predicate emptied at run time (assert + retract / retractall)
up_clause(dyn_retracted,
          (up_dyn_retracted :-
               assertz(up_dynr(1)), retract(up_dynr(1)),
               ( up_dynr(_) -> write(yes) ; write(no) ), nl)).
up_clause(dyn_retractall,
          (up_dyn_retractall :-
               retractall(up_dynra(_)),
               ( up_dynra(_) -> write(yes) ; write(no) ), nl)).
% known procedures that FAIL still just fail
up_clause(known_fail,
          (up_known_fail :-
               ( atom_length(abc, 5) -> write(yes) ; write(no) ),
               ( call(atom_length, abc, 5) -> write(yes) ; write(no) ),
               ( up_def(z) -> write(yes) ; write(no) ),
               ( G = up_def(z), call(G) -> write(yes) ; write(no) ),
               nl)).
up_clause(known_fail, up_def(a)).
% the meta-call builtins: the element goal is unknown (SWI raises)
up_clause(maplist,
          (up_maplist :-
               catch(maplist(up_nodef_k, [1, 2]),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(include,
          (up_include :-
               catch(( include(up_nodef_k, [1, 2], L), write(L) ),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(foldl,
          (up_foldl :-
               catch(( foldl(up_nodef_m, [1, 2], 0, S), write(S) ),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(ignore,
          (up_ignore :-
               catch(( ignore(up_nodef_n), write(ignored) ),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(aggregate_meta,
          (up_aggregate_meta :-
               G = up_nodef_k(_),
               catch(( aggregate_all(count, G, C), write(C) ),
                     error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
% a rule asserted at run time whose body calls an unknown procedure, also
% reached on a redo (its second clause), and its negation / ITE forms
up_clause(dyn_body,
          (up_dyn_body :-
               assertz((up_drb(X) :- X > 0, up_nodef_o(X))),
               catch(up_drb(1), error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(dyn_body_redo,
          (up_dyn_body_redo :-
               assertz(up_drr(1)),
               assertz((up_drr(X) :- up_nodef_p(X))),
               catch(up_drr_c, error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).
up_clause(dyn_body_redo, (up_drr_c :- up_drr(Y), Y > 1)).
up_clause(dyn_body_ite,
          (up_dyn_body_ite :-
               assertz((up_dri(X) :- ( up_nodef_q(X) -> true ; \+ up_nodef_q(X) ))),
               catch(up_dri(1), error(existence_error(procedure, N/A), _),
                     write(caught(N, A))),
               nl)).

% Programs whose output differs from SWI's by design (the caller named in
% the context: SWI names the frame left after last-call optimisation, or a
% system predicate for a meta-call; a builtin wam_target.pl registers that
% this runtime lacks raises a procedure existence error where SWI raises
% something else). They are run on both machines and the machines compared.
up_clause(ctx_dyn_body,
          (up_ctx_dyn_body :-
               assertz((up_drc(X) :- up_nodef_r(X))),
               catch(up_drc_caller, error(existence_error(procedure, _), context(C, _)),
                     ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
               nl)).
up_clause(ctx_dyn_body, (up_drc_caller :- up_drc(1), true)).
up_clause(ctx_dyn_body_redo,
          (up_ctx_dyn_body_redo :-
               assertz(up_drd(1)),
               assertz((up_drd(X) :- up_nodef_s(X))),
               catch(up_drd_caller, error(existence_error(procedure, _), context(C, _)),
                     ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
               nl)).
up_clause(ctx_dyn_body_redo, (up_drd_caller :- up_drd(Y), Y > 1, true)).
% a rule body calling another dynamic rule whose body calls the unknown goal:
% both bodies name the predicate holding the outer call
up_clause(ctx_dyn_body_nested,
          (up_ctx_dyn_body_nested :-
               assertz((up_dno(X) :- up_dni(X))),
               assertz((up_dni(X) :- up_nodef_v(X))),
               catch(up_dno_caller, error(existence_error(procedure, _), context(C, _)),
                     ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
               nl)).
up_clause(ctx_dyn_body_nested, (up_dno_caller :- up_dno(1), true)).
up_clause(ctx_meta,
          (up_ctx_meta :-
               catch(up_ctx_meta_inner, error(existence_error(procedure, _), context(C, _)),
                     ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
               nl)).
up_clause(ctx_meta, (up_ctx_meta_inner :- G = up_nodef_t(1), call(G), true)).
up_clause(ctx_lowered,
          (up_ctx_lowered :-
               catch(up_low2(1), error(existence_error(procedure, _), context(C, _)),
                     ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
               nl)).
up_clause(ctx_lowered, (up_low2(X) :- X > 0, up_nodef_u(X))).
up_clause(ctx_builtin_unimpl,
          (up_ctx_builtin_unimpl :-
               catch(nb_getval(up_key, V), error(E, context(C, _)),
                     ( write(E), ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) ) )),
               ( var(V) -> true ; write(V) ),
               nl)).

%% up_machines_only(?Name): compared between the two machines, not with SWI.
up_machines_only(ctx_dyn_body).
up_machines_only(ctx_dyn_body_redo).
up_machines_only(ctx_dyn_body_nested).
up_machines_only(ctx_meta).
up_machines_only(ctx_lowered).
up_machines_only(ctx_builtin_unimpl).

%% up_runtime_dynamic(?PI)
%  Created by the drivers at run time (assertz/retractall); abolished before
%  generation so the generator does not see them as declared dynamic.
up_runtime_dynamic(up_dynr/1).
up_runtime_dynamic(up_dynra/1).
up_runtime_dynamic(up_drb/1).
up_runtime_dynamic(up_drr/1).
up_runtime_dynamic(up_dri/1).
up_runtime_dynamic(up_drc/1).
up_runtime_dynamic(up_drd/1).
up_runtime_dynamic(up_dno/1).
up_runtime_dynamic(up_dni/1).

%% up_declared_dynamic(?PI)
%  `:- dynamic` in the source (user:), never compiled.
up_declared_dynamic(up_dyn/1).

up_programs(Names) :-
    findall(N, ( up_clause(N, _), \+ up_machines_only(N) ), Ns0),
    sort(Ns0, Names).

up_driver(Name, D) :-
    once(up_clause(Name, C)),
    C = (H :- _),
    functor(H, D, 0).

% ---------------------------------------------------------------------
% Installation
% ---------------------------------------------------------------------

up_clause_pi(C, F/A) :-
    ( C = (H :- _) -> true ; H = C ),
    functor(H, F, A).

up_program_pis(PIs) :-
    findall(PI, ( up_clause(_, C), up_clause_pi(C, PI) ), PIs0),
    sort(PIs0, PIs).

install_up_programs :-
    up_program_pis(PIs),
    forall(member(F/A, PIs),
           ( functor(H, F, A), catch(retractall(user:H), _, true) )),
    forall(up_runtime_dynamic(F/A),
           catch(abolish(user:F/A), _, true)),
    forall(up_declared_dynamic(F/A),
           ( functor(H, F, A),
             catch(retractall(user:H), _, true),
             dynamic(user:F/A) )),
    forall(up_clause(_, C), assertz(user:C)).

up_rust_preds(Preds) :-
    up_program_pis(PIs),
    findall(user:PI, member(PI, PIs), Preds).

% ---------------------------------------------------------------------
% SWI oracle
% ---------------------------------------------------------------------

%% swi_run(+Unknown, +Name, -Out, -Outcome)
%  Outcome: true | false | error(Formal).
swi_run(Unknown, Name, Out, Outcome) :-
    forall(up_runtime_dynamic(F/A),
           ( functor(H, F, A), catch(retractall(user:H), _, true) )),
    up_driver(Name, D),
    with_unknown(Unknown,
                 with_output_to(string(Raw),
                                catch(( user:D -> R = true ; R = false ),
                                      E, R = error(E)))),
    (   R = error(error(Formal, _)) -> Outcome = error(Formal)
    ;   R = error(Other) -> Outcome = error(Other)
    ;   Outcome = R
    ),
    normalize_output(Raw, Out).

with_unknown(error, G) :- !, call(G).
with_unknown(Flag, G) :-
    current_prolog_flag(unknown, Old),
    setup_call_cleanup(
        with_output_to(string(_),
                       with_error_silenced(set_prolog_flag(unknown, Flag))),
        G,
        set_prolog_flag(unknown, Old)).

% set_prolog_flag(unknown, fail) in user prints a warning; keep it quiet.
:- dynamic silence_messages/0.
:- multifile user:message_hook/3.
user:message_hook(_, warning, _) :- silence_messages.
with_error_silenced(G) :-
    setup_call_cleanup(assertz(silence_messages), G,
                       retractall(silence_messages)).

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

%% up_mode(?Mode, ?Unknown, ?EmitOpts, ?Dir)
up_mode(interpreter, error, [emit_mode(interpreter)],
        'output/rust_wam_unknown_proc_interpreter').
up_mode(functions, error, [emit_mode(functions)],
        'output/rust_wam_unknown_proc_functions').
up_mode(optout_interpreter, fail, [emit_mode(interpreter), unknown(fail)],
        'output/rust_wam_unknown_proc_optout_interpreter').
up_mode(optout_functions, fail, [emit_mode(functions), unknown(fail)],
        'output/rust_wam_unknown_proc_optout_functions').

:- dynamic up_built/1.

up_ensure_built(Mode) :-
    (   up_built(Mode)
    ->  true
    ;   up_mode(Mode, _, EmitOpts, Dir),
        ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
        make_directory_path(Dir),
        install_up_programs,
        up_rust_preds(Preds),
        append([module_name('upprobe'), wam_fallback(true)], EmitOpts, Opts),
        with_output_to(string(_), write_wam_rust_project(Preds, Opts, Dir)),
        write_up_driver(Dir),
        format(atom(Cmd), 'cd ~w && cargo build --bin up_probe 2>&1', [Dir]),
        process_create(path(sh), ['-c', Cmd],
                       [stdout(pipe(Out)), stderr(std), process(Pid)]),
        read_string(Out, _, OutStr), close(Out),
        process_wait(Pid, Status),
        (   Status == exit(0)
        ->  assertz(up_built(Mode))
        ;   format(user_error, "~n[cargo build output, ~w]~n~w~n", [Mode, OutStr]),
            throw(up_build_failed(Mode, Status))
        )
    ).

up_bin(Mode, Bin) :-
    up_mode(Mode, _, _, Dir),
    format(atom(Bin), '~w/target/debug/up_probe', [Dir]).

write_up_driver(Dir) :-
    atomic_list_concat([Dir, '/src/bin/up_probe'], BinDir),
    make_directory_path(BinDir),
    atomic_list_concat([BinDir, '/main.rs'], Path),
    up_driver_source(Src),
    setup_call_cleanup(open(Path, write, S), write(S, Src), close(S)).

%  The driver prints the uncaught ball, if any, as Prolog text (atoms
%  quoted, functors without their arity suffix) so the harness can read it.
up_driver_source(
"// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (s243a)
//
// up_probe: run a 0-arity driver predicate by its WAM label; report success
// and any uncaught ball on stderr.
#![allow(unused_imports, dead_code)]
use upprobe::state::WamState;
use upprobe::value::Value;
use upprobe::{setup_foreign_predicates, shared_wam_program};

fn quote(s: &str) -> String {
    let mut o = String::from(\"'\");
    for c in s.chars() {
        match c {
            '\\'' => o.push_str(\"\\\\'\"),
            '\\\\' => o.push_str(\"\\\\\\\\\"),
            _ => o.push(c),
        }
    }
    o.push('\\'');
    o
}

fn functor_name(f: &str, arity: usize) -> String {
    if let Some((base, ar)) = f.rsplit_once('/') {
        if ar.parse::<usize>().ok() == Some(arity) { return base.to_string(); }
    }
    f.to_string()
}

fn render(vm: &WamState, v: &Value) -> String {
    let v = vm.deref_heap(&vm.deref_var(v));
    match &v {
        Value::Atom(s) => quote(&s.to_string()),
        Value::Integer(n) => n.to_string(),
        Value::Float(f) => format!(\"{:?}\", f),
        Value::Str(f, args) => {
            let parts: Vec<String> = args.iter().map(|a| render(vm, a)).collect();
            format!(\"{}({})\", quote(&functor_name(&f.to_string(), args.len())), parts.join(\",\"))
        }
        Value::List(items) => {
            let parts: Vec<String> = items.iter().map(|a| render(vm, a)).collect();
            format!(\"[{}]\", parts.join(\",\"))
        }
        _ => \"_\".to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels);
    setup_foreign_predicates(&mut vm);
    let key = match args.get(1) {
        Some(k) => k.clone(),
        None => { eprintln!(\"usage: up_probe <pred/arity>\"); std::process::exit(2); }
    };
    let target = match vm.labels.get(&key) {
        Some(pc) => *pc,
        None => { eprintln!(\"NO_LABEL {}\", key); std::process::exit(3); }
    };
    vm.reset_query();
    vm.cp = 0;
    vm.pc = target;
    // Which engine this top-level run uses, from the runtime's own switch.
    let engine = if upprobe::state::cell_wam::delegate_top_level() { \"cells\" } else { \"value\" };
    eprintln!(\"engine={}\", engine);
    let ok = vm.run();
    if let Some(ball) = vm.thrown_ball.clone() {
        eprintln!(\"ball={}.\", render(&vm, &ball));
    }
    if let Some(msg) = vm.unknown_procedure_message() {
        eprintln!(\"message={}\", msg);
    }
    eprintln!(\"run={}\", ok);
}
").

%% up_machine(?Machine, ?EnvArgs)
%  The machine a driver runs on: the Value machine, or the heap-cell machine
%  (UW_WAM_CELLS set delegates WamState::run to CellWam; the runtime checks
%  only that the variable is present, so `0` would still mean cells).
%  EnvArgs are env(1) arguments that pin the machine explicitly: the Value
%  arm removes UW_WAM_CELLS, so a shell that exports it cannot turn the
%  Value arm into a second cell run.
up_machine(value, ['-u', 'UW_WAM_CELLS']).
up_machine(cells, ['UW_WAM_CELLS=1']).

%% rust_run(+Mode, +Machine, +Env, +Name, -Out, -Outcome, -Err)
rust_run(Mode, Machine, Env0, Name, Out, Outcome, Err) :-
    up_bin(Mode, Bin),
    up_driver(Name, D),
    format(atom(Key), '~w/0', [D]),
    up_machine(Machine, MArgs),
    findall(KV, ( member(K=V, Env0), format(atom(KV), '~w=~w', [K, V]) ), EnvArgs),
    append([MArgs, EnvArgs, [Bin, Key]], Args),
    process_create(path(env), Args,
                   [stdout(pipe(O)), stderr(pipe(E)), process(Pid)]),
    read_string(O, _, S1), read_string(E, _, S2),
    close(O), close(E),
    process_wait(Pid, _),
    up_engine_check(Machine, Name, Mode, S2),
    normalize_output(S1, Out),
    Err = S2,
    rust_outcome(S2, Outcome).

%% up_engine_check(+Machine, +Name, +Mode, +Err)
%  The driver prints `engine=value` or `engine=cells`, taken from the
%  runtime's own top-level switch. A run on any engine but the one asked for
%  fails the check loudly instead of comparing a machine with itself.
up_engine_check(Machine, Name, Mode, Err) :-
    format(string(Want), "engine=~w\n", [Machine]),
    (   sub_string(Err, _, _, _, Want)
    ->  true
    ;   format(user_error, "ENGINE MISMATCH [~w] ~w: asked for ~w; driver stderr: ~q~n",
               [Mode, Name, Machine, Err]),
        fail
    ).

rust_outcome(Err, Outcome) :-
    (   sub_string(Err, B, _, _, "ball="),
        sub_string(Err, B, _, 0, Tail0),
        sub_string(Tail0, 5, _, 0, Tail),
        sub_string(Tail, E, _, _, ".\n"),
        sub_string(Tail, 0, E, _, BallText),
        catch(term_string(Ball, BallText), _, fail)
    ->  (   Ball = error(Formal, Ctx)
        ->  Outcome = error(Formal),
            nb_setval(up_last_context, Ctx)
        ;   Outcome = error(Ball)
        )
    ;   sub_string(Err, _, _, _, "run=true") -> Outcome = true
    ;   sub_string(Err, _, _, _, "run=false") -> Outcome = false
    ;   Outcome = crashed(Err)
    ).

% ---------------------------------------------------------------------
% Checks
% ---------------------------------------------------------------------

check(Mode, Machine, Name) :-
    up_ensure_built(Mode),
    up_mode(Mode, Unknown, _, _),
    swi_run(Unknown, Name, SOut, SOutcome),
    rust_run(Mode, Machine, [], Name, ROut, ROutcome, Err),
    (   SOut == ROut, SOutcome =@= ROutcome
    ->  true
    ;   format(user_error,
               'UNKNOWN-PROCEDURE DIVERGENCE [~w, ~w] ~w~n  swi : ~q ~q~n  rust: ~q ~q~n  stderr: ~s~n',
               [Mode, Machine, Name, SOut, SOutcome, ROut, ROutcome, Err]),
        fail
    ).

%% swi_message(+Formal, -Text)
%  SWI-Prolog's message for an uncaught error(Formal, _).
swi_message(Formal, Text) :-
    '$messages':translate_message(error(Formal, _), Lines, []),
    with_output_to(string(Text0), print_message_lines(current_output, '', Lines)),
    split_string(Text0, "", "\n", [Text]).

up_mode_default(interpreter).
up_mode_default(functions).

up_mode_optout(optout_interpreter).
up_mode_optout(optout_functions).

%% up_uncaught(?Name)
%  Programs whose driver lets the error escape (SWI: uncaught).
up_uncaught(direct).
up_uncaught(direct_tail).
up_uncaught(naf).
up_uncaught(ite).

test_wam_rust_unknown_procedure :-
    run_tests(wam_rust_unknown_procedure).

:- begin_tests(wam_rust_unknown_procedure,
               [condition(cargo_available), setup(install_up_programs)]).

% every program, default policy: Rust == SWI (output, success, ball)
test(matches_swi, [forall(( up_mode_default(Mode), up_machine(Machine, _),
                            up_programs(Ns), member(Name, Ns) ))]) :-
    once(check(Mode, Machine, Name)).

% the generator option unknown(fail) keeps the silent failure (SWI with its
% `unknown` flag set to fail gives the same answers)
test(optout_matches_swi_unknown_fail,
     [forall(( up_mode_optout(Mode), up_machine(Machine, _),
               up_programs(Ns), member(Name, Ns) ))]) :-
    once(check(Mode, Machine, Name)).

% the uncaught ball is error(existence_error(procedure, PI), context(_, _)),
% and the runtime's message for it (unknown_procedure_message) is SWI's
test(uncaught_ball_shape, [forall(( up_mode_default(Mode), up_machine(Machine, _),
                                    up_uncaught(Name) ))]) :-
    up_ensure_built(Mode),
    rust_run(Mode, Machine, [], Name, _, Outcome, Err),
    Outcome = error(existence_error(procedure, N/A)),
    atom(N), integer(A),
    nb_getval(up_last_context, Ctx),
    Ctx = context(_, _),
    swi_run(error, Name, _, error(SFormal)),
    SFormal == existence_error(procedure, N/A),
    swi_message(SFormal, Msg),
    string_concat("message=", Msg, Line),
    once(sub_string(Err, _, _, _, Line)),
    format(user_error, '  [~w, ~w] ~w: rust ~w/~w in ~q; both say "~s"~n',
           [Mode, Machine, Name, N, A, Ctx, Msg]).

% the context names the predicate holding the call, as SWI does
test(context_names_caller, [forall(( up_mode_default(Mode), up_machine(Machine, _) ))]) :-
    up_ensure_built(Mode),
    rust_run(Mode, Machine, [], context, Out, true, _),
    Out == 'ctx(up_ctx_inner,1)'.

% the programs SWI cannot oracle: both machines give the same output and
% outcome (the caller in the context included), and that caller is the
% predicate holding the call
test(machines_agree, [forall(( member(Mode, [interpreter, functions, optout_interpreter]),
                               up_machines_only(Name) ))]) :-
    up_ensure_built(Mode),
    rust_run(Mode, value, [], Name, VOut, VOutcome, VErr),
    rust_run(Mode, cells, [], Name, COut, COutcome, CErr),
    (   VOut == COut, VOutcome =@= COutcome
    ->  format(user_error, '  [~w] ~w: ~w ~q~n', [Mode, Name, VOut, VOutcome])
    ;   format(user_error,
               'MACHINE DIVERGENCE [~w] ~w~n  value: ~q ~q~n  cells: ~q ~q~n  stderr: ~s~n  ~s~n',
               [Mode, Name, VOut, VOutcome, COut, COutcome, VErr, CErr]),
        fail
    ).

test(machines_name_caller, [forall(( up_mode_default(Mode), up_machine(Machine, _) ))]) :-
    up_ensure_built(Mode),
    forall(member(Name-Want, [ctx_dyn_body-'ctx(up_drc_caller,0)',
                              ctx_dyn_body_redo-'ctx(up_drd_caller,0)',
                              ctx_dyn_body_nested-'ctx(up_dno_caller,0)',
                              ctx_meta-'ctx(up_ctx_meta_inner,0)',
                              ctx_lowered-'ctx(up_low2,1)']),
           ( rust_run(Mode, Machine, [], Name, Out, true, _),
             Out == Want )).

% UW_WAM_UNKNOWN=fail on the default build: silent failure again
test(env_override_fail, [forall(( up_mode_default(Mode), up_machine(Machine, _) ))]) :-
    up_ensure_built(Mode),
    rust_run(Mode, Machine, ['UW_WAM_UNKNOWN'=fail], ite, Out, Outcome, _),
    Out == b, Outcome == true.

% UW_WAM_UNKNOWN=warning: SWI's warning text on stderr, then failure
test(env_override_warning, [forall(( up_mode_default(Mode), up_machine(Machine, _) ))]) :-
    up_ensure_built(Mode),
    rust_run(Mode, Machine, ['UW_WAM_UNKNOWN'=warning], ite, Out, Outcome, Err),
    Out == b, Outcome == true,
    once(sub_string(Err, _, _, _, "Unknown procedure: up_nodef_f/0")).

:- end_tests(wam_rust_unknown_procedure).
