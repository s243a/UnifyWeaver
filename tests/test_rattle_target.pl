:- encoding(utf8).
% Usage: swipl -g run_tests -t halt tests/test_rattle_target.pl
:- use_module('../src/unifyweaver/targets/rattle_target').
:- use_module('../src/unifyweaver/core/target_registry').
:- use_module(rattle_check/lint).

pass(T) :- format('[PASS] ~w~n', [T]).
fail_test(T, R) :- format('[FAIL] ~w: ~w~n', [T, R]), nb_setval(rattle_failed, true).

test_registered :-
    T = 'Rattle: registered',
    (   target_registry:target_module(rattle, rattle_target)
    ->  pass(T) ;   fail_test(T, 'not registered') ).

test_hello :-
    T = 'Rattle: hello-world shape',
    (   rattle_target:compile_predicate(hello/0, [], Code),
        sub_string(Code, _, _, _, "fn main()")
    ->  pass(T) ;   fail_test(T, 'missing main') ).

test_sanitize :-
    T = 'Rattle: reserved-word sanitizer',
    (   sanitize_rattle_name(ghost, 'ghost_'), sanitize_rattle_name(foo, foo)
    ->  pass(T) ;   fail_test(T, 'bad sanitize') ).

test_lint_clean :-
    T = 'Rattle: lint accepts hello-world',
    rattle_target:compile_predicate(hello/0, [], Code),
    (   lint_rattle_source(Code, []) -> pass(T) ;   fail_test(T, 'false positive') ).

test_lint_rejects :-
    T = 'Rattle: lint rejects subset violations',
    (   lint_rattle_source("use serde::Serialize;\nuse std::vec::*;\nstatic mut X: i32 = 0;", P),
        memberchk(crate_use("serde"), P),
        memberchk(glob_import("std::vec::*"), P),
        memberchk(forbidden("static mut"), P)
    ->  pass(T) ;   fail_test(T, 'missed violation') ).

test_allowlist :-
    T = 'Rattle: allowlist flags unknown method only',
    (   allowlist_problems("v.push(1); v.not_a_real_method(2);", U),
        U == ["not_a_real_method"]
    ->  pass(T) ;   fail_test(T, 'allowlist mismatch') ).

test_allowlist_trait_methods :-
    T = 'Rattle: allowlist accepts trait methods, flags fold',
    (   allowlist_problems("a.clone(); b.unwrap(); c.collect(); d.into_iter(); e.fmt(f);", [])
    ->  true ;   fail_test(T, 'trait method flagged'), fail ),
    (   allowlist_problems("v.fold(0, f);", U), U == ["fold"]
    ->  pass(T) ;   fail_test(T, 'fold not flagged') ).

test_unsupported_refused :-
    T = 'Rattle: unsupported predicate refused',
    (   catch(rattle_target:compile_predicate(foo/2, [], _), error(domain_error(rattle_supported_predicate, foo/2), _), Caught = true),
        Caught == true
    ->  pass(T) ;   fail_test(T, 'foo/2 was not refused') ).

% Checks 3-4: rustc, skipped with a message when missing
test_rustc :-
    T = 'Rattle: rustc type-check',
    (   process_which(rustc)
    ->  rattle_target:compile_predicate(hello/0, [], Code),
        tmp_file(rattle_hello, Base),
        atom_concat(Base, '.rs', File),
        write_rattle_program(Code, File),
        process_create(path(rustc), ['--edition','2024','--emit=metadata','-o',Base,File],
                       [process(P)]),
        process_wait(P, Status),
        (   Status == exit(0) -> pass(T) ;   fail_test(T, Status) )
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

process_which(Exe) :- catch(absolute_file_name(path(Exe), _, [access(execute)]), _, fail).

run_tests :-
    nb_setval(rattle_failed, false),
    test_registered, test_hello, test_sanitize, test_lint_clean, test_lint_rejects, test_allowlist, test_allowlist_trait_methods, test_unsupported_refused, test_rustc,
    (   nb_getval(rattle_failed, true) -> halt(1) ;   true ).
