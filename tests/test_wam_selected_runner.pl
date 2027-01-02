% Regression for the actual subprocess orchestration, without native compilers.
:- use_module(library(plunit)).
:- ensure_loaded('run_wam_fsharp_tests.pl').

:- begin_tests(wam_selected_runner).

legacy_suite('tests/test_wam_haskell_target.pl').
legacy_suite('tests/test_wam_elixir_target.pl').

test(recorded_failure_is_nonzero, [forall(legacy_suite(Path))]) :-
    run_one(Path, 'injected recorded failure',
            fail_test('intentional probe', 'recorded flag only'), Status),
    assertion(Status == fail(1)).

test(clean_selected_goal_passes, [forall(legacy_suite(Path))]) :-
    run_one(Path, 'clean legacy goal', true, Status),
    assertion(Status == pass).

test(goal_without_accumulator_passes) :-
    run_one('tests/run_wam_fsharp_tests.pl', 'goal without accumulator', true, Status),
    assertion(Status == pass).

test(ordinary_failure_is_nonzero) :-
    run_one('tests/test_wam_haskell_target.pl', 'ordinary failure', fail, Status),
    assertion(Status == fail(1)).

test(exception_is_nonzero) :-
    run_one('tests/test_wam_haskell_target.pl', 'exception failure',
            throw(error(selected_runner_probe, _)), Status),
    assertion(Status == fail(2)).

:- end_tests(wam_selected_runner).
