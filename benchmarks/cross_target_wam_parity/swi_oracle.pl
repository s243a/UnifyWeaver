% SPDX-License-Identifier: MIT OR Apache-2.0
% Print SWI ordered answers for the parity matrix.
%   swipl -q -g true -t halt swi_oracle.pl -- Root Case

:- initialization(main, main).

main :-
    current_prolog_flag(argv, Argv),
    (   append(_, ['--', Root, Case], Argv) -> true
    ;   Argv = [Root, Case] -> true
    ;   halt(2)
    ),
    atom_string(RootA, Root),
    atom_string(CaseA, Case),
    directory_file_path(RootA, 'tests/wam_conformance_fixtures.pl', Fixtures),
    user:consult(Fixtures),
    run_case(CaseA).

run_case(lookup) :-
    forall(between(0, 199, N),
           ( atom_concat(k, N, Key),
             assertz(user:edge(Key, N)) )),
    assertz((user:lookup(K, X) :- user:edge(K, X))),
    forall(between(0, 199, N),
           ( atom_concat(k, N, Key),
             user:lookup(Key, X),
             format('~w~n', [X]) )).
run_case(fib) :-
    forall(between(0, 10, N),
           ( user:cfib(N, F),
             format('~w~n', [F]) )).
run_case(member) :-
    forall(user:cmem(X, [a, b, c]),
           format('~w~n', [X])).
run_case(retry) :-
    assertz(user:js_retry_item(a)),
    assertz(user:js_retry_item(b)),
    assertz(user:js_retry_item(a)),
    assertz(user:js_retry_keep(a)),
    assertz(user:js_retry_keep(b)),
    assertz((user:js_retry_nested(X) :-
        user:js_retry_item(X),
        user:js_retry_keep(X))),
    assertz((user:js_retry_fail_branch(X) :-
        user:js_retry_nested(X),
        fail)),
    assertz((user:js_retry_enum(X) :-
        user:js_retry_fail_branch(X))),
    assertz((user:js_retry_enum(X) :-
        user:js_retry_nested(X))),
    forall(user:js_retry_enum(X),
           format('~w~n', [X])).
