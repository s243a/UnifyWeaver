:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Test-only, read a source file and print one named package member.
:- use_module('../../src/unifyweaver/targets/antt_sidecars').
:- use_module(library(readutil), []).
:- use_module(library(lists), [member/2]).
:- initialization(main, main).

main :-
    set_stream(user_output, encoding(utf8)),
    set_stream(user_error, encoding(utf8)),
    current_prolog_flag(argv, Args),
    catch(run(Args), Error, report(Error)).
run(['--source', Path, '--part', Part]) :-
    !, emit(factorial_nat, Path, Part).
run(['--profile', Profile, '--source', Path, '--part', Part]) :-
    !, emit(Profile, Path, Part).
run(_) :- throw(refused(usage)).

emit(Profile, Path, Part) :-
    setup_call_cleanup(open(Path, read, S, [encoding(utf8)]),
                       read_string(S, 16385, Text), close(S)),
    antt_sidecar_package(Profile, Text, Package),
    Package = package(_, Profile, Files),
    ( part(Part, Rel), member(file(Rel, Content), Files)
    -> format('~s',[Content]), halt(0)
    ;  throw(refused(usage))
    ).

part(project, 'antt-project.json').
part(lib, 'src/Lib.antt').
part(model, 'src/Model.antt').
part(consumer, 'src/Consumer.antt').

report(refused(Reason)) :- !,
    format(user_error, 'REFUSED ~q~n', [Reason]), halt(2).
report(Error) :-
    format(user_error, 'ERROR ~q~n', [Error]), halt(3).
