:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
%
% Every answer, in order, of clauses that go on after a call, on the F# WAM in
% both emit modes, compared with SWI-Prolog. A driver takes an answer and
% backtracks into the machine for the next one (tests/fixtures/
% fsharp_redo_answers), so no findall/3 hides what a call leaves behind.
%
% It also asks the runtime whether the builtins that a lowered function runs
% itself (det_builtin_fs/1) leave the choice points alone.
%
%   swipl -q -g run_tests -t halt tests/test_wam_fsharp_redo_answers.pl

:- use_module(library(plunit)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('helpers/smoke_paths', [tmp_root/1]).
:- use_module('../src/unifyweaver/targets/wam_fsharp_target', [write_wam_fsharp_project/3]).
:- use_module('../src/unifyweaver/targets/wam_fsharp_lowered_emitter', []).

:- discontiguous user:rd/1.
:- dynamic user:rd_f/2.

% rd(Name): Name/1 is asked for all its answers.

user:rd_c(1).
user:rd_c(2).
user:rd_c(3).
user:rd_k(1, one).
user:rd_k(2, two).
user:rd_k(3, one).

% The call gives its next answer when a later goal fails.
user:rd(rd_reject).
user:rd_reject(V) :- user:rd_c(V), V > 1.
% Two calls, and a predicate with two calls inside another.
user:rd(rd_two).
user:rd_two(V) :- user:rd_c(A), user:rd_c(B), V is 10 * A + B.
user:rd(rd_two_filter).
user:rd_two_filter(V) :- user:rd_c(A), user:rd_c(B), A + B =:= 4, V is 10 * A + B.
user:rd(rd_three).
user:rd_three(V) :- user:rd_two(A), user:rd_c(B), A > 21, V is 10 * A + B.
user:rd(rd_last).
user:rd_last(V) :- user:rd_c(_), user:rd_last1(V).
user:rd_last1(V) :- user:rd_k(V, one).
user:rd(rd_member).
user:rd_member(V) :- member(A, [1, 2]), member(B, [A, 7]), V is 10 * A + B.
user:rd(rd_branch).
user:rd_branch(V) :- user:rd_c(X), ( X > 1 -> user:rd_k(V, one) ; V = 8 ).

% A clause that fails, before or after a call, and a later one that matches.
user:rd(rd_later).
user:rd_later(V) :- user:rd_c(V), V > 5.
user:rd_later(V) :- user:rd_c(V), V > 1.
user:rd_later(9).
user:rd(rd_first_head).
user:rd_first_head(V) :- user:rd_head(2, V).
user:rd_head(X, V) :- X < 2, V = 10.
user:rd_head(X, V) :- user:rd_c(C), V is X * C.
user:rd_head(X, V) :- X > 1, V = 20.

% The caller's alternatives stay when a clause of the callee fails or cuts.
user:rd(rd_caller).
user:rd_caller(V) :- user:rd_c(V), user:rd_callee(V).
user:rd_callee(X) :- X > 2, user:rd_c(_), X < 3.
user:rd_callee(X) :- X < 3.
user:rd(rd_caller_more).
user:rd_caller_more(V) :- user:rd_c(V), user:rd_more(V).
user:rd_more(X) :- user:rd_c(Y), Y > X.
user:rd(rd_cut_after_call).
user:rd_cut_after_call(V) :- user:rd_c(A), user:rd_first(B), V is 10 * A + B.
user:rd_first(B) :- user:rd_c(B), B > 1, !.
user:rd_first(9).
user:rd(rd_cut_then_fail).
user:rd_cut_then_fail(V) :- user:rd_c(V), user:rd_cut_fail(V).
user:rd_cut_fail(X) :- X > 1, !, X > 2.
user:rd_cut_fail(_).

% The facts of a table, with the key bound, free and from a call.
:- forall(between(1, 70, N), ( K is N mod 10, assertz(user:rd_f(K, N)) )).
user:rd(rd_key_bound).
user:rd_key_bound(V) :- user:rd_f(3, V).
user:rd(rd_key_free).
user:rd_key_free(V) :- user:rd_f(K, V), K > 3, V < 18.
user:rd(rd_key_call).
user:rd_key_call(V) :- user:rd_c(A), user:rd_f(A, B), B < 14, V is 100 * A + B.
user:rd(rd_two_tables).
user:rd_two_tables(V) :- user:rd_f(1, A), A < 22, user:rd_f(2, B), B < 23, V is 100 * A + B.

% A negation commits locally. The same thing written out cuts the clause, and
% the WAM text of the two is the same.
user:rd(rd_negation).
user:rd_negation(V) :- user:rd_c(V), user:rd_neg(V).
user:rd_neg(X) :- \+ X > 1.
user:rd_neg(_).
user:rd(rd_written).
user:rd_written(V) :- user:rd_c(V), user:rd_wri(V).
user:rd_wri(X) :- ( X > 1, !, fail ; true ).
user:rd_wri(_).
user:rd(rd_negation_true).
user:rd_negation_true(V) :- user:rd_c(V), user:rd_nt.
user:rd_nt :- \+ true.
user:rd_nt.
user:rd(rd_written_true).
user:rd_written_true(V) :- user:rd_c(V), user:rd_wt.
user:rd_wt :- ( true, !, fail ; true ).
user:rd_wt.
% Both in one predicate, and a cut in a negation.
user:rd(rd_both).
user:rd_both(V) :- user:rd_c(V), user:rd_bo(V).
user:rd_bo(X) :- ( X > 2, !, fail ; true ).
user:rd_bo(X) :- ( X > 1, !, fail ; true ), X > 0.
user:rd_bo(_).
user:rd(rd_negation_call).
user:rd_negation_call(V) :- user:rd_c(V), user:rd_nc(V).
user:rd_nc(X) :- \+ user:rd_k(X, one).
user:rd_nc(_).

% An index that jumps into the clause chain, with the caller's choice point on
% the stack.
user:rd(rd_index).
user:rd_index(V) :- user:rd_c(A), user:rd_q(3, B), V is 100 * A + B.
user:rd_q(1, 10).
user:rd_q(3, 20).
user:rd_q(_, 30).
user:rd(rd_index_second).
user:rd_index_second(V) :- user:rd_c(V), user:rd_g(V, 1).
user:rd_g(X, 1) :- X > 1.
user:rd_g(X, 2) :- X > 1.
user:rd_g(_, 3).

%% known_wrong(+Mode, +Name, -Answers)
%  Older faults of the interpreter mode, with the answers it gives. The
%  functions mode has them where it leaves the clause to the run loop.
% rd_cut_after_call: backtracking into rd_c/1 does not bring back the barrier that
% its first return took off, so the cut also drops the caller's choice point.
known_wrong(interpreter, rd_cut_after_call, [12]).
known_wrong(functions, rd_cut_after_call, [12]).
% rd_index: the jump lands on a retry_me_else without a choice point of its own,
% so it changes the caller's.
known_wrong(interpreter, rd_index, [120]).
known_wrong(functions, rd_index, [120]).
% rd_negation, rd_negation_true, rd_negation_call: the commit of a negation cuts the clause.
known_wrong(interpreter, rd_negation, [1, 1]).
known_wrong(interpreter, rd_negation_true, []).
known_wrong(interpreter, rd_negation_call, [2, 2]).
known_wrong(functions, rd_negation_call, [2, 2]).
% rd_index_second: switch_on_constant_a2 looks up the first argument.
known_wrong(interpreter, rd_index_second, []).

right_answers(Name, Answers) :-
    Goal =.. [Name, V],
    findall(V, user:Goal, Answers).

indicators(Is) :-
    findall(user:N/A, ( current_predicate(user:N/A), sub_atom(N, 0, _, _, rd_) ), Is0),
    sort(Is0, Is).

build(Mode, Dir) :-
    tmp_root(Root), get_time(T), Stamp is floor(T * 1000000),
    format(atom(Name), 'wam_fsharp_redo_~w_~w', [Mode, Stamp]),
    directory_file_path(Root, Name, Dir0), absolute_file_name(Dir0, Dir),
    setenv('DOTNET_CLI_TELEMETRY_OPTOUT', '1'),
    setenv('DOTNET_NOLOGO', '1'),
    indicators(Is),
    write_wam_fsharp_project(Is, [module_name(wam_redo), no_kernels(true), emit_mode(Mode),
                                  conformance_main(true)], Dir),
    directory_file_path(Dir, 'Program.fs', Program),
    read_file_to_string(Program, Text0, []),
    once(sub_string(Text0, Before, _, _, "/// Boolean success signal for a ground 0-arity wrapper")),
    sub_string(Text0, 0, Before, _, Context),
    main_file(MainFile), read_file_to_string(MainFile, Main, []),
    setup_call_cleanup(open(Program, write, S), format(S, '~s~s', [Context, Main]), close(S)),
    run_ok(['build', '--nologo', '-v', 'q'], Dir, _).

:- prolog_load_context(directory, Here),
   atom_concat(Here, '/fixtures/fsharp_redo_answers/main.fs', Path),
   assertz(main_file(Path)).

run_ok(Args, Dir, Lines) :-
    process_create(path(dotnet), Args, [cwd(Dir), stdout(pipe(Out)), stderr(null), process(Pid)]),
    read_string(Out, _, Text), close(Out),
    process_wait(Pid, Status),
    (   Status == exit(0)
    ->  split_string(Text, "\n", "\r", Lines0), exclude(==(""), Lines0, Lines)
    ;   throw(error(command_failed(Args, Status, Text), _))
    ).

with_project(Mode, Dir, Goal) :-
    setup_call_cleanup(build(Mode, Dir), once(Goal),
                       ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true )).

%% ask(+Dir, +Args, -Pairs)
%  Pairs has Key-Words for each line, in order.
ask(Dir, Args, Pairs) :-
    run_ok(['run', '--no-build', '--'|Args], Dir, Lines),
    maplist([Line, Key-Words]>>( split_string(Line, " ", "", [KeyText|Texts]),
                                 atom_string(Key, KeyText), maplist(word, Texts, Words) ),
            Lines, Pairs).

word(Text, Word) :-
    ( catch(number_string(Number, Text), _, fail) -> Word = Number ; atom_string(Word, Text) ).

findings(Mode, Dir, Findings) :-
    findall(N, user:rd(N), Names),
    findall(Key, ( member(N, Names), atom_concat(N, '/1', Key) ), Keys),
    ask(Dir, Keys, Pairs),
    pairs_keys(Pairs, Got), assertion(Got == Keys),
    findall(Finding,
            ( member(Key-Answers, Pairs), atom_concat(N, '/1', Key),
              right_answers(N, Right), finding(Mode, N, Right, Answers, Finding) ),
            Findings).

finding(Mode, N, Right, Got, N-Finding) :-
    (   known_wrong(Mode, N, Recorded)
    ->  (   Got == Right -> Finding = known_wrong_is_right
        ;   Got \== Recorded, Finding = [expected(Recorded), got(Got)]
        )
    ;   Got \== Right, Finding = [expected(Right), got(Got)]
    ).

%% builtin_keys(+Dir, -Keys)
%  Every name/arity that a BuiltinCall case of the generated runtime names.
builtin_keys(Dir, Keys) :-
    directory_file_path(Dir, 'WamRuntime.fs', File),
    read_file_to_string(File, Text, []),
    findall(Key,
            ( sub_string(Text, _, _, After, "| BuiltinCall (\""), sub_string(Text, _, After, 0, Rest),
              once(sub_string(Rest, End, _, _, "\"")), sub_string(Rest, 0, End, _, Raw),
              atomic_list_concat(Parts, '\\\\', Raw), atomic_list_concat(Parts, '\\', Key) ),
            Keys0),
    sort(Keys0, Keys).

dotnet :- catch(absolute_file_name(path(dotnet), _, [access(execute), file_errors(fail)]), _, fail).

:- begin_tests(wam_fsharp_redo_answers).

test(interpreter, [condition(dotnet), Wrong == []]) :-
    with_project(interpreter, Dir, findings(interpreter, Dir, Wrong)).

test(functions, [condition(dotnet), Wrong-Leaving-Unknown == []-[]-[]]) :-
    with_project(functions, Dir,
        ( findings(functions, Dir, Wrong), builtins(Dir, Leaving, Unknown) )).

:- end_tests(wam_fsharp_redo_answers).

%% builtins(+Dir, -Leaving, -Unknown)
%  Leaving: builtins that a lowered function runs itself although `step` leaves
%  a choice point or goes elsewhere. Unknown: ones that no sample succeeds with.
builtins(Dir, Leaving, Unknown) :-
    builtin_keys(Dir, Keys),
    ask(Dir, ['--builtins'|Keys], Pairs),
    pairs_keys(Pairs, Got), assertion(Got == Keys),
    % The samples do find the builtins that leave a choice point.
    assertion(forall(member(Key, ['member/2', 'select/3']), memberchk(Key-[choice], Pairs))),
    findall(Key-What, ( member(Key-[What], Pairs), native(Key), memberchk(What, [choice, other]) ), Leaving),
    findall(Key, ( member(Key-[never], Pairs), native(Key), Key \== 'fail/0' ), Unknown).

native(Key) :- atom_string(Key, S), wam_fsharp_lowered_emitter:det_builtin_fs(S).
