:- encoding(utf8).
% test_wam_aggregate_answers.pl
%
% How often a clause succeeds when it goes on after a findall/3 or
% aggregate_all/3, on the Elixir, Haskell, F# and LLVM WAM runtimes.
%
% A true/false query shows the first answer only, and a findall/3 around the
% clause would use what is being tested. Here a driver in the target's own
% language takes an answer and backtracks into the machine for the next one,
% until it fails (tests/fixtures/aggregate_answers). SWI-Prolog says which
% answers are right.
% tests/test_wam_clause_cut_answers.pl does the same for cuts.
%
%   swipl -q -g run_tests -t halt tests/test_wam_aggregate_answers.pl
%
% A target without its toolchain is skipped. WAM_ANSWERS_TARGETS=elixir,haskell
% limits the run, and a listed target fails if its toolchain is missing.

:- use_module(library(plunit)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('helpers/smoke_paths', [tmp_root/1]).
:- use_module('../src/unifyweaver/targets/wam_target').
:- use_module('../src/unifyweaver/targets/wam_elixir_target', [write_wam_elixir_project/3]).
:- use_module('../src/unifyweaver/targets/wam_haskell_target', [write_wam_haskell_project/3, compile_wam_predicate_to_haskell/4]).
:- use_module('../src/unifyweaver/targets/wam_fsharp_target', [write_wam_fsharp_project/3, compile_wam_predicate_to_fsharp/4]).
:- use_module('../src/unifyweaver/targets/wam_llvm_target',
              [write_wam_llvm_project/3, clear_llvm_foreign_kernel_specs/0,
               compile_wam_predicate_to_llvm/4]).
:- use_module('../src/unifyweaver/targets/wam_wat_target', [compile_wam_predicate_to_wat/4]).
:- use_module('../src/unifyweaver/targets/wam_elixir_lowered_emitter', [lower_predicate_to_elixir/4]).

:- dynamic user:agg_c/2, user:agg_none/1, user:agg_some/1, user:agg_fail_none/1,
           user:agg_fail_some/1, user:agg_clauses/1, user:agg_once/1, user:agg_test/1,
           user:agg_caller/1, user:agg_filter/1, user:agg_count/1, user:agg_nested/1,
           user:agg_nested_some/1, user:agg_nested_fail/1, user:agg_outer_none/1,
           user:agg_fail_list/1, user:agg_ite/1, user:agg_ite_fail/1, user:agg_nested_ite/1,
           user:agg_term/1, user:agg_term_short/1, user:agg_term_nil/1, user:agg_term_count/1,
           user:agg_term_cond/1, user:agg_term_inner/1,
           user:agg_in_cond/1, user:agg_in_arms/1, user:agg_in_fail/1, user:agg_in_nested/1,
           user:agg_in_once/1, user:agg_expr_sum/1, user:agg_d/1, user:agg_e/2,
           user:agg_in_drop_max/1, user:agg_in_drop_min/1, user:agg_in_drop_sum/1,
           user:agg_all_out/1, user:agg_all_out_min/1, user:agg_all_out_alone/1, user:agg_some_out/1,
           user:agg_fork_after/1, user:agg_fork_list/1, user:agg_fork_once/1, user:agg_fork_ite/1,
           user:agg_fork_neg/1, user:agg_fork_two/1.

user:agg_c(1, one).
user:agg_c(2, two).

% The caller's other answers stay, after an aggregate without and with answers.
user:agg_none(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, three), L), L == [].
user:agg_some(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, _), _).
user:agg_test(V) :- user:agg_c(V, _), findall(X, ( X = 1, X > 1 ), L), L == [].
% A goal that fails after it fails the clause, for each of them.
user:agg_fail_none(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, three), _), user:agg_c(1, two).
user:agg_fail_some(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, _), _), user:agg_c(1, two).
user:agg_fail_list(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, _), L), L == [].
% It succeeds once, and the next clauses still run.
user:agg_once(V) :- findall(X, user:agg_c(X, three), _), V = 7.
user:agg_clauses(V) :- findall(X, user:agg_c(X, three), _), V = 10.
user:agg_clauses(20).
user:agg_clauses(V) :- findall(X, user:agg_c(X, two), _), user:agg_c(V, two).
user:agg_caller(V) :- user:agg_clauses(V).
user:agg_filter(V) :- user:agg_c(V, _), user:agg_clauses(W), W =:= 20.
user:agg_count(V) :- user:agg_c(V, _), aggregate_all(count, user:agg_c(_, three), N), N =:= 0.
% One aggregate in the goal of another.
user:agg_nested(V) :-
    findall(N, ( user:agg_c(N, _), findall(Y, user:agg_c(Y, three), M), M == [] ), L),
    L = [A, B], V is 10 * A + B.
user:agg_nested_some(V) :-
    findall(N, ( user:agg_c(N, _), findall(Y, user:agg_c(Y, two), M), M = [K], K =:= 2 ), L),
    L = [A, B], V is 10 * A + B.
user:agg_nested_fail(V) :-
    user:agg_c(V, _), findall(N, ( user:agg_c(N, _), findall(Y, user:agg_c(Y, three), _) ), _),
    user:agg_c(1, two).
user:agg_outer_none(V) :-
    user:agg_c(V, _), findall(M, ( user:agg_c(_, three), findall(Y, user:agg_c(Y, two), M) ), L), L == [].
% The aggregate is in a branch, so labels stand between it, the rest of the
% clause and, in agg_nested_ite, the end of the outer one.
user:agg_ite(V) :-
    user:agg_c(V, _),
    ( V =:= 1 -> findall(X, user:agg_c(X, three), L), L == []
    ; findall(X, user:agg_c(X, two), L), L = [K], K =:= 2 ),
    user:agg_c(_, two).
user:agg_ite_fail(V) :-
    user:agg_c(V, _),
    ( V =:= 1 -> findall(X, user:agg_c(X, three), _) ; findall(X, user:agg_c(X, two), _) ),
    user:agg_c(1, two).
user:agg_nested_ite(V) :-
    user:agg_c(V, _),
    findall(N, ( user:agg_c(N, _),
                 ( N =:= 1 -> findall(Y, user:agg_c(Y, three), M), M == []
                 ; findall(Y, user:agg_c(Y, two), M), M = [K], K =:= 2 ) ), L),
    L = [A, B], A =:= 1, B =:= 2.
% The result is written as a term, which is unified with it.
user:agg_term(V) :- user:agg_c(_, _), findall(X, user:agg_c(X, two), [V]).
user:agg_term_short(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, _), [_]).
user:agg_term_nil(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, three), []).
user:agg_term_count(V) :- user:agg_c(V, _), aggregate_all(count, user:agg_c(_, two), 1).
user:agg_term_cond(V) :-
    user:agg_c(V, _), ( findall(X, ( user:agg_c(X, two), X =:= V ), []) -> true ; fail ).
user:agg_term_inner(V) :-
    findall(K, ( user:agg_c(1, _), findall(Y, user:agg_c(Y, two), [K]) ), [V]).
% aggregate_all/3 inside a branch or another aggregate, with the caller's other
% answers and goals after it.
user:agg_in_cond(V) :-
    user:agg_c(V, _), ( aggregate_all(count, user:agg_c(_, three), N), N > 0 -> fail ; true ).
user:agg_in_arms(V) :-
    user:agg_c(W, _),
    ( W =:= 1 -> aggregate_all(count, user:agg_c(_, three), V)
    ; aggregate_all(max(X), user:agg_c(X, _), V) ),
    user:agg_c(_, two).
user:agg_in_fail(V) :-
    user:agg_c(V, _), ( V =:= 1 -> aggregate_all(max(X), user:agg_c(X, three), _) ; true ).
user:agg_in_nested(V) :-
    aggregate_all(sum(C), ( user:agg_c(_, _), aggregate_all(count, user:agg_c(_, _), C) ), V).
user:agg_in_once(V) :-
    user:agg_c(V, _), once(( user:agg_c(X, _), aggregate_all(count, user:agg_c(_, two), N), X > N )).
user:agg_expr_sum(V) :- user:agg_c(_, _), aggregate_all(sum(X * 2), user:agg_c(X, _), V).
% The inner max or min has no answers for 2, after the outer aggregate has its
% first answer: that one stays, the next one comes, and so do the caller's.
user:agg_d(1).
user:agg_d(2).
user:agg_d(3).
user:agg_e(1, 5).
user:agg_e(3, 7).
user:agg_in_drop_max(V) :-
    user:agg_c(V, _),
    findall(N, ( user:agg_d(N), aggregate_all(max(X), user:agg_e(N, X), _) ), L),
    L = [A, B], A =:= 1, B =:= 3.
user:agg_in_drop_min(V) :-
    user:agg_c(V, _),
    findall(M, ( user:agg_d(N), aggregate_all(min(X), user:agg_e(N, X), M) ), L),
    L = [A, B], A =:= 5, B =:= 7.
user:agg_in_drop_sum(V) :-
    user:agg_c(_, _),
    aggregate_all(sum(N), ( user:agg_d(N), aggregate_all(max(X), user:agg_e(N, X), _) ), V).
% Every answer of a goal with three clauses is rejected by the goal after it:
% the max or min fails, without other answers of the caller and with them.
user:agg_all_out_alone(V) :- V = 1, aggregate_all(max(N), ( user:agg_d(N), N > 5 ), _).
user:agg_all_out(V) :- user:agg_c(V, _), aggregate_all(max(N), ( user:agg_d(N), N > 5 ), _).
user:agg_all_out_min(V) :- user:agg_c(V, _), aggregate_all(min(N), ( user:agg_d(N), N > 5 ), _).
user:agg_some_out(V) :- user:agg_c(V, _), aggregate_all(max(N), ( user:agg_d(N), N * V > 5 ), _).
% The three clauses come after a goal that has another answer.
user:agg_fork_after(V) :- aggregate_all(count, ( user:agg_c(_, _), user:agg_d(_) ), V).
user:agg_fork_list(V) :-
    user:agg_c(V, _), findall(K-N, ( user:agg_c(K, _), user:agg_d(N) ), L),
    L = [_, _, _, K-N|_], K =:= 2, N =:= 1.
% They are in a condition, once/1 or \+, which takes the first answer.
user:agg_fork_once(V) :- aggregate_all(count, once(user:agg_d(_)), V).
user:agg_fork_ite(V) :- aggregate_all(count, ( user:agg_d(_) -> true ; fail ), V).
user:agg_fork_neg(V) :- aggregate_all(count, ( user:agg_c(_, _), \+ user:agg_d(9) ), V).
user:agg_fork_two(V) :- aggregate_all(count, ( user:agg_d(_), user:agg_d(_) ), V).

queries([agg_none, agg_some, agg_test, agg_fail_none, agg_fail_some, agg_once, agg_clauses,
         agg_caller, agg_filter, agg_count, agg_nested, agg_nested_some, agg_nested_fail,
         agg_outer_none, agg_fail_list, agg_ite, agg_ite_fail, agg_nested_ite, agg_term,
         agg_term_short, agg_term_nil, agg_term_count, agg_term_cond, agg_term_inner,
         agg_in_cond, agg_in_arms, agg_in_fail, agg_in_nested, agg_in_once, agg_expr_sum,
         agg_in_drop_max, agg_in_drop_min, agg_in_drop_sum, agg_all_out, agg_all_out_min,
         agg_all_out_alone, agg_some_out, agg_fork_after, agg_fork_list, agg_fork_once,
         agg_fork_ite, agg_fork_neg, agg_fork_two]).

right_answers(Pred, Answers) :-
    Goal =.. [Pred, V],
    findall(V, user:Goal, Answers).

indicators([user:agg_c/2, user:agg_d/1, user:agg_e/2 | Indicators]) :-
    queries(Preds),
    findall(user:P/1, member(P, Preds), Indicators).

%% wrong_answers(+Target, -Wrong)
%  Wrong has Pred-expected(Answers)-got(Answers) for each predicate whose answers
%  on Target are not those of known_wrong/3, or SWI-Prolog's for all others, and
%  Pred-known_wrong_is_right for each known_wrong/3 entry that can go.
wrong_answers(Target, Wrong) :-
    project_dir(Target, Dir),
    setup_call_cleanup(
        make_directory_path(Dir),
        once(( build(Target, Dir),
          queries(Preds),
          findall(Key, ( member(P, Preds), format(string(Key), '~w/1', [P]) ), Keys),
          run(Target, Dir, Keys, Lines) )),
        delete_directory_and_contents(Dir)),
    answers_by_key(Keys, Lines, AllGot),
    findall(P-Finding,
            ( nth1(I, Preds, P), nth1(I, AllGot, Got),
              right_answers(P, Right),
              finding(Target, P, Right, Got, Finding) ),
            Wrong).

%% answers_by_key(+Keys, +Lines, -Answers)
%  Throws unless Lines is one line "<key> <A1> <A2> ..." per key, in order, and
%  nothing else: a driver that stops early must not count as an answer. A word
%  such as timeout stays an atom, which no list of expected answers has.
answers_by_key(Keys, Lines0, Answers) :-
    exclude(==(""), Lines0, Lines),
    (   maplist([Key, Line, Got]>>( split_string(Line, " ", "\r", [Key | Texts]),
                                    maplist(answer, Texts, Got) ),
                Keys, Lines, Answers)
    ->  true
    ;   throw(error(not_one_line_per_predicate(Keys, Lines), _))
    ).

answer(Text, Answer) :-
    (   catch(number_string(Answer0, Text), _, fail) -> Answer = Answer0
    ;   atom_string(Answer, Text)
    ).

finding(Target, P, Right, Got, Finding) :-
    (   known_wrong(Target, P, Recorded)
    ->  (   Got == Right -> Finding = known_wrong_is_right
        ;   Got \== Recorded, Finding = expected(Recorded)-got(Got)
        )
    ;   Got \== Right, Finding = expected(Right)-got(Got)
    ).

%% known_wrong(+Target, +Pred, -Answers)
%  Older faults, which are not about what runs after an aggregate, with the
%  answers that Target gives.
% elixir_parallel: the parallel fan-out of a findall runs every clause but the
% first twice, so the lists have repeated elements.
% haskell_functions: when the first clause of a lowered predicate does not match,
% the answer of the second one comes twice, also without an aggregate.
% A goal that fails after a call in a findall drops its answers: agg_term_cond is
% as wrong with a variable for the result, compared with [] afterwards.
% llvm: one accumulator for all aggregates, so an inner one drops the answers
% that the outer one has so far; max/1 of no answers is 0.
known_wrong(elixir_parallel, agg_nested, []).
known_wrong(elixir_parallel, agg_nested_some, []).
known_wrong(elixir_parallel, agg_ite, [1]).
known_wrong(elixir_parallel, agg_nested_ite, []).
known_wrong(elixir_parallel, agg_term, []).
known_wrong(elixir_parallel, agg_in_drop_max, []).
known_wrong(elixir_parallel, agg_in_drop_min, []).
known_wrong(elixir_parallel, agg_fork_list, []).
known_wrong(haskell_functions, agg_clauses, [10, 20, 2, 2]).
known_wrong(haskell_functions, agg_caller, [10, 20, 2, 2]).
known_wrong(haskell_functions, agg_nested_some, []).
known_wrong(haskell_functions, agg_ite, [1, 1]).
known_wrong(haskell_functions, agg_nested_ite, []).
known_wrong(haskell_functions, agg_term, []).
known_wrong(haskell_functions, agg_term_count, []).
known_wrong(haskell_functions, agg_term_cond, [1, 2]).
known_wrong(haskell_functions, agg_term_inner, []).
known_wrong(haskell_functions, agg_in_arms, [0, 0, 2, 2]).
known_wrong(haskell_functions, agg_in_once, [2]).
known_wrong(llvm, agg_nested, []).
known_wrong(llvm, agg_nested_some, []).
known_wrong(llvm, agg_nested_ite, []).
known_wrong(llvm, agg_in_nested, [2]).
known_wrong(llvm, agg_in_fail, [1, 2]).
known_wrong(llvm, agg_in_drop_max, []).
known_wrong(llvm, agg_in_drop_min, []).
known_wrong(llvm, agg_in_drop_sum, [3, 3]).
known_wrong(llvm, agg_all_out, [1, 2]).
known_wrong(llvm, agg_all_out_min, [1, 2]).
known_wrong(llvm, agg_all_out_alone, [1]).
known_wrong(llvm, agg_some_out, [1, 2]).

build(elixir, Dir) :- build_elixir(false, Dir).
build(elixir_parallel, Dir) :- build_elixir(true, Dir).
build(haskell, Dir) :- build_haskell(interpreter, Dir).
build(haskell_functions, Dir) :- build_haskell(functions, Dir).
build(fsharp, Dir) :- build_fsharp(interpreter, Dir).
build(fsharp_functions, Dir) :- build_fsharp(functions, Dir).

build_elixir(Parallel, Dir) :-
    indicators(Is),
    Options = [intra_query_parallel(Parallel), emit_mode(lowered), module_name('wam_answers'),
               source_module(user)],
    findall(PI-Wam,
            ( member(user:PI, Is), wam_target:compile_predicate_to_wam(user:PI, [], Wam) ),
            Pairs),
    write_wam_elixir_project(Pairs, Options, Dir),
    fixture('answers.exs', Src), directory_file_path(Dir, 'answers.exs', Dst), copy_file(Src, Dst).

build_haskell(Mode, Dir) :-
    indicators(Is),
    write_wam_haskell_project(Is, [no_kernels(true), module_name('uw-hs-answers'), use_hashmap(false),
                                   emit_mode(Mode)], Dir),
    fixture('Main.hs', Src), directory_file_path(Dir, 'src/Main.hs', Dst), copy_file(Src, Dst),
    run_ok(cabal, ['build', '-v0'], Dir, _).

build_fsharp(Mode, Dir) :-
    setenv('DOTNET_CLI_TELEMETRY_OPTOUT', '1'),
    setenv('DOTNET_NOLOGO', '1'),
    indicators(Is),
    write_wam_fsharp_project(Is, [module_name(wam_answers), no_kernels(true), emit_mode(Mode),
                                  conformance_main(true)], Dir),
    directory_file_path(Dir, 'Program.fs', Program),
    read_file_to_string(Program, Text0, []),
    once(sub_string(Text0, Before, _, _, "/// Boolean success signal for a ground 0-arity wrapper")),
    sub_string(Text0, 0, Before, _, Context),
    fixture('main.fs', Src), read_file_to_string(Src, Main, []),
    setup_call_cleanup(open(Program, write, S), format(S, '~s~s', [Context, Main]), close(S)),
    run_ok(dotnet, ['build', '--nologo', '-v', 'q'], Dir, _).

build(llvm, Dir) :-
    indicators(Is),
    directory_file_path(Dir, 'answers.ll', LL),
    host_triple(Triple),
    clear_llvm_foreign_kernel_specs,
    write_wam_llvm_project(Is, [module_name('answers'), target_triple(Triple), target_datalayout('')], LL),
    read_file_to_string(LL, Src, []),
    llvm_count(Src, "@module_code = private constant [", Code),
    llvm_count(Src, "@module_labels = private constant [", Labels),
    queries(Preds),
    length(Preds, Count), numlist(1, Count, Ids),
    maplist(llvm_query(Src), Preds, Ids, Globals, Calls),
    fixture('answers.ll', DriverSrc), read_file_to_string(DriverSrc, Driver, []),
    setup_call_cleanup(
        open(LL, append, S),
        ( format(S, '~n@ans.code = private constant %Instruction* getelementptr ([~w x %Instruction], [~w x %Instruction]* @module_code, i32 0, i32 0)~n', [Code, Code]),
          format(S, '@ans.labels = private constant i32* getelementptr ([~w x i32], [~w x i32]* @module_labels, i32 0, i32 0)~n', [Labels, Labels]),
          format(S, '@ans.code_len = private constant i32 ~w~n@ans.label_len = private constant i32 ~w~n', [Code, Labels]),
          maplist([G]>>format(S, '~s', [G]), Globals),
          format(S, '~s~ndefine i32 @main() {~n', [Driver]),
          maplist([C]>>format(S, '~s', [C]), Calls),
          format(S, '  ret i32 0~n}~n', []) ),
        close(S)),
    run_ok(llc, ['-O2', '-filetype=obj', '-relocation-model=pic', 'answers.ll', '-o', 'answers.o'], Dir, _),
    run_ok(clang, ['answers.o', '-o', 'answers', '-lm'], Dir, _).

% The number in "Prefix<number> x ...".
llvm_count(Src, Prefix, N) :-
    once(sub_string(Src, _, _, After, Prefix)),
    sub_string(Src, _, After, 0, Rest),
    split_string(Rest, " ", "", [Text | _]), number_string(N, Text).

% The key as a C string, and the call that prints the answers of Pred from the
% PC that its own entry function sets.
llvm_query(Src, Pred, Id, Global, Call) :-
    format(string(Entry), 'define i1 @~w(', [Pred]),
    once(sub_string(Src, _, _, After, Entry)),
    sub_string(Src, _, After, 0, Rest),
    SetPc = "call void @wam_set_pc(%WamState* %vm, i32 ",
    once(sub_string(Rest, _, _, After2, SetPc)),
    sub_string(Rest, _, After2, 0, Rest2),
    split_string(Rest2, ")", "", [PC | _]),
    format(string(Key), '~w/1', [Pred]), string_length(Key, Len0), Len is Len0 + 1,
    format(string(Global), '@ans.key~w = private constant [~w x i8] c"~w\\00"~n', [Id, Len, Key]),
    format(string(Call), '  call void @ans.print(i8* getelementptr ([~w x i8], [~w x i8]* @ans.key~w, i32 0, i32 0), i32 ~w)~n',
           [Len, Len, Id, PC]).

host_triple(Triple) :-
    process_create(path(llc), ['--version'], [stdout(pipe(Out)), stderr(null)]),
    read_string(Out, _, Text), close(Out),
    split_string(Text, "\n", " ", Lines),
    member(Line, Lines), string_concat("Default target: ", T, Line), !,
    atom_string(Triple, T).

run(elixir, Dir, Keys, Lines) :-
    run_ok(elixir, ['answers.exs', "WamAnswers" | Keys], Dir, Lines).
run(elixir_parallel, Dir, Keys, Lines) :- run(elixir, Dir, Keys, Lines).
run(haskell, Dir, Keys, Lines) :-
    run_ok(cabal, ['run', '-v0', 'uw-hs-answers', '--' | Keys], Dir, Lines).
run(haskell_functions, Dir, Keys, Lines) :- run(haskell, Dir, Keys, Lines).
run(fsharp, Dir, Keys, Lines) :-
    run_ok(dotnet, ['run', '--no-build', '--' | Keys], Dir, Lines).
run(fsharp_functions, Dir, Keys, Lines) :- run(fsharp, Dir, Keys, Lines).
run(llvm, Dir, _, Lines) :-
    directory_file_path(Dir, answers, Exe),
    run_ok(timeout, ['10', Exe], Dir, Lines).

run_ok(Exe, Args, Dir, Lines) :-
    process_create(path(Exe), Args, [cwd(Dir), stdout(pipe(Out)), stderr(null), process(Pid)]),
    read_string(Out, _, Text), close(Out),
    process_wait(Pid, Status),
    (   Status == exit(0)
    ->  split_string(Text, "\n", "", Lines)
    ;   throw(error(command_failed(Exe, Args, Status, Text), _))
    ).

project_dir(Target, Dir) :-
    tmp_root(Root), get_time(T), Stamp is floor(T * 1000000),
    format(atom(Name), 'wam_answers_~w_~w', [Target, Stamp]),
    directory_file_path(Root, Name, Dir0), absolute_file_name(Dir0, Dir).

:- prolog_load_context(directory, Here), assertz(tests_dir(Here)).
fixture(Name, Path) :-
    tests_dir(Here), atomic_list_concat([Here, '/fixtures/aggregate_answers/', Name], Path).

%% enabled(+Target, +Tool)
enabled(Target, Tool) :-
    (   getenv('WAM_ANSWERS_TARGETS', Text), Text \== ''
    ->  atomic_list_concat(Names, ',', Text), memberchk(Target, Names)
    ;   catch(absolute_file_name(path(Tool), _, [access(execute), file_errors(fail)]), _, fail)
    ).

:- begin_tests(wam_aggregate_answers).

aggregate_code(Shape, Wam) :-
    code_lines(Shape, Lines),
    atomic_list_concat(['p/1:' | Lines], '\n    ', Wam).

code_lines(nested, [B1, B2, 'end_aggregate X4', 'end_aggregate X3', proceed]) :- begins(B1, B2).
code_lines(no_end, [B1, proceed]) :- begins(B1, _).
code_lines(inner_only, [B1, B2, 'end_aggregate X4', proceed]) :- begins(B1, B2).
code_lines(no_begin, ['end_aggregate X3', proceed]).
code_lines(clause_ends, [B1, proceed, 'end_aggregate X3', proceed]) :- begins(B1, _).
begins('begin_aggregate count, X3, A1', 'begin_aggregate count, X4, X5').

compile_code(elixir, Wam, Code) :- lower_predicate_to_elixir(p/1, Wam, [module_name(m)], Code).
compile_code(haskell, Wam, Code) :- compile_wam_predicate_to_haskell(p/1, Wam, [], Code).
compile_code(fsharp, Wam, Code) :- compile_wam_predicate_to_fsharp(p/1, Wam, [], Code).
compile_code(llvm, Wam, Code) :- compile_wam_predicate_to_llvm(p/1, Wam, [], Code).
compile_code(wat, Wam, Code) :- compile_wam_predicate_to_wat(p/1, Wam, [], Code).

% The oracle itself: what the clauses say.
test(right_answers) :-
    findall(P-A, ( queries(Ps), member(P, Ps), right_answers(P, A) ), All),
    All == [agg_none-[1, 2], agg_some-[1, 2], agg_test-[1, 2], agg_fail_none-[], agg_fail_some-[],
            agg_once-[7], agg_clauses-[10, 20, 2], agg_caller-[10, 20, 2], agg_filter-[1, 2],
            agg_count-[1, 2], agg_nested-[12], agg_nested_some-[12], agg_nested_fail-[],
            agg_outer_none-[1, 2], agg_fail_list-[], agg_ite-[1, 2], agg_ite_fail-[],
            agg_nested_ite-[1, 2], agg_term-[2, 2], agg_term_short-[], agg_term_nil-[1, 2],
            agg_term_count-[1, 2], agg_term_cond-[1], agg_term_inner-[2],
            agg_in_cond-[1, 2], agg_in_arms-[0, 2], agg_in_fail-[2], agg_in_nested-[4],
            agg_in_once-[1, 2], agg_expr_sum-[6, 6],
            agg_in_drop_max-[1, 2], agg_in_drop_min-[1, 2], agg_in_drop_sum-[4, 4],
            agg_all_out-[], agg_all_out_min-[], agg_all_out_alone-[], agg_some_out-[2],
            agg_fork_after-[6], agg_fork_list-[1, 2], agg_fork_once-[1], agg_fork_ite-[1],
            agg_fork_neg-[2], agg_fork_two-[9]].

% Code with an aggregate that does not end, or ends twice, is refused by every
% target: it must not find the end_aggregate of the next predicate, or go on at
% PC 0. A nested pair is fine, and each begin_aggregate gets its own end.
test(unmatched, [forall(( member(Target, [elixir, haskell, fsharp, llvm, wat]),
                          member(Shape, [no_end, inner_only, no_begin, clause_ends]) )),
                 throws(error(wam_unmatched_aggregate(_, _), _))]) :-
    aggregate_code(Shape, Wam), compile_code(Target, Wam, _).
test(matched, [forall(member(Target, [elixir, haskell, fsharp, llvm, wat]))]) :-
    once(( aggregate_code(nested, Wam), compile_code(Target, Wam, _) )).
test(own_continuation) :-
    once(( aggregate_code(nested, Wam), compile_code(elixir, Wam, Code) )),
    findall(B, sub_string(Code, B, _, _, "set_aggregate_continuation(state, &clause_P1_k2/1)"), [Outer]),
    findall(B, sub_string(Code, B, _, _, "set_aggregate_continuation(state, &clause_P1_k1/1)"), [Inner]),
    Outer < Inner.

% What counts as a complete run, and that a known fault excuses one list only.
test(one_line_per_predicate) :-
    answers_by_key(["a/1", "b/1", "c/1"], ["a/1 1 2", "b/1", "c/1 timeout", ""], Answers),
    Answers == [[1, 2], [], [timeout]].
test(missing_line, throws(error(not_one_line_per_predicate(_, _), _))) :-
    answers_by_key(["a/1", "b/1"], ["a/1 1"], _).
test(repeated_line, throws(error(not_one_line_per_predicate(_, _), _))) :-
    answers_by_key(["a/1", "b/1"], ["a/1 1", "a/1 1", "b/1"], _).
test(other_output, throws(error(not_one_line_per_predicate(_, _), _))) :-
    answers_by_key(["a/1"], ["a/1 1", "crash"], _).
test(known_wrong_is_exact) :-
    known_wrong(haskell_functions, agg_ite, Recorded),
    \+ finding(haskell_functions, agg_ite, [1, 2], Recorded, _),
    forall(member(Got, [[timeout], [undefined], [9 | Recorded]]),
           finding(haskell_functions, agg_ite, [1, 2], Got, expected(Recorded)-got(Got))),
    finding(haskell_functions, agg_ite, [1, 2], [1, 2], known_wrong_is_right).

test(elixir, [condition(enabled(elixir, elixir)), Wrong == []]) :-
    wrong_answers(elixir, Wrong).
test(elixir_parallel, [condition(enabled(elixir_parallel, elixir)), Wrong == []]) :-
    wrong_answers(elixir_parallel, Wrong).
test(haskell, [condition(enabled(haskell, cabal)), Wrong == []]) :-
    wrong_answers(haskell, Wrong).
test(haskell_functions, [condition(enabled(haskell_functions, cabal)), Wrong == []]) :-
    wrong_answers(haskell_functions, Wrong).
test(fsharp, [condition(enabled(fsharp, dotnet)), Wrong == []]) :-
    wrong_answers(fsharp, Wrong).
test(fsharp_functions, [condition(enabled(fsharp_functions, dotnet)), Wrong == []]) :-
    wrong_answers(fsharp_functions, Wrong).
test(llvm, [condition(enabled(llvm, llc)), Wrong == []]) :-
    wrong_answers(llvm, Wrong).

:- end_tests(wam_aggregate_answers).
