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
:- use_module('../src/unifyweaver/targets/wam_haskell_target', [write_wam_haskell_project/3]).
:- use_module('../src/unifyweaver/targets/wam_fsharp_target', [write_wam_fsharp_project/3]).
:- use_module('../src/unifyweaver/targets/wam_llvm_target',
              [write_wam_llvm_project/3, clear_llvm_foreign_kernel_specs/0]).

:- dynamic user:agg_c/2, user:agg_none/1, user:agg_some/1, user:agg_fail_none/1,
           user:agg_fail_some/1, user:agg_clauses/1, user:agg_once/1, user:agg_test/1,
           user:agg_caller/1, user:agg_filter/1, user:agg_count/1, user:agg_nested/1,
           user:agg_nested_some/1, user:agg_nested_fail/1, user:agg_outer_none/1.

user:agg_c(1, one).
user:agg_c(2, two).

% The caller's other answers stay, after an aggregate without and with answers.
user:agg_none(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, three), L), L == [].
user:agg_some(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, _), _).
user:agg_test(V) :- user:agg_c(V, _), findall(X, ( X = 1, X > 1 ), L), L == [].
% A goal that fails after it fails the clause, for each of them.
user:agg_fail_none(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, three), _), user:agg_c(1, two).
user:agg_fail_some(V) :- user:agg_c(V, _), findall(X, user:agg_c(X, _), _), user:agg_c(1, two).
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

queries([agg_none, agg_some, agg_test, agg_fail_none, agg_fail_some, agg_once, agg_clauses,
         agg_caller, agg_filter, agg_count, agg_nested, agg_nested_some, agg_nested_fail,
         agg_outer_none]).

right_answers(Pred, Answers) :-
    Goal =.. [Pred, V],
    findall(V, user:Goal, Answers).

indicators([user:agg_c/2 | Indicators]) :-
    queries(Preds),
    findall(user:P/1, member(P, Preds), Indicators).

%% wrong_answers(+Target, -Wrong)
%  Wrong is Pred-expected(Answers)-got(Answers) for each predicate whose answers
%  on Target differ from SWI-Prolog's, and Pred-known_wrong_is_right for each
%  known_wrong/2 entry that can go.
wrong_answers(Target, Wrong) :-
    project_dir(Target, Dir),
    setup_call_cleanup(
        make_directory_path(Dir),
        once(( build(Target, Dir),
          queries(Preds),
          findall(Key, ( member(P, Preds), format(string(Key), '~w/1', [P]) ), Keys),
          run(Target, Dir, Keys, Lines) )),
        delete_directory_and_contents(Dir)),
    findall(P-Finding,
            ( member(P, Preds),
              right_answers(P, Right),
              format(string(Key), '~w/1', [P]),
              (   member(Line, Lines), split_string(Line, " ", " ", [Key | Texts])
              ->  maplist([T, A]>>( catch(number_string(A, T), _, fail) -> true ; A = T ), Texts, Got)
              ;   Got = no_output
              ),
              finding(Target, P, Right, Got, Finding) ),
            Wrong).

finding(Target, P, Right, Right, known_wrong_is_right) :-
    !,
    known_wrong(Target, P).
finding(Target, P, Right, Got, expected(Right)-got(Got)) :-
    \+ known_wrong(Target, P).

%% known_wrong(+Target, +Pred)
%  Older faults, which are not about what runs after an aggregate.
% elixir_parallel: the parallel fan-out of a findall runs every clause but the
% first twice, so the lists have repeated elements.
% fsharp_functions: a goal that fails after a call in the same clause does not
% retry the call. The same clause without an aggregate is wrong too.
% llvm: one accumulator for all aggregates, so an inner one drops the answers
% that the outer one has so far.
known_wrong(elixir_parallel, agg_nested).
known_wrong(elixir_parallel, agg_nested_some).
known_wrong(fsharp_functions, agg_filter).
known_wrong(llvm, agg_nested).
known_wrong(llvm, agg_nested_some).

build(elixir, Dir) :- build_elixir(false, Dir).
build(elixir_parallel, Dir) :- build_elixir(true, Dir).
build(haskell, Dir) :-
    indicators(Is),
    write_wam_haskell_project(Is, [no_kernels(true), module_name('uw-hs-answers'), use_hashmap(false)], Dir),
    fixture('Main.hs', Src), directory_file_path(Dir, 'src/Main.hs', Dst), copy_file(Src, Dst),
    run_ok(cabal, ['build', '-v0'], Dir, _).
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

% The oracle itself: what the clauses say.
test(right_answers) :-
    findall(P-A, ( queries(Ps), member(P, Ps), right_answers(P, A) ), All),
    All == [agg_none-[1, 2], agg_some-[1, 2], agg_test-[1, 2], agg_fail_none-[], agg_fail_some-[],
            agg_once-[7], agg_clauses-[10, 20, 2], agg_caller-[10, 20, 2], agg_filter-[1, 2],
            agg_count-[1, 2], agg_nested-[12], agg_nested_some-[12], agg_nested_fail-[],
            agg_outer_none-[1, 2]].

test(elixir, [condition(enabled(elixir, elixir)), Wrong == []]) :-
    wrong_answers(elixir, Wrong).
test(elixir_parallel, [condition(enabled(elixir_parallel, elixir)), Wrong == []]) :-
    wrong_answers(elixir_parallel, Wrong).
test(haskell, [condition(enabled(haskell, cabal)), Wrong == []]) :-
    wrong_answers(haskell, Wrong).
test(fsharp, [condition(enabled(fsharp, dotnet)), Wrong == []]) :-
    wrong_answers(fsharp, Wrong).
test(fsharp_functions, [condition(enabled(fsharp_functions, dotnet)), Wrong == []]) :-
    wrong_answers(fsharp_functions, Wrong).
test(llvm, [condition(enabled(llvm, llc)), Wrong == []]) :-
    wrong_answers(llvm, Wrong).

:- end_tests(wam_aggregate_answers).
