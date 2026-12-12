:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
%
% test_wam_elixir_lowered_ite.pl
%
% End-to-end execution test for WAM-Elixir if-then-else / negation / once
% lowering. Counterpart to the Go / Rust / C++ / Haskell / F# / Clojure /
% LLVM lowered-ITE exec tests.
%
% The WAM-Elixir lowered emitter compiles ( Cond -> Then ; Else ), \+ Goal
% and once/1 through genuine choice points (try_me_else pushes a CP for the
% else branch; the soft cut commits by dropping it). That control flow was
% UNIMPLEMENTED before the change this test guards: cut_ite raised
% "TODO: cut_ite" at runtime, the then-branch's `jump` to the continuation
% raised "TODO: jump", and the else branch never reached its continuation
% (it returned a raw mid-execution state). So every predicate containing an
% if-then-else crashed or returned a wrong answer. This test pins:
%
%   * simple ITE         — eite/2;
%   * negation (\+)       — eneg/1 (commit is the !/0 builtin: then = fail/0,
%                          else = true/0, run after a trail rollback);
%   * sequential ITEs    — eseqite/3 (two sibling blocks);
%   * nested ITEs         — enestite/2 (inner block in the then-arm — its
%                          inner try_me_else is a body-position choice point).
%
% It also exercises the shared head-arg setup (allocate / get_variable
% before the try_me_else) being snapshotted by the choice point so the else
% branch still sees the permanent registers.
%
% Reuses the classic-programs driver (tests/elixir_e2e/run_classic.exs):
% `elixir run_classic.exs <ModuleCamel> <pred/arity> <args...>` prints
% "true"/"false". Gated on `elixir` being on PATH.

:- use_module(library(plunit)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/targets/wam_target').
:- use_module('../src/unifyweaver/targets/wam_elixir_target').

:- dynamic user:eite/2.
:- dynamic user:eneg/1.
:- dynamic user:eseqite/3.
:- dynamic user:enestite/2.
:- dynamic user:eframe_pick/1.
:- dynamic user:eframe_id/2.
:- dynamic user:eframe_a/1.
:- dynamic user:eframe_a_ok/1.
:- dynamic user:eframe_b/1.
:- dynamic user:eframe_b_ok/1.
:- dynamic user:eframe_or/1.
:- dynamic user:eframe_or_ok/1.
:- dynamic user:eframe_join/3.
:- dynamic user:eframe_join_else/1.
:- dynamic user:eframe_join_then/1.

user:eite(X, Y)       :- ( X > 0 -> Y = pos ; Y = nonpos ).
user:eneg(X)          :- \+ X > 0.
user:eseqite(X, Y, Z) :- ( X > 0 -> Y = pos ; Y = nonpos ),
                         ( X > 5 -> Z = big ; Z = small ).
user:enestite(X, Y)   :- ( X > 0 -> ( X > 10 -> Y = big ; Y = small ) ; Y = neg ).

% Second answer of a callee after the caller has returned and
% deallocated. eframe_a_ok asks for Z = q, so the first answer (p)
% fails in the caller and backtracking must restore eframe_a's frame
% and re-enter the if-then-else. eframe_b_ok is the same shape with a
% call in each arm. eframe_or_ok fails the left arm in the caller and
% takes the right arm, whose call has to fall through to the
% continuation instead of returning nil.
user:eframe_pick(then).
user:eframe_pick(else).
user:eframe_id(X, X).
user:eframe_a(Z) :-
    user:eframe_pick(A),
    ( A = then -> Z = p ; Z = q ).
user:eframe_a_ok(x) :-
    user:eframe_a(Z), Z = q.
user:eframe_b(Z) :-
    user:eframe_pick(A),
    ( A = then -> user:eframe_id(p, Z) ; user:eframe_id(q, Z) ).
user:eframe_b_ok(x) :-
    user:eframe_b(Z), Z = q.
user:eframe_or(Z) :-
    ( user:eframe_id(q, Z)
    ; user:eframe_id(p, Z)
    ).
user:eframe_or_ok(x) :-
    user:eframe_or(Z), Z = p.
% Both arms write W and the continuation reads it. The caller then
% builds a structure into an A-register that still holds W. That
% put_structure must not bind W (else q(W) = q(a) fails, and the
% then-arm's shared W becomes a cycle that ==/2 walks forever).
user:eframe_join(Flag, Z, A) :-
    ( Flag = yes
    -> user:eframe_id(p(f(W), W), Z)
    ;  user:eframe_id(q(W), Z)
    ),
    user:eframe_id(A, W).
user:eframe_join_else(x) :-
    user:eframe_join(no, Z, A), Z = q(a), A == a.
user:eframe_join_then(x) :-
    user:eframe_join(yes, Z, A), Z = p(f(X), Y), X == Y, A == X.

elixir_available :-
    catch(( process_create(path(elixir), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

:- begin_tests(wam_elixir_lowered_ite, [condition(elixir_available)]).

test(ite_exec_parity) :-
    Dir = 'output/test_wam_elixir_ite_exec',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    % 1. Compile each predicate to WAM and write the lowered Elixir project.
    Preds = [eite/2, eneg/1, eseqite/3, enestite/2],
    findall(N/A-W,
            ( member(N/A, Preds),
              wam_target:compile_predicate_to_wam(N/A, [], W) ),
            Pairs),
    write_wam_elixir_project(Pairs,
        [module_name('wam_elixir_ite'), emit_mode(lowered),
         source_module(user)], Dir),
    % Sanity: the predicates must actually be lowered (their per-pred
    % modules emitted), else the test would pass vacuously.
    forall(member(F, ['eite.ex', 'eneg.ex', 'eseqite.ex', 'enestite.ex']),
           ( atomic_list_concat([Dir, '/lib/', F], P),
             assertion(exists_file(P)) )),
    % 2. Copy the shared driver into the project root.
    classic_driver_path(DriverSrc),
    atomic_list_concat([Dir, '/run_classic.exs'], DriverDst),
    copy_file(DriverSrc, DriverDst),
    % 3. Run each case and assert the outcome.
    Cases = [ "true"-(eite/2)-['5', pos],
              "false"-(eite/2)-['5', nonpos],
              "true"-(eite/2)-['-1', nonpos],
              "false"-(eite/2)-['-1', pos],
              "false"-(eneg/1)-['5'],
              "true"-(eneg/1)-['-1'],
              "true"-(eneg/1)-['0'],
              "true"-(eseqite/3)-['10', pos, big],
              "false"-(eseqite/3)-['10', pos, small],
              "true"-(eseqite/3)-['3', pos, small],
              "true"-(eseqite/3)-['-1', nonpos, small],
              "true"-(enestite/2)-['20', big],
              "true"-(enestite/2)-['5', small],
              "true"-(enestite/2)-['-1', neg],
              "false"-(enestite/2)-['20', small] ],
    forall(member(Want-(Pred/Arity)-Args, Cases),
           ( format(atom(PredKey), '~w/~w', [Pred, Arity]),
             run_elixir_ite(Dir, PredKey, Args, Got),
             ( Got == Want
             -> true
             ;  format(user_error,
                  "~n[elixir ite] ~w(~w): got ~w want ~w~n",
                  [PredKey, Args, Got, Want]),
                throw(elixir_ite_mismatch(PredKey, Args, Want, Got))
             ) )),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

% Backtracking into a callee after it has returned. The caller has
% deallocated, so the callee's choice point must restore that frame
% and resume the code after the call (the if-then-else, or the right
% arm of the disjunction).
test(frame_restore_after_return) :-
    Dir = 'output/test_wam_elixir_frame_restore',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    Preds = [eframe_pick/1, eframe_id/2, eframe_a/1, eframe_a_ok/1,
             eframe_b/1, eframe_b_ok/1, eframe_or/1, eframe_or_ok/1,
             eframe_join/3, eframe_join_else/1, eframe_join_then/1],
    findall(N/A-W,
            ( member(N/A, Preds),
              wam_target:compile_predicate_to_wam(N/A, [], W) ),
            Pairs),
    write_wam_elixir_project(Pairs,
        [module_name('wam_elixir_ite'), emit_mode(lowered),
         source_module(user)], Dir),
    classic_driver_path(DriverSrc),
    atomic_list_concat([Dir, '/run_classic.exs'], DriverDst),
    copy_file(DriverSrc, DriverDst),
    Cases = [ "true"-(eframe_a/1)-[p],
              "true"-(eframe_a_ok/1)-[x],
              "true"-(eframe_b/1)-[p],
              "true"-(eframe_b_ok/1)-[x],
              "true"-(eframe_or/1)-[q],
              "true"-(eframe_or_ok/1)-[x],
              "true"-(eframe_join_else/1)-[x],
              "true"-(eframe_join_then/1)-[x] ],
    forall(member(Want-(Pred/Arity)-Args, Cases),
           ( format(atom(PredKey), '~w/~w', [Pred, Arity]),
             run_elixir_ite(Dir, PredKey, Args, Got),
             ( Got == Want
             -> true
             ;  format(user_error,
                  "~n[elixir frame] ~w(~w): got ~w want ~w~n",
                  [PredKey, Args, Got, Want]),
                throw(elixir_frame_mismatch(PredKey, Args, Want, Got))
             ) )),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

:- end_tests(wam_elixir_lowered_ite).

%% Resolved at consult time: reuse the classic-programs e2e driver.
:- ( prolog_load_context(directory, Dir),
     directory_file_path(Dir, 'elixir_e2e/run_classic.exs', P),
     assertz(ite_driver_path_fact(P))
   ; true ).
classic_driver_path(P) :- ite_driver_path_fact(P).

%% run_elixir_ite(+ProjectDir, +PredKey, +Args, -Output)
%  Invoke the driver; Output is the last non-empty stdout line ("true" /
%  "false"). The compiler emits unused-variable warnings to stderr on the
%  per-invocation recompile, which we discard.
run_elixir_ite(ProjectDir, PredKey, Args, Output) :-
    absolute_file_name(ProjectDir, AbsDir),
    atom_string(PredKey, PredStr),
    maplist([A, S]>>(atom_string(A, S)), Args, ArgStrs),
    append(['run_classic.exs', "WamElixirIte", PredStr], ArgStrs, ProcArgs),
    process_create(path(elixir), ProcArgs,
                   [cwd(AbsDir), stdout(pipe(Out)), stderr(null),
                    process(Pid)]),
    read_string(Out, _, OutStr0), close(Out),
    process_wait(Pid, _),
    split_string(OutStr0, "\n", " \t\r", Lines0),
    exclude(==(""), Lines0, Lines),
    ( last(Lines, Last) -> Output = Last ; Output = "" ).
