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
:- dynamic user:fact_a/1.
:- dynamic user:wh_const/0.
:- dynamic user:ewh_cyc/0.
:- dynamic user:ewh_cyc_ne/0.
:- dynamic user:ewh_plain/0.
:- dynamic user:ewh_plain_ne/0.
:- dynamic user:ewh_share/0.
:- dynamic user:ewh_two/0.
:- dynamic user:ewh_nest/0.
:- dynamic user:ewh_unfold/0.
:- dynamic user:ewh_unfold_ne/0.
:- dynamic user:ewh_cyc_neop/0.
:- dynamic user:earg_share/0.
:- dynamic user:estale_id/1.
:- dynamic user:estale_q/1.
:- dynamic user:estale_fresh/0.
:- dynamic user:estale_same/0.
:- dynamic user:estale_other/0.
:- dynamic user:earg_oor/0.
:- dynamic user:earg_zero/0.
:- dynamic user:earg_compound/0.
:- dynamic user:earg_slash1/0.
:- dynamic user:earg_slash2/0.
:- dynamic user:earg_slash3/0.

% Y is born as a set_variable write-hole inside f(Y). fact_a/1 reads
% that argument with get_constant. The read must treat the hole as an
% ordinary variable and bind it, so Y == a holds (SWI).
user:fact_a(a).
user:wh_const :- T = f(Y), user:fact_a(Y), Y == a, T == f(a).

% Cyclic terms. SWI: X == X, two separate f-cycles are equal, and
% f(f(X)) with X = f(f(X)) is the same tree as Y = f(Y). A different
% functor is not. \==/2 is the negation. Acyclic controls stay as they are.
% ==/2 compares the heap directly; it must not hang on a cycle.
user:ewh_cyc :- X = f(X), X == X.
user:ewh_cyc_ne :- X = f(X), X == g(a).
user:ewh_cyc_neop :- X = f(X), X \== g(a).
user:ewh_plain :- X = f(a), X == f(a).
user:ewh_plain_ne :- X = f(a), X == f(b).
user:ewh_share :- X = f(Y, Y), Y = g(a), X == f(g(a), g(a)).
user:ewh_two :- X = f(X), Y = f(Y), X == Y.
user:ewh_nest :- Y = f(g(a)), Y == f(g(a)).
user:ewh_unfold :- X = f(f(X)), Y = f(Y), X == Y.
user:ewh_unfold_ne :- X = f(f(X)), Y = f(Y), X \== Y.

% arg/3. SWI: arg(1, f(Y), A) shares A with Y. After a call that leaves
% `a` in the register a fresh A will occupy, arg(1, f(b), A) still
% yields b. An A that is already b succeeds; an A that is already c fails.
user:earg_share :- X = f(Y), arg(1, X, A), A == Y.
user:estale_id(_).
user:estale_q(f(_, _, _, _, Y5, _, _)) :- user:estale_id(Y5).
user:estale_fresh :-
    user:estale_q(f(a, a, a, a, a, a, a)),
    T = f(b), arg(1, T, A), A == b.
user:estale_same :- T = f(b), A = b, arg(1, T, A).
user:estale_other :- T = f(b), A = c, arg(1, T, A).
% Fixed index past the functor arity fails. arg(0, ...) is also a
% fixed index; SWI fails it (a negative index raises).
user:earg_oor :- T = f(a), arg(2, T, _).
user:earg_zero :- T = f(a), arg(0, T, _).
% Dest is a compound, not a fresh variable. Unifying g(X) with the
% selected argument g(a) binds X.
user:earg_compound :- T = f(g(a)), D = g(X), arg(1, T, D), X == a.
% The division functor is stored as "//2". Arity is the text after
% the last "/", so arg(1) and arg(2) succeed and arg(3) fails.
user:earg_slash1 :- T = (a/b), arg(1, T, X), X == a.
user:earg_slash2 :- T = (a/b), arg(2, T, Y), Y == b.
user:earg_slash3 :- T = (a/b), arg(3, T, _).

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

% Direct argument-register reads of a register that still holds
% {:write_hole, _}. get_constant / get_variable / get_structure /
% get_list must see an ordinary variable. put_structure must still
% see the raw tag and fill the hole.
test(write_hole_ordinary_read) :-
    assertion(call(user:wh_const)),
    wam_elixir_lowered_emitter:wam_elixir_lower_instr(get_constant("a", "A1"), 1, [], p, "s", GC),
    wam_elixir_lowered_emitter:wam_elixir_lower_instr(get_variable("X1", "A1"), 1, [], p, "s", GV),
    wam_elixir_lowered_emitter:wam_elixir_lower_instr(get_structure("g/1", "A1"), 1, [], p, "s", GS),
    wam_elixir_lowered_emitter:wam_elixir_lower_instr(get_list("A1"), 1, [], p, "s", GL),
    wam_elixir_lowered_emitter:wam_elixir_lower_instr(put_structure("h/0", "A1"), 1, [], p, "s", PS),
    assertion(sub_string(GC, _, _, _, 'deref_var(state, Map.get(state.regs, 1))')),
    assertion(sub_string(GV, _, _, _, 'deref_var(state, Map.get(state.regs, 1))')),
    assertion(sub_string(GS, _, _, _, 'deref_var(state, Map.get(state.regs, 1))')),
    assertion(sub_string(GL, _, _, _, 'deref_var(state, Map.get(state.regs, 1))')),
    assertion(sub_string(PS, _, _, _, 'get_reg_raw')),
    assertion(sub_string(PS, _, _, _, '{:write_hole, link_addr}')),
    Dir = 'output/test_wam_elixir_write_hole',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    make_directory_path(Dir),
    wam_elixir_target:compile_wam_runtime_to_elixir([], Runtime),
    directory_file_path(Dir, 'wam_runtime.ex', RuntimePath),
    setup_call_cleanup(open(RuntimePath, write, RS), write(RS, Runtime), close(RS)),
    directory_file_path(Dir, 'probe.exs', ProbePath),
    write_write_hole_probe(ProbePath, GC, GV, GS, GL, PS),
    run_elixir_bounded(Dir, ['probe.exs'], 30, Status, OutStr),
    ( Status == exit(0)
    -> true
    ; format(user_error, "~n[write_hole probe] ~w~n~w~n", [Status, OutStr]),
      throw(write_hole_probe_failed(Status))
    ),
    assertion(sub_string(OutStr, _, _, _, 'get_constant val:bin:a heap:bin:a')),
    assertion(sub_string(OutStr, _, _, _, 'get_variable x:heap_var heap:heap_var')),
    assertion(sub_string(OutStr, _, _, _, 'get_structure val:ref heap:ref')),
    assertion(sub_string(OutStr, _, _, _, 'get_list val:ref heap:ref')),
    assertion(sub_string(OutStr, _, _, _, 'put_structure val:ref heap:ref')),
    Preds = [fact_a/1, wh_const/0],
    findall(N/A-W,
            ( member(N/A, Preds),
              wam_target:compile_predicate_to_wam(N/A, [], W) ),
            Pairs),
    E2E = 'output/test_wam_elixir_write_hole_e2e',
    ( exists_directory(E2E) -> delete_directory_and_contents(E2E) ; true ),
    write_wam_elixir_project(Pairs,
        [module_name('wam_elixir_ite'), emit_mode(lowered),
         source_module(user)], E2E),
    classic_driver_path(DriverSrc),
    atomic_list_concat([E2E, '/run_classic.exs'], DriverDst),
    copy_file(DriverSrc, DriverDst),
    run_elixir_ite(E2E, 'wh_const/0', [], Got),
    ( Got == "true"
    -> true
    ; format(user_error, "~n[write_hole e2e] got ~w~n", [Got]),
      throw(write_hole_e2e_mismatch(Got))
    ),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    ( exists_directory(E2E) -> delete_directory_and_contents(E2E) ; true ).

test(cyclic_term_equality) :-
    assertion(call(user:ewh_cyc)),
    assertion(\+ call(user:ewh_cyc_ne)),
    assertion(call(user:ewh_cyc_neop)),
    assertion(call(user:ewh_plain)),
    assertion(\+ call(user:ewh_plain_ne)),
    assertion(call(user:ewh_share)),
    assertion(call(user:ewh_two)),
    assertion(call(user:ewh_nest)),
    assertion(call(user:ewh_unfold)),
    assertion(\+ call(user:ewh_unfold_ne)),
    Dir = 'output/test_wam_elixir_cycle_eq',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    Preds = [ewh_cyc/0, ewh_cyc_ne/0, ewh_cyc_neop/0, ewh_plain/0,
             ewh_plain_ne/0, ewh_share/0, ewh_two/0, ewh_nest/0,
             ewh_unfold/0, ewh_unfold_ne/0],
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
    Cases = [ "true"-(ewh_cyc/0),
              "false"-(ewh_cyc_ne/0),
              "true"-(ewh_cyc_neop/0),
              "true"-(ewh_plain/0),
              "false"-(ewh_plain_ne/0),
              "true"-(ewh_share/0),
              "true"-(ewh_two/0),
              "true"-(ewh_nest/0),
              "true"-(ewh_unfold/0),
              "false"-(ewh_unfold_ne/0) ],
    forall(member(Want-(Pred/Arity), Cases),
           ( format(atom(PredKey), '~w/~w', [Pred, Arity]),
             run_elixir_ite_bounded(Dir, PredKey, Got, Status),
             ( Status == exit(0), Got == Want
             -> true
             ; format(user_error,
                  "~n[elixir cycle] ~w: status ~w got ~w want ~w~n",
                  [PredKey, Status, Got, Want]),
               throw(elixir_cycle_mismatch(PredKey, Want, Got, Status))
             ) )),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

test(arg_share_and_stale_result) :-
    assertion(call(user:earg_share)),
    assertion(call(user:estale_fresh)),
    assertion(call(user:estale_same)),
    assertion(\+ call(user:estale_other)),
    assertion(\+ call(user:earg_oor)),
    assertion(\+ call(user:earg_zero)),
    assertion(call(user:earg_compound)),
    assertion(call(user:earg_slash1)),
    assertion(call(user:earg_slash2)),
    assertion(\+ call(user:earg_slash3)),
    Preds = [earg_share/0, estale_id/1, estale_q/1, estale_fresh/0,
             estale_same/0, estale_other/0, earg_oor/0, earg_zero/0,
             earg_compound/0, earg_slash1/0, earg_slash2/0, earg_slash3/0],
    Cases = [ "true"-(earg_share/0),
              "true"-(estale_fresh/0),
              "true"-(estale_same/0),
              "false"-(estale_other/0),
              "false"-(earg_oor/0),
              "false"-(earg_zero/0),
              "true"-(earg_compound/0),
              "true"-(earg_slash1/0),
              "true"-(earg_slash2/0),
              "false"-(earg_slash3/0) ],
    run_arg_mode_cases(lowered, Preds, Cases),
    run_arg_mode_cases(interpreter, Preds, Cases).

:- end_tests(wam_elixir_lowered_ite).

%% Resolved at consult time: reuse the classic-programs e2e driver.
:- ( prolog_load_context(directory, Dir),
     directory_file_path(Dir, 'elixir_e2e/run_classic.exs', P),
     assertz(ite_driver_path_fact(P))
   ; true ).
classic_driver_path(P) :- ite_driver_path_fact(P).

%% run_arg_mode_cases(+Mode, +Preds, +Cases)
%  Lowered mode uses the classic driver (WamElixirIte.*). Interpreter
%  mode emits one WamPred module per predicate and does not write
%  wam_dispatcher.ex, so cross-predicate call/execute labels only
%  resolve when the callee WAM is in the same code image. Link the
%  other predicates behind the entry, then call WamPred directly.
run_arg_mode_cases(Mode, Preds, Cases) :-
    format(atom(Dir), 'output/test_wam_elixir_arg_~w', [Mode]),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    findall(N/A-W,
            ( member(N/A, Preds),
              wam_target:compile_predicate_to_wam(N/A, [], W) ),
            Pairs),
    arg_pairs_for_mode(Mode, Pairs, EmitPairs),
    write_wam_elixir_project(EmitPairs,
        [module_name('wam_elixir_ite'), emit_mode(Mode),
         source_module(user)], Dir),
    arg_install_driver(Mode, Dir),
    forall(member(Want-(Pred/Arity), Cases),
           ( format(atom(PredKey), '~w/~w', [Pred, Arity]),
             run_arg_case(Mode, Dir, PredKey, Got, Status, Err),
             ( Status == exit(0), Got == Want
             -> true
             ; format(user_error,
                  "~n[elixir arg ~w] ~w: status ~w got ~w want ~w~n~w~n",
                  [Mode, PredKey, Status, Got, Want, Err]),
               throw(elixir_arg_mismatch(Mode, PredKey, Want, Got, Status))
             ) )),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

arg_pairs_for_mode(lowered, Pairs, Pairs) :- !.
arg_pairs_for_mode(interpreter, Pairs, Linked) :-
    findall(N/A-W,
            ( member(N/A-Entry, Pairs),
              arg_link_wam(N/A, Entry, Pairs, W) ),
            Linked).

arg_link_wam(Entry, EntryWam, Pairs, Linked) :-
    findall(Other,
            ( member(P-Other, Pairs), P \== Entry ),
            Rest),
    atomic_list_concat([EntryWam|Rest], '\n', Linked).

arg_install_driver(lowered, Dir) :-
    classic_driver_path(DriverSrc),
    atomic_list_concat([Dir, '/run_classic.exs'], DriverDst),
    copy_file(DriverSrc, DriverDst).
arg_install_driver(interpreter, Dir) :-
    atomic_list_concat([Dir, '/run_interp.exs'], Path),
    setup_call_cleanup(open(Path, write, S),
        write(S,
'Code.require_file("lib/wam_runtime.ex", __DIR__)
lib_dir = Path.join(__DIR__, "lib")
{:ok, files} = File.ls(lib_dir)
files
|> Enum.filter(&String.ends_with?(&1, ".ex"))
|> Enum.reject(&(&1 == "wam_runtime.ex"))
|> Enum.each(&Code.require_file(Path.join("lib", &1), __DIR__))

[pred_key] = System.argv()
[pred_name, _] = String.split(pred_key, "/")
pred_module = Module.concat(WamPred, Macro.camelize(pred_name))
case apply(pred_module, :run, [[]]) do
  {:ok, _} -> IO.puts("true")
  :fail -> IO.puts("false")
end
'),
        close(S)).

run_arg_case(lowered, Dir, PredKey, Got, Status, "") :-
    !,
    run_elixir_ite_bounded(Dir, PredKey, Got, Status).
run_arg_case(interpreter, Dir, PredKey, Got, Status, Err) :-
    absolute_file_name(Dir, AbsDir),
    atom_string(PredKey, PredStr),
    process_create(path(timeout),
                   ['--signal=KILL', '20', 'elixir', 'run_interp.exs', PredStr],
                   [cwd(AbsDir), stdout(pipe(Out)), stderr(pipe(ErrS)),
                    process(Pid)]),
    read_string(Out, _, OutStr0), close(Out),
    read_string(ErrS, _, ErrStr), close(ErrS),
    process_wait(Pid, Status),
    split_string(OutStr0, "\n", " \t\r", Lines0),
    exclude(==(""), Lines0, Lines),
    ( last(Lines, Last) -> Got = Last ; Got = "" ),
    ( Status == exit(0) -> Err = "" ; Err = ErrStr ).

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

%% run_elixir_ite_bounded(+ProjectDir, +PredKey, -Output, -Status)
%  Same as run_elixir_ite/4, but a cyclic ==/2 that fails to terminate
%  is killed instead of stalling the suite.
run_elixir_ite_bounded(ProjectDir, PredKey, Output, Status) :-
    absolute_file_name(ProjectDir, AbsDir),
    atom_string(PredKey, PredStr),
    process_create(path(timeout),
                   ['--signal=KILL', '20', 'elixir', 'run_classic.exs',
                    'WamElixirIte', PredStr],
                   [cwd(AbsDir), stdout(pipe(Out)), stderr(null),
                    process(Pid)]),
    read_string(Out, _, OutStr0), close(Out),
    process_wait(Pid, Status),
    split_string(OutStr0, "\n", " \t\r", Lines0),
    exclude(==(""), Lines0, Lines),
    ( last(Lines, Last) -> Output = Last ; Output = "" ).

run_elixir_bounded(Dir, Args, Seconds, Status, OutStr) :-
    absolute_file_name(Dir, AbsDir),
    number_string(Seconds, SecStr),
    append(['--signal=KILL', SecStr, 'elixir'], Args, ProcArgs),
    process_create(path(timeout), ProcArgs,
                   [cwd(AbsDir), stdout(pipe(Out)), stderr(pipe(Err)),
                    process(Pid)]),
    read_string(Out, _, OutStr0), close(Out),
    read_string(Err, _, ErrStr), close(Err),
    process_wait(Pid, Status),
    ( Status == exit(0)
    -> OutStr = OutStr0
    ;  format(string(OutStr), '~w~n~w', [OutStr0, ErrStr])
    ).

write_write_hole_probe(Path, GC, GV, GS, GL, PS) :-
    format(string(Body),
'Code.require_file("wam_runtime.ex", __DIR__)

defmodule HoleTag do
  def tag({:write_hole, _}), do: "write_hole"
  def tag({:unbound, {:heap_ref, _}}), do: "heap_var"
  def tag({:unbound, _}), do: "unbound"
  def tag({:ref, _}), do: "ref"
  def tag(bin) when is_binary(bin), do: "bin:" <> bin
  def tag(other), do: "other:" <> inspect(other)
end

hole = fn ->
  blank = struct!(WamRuntime.WamState)
  %{blank | regs: %{1 => {:write_hole, 0}},
             heap: %{0 => {:unbound, {:heap_ref, 0}}},
             heap_len: 1}
end

report = fn label, state ->
  raw = WamRuntime.get_reg_raw(state, 1)
  val = WamRuntime.deref_var(state, raw)
  heap0 = Map.get(state.heap, 0)
  IO.puts(label <> " val:" <> HoleTag.tag(val) <> " heap:" <> HoleTag.tag(heap0))
end

run = fn label, snippet ->
  try do
    state = snippet.(hole.())
    report.(label, state)
    state
  catch
    {:fail, _} -> IO.puts(label <> " fail")
  end
end

run.("get_constant", fn state ->
~w
  state
end)

run.("get_variable", fn state ->
~w
  x = WamRuntime.get_reg_raw(state, 101)
  IO.puts("get_variable x:" <> HoleTag.tag(x) <> " heap:" <> HoleTag.tag(Map.get(state.heap, 0)))
  state
end)

run.("get_structure", fn state ->
~w
  state
end)

run.("get_list", fn state ->
~w
  state
end)

run.("put_structure", fn state ->
~w
  state
end)
', [GC, GV, GS, GL, PS]),
    setup_call_cleanup(open(Path, write, S), write(S, Body), close(S)).
