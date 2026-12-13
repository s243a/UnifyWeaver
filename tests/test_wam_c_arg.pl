:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Focused C WAM arg/3 regression.
%
% Literal arg(N, Term, Arg) lowers to one `arg N, Src, Dest` instruction.
% Dest is often a fresh X register the compiler never put_variable'd, so
% the runtime must unify that register with the argument cell. Copying the
% unbound cell by value leaves Dest a different variable and `A == Y`
% fails after `X = f(Y), arg(1, X, A)`.
%
%   swipl -q -g run_tests -t halt tests/test_wam_c_arg.pl

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(filesex)).
:- use_module('../src/unifyweaver/targets/wam_c_target').
:- use_module('../src/unifyweaver/targets/wam_target').

:- dynamic user:c_arg_share/1.
:- dynamic user:c_arg_through/1.
:- dynamic user:c_arg_list/1.
:- dynamic user:c_arg_tail/1.
:- dynamic user:c_arg_ground/1.
:- dynamic user:c_arg_conflict/1.
:- dynamic user:c_arg_miss/1.
:- dynamic user:c_arg_oor/1.
:- dynamic user:c_arg_builtin/1.

% Body-built compound: A and Y are one variable.
user:c_arg_share(R) :-
    X = f(Y), arg(1, X, A), ( A == Y -> R is 1 ; R is 0 ).
% A binding through the extracted argument reaches Y.
user:c_arg_through(R) :-
    X = f(Y), arg(1, X, A), A = 7, ( Y == 7 -> R is 1 ; R is 0 ).
% Same alias on a list head and on a list tail.
user:c_arg_list(R) :-
    X = [Y], arg(1, X, A), ( A == Y -> R is 1 ; R is 0 ).
user:c_arg_tail(R) :-
    X = [a|Y], arg(2, X, A), ( A == Y -> R is 1 ; R is 0 ).
% Ground argument cell is unified into a fresh Dest.
user:c_arg_ground(R) :-
    X = f(a, b), arg(2, X, A), ( A == b -> R is 1 ; R is 0 ).
% Conflicting bindings through the alias must fail. This succeeded
% when Dest was a copy of the unbound argument cell.
user:c_arg_conflict(R) :-
    X = f(Y), arg(1, X, A), A = 1, Y = 2, R is 1.
user:c_arg_miss(R) :-
    X = f(a), arg(1, X, A), A = b, R is 1.
user:c_arg_oor(R) :-
    X = f(a), arg(2, X, _A), R is 1.
% Ground third argument stays on builtin_call arg/3.
user:c_arg_builtin(R) :-
    X = f(a), arg(1, X, a), R is 1.

gcc_available :-
    catch(( process_create(path(gcc), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

:- begin_tests(wam_c_arg_emit).

test(arg_instruction_literal_emits_one_slot) :-
    once(wam_instruction_to_c_literal(arg(1, 'Y1', 'X5'), Code)),
    atom_string(Code, S),
    assertion(sub_string(S, _, _, _, 'INSTR_ARG')),
    assertion(sub_string(S, _, _, _, '.n = 1')),
    assertion(sub_string(S, _, _, _, '.src = 0')),
    assertion(sub_string(S, _, _, _, '.src_is_y = 1')),
    assertion(sub_string(S, _, _, _, '.dest = 4')),
    assertion(sub_string(S, _, _, _, '.dest_is_y = 2')).

test(arg_wam_line_emits_instr_arg) :-
    Wam = 'c_arg_emit/0:\n    arg 1, Y1, X5\n    proceed\n',
    compile_wam_predicate_to_c(user:c_arg_emit/0, Wam, [], Code),
    atom_string(Code, S),
    assertion(sub_string(S, _, _, _, 'INSTR_ARG')),
    assertion(sub_string(S, _, _, _, '.n = 1')).

test(arg_share_lowers_to_arg_instruction) :-
    compile_predicate_to_wam(user:c_arg_share/1, [], WamCode),
    assertion(sub_string(WamCode, _, _, _, 'arg 1,')),
    compile_wam_predicate_to_c(user:c_arg_share/1, WamCode, [], CCode),
    atom_string(CCode, S),
    assertion(sub_string(S, _, _, _, 'INSTR_ARG')).

:- end_tests(wam_c_arg_emit).

:- begin_tests(wam_c_arg_exec, [condition(gcc_available)]).

test(arg_exec_sharing) :-
    Dir = 'output/test_wam_c_arg',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    make_directory_path(Dir),
    Preds = [c_arg_share/1, c_arg_through/1, c_arg_list/1, c_arg_tail/1,
             c_arg_ground/1, c_arg_conflict/1, c_arg_miss/1, c_arg_oor/1,
             c_arg_builtin/1],
    findall(PredCode,
            ( member(P/A, Preds),
              compile_predicate_to_wam(user:P/A, [], WamCode),
              compile_wam_predicate_to_c(user:P/A, WamCode, [], PredCode)
            ),
            PredCodes),
    compile_wam_runtime_to_c([], RuntimeCode),
    atomic_list_concat([Dir, '/runtime.c'], RuntimePath),
    write_text_file(RuntimePath, RuntimeCode),
    atomic_list_concat(PredCodes, '\n\n', AllPreds),
    format(atom(PredTU), '#include "wam_runtime.h"~n~n~w', [AllPreds]),
    atomic_list_concat([Dir, '/pred.c'], PredPath),
    write_text_file(PredPath, PredTU),
    driver_source(DriverSrc),
    atomic_list_concat([Dir, '/main.c'], MainPath),
    write_text_file(MainPath, DriverSrc),
    absolute_file_name('../src/unifyweaver/targets/wam_c_runtime', HdrDir,
                       [relative_to('tests/'), file_type(directory)]),
    atomic_list_concat([Dir, '/arg_bin'], ExePath),
    format(atom(Cmd),
        'gcc -O1 -I~w -o ~w ~w/main.c ~w/pred.c ~w/runtime.c -lm 2>&1 && ~w',
        [HdrDir, ExePath, Dir, Dir, Dir, ExePath]),
    process_create(path(sh), ['-c', Cmd],
                   [stdout(pipe(Out)), stderr(std), process(Pid)]),
    read_string(Out, _, OutStr), close(Out),
    process_wait(Pid, Status),
    ( Status == exit(0), sub_string(OutStr, _, _, _, "ALL 14 PASS")
    ->  true
    ;   format(user_error, "~n[c arg test output]~n~w~n", [OutStr]),
        throw(c_arg_test_failed(Status))
    ).

:- end_tests(wam_c_arg_exec).

write_text_file(Path, Content) :-
    setup_call_cleanup(
        open(Path, write, Stream, [encoding(utf8)]),
        format(Stream, '~w', [Content]),
        close(Stream)).

% Each check uses a fresh machine. X registers are scratch and a
% previous query's Dest would otherwise look like a bound argument.
driver_source('#include <stdio.h>
#include "wam_runtime.h"

void setup_c_arg_share_1(WamState* state);
void setup_c_arg_through_1(WamState* state);
void setup_c_arg_list_1(WamState* state);
void setup_c_arg_tail_1(WamState* state);
void setup_c_arg_ground_1(WamState* state);
void setup_c_arg_conflict_1(WamState* state);
void setup_c_arg_miss_1(WamState* state);
void setup_c_arg_oor_1(WamState* state);
void setup_c_arg_builtin_1(WamState* state);

static void setup_all(WamState *state) {
    setup_c_arg_share_1(state);
    setup_c_arg_through_1(state);
    setup_c_arg_list_1(state);
    setup_c_arg_tail_1(state);
    setup_c_arg_ground_1(state);
    setup_c_arg_conflict_1(state);
    setup_c_arg_miss_1(state);
    setup_c_arg_oor_1(state);
    setup_c_arg_builtin_1(state);
}

static int check(const char *pred, int argval, int expect_true) {
    WamState state;
    wam_state_init(&state);
    setup_all(&state);
    WamValue args[1];
    args[0] = val_int(argval);
    int rc = wam_run_predicate(&state, pred, args, 1);
    int is_true = (rc == 0 && state.P == WAM_HALT);
    wam_free_state(&state);
    if (is_true == expect_true) { printf("PASS %s(%d)\\n", pred, argval); return 1; }
    printf("FAIL %s(%d): got %s\\n", pred, argval, is_true ? "true" : "false");
    return 0;
}

int main(void) {
    int n = 0;
    n += check("c_arg_share/1", 1, 1);
    n += check("c_arg_share/1", 0, 0);
    n += check("c_arg_through/1", 1, 1);
    n += check("c_arg_through/1", 0, 0);
    n += check("c_arg_list/1", 1, 1);
    n += check("c_arg_list/1", 0, 0);
    n += check("c_arg_tail/1", 1, 1);
    n += check("c_arg_tail/1", 0, 0);
    n += check("c_arg_ground/1", 1, 1);
    n += check("c_arg_ground/1", 0, 0);
    n += check("c_arg_conflict/1", 1, 0);
    n += check("c_arg_miss/1", 1, 0);
    n += check("c_arg_oor/1", 1, 0);
    n += check("c_arg_builtin/1", 1, 1);
    if (n == 14) printf("ALL 14 PASS\\n");
    return n == 14 ? 0 : 1;
}
').
