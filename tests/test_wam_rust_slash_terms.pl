:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_slash_terms.pl
%
% A fact or a clause head can hold a term whose name has a slash: a/1 is the name
% `/` with two arguments. The Rust WAM target read the number of arguments of
% such a name from between the first two slashes of its text, `//2`, and found
% none. See docs/reports/wam_rust_slash_terms.md.
%
% Every query st_t_<Name>/0 runs on both machines: `value` (WamState) and
% `cells` (UW_WAM_CELLS=1: the heap-cell machine, CellWam), and is compared with
% SWI-Prolog running the SAME clauses in this process. The program is built twice:
% as instructions only, and with clauses lowered to Rust functions.
%
%   swipl -q -g run_tests -t halt tests/test_wam_rust_slash_terms.pl

:- module(test_wam_rust_slash_terms, [test_wam_rust_slash_terms/0]).

:- use_module(library(plunit)).
:- use_module(library(lists)).
:- use_module(library(filesex), [delete_directory_and_contents/1, make_directory_path/1]).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_rust_target',
              [write_wam_rust_project/3]).

% ---------------------------------------------------------------------
% Programs.
% ---------------------------------------------------------------------

% Facts that hold a name with a slash, each at a place where the head is matched
% by get_structure.
st_clause(st_div(x, t/1)).
st_clause(st_idiv(x, t//1)).
st_clause(st_inner(x, k-(a/b))).
st_clause(st_list([a/1, b/2, c/3])).
st_clause(st_chain(a/b/c)).
st_clause(st_one(x, '/'(z))).
st_clause(st_three(x, '/'(p, q, r))).
st_clause(st_idiv_one(x, '//'(u))).
st_clause(st_mid(x, 'a/b'(1))).
st_clause(st_digit(x, 'a/2'(1, 2, 3))).
st_clause(st_digits(x, '1/2'(1))).
st_clause(st_first(x, '/1'(1))).
st_clause(st_last(x, 'f/'(1))).
st_clause(st_atom(/)).
st_clause(st_atom_in(x, f(/))).
% First-argument dispatch over such names.
st_clause(st_key(a/1, one)).
st_clause(st_key(b/2, two)).
st_clause(st_key(c//3, three)).
st_clause(st_key('a/b'(4), four)).
st_clause(st_key(/, five)).
% Variables below the name.
st_clause(st_pair(A, B, A/B)).
st_clause(st_ipair(A, B, A//B)).
st_clause(st_pi(N/A, N, A)).
st_clause(st_ipi(N//A, N, A)).
% The same programs with a name that has no slash.
st_clause(st_minus(x, t-1)).
st_clause(st_minus_pair(A, B, A-B)).

% The argument is a variable: the fact builds the term.
st_clause((st_t_div_open :- st_div(x, W), W == t/1)).
st_clause((st_t_idiv_open :- st_idiv(x, W), W == t//1)).
st_clause((st_t_inner_open :- st_inner(x, W), W == k-(a/b))).
st_clause((st_t_inner_part :- st_inner(x, _-W), W == a/b)).
st_clause((st_t_list_open :- st_list(L), L == [a/1, b/2, c/3])).
st_clause((st_t_list_member :- st_list(L), member(b/N, L), N == 2)).
st_clause((st_t_list_all :- st_list(L), findall(A-N, member(A/N, L), R), R == [a-1, b-2, c-3])).
st_clause((st_t_chain_open :- st_chain(W), W == a/b/c)).
st_clause((st_t_chain_part :- st_chain(X/Y), X == a/b, Y == c)).
st_clause((st_t_one_open :- st_one(x, W), W == '/'(z))).
st_clause((st_t_three_open :- st_three(x, W), W == '/'(p, q, r))).
st_clause((st_t_idiv_one_open :- st_idiv_one(x, W), W == '//'(u))).
st_clause((st_t_mid_open :- st_mid(x, W), W == 'a/b'(1))).
st_clause((st_t_digit_open :- st_digit(x, W), W == 'a/2'(1, 2, 3))).
st_clause((st_t_digits_open :- st_digits(x, W), W == '1/2'(1))).
st_clause((st_t_first_open :- st_first(x, W), W == '/1'(1))).
st_clause((st_t_last_open :- st_last(x, W), W == 'f/'(1))).
st_clause((st_t_pair_open :- st_pair(a, 1, W), W == a/1)).
st_clause((st_t_pair_vars :- st_pair(A, B, W), A = q, B = 2, W == q/2)).
st_clause((st_t_ipair_open :- st_ipair(a, 1, W), W == a//1)).
st_clause((st_t_pi_open :- st_pi(W, foo, 3), W == foo/3)).
st_clause((st_t_ipi_open :- st_ipi(W, foo, 3), W == foo//3)).

% The argument is bound: the fact is matched with it.
st_clause((st_t_div_bound :- st_div(x, t/1))).
st_clause((st_t_div_parts :- st_div(x, A/B), A == t, B == 1)).
st_clause((st_t_idiv_bound :- st_idiv(x, t//1))).
st_clause((st_t_inner_bound :- st_inner(x, k-(a/b)))).
st_clause((st_t_list_bound :- st_list([a/1, b/2, c/3]))).
st_clause((st_t_chain_bound :- st_chain(a/b/c))).
st_clause((st_t_one_bound :- st_one(x, '/'(z)))).
st_clause((st_t_three_bound :- st_three(x, '/'(p, Q, _)), Q == q)).
st_clause((st_t_mid_bound :- st_mid(x, 'a/b'(N)), N == 1)).
st_clause((st_t_digit_bound :- st_digit(x, 'a/2'(_, Q, _)), Q == 2)).
st_clause((st_t_digits_bound :- st_digits(x, '1/2'(Q)), Q == 1)).
st_clause((st_t_first_bound :- st_first(x, '/1'(Q)), Q == 1)).
st_clause((st_t_last_bound :- st_last(x, 'f/'(Q)), Q == 1)).
st_clause((st_t_pair_bound :- st_pair(A, B, q/2), A == q, B == 2)).
st_clause((st_t_pi_bound :- st_pi(foo/3, N, A), N == foo, A == 3)).
st_clause((st_t_ipi_bound :- st_ipi(foo//3, N, A), N == foo, A == 3)).
st_clause((st_t_body :- X = 'p/q'(5), X = 'p/q'(Q), Q == 5)).
st_clause((st_t_body_idiv :- X = foo//3, X = N//A, N == foo, A == 3)).

% No match: another argument, name or number of arguments, or an atom.
st_clause((st_t_no_arg :- st_div(x, t/2))).
st_clause((st_t_no_idiv :- st_div(x, t//1))).
st_clause((st_t_no_div :- st_idiv(x, t/1))).
st_clause((st_t_no_arity :- st_one(x, '/'(z, _)))).
st_clause((st_t_no_arity_less :- st_div(x, '/'(t)))).
st_clause((st_t_no_split :- st_mid(x, a/b))).
st_clause((st_t_no_digit :- st_digit(x, a/2))).
st_clause((st_t_no_atom :- st_div(x, /))).
st_clause((st_t_no_compound :- st_atom('/'(_, _)))).
st_clause((st_t_atom :- st_atom(/))).
st_clause((st_t_atom_open :- st_atom(X), X == (/), atom(X))).
st_clause((st_t_atom_in :- st_atom_in(x, W), W == f(/))).

% First-argument dispatch.
st_clause((st_t_key_div :- st_key(a/1, R), R == one)).
st_clause((st_t_key_second :- st_key(b/2, R), R == two)).
st_clause((st_t_key_idiv :- st_key(c//3, R), R == three)).
st_clause((st_t_key_mid :- st_key('a/b'(4), R), R == four)).
st_clause((st_t_key_atom :- st_key(/, R), R == five)).
st_clause((st_t_key_back :- st_key(W, two), W == b/2)).
st_clause((st_t_key_all :- findall(K-V, st_key(K, V), L), L == [a/1-one, b/2-two, c//3-three, 'a/b'(4)-four, (/)-five])).
st_clause((st_t_key_each :- findall(V, ( member(K, [/, 'a/b'(4), c//3, b/2, a/1]), st_key(K, V) ), L), L == [five, four, three, two, one])).
st_clause((st_t_key_none :- st_key(a/2, _))).

% The term that a fact built, in other builtins and in a clause added at run time.
st_clause((st_t_functor :- st_div(x, W), functor(W, N, A), N == (/), A == 2)).
st_clause((st_t_univ :- st_idiv(x, W), W =.. L, L == [//, t, 1])).
st_clause((st_t_arg :- st_digit(x, W), arg(3, W, A), A == 3)).
st_clause((st_t_copy :- st_inner(x, W), copy_term(W, Y), Y == k-(a/b))).
st_clause((st_t_is :- st_pair(7, 2, W), X is W, X == 3.5)).
st_clause((st_t_is_idiv :- st_ipair(7, 2, W), X is W, X == 3)).
st_clause((st_t_assert :- st_div(x, W), assertz(st_d(x, W)), st_d(x, A/B), A == t, B == 1)).

% The same with a name that has no slash.
st_clause((st_t_minus_open :- st_minus(x, W), W == t-1)).
st_clause((st_t_minus_bound :- st_minus(x, A-B), A == t, B == 1)).
st_clause((st_t_minus_pair :- st_minus_pair(a, 1, W), W == a-1)).
st_clause((st_t_minus_no :- st_minus(x, t/1))).

% Filled by the queries, so not compiled.
st_dynamic(st_d/2).

% ---------------------------------------------------------------------
% Install, build and run.
% ---------------------------------------------------------------------

st_preds(Ps) :-
    findall(user:N/A, ( st_clause(C), ( C = (H :- _) -> true ; H = C ), functor(H, N, A) ), Ps0),
    sort(Ps0, Ps1),
    exclude([user:P]>>st_dynamic(P), Ps1, Ps).

st_queries(Qs) :-
    st_preds(Ps),
    findall(N, ( member(user:N/0, Ps), sub_atom(N, 0, _, _, st_t_) ), Qs).

st_install :-
    st_preds(Ps),
    forall(member(user:N/A, Ps), ( functor(H, N, A), retractall(user:H) )),
    forall(st_dynamic(N/A), ( dynamic(user:N/A), functor(H, N, A), retractall(user:H) )),
    forall(st_clause(C), assertz(user:C)).

st_machine(value, []).
st_machine(cells, ['UW_WAM_CELLS'='1']).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(P)]),
            process_wait(P, exit(0)) ), _, fail).

st_mode(interpreter, 'output/test_wam_rust_slash_terms/interpreter').
st_mode(functions, 'output/test_wam_rust_slash_terms/functions').

st_main("use std::env;
use uw_st::state::WamState;
use uw_st::{shared_wam_program, setup_foreign_predicates};

// Runs each query named on the command line on a machine of its own. The first
// line names the engine, from the runtime's own switch. The test runs one query
// to a process, as a panic ends the process.
fn main() {
    let cells = uw_st::state::cell_wam::delegate_top_level();
    println!(\"engine={}\", if cells { \"cells\" } else { \"value\" });
    let (code, labels) = shared_wam_program();
    for key in env::args().skip(1) {
        let mut vm = WamState::new(code.clone(), labels.clone());
        setup_foreign_predicates(&mut vm);
        vm.step_limit = 5_000_000;
        vm.pc = *labels.get(&format!(\"{}/0\", key)).expect(\"unknown query\");
        println!(\"{}={}\", key, vm.run());
    }
}
").

st_build :-
    st_clean,
    forall(st_mode(Mode, Dir), st_build(Mode, Dir)).

st_build(Mode, Dir) :-
    st_preds(Ps),
    make_directory_path(Dir),
    once(write_wam_rust_project(Ps, [module_name(uw_st), no_kernels(true), emit_mode(Mode)], Dir)),
    atom_concat(Dir, '/src/main.rs', Main),
    st_main(Src),
    setup_call_cleanup(open(Main, write, S), write(S, Src), close(S)),
    st_process(cargo, [build, '--offline', '-q'], Dir, [], _, Err, Status),
    (   Status == exit(0)
    ->  true
    ;   throw(rust_build_failed(Status, Err))
    ).

st_clean :-
    Dir = 'output/test_wam_rust_slash_terms',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ).

st_process(Exe, Args, Dir, Env, Out, Err, Status) :-
    (   Exe == cargo
    ->  Prog = path(cargo)
    ;   atomic_list_concat([Dir, Exe], /, Rel),
        absolute_file_name(Rel, Prog)
    ),
    tmp_file(st_err, ErrFile),
    setup_call_cleanup(
        open(ErrFile, write, ES),
        ( process_create(Prog, Args,
                         [cwd(Dir), environment(Env), stdout(pipe(OS)),
                          stderr(stream(ES)), process(Pid)]),
          call_cleanup(read_string(OS, _, Out), close(OS)),
          process_wait(Pid, Status) ),
        close(ES)),
    read_file_to_string(ErrFile, Err, []),
    delete_file(ErrFile).

%% st_answer(+Mode, +Machine, +Query, -Answer)
st_answer(Mode, Machine, Q, Answer) :-
    st_machine(Machine, Env),
    st_mode(Mode, Dir),
    st_process('target/debug/bench', [Q], Dir, Env, Out, Err, Status),
    split_string(Out, "\n", "\n", Lines),
    format(string(Engine), "engine=~w", [Machine]),
    (   Status == exit(0), Lines = [Engine, Line]
    ->  Answer = Line
    ;   string_concat(Out, Err, Answer)
    ).

st_swi(Q, R) :- ( catch(user:Q, _, fail) -> R = true ; R = false ).

test_wam_rust_slash_terms :-
    run_tests(wam_rust_slash_terms).

% A build that fails is reported here and fails every test: an error of the setup
% itself would leave the exit status of run_tests at 0.
:- begin_tests(wam_rust_slash_terms,
               [ condition(cargo_available),
                 setup(( st_install, catch(st_build, E, print_message(error, E)) )),
                 cleanup(st_clean) ]).

test(answers_as_swi, [forall(( st_mode(Mode, _), st_machine(Machine, _), st_queries(Qs), member(Q, Qs) )),
                      true(Got == Expected)]) :-
    st_swi(Q, Swi),
    format(string(Expected), "~w=~w", [Q, Swi]),
    st_answer(Mode, Machine, Q, Got).

:- end_tests(wam_rust_slash_terms).
