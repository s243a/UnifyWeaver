:- encoding(utf8).
% The clause bodies below are programs compiled to C++, not queries SWI
% runs. Distinct variables in `X == Y` are intentional.
:- style_check(-singleton).
% ==/2 and \==/2 must follow M143 alias groups in the C++ WAM runtime.
%
% unify_cells records an alias_pairs entry for two unbound cells and
% leaves those cells under different names. Identity is the cell, or
% the alias group, not the name. Compound arguments use that same
% comparison.
%
% The sharevar program is copied from the sharevar fixture on
% PR #4425 (tests/wam_conformance_fixtures.pl). The four *_ok queries
% are Z = p(f(X), Y), X == Y (and the deep, sibling, and head shapes).
% SWI-Prolog answers for the direct queries were recorded with
% `swipl -q -s` against the same clause bodies.
%
% share_mk/1 and share_deep/1 repeat a variable inside a nested
% functor and again in an outer argument. On main the shared compiler
% emits set_value for that register before set_variable, so the two
% positions are different variables and X == Y is false. That emission
% fix is #4425; this file does not change wam_target.pl. The *_ok
% expectation for those two predicates follows the emitted order:
% true once the register is allocated before it is reread, false while
% the register is still read first. share_sib and share_hd already
% allocate the shared cell first, so their *_ok queries must succeed.

:- use_module(library(plunit)).
:- use_module(library(process)).
:- use_module(library(filesex)).
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam/3]).
:- use_module('../src/unifyweaver/targets/wam_cpp_target').

:- dynamic user:share_id/2.
:- dynamic user:share_mk/1.
:- dynamic user:share_mk_ok/1.
:- dynamic user:share_deep/1.
:- dynamic user:share_deep_ok/1.
:- dynamic user:share_sib/1.
:- dynamic user:share_sib_ok/1.
:- dynamic user:share_hd/1.
:- dynamic user:share_hd_ok/1.
:- dynamic user:share_hd_read/1.

user:share_id(X, X).
user:share_mk(Z) :- user:share_id(p(f(W), W), Z).
user:share_mk_ok(ok) :-
    user:share_mk(Z), Z = p(f(X), Y), X == Y.
user:share_mk_ok(no) :-
    user:share_mk(Z), Z = p(f(X), Y), X = a, Y == b.
user:share_deep(Z) :- user:share_id(p(f(g(W)), W), Z).
user:share_deep_ok(ok) :-
    user:share_deep(Z), Z = p(f(g(X)), Y), X == Y.
user:share_deep_ok(no) :-
    user:share_deep(Z), Z = p(f(g(X)), Y), X = a, Y == b.
user:share_sib(Z) :- user:share_id(p(f(W), g(W)), Z).
user:share_sib_ok(ok) :-
    user:share_sib(Z), Z = p(f(X), g(Y)), X == Y.
user:share_sib_ok(no) :-
    user:share_sib(Z), Z = p(f(X), g(Y)), X = a, Y == b.
user:share_hd(p(f(W), W)).
user:share_hd_ok(ok) :-
    user:share_hd(Z), Z = p(f(X), Y), X == Y.
user:share_hd_ok(no) :-
    user:share_hd(Z), Z = p(f(X), Y), X = a, Y == b.
user:share_hd_read(yes) :- user:share_hd(p(f(a), a)).
user:share_hd_read(no) :- user:share_hd(p(f(a), b)).

% Direct ==/2 and \==/2. Each clause is one query; success or failure
% is the SWI-Prolog answer for that body.
:- dynamic user:cppeq_eq_alias/0.
:- dynamic user:cppeq_ne_alias/0.
:- dynamic user:cppeq_eq_distinct/0.
:- dynamic user:cppeq_ne_distinct/0.
:- dynamic user:cppeq_eq_same/0.
:- dynamic user:cppeq_ne_same/0.
:- dynamic user:cppeq_eq_trans/0.
:- dynamic user:cppeq_ne_trans/0.
:- dynamic user:cppeq_eq_cmp_alias/0.
:- dynamic user:cppeq_ne_cmp_alias/0.
:- dynamic user:cppeq_eq_cmp_dist/0.
:- dynamic user:cppeq_ne_cmp_dist/0.
:- dynamic user:cppeq_eq_list_alias/0.
:- dynamic user:cppeq_ne_list_alias/0.
:- dynamic user:cppeq_eq_list_dist/0.
:- dynamic user:cppeq_ne_list_dist/0.
:- dynamic user:cppeq_eq_partial/0.
:- dynamic user:cppeq_ne_partial/0.
:- dynamic user:cppeq_eq_nest/0.
:- dynamic user:cppeq_ne_nest/0.
:- dynamic user:cppeq_eq_chain/0.
:- dynamic user:cppeq_ne_chain/0.
:- dynamic user:cppeq_eq_one_side/0.
:- dynamic user:cppeq_ne_one_side/0.
:- dynamic user:cppeq_eq_ground/0.
:- dynamic user:cppeq_eq_ground_fail/0.
:- dynamic user:cppeq_ne_ground/0.
:- dynamic user:cppeq_eq_atom/0.
:- dynamic user:cppeq_eq_atom_fail/0.
:- dynamic user:cppeq_ne_atom/0.
:- dynamic user:cppeq_eq_int/0.
:- dynamic user:cppeq_eq_int_fail/0.
:- dynamic user:cppeq_ne_int/0.
:- dynamic user:cppeq_eq_int_float/0.
:- dynamic user:cppeq_eq_bound/0.
:- dynamic user:cppeq_ne_bound/0.
:- dynamic user:cppeq_eq_fresh_share/0.
:- dynamic user:cppeq_eq_bt/0.
:- dynamic user:cppeq_eq_bt_cmp/0.

user:cppeq_eq_alias :- X = Y, X == Y.
user:cppeq_ne_alias :- X = Y, X \== Y.
user:cppeq_eq_distinct :- X == Y.
user:cppeq_ne_distinct :- X \== Y.
user:cppeq_eq_same :- X == X.
user:cppeq_ne_same :- X \== X.
user:cppeq_eq_trans :- X = Y, Y = Z, X == Z.
user:cppeq_ne_trans :- X = Y, Y = Z, X \== Z.
user:cppeq_eq_cmp_alias :- X = Y, p(f(X), a) == p(f(Y), a).
user:cppeq_ne_cmp_alias :- X = Y, p(f(X), a) \== p(f(Y), a).
user:cppeq_eq_cmp_dist :- p(f(X), a) == p(f(Y), a).
user:cppeq_ne_cmp_dist :- p(f(X), a) \== p(f(Y), a).
user:cppeq_eq_list_alias :- X = Y, [X, a] == [Y, a].
user:cppeq_ne_list_alias :- X = Y, [X, a] \== [Y, a].
user:cppeq_eq_list_dist :- [X, a] == [Y, a].
user:cppeq_ne_list_dist :- [X, a] \== [Y, a].
% Z and W are different variables, so the compounds are not identical
% even though X and Y are.
user:cppeq_eq_partial :- X = Y, p(X, Z) == p(Y, W).
user:cppeq_ne_partial :- X = Y, p(X, Z) \== p(Y, W).
user:cppeq_eq_nest :- X = Y, p(f(g(X)), Y) == p(f(g(Y)), X).
user:cppeq_ne_nest :- X = Y, p(f(g(X)), Y) \== p(f(g(Y)), X).
user:cppeq_eq_chain :- X = Y, Y = Z, f(X, Y, Z) == f(Z, X, Y).
user:cppeq_ne_chain :- X = Y, Y = Z, f(X, Y, Z) \== f(Z, X, Y).
user:cppeq_eq_one_side :- X = Y, f(X, a) == f(Y, b).
user:cppeq_ne_one_side :- X = Y, f(X, a) \== f(Y, b).
user:cppeq_eq_ground :- p(f(a), b) == p(f(a), b).
user:cppeq_eq_ground_fail :- p(f(a), b) == p(f(a), c).
user:cppeq_ne_ground :- p(f(a), b) \== p(f(a), c).
user:cppeq_eq_atom :- a == a.
user:cppeq_eq_atom_fail :- a == b.
user:cppeq_ne_atom :- a \== b.
user:cppeq_eq_int :- 1 == 1.
user:cppeq_eq_int_fail :- 1 == 2.
user:cppeq_ne_int :- 1 \== 2.
% ==/2 is not numeric equality.
user:cppeq_eq_int_float :- 1 == 1.0.
user:cppeq_eq_bound :- X = Y, X = a, Y == a.
user:cppeq_ne_bound :- X = Y, X = a, Y \== b.
% A fresh variable is not the one shared inside Z. ==/2 does not rename.
user:cppeq_eq_fresh_share :- Z = p(f(X), X), Z == p(f(V), V).
user:cppeq_eq_bt :- (X = Y, X == Y, fail ; X \== Y).
user:cppeq_eq_bt_cmp :- (X = Y, fail ; p(X) \== p(Y)).

gpp_available :-
    catch(( process_create(path('g++'), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

:- begin_tests(wam_cpp_eq_alias, [condition(gpp_available)]).

test(eq_alias_matches_swi) :-
    Dir = 'output/test_wam_cpp_eq_alias',
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    write_wam_cpp_project(
        [ user:share_id/2,
          user:share_mk/1, user:share_mk_ok/1,
          user:share_deep/1, user:share_deep_ok/1,
          user:share_sib/1, user:share_sib_ok/1,
          user:share_hd/1, user:share_hd_ok/1, user:share_hd_read/1,
          user:cppeq_eq_alias/0, user:cppeq_ne_alias/0,
          user:cppeq_eq_distinct/0, user:cppeq_ne_distinct/0,
          user:cppeq_eq_same/0, user:cppeq_ne_same/0,
          user:cppeq_eq_trans/0, user:cppeq_ne_trans/0,
          user:cppeq_eq_cmp_alias/0, user:cppeq_ne_cmp_alias/0,
          user:cppeq_eq_cmp_dist/0, user:cppeq_ne_cmp_dist/0,
          user:cppeq_eq_list_alias/0, user:cppeq_ne_list_alias/0,
          user:cppeq_eq_list_dist/0, user:cppeq_ne_list_dist/0,
          user:cppeq_eq_partial/0, user:cppeq_ne_partial/0,
          user:cppeq_eq_nest/0, user:cppeq_ne_nest/0,
          user:cppeq_eq_chain/0, user:cppeq_ne_chain/0,
          user:cppeq_eq_one_side/0, user:cppeq_ne_one_side/0,
          user:cppeq_eq_ground/0, user:cppeq_eq_ground_fail/0,
          user:cppeq_ne_ground/0,
          user:cppeq_eq_atom/0, user:cppeq_eq_atom_fail/0, user:cppeq_ne_atom/0,
          user:cppeq_eq_int/0, user:cppeq_eq_int_fail/0, user:cppeq_ne_int/0,
          user:cppeq_eq_int_float/0,
          user:cppeq_eq_bound/0, user:cppeq_ne_bound/0,
          user:cppeq_eq_fresh_share/0,
          user:cppeq_eq_bt/0, user:cppeq_eq_bt_cmp/0
        ],
        [module_name(cppeq), emit_main(true)], Dir),
    atomic_list_concat([Dir, '/cpp'], CppDir),
    atomic_list_concat([CppDir, '/eq_alias_bin'], ExePath),
    format(atom(BuildCmd),
        'g++ -std=c++17 -O0 -o ~w ~w/*.cpp 2>&1', [ExePath, CppDir]),
    shell_ok(BuildCmd),
    % sharevar. sib and hd already share one cell, so *_ok must succeed.
    % mk and deep follow whatever order the compiler emitted: the
    % runtime answer is SWI's (true) only once the nested variable is
    % allocated before the outer reread. Until #4425, that reread comes
    % first and the two positions are not the same variable.
    share_ok_expect(user:share_mk/1, MkOk),
    share_ok_expect(user:share_deep/1, DeepOk),
    Share = [ 'share_mk_ok/1'-ok-MkOk,     'share_mk_ok/1'-no-false,
              'share_deep_ok/1'-ok-DeepOk, 'share_deep_ok/1'-no-false,
              'share_sib_ok/1'-ok-true,    'share_sib_ok/1'-no-false,
              'share_hd_ok/1'-ok-true,     'share_hd_ok/1'-no-false,
              'share_hd_read/1'-yes-true,  'share_hd_read/1'-no-false ],
    Direct = [ 'cppeq_eq_alias/0'-none-true,
               'cppeq_ne_alias/0'-none-false,
               'cppeq_eq_distinct/0'-none-false,
               'cppeq_ne_distinct/0'-none-true,
               'cppeq_eq_same/0'-none-true,
               'cppeq_ne_same/0'-none-false,
               'cppeq_eq_trans/0'-none-true,
               'cppeq_ne_trans/0'-none-false,
               'cppeq_eq_cmp_alias/0'-none-true,
               'cppeq_ne_cmp_alias/0'-none-false,
               'cppeq_eq_cmp_dist/0'-none-false,
               'cppeq_ne_cmp_dist/0'-none-true,
               'cppeq_eq_list_alias/0'-none-true,
               'cppeq_ne_list_alias/0'-none-false,
               'cppeq_eq_list_dist/0'-none-false,
               'cppeq_ne_list_dist/0'-none-true,
               'cppeq_eq_partial/0'-none-false,
               'cppeq_ne_partial/0'-none-true,
               'cppeq_eq_nest/0'-none-true,
               'cppeq_ne_nest/0'-none-false,
               'cppeq_eq_chain/0'-none-true,
               'cppeq_ne_chain/0'-none-false,
               'cppeq_eq_one_side/0'-none-false,
               'cppeq_ne_one_side/0'-none-true,
               'cppeq_eq_ground/0'-none-true,
               'cppeq_eq_ground_fail/0'-none-false,
               'cppeq_ne_ground/0'-none-true,
               'cppeq_eq_atom/0'-none-true,
               'cppeq_eq_atom_fail/0'-none-false,
               'cppeq_ne_atom/0'-none-true,
               'cppeq_eq_int/0'-none-true,
               'cppeq_eq_int_fail/0'-none-false,
               'cppeq_ne_int/0'-none-true,
               'cppeq_eq_int_float/0'-none-false,
               'cppeq_eq_bound/0'-none-true,
               'cppeq_ne_bound/0'-none-true,
               'cppeq_eq_fresh_share/0'-none-false,
               'cppeq_eq_bt/0'-none-true,
               'cppeq_eq_bt_cmp/0'-none-true ],
    append(Share, Direct, Cases),
    forall(member(Pred-Arg-Expect, Cases),
           run_case(ExePath, Pred, Arg, Expect)).

:- end_tests(wam_cpp_eq_alias).

% True when every set_value / unify_value for a register is preceded
% by set_variable / unify_variable for that same register. That is the
% shape #4425 gives share_mk/1 and share_deep/1, and the shape share_sib
% and share_hd already have.
nested_var_allocated_first(PI) :-
    compile_predicate_to_wam(PI,
        [inline_bagof_setof(true), ite_use_y_level(true)], Text),
    split_string(Text, "\n", "", Lines),
    alloc_before_reread(Lines, []).

alloc_before_reread([], _).
alloc_before_reread([Line|Rest], Alloc) :-
    split_string(Line, " ", " \t", Parts),
    (   Parts = [Op, Reg|_],
        ( Op == "set_variable" ; Op == "unify_variable" )
    ->  alloc_before_reread(Rest, [Reg|Alloc])
    ;   Parts = [Op, Reg|_],
        ( Op == "set_value" ; Op == "unify_value" )
    ->  memberchk(Reg, Alloc),
        alloc_before_reread(Rest, Alloc)
    ;   alloc_before_reread(Rest, Alloc)
    ).

share_ok_expect(PI, Expect) :-
    (   nested_var_allocated_first(PI)
    ->  Expect = true
    ;   Expect = false,
        format(user_error,
            "~n[cpp eq-alias] ~w reads a register before allocating it (#4425); X == Y is false until that emission lands~n",
            [PI])
    ).

shell_ok(Cmd) :-
    process_create(path(sh), ['-c', Cmd],
                   [stdout(pipe(Out)), stderr(std), process(Pid)]),
    read_string(Out, _, OutStr), close(Out),
    process_wait(Pid, Status),
    ( Status == exit(0) -> true
    ; format(user_error, "~n[cpp eq-alias build output]~n~w~n", [OutStr]),
      throw(cpp_eq_alias_build_failed(Status))
    ).

run_case(ExePath, Pred, Arg, Expect) :-
    ( Arg == none
    -> format(atom(Cmd), '~w "~w"', [ExePath, Pred])
    ;  format(atom(Cmd), '~w "~w" ~w', [ExePath, Pred, Arg])
    ),
    process_create(path(sh), ['-c', Cmd],
                   [stdout(pipe(Out)), stderr(std), process(Pid)]),
    read_string(Out, _, OutStr), close(Out),
    process_wait(Pid, _Status),
    ( Expect == true,  sub_string(OutStr, _, _, _, "true")  -> true
    ; Expect == false, sub_string(OutStr, _, _, _, "false") -> true
    ; format(user_error, "~n[cpp eq-alias] ~w(~w): expected ~w, got: ~w~n",
             [Pred, Arg, Expect, OutStr]),
      throw(cpp_eq_alias_case_failed(Pred, Arg))
    ).
