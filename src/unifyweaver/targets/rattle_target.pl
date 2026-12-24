:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% rattle_target.pl - Rattle (Rust dialect) code generation target
%
% Stage 0 scaffold: registers, emits a hello-world .rs file. A .rs file is
% Rattle's Rust dialect with no attribute and is also valid input to rustc.
% See docs/RATTLE_TARGET.md for the staged plan.

:- module(rattle_target, [
    target_info/1,                  % -Info
    compile_predicate/3,            % +Pred/Arity, +Options, -Code
    init_rattle_target/0,
    rattle_extension/2,             % +Form, -Extension
    rattle_specs/2,                 % +Pred/Arity, -SpecsText (specs/Lib.antt for the plain form)
    rattle_pattern_order/1,         % -Patterns (dispatch order)
    rattle_compile_pattern/4,       % +Pred/Arity, +Options, -Pattern, -Code
    rattle_driver_main/4,           % +Form, +Input, +Call, -MainText
    rattle_vec/2,                   % +Spec, -VecText
    rattle_reserved_word/1,         % ?Word (reserved in .rt files)
    sanitize_rattle_name/2,         % +Name, -Safe
    write_rattle_program/2          % +Code, +Filename
]).

:- use_module(library(lists)).
:- use_module(library(option)).
:- use_module('../core/advanced/tail_recursion').
:- use_module('../core/advanced/linear_recursion').
:- use_module('../core/advanced/multicall_linear_recursion').
:- use_module('../core/advanced/direct_multi_call_recursion').
:- use_module('../core/advanced/tree_recursion').
:- use_module('../core/advanced/mutual_recursion').
:- use_module('../core/advanced/call_graph', [predicates_in_group/2]).
:- use_module('../bindings/rattle_bindings').
:- use_module('rattle_runtime/rattle_inline').
:- use_module(rattle_wam, [rattle_wam_program/3]).

target_info(info{
    name: "Rattle",
    family: native,
    file_extension: ".rs",
    runtime: rattle,
    features: [types, rust_dialect],
    recursion_patterns: [tail_recursion, linear_recursion, multicall_linear_recursion,
                         mutual_recursion],
    compile_command: "rattle build --unproved"
}).

init_rattle_target :-
    format('[Rattle Target] Initialized~n', []).

%% compile_predicate(+Pred/Arity, +Options, -Code)
%  hello/0 is the smoke test. Any other predicate goes to the recursion pattern
%  detectors in the advanced compiler's order (rattle_pattern_order/1), each
%  with target(rattle); the first whose Rattle hook accepts the clauses gives
%  the code. A hook accepts exact clause shapes only, so a detector that
%  recognises the pattern is not enough. When none accepts, the predicate is
%  refused with domain_error(rattle_supported_predicate, Pred/Arity).
%
%  Options:
%    rattle_backend(patterns | wam | auto)  patterns (default): the hooks below;
%                                  wam: the baseline WAM (stage 5, rattle_wam.pl),
%                                  dialect only; auto: the hooks, then the WAM when
%                                  no hook accepts (dialect only; plain is refused
%                                  as with patterns). The WAM takes wam_query/2,
%                                  rattle_wam_fuel/1, rattle_wam_heap/1 and
%                                  rattle_wam_answers/1 (first, the default, or all)
%                                  (rattle_wam_program/3).
%    rattle_form(plain | dialect)  plain (default): idiomatic Rattle, .rt, with a
%                                  contract; dialect: Rust dialect, .rs, with main
%    For the dialect form of an accumulator fold (test_sum/3's shape, or the
%    Acc + 1, Acc - H and Acc * H steps):
%    input(fixed | args)           fixed (default): main folds items(List) from seed(Int);
%                                  args: main reads the list from its first argument
%                                  (rattle_driver_main/4) and folds it from seed(Int)
%    seed(Int), items(List)        the values main uses (items only with input(fixed));
%                                  seed must be an i64, and with input(fixed) every
%                                  running value from it must be one too
%    For the dialect form of factorial/2's shape (linear recursion on a number;
%    its plain form takes no options):
%    input(fixed | args)           fixed (default): main prints the value for n(Int);
%                                  args: main reads n from its first argument and
%                                  refuses one outside 0..20 (rattle_driver_main/4)
%    n(Int)                        the n main uses with input(fixed), default 0;
%                                  it must be in 0..20, as 20! is the last
%                                  factorial that fits in an i64
%    For the dialect form of a right fold over a list (list_length/2's shape,
%    or H + R1, H - R1 and H * R1; dialect only so far):
%    input(fixed | args)           fixed (default): main prints the value for items(List);
%                                  args: main reads the list from its first argument
%                                  and refuses one whose running values from the
%                                  base, right to left, leave i64 (rattle_driver_main/4)
%    items(List)                   the list main uses with input(fixed), default [];
%                                  every running value from the base must be an i64
%    For the dialect form of Fibonacci's shape (two calls on N - 1 and N - 2;
%    dialect only so far):
%    input(fixed | args)           fixed (default): main prints the value for n(Int);
%                                  args: main reads n from its first argument and
%                                  refuses one outside 0..92 (rattle_driver_main/4)
%    n(Int)                        the n main uses with input(fixed), default 0;
%                                  it must be in 0..92, as Fib 92 is the last
%                                  that fits in an i64
%    For the dialect form of two mutually recursive predicates on a number
%    (is_even/1 and is_odd/1's shape; the plain form takes no options and
%    the usual pair only, guards N > 0 and one fact p(0)):
%    input(fixed | args)           fixed (default): main prints true or false for
%                                  n(Int); args: main reads n from its first
%                                  argument (rattle_driver_main/4), any i64
%    n(Int)                        the n main uses with input(fixed), default 0;
%                                  it must be an i64
compile_predicate(hello/0, _Options, Code) :-
    !,
    hello_world(Code).
compile_predicate(Pred/Arity, Options, Code) :-
    option(rattle_backend(Backend), Options, patterns),
    (   memberchk(Backend, [patterns, wam, auto])
    ->  true
    ;   throw(error(domain_error(rattle_backend, Backend), context(rattle_target:compile_predicate/3, _)))
    ),
    rattle_compile_backend(Backend, Pred/Arity, Options, Code).

%  rattle_backend(patterns | wam | auto) (stage 5, docs/proposals/RATTLE_STAGE5_WAM_PLAN.md
%  section 3.1): patterns (the default) is the hooks alone; wam is the baseline WAM
%  (rattle_wam.pl), dialect form only; auto is the hooks, then the WAM only when
%  every hook refused the shape. A plain form never falls back to .rs.
rattle_compile_backend(patterns, PI, Options, Code) :-
    (   rattle_compile_pattern(PI, Options, _Pattern, Code0)
    ->  Code = Code0
    ;   rattle_refuse(PI)
    ).
rattle_compile_backend(wam, PI, Options, Code) :-
    rattle_wam_form(Options),
    rattle_wam_program(PI, Options, Code).
rattle_compile_backend(auto, PI, Options, Code) :-
    (   rattle_compile_pattern(PI, Options, _Pattern, Code0)
    ->  Code = Code0
    ;   option(rattle_form(plain), Options, plain)
    ->  rattle_refuse(PI)
    ;   \+ rattle_has_clauses(PI)
    ->  rattle_refuse(PI)
    ;   rattle_wam_program(PI, Options, Code)
    ).

% The WAM is .rs only: a requested or default plain form is refused.
rattle_wam_form(Options) :-
    option(rattle_form(Form), Options, plain),
    (   Form == dialect
    ->  true
    ;   memberchk(Form, [plain])
    ->  throw(error(domain_error(rattle_wam_form, Form),
                    context(rattle_target:compile_predicate/3,
                            'the baseline WAM is emitted as Rust dialect (.rs) only; pass rattle_form(dialect)')))
    ;   throw(error(domain_error(rattle_form, Form), context(rattle_target:compile_predicate/3, _)))
    ).

rattle_refuse(PI) :-
    throw(error(domain_error(rattle_supported_predicate, PI),
                context(rattle_target:compile_predicate/3,
                        'no recursion pattern hook of the Rattle target accepts these clauses in this form (see docs/RATTLE_TARGET.md for the shapes and forms it compiles)'))).

%% rattle_pattern_order(-Patterns)
%  The detectors compile_predicate/3 asks, in the advanced compiler's order.
%  linear_as_tail, fold and general recursion are left out: stage 2 defers them.
rattle_pattern_order([tail_recursion, linear_recursion, multicall_linear_recursion,
                      direct_multi_call, tree_recursion, mutual_recursion]).

%% rattle_compile_pattern(+Pred/Arity, +Options, -Pattern, -Code)
%  Pattern is the first pattern in rattle_pattern_order/1 whose detector
%  recognises Pred/Arity and whose Rattle hook accepts its clauses. Fails when
%  none does, or when Pred/Arity has no clauses in user. Throws
%  domain_error(rattle_form, F) for an unknown form, and
%  domain_error(rattle_predicate_name, Pred) for a name the target can't emit.
rattle_compile_pattern(Pred/Arity, Options, Pattern, Code) :-
    option(rattle_form(Form), Options, plain),
    (   memberchk(Form, [plain, dialect])
    ->  true
    ;   throw(error(domain_error(rattle_form, Form), context(rattle_target:compile_predicate/3, _)))
    ),
    rattle_has_clauses(Pred/Arity),
    rattle_check_name(Pred),
    rattle_pattern_order(Patterns),
    member(Pattern, Patterns),
    rattle_try_pattern(Pattern, Pred/Arity, [rattle_form(Form)|Options], Code),
    !.

% A predicate with no clauses is not recognised by any pattern. It is checked
% here, before any detector runs, so that every error a detector or hook raises
% (a missing helper included) reaches the caller.
rattle_has_clauses(Pred/Arity) :-
    atom(Pred), integer(Arity), Arity >= 0,
    functor(Head, Pred, Arity),
    predicate_property(user:Head, defined),
    \+ predicate_property(user:Head, foreign),
    once(clause(user:Head, _)).

%% rattle_check_name(+Pred)
%  The function is named after the predicate (Rattle's reserved words get a
%  trailing _, as sanitize_rattle_name/2 does). Refused: a name that isn't a
%  lowercase ASCII identifier, a Rust keyword, and a name the generated main
%  uses (main itself, and the locals in scope where main calls the function).
rattle_check_name(Pred) :-
    (   rattle_emittable_name(Pred)
    ->  true
    ;   throw(error(domain_error(rattle_predicate_name, Pred),
                    context(rattle_target:compile_predicate/3,
                            'the name is not a lowercase ASCII identifier, is a Rust keyword, or is a name the generated main uses')))
    ).

rattle_emittable_name(Pred) :-
    atom(Pred),
    Pred \== '_',
    atom_codes(Pred, [C|Cs]),
    rattle_name_start(C),
    forall(member(D, Cs), rattle_name_char(D)),
    \+ rattle_rust_keyword(Pred),
    \+ rattle_main_name(Pred).

rattle_name_start(C) :- ( C >= 0'a, C =< 0'z -> true ; C =:= 0'_ ).
rattle_name_char(C) :- ( rattle_name_start(C) -> true ; C >= 0'0, C =< 0'9 ).

% Rust 2024 strict and reserved keywords. gen is also a Rattle reserved word
% and is mapped to gen_ instead (sanitize_rattle_name/2), so it isn't here.
rattle_rust_keyword(K) :-
    memberchk(K, [as, async, await, break, const, continue, crate, dyn, else, enum,
                  extern, false, fn, for, if, impl, in, let, loop, match, mod, move,
                  mut, pub, ref, return, self, static, struct, super, trait, true,
                  type, unsafe, use, where, while, abstract, become, box, do, final,
                  macro, override, priv, try, typeof, unsized, virtual, yield]).

% main, and the locals in scope where a generated main calls the function.
rattle_main_name(N) :- memberchk(N, [main, items, driver_arg, driver_input]).

% The hooks read the caller's options from a global, since the advanced
% compiler passes them only target(rattle). The detectors and the advanced
% compiler print progress and "no support for target" lines; that output is
% dropped. Errors are not caught.
rattle_try_pattern(Pattern, PI, Options, Code) :-
    b_setval(rattle_hook_options, Options),
    with_output_to(string(_), rattle_pattern_goal(Pattern, PI, Code)).

rattle_pattern_goal(tail_recursion, PI, Code) :-
    tail_recursion:can_compile_tail_recursion(PI),
    tail_recursion:compile_tail_recursion(PI, [target(rattle)], Code).
rattle_pattern_goal(linear_recursion, PI, Code) :-
    linear_recursion:can_compile_linear_recursion(PI),
    linear_recursion:compile_linear_recursion(PI, [target(rattle)], Code).
rattle_pattern_goal(multicall_linear_recursion, PI, Code) :-
    multicall_linear_recursion:can_compile_multicall_linear(PI),
    multicall_linear_recursion:compile_multicall_linear_recursion(PI, [target(rattle)], Code).
rattle_pattern_goal(direct_multi_call, PI, Code) :-
    direct_multi_call_recursion:can_compile_direct_multi_call(PI),
    direct_multi_call_recursion:compile_direct_multi_call(PI, [target(rattle)], Code).
rattle_pattern_goal(tree_recursion, PI, Code) :-
    tree_recursion:can_compile_tree_recursion(PI),
    tree_recursion:compile_tree_recursion(PI, [target(rattle)], Code).
rattle_pattern_goal(mutual_recursion, PI, Code) :-
    % The mutual hook is given the group, not the predicate asked for, so the
    % entry (the function main calls) goes in with the options.
    b_getval(rattle_hook_options, Opts),
    b_setval(rattle_hook_options, [rattle_mutual_entry(PI)|Opts]),
    predicates_in_group(PI, Group),
    Group = [_, _|_],
    mutual_recursion:can_compile_mutual_recursion(Group),
    mutual_recursion:compile_mutual_recursion(Group, [target(rattle)], Code).

%% rattle_extension(+Form, -Ext): file extension per form
rattle_extension(plain, '.rt').
rattle_extension(dialect, '.rs').

hello_world(Code) :-
    Code = "// Generated by UnifyWeaver Rattle Target (Rust dialect)\nfn main() {\n    println!(\"hello\");\n}\n".

%% Words that become reserved if the output is later switched to .rt
rattle_reserved_word(ghost).
rattle_reserved_word(requires).
rattle_reserved_word(ensures).
rattle_reserved_word(gen).

sanitize_rattle_name(Name, Safe) :-
    (   rattle_reserved_word(Name)
    ->  atom_concat(Name, '_', Safe)
    ;   Safe = Name
    ).

write_rattle_program(Code, Filename) :-
    setup_call_cleanup(
        open(Filename, write, S, [encoding(utf8)]),
        format(S, '~s', [Code]),
        close(S)).

%% ============================================
%% TAIL RECURSION (multifile dispatch)
%% ============================================

:- multifile tail_recursion:compile_tail_pattern/9.

% Accumulator shapes over a list, each exact:
%   p([], Acc, Acc).
%   p([H|T], Acc, S) :- Acc1 is Step, p(T, Acc1, S).
% with Step one of
%   add      Acc + H  (or H + Acc)   test_sum/3
%   add_one  Acc + 1                 count_items/3 (H unused)
%                                    (SWI stores 1 + Acc as Acc + 1, so that is it too)
%   sub      Acc - H
%   mul      Acc * H
% each in both forms. StepOp alone (arithmetic(_)) is not enough: H + H, H - Acc,
% Acc + 2 or a base case that drops the accumulator would also match it, so the
% clauses themselves are checked. Any other shape fails, and compile_predicate/3
% reports it unsupported. The hook leaves the step in the global
% rattle_hook_step, for rattle_specs/2.
tail_recursion:compile_tail_pattern(rattle, PredStr, 3, Base, Rec, AccPos, _StepOp, _Exit, Code) :-
    rattle_accumulator_shape(Base, Rec, AccPos, Step),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    rattle_step_form(Step, Form),
    b_setval(rattle_hook_step, Step),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_fold_code(Form, Step, Name, PredStr, Opts, Code).

%% rattle_step_form(?Step, ?Form): the forms each step is emitted in.
rattle_step_form(Step, Form) :-
    memberchk(Step, [add, add_one, sub, mul]),
    memberchk(Form, [plain, dialect]).

%% rattle_accumulator_shape(+BaseClauses, +RecClauses, +AccPos, -Step)
%  True only for exactly one base clause p([], A, A) and exactly one recursive
%  clause p([H|T], Acc, S) :- Acc1 is Expr, p(T, Acc1, S), all distinct
%  variables, where Expr is one of the step shapes above.
rattle_accumulator_shape([clause(BaseHead, true)], [clause(RecHead, Body)], 2, Step) :-
    BaseHead =.. [Name, Nil, A, R],
    Nil == [],
    var(A), A == R,
    RecHead =.. [Name, List, Acc, S],
    nonvar(List), List = [H|T],
    var(H), var(T), var(Acc), var(S),
    rattle_distinct_vars([H, T, Acc, S]),
    strip_module_goal(Body, Body1),
    Body1 = (StepGoal, Call0),
    StepGoal = (Acc1 is Expr),
    var(Acc1),
    rattle_distinct_vars([H, T, Acc, S, Acc1]),
    rattle_step_expr(Expr, Acc, H, Step),
    strip_module_goal(Call0, Call),
    Call =.. [Name, T2, A2, S2],
    T2 == T, A2 == Acc1, S2 == S.

%% rattle_step_expr(+Expr, +Acc, +H, -Step)
rattle_step_expr(Expr, Acc, H, add) :-
    nonvar(Expr), Expr = (X + Y),
    (   X == Acc, Y == H -> true ; X == H, Y == Acc ),
    !.
rattle_step_expr(Expr, Acc, _H, add_one) :-
    nonvar(Expr), Expr = (X + Y), X == Acc, Y == 1, !.
rattle_step_expr(Expr, Acc, H, sub) :-
    nonvar(Expr), Expr = (X - Y), X == Acc, Y == H, !.
rattle_step_expr(Expr, Acc, H, mul) :-
    nonvar(Expr), Expr = (X * Y), X == Acc, Y == H, !.

strip_module_goal(Goal, Plain) :-
    (   nonvar(Goal), Goal = _:G -> strip_module_goal(G, Plain) ; Plain = Goal ).

rattle_distinct_vars(Vars) :-
    \+ ( select(V, Vars, Rest), member(W, Rest), V == W ).

%% rattle_step_loop(+Step, -Loop): the function's loop over items, per step.
rattle_step_loop(add,     "    for &item in items {\n        acc += item;\n    }\n").
rattle_step_loop(add_one, "    for _ in items {\n        acc += 1;\n    }\n").
rattle_step_loop(sub,     "    for &item in items {\n        acc -= item;\n    }\n").
rattle_step_loop(mul,     "    for &item in items {\n        acc *= item;\n    }\n").

% Plain Rattle: library function only. No main: a main that prints cannot carry
% an ensures, and println! confinement in plain Rattle is not yet explored.
% EXPERIMENTAL until a pinned Rattle build checks it (see docs/RATTLE_TARGET.md).
% The requires bounds every running value, seed included, to i64, so no
% intermediate step (acc += item, acc += 1, acc -= item, acc *= item) can
% overflow; its definition (specs.PrefixSumsFit for add) is in the crate's
% specs/Lib.antt, which rattle_specs/2 emits. The ensures is a foldl over ℤ
% with the step's operation; pos, +ℤ, -ℤ and *ℤ are in the prelude of every
% clause (Rattle logic/generated/src/Prelude.antt), foldl is imported.
rattle_fold_code(plain, Step, Name, PredStr, _Opts, Code) :-
    rattle_step_contract(Step, Def, Lambda),
    rattle_step_loop(Step, Loop),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Tail Recursion (plain Rattle)
// Predicate: ~w/3
// EXPERIMENTAL: not yet checked by a Rattle build.

ghost { from std.List use foldl };

#[partial]
pub fn ~w(items: &[i64], seed: i64) -> i64
    requires { specs.~w seed items.now }
    ensures { result ≡ foldl (~w) seed items.now }
{
    let mut acc: i64 = seed;
~s    acc
}
', [PredStr, Name, Def, Lambda, Loop]).

% Rust dialect: same function without contract, plus a main. With input(fixed)
% (the default) main folds fixed items; with input(args) it is the stage 2 driver,
% reading the list from its first argument (rattle_driver_main/4), which refuses
% a list whose running values from the seed leave i64 before the call.
rattle_fold_code(dialect, Step, Name, PredStr, Opts, Code) :-
    option(seed(Seed), Opts, 0),
    rattle_check_i64(Seed, rattle_seed, compile_predicate/3),
    option(input(Input), Opts, fixed),
    rattle_fold_main(Input, Step, Name, Seed, Opts, Main),
    rattle_step_loop(Step, Loop),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Tail Recursion (Rust dialect)
// Predicate: ~w/3

fn ~w(items: &[i64], seed: i64) -> i64 {
    let mut acc: i64 = seed;
~s    acc
}

~s', [PredStr, Name, Loop, Main]).

%% rattle_step_contract(?Step, -Def, -Lambda): the prefix-fits definition the
%  requires names, and the ℤ step the ensures folds with. An ℤ literal is
%  written pos n: a bare 1 is a natural number in AnTT.
rattle_step_contract(add,     'PrefixSumsFit',        'λ total x. total +ℤ x').
rattle_step_contract(add_one, 'PrefixCountsFit',      'λ total _. total +ℤ pos 1').
rattle_step_contract(sub,     'PrefixDifferencesFit', 'λ total x. total -ℤ x').
rattle_step_contract(mul,     'PrefixProductsFit',    'λ total x. total *ℤ x').

% A fixed main whose running values from the seed leave i64 is refused here, as
% the driver refuses such a list at run time.
rattle_fold_main(fixed, Step, Name, Seed, Opts, Main) :-
    !,
    option(items(Items), Opts, []),
    must_be(list(integer), Items),
    % Each item is emitted as an i64 literal, so it must fit itself, even when
    % the fold ignores it (add_one) or the running values fit (a product of 0).
    (   member(Item, Items), \+ rattle_in_i64(Item)
    ->  throw(error(domain_error(rattle_i64_item, Item),
                    context(rattle_target:compile_predicate/3, 'an item is outside the i64 range')))
    ;   true
    ),
    (   rattle_running_values_fit(Step, Seed, Items)
    ->  true
    ;   throw(error(domain_error(rattle_i64_running_values, Seed-Items),
                    context(rattle_target:compile_predicate/3,
                            'a running value from the seed leaves the i64 range')))
    ),
    length(Items, N),
    atomic_list_concat(Items, ', ', ItemText),
    format(string(Main),
'fn main() {
    let items: [i64; ~d] = [~w];
    println!("{}", ~w(&items, ~d));
}
', [N, ItemText, Name, Seed]).
rattle_fold_main(args, Step, Name, Seed, _Opts, Main) :-
    !,
    format(string(Call), "~w(&driver_input, ~d)", [Name, Seed]),
    rattle_driver_main(dialect, i64_list_totals(Step, Seed), Call, Main).
rattle_fold_main(Input, _, _, _, _, _) :-
    throw(error(domain_error(rattle_input, Input), context(rattle_target:compile_predicate/3, _))).

%% rattle_running_values_fit(+Step, +Seed, +Items)
%  Every running value of the fold from Seed, Seed included, is in i64.
rattle_running_values_fit(Step, Seed, Items) :-
    rattle_in_i64(Seed),
    foldl(rattle_fit_step(Step), Items, Seed, _).

rattle_fit_step(Step, Item, Acc0, Acc) :-
    rattle_step_value(Step, Acc0, Item, Acc),
    rattle_in_i64(Acc).

rattle_step_value(add, A, X, B) :- B is A + X.
rattle_step_value(add_one, A, _, B) :- B is A + 1.
rattle_step_value(sub, A, X, B) :- B is A - X.
rattle_step_value(mul, A, X, B) :- B is A * X.

rattle_in_i64(V) :- integer(V), V >= -9223372036854775808, V =< 9223372036854775807.

rattle_check_i64(V, Domain, PI) :-
    must_be(integer, V),
    (   rattle_in_i64(V)
    ->  true
    ;   throw(error(domain_error(Domain, V), context(rattle_target:PI, 'outside the i64 range')))
    ).

%% ============================================
%% LINEAR RECURSION (multifile dispatch, stage 2 S2.2)
%% ============================================

:- multifile linear_recursion:compile_linear_pattern/8.

% Factorial's shape over a number, exact:
%   p(0, 1).
%   p(N, F) :- N > 0, N1 is N - 1, p(N1, F1), F is N * F1.
% (F1 * N is also accepted, as add accepts H + Acc, and N + -1, which is how SWI
% stores N - 1.) The Prolog multiplies after
% the call, so its values are 0!, 1!, ..., n!, and the loop over 1..=n gives the
% same values in the same order (acc is i! after step i). Any other clause set
% fails, and compile_predicate/3 reports it unsupported: another base value or
% index, another guard (N >= 0, N > 1), another step (N - 2), another combine
% (N + F1, N * N1), an extra goal or clause. The hook leaves the shape in the
% global rattle_hook_shape, for rattle_specs/2. Both forms exist: the dialect (.rs)
% form with a driver main, and the plain (.rt) form, a library function whose
% contract (requires 0 ≤ n ≤ 20, ensures result ≡ specs.FactorialSpec n) the
% counter-example search reads (stage 2 plan, rules 3 and 5).
linear_recursion:compile_linear_pattern(rattle, PredStr, 2, Base, Rec, _Memo, _Strategy, Code) :-
    rattle_factorial_shape(Base, Rec),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    memberchk(Form, [plain, dialect]),
    b_setval(rattle_hook_shape, factorial),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_factorial_code(Form, Name, PredStr, Opts, Code).

%% rattle_factorial_shape(+BaseClauses, +RecClauses)
%  True only for exactly one base clause p(0, 1) and exactly one recursive clause
%  p(N, F) :- N > 0, N1 is N - 1, p(N1, F1), F is N * F1 (or F1 * N), all
%  distinct variables.
rattle_factorial_shape([clause(BaseHead, true)], [clause(RecHead, Body)]) :-
    BaseHead =.. [Name, Zero, One],
    Zero == 0, One == 1,
    RecHead =.. [Name, N, F],
    var(N), var(F),
    rattle_distinct_vars([N, F]),
    strip_module_goal(Body, Body1),
    nonvar(Body1), Body1 = (Guard, Rest1),
    nonvar(Rest1), Rest1 = (Step, Rest2),
    nonvar(Rest2), Rest2 = (Call0, Combine),
    nonvar(Guard), Guard = (G1 > G2), G1 == N, G2 == 0,
    nonvar(Step), Step = (N1 is StepExpr), var(N1),
    rattle_decrement(StepExpr, N),
    strip_module_goal(Call0, Call),
    nonvar(Call), Call =.. [Name, C1, F1],
    C1 == N1, var(F1),
    rattle_distinct_vars([N, F, N1, F1]),
    nonvar(Combine), Combine = (R is Prod), R == F,
    nonvar(Prod), Prod = (X * Y),
    (   X == N, Y == F1 -> true ; X == F1, Y == N ).

% SWI stores `N1 is N - 1` as `N1 is N + -1` (clause/2 reads it back so), so
% both are the same clause; the target cannot tell them apart.
rattle_decrement(Expr, N) :-
    nonvar(Expr),
    (   Expr = (A - B), A == N, B == 1
    ->  true
    ;   Expr = (A + B), A == N, B == -1
    ).

%% rattle_factorial_max(-Max): the largest n whose n! fits in an i64 (20).
rattle_factorial_max(Max) :-
    rattle_factorial_max(1, 1, Max).
rattle_factorial_max(K, Acc, Max) :-
    Next is Acc * (K + 1),
    (   rattle_in_i64(Next)
    ->  K1 is K + 1, rattle_factorial_max(K1, Next, Max)
    ;   Max = K
    ).

%% rattle_factorial_loop(-Loop): the function's loop, the same in both forms.
rattle_factorial_loop("    let mut acc: i64 = 1;\n    for i in 1..=n {\n        acc *= i;\n    }\n    acc\n").

% Plain Rattle: the library function only, no main (as for the folds). The loop
% overflows for n > 20 and gives 1 for negative n, where the Prolog fails, so
% the requires is the domain 0..20 (rule 7): every loop index and every running
% product (i! after step i) then fits in an i64 (rule 6), and no separate
% prefix-fits definition is needed. The ensures names FactorialSpec, defined in
% the crate's specs/Lib.antt (rattle_specs/2) by the Prolog's two equations.
% pos, ℤ and ≤ℤ are in the prelude of every clause (Rattle
% logic/generated/src/Prelude.antt). EXPERIMENTAL until a pinned Rattle build
% checks it (see docs/RATTLE_TARGET.md).
rattle_factorial_code(plain, Name, PredStr, _Opts, Code) :-
    !,
    rattle_factorial_max(Max),
    rattle_factorial_loop(Loop),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Linear Recursion (plain Rattle)
// Predicate: ~w/2
// EXPERIMENTAL: not yet checked by a Rattle build.

#[partial]
pub fn ~w(n: i64) -> i64
    requires { pos 0 ≤ℤ n × n ≤ℤ pos ~d }
    ensures { result ≡ specs.FactorialSpec n }
{
~s}
', [PredStr, Name, Max, Loop]).
% Rust dialect: the loop with no contract, plus a main. The loop overflows for
% n > 20 and gives 1 for negative n, where the Prolog fails, so main never calls
% it outside 0..20: input(fixed) refuses such an n when it is generated, and
% input(args) is the stage 2 driver with the domain 0..20 (rule 7).
rattle_factorial_code(dialect, Name, PredStr, Opts, Code) :-
    option(input(Input), Opts, fixed),
    rattle_factorial_max(Max),
    rattle_factorial_loop(Loop),
    rattle_factorial_main(Input, Name, Max, Opts, Main),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Linear Recursion (Rust dialect)
// Predicate: ~w/2

fn ~w(n: i64) -> i64 {
~s}

~s', [PredStr, Name, Loop, Main]).

rattle_factorial_main(fixed, Name, Max, Opts, Main) :-
    !,
    option(n(N), Opts, 0),
    must_be(integer, N),
    (   N >= 0, N =< Max
    ->  true
    ;   throw(error(domain_error(rattle_factorial_n, N),
                    context(rattle_target:compile_predicate/3,
                            'n is outside 0..20: negative n fails in Prolog, and 21! leaves the i64 range')))
    ),
    format(string(Main),
'fn main() {
    println!("{}", ~w(~d));
}
', [Name, N]).
rattle_factorial_main(args, Name, Max, _Opts, Main) :-
    !,
    format(string(Call), "~w(driver_input)", [Name]),
    rattle_driver_main(dialect, i64(0, Max), Call, Main).
rattle_factorial_main(Input, _, _, _, _) :-
    throw(error(domain_error(rattle_input, Input), context(rattle_target:compile_predicate/3, _))).

%% ============================================
%% LINEAR RECURSION ON A LIST (stage 2 S2.3)
%% ============================================

% The list fold shapes, each exact:
%   p([], B).                                   B an integer literal
%   p([H|T], R) :- p(T, R1), R is Step.
% with Step one of
%   add_one  R1 + 1  (or 1 + R1)   list_length/2 (H unused)
%   add      H + R1  (or R1 + H)
%   sub      H - R1
%   mul      H * R1
% The Prolog combines after the call, so the result is a right fold: the last
% item is combined with B first. The loop walks the list from right to left
% (items.iter().rev()) and applies the step with the item on the left, so the
% operand order and every running value match the Prolog. A left-to-right loop
% would be wrong even for +: [i64::MAX, 1, -1] overflows left to right but not
% as a right fold. R1 - H and R1 * H are refused, as S2.1 refuses H - Acc and
% H * Acc; so are another base (a variable, a float, a second base clause),
% an extra goal, the combine before the call, a step that reads H twice, and a
% call qualified with a module other than user.
% Both forms exist: the dialect (.rs) form with a driver main, and the plain
% (.rt) form, a library function whose contract (requires the right fold's
% running values fit, ensures result ≡ foldr Op B items.now) the
% counter-example search reads (stage 2 plan, rules 3 and 5) and the rewrite
% check's T2 (slice R2) rewrites. The plain form takes a base of 0 or more: its
% contract writes the base as the ℤ literal pos B, and the .rt prelude has no
% literal for a negative ℤ (negsuc is not in it), so a negative base is
% refused there with domain_error(rattle_plain_base, B); the .rs form takes it.
% The hook leaves the shape in the global rattle_hook_shape, for rattle_specs/2.
linear_recursion:compile_linear_pattern(rattle, PredStr, 2, Base, Rec, _Memo, _Strategy, Code) :-
    rattle_list_fold_shape(Base, Rec, BaseValue, Step),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    memberchk(Form, [plain, dialect]),
    rattle_check_i64(BaseValue, rattle_base, compile_predicate/3),
    (   Form == plain, BaseValue < 0
    ->  throw(error(domain_error(rattle_plain_base, BaseValue),
                    context(rattle_target:compile_predicate/3,
                            'the .rt contract writes the base as pos B, and the prelude has no negative ℤ literal')))
    ;   true
    ),
    b_setval(rattle_hook_shape, right_fold(Step, BaseValue)),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_list_fold_code(Form, Step, Name, PredStr, BaseValue, Opts, Code).

%% rattle_list_fold_shape(+BaseClauses, +RecClauses, -BaseValue, -Step)
%  True only for exactly one base clause p([], B), B an integer, and exactly
%  one recursive clause p([H|T], R) :- p(T, R1), R is Expr, all distinct
%  variables, where Expr is one of the step shapes above.
rattle_list_fold_shape([clause(BaseHead, true)], [clause(RecHead, Body)], BaseValue, Step) :-
    BaseHead =.. [Name, Nil, BaseValue],
    Nil == [],
    integer(BaseValue),
    RecHead =.. [Name, List, R],
    nonvar(List), List = [H|T],
    var(H), var(T), var(R),
    rattle_distinct_vars([H, T, R]),
    rattle_user_goal(Body, Body1),
    nonvar(Body1), Body1 = (Call0, Combine),
    rattle_user_goal(Call0, Call),
    nonvar(Call), Call =.. [Name, T2, R1],
    T2 == T, var(R1),
    rattle_distinct_vars([H, T, R, R1]),
    nonvar(Combine), Combine = (R2 is Expr), R2 == R,
    rattle_right_step_expr(Expr, H, R1, Step).

% rattle_user_goal(+Goal, -Plain): Goal unqualified or qualified with user only,
% so that a same-named other:p(T, R1) is not taken for the self-call, nor a
% body qualified as a whole, other:(p(T, R1), R is H + R1) (dot's reviews of
% #4552).
rattle_user_goal(Goal, Plain) :-
    (   nonvar(Goal), Goal = M:G
    ->  M == user, rattle_user_goal(G, Plain)
    ;   Plain = Goal
    ).

%% rattle_right_step_expr(+Expr, +H, +R1, -Step)
rattle_right_step_expr(Expr, _H, R1, add_one) :-
    nonvar(Expr), Expr = (X + Y),
    (   X == R1, Y == 1 -> true ; X == 1, Y == R1 ),
    !.
rattle_right_step_expr(Expr, H, R1, add) :-
    nonvar(Expr), Expr = (X + Y),
    (   X == H, Y == R1 -> true ; X == R1, Y == H ),
    !.
rattle_right_step_expr(Expr, H, R1, sub) :-
    nonvar(Expr), Expr = (X - Y), X == H, Y == R1, !.
rattle_right_step_expr(Expr, H, R1, mul) :-
    nonvar(Expr), Expr = (X * Y), X == H, Y == R1, !.

%% rattle_right_step_loop(+Step, -Loop): the loop over items from right to
%  left, with the item on the left of the step.
rattle_right_step_loop(add_one, "    for _ in items.iter().rev() {\n        acc += 1;\n    }\n").
rattle_right_step_loop(add,     "    for &item in items.iter().rev() {\n        acc = item + acc;\n    }\n").
rattle_right_step_loop(sub,     "    for &item in items.iter().rev() {\n        acc = item - acc;\n    }\n").
rattle_right_step_loop(mul,     "    for &item in items.iter().rev() {\n        acc = item * acc;\n    }\n").

%% rattle_right_step_contract(?Step, -Def, -Lambda): the right prefix-fits
%  definition the requires names, and the ℤ step the ensures folds with, the
%  item on the left as in the loop. The definitions are named after the step,
%  and apart from S2.1's (Prefix...Fit), so a crate can hold both (rule 8).
rattle_right_step_contract(add_one, 'RightCountsFit',      'λ _ total. total +ℤ pos 1').
rattle_right_step_contract(add,     'RightSumsFit',        'λ item total. item +ℤ total').
rattle_right_step_contract(sub,     'RightDifferencesFit', 'λ item total. item -ℤ total').
rattle_right_step_contract(mul,     'RightProductsFit',    'λ item total. item *ℤ total').

% Plain Rattle: the library function only, no main (as for the other plain
% forms). The requires bounds every running value of the right fold, the base
% included, to i64 (rule 6), so no step of the loop can overflow; its
% definition is in the crate's specs/Lib.antt (rattle_specs/2). The ensures is
% a foldr over ℤ with the step's operation, the item on the left; pos, +ℤ, -ℤ
% and *ℤ are in the prelude, foldr is imported. EXPERIMENTAL until a pinned
% Rattle build checks it (see docs/RATTLE_TARGET.md).
rattle_list_fold_code(plain, Step, Name, PredStr, BaseValue, _Opts, Code) :-
    !,
    rattle_right_step_contract(Step, Def, Lambda),
    rattle_right_step_loop(Step, Loop),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Linear Recursion on a list (plain Rattle)
// Predicate: ~w/2 (a right fold: the list is walked from right to left)
// EXPERIMENTAL: not yet checked by a Rattle build.

ghost { from std.List use foldr };

#[partial]
pub fn ~w(items: &[i64]) -> i64
    requires { specs.~w (pos ~d) items.now }
    ensures { result ≡ foldr (~w) (pos ~d) items.now }
{
    let mut acc: i64 = ~d;
~s    acc
}
', [PredStr, Name, Def, BaseValue, Lambda, BaseValue, BaseValue, Loop]).
% Rust dialect: the loop with no contract, plus a main. A list whose running
% values from the base leave i64 would overflow, so main never calls the
% function on one: input(fixed) refuses such a list when it is generated, and
% input(args) is the stage 2 driver with the right-to-left running-value check.
rattle_list_fold_code(dialect, Step, Name, PredStr, BaseValue, Opts, Code) :-
    option(input(Input), Opts, fixed),
    rattle_list_fold_main(Input, Step, Name, BaseValue, Opts, Main),
    rattle_right_step_loop(Step, Loop),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Linear Recursion on a list (Rust dialect)
// Predicate: ~w/2 (a right fold: the list is walked from right to left)

fn ~w(items: &[i64]) -> i64 {
    let mut acc: i64 = ~d;
~s    acc
}

~s', [PredStr, Name, BaseValue, Loop, Main]).

rattle_list_fold_main(fixed, Step, Name, BaseValue, Opts, Main) :-
    !,
    option(items(Items), Opts, []),
    must_be(list(integer), Items),
    (   member(Item, Items), \+ rattle_in_i64(Item)
    ->  throw(error(domain_error(rattle_i64_item, Item),
                    context(rattle_target:compile_predicate/3, 'an item is outside the i64 range')))
    ;   true
    ),
    (   rattle_right_running_values_fit(Step, BaseValue, Items)
    ->  true
    ;   throw(error(domain_error(rattle_i64_running_values, BaseValue-Items),
                    context(rattle_target:compile_predicate/3,
                            'a running value of the right fold from the base leaves the i64 range')))
    ),
    length(Items, N),
    atomic_list_concat(Items, ', ', ItemText),
    format(string(Main),
'fn main() {
    let items: [i64; ~d] = [~w];
    println!("{}", ~w(&items));
}
', [N, ItemText, Name]).
rattle_list_fold_main(args, Step, Name, BaseValue, _Opts, Main) :-
    !,
    format(string(Call), "~w(&driver_input)", [Name]),
    rattle_driver_main(dialect, i64_list_right_totals(Step, BaseValue), Call, Main).
rattle_list_fold_main(Input, _, _, _, _, _) :-
    throw(error(domain_error(rattle_input, Input), context(rattle_target:compile_predicate/3, _))).

%% rattle_right_running_values_fit(+Step, +Base, +Items)
%  Every running value of the right fold from Base, Base included, is in i64:
%  the values Base, Op(Xn, Base), Op(Xn-1, Op(Xn, Base)), ... in that order.
rattle_right_running_values_fit(Step, Base, Items) :-
    rattle_in_i64(Base),
    reverse(Items, Reversed),
    foldl(rattle_right_fit_step(Step), Reversed, Base, _).

rattle_right_fit_step(Step, Item, Acc0, Acc) :-
    rattle_right_step_value(Step, Item, Acc0, Acc),
    rattle_in_i64(Acc).

rattle_right_step_value(add_one, _, A, B) :- B is A + 1.
rattle_right_step_value(add, X, A, B) :- B is X + A.
rattle_right_step_value(sub, X, A, B) :- B is X - A.
rattle_right_step_value(mul, X, A, B) :- B is X * A.

%% ============================================
%% TWO CALLS: FIBONACCI (multifile dispatch, stage 2 S2.4)
%% ============================================

:- multifile multicall_linear_recursion:compile_multicall_pattern/6.

% Fibonacci's shape over a number, exact, under any name:
%   p(0, 0).
%   p(1, 1).
%   p(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, p(N1, F1), p(N2, F2), F is F1 + F2.
% (F2 + F1 is also accepted, as add accepts H + Acc, and N + -1 and N + -2, which
% is how SWI stores N - 1 and N - 2.) The multi-call linear recursion detector
% comes before the tree recursion detector in rattle_pattern_order/1 and passes
% the clauses, so the hook checks them; the tree hook gets only a pattern name,
% so the Rattle target registers none there. Emitted as a loop over two running
% values, not a memo: after k steps curr is Fib k and prev is Fib (k - 1), from
% (prev, curr) = (1, 0), so the loop's values are Fib 1, ..., Fib n and it stops
% as soon as it has Fib n, never computing Fib (n + 1). Refused: another base
% value or index, a missing or third base clause, another guard (N > 0, N >= 2,
% none), another step (N - 3), the calls or steps in another order, another
% combine (F1 * F2, F1 + F1, F1 - F2), an extra goal or clause. Both forms
% exist: the dialect (.rs) form with a driver main, and the plain (.rt) form, a
% library function whose contract (requires 0 ≤ n ≤ 92, ensures
% result ≡ specs.FibSpec n) the counter-example search reads and the rewrite
% check's T4 (R3) matches (stage 2 plan, rules 3 and 5). The hook leaves the
% shape in the global rattle_hook_shape, for rattle_specs/2.
multicall_linear_recursion:compile_multicall_pattern(rattle, PredStr, Base, Rec, _Memo, Code) :-
    rattle_fib_shape(Base, Rec),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    memberchk(Form, [plain, dialect]),
    b_setval(rattle_hook_shape, fib),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_fib_code(Form, Name, PredStr, Opts, Code).

%% rattle_fib_shape(+BaseClauses, +RecClauses)
%  True only for exactly the base clauses p(0, 0) and p(1, 1), in either order,
%  and exactly one recursive clause of the shape above, all distinct variables.
rattle_fib_shape([clause(B1, true), clause(B2, true)], [clause(RecHead, Body)]) :-
    B1 =.. [Name, X1, Y1], B2 =.. [Name, X2, Y2],
    msort([X1-Y1, X2-Y2], Bases), Bases == [0-0, 1-1],
    RecHead =.. [Name, N, F],
    var(N), var(F),
    rattle_distinct_vars([N, F]),
    rattle_user_goal(Body, Body1),
    nonvar(Body1), Body1 = (Guard, R1),
    nonvar(R1), R1 = (Step1, R2),
    nonvar(R2), R2 = (Step2, R3),
    nonvar(R3), R3 = (Call1G, R4),
    nonvar(R4), R4 = (Call2G, Combine),
    nonvar(Guard), Guard = (G1 > G2), G1 == N, G2 == 1,
    nonvar(Step1), Step1 = (N1 is E1), var(N1), rattle_minus_k(E1, N, 1),
    nonvar(Step2), Step2 = (N2 is E2), var(N2), rattle_minus_k(E2, N, 2),
    rattle_user_goal(Call1G, Call1), nonvar(Call1), Call1 =.. [Name, C1, F1],
    rattle_user_goal(Call2G, Call2), nonvar(Call2), Call2 =.. [Name, C2, F2],
    C1 == N1, C2 == N2, var(F1), var(F2),
    rattle_distinct_vars([N, F, N1, N2, F1, F2]),
    nonvar(Combine), Combine = (R is Sum), R == F,
    nonvar(Sum), Sum = (A + B),
    (   A == F1, B == F2 -> true ; A == F2, B == F1 ).

% N - K, or N + -K, which is how SWI stores it.
rattle_minus_k(Expr, N, K) :-
    nonvar(Expr),
    NegK is -K,
    (   Expr = (A - B), A == N, B == K
    ->  true
    ;   Expr = (A + B), A == N, B == NegK
    ).

%% rattle_fib_max(-Max): the largest n whose Fib n fits in an i64 (92).
rattle_fib_max(Max) :-
    rattle_fib_max(1, 0, 1, Max).
rattle_fib_max(K, Prev, Curr, Max) :-
    Next is Prev + Curr,
    (   rattle_in_i64(Next)
    ->  K1 is K + 1, rattle_fib_max(K1, Curr, Next, Max)
    ;   Max = K
    ).

% Plain Rattle: the library function only, no main (as for factorial). The
% loop overflows for n > 92 and gives 0 for negative n, where the Prolog fails,
% so the requires is the domain 0..92 (rule 7): the loop then evaluates
% Fib 1, ..., Fib n, each of which fits in an i64 (rule 6). The ensures names
% FibSpec, defined in the crate's specs/Lib.antt (rattle_specs/2) by the
% Prolog's three clauses. The range is 1..=n, the form the counter-example
% search and the rewrite check read (the .rs form's 0..n runs as many times),
% and the step's let has its type, as the search's fragment asks. EXPERIMENTAL
% until a pinned Rattle build checks it (see docs/RATTLE_TARGET.md).
rattle_fib_code(plain, Name, PredStr, _Opts, Code) :-
    !,
    rattle_fib_max(Max),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Two calls (Fibonacci, plain Rattle)
// Predicate: ~w/2 (a loop over two running values: (prev, curr) starts
// at (1, 0), and after k >= 1 steps curr is Fib k and prev is Fib (k - 1);
// it stops at Fib n)
// EXPERIMENTAL: not yet checked by a Rattle build.

#[partial]
pub fn ~w(n: i64) -> i64
    requires { pos 0 ≤ℤ n × n ≤ℤ pos ~d }
    ensures { result ≡ specs.FibSpec n }
{
    let mut prev: i64 = 1;
    let mut curr: i64 = 0;
    for _ in 1..=n {
        let next: i64 = prev + curr;
        prev = curr;
        curr = next;
    }
    curr
}
', [PredStr, Name, Max]).
% Rust dialect: the loop with no contract, plus a main. The loop overflows for
% n > 92 and gives 0 for negative n, where the Prolog fails, so main never calls
% it outside 0..92: input(fixed) refuses such an n when it is generated, and
% input(args) is the stage 2 driver with the domain 0..92 (rule 7), which
% refuses 93 before any arithmetic.
rattle_fib_code(dialect, Name, PredStr, Opts, Code) :-
    option(input(Input), Opts, fixed),
    rattle_fib_max(Max),
    rattle_fib_main(Input, Name, Max, Opts, Main),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Two calls (Fibonacci, Rust dialect)
// Predicate: ~w/2 (a loop over two running values; it stops at Fib n)

fn ~w(n: i64) -> i64 {
    let mut prev: i64 = 1;
    let mut curr: i64 = 0;
    for _ in 0..n {
        let next = prev + curr;
        prev = curr;
        curr = next;
    }
    curr
}

~s', [PredStr, Name, Main]).

rattle_fib_main(fixed, Name, Max, Opts, Main) :-
    !,
    option(n(N), Opts, 0),
    must_be(integer, N),
    (   N >= 0, N =< Max
    ->  true
    ;   throw(error(domain_error(rattle_fib_n, N),
                    context(rattle_target:compile_predicate/3,
                            'n is outside 0..92: negative n fails in Prolog, and Fib 93 leaves the i64 range')))
    ),
    format(string(Main),
'fn main() {
    println!("{}", ~w(~d));
}
', [Name, N]).
rattle_fib_main(args, Name, Max, _Opts, Main) :-
    !,
    format(string(Call), "~w(driver_input)", [Name]),
    rattle_driver_main(dialect, i64(0, Max), Call, Main).
rattle_fib_main(Input, _, _, _, _) :-
    throw(error(domain_error(rattle_input, Input), context(rattle_target:compile_predicate/3, _))).

%% ============================================
%% MUTUAL RECURSION: IS_EVEN / IS_ODD (multifile dispatch, stage 2 S2.5)
%% ============================================

:- multifile mutual_recursion:compile_mutual_pattern/5.

% Two predicates on one integer that call each other on N - 1, exact, under any
% names. Each has at most one fact with an integer, and exactly one rule
%   p(N) :- N > G, N1 is N - 1, q(N1).
% with G an integer and q the other predicate (N + -1, which is how SWI stores
% N - 1, is the same rule). is_even/1 and is_odd/1 are the usual pair:
%   is_even(0).
%   is_even(N) :- N > 0, N1 is N - 1, is_odd(N1).
%   is_odd(N) :- N > 0, N1 is N - 1, is_even(N1).
% (is_odd(1) with N > 1 is the same pair). Clauses in either order. Only
% success or failure is asked of these predicates, so p(n) succeeds exactly
% when n is p's fact, or n > G and q(n - 1) succeeds, and the clauses' order
% doesn't change that. Each predicate is one function returning bool, a loop
% that alternates between the two while counting n down, not two functions that
% call each other, whose stack would grow with n (stage 2 plan, S2.5). n - 1
% can't overflow, since n > G >= i64::MIN. Inputs the clauses don't cover fail
% as in Prolog, so is_even(-2) and is_odd(0) are false. Refused: a group of
% another size, another arity, a second fact or rule, a fact that isn't an
% integer in the i64 range, another guard (N >= G, G < N, none, a non-integer
% bound), another step (N - 2, N + 1), the goals in another order, a call on N,
% a call to the same predicate, an extra goal, and a call in another module, and
% two names that map to one function name (ghost/1 and ghost_/1).
% Both forms exist. The dialect (.rs) form takes every pair above. The plain
% (.rt) form takes the usual pair only: both guards N > 0, and one fact p(0)
% on one predicate and none on the other (rattle_mutual_plain/4); any other
% pair the .rs form takes is refused there with
% domain_error(rattle_plain_mutual, Entry/1). Its contract is a pair of spec
% equations that the counter-example search and the rewrite check (T5, T6)
% read. The hook leaves the shape in the global rattle_hook_shape, for
% rattle_specs/2.
mutual_recursion:compile_mutual_pattern(rattle, Group, _Memo, _Strategy, Code) :-
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    memberchk(Form, [plain, dialect]),
    option(rattle_mutual_entry(Entry/1), Opts),
    rattle_mutual_shape(Group, Entry, Other, EntrySpec, OtherSpec),
    rattle_check_name(Other),
    sanitize_rattle_name(Entry, EntryName),
    sanitize_rattle_name(Other, OtherName),
    % Two names can map to one function name (ghost and ghost_ both give ghost_).
    (   EntryName \== OtherName
    ->  true
    ;   throw(error(domain_error(rattle_predicate_name, Other),
                    context(rattle_target:compile_predicate/3,
                            'the two predicates map to the same Rattle function name')))
    ),
    (   Form == dialect
    ->  rattle_mutual_code(Entry-EntryName-EntrySpec, Other-OtherName-OtherSpec, Opts, Code)
    ;   (   rattle_mutual_plain(Entry-EntryName-EntrySpec, Other-OtherName-OtherSpec, Even, Odd)
        ->  true
        ;   throw(error(domain_error(rattle_plain_mutual, Entry/1),
                        context(rattle_target:compile_predicate/3,
                                'the plain form takes the pair with guards N > 0 and one fact p(0) on one predicate only; pass rattle_form(dialect) for the others')))
        ),
        b_setval(rattle_hook_shape, mutual(Even, Odd)),
        rattle_mutual_plain_code(Even, Odd, Code)
    ).

%% rattle_mutual_plain(+Entry-Name-Spec, +Other-Name-Spec, -Even, -Odd)
%  The pair the plain form takes: both guards 0 (N > 0), one predicate with
%  the fact 0 and the other with no fact. Even is Pred-Name of the one with
%  the fact (it succeeds at the even n >= 0), Odd the other (the odd n).
rattle_mutual_plain(E-EN-alt(EF, EG), O-ON-alt(OF, OG), Even, Odd) :-
    EG == 0, OG == 0,
    (   EF == [0], OF == [] -> Even = E-EN, Odd = O-ON
    ;   EF == [], OF == [0] -> Even = O-ON, Odd = E-EN
    ).

%% rattle_mutual_plain_code(+Even, +Odd, -Code)
%  Plain Rattle: one library function per predicate, no main, the one with
%  the fact first whichever predicate was asked for, so the pair gets one
%  file. Each is a loop over 1..=n that flips at_<even>, the state, from its
%  start (true for the even predicate, false for the odd one): after k flips
%  the state is true exactly when the clauses being applied are the even
%  predicate's, and at k = n only that predicate's fact p(0) can succeed.
%  The guard 0 <= n gives false for a negative n, where no clause applies
%  and the Prolog fails. Nothing in the loop is i64 arithmetic (the range
%  counts itself), so nothing can panic and no requires is needed; the loop
%  runs n times. The ensures names EvenSpec or OddSpec, defined in the
%  crate's specs/Lib.antt (rattle_specs/2) by the Prolog's clauses.
%  EXPERIMENTAL until a pinned Rattle build checks it (see docs/RATTLE_TARGET.md).
rattle_mutual_plain_code(Even-EvenName, Odd-OddName, Code) :-
    format(atom(StateVar), "at_~w", [EvenName]),
    rattle_mutual_plain_fn(EvenName, StateVar, true, 'EvenSpec', EvenFn),
    rattle_mutual_plain_fn(OddName, StateVar, false, 'OddSpec', OddFn),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Mutual recursion (plain Rattle)
// Predicates: ~w/1 and ~w/1 (each a loop that flips between the two
// n times; true where the Prolog succeeds, false where it fails)
// EXPERIMENTAL: not yet checked by a Rattle build.

~s
~s', [Even, Odd, EvenFn, OddFn]).

rattle_mutual_plain_fn(Name, StateVar, Start, Spec, Fn) :-
    format(string(Fn),
'#[partial]
pub fn ~w(n: i64) -> bool
    ensures { result ≡ specs.~w n }
{
    let mut ~w: bool = ~w;
    for _ in 1..=n {
        ~w = !~w;
    }
    0 <= n && ~w
}
', [Name, Spec, StateVar, Start, StateVar, StateVar, StateVar]).

%% rattle_mutual_shape(+Group, +Entry, -Other, -EntrySpec, -OtherSpec)
%  Group is Entry/1 and one other predicate Other/1, each with the clauses above.
%  A Spec is alt(Facts, Guard): Facts is [] or [B], the fact's integer, and Guard
%  is G in the rule's N > G.
rattle_mutual_shape(Group, Entry, Other, EntrySpec, OtherSpec) :-
    msort(Group, Sorted),
    length(Sorted, 2),
    select(Entry/1, Sorted, [Other/1]),
    Other \== Entry,
    rattle_mutual_pred(Entry, Other, EntrySpec),
    rattle_mutual_pred(Other, Entry, OtherSpec).

rattle_mutual_pred(Pred, Callee, alt(Facts, Guard)) :-
    functor(Head, Pred, 1),
    findall(Head-Body, clause(user:Head, Body), Clauses),
    partition(rattle_mutual_fact, Clauses, FactClauses, Rules),
    Rules = [Rule],
    rattle_mutual_rule(Rule, Callee, Guard),
    length(FactClauses, NF), NF =< 1,
    findall(B, ( member(H-true, FactClauses), arg(1, H, B) ), Facts),
    forall(member(B, Facts), rattle_in_i64(B)).

rattle_mutual_fact(_-true).

rattle_mutual_rule(Head-Body, Callee, G) :-
    arg(1, Head, N), var(N),
    rattle_user_goal(Body, Body1),
    nonvar(Body1), Body1 = (Guard, R1),
    nonvar(R1), R1 = (Step, CallG),
    nonvar(Guard), Guard = (A > G), A == N, rattle_in_i64(G),
    nonvar(Step), Step = (N1 is E), var(N1), rattle_minus_k(E, N, 1),
    rattle_distinct_vars([N, N1]),
    rattle_user_goal(CallG, Call), nonvar(Call),
    Call =.. [Callee, C], C == N1.

% Rust dialect: one loop function per predicate (the entry first), plus a main.
% Both loops are the same but for the state they start in, at_<entry>: true
% while the clauses being applied to k are the entry's, false while they are
% the other predicate's.
rattle_mutual_code(Entry-EntryName-EntrySpec, Other-OtherName-OtherSpec, Opts, Code) :-
    format(atom(StateVar), "at_~w", [EntryName]),
    rattle_mutual_step(EntrySpec, EntryStep),
    rattle_mutual_step(OtherSpec, OtherStep),
    rattle_mutual_fn(EntryName, StateVar, true, EntryStep, OtherStep, EntryFn),
    rattle_mutual_fn(OtherName, StateVar, false, EntryStep, OtherStep, OtherFn),
    option(input(Input), Opts, fixed),
    rattle_mutual_main(Input, EntryName, Opts, Main),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Mutual recursion (Rust dialect)
// Predicates: ~w/1 and ~w/1 (each a loop that alternates between the two
// while counting n down; true where the Prolog succeeds, false where it fails)

~s
~s
~s', [Entry, Other, EntryFn, OtherFn, Main]).

% The block for one predicate's clauses at k: its fact, then its rule's guard;
% past the guard, the rule's call moves on to the other predicate at k - 1.
rattle_mutual_step(alt(Facts, G), Text) :-
    (   Facts = [B]
    ->  format(string(FactText), "            if k == ~d {\n                return true;\n            }\n", [B])
    ;   FactText = ""
    ),
    format(string(Text), "~s            if k <= ~d {\n                return false;\n            }\n", [FactText, G]).

rattle_mutual_fn(Name, StateVar, Start, EntryStep, OtherStep, Fn) :-
    format(string(Fn),
'fn ~w(n: i64) -> bool {
    let mut k: i64 = n;
    let mut ~w: bool = ~w;
    loop {
        if ~w {
~s        } else {
~s        }
        k = k - 1;
        ~w = !~w;
    }
}
', [Name, StateVar, Start, StateVar, EntryStep, OtherStep, StateVar, StateVar]).

rattle_mutual_main(fixed, Name, Opts, Main) :-
    !,
    option(n(N), Opts, 0),
    rattle_check_i64(N, rattle_mutual_n, compile_predicate/3),
    format(string(Main),
'fn main() {
    println!("{}", ~w(~d));
}
', [Name, N]).
rattle_mutual_main(args, Name, _Opts, Main) :-
    !,
    format(string(Call), "~w(driver_input)", [Name]),
    rattle_driver_main(dialect, i64(-9223372036854775808, 9223372036854775807), Call, Main).
rattle_mutual_main(Input, _, _, _) :-
    throw(error(domain_error(rattle_input, Input), context(rattle_target:compile_predicate/3, _))).

%% ============================================
%% DRIVER MAIN (stage 2)
%% ============================================

%% rattle_driver_main(+Form, +Input, +Call, -Main)
%  A main that reads one argument, checks it, and prints Call's value with
%  println!. Call is a Rust expression over driver_input, the parsed argument.
%  Input is one of:
%    i64(Lo, Hi)  one integer, accepted only in Lo..=Hi (rule 7's explicit domain)
%    i64_list     comma-separated integers; the empty string is the empty list
%    i64_list_totals(Step, Seed)
%                 i64_list, and every running value of the fold from Seed,
%                 Seed included, must fit in i64 (dot's check for S2.1). Step is
%                 add (Acc + X), add_one (Acc + 1), sub (Acc - X) or mul (Acc * X).
%                 The check uses checked arithmetic, so it holds in an optimized
%                 build too, where overflow would otherwise wrap.
%    i64_list_right_totals(Step, Base)
%                 i64_list, and every running value of the right fold from Base,
%                 Base included, must fit in i64, walking the list from right to
%                 left (S2.3). Step is add_one (Acc + 1), add (X + Acc), sub
%                 (X - Acc) or mul (X * Acc), with X the item.
%  A missing argument, a part that isn't an i64, an integer outside the domain,
%  or a running value outside i64 prints a message on stderr and exits with
%  status 2, before Call runs.
%  Form plain marks main #[unconfined], since it prints (Rattle docs/GUIDE.md,
%  lines 95 to 97); dialect leaves the attribute out, as rustc rejects it and the
%  Rust dialect doesn't confine printing. A main that prints has no ensures.
rattle_driver_main(Form, Input, Call, Main) :-
    must_be(oneof([plain, dialect]), Form),
    must_be(string, Call),
    (   Form == plain -> Attr = "#[unconfined]\n" ; Attr = "" ),
    rattle_driver_parse(Input, Usage, Parse),
    format(string(Main),
'~sfn main() {
    let driver_arg = match std::env::args().nth(1) {
        Some(text) => text,
        None => {
            eprintln!("usage: give one argument, ~s");
            std::process::exit(2);
        }
    };
~s    println!("{}", ~s);
}
', [Attr, Usage, Parse, Call]).

rattle_driver_parse(i64(Lo, Hi), Usage, Parse) :-
    !,
    must_be(integer, Lo),
    must_be(integer, Hi),
    (   Lo =< Hi, Lo >= -9223372036854775808, Hi =< 9223372036854775807
    ->  true
    ;   throw(error(domain_error(rattle_i64_domain, Lo-Hi), context(rattle_target:rattle_driver_main/4, _)))
    ),
    format(string(Usage), "an integer from ~d to ~d", [Lo, Hi]),
    % A bound at i64's own limit needs no check (rustc warns that it is useless).
    findall(Test,
            (   Lo > -9223372036854775808, format(string(Test), "driver_input < ~d", [Lo])
            ;   Hi < 9223372036854775807, format(string(Test), "driver_input > ~d", [Hi])
            ),
            Tests),
    (   Tests == []
    ->  DomainCheck = ""
    ;   atomic_list_concat(Tests, ' || ', Cond),
        format(string(DomainCheck),
'    if ~w {
        eprintln!("outside the domain ~d to ~d: {}", driver_input);
        std::process::exit(2);
    }
', [Cond, Lo, Hi])
    ),
    format(string(Parse),
'    let driver_input: i64 = match driver_arg.trim().parse::<i64>() {
        Ok(value) => value,
        Err(_) => {
            eprintln!("not an i64: {}", driver_arg);
            std::process::exit(2);
        }
    };
~s', [DomainCheck]).
rattle_driver_parse(i64_list, "a comma-separated list of integers (empty for none)", Parse) :-
    !,
    Parse =
"    let mut driver_input: Vec<i64> = Vec::new();
    if !driver_arg.is_empty() {
        for part in driver_arg.split(',') {
            match part.trim().parse::<i64>() {
                Ok(value) => driver_input.push(value),
                Err(_) => {
                    eprintln!(\"not an i64: {}\", part);
                    std::process::exit(2);
                }
            }
        }
    }
".
rattle_driver_parse(i64_list_totals(Step, Seed), Usage, Parse) :-
    !,
    (   atom(Step), rattle_total_check(Step, Pattern, Method, Operand)
    ->  true
    ;   throw(error(domain_error(rattle_fold_step, Step), context(rattle_target:rattle_driver_main/4, _)))
    ),
    rattle_check_i64(Seed, rattle_seed, rattle_driver_main/4),
    rattle_driver_parse(i64_list, Usage, ListParse),
    % In a block, so driver_total is not in scope where main calls the function.
    format(string(Parse),
'~s    {
        let mut driver_total: i64 = ~d;
        for ~w in &driver_input {
            driver_total = match driver_total.~w(~w) {
                Some(total) => total,
                None => {
                    eprintln!("a running value from the seed ~d leaves the i64 range");
                    std::process::exit(2);
                }
            };
        }
    }
', [ListParse, Seed, Pattern, Method, Operand, Seed]).
rattle_driver_parse(i64_list_right_totals(Step, Base), Usage, Parse) :-
    !,
    (   atom(Step), rattle_right_total_check(Step, Pattern, Update)
    ->  true
    ;   throw(error(domain_error(rattle_fold_step, Step), context(rattle_target:rattle_driver_main/4, _)))
    ),
    rattle_check_i64(Base, rattle_base, rattle_driver_main/4),
    rattle_driver_parse(i64_list, Usage, ListParse),
    % As for i64_list_totals, but from the right, with the item on the left of
    % the step, as the right fold computes it.
    format(string(Parse),
'~s    {
        let mut driver_total: i64 = ~d;
        for ~w in driver_input.iter().rev() {
            driver_total = match ~w {
                Some(total) => total,
                None => {
                    eprintln!("a running value of the right fold from the base ~d leaves the i64 range");
                    std::process::exit(2);
                }
            };
        }
    }
', [ListParse, Base, Pattern, Update, Base]).
rattle_driver_parse(Input, _, _) :-
    throw(error(domain_error(rattle_driver_input, Input), context(rattle_target:rattle_driver_main/4, _))).

% rattle_right_total_check(?Step, -LoopPattern, -Update): Update is the checked
% step value, Op(value, driver_total).
rattle_right_total_check(add_one, '_', 'driver_total.checked_add(1)').
rattle_right_total_check(add, '&value', 'value.checked_add(driver_total)').
rattle_right_total_check(sub, '&value', 'value.checked_sub(driver_total)').
rattle_right_total_check(mul, '&value', 'value.checked_mul(driver_total)').

% rattle_total_check(?Step, -LoopPattern, -Method, -Operand)
rattle_total_check(add, '&value', checked_add, value).
rattle_total_check(add_one, '_', checked_add, 1).
rattle_total_check(sub, '&value', checked_sub, value).
rattle_total_check(mul, '&value', checked_mul, value).

%% rattle_vec(+Spec, -Text): a vec! call, in the three forms stage 2 uses.
%    list([])            vec![]
%    list([1, 2, 3])     vec![1, 2, 3]       (integers)
%    repeat(V, Count)    vec![V; Count]      V an integer; Count a natural number
%                                            or a Rust variable name (a usize)
rattle_vec(list(Items), Text) :-
    !,
    must_be(list(integer), Items),
    atomic_list_concat(Items, ', ', Inner),
    format(string(Text), "vec![~w]", [Inner]).
rattle_vec(repeat(Value, Count), Text) :-
    !,
    must_be(integer, Value),
    (   integer(Count), Count >= 0
    ->  true
    ;   atom(Count), atom_codes(Count, [C|Cs]), rattle_ident_start(C), forall(member(D, Cs), rattle_ident_char(D)),
        \+ rattle_reserved_word(Count)
    ->  true
    ;   throw(error(domain_error(rattle_vec_count, Count), context(rattle_target:rattle_vec/2, _)))
    ),
    format(string(Text), "vec![~w; ~w]", [Value, Count]).
rattle_vec(Spec, _) :-
    throw(error(domain_error(rattle_vec_spec, Spec), context(rattle_target:rattle_vec/2, _))).

rattle_ident_start(C) :- ( code_type(C, csymf) -> true ; C == 0'_ ).
rattle_ident_char(C) :- code_type(C, csym).

%% rattle_specs(+Pred/Arity, -Text): the crate's specs/Lib.antt for the plain form.
%  Given for any predicate whose plain form compile_predicate/3 emits through the
%  tail recursion hook (an accumulator shape: add, add_one, sub or mul), under any
%  name; refused like compile_predicate/3 otherwise. The definition is named after
%  the step, not the predicate: it depends on the step alone, so two predicates
%  with one step can share it (stage 2 plan, rule 8). PrefixSumsFit keeps its name.
%  Also given for a predicate in factorial/2's shape (the linear recursion hook),
%  whose specs define FactorialNat and FactorialSpec, named after the function
%  they define, which depends on the shape alone, as the steps' names do; and
%  for a right fold (S2.3, the linear recursion hook on a list), whose specs
%  define the step's right prefix-fits rule (RightSumsFit, RightCountsFit,
%  RightDifferencesFit or RightProductsFit), named after the step as S2.1's are;
%  and for either predicate of S2.5's mutual pair (the mutual hook), whose
%  specs define EvenNat, OddNat, EvenSpec and OddSpec, the same file for both;
%  and for a predicate in Fibonacci's shape (S2.4, the multi-call linear
%  recursion hook), whose specs define FibNat and FibSpec, named after the
%  shape as FactorialSpec is.
rattle_specs(Pred/2, Text) :-
    b_setval(rattle_hook_shape, none),
    member(Pattern, [linear_recursion, multicall_linear_recursion]),
    rattle_compile_pattern(Pred/2, [rattle_form(plain)], Pattern, _),
    b_getval(rattle_hook_shape, Shape),
    Shape \== none,
    !,
    (   Shape == factorial
    ->  rattle_factorial_specs(Pred, Text)
    ;   Shape == fib
    ->  rattle_fib_specs(Pred, Text)
    ;   Shape = right_fold(Step, _)
    ->  rattle_right_fold_specs(Pred, Step, Text)
    ).
rattle_specs(Pred/1, Text) :-
    b_setval(rattle_hook_shape, none),
    rattle_compile_pattern(Pred/1, [rattle_form(plain)], mutual_recursion, _),
    b_getval(rattle_hook_shape, mutual(Even-_, Odd-_)),
    !,
    rattle_mutual_specs(Even, Odd, Text).
rattle_specs(PI, Text) :-
    b_setval(rattle_hook_step, none),
    (   PI = Pred/3,
        rattle_compile_pattern(PI, [rattle_form(plain)], tail_recursion, _),
        b_getval(rattle_hook_step, Step),
        Step \== none
    ->  true
    ;   rattle_refuse(PI)
    ),
    rattle_step_contract(Step, Def, _),
    rattle_step_specs(Step, IntNames, Why, ItemPat, Next),
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w/3
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Rattle.core.specs.Numbers.Int use Fits
from RattleIntegers.Integer use ~w
from std.List use List, [], ◌∷◌

~wpub ~w : ℤ → List ℤ → Type 0
~w total [] = Fits 64 total
~w total (~w ∷ rest) = Fits 64 total × ~w (~w) rest
", [Pred, IntNames, Why, Def, Def, Def, ItemPat, Def, Next]).

%% rattle_mutual_specs(+Even, +Odd, -Text): specs/Lib.antt for S2.5's pair.
%  EvenNat and OddNat are the Prolog's clauses on ℕ, one equation each: the
%  fact p(0) is EvenNat's zero equation (OddNat zero is false, as the odd
%  predicate has no fact), and each rule p(N) :- N > 0, N1 is N - 1, q(N1)
%  is p's suc equation. They call each other, so they are one mutual block.
%  EvenSpec and OddSpec take them to ℤ, the type of an i64 in a contract;
%  for a negative n no clause applies, so both are false. The names follow
%  the shape (the predicate with the fact holds at the even n), as
%  FactorialSpec's do, so both predicates get the same file.
rattle_mutual_specs(Even, Odd, Text) :-
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w/1 and ~w/1
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Prim.Native.Nat use suc, zero, ℕ
from RattleIntegers.Integer use negsuc, pos, ℤ
from std.Bool use Bool, false, true

-- The clauses on the natural numbers, one equation each: the fact ~w(0)
-- is EvenNat zero, and a rule p(N) :- N > 0, N1 is N - 1, q(N1) is p's
-- suc equation (N > 0 with N - 1 is the suc pattern). ~w/1 has no fact, so
-- OddNat zero is false. The two call each other: one mutual block.
mutual
  pub EvenNat : ℕ → Bool
  EvenNat zero = true
  EvenNat (suc k) = OddNat k

  pub OddNat : ℕ → Bool
  OddNat zero = false
  OddNat (suc k) = EvenNat k

-- For an i64 n, whose type in a contract is ℤ. No clause covers a negative
-- n, so the Prolog fails there and both are false.
pub EvenSpec : ℤ → Bool
EvenSpec (pos k) = EvenNat k
EvenSpec (negsuc _) = false

pub OddSpec : ℤ → Bool
OddSpec (pos k) = OddNat k
OddSpec (negsuc _) = false
", [Even, Odd, Even, Odd]).

%% rattle_fib_specs(+Pred, -Text): specs/Lib.antt for Fibonacci's shape (S2.4).
%  FibNat is the Prolog's three clauses on ℕ: the two base clauses are the zero
%  and (suc zero) patterns, and the N > 1 guard with N - 1 and N - 2 is the
%  (suc (suc k)) pattern, N - 1 being suc k and N - 2 being k, so the
%  recursion is structural. The step is F1 + F2 (FibNat (suc k) +ℤ FibNat k)
%  whichever order the source adds in, ℤ's + being commutative. FibSpec takes
%  it to ℤ, the type of an i64 in a contract; the requires keeps a negative n
%  out, and the negsuc clause gives pos 0 there only because a definition must
%  cover every ℤ.
rattle_fib_specs(Pred, Text) :-
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w/2
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Prim.Native.Nat use suc, zero, ℕ
from RattleIntegers.Integer use negsuc, pos, ℤ, ◌+ℤ◌

-- Fib k by the three Prolog clauses, f(0, 0), f(1, 1) and
-- f(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, f(N1, F1), f(N2, F2), F is F1 + F2,
-- on the natural numbers: N > 1 with N - 1 and N - 2 is the suc (suc k)
-- pattern, N - 1 being suc k and N - 2 being k.
pub FibNat : ℕ → ℤ
FibNat zero = pos 0
FibNat (suc zero) = pos 1
FibNat (suc (suc k)) = FibNat (suc k) +ℤ FibNat k

-- Fib n for an i64 n, whose type in a contract is ℤ. The Prolog fails for a
-- negative n, and the requires (0 ≤ n ≤ 92) keeps one out; the negsuc clause
-- gives pos 0 there only because a definition must cover every ℤ.
pub FibSpec : ℤ → ℤ
FibSpec (pos k) = FibNat k
FibSpec (negsuc _) = pos 0
", [Pred]).

%% rattle_factorial_specs(+Pred, -Text): specs/Lib.antt for factorial/2's shape.
%  FactorialNat is the Prolog's two clauses on ℕ, where the zero and suc patterns
%  are its base clause and its N > 0 guard with N - 1: each step multiplies the
%  index into the smaller factorial (N * F1), so the recursion is structural.
%  FactorialSpec takes it to ℤ, the type of an i64 in a contract. The Prolog
%  fails for a negative n; the requires keeps such an n out, and the negsuc
%  clause gives pos 0 there only because a definition must cover every ℤ.
rattle_factorial_specs(Pred, Text) :-
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w/2
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Prim.Native.Nat use suc, zero, ℕ
from RattleIntegers.Integer use negsuc, pos, ℤ, ◌*ℤ◌

-- k! by the two Prolog clauses, f(0, 1) and
-- f(N, F) :- N > 0, N1 is N - 1, f(N1, F1), F is N * F1,
-- on the natural numbers: N > 0 with N - 1 is the suc pattern.
pub FactorialNat : ℕ → ℤ
FactorialNat zero = pos 1
FactorialNat (suc k) = pos (suc k) *ℤ FactorialNat k

-- n! for an i64 n, whose type in a contract is ℤ. The Prolog fails for a
-- negative n, and the requires (0 ≤ n ≤ 20) keeps one out; the negsuc clause
-- gives pos 0 there only because a definition must cover every ℤ.
pub FactorialSpec : ℤ → ℤ
FactorialSpec (pos k) = FactorialNat k
FactorialSpec (negsuc _) = pos 0
", [Pred]).

%% rattle_right_fold_specs(+Pred, +Step, -Text): specs/Lib.antt for a right
%  fold (S2.3). The definition holds when every running value of the right
%  fold from the base, the base included, fits in an i64: those of rest
%  first, then the value that combines x with rest's fold. It names foldr and
%  the ensures' step, so the rewrite check matches it against the loop.
rattle_right_fold_specs(Pred, Step, Text) :-
    rattle_right_step_contract(Step, Def, Lambda),
    rattle_right_step_specs(Step, IntNames, Why, ItemPat, NextFmt),
    format(string(Fold), "foldr (~w) base rest", [Lambda]),
    format(string(Next), NextFmt, [Fold]),
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w/2
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Rattle.core.specs.Numbers.Int use Fits
from RattleIntegers.Integer use ~w
from std.List use List, [], foldr, ◌∷◌

~wpub ~w : ℤ → List ℤ → Type 0
~w base [] = Fits 64 base
~w base (~w ∷ rest) = ~w base rest × Fits 64 (~s)
", [Pred, IntNames, Why, Def, Def, Def, ItemPat, Def, Next]).

%% rattle_right_step_specs(?Step, -IntImports, -Comment, -ItemPattern, -NextFormat)
%  NextFormat gives the running value for (x ∷ rest) from rest's fold (~s).
rattle_right_step_specs(add_one, 'ℤ, pos, ◌+ℤ◌',
'-- Every running count of the right fold from the base, the base included,
-- fits in an i64. The count only grows, so this holds when the final count
-- fits; it is stated per step, as for the other steps, so the rewrite check
-- reads one shape.
', '_', '~s +ℤ pos 1').
rattle_right_step_specs(add, 'ℤ, ◌+ℤ◌',
'-- Every running sum of the right fold from the base, the base included,
-- fits in an i64. Checking only the final sum would miss [-1, i64::MAX, 1]
-- from 0, whose running sums are 0, 1, i64::MAX + 1 and i64::MAX.
', x, 'x +ℤ ~s').
rattle_right_step_specs(sub, 'ℤ, ◌-ℤ◌',
'-- Every running difference of the right fold from the base, the base
-- included, fits in an i64. Checking only the final value would miss
-- [-2, i64::MIN] from 1, whose running values are 1, i64::MIN - 1 and i64::MAX.
', x, 'x -ℤ ~s').
rattle_right_step_specs(mul, 'ℤ, ◌*ℤ◌',
'-- Every running product of the right fold from the base, the base included,
-- fits in an i64. Checking only the final product would miss [0, 2^62, 2]
-- from 1, whose running products are 1, 2, 2^63 and 0.
', x, 'x *ℤ ~s').

%% rattle_step_specs(?Step, -IntImports, -Comment, -ItemPattern, -NextTotal)
rattle_step_specs(add, 'ℤ, ◌+ℤ◌',
'-- Every running total from the seed, the seed included, fits in an i64.
-- Checking only the final sum would miss a seed of i64::MAX with [1, -1].
', x, 'total +ℤ x').
rattle_step_specs(add_one, 'ℤ, pos, ◌+ℤ◌',
'-- Every running count from the seed, the seed included, fits in an i64.
-- The count only grows, so this holds when the final count fits; it is stated
-- per step, as for the other steps, so the rewrite check reads one shape.
', '_', 'total +ℤ pos 1').
rattle_step_specs(sub, 'ℤ, ◌-ℤ◌',
'-- Every running difference from the seed, the seed included, fits in an i64.
-- Checking only the final value would miss a seed of i64::MIN with [1, -1].
', x, 'total -ℤ x').
rattle_step_specs(mul, 'ℤ, ◌*ℤ◌',
'-- Every running product from the seed, the seed included, fits in an i64.
-- Checking only the final product would miss a seed of 2^62 with [2, 0].
', x, 'total *ℤ x').
