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

target_info(info{
    name: "Rattle",
    family: native,
    file_extension: ".rs",
    runtime: rattle,
    features: [types, rust_dialect],
    recursion_patterns: [tail_recursion, linear_recursion],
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
%    rattle_form(plain | dialect)  plain (default): idiomatic Rattle, .rt, with a
%                                  contract; dialect: Rust dialect, .rs, with main
%    For the dialect form of an accumulator fold (test_sum/3's shape, or the
%    Acc + 1, Acc - H and Acc * H steps, which have only the dialect form so far):
%    input(fixed | args)           fixed (default): main folds items(List) from seed(Int);
%                                  args: main reads the list from its first argument
%                                  (rattle_driver_main/4) and folds it from seed(Int)
%    seed(Int), items(List)        the values main uses (items only with input(fixed));
%                                  seed must be an i64, and with input(fixed) every
%                                  running value from it must be one too
%    For the dialect form of factorial/2's shape (linear recursion on a number,
%    which has only the dialect form so far):
%    input(fixed | args)           fixed (default): main prints the value for n(Int);
%                                  args: main reads n from its first argument and
%                                  refuses one outside 0..20 (rattle_driver_main/4)
%    n(Int)                        the n main uses with input(fixed), default 0;
%                                  it must be in 0..20, as 20! is the last
%                                  factorial that fits in an i64
compile_predicate(hello/0, _Options, Code) :-
    !,
    hello_world(Code).
compile_predicate(Pred/Arity, Options, Code) :-
    (   rattle_compile_pattern(Pred/Arity, Options, _Pattern, Code0)
    ->  Code = Code0
    ;   rattle_refuse(Pred/Arity)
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
%   add      Acc + H  (or H + Acc)   test_sum/3; both forms
%   add_one  Acc + 1                 count_items/3 (H unused); .rs form only
%                                    (SWI stores 1 + Acc as Acc + 1, so that is it too)
%   sub      Acc - H                 .rs form only
%   mul      Acc * H                 .rs form only
% StepOp alone (arithmetic(_)) is not enough: H + H, H - Acc, Acc + 2 or a base
% case that drops the accumulator would also match it, so the clauses themselves
% are checked. The plain (.rt) form of add_one, sub and mul waits until the
% counter-example search can test their contracts (stage 2 plan, S2.1), so the
% hook declines them there. Any other shape fails, and compile_predicate/3
% reports it unsupported.
tail_recursion:compile_tail_pattern(rattle, PredStr, 3, Base, Rec, AccPos, _StepOp, _Exit, Code) :-
    rattle_accumulator_shape(Base, Rec, AccPos, Step),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    rattle_step_form(Step, Form),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_fold_code(Form, Step, Name, PredStr, Opts, Code).

%% rattle_step_form(?Step, ?Form): the forms each step is emitted in.
rattle_step_form(add, plain).
rattle_step_form(add, dialect).
rattle_step_form(add_one, dialect).
rattle_step_form(sub, dialect).
rattle_step_form(mul, dialect).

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
% The requires bounds every running total, seed included, to i64, so no
% intermediate `acc += item` can overflow; specs.PrefixSumsFit is defined in the
% crate's specs/Lib.antt, which rattle_specs/2 emits. Only the add step has it.
rattle_fold_code(plain, add, Name, PredStr, _Opts, Code) :-
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Tail Recursion (plain Rattle)
// Predicate: ~w/3
// EXPERIMENTAL: not yet checked by a Rattle build.

ghost { from std.List use foldl };

#[partial]
pub fn ~w(items: &[i64], seed: i64) -> i64
    requires { specs.PrefixSumsFit seed items.now }
    ensures { result ≡ foldl (λ total x. total +ℤ x) seed items.now }
{
    let mut acc: i64 = seed;
    for &item in items {
        acc += item;
    }
    acc
}
', [PredStr, Name]).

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
% (N + F1, N * N1), an extra goal or clause. Only the dialect (.rs) form exists:
% the plain form (a contract result ≡ FactorialSpec n) waits until the
% counter-example search can read `for i in 1..=n` and spec equations over
% integers (stage 2 plan, rule 3 and S2.2), so the hook declines it.
linear_recursion:compile_linear_pattern(rattle, PredStr, 2, Base, Rec, _Memo, _Strategy, Code) :-
    rattle_factorial_shape(Base, Rec),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(dialect), Opts, plain),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_factorial_code(Name, PredStr, Opts, Code).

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

% Rust dialect: the loop with no contract, plus a main. The loop overflows for
% n > 20 and gives 1 for negative n, where the Prolog fails, so main never calls
% it outside 0..20: input(fixed) refuses such an n when it is generated, and
% input(args) is the stage 2 driver with the domain 0..20 (rule 7).
rattle_factorial_code(Name, PredStr, Opts, Code) :-
    option(input(Input), Opts, fixed),
    rattle_factorial_max(Max),
    rattle_factorial_main(Input, Name, Max, Opts, Main),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Linear Recursion (Rust dialect)
// Predicate: ~w/2

fn ~w(n: i64) -> i64 {
    let mut acc: i64 = 1;
    for i in 1..=n {
        acc *= i;
    }
    acc
}

~s', [PredStr, Name, Main]).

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
rattle_driver_parse(Input, _, _) :-
    throw(error(domain_error(rattle_driver_input, Input), context(rattle_target:rattle_driver_main/4, _))).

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
%  tail recursion hook (the add-accumulator shape), under any name; refused like
%  compile_predicate/3 otherwise. PrefixSumsFit keeps its name until a second
%  predicate shares the crate (stage 2 plan, rule 8).
rattle_specs(PI, Text) :-
    (   PI = Pred/3,
        rattle_compile_pattern(PI, [rattle_form(plain)], tail_recursion, _)
    ->  true
    ;   rattle_refuse(PI)
    ),
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w/3
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Rattle.core.specs.Numbers.Int use Fits
from RattleIntegers.Integer use ℤ, ◌+ℤ◌
from std.List use List, [], ◌∷◌

-- Every running total from the seed, the seed included, fits in an i64.
-- Checking only the final sum would miss a seed of i64::MAX with [1, -1].
pub PrefixSumsFit : ℤ → List ℤ → Type 0
PrefixSumsFit total [] = Fits 64 total
PrefixSumsFit total (x ∷ rest) = Fits 64 total × PrefixSumsFit (total +ℤ x) rest
", [Pred]).
