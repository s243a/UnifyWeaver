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
:- use_module(library(assoc)).
:- use_module(library(pairs)).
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
%    For the dialect form of an accumulator fold (test_sum/3's shape, or any
%    step of + - * over the accumulator, the item and integer literals):
%    input(fixed | args)           fixed (default): main folds items(List) from seed(Int);
%                                  args: main reads the list from its first argument
%                                  (rattle_driver_main/4) and folds it from seed(Int)
%    seed(Int), items(List)        the values main uses (items only with input(fixed));
%                                  seed must be an i64, and with input(fixed) every
%                                  value the fold evaluates from it must be one too
%    For the dialect form of factorial/2's shape (linear recursion on a number;
%    its plain form takes no options):
%    input(fixed | args)           fixed (default): main prints the value for n(Int);
%                                  args: main reads n from its first argument and
%                                  refuses one outside 0..20 (rattle_driver_main/4)
%    n(Int)                        the n main uses with input(fixed), default 0;
%                                  it must be in 0..20, as 20! is the last
%                                  factorial that fits in an i64
%    For the dialect form of a right fold over a list (list_length/2's shape,
%    or any step of + - * over the item, R1 and integer literals):
%    input(fixed | args)           fixed (default): main prints the value for items(List);
%                                  args: main reads the list from its first argument
%                                  and refuses one whose running values from the
%                                  base, right to left, leave i64 (rattle_driver_main/4)
%    items(List)                   the list main uses with input(fixed), default [];
%                                  every running value from the base must be an i64
%    For the dialect form of two calls on earlier numbers, F1 op F2 with op one
%    of + - * (Fibonacci's shape and G2's; the plain form takes no options):
%    input(fixed | args)           fixed (default): main prints the value for n(Int);
%                                  args: main reads n from its first argument and
%                                  refuses one outside the domain (rattle_driver_main/4)
%    n(Int)                        the n main uses with input(fixed), default the
%                                  first base case's number (0 for Fibonacci); it
%                                  must be in the domain, from that number to the
%                                  last whose value and those before it fit in an
%                                  i64 (0..92 for Fibonacci)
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

% The accumulator shape over a list, exact but for the step:
%   p([], Acc, Acc).
%   p([H|T], Acc, S) :- Acc1 is Step, p(T, Acc1, S).
% with Step any expression of one or more +, - and * over Acc, H and integer
% literals (G1; rattle_step/5 says how it is read). Four steps keep the names
% S2.1 gave them:
%   add      Acc + H  (or H + Acc)   test_sum/3
%   add_one  Acc + 1                 count_items/3 (H unused)
%                                    (SWI stores 1 + Acc as Acc + 1, so that is it too)
%   sub      Acc - H
%   mul      Acc * H
% and every other one is expr(E), with the clause's own operation tree. Each is
% emitted in both forms. StepOp alone (arithmetic(_)) is not enough: a base case
% that drops the accumulator, or a step that isn't passed on, would match it, so
% the clauses themselves are checked. Any other shape fails, and
% compile_predicate/3 reports it unsupported. The hook leaves the step in the
% global rattle_hook_step, for rattle_specs/2.
tail_recursion:compile_tail_pattern(rattle, PredStr, 3, Base, Rec, AccPos, _StepOp, _Exit, Code) :-
    rattle_accumulator_shape(Base, Rec, AccPos, Step),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    memberchk(Form, [plain, dialect]),
    rattle_check_step(Step, compile_predicate/3),
    b_setval(rattle_hook_step, Step),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_fold_code(Form, Step, Name, PredStr, Opts, Code).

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
    rattle_step(left, Expr, Acc, H, Step),
    strip_module_goal(Call0, Call),
    Call =.. [Name, T2, A2, S2],
    T2 == T, A2 == Acc1, S2 == S.

strip_module_goal(Goal, Plain) :-
    (   nonvar(Goal), Goal = _:G -> strip_module_goal(G, Plain) ; Plain = Goal ).

rattle_distinct_vars(Vars) :-
    \+ ( select(V, Vars, Rest), member(W, Rest), V == W ).

%% ============================================
%% FOLD STEPS (S2.1, S2.3 and G1)
%% ============================================

% A step is an expression over roles: acc (the accumulator: Acc of a left
% fold, R1 of a right one), item (H), int(I) and op(Op, L, R) with Op one of
% add, sub and mul. The tree is the clause's own, never rearranged, so the
% emitted code does the same operations in the same order, and the contract
% bounds each of them. Everything below (the loop, the contract's lambda, the
% prefix-fits definition and its name, the driver's checks) is built from it.

%% rattle_step(+Dir, +Expr, +Acc, +H, -Step)
%  Step for the Prolog expression Expr: a named step (rattle_named_step/3) or
%  expr(E). Fails for anything else: another operator or function, a float, a
%  variable that is neither Acc nor H, or no operation at all (Acc1 is H).
%  A named step's other spelling is read as the named one: H + Acc as Acc + H
%  in a left fold, R1 + H as H + R1 in a right one, and 1 + R1 as R1 + 1. The
%  operands swap, but the one operation gives the same value and overflows on
%  the same inputs.
%  SWI stores V - K, V a variable and K an integer, as V + -K, so a step that
%  is exactly V + -K is read as V - K (the same value and the same overflow),
%  unless K is outside i64 (V + -2^63), which stays as stored.
rattle_step(Dir, Expr, Acc, H, Step) :-
    rattle_role_expr(Expr, Acc, H, E0),
    E0 = op(_, _, _),
    (   E0 = op(add, V, int(NegK)), memberchk(V, [acc, item]), NegK < 0,
        K is -NegK, rattle_in_i64(K)
    ->  E = op(sub, V, int(K))
    ;   E = E0
    ),
    (   ( Dir == left, E == op(add, item, acc) ; Dir == right, E == op(add, acc, item) )
    ->  Step = add
    ;   Dir == right, E == op(add, int(1), acc)
    ->  Step = add_one
    ;   rattle_named_step(Dir, Named, E)
    ->  Step = Named
    ;   Step = expr(E)
    ).

rattle_role_expr(Expr, Acc, H, E) :-
    (   var(Expr)
    ->  ( Expr == Acc -> E = acc ; Expr == H, E = item )
    ;   integer(Expr)
    ->  E = int(Expr)
    ;   ( Expr = (L + R), Op = add ; Expr = (L - R), Op = sub ; Expr = (L * R), Op = mul )
    ->  rattle_role_expr(L, Acc, H, EL),
        rattle_role_expr(R, Acc, H, ER),
        E = op(Op, EL, ER)
    ).

%% rattle_named_step(?Dir, ?Step, ?Expr): S2.1's and S2.3's steps, with the
%  accumulator on the left in a left fold and the item on the left in a right.
rattle_named_step(left,  add,     op(add, acc, item)).
rattle_named_step(left,  add_one, op(add, acc, int(1))).
rattle_named_step(left,  sub,     op(sub, acc, item)).
rattle_named_step(left,  mul,     op(mul, acc, item)).
rattle_named_step(right, add,     op(add, item, acc)).
rattle_named_step(right, add_one, op(add, acc, int(1))).
rattle_named_step(right, sub,     op(sub, item, acc)).
rattle_named_step(right, mul,     op(mul, item, acc)).

%% rattle_step_tree(+Dir, +Step, -Expr): fails for a term that is no step.
rattle_step_tree(Dir, Step, E) :-
    nonvar(Step),
    (   Step = expr(E0)
    ->  ground(E0), rattle_is_step_expr(E0), E = E0
    ;   rattle_named_step(Dir, Step, E)
    ).

rattle_is_step_expr(op(Op, L, R)) :-
    memberchk(Op, [add, sub, mul]), rattle_is_operand(L), rattle_is_operand(R).

rattle_is_operand(acc) :- !.
rattle_is_operand(item) :- !.
rattle_is_operand(int(I)) :- !, integer(I).
rattle_is_operand(E) :- rattle_is_step_expr(E).

%% rattle_check_step(+Step, +PI): PI is named in the errors.
%  A literal is emitted as an i64 literal, so one outside i64 is refused with
%  domain_error(rattle_step_literal, I); and a part with literals only is the
%  same on every item, so one that leaves i64 is refused when the code is
%  generated, with domain_error(rattle_step_constant, E), where rustc would
%  refuse the code.
rattle_check_step(Step, PI) :-
    (   Step = expr(E)
    ->  forall(rattle_step_part(E, int(I)), rattle_check_i64(I, rattle_step_literal, PI)),
        forall(( rattle_step_part(E, P), P = op(_, _, _), \+ rattle_step_reads(P, acc), \+ rattle_step_reads(P, item) ),
               (   rattle_eval_step(P, 0, 0, _)
               ->  true
               ;   throw(error(domain_error(rattle_step_constant, P),
                               context(rattle_target:PI,
                                       'a constant part of the step leaves the i64 range')))
               ))
    ;   true
    ).

rattle_step_part(E, E).
rattle_step_part(op(_, L, R), P) :- ( rattle_step_part(L, P) ; rattle_step_part(R, P) ).

rattle_step_reads(E, Role) :- once(( rattle_step_part(E, P), P == Role )).

%% rattle_step_intermediates(+Expr, -Es)
%  The operations under Expr's outermost one, in the order they are evaluated:
%  the left operand's, the right operand's, then the operation itself. An
%  operation that occurs twice is listed twice, as it is evaluated twice.
rattle_step_intermediates(op(_, L, R), Es) :-
    rattle_step_operations(L, Es1), rattle_step_operations(R, Es2), append(Es1, Es2, Es).

rattle_step_operations(E, Es) :-
    (   E = op(_, _, _)
    ->  rattle_step_intermediates(E, Es0), append(Es0, [E], Es)
    ;   Es = []
    ).

%% rattle_eval_step(+Expr, +Acc, +Item, -Value)
%  Fails when any operation's value, not only the last, leaves i64.
rattle_eval_step(acc, A, _, A).
rattle_eval_step(item, _, X, X).
rattle_eval_step(int(I), _, _, I).
rattle_eval_step(op(Op, L, R), A, X, V) :-
    rattle_eval_step(L, A, X, VL),
    rattle_eval_step(R, A, X, VR),
    (   Op == add -> V is VL + VR ; Op == sub -> V is VL - VR ; Op == mul, V is VL * VR ),
    rattle_in_i64(V).

%% rattle_step_text(+Lang, +Expr, +AccText, +ItemText, -Text)
%  Expr in Rust (rust) or over ℤ in AnTT (z), with only the parentheses its
%  tree needs: *, then + and -, all left associative, in both (*ℤ is infixl
%  70, +ℤ and -ℤ infixl 65). A literal n is pos n over ℤ, and -n is
%  pos 0 -ℤ pos n, as the .rt prelude has no negative ℤ literal; in Rust it is
%  -n. AccText and ItemText must be names or applications, which bind tighter
%  than every operator.
rattle_step_text(Lang, Expr, AccText, ItemText, Text) :-
    rattle_step_text_(Expr, t(Lang, AccText, ItemText), _, Text).

rattle_step_text_(acc, t(_, A, _), 3, A).
rattle_step_text_(item, t(_, _, X), 3, X).
rattle_step_text_(int(I), t(Lang, _, _), Prec, Text) :-
    (   Lang == rust -> Prec = 3, format(string(Text), "~d", [I])
    ;   I >= 0 -> Prec = 3, format(string(Text), "pos ~d", [I])
    ;   Prec = 1, K is -I, format(string(Text), "pos 0 -ℤ pos ~d", [K])
    ).
rattle_step_text_(op(Op, L, R), T, Prec, Text) :-
    T = t(Lang, _, _),
    rattle_op_text(Op, Lang, Prec, OpText),
    rattle_step_text_(L, T, PL, TL), rattle_step_text_(R, T, PR, TR),
    ( PL < Prec -> format(string(SL), "(~s)", [TL]) ; SL = TL ),
    ( PR =< Prec -> format(string(SR), "(~s)", [TR]) ; SR = TR ),
    format(string(Text), "~s ~s ~s", [SL, OpText, SR]).

rattle_op_text(add, rust, 1, "+").
rattle_op_text(sub, rust, 1, "-").
rattle_op_text(mul, rust, 2, "*").
rattle_op_text(add, z, 1, "+ℤ").
rattle_op_text(sub, z, 1, "-ℤ").
rattle_op_text(mul, z, 2, "*ℤ").

%% rattle_step_loop(+Dir, +Step, -Loop): the function's loop over items, from
%  the last to the first for a right fold. A step Acc op E whose E doesn't
%  read the accumulator is written `acc op= E`, the same operations in the
%  same order.
rattle_step_loop(Dir, Step, Loop) :-
    rattle_step_tree(Dir, Step, E),
    ( rattle_step_reads(E, item) -> Pattern = "&item" ; Pattern = "_" ),
    ( Dir == left -> Items = "items" ; Items = "items.iter().rev()" ),
    (   E = op(Op, acc, R), \+ rattle_step_reads(R, acc)
    ->  rattle_op_text(Op, rust, _, OpText),
        rattle_step_text(rust, R, "acc", "item", RText),
        format(string(Assign), "acc ~s= ~s", [OpText, RText])
    ;   rattle_step_text(rust, E, "acc", "item", EText),
        format(string(Assign), "acc = ~s", [EText])
    ),
    format(string(Loop), "    for ~s in ~s {\n        ~s;\n    }\n", [Pattern, Items, Assign]).

%% rattle_step_contract(+Dir, +Step, -Def, -Lambda): the prefix-fits
%  definition the requires names, and the ℤ step the ensures folds with
%  (foldl binds the accumulator first, foldr the item; a binder the step
%  doesn't read is `_`).
rattle_step_contract(Dir, Step, Def, Lambda) :-
    rattle_step_def(Dir, Step, Def),
    rattle_step_tree(Dir, Step, E),
    ( Dir == left -> Item = "x" ; Item = "item" ),
    ( rattle_step_reads(E, item) -> ItemB = Item ; ItemB = "_" ),
    ( rattle_step_reads(E, acc) -> AccB = "total" ; AccB = "_" ),
    rattle_step_text(z, E, "total", Item, Body),
    (   Dir == left
    ->  format(string(Lambda), "λ ~s ~s. ~s", [AccB, ItemB, Body])
    ;   format(string(Lambda), "λ ~s ~s. ~s", [ItemB, AccB, Body])
    ).

%% rattle_step_def(+Dir, +Step, -Def)
%  The definition is named after the step alone, so two predicates with one
%  step can share it, and two steps never do (stage 2 plan, rule 8). A named
%  step keeps its name. Any other gets PrefixFits or RightFits and its tree
%  in prefix order, each node one capitalised word: Add, Sub, Mul, Acc, Item,
%  Lit2 (the literal 2), Neg3 (the literal -3). Every word has a fixed number
%  of operands, so the name gives back the tree: Acc * 10 + H is
%  PrefixFitsAddMulAccLit10Item.
rattle_step_def(left, add,     'PrefixSumsFit') :- !.
rattle_step_def(left, add_one, 'PrefixCountsFit') :- !.
rattle_step_def(left, sub,     'PrefixDifferencesFit') :- !.
rattle_step_def(left, mul,     'PrefixProductsFit') :- !.
rattle_step_def(right, add_one, 'RightCountsFit') :- !.
rattle_step_def(right, add,     'RightSumsFit') :- !.
rattle_step_def(right, sub,     'RightDifferencesFit') :- !.
rattle_step_def(right, mul,     'RightProductsFit') :- !.
rattle_step_def(Dir, expr(E), Def) :-
    ( Dir == left -> Words = ['PrefixFits'|Ws] ; Words = ['RightFits'|Ws] ),
    phrase(rattle_step_words(E), Ws),
    atomic_list_concat(Words, Def).

rattle_step_words(acc) --> ['Acc'].
rattle_step_words(item) --> ['Item'].
rattle_step_words(int(I)) -->
    (   { I >= 0 } -> ['Lit', I] ; { K is -I }, ['Neg', K] ).
rattle_step_words(op(Op, L, R)) -->
    { memberchk(Op-W, [add-'Add', sub-'Sub', mul-'Mul']) },
    [W], rattle_step_words(L), rattle_step_words(R).

%% rattle_step_checks(+Dir, +Step, +Start, -Checks)
%  The driver's loop over driver_input: the step with a checked operation for
%  each of the code's, in the code's order, on driver_total from Start. An
%  intermediate value gets its own let; any that is outside i64 exits 2.
rattle_step_checks(Dir, Step, Start, Checks) :-
    rattle_step_tree(Dir, Step, E),
    (   Dir == left
    ->  Items = "&driver_input",
        format(string(What), "from the seed ~d leaves", [Start])
    ;   Items = "driver_input.iter().rev()",
        format(string(What), "of the right fold from the base ~d leaves", [Start])
    ),
    ( rattle_step_reads(E, item) -> Pattern = "&value" ; Pattern = "_" ),
    rattle_step_lets(E, What, 1, _, _, Final, LetTexts),
    atomics_to_string(LetTexts, Lets),
    (   rattle_step_reads(E, acc)
    ->  format(string(Init), "        let mut driver_total: i64 = ~d;\n", [Start]),
        Open = "driver_total = match", Some = "Some(total) => total,", Close = "};"
    ;   Init = "", Open = "match", Some = "Some(_) => {}", Close = "}"
    ),
    format(string(Checks),
'    {
~s        for ~s in ~s {
~s            ~s ~s {
                ~s
                None => {
                    eprintln!("a running value ~s the i64 range");
                    std::process::exit(2);
                }
            ~s
        }
    }
', [Init, Pattern, Items, Lets, Open, Final, Some, What, Close]).

% rattle_step_lets(+Expr, +What, +N0, -N, -Operand, -Checked, -Lets): Lets
% are the lets for the operations under Expr, step_N0 to step_(N-1); Checked
% is Expr's own checked operation (none for a leaf), and Operand the text that
% names a leaf's value.
rattle_step_lets(op(Op, L, R), What, N0, N, none, Checked, Lets) :-
    !,
    rattle_step_operand(L, What, N0, N1, TL, LetsL),
    rattle_step_operand(R, What, N1, N, TR, LetsR),
    memberchk(Op-Method, [add-checked_add, sub-checked_sub, mul-checked_mul]),
    ( L = int(I), I < 0 -> format(string(Recv), "(~s_i64)", [TL])
    ; L = int(_) -> format(string(Recv), "~s_i64", [TL])
    ; Recv = TL
    ),
    format(string(Checked), "~s.~w(~s)", [Recv, Method, TR]),
    append(LetsL, LetsR, Lets).
rattle_step_lets(acc, _, N, N, "driver_total", none, []).
rattle_step_lets(item, _, N, N, "value", none, []).
rattle_step_lets(int(I), _, N, N, Text, none, []) :- format(string(Text), "~d", [I]).

rattle_step_operand(E, What, N0, N, Operand, Lets) :-
    rattle_step_lets(E, What, N0, N1, Operand0, Checked, Lets0),
    (   Checked == none
    ->  Operand = Operand0, N = N1, Lets = Lets0
    ;   format(string(Operand), "step_~d", [N1]),
        N is N1 + 1,
        format(string(Let),
'            let ~s: i64 = match ~s {
                Some(step) => step,
                None => {
                    eprintln!("an intermediate value of a step ~s the i64 range");
                    std::process::exit(2);
                }
            };
', [Operand, Checked, What]),
        append(Lets0, [Let], Lets)
    ).

% Plain Rattle: library function only. No main: a main that prints cannot carry
% an ensures, and println! confinement in plain Rattle is not yet explored.
% EXPERIMENTAL until a pinned Rattle build checks it (see docs/RATTLE_TARGET.md).
% The requires bounds every value the loop evaluates to i64: each running
% value, seed included, and each intermediate value of a step with more than
% one operation, so no operation can overflow; its definition
% (specs.PrefixSumsFit for add) is in the crate's specs/Lib.antt, which
% rattle_specs/2 emits. The ensures is a foldl over ℤ with the step; pos, +ℤ, -ℤ and *ℤ are in the prelude of every
% clause (Rattle logic/generated/src/Prelude.antt), foldl is imported.
rattle_fold_code(plain, Step, Name, PredStr, _Opts, Code) :-
    rattle_step_contract(left, Step, Def, Lambda),
    rattle_step_loop(left, Step, Loop),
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
% a list on which any value the fold evaluates leaves i64 before the call.
rattle_fold_code(dialect, Step, Name, PredStr, Opts, Code) :-
    option(seed(Seed), Opts, 0),
    rattle_check_i64(Seed, rattle_seed, compile_predicate/3),
    option(input(Input), Opts, fixed),
    rattle_fold_main(Input, Step, Name, Seed, Opts, Main),
    rattle_step_loop(left, Step, Loop),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Tail Recursion (Rust dialect)
// Predicate: ~w/3

fn ~w(items: &[i64], seed: i64) -> i64 {
    let mut acc: i64 = seed;
~s    acc
}

~s', [PredStr, Name, Loop, Main]).

% A fixed main on which a value the fold evaluates from the seed leaves i64 is
% refused here, as the driver refuses such a list at run time.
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
    (   rattle_running_values_fit(left, Step, Seed, Items)
    ->  true
    ;   throw(error(domain_error(rattle_i64_running_values, Seed-Items),
                    context(rattle_target:compile_predicate/3,
                            'a value the fold evaluates from the seed leaves the i64 range')))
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

%% rattle_running_values_fit(+Dir, +Step, +Start, +Items)
%  Every value the fold evaluates from Start is in i64: Start, each running
%  value, and each intermediate value of a step. A right fold goes from the
%  last item to the first: Base, Step(Xn, Base), Step(Xn-1, Step(Xn, Base)), ...
rattle_running_values_fit(Dir, Step, Start, Items) :-
    rattle_in_i64(Start),
    rattle_step_tree(Dir, Step, E),
    ( Dir == left -> Walk = Items ; reverse(Items, Walk) ),
    foldl(rattle_fit_step(E), Walk, Start, _).

rattle_fit_step(E, Item, Acc0, Acc) :- rattle_eval_step(E, Acc0, Item, Acc), !.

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

% The list fold shape, exact but for the step:
%   p([], B).                                   B an integer literal
%   p([H|T], R) :- p(T, R1), R is Step.
% with Step any expression of one or more +, - and * over H, R1 and integer
% literals (G1; rattle_step/5). Four steps keep the names S2.3 gave them:
%   add_one  R1 + 1  (or 1 + R1)   list_length/2 (H unused)
%   add      H + R1  (or R1 + H)
%   sub      H - R1
%   mul      H * R1
% The Prolog combines after the call, so the result is a right fold: the last
% item is combined with B first. The loop walks the list from right to left
% (items.iter().rev()) and applies the step with its operands where the clause
% has them, so every value it evaluates matches the Prolog. A left-to-right loop
% would be wrong even for +: [i64::MAX, 1, -1] overflows left to right but not
% as a right fold. Refused: another base (a variable, a float, a second base
% clause), an extra goal, the combine before the call, and a call qualified with
% a module other than user.
% Both forms exist: the dialect (.rs) form with a driver main, and the plain
% (.rt) form, a library function whose contract (requires every value the right
% fold evaluates fits, ensures result ≡ foldr Step B items.now) the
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
    rattle_check_step(Step, compile_predicate/3),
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
    rattle_step(right, Expr, R1, H, Step).

% rattle_user_goal(+Goal, -Plain): Goal unqualified or qualified with user only,
% so that a same-named other:p(T, R1) is not taken for the self-call, nor a
% body qualified as a whole, other:(p(T, R1), R is H + R1) (dot's reviews of
% #4552).
rattle_user_goal(Goal, Plain) :-
    (   nonvar(Goal), Goal = M:G
    ->  M == user, rattle_user_goal(G, Plain)
    ;   Plain = Goal
    ).

% Plain Rattle: the library function only, no main (as for the other plain
% forms). The requires bounds every value the right fold evaluates, the base
% included, to i64 (rule 6), so no operation of the loop can overflow; its
% definition is in the crate's specs/Lib.antt (rattle_specs/2). The ensures is
% a foldr over ℤ with the step; pos, +ℤ, -ℤ
% and *ℤ are in the prelude, foldr is imported. EXPERIMENTAL until a pinned
% Rattle build checks it (see docs/RATTLE_TARGET.md).
rattle_list_fold_code(plain, Step, Name, PredStr, BaseValue, _Opts, Code) :-
    !,
    rattle_step_contract(right, Step, Def, Lambda),
    rattle_step_loop(right, Step, Loop),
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
    rattle_step_loop(right, Step, Loop),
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
    (   rattle_running_values_fit(right, Step, BaseValue, Items)
    ->  true
    ;   throw(error(domain_error(rattle_i64_running_values, BaseValue-Items),
                    context(rattle_target:compile_predicate/3,
                            'a value the right fold evaluates from the base leaves the i64 range')))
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

%% ============================================
%% TWO CALLS: FIBONACCI AND F1 op F2 (multifile dispatch, S2.4 and stage 5 G2)
%% ============================================

:- multifile multicall_linear_recursion:compile_multicall_pattern/6.

% Two calls on earlier numbers, combined with one operation, exact, under any
% name (Fibonacci in S2.4, the rest in stage 5's G2):
%   p(L, B0). ... p(L+K-1, B(K-1)).
%   p(N, F) :- N > L+K-1, N1 is N - A, N2 is N - B, p(N1, F1), p(N2, F2), F is F1 op F2.
% with op one of +, - and *. The base cases and the decrements come from the
% clauses: K is the larger of A and B, and there are exactly K base clauses, on
% consecutive numbers up to the guard's, so every call lands on a base case or
% on an earlier step; L is 0 or more and L+K-1 at most 7, as the specs write
% each base case as its own pattern on ℕ. The combine keeps its operand order,
% F1 op F2 or F2 op F1. The two steps and the two calls may each come in either
% order: a call's decrement is that of the step whose variable it takes, and
% since the calls only succeed once with one value, their order doesn't change
% the answer. N + -A, which is how SWI stores N - A, is the same step.
% The multi-call linear recursion detector comes before the tree recursion
% detector in rattle_pattern_order/1 and passes the clauses, so the hook checks
% them; the tree hook gets only a pattern name, so the Rattle target registers
% none there. Emitted as a loop, not a memo.
%   Fibonacci's own values (base cases p(0, 0) and p(1, 1), decrements 1 and 2,
% a sum) keep S2.4's two running values: after k steps curr is Fib k and prev is
% Fib (k - 1), from (prev, curr) = (1, 0), so the loop's values are Fib 1, ...,
% Fib n. That start needs a value before p(0) that gives p(1), which other
% operations may not have, so the rest use the window loop below: the last K
% values, from the base cases themselves, and a loop from L+K. Both stop as
% soon as they have the value for n and never compute the next.
%   Refused: a missing or an extra base clause, a gap between base cases, a
% base value that isn't an integer, another guard (N > 0 above two base cases,
% N >= 2, none), a decrement below 1 or past the base cases (N - 3 with two of
% them), one step variable for both calls, another combine (F1 + F1,
% F1 + F2 + 1, F1 // F2), an extra goal or clause, and a sequence whose values
% neither leave i64 nor repeat within rattle_two_call_cap/1 steps, as no bound
% on n is known for it.
%   Both forms exist: the dialect (.rs) form with a driver main, and the plain
% (.rt) form, a library function whose contract (requires the domain, ensures
% result ≡ the specs' recurrence at n) the counter-example search reads and the
% rewrite check's T4 (R3, Fibonacci) or T7 (R6, the window loop) matches (stage 2
% plan, rules 3 and 5). The hook leaves the shape in the global
% rattle_hook_shape, for rattle_specs/2.
multicall_linear_recursion:compile_multicall_pattern(rattle, PredStr, Base, Rec, _Memo, Code) :-
    rattle_two_call_shape(Base, Rec, Shape),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    memberchk(Form, [plain, dialect]),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    (   rattle_fib_values(Shape)
    ->  b_setval(rattle_hook_shape, fib),
        rattle_fib_code(Form, Name, PredStr, Opts, Code)
    ;   Shape = two_call(_, Bs, _, _, _),
        forall(member(B, Bs), rattle_check_i64(B, rattle_base, compile_predicate/3)),
        rattle_two_call_domain(Shape, Domain),
        b_setval(rattle_hook_shape, Shape),
        rattle_two_call_code(Form, Name, PredStr, Shape, Domain, Opts, Code)
    ).

%% rattle_two_call_shape(+BaseClauses, +RecClauses, -Shape)
%  Shape = two_call(L, Bs, Op, A, B): the first base case's number, the base
%  values from it on, and the combine, with A and B the decrements behind its
%  left and right operands. True only for exactly the clauses above, all
%  variables distinct.
rattle_two_call_shape(BaseClauses, [clause(RecHead, Body)], two_call(L, Bs, Op, A, B)) :-
    RecHead =.. [Name, N, F],
    var(N), var(F),
    findall(X-Y, ( member(clause(BH, true), BaseClauses), BH =.. [Name, X, Y],
                   integer(X), integer(Y) ), Pairs0),
    length(BaseClauses, K), length(Pairs0, K), K >= 1,
    msort(Pairs0, Pairs),
    pairs_keys_values(Pairs, Xs, Bs),
    Xs = [L|_], Last is L + K - 1,
    L >= 0, rattle_two_call_last_base(MaxLast), Last =< MaxLast,
    numlist(L, Last, Xs),
    rattle_distinct_vars([N, F]),
    rattle_user_goal(Body, Body1),
    nonvar(Body1), Body1 = (Guard, R1),
    nonvar(R1), R1 = (Step1, R2),
    nonvar(R2), R2 = (Step2, R3),
    nonvar(R3), R3 = (Call1G, R4),
    nonvar(R4), R4 = (Call2G, Combine),
    nonvar(Guard), Guard = (G1 > G2), G1 == N, G2 == Last,
    nonvar(Step1), Step1 = (N1 is E1), var(N1), rattle_minus_k(E1, N, D1),
    nonvar(Step2), Step2 = (N2 is E2), var(N2), rattle_minus_k(E2, N, D2),
    K =:= max(D1, D2),
    rattle_user_goal(Call1G, Call1), nonvar(Call1), Call1 =.. [Name, C1, F1],
    rattle_user_goal(Call2G, Call2), nonvar(Call2), Call2 =.. [Name, C2, F2],
    var(F1), var(F2),
    rattle_distinct_vars([N, F, N1, N2, F1, F2]),
    (   C1 == N1, C2 == N2 -> A1 = D1, A2 = D2
    ;   C1 == N2, C2 == N1 -> A1 = D2, A2 = D1
    ),
    nonvar(Combine), Combine = (R is E), R == F,
    nonvar(E), E =.. [OpSym, P, Q],
    memberchk(OpSym-Op, [(+)-add, (-)-sub, (*)-mul]),
    (   P == F1, Q == F2 -> A = A1, B = A2
    ;   P == F2, Q == F1 -> A = A2, B = A1
    ).

% N - K, or N + -K, which is how SWI stores it, with K at least 1.
rattle_minus_k(Expr, N, K) :-
    nonvar(Expr),
    (   Expr = (A - K0) -> true
    ;   Expr = (A + NegK), integer(NegK), K0 is -NegK
    ),
    A == N, integer(K0), K0 >= 1, K = K0.

% The largest number a base case may have: the specs' last pattern then has
% eight sucs.
rattle_two_call_last_base(7).

% Fibonacci's own values, whichever order the sum is in.
rattle_fib_values(two_call(0, [0, 1], add, A, B)) :- msort([A, B], [1, 2]).

%% rattle_two_call_domain(+Shape, -Domain)
%  The largest n for which every value the window loop evaluates, those for
%  L+K, ..., n, fits in an i64, as max(N); or unbounded, when the last K values
%  come again before any leaves i64, since the loop then only repeats values
%  that fit (F1 - F2 from 0 and 1 has period 6). Fails when neither happens
%  within rattle_two_call_cap/1 steps. The state that must come again is all K
%  values in order, not one of them. A value the clauses don't need still
%  counts: with decrements 2 and 4 the Prolog's answer for an even n uses even
%  numbers only, but the loop computes the odd ones too.
rattle_two_call_domain(two_call(L, Bs, Op, A, B), Domain) :-
    length(Bs, K),
    M is L + K,
    rattle_two_call_cap(Cap),
    list_to_assoc([Bs-true], Seen),
    rattle_two_call_walk(Cap, M, Bs, op(Op, A, B), Seen, Domain).

% As many steps as the rewrite check's T7 walks.
rattle_two_call_cap(1000).

rattle_two_call_walk(Fuel, M, Win, Step, Seen, Domain) :-
    Fuel > 0,
    rattle_two_call_next(Step, Win, V, Win1),
    (   \+ rattle_in_i64(V) -> Max is M - 1, Domain = max(Max)
    ;   get_assoc(Win1, Seen, _) -> Domain = unbounded
    ;   put_assoc(Win1, Seen, true, Seen1),
        Fuel1 is Fuel - 1, M1 is M + 1,
        rattle_two_call_walk(Fuel1, M1, Win1, Step, Seen1, Domain)
    ).

% Win is the last K values, oldest first.
rattle_two_call_next(op(Op, A, B), Win, V, Win1) :-
    length(Win, K),
    IA is K - A, IB is K - B,
    nth0(IA, Win, X), nth0(IB, Win, Y),
    ( Op == add -> V is X + Y ; Op == sub -> V is X - Y ; V is X * Y ),
    Win = [_|Rest], append(Rest, [V], Win1).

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

%% rattle_two_call_code(+Form, +Name, +PredStr, +Shape, +Domain, +Opts, -Code)
%  The window loop. prev1 is the value for the number before, prev2 the one
%  before that, up to prevK, from the base cases; each step computes
%  prevA op prevB, in the clause's operand order, and moves the window on. The
%  loop runs from L+K to n, so it evaluates exactly the values for L+K, ..., n.
%  For n below L+K-1 it doesn't run, and the tail picks that base case; for
%  L+K-1 prev1 is still that base case. Plain Rattle: the library function
%  only, no main. The Prolog fails below L, and the loop overflows above the
%  domain, so the requires is the domain (rule 7), its lower bound alone when no
%  value ever leaves i64. EXPERIMENTAL until a pinned Rattle build checks it (see
%  docs/RATTLE_TARGET.md). The dialect form has no contract, and its main never
%  calls the function outside the domain: input(fixed) refuses such an n when it
%  is generated, and input(args) is the stage 2 driver with that domain. With no
%  upper bound the driver takes any n from L, and the loop runs about n times: no
%  value leaves i64, but a huge n is impractical.
rattle_two_call_code(plain, Name, PredStr, Shape, Domain, _Opts, Code) :-
    !,
    Shape = two_call(L, _, _, _, _),
    rattle_two_call_loop(Shape, ": i64", Loop),
    rattle_two_call_name(Shape, Def),
    rattle_two_call_says(Shape, Says),
    (   Domain = max(Max)
    ->  format(string(Req), "pos ~d ≤ℤ n × n ≤ℤ pos ~d", [L, Max])
    ;   format(string(Req), "pos ~d ≤ℤ n", [L])
    ),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Two calls (plain Rattle)
// Predicate: ~w/2 (~s)
// EXPERIMENTAL: not yet checked by a Rattle build.

#[partial]
pub fn ~w(n: i64) -> i64
    requires { ~s }
    ensures { result ≡ specs.~wSpec n }
~s', [PredStr, Says, Name, Req, Def, Loop]).
rattle_two_call_code(dialect, Name, PredStr, Shape, Domain, Opts, Code) :-
    option(input(Input), Opts, fixed),
    Shape = two_call(L, _, _, _, _),
    ( Domain = max(Max) -> true ; Max = 9223372036854775807 ),
    rattle_two_call_main(Input, Name, L, Max, Opts, Main),
    rattle_two_call_loop(Shape, "", Loop),
    rattle_two_call_says(Shape, Says),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Two calls (Rust dialect)
// Predicate: ~w/2 (~s)

fn ~w(n: i64) -> i64 ~s
~s', [PredStr, Says, Name, Loop, Main]).

rattle_two_call_says(two_call(_, Bs, _, _, _), Says) :-
    length(Bs, K),
    (   K =:= 1
    ->  Says = "a loop over the last value; it stops at the value for n"
    ;   format(string(Says), "a loop over the last ~d values; it stops at the value for n", [K])
    ).

% The function's block, from { to }. LetType is the step let's type, given in
% the plain form as the counter-example search's fragment asks.
rattle_two_call_loop(two_call(L, Bs, Op, A, B), LetType, Text) :-
    length(Bs, K),
    M is L + K,
    memberchk(Op-Sym, [add-'+', sub-'-', mul-'*']),
    findall(T, ( nth0(I, Bs, V), Lag is K - I,
                 format(string(T), "    let mut prev~d: i64 = ~d;~n", [Lag, V]) ), Lets),
    findall(T, ( between(2, K, J), Lag is K + 2 - J, Newer is Lag - 1,
                 format(string(T), "        prev~d = prev~d;~n", [Lag, Newer]) ), Shifts),
    append(Early, [_], Bs),
    findall(T, ( nth0(I, Early, V), N0 is L + I,
                 format(string(T), "if n == ~d { ~d } else ", [N0, V]) ), Ifs),
    ( Ifs == [] -> Final = "prev1" ; Final = "{ prev1 }" ),
    atomics_to_string(Lets, LetsT), atomics_to_string(Shifts, ShiftsT), atomics_to_string(Ifs, IfsT),
    format(string(Text),
'{
~s    for _ in ~d..=n {
        let next~s = prev~d ~w prev~d;
~s        prev1 = next;
    }
    ~s~s
}
', [LetsT, M, LetType, A, Sym, B, ShiftsT, IfsT, Final]).

rattle_two_call_main(fixed, Name, L, Max, Opts, Main) :-
    !,
    option(n(N), Opts, L),
    must_be(integer, N),
    (   N >= L, N =< Max
    ->  true
    ;   format(atom(Why), 'n is outside ~d..~d: below it the Prolog fails, and above it a value leaves the i64 range', [L, Max]),
        throw(error(domain_error(rattle_two_call_n, N),
                    context(rattle_target:compile_predicate/3, Why)))
    ),
    format(string(Main),
'fn main() {
    println!("{}", ~w(~d));
}
', [Name, N]).
rattle_two_call_main(args, Name, L, Max, _Opts, Main) :-
    !,
    format(string(Call), "~w(driver_input)", [Name]),
    rattle_driver_main(dialect, i64(L, Max), Call, Main).
rattle_two_call_main(Input, _, _, _, _, _) :-
    throw(error(domain_error(rattle_input, Input), context(rattle_target:compile_predicate/3, _))).

%% rattle_two_call_name(+Shape, -Name)
%  The specs' names are this plus Nat and Spec. It holds all the shape does
%  (rule 8), so two predicates share it only when they share the definition:
%  TwoCall, the operation, the operands' decrements, the first base case's
%  number and the base values, LitV or NegV as in a step's name.
%  TwoCallMulLag1Lag2At0Lit1Lit2 is F1 * F2 from p(0, 1) and p(1, 2).
rattle_two_call_name(two_call(L, Bs, Op, A, B), Name) :-
    memberchk(Op-OpWord, [add-'Add', sub-'Sub', mul-'Mul']),
    findall(W, ( member(V, Bs),
                 (   V >= 0 -> atom_concat('Lit', V, W) ; K is -V, atom_concat('Neg', K, W) ) ), Ws),
    atomic_list_concat(['TwoCall', OpWord, 'Lag', A, 'Lag', B, 'At', L|Ws], Name).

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
%                 i64_list, and every value the fold evaluates from Seed, Seed
%                 included, must fit in i64 (dot's check for S2.1): each running
%                 value, and each intermediate value of a step. Step is add
%                 (Acc + X), add_one (Acc + 1), sub (Acc - X), mul (Acc * X), or
%                 expr(E) for any other (rattle_step/5).
%                 The check uses checked arithmetic, so it holds in an optimized
%                 build too, where overflow would otherwise wrap.
%    i64_list_right_totals(Step, Base)
%                 The same for the right fold from Base, walking the list from
%                 right to left (S2.3). Step is add_one (Acc + 1), add (X + Acc),
%                 sub (X - Acc), mul (X * Acc), or expr(E), with X the item.
%  A missing argument, a part that isn't an i64, an integer outside the domain,
%  or a value of the fold outside i64 prints a message on stderr and exits with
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
    rattle_driver_fold_parse(left, Step, Seed, rattle_seed, Usage, Parse).
rattle_driver_parse(i64_list_right_totals(Step, Base), Usage, Parse) :-
    !,
    rattle_driver_fold_parse(right, Step, Base, rattle_base, Usage, Parse).
rattle_driver_parse(Input, _, _) :-
    throw(error(domain_error(rattle_driver_input, Input), context(rattle_target:rattle_driver_main/4, _))).

% The list, then the fold's checks in a block, so that driver_total is not in
% scope where main calls the function.
rattle_driver_fold_parse(Dir, Step, Start, StartDomain, Usage, Parse) :-
    (   rattle_step_tree(Dir, Step, _)
    ->  true
    ;   throw(error(domain_error(rattle_fold_step, Step), context(rattle_target:rattle_driver_main/4, _)))
    ),
    rattle_check_step(Step, rattle_driver_main/4),
    rattle_check_i64(Start, StartDomain, rattle_driver_main/4),
    rattle_driver_parse(i64_list, Usage, ListParse),
    rattle_step_checks(Dir, Step, Start, Checks),
    string_concat(ListParse, Checks, Parse).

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
%  tail recursion hook (the accumulator shape, with any step it takes), under any
%  name; refused like compile_predicate/3 otherwise. The definition is named after
%  the step, not the predicate: it depends on the step alone, so two predicates
%  with one step can share it (stage 2 plan, rule 8). PrefixSumsFit keeps its name.
%  Also given for a predicate in factorial/2's shape (the linear recursion hook),
%  whose specs define FactorialNat and FactorialSpec, named after the function
%  they define, which depends on the shape alone, as the steps' names do; and
%  for a right fold (S2.3, the linear recursion hook on a list), whose specs
%  define the step's right prefix-fits rule (RightSumsFit, RightCountsFit,
%  RightDifferencesFit, RightProductsFit or RightFits...), named after the step
%  as a left fold's are (rattle_step_def/3);
%  and for either predicate of S2.5's mutual pair (the mutual hook), whose
%  specs define EvenNat, OddNat, EvenSpec and OddSpec, the same file for both;
%  and for a predicate in Fibonacci's shape (S2.4, the multi-call linear
%  recursion hook), whose specs define FibNat and FibSpec, named after the
%  shape as FactorialSpec is; and for the other two-call predicates that hook
%  takes (G2), whose specs' names spell the shape out (rattle_two_call_name/2).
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
    ;   Shape = two_call(_, _, _, _, _)
    ->  rattle_two_call_specs(Pred, Shape, Text)
    ;   Shape = right_fold(Step, _)
    ->  rattle_fold_specs(right, Pred/2, Step, Text)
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
    rattle_fold_specs(left, Pred/3, Step, Text).

%% rattle_fold_specs(+Dir, +PI, +Step, -Text): specs/Lib.antt for a fold.
%  The definition holds when every value the fold evaluates fits in an i64.
%  With I1, ..., Ik the step's intermediate values in the order the code
%  evaluates them (rattle_step_intermediates/2; none for a step of one
%  operation) and E the step's own value, a left fold's is
%      N total [] = Fits 64 total
%      N total (x ∷ rest) = Fits 64 total × Fits 64 I1 × ... × N E rest
%  (E is the next running value, which N E rest bounds), and a right fold's
%      N base [] = Fits 64 base
%      N base (x ∷ rest) = N base rest × Fits 64 I1 × ... × Fits 64 E
%  with foldr Lambda base rest for the accumulator: rest's values first, then
%  those that combine x with rest's fold. The rewrite check matches the whole
%  definition against the loop (T3).
rattle_fold_specs(Dir, PI, Step, Text) :-
    rattle_step_contract(Dir, Step, Def, Lambda),
    rattle_step_tree(Dir, Step, E),
    rattle_step_imports(E, IntNames),
    rattle_step_comment(Dir, Step, E, Why),
    ( rattle_step_reads(E, item) -> ItemPat = "x" ; ItemPat = "_" ),
    rattle_step_intermediates(E, Is),
    (   Dir == left
    ->  Start = "total", ListNames = "List, [], ◌∷◌",
        rattle_fits_texts(Is, "total", "x", Mid),
        rattle_step_text(z, E, "total", "x", Next),
        format(string(Last), "~w (~s) rest", [Def, Next]),
        append(["Fits 64 total"|Mid], [Last], Parts)
    ;   Start = "base", ListNames = "List, [], foldr, ◌∷◌",
        format(string(Fold), "foldr (~s) base rest", [Lambda]),
        append(Is, [E], Vs),
        rattle_fits_texts(Vs, Fold, "x", Fits),
        format(string(First), "~w base rest", [Def]),
        Parts = [First|Fits]
    ),
    % On one line, as S2.1 and S2.3 write it, unless there are intermediates.
    (   Is == []
    ->  atomic_list_concat(Parts, ' × ', Body0), string_concat(" ", Body0, Body)
    ;   atomic_list_concat(Parts, '\n    × ', Body0), string_concat("\n    ", Body0, Body)
    ),
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Rattle.core.specs.Numbers.Int use Fits
from RattleIntegers.Integer use ~s
from std.List use ~s

~spub ~w : ℤ → List ℤ → Type 0
~w ~s [] = Fits 64 ~s
~w ~s (~s ∷ rest) =~s
", [PI, IntNames, ListNames, Why, Def, Def, Start, Start, Def, Start, ItemPat, Body]).

rattle_fits_texts([], _, _, []).
rattle_fits_texts([E|Es], AccText, ItemText, [T|Ts]) :-
    rattle_step_text(z, E, AccText, ItemText, ET),
    format(string(T), "Fits 64 (~s)", [ET]),
    rattle_fits_texts(Es, AccText, ItemText, Ts).

%% rattle_step_imports(+Expr, -Names): what the definition uses from
%  RattleIntegers.Integer. A negative literal is pos 0 -ℤ pos n.
rattle_step_imports(E, Names) :-
    ( rattle_step_part(E, int(_)) -> Pos = [pos] ; Pos = [] ),
    findall(N, ( member(Op-N, [mul-'◌*ℤ◌', add-'◌+ℤ◌', sub-'◌-ℤ◌']),
                 once((   rattle_step_part(E, op(Op, _, _))
                      ;   Op == sub, rattle_step_part(E, int(I)), I < 0 )) ), Ops),
    append(['ℤ'|Pos], Ops, All),
    atomic_list_concat(All, ', ', Names0), atom_string(Names0, Names).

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

%% rattle_two_call_specs(+Pred, +Shape, -Text): specs/Lib.antt for G2's shape.
%  The Nat definition is the Prolog's clauses on ℕ, one equation each: the base
%  case p(I, V) is the pattern of I sucs on zero, and the recursive clause is
%  the pattern of L+K sucs on k, N > L+K-1 with N - A being L+K-A sucs on k, so
%  the recursion is structural. The combine keeps the clause's operand order.
%  Numbers below L, where the Prolog has no clause, get pos 0, as a definition
%  must cover every ℕ; the requires keeps them out, and the step never reads
%  them. The Spec definition takes it to ℤ, as FibSpec does.
rattle_two_call_specs(Pred, Shape, Text) :-
    Shape = two_call(L, Bs, Op, A, B),
    rattle_two_call_name(Shape, Def),
    length(Bs, K), M is L + K,
    memberchk(Op-Sym-ZOp-Import, [add-(+)-'+ℤ'-'◌+ℤ◌', sub-(-)-'-ℤ'-'◌-ℤ◌', mul-(*)-'*ℤ'-'◌*ℤ◌']),
    (   Op \== sub, member(V0, Bs), V0 < 0
    ->  format(string(Ops), "~w, ◌-ℤ◌", [Import])
    ;   atom_string(Import, Ops)
    ),
    findall(T, ( between(1, L, J), I is J - 1, rattle_suc_text(I, zero, Pat),
                 format(string(T), "~wNat ~s = pos 0~n", [Def, Pat]) ), Fill),
    findall(T, ( nth0(J, Bs, V), I is L + J, rattle_suc_text(I, zero, Pat), rattle_z_text(V, VT),
                 format(string(T), "~wNat ~s = ~s~n", [Def, Pat, VT]) ), Bases),
    atomics_to_string(Fill, FillT), atomics_to_string(Bases, BasesT),
    IA is M - A, IB is M - B,
    rattle_suc_text(M, k, StepPat), rattle_suc_text(IA, k, TA), rattle_suc_text(IB, k, TB),
    rattle_two_call_clause_text(Shape, ClauseT),
    (   L =:= 0 -> FillSays = ""
    ;   format(string(FillSays),
"-- No clause covers a number below ~d; those equations give pos 0 only because
-- a definition must cover every ℕ, and the requires keeps them out.
", [L])
    ),
    format(string(Text), "-- Generated by UnifyWeaver Rattle Target - specs for ~w/2
-- EXPERIMENTAL: not yet checked by a Rattle build.

from Prim.Native.Nat use suc, zero, ℕ
from RattleIntegers.Integer use negsuc, pos, ℤ, ~s

-- The Prolog clauses on the natural numbers, one equation each: the base
-- cases, then
-- ~s
-- with N as ~s. The name spells out the operation (~w), how far back
-- its operands are (~d and ~d), the first base case (~d) and the base values.
~spub ~wNat : ℕ → ℤ
~s~s~wNat ~s = ~wNat ~s ~w ~wNat ~s

-- For an i64 n, whose type in a contract is ℤ. The Prolog fails for a negative
-- n, and the requires keeps one out; the negsuc clause gives pos 0 there only
-- because a definition must cover every ℤ.
pub ~wSpec : ℤ → ℤ
~wSpec (pos k) = ~wNat k
~wSpec (negsuc _) = pos 0
", [Pred, Ops, ClauseT, StepPat, Sym, A, B, L, FillSays, Def,
    FillT, BasesT, Def, StepPat, Def, TA, ZOp, Def, TB,
    Def, Def, Def, Def]).

%  The recursive clause, with N1 behind the combine's left operand.
rattle_two_call_clause_text(two_call(L, Bs, Op, A, B), Text) :-
    length(Bs, K), G is L + K - 1,
    memberchk(Op-Sym, [add-(+), sub-(-), mul-(*)]),
    format(string(Text), "f(N, F) :- N > ~d, f(N - ~d, F1), f(N - ~d, F2), F is F1 ~w F2", [G, A, B, Sym]).

%  rattle_suc_text(+I, +Base, -Text): I sucs on Base, in parentheses when I > 0.
rattle_suc_text(0, Base, Text) :- !, atom_string(Base, Text).
rattle_suc_text(I, Base, Text) :-
    I1 is I - 1, rattle_suc_text(I1, Base, T1),
    format(string(Text), "(suc ~s)", [T1]).

%  A ℤ literal: pos V, or pos 0 -ℤ pos V for a negative one.
rattle_z_text(V, Text) :-
    (   V >= 0 -> format(string(Text), "pos ~d", [V])
    ;   K is -V, format(string(Text), "pos 0 -ℤ pos ~d", [K])
    ).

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

%% rattle_step_comment(+Dir, +Step, +Expr, -Comment): what the definition says.
rattle_step_comment(left, add, _,
'-- Every running total from the seed, the seed included, fits in an i64.
-- Checking only the final sum would miss a seed of i64::MAX with [1, -1].
') :- !.
rattle_step_comment(left, add_one, _,
'-- Every running count from the seed, the seed included, fits in an i64.
-- The count only grows, so this holds when the final count fits; it is stated
-- per step, as for the other steps, so the rewrite check reads one shape.
') :- !.
rattle_step_comment(left, sub, _,
'-- Every running difference from the seed, the seed included, fits in an i64.
-- Checking only the final value would miss a seed of i64::MIN with [1, -1].
') :- !.
rattle_step_comment(left, mul, _,
'-- Every running product from the seed, the seed included, fits in an i64.
-- Checking only the final product would miss a seed of 2^62 with [2, 0].
') :- !.
rattle_step_comment(right, add_one, _,
'-- Every running count of the right fold from the base, the base included,
-- fits in an i64. The count only grows, so this holds when the final count
-- fits; it is stated per step, as for the other steps, so the rewrite check
-- reads one shape.
') :- !.
rattle_step_comment(right, add, _,
'-- Every running sum of the right fold from the base, the base included,
-- fits in an i64. Checking only the final sum would miss [-1, i64::MAX, 1]
-- from 0, whose running sums are 0, 1, i64::MAX + 1 and i64::MAX.
') :- !.
rattle_step_comment(right, sub, _,
'-- Every running difference of the right fold from the base, the base
-- included, fits in an i64. Checking only the final value would miss
-- [-2, i64::MIN] from 1, whose running values are 1, i64::MIN - 1 and i64::MAX.
') :- !.
rattle_step_comment(right, mul, _,
'-- Every running product of the right fold from the base, the base included,
-- fits in an i64. Checking only the final product would miss [0, 2^62, 2]
-- from 1, whose running products are 1, 2, 2^63 and 0.
') :- !.
rattle_step_comment(Dir, expr(_), E, Comment) :-
    ( Dir == left -> From = "fold from the seed, the seed" ; From = "right fold from the base, the base" ),
    (   rattle_step_intermediates(E, [])
    ->  More = ""
    ;   More = " Each intermediate value of a step fits too, in the
-- order the code evaluates them: one that leaves i64 panics even when the
-- step's own value fits."
    ),
    format(string(Comment),
"-- Every running value of the ~s
-- included, fits in an i64.~s
", [From, More]).
