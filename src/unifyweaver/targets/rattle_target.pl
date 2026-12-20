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
    recursion_patterns: [tail_recursion],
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
%    For test_sum/3's dialect form:
%    input(fixed | args)           fixed (default): main sums items(List) from seed(Int);
%                                  args: main reads the list from its first argument
%                                  (rattle_driver_main/4) and sums it from seed(Int)
%    seed(Int), items(List)        the values main uses (items only with input(fixed))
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
                        'no recursion pattern hook of the Rattle target accepts these clauses (see docs/RATTLE_TARGET.md for the shapes it compiles)'))).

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

% Only the add-accumulator shape of test_sum/3 is supported:
%   p([], Acc, Acc).
%   p([H|T], Acc, S) :- Acc1 is Acc + H, p(T, Acc1, S).    (or H + Acc)
% StepOp alone (arithmetic(_ + _)) is not enough: H + H or a base case that
% drops the accumulator would also match it, so the clauses themselves are
% checked. Any other shape fails, and compile_predicate/3 reports it unsupported.
tail_recursion:compile_tail_pattern(rattle, PredStr, 3, Base, Rec, AccPos, arithmetic(_ + _), _Exit, Code) :-
    rattle_add_accumulator_shape(Base, Rec, AccPos),
    catch(b_getval(rattle_hook_options, Opts), _, Opts = []),
    option(rattle_form(Form), Opts, plain),
    atom_string(PredAtom, PredStr),
    sanitize_rattle_name(PredAtom, SafeAtom),
    atom_string(SafeAtom, Name),
    rattle_sum_code(Form, Name, PredStr, Opts, Code).

%% rattle_add_accumulator_shape(+BaseClauses, +RecClauses, +AccPos)
%  True only for exactly one base clause p([], A, A) and exactly one recursive
%  clause p([H|T], Acc, S) :- Acc1 is Acc + H, p(T, Acc1, S), all distinct variables.
rattle_add_accumulator_shape([clause(BaseHead, true)], [clause(RecHead, Body)], 2) :-
    BaseHead =.. [Name, Nil, A, R],
    Nil == [],
    var(A), A == R,
    RecHead =.. [Name, List, Acc, S],
    nonvar(List), List = [H|T],
    var(H), var(T), var(Acc), var(S),
    rattle_distinct_vars([H, T, Acc, S]),
    strip_module_goal(Body, Body1),
    Body1 = (Step, Call0),
    Step = (Acc1 is Expr),
    var(Acc1),
    rattle_distinct_vars([H, T, Acc, S, Acc1]),
    (   Expr = (X + Y), X == Acc, Y == H
    ->  true
    ;   Expr = (X + Y), X == H, Y == Acc
    ),
    strip_module_goal(Call0, Call),
    Call =.. [Name, T2, A2, S2],
    T2 == T, A2 == Acc1, S2 == S.

strip_module_goal(Goal, Plain) :-
    (   nonvar(Goal), Goal = _:G -> strip_module_goal(G, Plain) ; Plain = Goal ).

rattle_distinct_vars(Vars) :-
    \+ ( select(V, Vars, Rest), member(W, Rest), V == W ).

% Plain Rattle: library function only. No main: a main that prints cannot carry
% an ensures, and println! confinement in plain Rattle is not yet explored.
% EXPERIMENTAL until a pinned Rattle build checks it (see docs/RATTLE_TARGET.md).
% The requires bounds every running total, seed included, to i64, so no
% intermediate `acc += item` can overflow; specs.PrefixSumsFit is defined in the
% crate's specs/Lib.antt, which rattle_specs/2 emits.
rattle_sum_code(plain, Name, PredStr, _Opts, Code) :-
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
% (the default) main sums fixed items; with input(args) it is the stage 2 driver,
% reading the list from its first argument (rattle_driver_main/4).
rattle_sum_code(dialect, Name, PredStr, Opts, Code) :-
    option(seed(Seed), Opts, 0),
    must_be(integer, Seed),
    option(input(Input), Opts, fixed),
    rattle_sum_main(Input, Name, Seed, Opts, Main),
    format(string(Code),
'// Generated by UnifyWeaver Rattle Target - Tail Recursion (Rust dialect)
// Predicate: ~w/3

fn ~w(items: &[i64], seed: i64) -> i64 {
    let mut acc: i64 = seed;
    for &item in items {
        acc += item;
    }
    acc
}

~s', [PredStr, Name, Main]).

rattle_sum_main(fixed, Name, Seed, Opts, Main) :-
    !,
    option(items(Items), Opts, []),
    must_be(list(integer), Items),
    length(Items, N),
    atomic_list_concat(Items, ', ', ItemText),
    format(string(Main),
'fn main() {
    let items: [i64; ~d] = [~w];
    println!("{}", ~w(&items, ~d));
}
', [N, ItemText, Name, Seed]).
rattle_sum_main(args, Name, Seed, _Opts, Main) :-
    !,
    format(string(Call), "~w(&driver_input, ~d)", [Name, Seed]),
    rattle_driver_main(dialect, i64_list, Call, Main).
rattle_sum_main(Input, _, _, _, _) :-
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
%  A missing argument, a part that isn't an i64, or an integer outside the
%  domain prints a message on stderr and exits with status 2, before Call runs.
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
rattle_driver_parse(Input, _, _) :-
    throw(error(domain_error(rattle_driver_input, Input), context(rattle_target:rattle_driver_main/4, _))).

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
