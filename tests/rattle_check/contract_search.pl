:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% contract_search.pl - counter-example search for generated Rattle contracts
%
% Rattle proves `requires` / `ensures` contracts, but building Rattle needs
% 32 GiB of memory, so the contracts on the .rt code that UnifyWeaver
% generates are not proved yet. This module tests them instead: it runs the
% generated function on many inputs in SWI-Prolog, evaluates each contract on
% those inputs, and reports any input that breaks one. A search can show that
% a contract is wrong; it can't show that one is right.
%
% It reads a small fragment of Rattle and of AnTT, the fragment the Rattle
% target emits today, and refuses anything outside it, with
% not_in_fragment(What), so that new generator output is never passed by a
% reader that doesn't understand it. The AnTT is lexed with maraca-pl's lexer
% (tests/rattle_check/maraca-pl), so the tokens are the ones AnTT's own
% lexer would read.
%
% The fragment
%   Rattle: `#[...]` attributes; one `pub fn name(p: T, ...) -> i64` with
%     optional `requires { Term }` and `ensures { Term }`; T is i64 or &[i64];
%     statements `let [mut] x: i64 = E;`, `x = E;`, `x += E;`, `x -= E;`,
%     `x *= E;` (only to a `let mut`; parameters and loop variables are
%     immutable), `for &x in xs { ... }`, `for _ in xs { ... }` over a slice,
%     the same over `xs.iter().rev()` (the slice from its last item to its
%     first; kept apart from the slice loop, as rev_for/3),
%     `for i in E..=E { ... }` and `for _ in E..=E { ... }` over an inclusive
%     i64 range (empty when the start is past the end), and a tail
%     expression; E is a name (not `_`), an integer,
%     `E + E`, `E - E`, `E * E` or `(E)`. i64 arithmetic that overflows
%     panics, as Rattle's `+` on i64 does (panics_only_if not Fits 64).
%     A run that takes more than 1000 loop iterations is inconclusive, not
%     a counter-example: under the requires it stops the search with
%     not_in_fragment(loop_out_of_fuel), so it can never count as a clean
%     pass; outside it the input is counted as refused (refused(no_result)).
%   AnTT terms: names, `p.now` (the value behind parameter p), `specs.Name`
%     (a definition in the crate's specs/Lib.antt), integer literals (one of
%     2^32 or more, which the lexer gives without its value, is read from
%     the text; a hex one is refused),
%     application, `λ x y. t` (a binder may be `_`), `+ℤ` and `-ℤ` (infixl
%     65), `*ℤ` (infixl 70), `≤ℤ` (infix 50, not associative), `pos n` (the
%     ℤ literal for a natural number n), `∷`, `[]`, `×` (both hold) and `≡`.
%     The fixities are RattleIntegers.Integer's
%     (logic/semantics/integers/src/Integer.antt, lines 41 to 43, at the
%     pinned commit). In specs/Lib.antt only, also `zero`, `suc n` (from
%     Prim.Native.Nat) and `negsuc n` (from RattleIntegers.Integer, the ℤ
%     -(n + 1)), each refused unless the file imports it; a contract may not
%     name them, as the .rt prelude doesn't. Values are not typed: an ℕ and
%     an ℤ are both integers to the search, so it can't catch a type error.
%     Library names: foldl and foldr (std.List; a contract that names one
%     must import it with `ghost { from std.List use foldl };` or `foldr`,
%     and a specs file that names one with `from std.List use ...`, else
%     not_imported(Name)), with std.List's argument orders,
%     foldl f z (x ∷ xs) = foldl f (f z x) xs and
%     foldr f z (x ∷ xs) = f x (foldr f z xs), and Fits
%     (Rattle.core.specs.Numbers.Int: least bits ≤ℤ n × n ≤ℤ greatest bits,
%     i.e. a signed range).
%   specs/Lib.antt: `from ... use ...` lines, signatures, and equations
%     `Name pat ... = Term` with patterns name, `_`, [], (x ∷ rest) (x may be
%     `_`), an integer, `zero`, (suc k), (pos k) or (negsuc k) (k may be
%     `_`), tried in order. Evaluating a contract may apply definitions at
%     most 10000 times; past that the search stops with
%     not_in_fragment(contract_out_of_fuel) rather than guess.
%
% A check, for each input whose parameters have the declared types:
%   requires holds  -> the body must not panic (else panic_under_requires;
%                      a generator test that valid inputs don't overflow,
%                      not a promise `#[partial]` makes: Rattle states that
%                      one with `#[never_panics]` or `panics_only_if { ⊥ }`),
%                      ensures must hold (else ensures_violated), and the
%                      result must equal the Prolog source's (else
%                      source_mismatch);
%   requires fails  -> counted; if the body still returns, the requires is
%                      stronger than the code needs on that input (counted as
%                      stronger, a note, not a counter-example).
% The search samples inputs: it shows behaviour on those inputs only. Syntax
% (maraca-pl), sampled behaviour (this module) and proof (a Rattle build) are
% separate claims.
% Counter-examples are shrunk (shorter lists, smaller numbers) before they
% are reported.

:- module(rattle_contract_search, [
    contract_search/5,          % +RtText, +SpecsText, :Source, +Options, -Report
    classify_input/5,           % +RtText, +SpecsText, :Source, +Args, -Verdict
    rt_function/2,              % +RtText, -fn(Name, Params, Requires, Ensures, Body)
    rt_imports/2,               % +RtText, -Imports (the ghost imports, parsed)
    run_function/4,             % +Fn, +Args, +Env0, -Outcome
    eval_contract/5,            % +Specs, +Fn, +Args, +Which, -Holds
    antt_term/2,                % +Text, -Term  (the AnTT term reader)
    specs_defs/2,               % +SpecsText, -Defs
    specs_imports/2,            % +SpecsText, -Imports
    specs_signatures/2          % +SpecsText, -Sigs (sig(Name, TypeTokens))
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(option)).
:- use_module(library(random)).

:- meta_predicate contract_search(+, +, 2, +, -), classify_input(+, +, 2, +, -).

:- prolog_load_context(directory, Dir),
   atom_concat(Dir, '/maraca-pl/prolog/antt_syntax.pl', F),
   (   exists_file(F) -> use_module(F, [antt_tokens/3]) ; true ).

i64_min(-9223372036854775808).
i64_max(9223372036854775807).

fragment_error(What) :- throw(rattle_fragment(not_in_fragment(What))).

%% ============================================================
%% Search
%% ============================================================

%% contract_search(+RtText, +SpecsText, :Source, +Options, -Report)
%  Source is called as call(Source, Args, Result), with Args the function's
%  arguments in parameter order; it gives the Prolog source's result.
%  Options: runs(N) random inputs (default 2000), seed(S) for the random
%  generator (default 1), max_len(L) for lists (default 6), require(Which),
%  the contracts the function must have (default [requires, ensures]; a
%  missing one gives missing_contract(Which)).
%  Report is report(Stats, CounterExamples) or not_in_fragment(What).
%  Stats = stats(Checked, RequiresHeld, RequiresRefused, RequiresStronger);
%  each counter-example is cex(Kind, Args, Detail).
contract_search(RtText, SpecsText, Source, Options, Report) :-
    catch(contract_search_(RtText, SpecsText, Source, Options, Report),
          rattle_fragment(R), Report = R).

contract_search_(RtText, SpecsText, Source, Options, report(Stats, Cexs)) :-
    rt_function(RtText, Fn),
    check_contract_imports(RtText, Fn),
    option(require(Required), Options, [requires, ensures]),
    check_present(Required, Fn),
    specs_defs(SpecsText, Specs),
    Fn = fn(_, Params, _, _, _),
    option(runs(Runs), Options, 2000),
    option(seed(Seed), Options, 1),
    option(max_len(MaxLen), Options, 6),
    set_random(seed(Seed)),
    findall(Args, edge_inputs(Params, Args), Edge),
    findall(Args, ( between(1, Runs, _), random_args(Params, MaxLen, Args) ), Random),
    append(Edge, Random, Inputs),
    foldl(check_one(Specs, Fn, Source), Inputs, s(0,0,0,0,[]), s(N, H, R, S, Found0)),
    Stats = stats(N, H, R, S),
    reverse(Found0, Found1),
    first_per_kind(Found1, Firsts),
    maplist(shrink(Specs, Fn, Source), Firsts, Cexs).

check_present(Required, fn(_, _, Req, Ens, _)) :-
    (   memberchk(requires, Required), Req == none -> throw(rattle_fragment(missing_contract(requires)))
    ;   memberchk(ensures, Required), Ens == none -> throw(rattle_fragment(missing_contract(ensures)))
    ;   true
    ).

%% classify_input(+RtText, +SpecsText, :Source, +Args, -Verdict)
%  The verdict for one input: held(ok), held(cex(Kind, Detail)),
%  refused(stronger), refused(panics), refused(no_result), or
%  not_in_fragment(What).
classify_input(RtText, SpecsText, Source, Args, Verdict) :-
    catch(( rt_function(RtText, Fn),
            check_contract_imports(RtText, Fn),
            specs_defs(SpecsText, Specs),
            classify(Specs, Fn, Source, Args, Verdict) ),
          rattle_fragment(R), Verdict = R).

check_one(Specs, Fn, Source, Args, s(N0,H0,R0,S0,F0), s(N,H,R,S,F)) :-
    N is N0 + 1,
    classify(Specs, Fn, Source, Args, Verdict),
    (   Verdict = held(ok)            -> H is H0+1, R = R0, S = S0, F = F0
    ;   Verdict = held(cex(K, D))     -> H is H0+1, R = R0, S = S0, F = [cex(K, Args, D)|F0]
    ;   Verdict = refused(stronger)   -> H = H0, R is R0+1, S is S0+1, F = F0
    ;   Verdict = refused(_)          -> H = H0, R is R0+1, S = S0, F = F0
    ).

% A contract that names foldl or foldr must import it from std.List with a
% ghost import; without it, Rattle would read the name as unbound.
check_contract_imports(RtText, fn(_, _, Req, Ens, _)) :-
    rt_imports(RtText, Imports),
    forall(( member(Text, [Req, Ens]), Text \== none,
             antt_term(Text, Term), term_names(Term, Ns),
             member(N, [foldl, foldr]), memberchk(N, Ns) ),
           (   memberchk('import'('std.List', N), Imports)
           ->  true
           ;   fragment_error(not_imported(N))
           )).

%% classify(+Specs, +Fn, :Source, +Args, -Verdict)
classify(Specs, Fn, Source, Args, Verdict) :-
    run_function(Fn, Args, [], Outcome),
    eval_contract(Specs, Fn, Args, requires, Req),
    (   Req == true
    ->  (   Outcome = panic(Why)
        ->  Verdict = held(cex(panic_under_requires, Why))
        ;   Outcome = no_result(_)
        ->  fragment_error(loop_out_of_fuel)
        ;   Outcome = returned(Result),
            eval_contract(Specs, Fn, Args, ensures(Result), Ens),
            (   Ens \== true
            ->  Verdict = held(cex(ensures_violated, result(Result)))
            ;   source_result(Source, Args, Expected),
                Expected \== Result
            ->  Verdict = held(cex(source_mismatch, result(Result, source(Expected))))
            ;   Verdict = held(ok)
            )
        )
    ;   Outcome = returned(_)
    ->  Verdict = refused(stronger)
    ;   Outcome = no_result(_)
    ->  Verdict = refused(no_result)
    ;   Verdict = refused(panics)
    ).

source_result(Source, Args, Result) :-
    (   catch(call(Source, Args, R), E, (R = raised(E)))
    ->  Result = R
    ;   Result = failed
    ).

first_per_kind([], []).
first_per_kind([C|Cs], [C|Rest]) :-
    C = cex(K, _, _),
    exclude_kind(K, Cs, Others),
    first_per_kind(Others, Rest).

exclude_kind(_, [], []).
exclude_kind(K, [C|Cs], Out) :-
    ( C = cex(K, _, _) -> Out = Out1 ; Out = [C|Out1] ),
    exclude_kind(K, Cs, Out1).

%% shrink(+Specs, +Fn, :Source, +Cex0, -Cex): greedy, keeps the kind.
shrink(Specs, Fn, Source, cex(K, Args0, D0), Cex) :-
    (   smaller(Args0, Args1),
        classify(Specs, Fn, Source, Args1, held(cex(K, D1)))
    ->  shrink(Specs, Fn, Source, cex(K, Args1, D1), Cex)
    ;   Cex = cex(K, Args0, D0)
    ).

% One step smaller: drop a list element, or move one integer toward 0.
smaller(Args0, Args) :-
    nth0(I, Args0, A0, Rest),
    smaller_value(A0, A),
    nth0(I, Args, A, Rest).

smaller_value(L0, L) :- is_list(L0), select(_, L0, L).
smaller_value(L0, L) :- is_list(L0), nth0(I, L0, X0, R), smaller_int(X0, X), nth0(I, L, X, R).
smaller_value(X0, X) :- integer(X0), smaller_int(X0, X).

smaller_int(X0, X) :-
    X0 =\= 0,
    member(X, [0, 1, -1]), abs(X) < abs(X0).
smaller_int(X0, X) :- abs(X0) > 1, X is X0 // 2.

%% ============================================================
%% Inputs
%% ============================================================

boundary(V) :-
    i64_min(Min), i64_max(Max),
    Min1 is Min+1, Max1 is Max-1, Half is 1 << 62, NHalf is -Half,
    member(V, [0, 1, -1, 2, -2, Max, Min, Max1, Min1, Half, NHalf]).

% Every combination of small lists and seeds from a few boundary values.
edge_inputs(Params, Args) :-
    maplist(edge_value, Params, Args).

edge_value(param(_, i64), V) :- member(V, [0, 1, -1, 9223372036854775807, -9223372036854775808]).
edge_value(param(_, slice(i64)), L) :-
    member(L, [[], [1], [-1], [1,-1], [-1,1], [9223372036854775807],
               [-9223372036854775808], [9223372036854775807, -9223372036854775808]]).

random_args(Params, MaxLen, Args) :-
    maplist(random_value(MaxLen), Params, Args).

random_value(_, param(_, i64), V) :- random_i64(V).
random_value(MaxLen, param(_, slice(i64)), L) :-
    random_between(0, MaxLen, N),
    length(L, N),
    maplist(random_i64, L).

random_i64(V) :-
    random_between(1, 10, K),
    i64_min(Min), i64_max(Max),
    (   K =< 3 -> findall(B, boundary(B), Bs), random_member(V, Bs)
    ;   K =< 7 -> random_between(-100, 100, V)
    ;   random_between(Min, Max, V)
    ).

%% ============================================================
%% Rattle fragment: reading
%% ============================================================

%% rt_function(+RtText, -fn(Name, Params, Requires, Ensures, Body))
%  Requires and Ensures are AnTT term text, or none.
rt_function(Text, Fn) :- rt_parse(Text, _, Fn).

%% rt_imports(+RtText, -Imports): the ghost imports, as import(Module, Name),
%  read by the same parse as the function (comments stripped first).
rt_imports(Text, Imports) :- rt_parse(Text, Imports, _).

rt_parse(Text, Imports, Fn) :-
    ( string(Text) -> string_codes(Text, Cs0) ; atom_codes(Text, Cs0) ),
    strip_line_comments(Cs0, Cs),
    (   phrase(rt_file(Imports, Fn), Cs)
    ->  true
    ;   fragment_error(rt_file)
    ).

strip_line_comments([], []).
strip_line_comments([0'/, 0'/|Cs], Out) :- !,
    ( append(_, [0'\n|Rest], Cs) -> Out = [0'\n|Out1], strip_line_comments(Rest, Out1) ; Out = [] ).
strip_line_comments([C|Cs], [C|Out]) :- strip_line_comments(Cs, Out).

rt_file(Imports, Fn) --> ws, ghosts(Imports), attrs, rt_fn(Fn), ws.

% `ghost { from std.List use foldl };` and the same for foldr - only those
% imports are understood.
ghosts(['import'('std.List', F)|Is]) -->
    "ghost", ws, "{", ws, "from", ws1, "std.List", ws1, "use", ws1, ghost_fold(F), ws, "}", ws, ";", ws, !,
    ghosts(Is).
ghosts([]) --> [].

ghost_fold(foldl) --> "foldl", \+ id_char.
ghost_fold(foldr) --> "foldr", \+ id_char.

attrs --> "#[", attr_name(_), "]", !, ws, attrs.
attrs --> [].

attr_name(N) --> ident(N), { memberchk(N, [partial]) -> true ; fragment_error(attribute(N)) }.

rt_fn(fn(Name, Params, Req, Ens, Body)) -->
    ( "pub", ws1 -> [] ; [] ),
    "fn", ws1, ident(Name), ws, "(", ws, params(Params), ws, ")", ws,
    "->", ws, rt_type(Ret), { Ret == i64 -> true ; fragment_error(return_type(Ret)) }, ws,
    contract(requires, Req), contract(ensures, Ens),
    "{", ws, stmts(Body), ws, "}".

contract(Word, Text) -->
    { atom_codes(Word, Ws) }, Ws, ws, "{", !, balanced(Cs), "}", ws,
    { string_codes(Text, Cs) }.
contract(_, none) --> [].

balanced([]) --> [].
balanced([0'{|Cs]) --> "{", !, balanced(In), "}", { append(In, [0'}|Rest], Cs) }, balanced(Rest).
balanced([C|Cs]) --> [C], { C \== 0'}, C \== 0'{ }, balanced(Cs).

params([P|Ps]) --> param(P), ws, ( "," -> ws, params(Ps) ; { Ps = [] } ).
params([]) --> [].

param(param(N, T)) --> ident(N), ws, ":", ws, rt_type(T).

rt_type(i64) --> "i64", !.
rt_type(slice(i64)) --> "&[", ws, "i64", ws, "]", !.
rt_type(_) --> { fragment_error(type) }.

stmts([S|Ss]) --> stmt(S), !, ws, ( { S = tail(_) } -> { Ss = [] } ; stmts(Ss) ).
stmts([]) --> [].

stmt(let(N, M, E)) --> "let", ws1, ( "mut", ws1 -> { M = mut } ; { M = imm } ), ident(N), ws, ":", ws, "i64", ws, "=", ws, expr(E), ws, ";".
stmt(S) --> "for", ws1, for_pat(P), ws1, "in", ws1, for_rest(P, S).
stmt(assign(N, Op, E)) --> ident(N), { \+ keyword(N) }, ws, assign_op(Op), ws, expr(E), ws, ";".
stmt(tail(E)) --> expr(E), ws, peek_close.

peek_close, "}" --> "}".

% Over a slice, `&x` binds each item and `_` binds nothing; over an inclusive
% range, `i` binds each index and `_` binds nothing. A slice loop is
% for(X, Xs, Body) and a range loop range_for(X, Lo, Hi, Body), X being '_'
% for `_`; `&i` over a range and `x` over a slice are refused. Over
% `xs.iter().rev()` the loop is rev_for(X, Xs, Body), with the slice
% patterns; no other method chain is read.
for_pat(ref(X)) --> "&", !, ident(X), { X == '_' -> fragment_error(for_pattern('&_')) ; true }.
for_pat(wild) --> "_", \+ id_char, !.
for_pat(bind(X)) --> ident(X), { keyword(X) -> fragment_error(keyword(X)) ; true }.

for_rest(P, range_for(X, Lo, Hi, Body)) -->
    expr(Lo), ws, "..=", !, ws, expr(Hi), ws, "{", ws, stmts(Body), ws, "}",
    { range_pat(P, X) }.
for_rest(P, rev_for(X, Xs, Body)) -->
    ident(Xs), ".iter().rev()", !, ws, "{", ws, stmts(Body), ws, "}",
    { slice_pat(P, X) }.
for_rest(P, for(X, Xs, Body)) -->
    ident(Xs), ws, "{", ws, stmts(Body), ws, "}",
    { slice_pat(P, X) }.

range_pat(bind(X), X).
range_pat(wild, '_').
range_pat(ref(X), _) :- fragment_error(for_pattern(ref_over_range(X))).

slice_pat(ref(X), X).
slice_pat(wild, '_').
slice_pat(bind(X), _) :- fragment_error(for_pattern(bind_over_slice(X))).

id_char --> [C], { code_type(C, csym) }.

assign_op(add) --> "+=".
assign_op(sub) --> "-=".
assign_op(mul) --> "*=".
assign_op(set) --> "=", \+ "=".

keyword(K) :- memberchk(K, [let, for, in, mut, fn, pub, while, loop, if, else, match, return]).

expr(E) --> term(T), expr_rest(T, E).
expr_rest(L, E) --> ws, "+", \+ "=", !, ws, term(R), expr_rest(op(add, L, R), E).
expr_rest(L, E) --> ws, "-", \+ "=", !, ws, term(R), expr_rest(op(sub, L, R), E).
expr_rest(E, E) --> [].
term(T) --> factor(F), term_rest(F, T).
term_rest(L, T) --> ws, "*", \+ "=", !, ws, factor(R), term_rest(op(mul, L, R), T).
term_rest(T, T) --> [].
factor(int(I)) --> digits(Ds), !, { number_codes(I, Ds) }.
factor(E) --> "(", !, ws, expr(E), ws, ")".
factor(var(N)) --> ident(N), { keyword(N) -> fragment_error(keyword(N)) ; N == '_' -> fragment_error(wild_in_expression) ; true }.

ident(N) --> [C], { code_type(C, csymf) }, idrest(Cs), { atom_codes(N, [C|Cs]) }.
idrest([C|Cs]) --> [C], { code_type(C, csym) }, !, idrest(Cs).
idrest([]) --> [].

digits([D|Ds]) --> [D], { code_type(D, digit) }, digits0(Ds).
digits0([D|Ds]) --> [D], { code_type(D, digit) }, !, digits0(Ds).
digits0([]) --> [].

ws --> [C], { code_type(C, space) }, !, ws.
ws --> [].
ws1 --> [C], { code_type(C, space) }, ws.

%% ============================================================
%% Rattle fragment: running
%% ============================================================

%% run_function(+Fn, +Args, +Env0, -Outcome): returned(Int), panic(Why), or
%  no_result(Steps) when its loops take more than Steps iterations.
run_function(fn(_, Params, _, _, Body), Args, Env0, Outcome) :-
    bind_params(Params, Args, Env0, Env),
    loop_fuel(Fuel),
    b_setval(rattle_loop_fuel, Fuel),
    catch(( run_stmts(Body, Env, _, R),
            ( R = ret(V) -> Outcome = returned(V) ; fragment_error(no_tail_expression) ) ),
          Ball, run_outcome(Ball, Fuel, Outcome)).

run_outcome(rattle_panic(Why), _, panic(Why)) :- !.
run_outcome(rattle_out_of_fuel, Fuel, no_result(Fuel)) :- !.
run_outcome(Ball, _, _) :- throw(Ball).

loop_fuel(1000).

use_loop_fuel :-
    b_getval(rattle_loop_fuel, F0),
    (   F0 =< 0 -> throw(rattle_out_of_fuel) ; F is F0 - 1, b_setval(rattle_loop_fuel, F) ).

bind_params([], [], Env, Env).
bind_params([param(N, _)|Ps], [A|As], Env0, Env) :-
    bind_params(Ps, As, [N=A, mutability(N, imm)|Env0], Env).

run_stmts([], Env, Env, none).
run_stmts([S|Ss], Env0, Env, R) :-
    run_stmt(S, Env0, Env1, R1),
    ( R1 = ret(_) -> Env = Env1, R = R1 ; run_stmts(Ss, Env1, Env, R) ).

run_stmt(let(N, M, E), Env, [N=V, mutability(N, M)|Env], none) :- eval_expr(E, Env, V).
run_stmt(assign(N, Op, E), Env0, Env, none) :-
    lookup(N, Env0, Old),
    (   memberchk(mutability(N, M), Env0), M == mut -> true ; fragment_error(assign_to_immutable(N)) ),
    eval_expr(E, Env0, V),
    (   Op == set -> New = V ; i64_op(Op, Old, V, New) ),
    set_var(N, New, Env0, Env).
run_stmt(for(X, Xs, Body), Env0, Env, none) :-
    lookup(Xs, Env0, List),
    ( is_list(List) -> true ; fragment_error(for_over_non_slice(Xs)) ),
    foldl(run_iteration(X, Body), List, Env0, Env).
run_stmt(rev_for(X, Xs, Body), Env0, Env, none) :-
    lookup(Xs, Env0, List),
    ( is_list(List) -> true ; fragment_error(for_over_non_slice(Xs)) ),
    reverse(List, Reversed),
    foldl(run_iteration(X, Body), Reversed, Env0, Env).
run_stmt(range_for(X, LoE, HiE, Body), Env0, Env, none) :-
    eval_expr(LoE, Env0, Lo),
    eval_expr(HiE, Env0, Hi),
    run_range(Lo, Hi, X, Body, Env0, Env).
run_stmt(tail(E), Env, Env, ret(V)) :- eval_expr(E, Env, V).

% Lo..=Hi, lazily: an i64 range can be far too long to list.
run_range(Lo, Hi, X, Body, Env0, Env) :-
    (   Lo > Hi
    ->  Env = Env0
    ;   run_iteration(X, Body, Lo, Env0, Env1),
        Next is Lo + 1,
        run_range(Next, Hi, X, Body, Env1, Env)
    ).

% Each iteration binds X afresh (nothing for `_`); names let inside the body
% go out of scope. Slice loops are bounded by the slice; they count against
% the fuel too.
run_iteration(X, Body, Item, Env0, Env) :-
    use_loop_fuel,
    (   X == '_' -> Env0b = Env0 ; Env0b = [X=Item, mutability(X, imm)|Env0] ),
    run_stmts(Body, Env0b, Env1, R),
    ( R == none -> true ; fragment_error(tail_expression_in_loop) ),
    length(Env0, N0), length(Env1, N1), Drop is N1 - N0,
    length(Inner, Drop), append(Inner, Env, Env1).

eval_expr(int(I), _, I) :- check_fits(literal, I).
eval_expr(var(N), Env, V) :- lookup(N, Env, V).
eval_expr(op(Op, L, R), Env, V) :-
    eval_expr(L, Env, A), eval_expr(R, Env, B), i64_op(Op, A, B, V).

i64_op(add, A, B, V) :- integer(A), integer(B), !, V is A + B, check_fits(add, V).
i64_op(sub, A, B, V) :- integer(A), integer(B), !, V is A - B, check_fits(sub, V).
i64_op(mul, A, B, V) :- integer(A), integer(B), !, V is A * B, check_fits(mul, V).
i64_op(Op, _, _, _) :- fragment_error(non_integer_operands(Op)).

check_fits(Op, V) :-
    i64_min(Min), i64_max(Max),
    ( V >= Min, V =< Max -> true ; throw(rattle_panic(overflow(Op))) ).

% Parameters and loop variables are immutable: they get no mutability(_, mut).
% The first binding of a name shadows later ones, mutability included.
lookup(N, Env, V) :- ( memberchk(N=V0, Env) -> V = V0 ; fragment_error(unbound(N)) ).

set_var(N, V, [N=_|Env], [N=V|Env]) :- !.
set_var(N, V, [B|Env0], [B|Env]) :- set_var(N, V, Env0, Env).
set_var(N, _, [], _) :- fragment_error(unbound(N)).

%% ============================================================
%% AnTT fragment: terms
%% ============================================================

% Parsed terms: n(Name), param(P) for p.now, spec(Name), num(I),
% app(F, A), lam(X, T), bin(Op, L, R) with Op in plus, minus, times, cons,
% both, equiv. A `_` binder is lam('_', T).

antt_term(Text, Term) :-
    (   catch(antt_tokens(term, Text, Toks0), _, fail), is_list(Toks0)
    ->  true
    ;   fragment_error(antt_lex(Text))
    ),
    resolved_kinds(Text, Toks0, Toks1),
    exclude(layout_tok, Toks1, Toks),
    (   phrase(t_equiv(Term), Toks) -> true ; fragment_error(antt_term(Text)) ).

tok_kind(T, K) :- arg(1, T, K).

% The lexer gives a literal of 2^32 or more as `bignum`, without its value
% (maraca-pl's antt_syntax.pl, num_kind/3). Its value is read back from the
% text at the token's line and column: decimal digits, `_` allowed between
% them; anything else (a hex literal) is refused.
resolved_kinds(Text, Toks, Kinds) :-
    (   memberchk(k(bignum, _, _), Toks)
    ->  ( string(Text) -> T = Text ; atom_string(Text, T) ),
        split_string(T, "\n", "", Lines),
        maplist(resolved_kind(Lines), Toks, Kinds)
    ;   maplist(tok_kind, Toks, Kinds)
    ).

resolved_kind(Lines, k(bignum, L, C), num(V, true)) :- !,
    (   nth1(L, Lines, Line),
        sub_string(Line, C, _, 0, Rest),
        string_codes(Rest, Cs),
        phrase(big_digits(Ds), Cs, After),
        \+ ( After = [A|_], code_type(A, csym) ),
        Ds \== [],
        number_codes(V, Ds)
    ->  true
    ;   fragment_error(bignum_literal(L, C))
    ).
resolved_kind(_, T, K) :- tok_kind(T, K).

big_digits([D|Ds]) --> [D], { code_type(D, digit) }, !, big_digits_rest(Ds).
big_digits_rest(Ds) --> "_", [D], { code_type(D, digit) }, !, { Ds = [D|Ds1] }, big_digits_rest(Ds1).
big_digits_rest([D|Ds]) --> [D], { code_type(D, digit) }, !, big_digits_rest(Ds).
big_digits_rest([]) --> [].
layout_tok(K) :- memberchk(K, [vopen, vsep, vclose]).

% Lowest to highest: ≡, ×, ∷ (right), ≤ℤ (50, not associative), +ℤ and -ℤ
% (left, 65), *ℤ (left, 70), application.
t_equiv(T) --> t_both(L), ( [name('≡')] -> t_both(R), { T = bin(equiv, L, R) } ; { T = L } ).
t_both(T) --> t_cons(L), ( [rw('×')] -> t_both(R), { T = bin(both, L, R) } ; { T = L } ).
t_cons(T) --> t_le(L), ( [name('∷')] -> t_cons(R), { T = bin(cons, L, R) } ; { T = L } ).
t_le(T) --> t_plus(L),
    (   [name('≤ℤ')]
    ->  t_plus(R), { T = bin(le, L, R) },
        ( [name('≤ℤ')] -> { fragment_error(non_associative('≤ℤ')) } ; [] )
    ;   { T = L }
    ).
t_plus(T) --> t_times(L), t_plus_rest(L, T).
t_plus_rest(L, T) --> [name(N)], { add_op(N, Op) }, !, t_times(R), t_plus_rest(bin(Op, L, R), T).
t_plus_rest(T, T) --> [].
t_times(T) --> t_app(L), t_times_rest(L, T).
t_times_rest(L, T) --> [name('*ℤ')], !, t_app(R), t_times_rest(bin(times, L, R), T).
t_times_rest(T, T) --> [].

add_op('+ℤ', plus).
add_op('-ℤ', minus).
t_app(T) --> [rw('λ')], !, lam_names(Xs), { Xs \== [] }, [p('.')], t_equiv(B),
    { nest_lambdas(Xs, B, T) }.
t_app(T) --> t_atom(F), t_app_rest(F, T).
t_app_rest(F, T) --> t_atom(A), !, t_app_rest(app(F, A), T).
t_app_rest(T, T) --> [].

nest_lambdas([], B, B).
nest_lambdas([X|Xs], B, lam(X, T)) :- nest_lambdas(Xs, B, T).

lam_names([X|Xs]) --> [name(X)], { plain_name(X) }, !, lam_names(Xs).
lam_names(['_'|Xs]) --> [rw('_')], !, lam_names(Xs).
lam_names([]) --> [].

t_atom(T) --> [p('(')], !, t_equiv(T), [p(')')].
t_atom(num(I)) --> [num(I, _)], !.
t_atom(T) --> [qname(Q)], !, { qname_term(Q, T) }.
t_atom(n(N)) --> [name(N)], { plain_name(N) ; N == '[]' }.

plain_name(N) :- \+ memberchk(N, ['≡', '∷', '+ℤ', '-ℤ', '*ℤ', '≤ℤ', 'λ', '×', '_']).

% Constructors a specs pattern may use, with their arity and home module.
specs_ctor(zero, 0, 'Prim.Native.Nat').
specs_ctor(suc, 1, 'Prim.Native.Nat').
specs_ctor(pos, 1, 'RattleIntegers.Integer').
specs_ctor(negsuc, 1, 'RattleIntegers.Integer').

% Names that only a specs file may use (the .rt prelude has none of them).
specs_only_name(zero).
specs_only_name(suc).
specs_only_name(negsuc).

qname_term(Q, T) :-
    atomic_list_concat(Parts, '.', Q),
    (   Parts = [specs, Name] -> T = spec(Name)
    ;   Parts = [P, now] -> T = param(P)
    ;   fragment_error(qualified_name(Q))
    ).

%% ============================================================
%% AnTT fragment: specs file
%% ============================================================

%% specs_defs(+Text, -Defs): Defs = [Name-[eq(Pats, Body), ...], ...]
specs_defs(Text, Defs) :-
    (   catch(antt_tokens(file, Text, Toks0), _, fail), is_list(Toks0)
    ->  true
    ;   fragment_error(specs_lex)
    ),
    resolved_kinds(Text, Toks0, Toks),
    split_decls(Toks, Decls),
    foldl(read_decl, Decls, [], Eqs0),
    reverse(Eqs0, Eqs),
    decls_imports(Decls, Imports),
    check_specs_names(Eqs, Imports),
    findall(N, member(N-_, Eqs), Ns0), sort(Ns0, Ns),
    findall(N-Es, ( member(N, Ns), findall(E, member(N-E, Eqs), Es) ), Defs).

split_decls(Toks, Decls) :-
    exclude([K]>>memberchk(K, [vopen, vclose]), Toks, Toks1),
    split_on_vsep(Toks1, Decls0),
    exclude(==([]), Decls0, Decls).

split_on_vsep([], [[]]).
split_on_vsep([vsep|Ts], [[]|Ds]) :- !, split_on_vsep(Ts, Ds).
split_on_vsep([T|Ts], [[T|D]|Ds]) :- split_on_vsep(Ts, [D|Ds]).

read_decl([rw(from)|Toks], Eqs, Eqs) :- !, import_decl(Toks, _).
read_decl(Decl, Eqs, Eqs) :- append(_, [rw(:)|_], Decl), \+ memberchk(rw(=), Decl), !.
read_decl([name(N)|Rest], Eqs, [N-eq(Pats, Body)|Eqs]) :-
    append(PatToks, [rw(=)|BodyToks], Rest), !,
    (   phrase(pats(Pats), PatToks), phrase(t_equiv(Body), BodyToks)
    ->  true
    ;   fragment_error(specs_equation(N))
    ).
read_decl(_, _, _) :- fragment_error(specs_declaration).

% zero, suc, pos and negsuc, in a pattern, and zero, suc and negsuc in a body,
% must be imported from their module: without the import, AnTT would read the
% pattern as a binder, or the name as unbound. (pos is in the .rt prelude, so a
% body may use it unimported, as the fold specs always have.) foldl and foldr,
% which no prelude has, must be imported from std.List.
check_specs_names(Eqs, Imports) :-
    forall(( member(_-eq(_, Body), Eqs),
             member(N, [foldl, foldr]),
             term_names(Body, Ns), memberchk(N, Ns) ),
           (   memberchk('import'('std.List', N), Imports)
           ->  true
           ;   fragment_error(not_imported(N))
           )),
    forall(( member(_-eq(Pats, Body), Eqs),
             (   member(P, Pats), P = ctor(C, _)
             ;   specs_only_name(C), term_names(Body, Ns), memberchk(C, Ns)
             ) ),
           (   specs_ctor(C, _, M), memberchk('import'(M, C), Imports)
           ->  true
           ;   fragment_error(not_imported(C))
           )).

term_names(n(N), [N]) :- !.
term_names(T, Ns) :-
    compound(T), T \= num(_), T \= param(_), T \= spec(_), !,
    T =.. [_|Args],
    foldl([A, N0, N]>>(term_names(A, NA), append(N0, NA, N)), Args, [], Ns).
term_names(_, []).

%% specs_imports(+Text, -Imports): every `from M use N, ...` line as
%  import(M, N). A line of another form, or a name imported from two
%  modules, is refused.
specs_imports(Text, Imports) :-
    (   catch(antt_tokens(file, Text, Toks0), _, fail), is_list(Toks0)
    ->  true
    ;   fragment_error(specs_lex)
    ),
    resolved_kinds(Text, Toks0, Toks),
    split_decls(Toks, Decls),
    decls_imports(Decls, Imports).

% The imports of a specs file's declarations; a name imported from two
% modules is refused. specs_defs/2 resolves constructors through this too.
decls_imports(Decls, Imports) :-
    findall(Is, ( member([rw(from)|D], Decls), import_decl(D, Is) ), Iss),
    append(Iss, Imports),
    (   member('import'(M1, N), Imports), member('import'(M2, N), Imports), M1 \== M2
    ->  fragment_error(ambiguous_import(N))
    ;   true
    ).

%% specs_signatures(+Text, -Sigs): each `[pub] Name : Type` declaration as
%  sig(Name, TypeTokens), the type as the lexer's token kinds.
specs_signatures(Text, Sigs) :-
    (   catch(antt_tokens(file, Text, Toks0), _, fail), is_list(Toks0)
    ->  true
    ;   fragment_error(specs_lex)
    ),
    resolved_kinds(Text, Toks0, Toks),
    split_decls(Toks, Decls),
    findall(sig(N, Ty),
            ( member(D0, Decls),
              ( D0 = [rw(pub)|D] -> true ; D = D0 ),
              D = [name(N), rw(:)|Ty], \+ memberchk(rw(=), Ty) ),
            Sigs).

import_decl(Toks, Imports) :-
    (   Toks = [Mod, rw(use)|NameToks],
        ( Mod = qname(M) ; Mod = name(M) ),
        phrase(import_names(Ns), NameToks)
    ->  findall('import'(M, N), member(N, Ns), Imports)
    ;   fragment_error(specs_import)
    ).

import_names([N|Ns]) --> [name(N)], ( [p(',')] -> import_names(Ns) ; { Ns = [] } ).

pats([P|Ps]) --> pat(P), !, pats(Ps).
pats([]) --> [].
pat(nil) --> [name('[]')], !.
pat(num(I)) --> [num(I, _)], !.
pat(ctor(zero, [])) --> [name(zero)], !.
pat(ctor(C, [X])) --> [p('(')], [name(C)], { specs_ctor(C, 1, _) }, pat_name(X), [p(')')], !.
pat(cons(X, Xs)) --> [p('(')], pat_name(X), [name('∷')], pat_name(Xs), [p(')')], !.
pat(var(X)) --> pat_name(X).

% A binder may not be named zero: the reader takes `zero` for the constructor,
% so it can't also be a binder. (A binder named pos, suc or negsuc stays a
% binder to the reader, as before: those constructors take an argument, and
% the rewrite check refuses a binder that hides pos.)
pat_name(X) --> [name(X)], { plain_name(X), X \== zero }, !.
pat_name('_') --> [rw('_')].

%% ============================================================
%% AnTT fragment: evaluation
%% ============================================================

% Values: integers, lists, true/false for propositions, and closures
% clo(X, Body, Env), prim(Name, Arity, ArgsSoFar).

%% eval_contract(+Specs, +Fn, +Args, +Which, -Holds)
%  Which is requires or ensures(Result). A missing contract holds.
%  Holds is true or false.
eval_contract(Specs, fn(_, Params, Req, Ens, _), Args, Which, Holds) :-
    (   Which == requires -> Text = Req, Extra = []
    ;   Which = ensures(Result) -> Text = Ens, Extra = [result=Result]
    ),
    (   Text == none
    ->  Holds = true
    ;   antt_term(Text, Term),
        (   specs_only_name(N), term_names(Term, Ns), memberchk(N, Ns)
        ->  fragment_error(not_in_prelude(N))
        ;   true
        ),
        findall(P=A, nth1_pair(Params, Args, P, _, A), ParamEnv),
        findall(P=A, nth1_pair(Params, Args, P, slice(_), A), NowEnv),
        append([Extra, ParamEnv, [now(NowEnv)]], Env),
        spec_fuel(Fuel),
        b_setval(rattle_spec_fuel, Fuel),
        catch(eval_antt(Term, Specs, Env, V), rattle_out_of_fuel,
              fragment_error(contract_out_of_fuel)),
        (   memberchk(V, [true, false]) -> Holds = V ; fragment_error(contract_not_a_proposition(V)) )
    ).

nth1_pair(Params, Args, P, T, A) :- nth1(I, Params, param(P, T)), nth1(I, Args, A).

eval_antt(num(I), _, _, I).
eval_antt(param(P), _, Env, V) :-
    memberchk(now(Ps), Env),
    ( memberchk(P=V, Ps) -> true ; fragment_error(now_of_non_reference(P)) ).
eval_antt(n(N), Specs, Env, V) :-
    (   memberchk(N=V0, Env) -> V = V0
    ;   builtin(N, V0) -> V = V0
    ;   memberchk(N-_, Specs) -> spec_value(N, Specs, V)
    ;   fragment_error(unknown_name(N))
    ).
eval_antt(spec(N), Specs, _, V) :-
    ( memberchk(N-_, Specs) -> spec_value(N, Specs, V) ; fragment_error(unknown_spec(N)) ).
eval_antt(lam(X, B), _, Env, clo(X, B, Env)).
eval_antt(app(F, A), Specs, Env, V) :-
    eval_antt(F, Specs, Env, FV), eval_antt(A, Specs, Env, AV), apply_value(FV, AV, Specs, V).
eval_antt(bin(Op, L, R), Specs, Env, V) :-
    eval_antt(L, Specs, Env, A), eval_antt(R, Specs, Env, B), binop(Op, A, B, V).

builtin(foldl, prim(foldl, 3, [])).
builtin(foldr, prim(foldr, 3, [])).
builtin('Fits', prim(fits, 2, [])).
builtin('[]', []).
builtin(pos, prim(pos, 1, [])).
builtin(zero, 0).
builtin(suc, prim(suc, 1, [])).
builtin(negsuc, prim(negsuc, 1, [])).

spec_fuel(10000).

spec_value(N, Specs, prim(spec(N), Arity, [])) :-
    memberchk(N-[eq(Pats, _)|_], Specs), length(Pats, Arity).

apply_value(clo(X, B, Env), A, Specs, V) :- !, eval_antt(B, Specs, [X=A|Env], V).
apply_value(prim(P, Arity, Args0), A, Specs, V) :- !,
    append(Args0, [A], Args),
    (   length(Args, Arity) -> call_prim(P, Args, Specs, V) ; V = prim(P, Arity, Args) ).
apply_value(F, _, _, _) :- fragment_error(not_a_function(F)).

call_prim(foldl, [F, Z, L], Specs, V) :- !,
    ( is_list(L) -> true ; fragment_error(foldl_over(L)) ),
    foldl(fold_step(F, Specs), L, Z, V).
call_prim(foldr, [F, Z, L], Specs, V) :- !,
    ( is_list(L) -> true ; fragment_error(foldr_over(L)) ),
    reverse(L, R),
    foldl(foldr_step(F, Specs), R, Z, V).
call_prim(pos, [N], _, V) :- !,
    ( integer(N), N >= 0 -> V = N ; fragment_error(pos_of(N)) ).
call_prim(suc, [N], _, V) :- !,
    ( integer(N), N >= 0 -> V is N + 1 ; fragment_error(suc_of(N)) ).
call_prim(negsuc, [N], _, V) :- !,
    ( integer(N), N >= 0 -> V is -N - 1 ; fragment_error(negsuc_of(N)) ).
call_prim(fits, [Bits, N], _, V) :- !,
    ( integer(Bits), integer(N) -> true ; fragment_error(fits_arguments) ),
    Least is -(1 << (Bits-1)), Greatest is (1 << (Bits-1)) - 1,
    ( N >= Least, N =< Greatest -> V = true ; V = false ).
call_prim(spec(N), Args, Specs, V) :-
    b_getval(rattle_spec_fuel, F0),
    (   F0 =< 0 -> throw(rattle_out_of_fuel) ; F is F0 - 1, b_setval(rattle_spec_fuel, F) ),
    memberchk(N-Eqs, Specs),
    (   member(eq(Pats, Body), Eqs), match_pats(Pats, Args, [], Env)
    ->  eval_antt(Body, Specs, Env, V)
    ;   fragment_error(no_equation_matches(N))
    ).

fold_step(F, Specs, X, Acc0, Acc) :-
    apply_value(F, Acc0, Specs, G), apply_value(G, X, Specs, Acc).

% foldr f z (x ∷ xs) = f x (foldr f z xs): the item first, then the fold of
% the rest, so walking the reversed list gives f x1 (f x2 (... (f xn z))).
foldr_step(F, Specs, X, Acc0, Acc) :-
    apply_value(F, X, Specs, G), apply_value(G, Acc0, Specs, Acc).

match_pats([], [], Env, Env).
match_pats([P|Ps], [A|As], Env0, Env) :- match_pat(P, A, Env0, Env1), match_pats(Ps, As, Env1, Env).

match_pat(var('_'), _, Env, Env) :- !.
match_pat(var(X), A, Env, [X=A|Env]).
match_pat(nil, [], Env, Env).
match_pat(num(I), I, Env, Env).
match_pat(ctor(zero, []), 0, Env, Env).
match_pat(ctor(suc, [X]), I, Env0, Env) :- integer(I), I > 0, K is I - 1, match_pat(var(X), K, Env0, Env).
match_pat(ctor(pos, [X]), I, Env0, Env) :- integer(I), I >= 0, match_pat(var(X), I, Env0, Env).
match_pat(ctor(negsuc, [X]), I, Env0, Env) :- integer(I), I < 0, K is -I - 1, match_pat(var(X), K, Env0, Env).
match_pat(cons(X, Xs), [H|T], Env0, Env) :-
    match_pat(var(X), H, Env0, Env1), match_pat(var(Xs), T, Env1, Env).

binop(plus, A, B, V) :- integer(A), integer(B), !, V is A + B.
binop(minus, A, B, V) :- integer(A), integer(B), !, V is A - B.
binop(times, A, B, V) :- integer(A), integer(B), !, V is A * B.
binop(le, A, B, V) :- integer(A), integer(B), !, ( A =< B -> V = true ; V = false ).
binop(cons, A, B, [A|B]) :- is_list(B), !.
binop(both, A, B, V) :- memberchk(A, [true, false]), memberchk(B, [true, false]), !,
    ( A == true, B == true -> V = true ; V = false ).
binop(equiv, A, B, V) :- \+ is_function_value(A), \+ is_function_value(B), !,
    ( A == B -> V = true ; V = false ).
binop(Op, _, _, _) :- fragment_error(operands(Op)).

is_function_value(clo(_, _, _)).
is_function_value(prim(_, _, _)).
