:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% wam_elixir_utils.pl - Shared utilities for WAM-to-Elixir transpilation

:- module(wam_elixir_utils, [
    reg_id/2,       % +Reg, -Id
    clean_comma/2,  % +String, -CleanString
    is_label_part/1, % +String
    camel_case/2,   % +String, -CamelString
    parse_arity/2,  % +Functor, -Arity
    elixir_scope_cuts/4  % +Pred/Arity, +WamText, +Options, -Text
]).

:- use_module(library(lists)).
:- use_module(library(option)).

%% elixir_scope_cuts(+Pred/Arity, +WamText, +Options, -Text) is det.
%  Name the choice point that each if-then-else, negation and once/1 commits
%  to: the one its own try_me_else pushed. The commit becomes
%      cut_to_guard L         drop that choice point and all newer ones
%      cut_above_guard L      drop the newer ones only (a cut in a condition)
%  where L is the label of that try_me_else. Every other `!` stays
%  `builtin_call !/0`, the cut of the clause.
%
%  Callers compile the WAM text, in either mode of the shared compiler.
%  Compile with ite_use_y_level(true), and pass it in Options as well:
%    - ite_use_y_level(true): the commit is `cut Yn`, tied to its try_me_else
%      by `get_level Yn` (removed here).
%    - legacy: the commit is `cut_ite`, and `\+ G` comes as
%      ((G, !, fail) ; true) with the clause's cut, which would also drop the
%      clause's other choice points and its next clauses. Here it is a
%      negation, with a local cut. The text of a clause that spells the
%      pattern out is the same, so that is an error, and so is a predicate
%      whose clauses are not there to look in, unless Options has
%      legacy_negation(true): the text comes from \+ only.
elixir_scope_cuts(PredArity, WamText, Options, Text) :-
    split_string(WamText, "\n", "", Lines),
    maplist([Line, l(Tokens, Line)]>>elixir_line_tokens(Line, Tokens), Lines, Toks),
    (   ( option(ite_use_y_level(true), Options)
        ; member(l(["get_level"|_], _), Toks)
        )
    ->  Mode = y_level
    ;   Mode = legacy
    ),
    scope_cut_lines(Toks, Mode, [], [], OutLines0),
    (   selectchk(legacy_negation, OutLines0, _)
    ->  ( option(legacy_negation(true), Options) -> true ; check_legacy_negation(PredArity) ),
        exclude(==(legacy_negation), OutLines0, OutLines)
    ;   OutLines = OutLines0
    ),
    atomic_list_concat(OutLines, '\n', Text0),
    atom_string(Text0, Text).

elixir_line_tokens(Line, Tokens) :-
    split_string(Line, " \t,", " \t,", Tokens0),
    exclude(==(""), Tokens0, Tokens).

% Open: the labels of the try_me_else/retry_me_else whose alternative has not
% started yet, innermost first. Levels: Yn-cut_to_guard(L) or the like.
scope_cut_lines([], _, _, _, []).
scope_cut_lines([l(["get_level", Yn], _)|Rest], Mode, Open, Levels, Out) :- !,
    (   next_instr(Rest, ["try_me_else", L])
    ->  Cut = "cut_to_guard"-L
    ;   Open = [L|_], Cut = "cut_above_guard"-L
    ),
    scope_cut_lines(Rest, Mode, Open, [Yn-Cut|Levels], Out).
scope_cut_lines([l(["cut", Yn], _)|Rest], Mode, Open, Levels, [Line|Out]) :- !,
    memberchk(Yn-(Op-L), Levels),
    format(string(Line), "    ~w ~w", [Op, L]),
    scope_cut_lines(Rest, Mode, Open, Levels, Out).
scope_cut_lines([l(["cut_ite"], _)|Rest], Mode, [L|Open], Levels, [Line|Out]) :- !,
    format(string(Line), "    cut_to_guard ~w", [L]),
    scope_cut_lines(Rest, Mode, [L|Open], Levels, Out).
scope_cut_lines([l(["builtin_call", "!/0"|_], _)|Rest], legacy, [L|Open], Levels,
                [legacy_negation, Line|Out]) :-
    legacy_negation_tail(Rest, L),
    !,
    format(string(Line), "    cut_to_guard ~w", [L]),
    scope_cut_lines(Rest, legacy, [L|Open], Levels, Out).
scope_cut_lines([l(Tokens, Line)|Rest], Mode, Open, Levels, [Line|Out]) :-
    (   ( Tokens = ["try_me_else", L] ; Tokens = ["retry_me_else", L] )
    ->  Open1 = [L|Open]
    ;   Tokens = [Label], string_concat(L, ":", Label), selectchk(L, Open, Open1)
    ->  true
    ;   Open1 = Open
    ),
    scope_cut_lines(Rest, Mode, Open1, Levels, Out).

next_instr([l([], _)|Rest], Tokens) :- !, next_instr(Rest, Tokens).
next_instr([l(Tokens, _)|_], Tokens).

%% check_legacy_negation(+Pred/Arity)
%  The legacy text of this predicate has a cut that is a negation's or the
%  clause's. Look in its clauses which one it is.
check_legacy_negation(Pred/Arity) :-
    functor(Head, Pred, Arity),
    findall(Body, ( current_module(M),
                    current_predicate(M:Pred/Arity),
                    \+ predicate_property(M:Head, imported_from(_)),
                    catch(clause(M:Head, Body), _, fail) ), Bodies),
    (   ( Bodies == [] ; member(Body, Bodies), spells_out_negation(Body) )
    ->  throw(error(wam_elixir_ambiguous_cut(Pred/Arity),
                    context(elixir_scope_cuts/4,
                            'compile this predicate with ite_use_y_level(true), or pass \c
legacy_negation(true) if its (G, !, fail ; true) comes from a negation')))
    ;   true
    ).

spells_out_negation(Goal) :- var(Goal), !, fail.
spells_out_negation((A ; True)) :- True == true, conjuncts(A, Gs), append(_, [C, F], Gs),
    C == !, F == fail, !.
spells_out_negation(Goal) :-
    compound(Goal), arg(_, Goal, Arg), spells_out_negation(Arg), !.

conjuncts(G, [G]) :- var(G), !.
conjuncts((A, B), Gs) :- !, conjuncts(A, As), conjuncts(B, Bs), append(As, Bs, Gs).
conjuncts(G, [G]).

%% legacy_negation_tail(+LinesAfterCut, +ElseLabel) is semidet.
%  fail ; jump Cont ; Else: trust_me ; true ; Cont:
legacy_negation_tail(Rest, Else) :-
    exclude([l([], _)]>>true, Rest, Lines),
    string_concat(Else, ":", ElseTok),
    Lines = [l(["builtin_call", "fail/0"|_], _), l(["jump", Cont], _), l([ElseTok], _),
             l(["trust_me"], _), l(["builtin_call", "true/0"|_], _), l([ContTok], _)|_],
    string_concat(Cont, ":", ContTok).

%% is_label_part(+String)
% True if the string is a WAM label (ends in ':' and is not a comment).
is_label_part(Str) :-
    sub_string(Str, _, 1, 0, ":"),
    \+ sub_string(Str, 0, 1, _, "%").

%% camel_case(+String, -CamelString)
%  Converts snake_case to CamelCase for Elixir module names.
camel_case(Str, Camel) :-
    atom_string(Str, S),
    split_string(S, "_/", "_/", Parts),
    include([P]>>(P \= "" , P \= "_", P \= "/"), Parts, FinalParts),
    maplist(capitalize_string, FinalParts, Caps),
    atomic_list_concat(Caps, Camel).

capitalize_string("", "") :- !.
capitalize_string(Str, Cap) :-
    string_chars(Str, [First|Rest]),
    upcase_atom(First, UpFirst),
    string_chars(Cap, [UpFirst|Rest]).

%% reg_id(+Reg, -Id)
% Maps string/atom WAM register names to integer IDs for Elixir.
% Each register bank gets its own integer range to avoid aliasing:
%   A1..A99 -> 1..99     (argument registers, callee-visible)
%   X1..X99 -> 101..199  (temporary registers, clause-local)
%   Y1..Y99 -> 201..299  (permanent registers, environment-local)
% A and X must be in distinct ranges because the WAM compiler freely
% emits instructions like `get_variable X3, A1` while A3 is still live —
% if both mapped to id 3 the store would clobber A3 before the next A3
% read. Matches the Haskell target's reg_name_to_int convention.
reg_id(Reg, Id) :-
    (atom(Reg) -> RegAtom = Reg ; atom_string(RegAtom, Reg)),
    (   sub_atom(RegAtom, 0, 1, _, 'A') -> sub_atom(RegAtom, 1, _, 0, Num), atom_number(Num, Id)
    ;   sub_atom(RegAtom, 0, 1, _, 'X') -> sub_atom(RegAtom, 1, _, 0, Num), atom_number(Num, N), Id is N + 100
    ;   sub_atom(RegAtom, 0, 1, _, 'Y') -> sub_atom(RegAtom, 1, _, 0, Num), atom_number(Num, N), Id is N + 200
    ;   Id = Reg
    ).

%% clean_comma(+String, -CleanString)
clean_comma(S, Clean) :-
    (   sub_string(S, _, 1, 0, ",")
    ->  sub_string(S, 0, _, 1, Clean)
    ;   Clean = S
    ).

%% parse_arity(+Functor, -Arity)
%  Extracts the integer arity from a "name/arity" functor string.
%  Falls back to 0 for malformed or arity-less functors. Matches the
%  semantics of the generated Elixir parse_functor_arity/1 exactly so
%  codegen-time pre-computation gives the same result as runtime parse.
parse_arity(Functor, Arity) :-
    (   split_string(Functor, "/", "", [_, ArityStr]),
        catch(number_string(Arity, ArityStr), _, false)
    ->  true
    ;   Arity = 0
    ).
