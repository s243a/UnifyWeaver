:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The same grammar over numbered word positions (section 4.5 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md).
%
% A DCG passes the rest of the word list along. A row compiler has no lists:
% it has tables of integers. So each rule of bounded_grammar_rules.pl is
% translated into a clause that passes row numbers instead:
%
%   np(T, N) --> determiner(D), adjectives(As), ...
%   np(I, L, T, N) :- determiner(I, J, D), adjectives(J, K, As), ...
%
%   [W]      becomes  tok(I, W), next(I, J)
%
% The rules are read from grammar_rule/1, so there is no second copy to keep
% in step. This runs in SWI-Prolog only. Nothing here is compiled for a GPU:
% the clauses still build trees, which today's row compiler doesn't take.

:- module(indexed_grammar, [
    indexed_clause/2,       % indexed_clause(+Rule, -Clause)
    indexed_answers/2,      % indexed_answers(+Sentences, -Answers)
    show_indexed_grammar/0
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module(bounded_grammar_rules, [grammar_rule/1, agrees/3]).

% ---------------------------------------------------------------------------
% Translation
% ---------------------------------------------------------------------------

%% indexed_clause(+Rule, -Clause) is det.
%  Only the plain parts of DCG notation are accepted: sequence, [], one word
%  in brackets, a rule name, and a known test in braces. Cuts, negation,
%  choices inside a body and anything else raise an error.
indexed_clause((Head --> Body), Clause) :-
    must_be(callable, Head),
    (   Head = (_, _)
    ->  domain_error(indexed_grammar_head, Head)
    ;   true
    ),
    add_positions(Head, I, J, NewHead),
    indexed_body(Body, I, J, Goals),
    (   Goals == []
    ->  Clause = NewHead
    ;   goals_body(Goals, NewBody),
        Clause = (NewHead :- NewBody)
    ).

indexed_body(Body, _, _, _) :-
    var(Body),
    !,
    instantiation_error(Body).
indexed_body((A, B), I, J, Goals) :-
    !,
    indexed_body(A, I, K, GoalsA),
    indexed_body(B, K, J, GoalsB),
    append(GoalsA, GoalsB, Goals).
indexed_body([], I, I, []) :- !.
indexed_body([Word], I, J, [tok(I, Word), next(I, J)]) :- !.
indexed_body({Test}, I, I, [Test]) :-
    known_test(Test),
    !.
indexed_body(Rule, I, J, [Goal]) :-
    callable(Rule),
    functor(Rule, Name, Arity),
    grammar_rule((Other --> _)),
    functor(Other, Name, Arity),
    !,
    add_positions(Rule, I, J, Goal).
indexed_body(Body, _, _, _) :-
    domain_error(indexed_grammar_body, Body).

known_test(Test) :-
    nonvar(Test),
    memberchk(Test, [agrees(_, _, _), member(_, _), memberchk(_, _)]).

add_positions(Term, I, J, Goal) :-
    Term =.. [Name | Args],
    Goal =.. [Name, I, J | Args].

goals_body([Goal], Goal) :- !.
goals_body([Goal | Goals], (Goal, Body)) :-
    goals_body(Goals, Body).

% Compile the translated grammar into this module.
:- dynamic tok/2, next/2, end_row/1.

term_expansion(translated_grammar, Clauses) :-
    findall(Clause, ( grammar_rule(Rule), indexed_clause(Rule, Clause) ), Clauses).

translated_grammar.

% ---------------------------------------------------------------------------
% Running it
% ---------------------------------------------------------------------------

%% indexed_answers(+Sentences, -Answers) is det.
%  Sentences are lists from bounded_grammar:classify/3. All of them go into
%  one table, each ending in a row of its own, as a batch would on a device.
%  Answers has one answer(Trees, Names) per sentence: every derivation, and
%  every unsupported construction that a rule recognises.
indexed_answers(Sentences, Answers) :-
    setup_call_cleanup(
        load_rows(Sentences, 1, Starts),
        maplist(answer_from, Starts, Answers),
        clear_rows).

answer_from(Start, answer(Trees, Names)) :-
    findall(Tree, ( sentence(Start, End, Tree), end_row(End) ), Trees),
    findall(Name, ( unsupported(Start, End, Name), end_row(End) ), Names).

load_rows([], _, []).
load_rows([Tokens | Sentences], Row, [Row | Starts]) :-
    forall(nth0(N, Tokens, Token),
           ( I is Row + N,
             J is I + 1,
             assertz(tok(I, Token)),
             assertz(next(I, J)) )),
    length(Tokens, Length),
    End is Row + Length,
    assertz(end_row(End)),
    Next is End + 1,
    load_rows(Sentences, Next, Starts).

clear_rows :-
    retractall(tok(_, _)),
    retractall(next(_, _)),
    retractall(end_row(_)).

%% show_indexed_grammar is det.
%  Print the translated clauses.
show_indexed_grammar :-
    forall(( grammar_rule(Rule), indexed_clause(Rule, Clause) ),
           portray_clause(Clause)).
