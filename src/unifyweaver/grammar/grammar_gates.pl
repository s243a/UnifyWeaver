:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Rule gates (docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md, section
% 5.5): what a weighted chart has to know about the grammar.
%
% A gate says how far to trust a rule. It is a number from 0 to 1, and a
% reading weighs the product of the gates of the rules it uses, once for each
% use. Python's wam_circuit_py/grammar_gates.py holds the numbers and adds the
% readings up. This file gives it
%
%   - the gated rules, the groups (microtheories) each belongs to, and which
%     group implies which;
%   - the chart, with the same symbols as the exact kernel, so that one tree is
%     one reading here as well, however many derivations it has;
%   - for every phrase, which clauses contain it: `relative` (it stands inside
%     a relative clause) and `purpose` (inside what someone intends to do).
%     These are the places where bounded_grammar.pl calls an event `described`
%     or `intended`, read off the shape of the tree that a rule builds;
%   - the logical type of each noun, and which role it fills in a rule.
%
% A gate never decides what a sentence's status is. That stays with the rules.

:- module(grammar_gates, [
    grammar_gate_tables/2,      % grammar_gate_tables(+Options, -Tables)
    grammar_gate_readings/3,    % grammar_gate_readings(+Inputs, +Options, -Readings)
    tree_uses/3,                % tree_uses(+Tree, +Options, -Uses)
    gated_rule/2,               % gated_rule(?Name, ?Groups)
    group_implies/3,            % group_implies(?Group, ?Parent, ?How)
    logical_type/2              % logical_type(?Lemma, ?Type)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(option)).
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(grammar_productions).
:- use_module(grammar_chart).
:- use_module(bounded_grammar, [parse_sentence/3]).

%% gated_rule(?Name, ?Groups)
%  The rules that have a gate: the sentence patterns, and the kinds of relative
%  clause. How a noun phrase is put together has none. Groups are the
%  microtheories that hold the rule directly, set by hand. A rule may be in
%  several, and one may hold a sentence pattern and the relative clause that
%  says the same thing.
gated_rule(transitive,         [acts_on]).
gated_rule(passive,            [passive_voice]).
gated_rule(motion,             [travel]).
gated_rule(motion_purpose,     [intention]).
gated_rule(rel_transitive,     [acts_on, relative_clause]).
gated_rule(rel_motion,         [travel, relative_clause]).
gated_rule(rel_motion_purpose, [intention, relative_clause]).
gated_rule(rel_passive,        [passive_voice, relative_clause]).
gated_rule(rel_object,         [acts_on, relative_clause]).

%% group_implies(?Group, ?Parent, ?How)
%  Inheritance between microtheories, as implication: what is in Group is in
%  Parent as well, and inherits Parent's importance. How is
%    hard         always. It holds for scope too: with Parent switched off,
%                 Group is off as well. Training can't move it.
%    soft(S)      to a degree that is a gate of its own, trained from S, with
%                 0 < S < 1. It says nothing about scope.
%  The option implies([implies(Group, Parent, How), ...]) adds to these, and
%  replaces the one between the same two. How = none takes one out.
group_implies(passive_voice, acts_on, hard).        % every passive here has someone acting on something
group_implies(intention,     travel,  soft(0.5)).   % here one travels in order to do it; elsewhere not always

implications(Options, Implications) :-
    option(implies(Own), Options, []),
    must_be(list, Own),
    findall(implies(A, B, How),
            (   member(implies(A, B, How), Own), How \== none
            ;   group_implies(A, B, How), \+ memberchk(implies(A, B, _), Own)
            ),
            Implications0),
    sort(Implications0, Implications),
    forall(member(I, Own), ( valid_implication(I) -> true ; domain_error(implication, I) )),
    findall(A-B, member(implies(A, B, _), Implications), Edges),
    ( is_set(Edges) -> true ; domain_error(one_implication_for_each_pair, Own) ),
    forall(member(A-_, Edges), ( leads_to(Edges, A, A) -> domain_error(implications_without_a_cycle, A) ; true )).

valid_implication(implies(A, B, How)) :-
    atom(A), atom(B), A \== B, nonvar(How),
    ( memberchk(How, [hard, none]) -> true ; How = soft(S), number(S), S > 0, S < 1 ).

leads_to(Edges, A, B) :- reached([A], Edges, [], Found), memberchk(B, Found).

reached([], _, Found, Found).
reached([A | As], Edges, Found0, Found) :-
    findall(B, ( member(A-B, Edges), \+ memberchk(B, Found0) ), Bs0),
    sort(Bs0, Bs),
    append(Bs, Found0, Found1),
    append(Bs, As, Next),
    reached(Next, Edges, Found1, Found).

%% logical_type(?Lemma, ?Type)
%  What kind of thing a noun names. A noun that isn't here is `other`, and the
%  option types([Lemma-Type, ...]) adds to the table or overrules it.
logical_type(cat, animate).
logical_type(dog, animate).
logical_type(sheep, animate).
logical_type(giant, animate).
logical_type(store, place).
logical_type(smoke, thing).
logical_type(light, thing).
logical_type(saw, thing).
logical_type(axe, thing).
logical_type(wood, substance).
logical_type(milk, substance).

types([animate, place, thing, substance, other]).
clause_kinds([relative, purpose]).
roles([agent, theme, destination, goal]).

type_of(Options, Lemma, Type) :-
    option(types(Own), Options, []),
    (   memberchk(Lemma-T, Own) -> true
    ;   logical_type(Lemma, T) -> true
    ;   T = other
    ),
    types(Types),
    ( memberchk(T, Types) -> Type = T ; domain_error(logical_type, T) ).

% ---------------------------------------------------------------------------
% The chart
% ---------------------------------------------------------------------------

%% grammar_gate_tables(+Options, -Tables) is det.
%  Options are those of grammar_chart_lower/2, types/1 and implies/1. Tables is a dict:
%    rules      [{name, groups}], the gated rules of this grammar
%    implies    [Group, Parent, Start], where Start is null for a hard one
%    needs      [Group, Parent, ...], all that Group hard-implies in any steps
%    groups, types, clauses, roles    the names, in order
%    words      how many word numbers there are, the room in the table
%    root       the symbol of a whole sentence
%    symbols    one per symbol, {id, min, max} with
%                 word: [[Word, Type, Count], ...], or
%                 alternatives: [{rule, out, roles, vars, parts}, ...]
%  A part is {symbol, var, inside}: the clauses that it stands inside, beyond
%  those around the whole phrase. `var` numbers the noun types that an
%  alternative speaks of, from 0. Two parts with one number have the same
%  type: the noun before "that" is what the gap in the clause stands for.
%  `out` is the type that the phrase itself has, and `roles` says what each
%  type does in the gated rule. Names that don't apply are null.
grammar_gate_tables(Options, Tables) :-
    with_grammar(Options, gate_tables(Options, Tables)).

gate_tables(Options, Tables) :-
    Sentence = nt(sentence/1),
    keys_of(Sentence, Keys),
    key_values(tree, Sentence, Keys, Sets),
    grammar_chart:child_symbol(tree, child(Sentence, Keys, Sets), Root),
    grammar_chart:find_spans,
    findall(Id, grammar_chart:symbol(_, Id), Ids0),
    sort(Ids0, Ids),
    maplist(symbol_dict(Options), Ids, Symbols),
    findall(Name, ( clause_rule(NT, _, Head, _), gate_name(NT, Head, Name) ), Names0),
    sort(Names0, Here),
    forall(member(Name, Here), ( gated_rule(Name, _) -> true ; refuse(no_gate_for(Name)) )),
    findall(_{name:Name, groups:Groups}, ( gated_rule(Name, Groups), memberchk(Name, Here) ), Rules),
    implications(Options, Implications0),
    findall(G, ( member(R, Rules), member(G, R.groups) ), Direct),
    findall(A-B, member(implies(A, B, _), Implications0), Edges),
    reached(Direct, Edges, [], Inherited),
    append(Direct, Inherited, Gs),
    sort(Gs, Groups1),
    findall(implies(A, B, How), ( member(implies(A, B, How), Implications0), memberchk(A, Groups1) ), Implications),
    findall([A, B, S], ( member(implies(A, B, How), Implications), ( How = soft(S) -> true ; S = null ) ), Arrows),
    findall(A-B, member(implies(A, B, hard), Implications), Hard),
    findall([G | Needs], ( member(G, Groups1), reached([G], Hard, [], Needs0), sort(Needs0, Needs) ), Needed),
    types(Types), clause_kinds(Clauses), roles(Roles),
    grammar_chart:last_word(Words),
    Tables = _{rules:Rules, groups:Groups1, implies:Arrows, needs:Needed, types:Types, clauses:Clauses, roles:Roles,
               words:Words, root:Root, symbols:Symbols}.

symbol_dict(Options, Id, Dict) :-
    grammar_chart:symbol(Symbol, Id),
    grammar_chart:span(Id, Min, Max),
    (   Symbol =.. [_, word(_) | _]
    ->  grammar_chart:last_word(Count),
        ( Symbol = rows(_, Keys) -> Spec = rows(Keys) ; Spec = Symbol ),
        findall([W, T, N],
                ( between(1, Count, W), grammar_chart:groups(Spec, W, Rows), Rows \== [],
                  findall(T0, ( member(Row, Rows), row_type(Options, W, Row, T0) ), Ts),
                  msort(Ts, Sorted), clumped(Sorted, Pairs), member(T-N, Pairs) ),
                Fills),
        Dict = _{id:Id, min:Min, max:Max, word:Fills}
    ;   arg(1, Symbol, nt(NT)),
        grammar_chart:alternatives(Id, Alts),
        maplist(alternative_dict(NT), Alts, Dicts),
        Dict = _{id:Id, min:Min, max:Max, alternatives:Dicts}
    ).

row_type(Options, W, Row, T) :-
    grammar_chart:word_row(W, Row, Class),
    ( Class = noun(Lemma, _, _) -> type_of(Options, Lemma, T) ; T = null ).

alternative_dict(NT, alt(C, Symbols), _{rule:Rule, out:Out, roles:Roles, vars:Count, parts:Parts}) :-
    clause_rule(NT, C, Head, Items),
    ( gate_name(NT, Head, Name) -> Rule = Name ; Rule = null ),
    parts(Items, Parts0),
    type_variables(NT, Head, Parts0, PartTypes, Own, Filled),
    term_variables(PartTypes-Own-Filled, Vars),
    length(Vars, Count),
    numbered(Vars, Own, Out),
    findall([Role, N], ( member(Role-V, Filled), numbered(Vars, V, N) ), Roles),
    maplist(part_dict(Head, Vars), Parts0, PartTypes, Symbols, Parts).

part_dict(Head, Vars, Part, Type, Symbol-_, _{symbol:Symbol, var:N, inside:Inside}) :-
    numbered(Vars, Type, N),
    findall(Kind, stands_inside(Head, Part, Kind), Inside).

numbered(_, V, null) :- nonvar(V), !.
numbered(Vars, V, N) :- nth0(N, Vars, V1), V1 == V, !.

% The rule's name in gated_rule/2. Fails for a rule without a gate.
gate_name(sentence/1, sentence(Tree), Name) :- functor(Tree, Name, _).
gate_name(clause/2, clause(Clause, _), Name) :-
    functor(Clause, Kind, _),
    ( Kind == transitive_object -> Name = rel_object ; atom_concat(rel_, Kind, Name) ).

% The tree that a part hands to its rule.
part_tree(child(_, Goal), Tree) :- tree_argument(Goal, Tree).
part_tree(leaf(_, _, _), _) :- fail.

tree_argument(Goal, Tree) :-
    functor(Goal, F, _),
    (   F == verb -> arg(3, Goal, Tree)
    ;   F == purpose -> arg(2, Goal, Tree)
    ;   F == function -> fail
    ;   compound(Goal), arg(1, Goal, Tree)
    ).

%% stands_inside(+Head, +Part, -Kind) is nondet.
%  The part's tree is found in Head's tree only inside that kind of clause.
stands_inside(Head, Part, Kind) :-
    part_tree(Part, V), var(V),
    tree_argument(Head, Tree),
    clause_kinds(Kinds),
    member(Kind, Kinds),
    once(around(Kind, Tree, V)),
    \+ outside(Kind, Tree, V).

around(Kind, T, V) :- nonvar(T), holds_clause(Kind, T, Clause), term_variables(Clause, Vs), member(X, Vs), X == V.
around(Kind, T, V) :- compound(T), arg(_, T, A), around(Kind, A, V).

outside(_, T, V) :- T == V, !.
outside(Kind, T, V) :-
    compound(T), arg(N, T, A),
    \+ ( holds_clause(Kind, T, Clause), ( Clause == T ; N > 1, Clause == A ) ),
    outside(Kind, A, V).

holds_clause(relative, rel(_, Clause), Clause).
holds_clause(purpose, intended(V, A, P), intended(V, A, P)).

% type_variables(+NT, +Head, +Parts, -PartTypes, -Own, -Filled)
% One variable per noun type that the rule speaks of, and `none` elsewhere.
type_variables(NT, Head, Parts, PartTypes, Own, Filled) :-
    (   NT == noun/3
    ->  PartTypes = [T], Own = T, Filled = []
    ;   tree_argument(Head, Tree)
    ->  rule_types(NT, Tree, Known, Own0, Filled),
        pairs_keys_values(Known, NPs, Types),
        maplist(part_type(NPs, Types), Parts, PartTypes),
        Own = Own0
    ;   maplist(=(none), PartTypes0), same_length(Parts, PartTypes0), PartTypes = PartTypes0,
        Own = none, Filled = []
    ).

part_type(NPs, Types, Part, Type) :-
    (   part_tree(Part, V), nth1(N, NPs, NP), NP == V -> nth1(N, Types, Type)
    ;   Type = none
    ).

% rule_types(+NT, +Tree, -[PartTree-Type], -Own, -[Role-Type])
rule_types(sentence/1, transitive(_, A, P), [A-X, P-Y], none, [agent-X, theme-Y]) :- !.
rule_types(sentence/1, passive(_, A, P), [A-X, P-Y], none, [agent-X, theme-Y]) :- !.
rule_types(sentence/1, motion(_, A, D), [A-X, D-Y], none, [agent-X, destination-Y]) :- !.
rule_types(sentence/1, motion_purpose(_, A, D, G), [A-X, D-Y, G-Z], none,
           [agent-X, destination-Y, goal-Z]) :- !.
rule_types(purpose/2, intended(_, _, P), [P-X], X, []) :- !.
rule_types(clause/2, transitive(_, gap, P), [P-Y], X, [agent-X, theme-Y]) :- !.
rule_types(clause/2, motion(_, gap, D), [D-Y], X, [agent-X, destination-Y]) :- !.
rule_types(clause/2, motion_purpose(_, gap, D, intended(_, gap, P)), [D-Y, P-Z], X,
           [agent-X, destination-Y, goal-Z]) :- !.
rule_types(clause/2, passive(_, A, gap), [A-Y], X, [agent-Y, theme-X]) :- !.
rule_types(clause/2, transitive_object(_, A, gap), [A-Y], X, [agent-Y, theme-X]) :- !.
rule_types(_, np(_, _, N), [N-X], X, []) :- !.
rule_types(_, rel(NP, Clause), [NP-X, Clause-X], X, []) :- !.
rule_types(_, _, [], none, []).

% ---------------------------------------------------------------------------
% The same from a finished tree, for the readings that SWI-Prolog finds. It
% shares nothing with the chart above but the table of types.
% ---------------------------------------------------------------------------

%% grammar_gate_readings(+Inputs, +Options, -Readings) is det.
%  One dict per input: status, trees (how many), and readings, one per tree
%  that parse_sentence/3 returns: {tree, uses}. A use is
%  {rule, inside, types:[[Role, Type], ...]}.
grammar_gate_readings(Inputs, Options, Readings) :-
    maplist(reading_dict(Options), Inputs, Readings).

reading_dict(Options, Input, _{status:Status, trees:Count, readings:Readings}) :-
    parse_sentence(Input, Options, result(Status0, _, Counts, Parses)),
    format(string(Status), "~w", [Status0]),
    ( Counts = counts(Count, _) -> true ; Count = 0 ),
    findall(_{tree:Text, uses:Uses},
            ( member(parse(_, Tree, _), Parses),
              format(string(Text), "~q", [Tree]),
              tree_uses(Tree, Options, Uses0),
              maplist([use(R, I, Ts), _{rule:R, inside:I, types:Pairs}]>>
                          maplist([Role-T, [Role, T]]>>true, Ts, Pairs), Uses0, Uses) ),
            Readings).

%% tree_uses(+Tree, +Options, -Uses) is det.
%  Every use of a gated rule: use(Rule, Inside, [Role-Type, ...]). A rule that
%  is used twice is there twice.
tree_uses(Tree, Options, Uses) :- phrase(main_uses(Tree, Options), Uses).

main_uses(transitive(_, A, P), O) --> use(transitive, [], [agent-A, theme-P], O), nps([A, P], [], O).
main_uses(passive(_, A, P), O) --> use(passive, [], [agent-A, theme-P], O), nps([A, P], [], O).
main_uses(motion(_, A, D), O) --> use(motion, [], [agent-A, destination-D], O), nps([A, D], [], O).
main_uses(motion_purpose(_, A, D, intended(_, _, P)), O) -->
    use(motion_purpose, [], [agent-A, destination-D, goal-P], O),
    nps([A, D], [], O), nps([P], [purpose], O).

nps([], _, _) --> [].
nps([NP | NPs], In, O) --> np_uses(NP, In, O), nps(NPs, In, O).

np_uses(np(_, _, _), _, _) --> [].
np_uses(rel(NP, Clause), In0, O) -->
    { ( memberchk(relative, In0) -> In = In0 ; In = [relative | In0] ) },
    clause_uses(Clause, NP, In, O).

clause_uses(transitive(_, gap, P), X, In, O) -->
    use(rel_transitive, In, [agent-X, theme-P], O), nps([P], In, O).
clause_uses(transitive_object(_, A, gap), X, In, O) -->
    use(rel_object, In, [agent-A, theme-X], O), nps([A], In, O).
clause_uses(passive(_, A, gap), X, In, O) -->
    use(rel_passive, In, [agent-A, theme-X], O), nps([A], In, O).
clause_uses(motion(_, gap, D), X, In, O) -->
    use(rel_motion, In, [agent-X, destination-D], O), nps([D], In, O).
clause_uses(motion_purpose(_, gap, D, intended(_, _, P)), X, In, O) -->
    use(rel_motion_purpose, In, [agent-X, destination-D, goal-P], O),
    nps([D], In, O),
    { ( memberchk(purpose, In) -> In1 = In ; append(In, [purpose], In1) ) },
    nps([P], In1, O).

use(Rule, In, Fills, Options) -->
    { findall(Role-Type, ( member(Role-NP, Fills), head_lemma(NP, Lemma), type_of(Options, Lemma, Type) ), Types) },
    [use(Rule, In, Types)].

head_lemma(rel(NP, _), Lemma) :- head_lemma(NP, Lemma).
head_lemma(np(_, _, noun(_, _, Lemma)), Lemma).
