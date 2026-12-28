:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The bounded grammar itself (step G1 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md). Every rule is
% written once, here, and used in two ways:
%
%   - SWI-Prolog compiles it as an ordinary DCG, which bounded_grammar.pl
%     runs with phrase/2 over a list of words;
%   - grammar_rule/1 keeps the rule as written, and indexed_grammar.pl
%     translates it into clauses over numbered word positions.
%
% The input is a list of token(Position, Surface, Classes), where Classes are
% the rows of the word table for that word. Only word//3 looks at a token.
% No rule mentions a content word such as "cat".

:- module(bounded_grammar_rules, [
    sentence//1,        % sentence(-Tree)
    unsupported//1,     % unsupported(-Name)
    grammar_rule/1,     % grammar_rule(?Rule)
    rule_name/2,        % rule_name(?Name, ?Kind)
    rules_in_force/2,   % rules_in_force(+Options, -Module)
    grammar_identity/2, % grammar_identity(+Options, -Identity)
    agrees/3            % agrees(+Determiner, ?Number, ?Countness)
]).

:- use_module(library(lists)).
:- use_module(library(option)).
:- use_module(library(error)).
:- use_module(library(sha)).

% Keep a copy of each rule next to its compiled form. The copies sit between
% the clauses of one predicate, so SWI's warning about that is switched off.
:- style_check(-discontiguous).
term_expansion((Head --> Body), [grammar_rule((Head --> Body)), Clause]) :-
    dcg_translate_rule((Head --> Body), Clause).

% ---------------------------------------------------------------------------
% The four sentence patterns
%
% V is the verb, A the agent, P the thing acted on, D the destination and
% G the goal of the trip.
% ---------------------------------------------------------------------------

% The cat chased the dog.
sentence(transitive(V, A, P)) -->
    np(A, _), verb(past, transitive, V), np(P, _).

% The dog was chased by the cat.
sentence(passive(V, A, P)) -->
    np(P, Number), function(be_past(Number)), verb(participle, transitive, V),
    function(by), np(A, _).

% The cat went to the store.
sentence(motion(V, A, D)) -->
    np(A, _), verb(past, motion, V), function(to_place), np(D, _).

% The cat went to the store to buy some smokes.
sentence(motion_purpose(V, A, D, G)) -->
    np(A, _), verb(past, motion, V), function(to_place), np(D, _), purpose(A, G).

% The one who intends to act is the one who travels, so A is passed in.
purpose(A, intended(V, A, P)) -->
    function(to_infinitive), verb(base, transitive, V), np(P, _).

% ---------------------------------------------------------------------------
% Noun phrases: an optional determiner, up to 2 adjectives, a noun
% ---------------------------------------------------------------------------

np(np(Det, Adjectives, Noun), Number) -->
    determiner(Det), adjectives(Adjectives), noun(Noun, Number, Countness),
    { agrees(Det, Number, Countness) }.

determiner(none) --> [].
determiner(det(I, W, Tag)) --> word(I, W, determiner(Tag)).

adjectives([]) --> [].
adjectives([A]) --> adjective(A).
adjectives([A, B]) --> adjective(A), adjective(B).

%% agrees(+Determiner, ?Number, ?Countness)
%  "a" needs one countable thing. "some", or no determiner at all, needs a
%  plural or a mass noun: "some cats", "milk", but not "some cat" or "cat".
agrees(det(_, _, definite), _, _).
agrees(det(_, _, indefinite_singular), singular, count).
agrees(det(_, _, indefinite_quantity), Number, Countness) :-
    plural_or_mass(Number, Countness).
agrees(none, Number, Countness) :-
    plural_or_mass(Number, Countness).

plural_or_mass(plural, count).
plural_or_mass(singular, mass).

% ---------------------------------------------------------------------------
% Single words
% ---------------------------------------------------------------------------

adjective(adj(I, W, Lemma)) --> word(I, W, adjective(Lemma)).
noun(noun(I, W, Lemma), Number, Countness) --> word(I, W, noun(Lemma, Number, Countness)).
verb(Form, Frame, verb(I, W, Lemma)) --> word(I, W, verb(Lemma, Form, Frame)).
function(Role) --> word(_, _, function(Role)).

word(I, W, Class) --> [token(I, W, Classes)], { member(Class, Classes) }.

% ---------------------------------------------------------------------------
% Constructions that are recognised and refused
%
% These build no tree. They exist so that the parser can say what is missing,
% and so that it doesn't call a parse list complete when the sentence also
% has a reading outside the grammar: "the cat went to cut wood" parses with
% "cut wood" as a place. If several rules fit, the first one is reported.
% ---------------------------------------------------------------------------

unsupported(second_sentence) -->
    sentence(_), function(stop), rest.

unsupported(negation) -->
    np(_, _), function(did), function(not), verb(base, transitive, _), np(_, _).

unsupported(coordination) -->
    sentence(_), function(and), sentence(_).
unsupported(coordination) -->
    sentence(_), function(and), np(_, _).
unsupported(coordination) -->
    np(_, _), function(and), np(_, _), predicate.

unsupported(relative_clause) -->
    np(_, _), function(that), predicate, predicate.
unsupported(relative_clause) -->
    sentence(_), function(that), predicate.

unsupported(with_phrase) -->
    sentence(_), function(with), np(_, _).
unsupported(with_phrase) -->
    np(_, _), function(with), np(_, _), predicate.

unsupported(agentless_passive) -->
    np(_, Number), function(be_past(Number)), verb(participle, transitive, _).

unsupported(second_destination) -->
    sentence(motion(_, _, _)), function(to_place), np(_, _).
unsupported(second_purpose) -->
    sentence(motion_purpose(_, _, _, _)), purpose(_, _).
unsupported(purpose_without_destination) -->
    np(_, _), verb(past, motion, _), purpose(_, _).
unsupported(purpose_without_motion) -->
    sentence(transitive(_, _, _)), purpose(_, _).
unsupported(purpose_without_motion) -->
    sentence(passive(_, _, _)), purpose(_, _).

unsupported(too_many_adjectives) -->
    any_sentence(Sizes), { memberchk(long, Sizes) }.

% What can follow the subject.
predicate --> verb(past, transitive, _), np(_, _).
predicate --> verb(past, motion, _), function(to_place), np(_, _).

% The four patterns again, with no limit on adjectives. Sizes says which noun
% phrases went over it.
any_sentence([A, P]) -->
    any_np(A, _), verb(past, transitive, _), any_np(P, _).
any_sentence([P, A]) -->
    any_np(P, Number), function(be_past(Number)), verb(participle, transitive, _),
    function(by), any_np(A, _).
any_sentence([A, D]) -->
    any_np(A, _), verb(past, motion, _), function(to_place), any_np(D, _).
any_sentence([A, D, P]) -->
    any_np(A, _), verb(past, motion, _), function(to_place), any_np(D, _),
    function(to_infinitive), verb(base, transitive, _), any_np(P, _).

any_np(short, Number) --> np(_, Number).
any_np(long, Number) -->
    determiner(Det), adjective(_), adjective(_), adjective(_), more_adjectives,
    noun(_, Number, Countness), { agrees(Det, Number, Countness) }.

more_adjectives --> [].
more_adjectives --> adjective(_), more_adjectives.

rest --> word(_, _, _).
rest --> word(_, _, _), rest.

% ---------------------------------------------------------------------------
% Leaving rules out
%
% A smaller grammar is the same text with some rules missing, so SWI-Prolog
% and the chart still read one source. Only whole sentence patterns and
% refused constructions have names. A rule that needs a missing one stays, and
% finds nothing there: without `motion`, a second destination isn't recognised
% either.
% ---------------------------------------------------------------------------

%% rule_name(?Name, ?Kind) is nondet.
%  The rules that can be left out. Kind is `pattern` or `refusal`.
rule_name(Name, Kind) :-
    findall(K-N, ( grammar_rule((Head --> _)), head_name(Head, N, K) ), Pairs),
    list_to_set(Pairs, Names),
    member(Kind-Name, Names).

head_name(sentence(Tree), Name, pattern) :- functor(Tree, Name, _).
head_name(unsupported(Name), Name, refusal).

%% rules_in_force(+Options, -Module) is det.
%  The module whose grammar_rule/1, sentence//1 and unsupported//1 to use:
%    rules(Module)      that one;
%    without(Names)     this one's rules but for those named. `refusals` stands
%                       for all refused constructions. At least one sentence
%                       pattern has to stay.
%    nested(true)       relative clauses are read, not refused.
%  With none of these, this module. rules/1 stands alone: a grammar of one's
%  own can change its rules itself.
rules_in_force(Options, Module) :-
    option(nested(Nested), Options, false),
    must_be(boolean, Nested),
    (   option(rules(Module0), Options)
    ->  (   ( option(without(_), Options) ; Nested == true ) -> domain_error(rules_or_without, Options)
        ;   Module = Module0
        )
    ;   left_out(Options, Names),
        ( Nested == true -> Kind = nested ; Kind = flat ),
        (   Names-Kind == []-flat -> Module = bounded_grammar_rules
        ;   changed_rules(Kind, Names, Module)
        )
    ).

% The names left out, in standard order, with `refusals` written out.
left_out(Options, Names) :-
    option(without(Names0), Options, []),
    must_be(list(atom), Names0),
    findall(N, ( member(N0, Names0), named_rules(N0, N) ), Names1),
    sort(Names1, Names).

%% grammar_identity(+Options, -Identity) is det.
%  Which grammar an answer belongs to. `complete` means complete for that
%  grammar, and its patterns and refusals are numbered by their clauses in it,
%  so numbers of one grammar mustn't be read with another. `full` for the rules
%  above, all of them, or else a dict:
%    sha256      of the rules in force, as text
%    patterns    the name of each clause of sentence//1, in order
%    refusals    the name of each clause of unsupported//1, in order
%    without     the names left out; not there for a grammar of one's own
%    nested      true, if relative clauses are read
grammar_identity(Options, Identity) :-
    rules_in_force(Options, Module),
    rules_hash(bounded_grammar_rules, Full),
    rules_hash(Module, Hash),
    (   Hash == Full
    ->  Identity = full
    ;   findall(N, ( Module:grammar_rule((sentence(T) --> _)), head_name(sentence(T), N, _) ), Ps),
        findall(N, Module:grammar_rule((unsupported(N) --> _)), Rs),
        Identity0 = _{sha256:Hash, patterns:Ps, refusals:Rs},
        (   option(rules(_), Options) -> Identity = Identity0
        ;   left_out(Options, Names),
            Identity1 = Identity0.put(without, Names),
            ( option(nested(true), Options) -> Identity = Identity1.put(nested, true) ; Identity = Identity1 )
        )
    ).

rules_hash(Module, Hash) :-
    with_output_to(string(Text), forall(Module:grammar_rule(R), ( write_canonical(R), nl ))),
    sha_hash(Text, Bytes, [algorithm(sha256), encoding(utf8)]),
    hash_atom(Bytes, Hash).

named_rules(Name, N) :-
    (   Name == refusals -> rule_name(N, refusal)
    ;   rule_name(Name, _) -> N = Name
    ;   domain_error(grammar_rule_name, Name)
    ).

% Made once for each grammar, and complete before anyone can see it.
changed_rules(Kind, Names, Module) :-
    ( rule_name(P, pattern), \+ memberchk(P, Names) -> true ; domain_error(grammar_with_a_pattern, Names) ),
    format(atom(Module), "bounded_grammar_rules ~w without ~w", [Kind, Names]),
    with_mutex(bounded_grammar_rules, make_rules(Kind, Names, Module)).

:- dynamic made/1.

make_rules(_, _, Module) :- made(Module), !.
make_rules(Kind, Names, Module) :-
    Module:import(bounded_grammar_rules:agrees/3),
    dynamic([Module:grammar_rule/1, Module:sentence/3, Module:unsupported/3]),
    findall(H/A, ( rule_of(Kind, (Head --> _)), functor(Head, H, A0), A is A0 + 2 ), Defined0),
    sort(Defined0, Defined),
    forall(member(PI, Defined), dynamic(Module:PI)),
    forall(( rule_of(Kind, (Head --> Body)),
             \+ ( head_name(Head, Name, _), memberchk(Name, Names) ) ),
           ( assertz(Module:grammar_rule((Head --> Body))),
             dcg_translate_rule((Head --> Body), Clause),
             assertz(Module:Clause) )),
    assertz(made(Module)).

% ---------------------------------------------------------------------------
% Sentences inside sentences: nested(true)
%
% A noun phrase may be followed by a clause that says which one is meant. The
% clause has a noun phrase of its own, which may again have a clause:
%
%   the cat that chased the dog that saw the cow      each opens at the end
%   the cat that the dog that the cow saw chased      each opens in the middle
%
% rel(NP, Clause) is the tree. `gap` in the clause is the place that NP fills.
% The rest of the grammar stays, but for the refusal of relative clauses. A
% clause that these rules leave out, such as "the store that the cat went to",
% gives no_parse.
% ---------------------------------------------------------------------------

rule_of(flat, Rule) :- grammar_rule(Rule).
rule_of(nested, Rule) :-
    grammar_rule(Rule),
    Rule \= (unsupported(relative_clause) --> _).
rule_of(nested, Rule) :- nested_rule(Rule).

% plain_np//2 is np//2 as written above, so that its words stand in one place.
nested_rule((plain_np(Tree, Number) --> Body)) :- grammar_rule((np(Tree, Number) --> Body)).

nested_rule((np(rel(NP, Clause), Number) -->
    plain_np(NP, Number), function(that), clause(Clause, Number))).

% the cat that chased the dog
nested_rule((clause(transitive(V, gap, P), Number) -->
    { member(Number, [singular, plural]) }, verb(past, transitive, V), np(P, _))).
% the cat that went to the store
nested_rule((clause(motion(V, gap, D), Number) -->
    { member(Number, [singular, plural]) }, verb(past, motion, V), function(to_place), np(D, _))).
% the cat that went to the store to buy some smokes. Without this rule, "the dog
% went to the cat that went to the store to buy milk" would have one reading
% only, and be called complete.
nested_rule((clause(motion_purpose(V, gap, D, intended(V2, gap, P)), Number) -->
    { member(Number, [singular, plural]) }, verb(past, motion, V), function(to_place), np(D, _),
    function(to_infinitive), verb(base, transitive, V2), np(P, _))).
% the cat that was chased by the dog
nested_rule((clause(passive(V, A, gap), Number) -->
    function(be_past(Number)), verb(participle, transitive, V), function(by), np(A, _))).
% the cat that the dog chased
nested_rule((clause(transitive_object(V, A, gap), Number) -->
    { member(Number, [singular, plural]) }, np(A, _), verb(past, transitive, V))).
