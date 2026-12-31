:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The bounded grammar as one GPU kernel (step G3 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md, section 5).
%
% One row of the batch is one sentence, given as word numbers. The kernel is
% a chart: one number for each phrase and each stretch of words, saying how
% many ways the phrase covers it. Each is worked out once, in straight-line
% code, and shared by every rule that needs it.
%
% The chart is drawn up here, at compile time, from the DCG rules that
% SWI-Prolog itself runs (grammar_productions.pl splits them into cases). The
% word table is data: a new word changes tables, not the kernel.
%
% Going forward gives the number of parses. Going back through the same chart
% gives one of them: parse number K is followed from the whole sentence down
% to the words, at every choice taking the side that K falls in.

:- module(grammar_chart, [
    grammar_chart_lower/2,      % grammar_chart_lower(+Options, -Export)
    grammar_chart_encode/3,     % grammar_chart_encode(+Inputs, +Options, -Codes)
    grammar_chart_decode/4,     % grammar_chart_decode(+Inputs, +Options, +Rows, -Results)
    with_grammar/2,             % with_grammar(+Options, :Goal)
    word_rows/2,                % word_rows(+Options, -Rows)
    decoded_trees/3,            % decoded_trees(+Input, +Rows, -Trees)
    made_from/1                 % made_from(-Hash)
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(option)).
:- use_module(library(pairs)).
:- use_module(library(assoc)).
:- use_module(library(ordsets)).
:- use_module(library(sha)).
:- use_module(grammar_productions).
:- use_module(bounded_grammar_rules, [rules_in_force/2, grammar_identity/2]).
:- use_module(bounded_grammar, [read_input/2, classify/3, check_words/2, canonical_trees/2,
                                numbered_parses/2]).
:- use_module(bounded_lexicon, [lex/2, valid_class/1, class_shape/2]).

exact_max(16777216).        % 2^24: whole numbers in float32
max_classes(4).
default_max_words(16).
default_max_parses(16).
default_max_rank(64).
default_word_capacity(128).
tag_base(4096).             % a tag is 4096 * place + row

:- thread_local
    setting/2,
    wire/3,         % (Hash, Op, Wire): one wire per operation
    wire_range/3,   % (Wire, Low, High)
    most_by_length/2,   % (Wire, [Most for a sentence of 0 words, 1 word, ...])
    op_line/3,      % (Number, Wire, Op)
    counter/2,
    symbol/2,       % (Symbol, Id)
    alternatives/2, % (Id, [alt(Clause, [Id-Offset])])
    span/3,         % (Id, Min, Max)
    cell/5,         % (Want, Key, From, To, Value)
    parts/5,        % (Number, Key, From, To, Alternatives)
    data_table/4,   % (Name, Spec, Values, Max)
    word_row/3,     % (WordId, Row, Class)
    path/6,         % (Key, From, To, Active, Rank, Place)
    unopened/6.     % (Kind, From, To, Active, Rank, Place): one_level/1 stops here

clear_chart :-
    maplist(retractall,
            [setting(_, _), wire(_, _, _), wire_range(_, _, _), most_by_length(_, _),
             op_line(_, _, _), counter(_, _), symbol(_, _), alternatives(_, _),
             span(_, _, _), cell(_, _, _, _, _), parts(_, _, _, _, _),
             data_table(_, _, _, _), word_row(_, _, _), path(_, _, _, _, _, _),
             unopened(_, _, _, _, _, _)]),
    clear_productions.

next_number(Name, N) :-
    ( retract(counter(Name, N0)) -> true ; N0 = 0 ),
    N is N0 + 1,
    assertz(counter(Name, N)).

%% grammar_chart_lower(+Options, -Export) is det.
%
%  Export is what wam_circuit_py/grammar_chart.py turns into a row kernel.
%  Options:
%    parse(Bool)          also return parse number K of the sentence (true);
%    one_level(What)      for a grammar with nested phrases: follow parse K only
%                         down to the phrases that can hold their own kind, and
%                         say where they are and which of their parses is meant.
%                         What is `sentence`, or `phrase` for a kernel whose row
%                         is the words of one such phrase. grammar_levels.py
%                         reads a parse with the two of them, level by level;
%    max_words(N)         longest sentence (16);
%    max_parses(N)        more trees than this give incomplete(cap) (16);
%    max_rank(N)          K must be below this (64). With nested phrases there
%                         are limits on both: nested_limit/2;
%    extra_words(Rows)    lex/2 rows used beside the word table;
%    word_capacity(N)     room in the tables (128), so that a new word fits
%                         into them without another kernel;
%    rules(Module)        where grammar_rule/1 is (bounded_grammar_rules);
%    without(Names)       rules to leave out, by the names of rule_name/2, for
%                         a smaller kernel.
%  The export of any grammar but the full one says which one it is, under
%  `grammar` (grammar_identity/2).
%  A grammar that the chart can't hold exactly raises
%  domain_error(chart_grammar, Reason).
grammar_chart_lower(Options, Export) :-
    with_grammar(Options, ( words(Words), build(Words, Export0) )),
    grammar_identity(Options, Identity),
    ( Identity == full -> Export = Export0 ; Export = Export0.put(grammar, Identity) ).

:- meta_predicate with_grammar(+, 0).

with_grammar(Options, Goal) :-
    rules_in_force(Options, Module),
    findall(shape(C, Open), class_shape(C, Open), Shapes),
    word_rows(Options, Lexicon),
    setup_call_cleanup(
        clear_chart,
        ( load_productions(Module, Shapes, sentence/1),
          load_settings(Options),
          check_nested_limits,
          load_words(Lexicon),
          call(Goal) ),
        clear_chart).

word_rows(Options, Lexicon) :-
    option(extra_words(Extra), Options, []),
    findall(lex(W, C), ( lex(W, C) ; member(lex(W, C), Extra) ), Lexicon).

load_settings(Options) :-
    default_max_words(L0), option(max_words(L), Options, L0),
    default_max_parses(P0), option(max_parses(P), Options, P0),
    default_max_rank(R0), option(max_rank(R), Options, R0),
    option(parse(Parse), Options, true),
    option(one_level(Level), Options, none),
    must_be(oneof([none, sentence, phrase]), Level),
    ( Level \== none, Parse \== true -> refuse(one_level_without_parse) ; true ),
    assertz(setting(one_level, Level)),
    assertz(setting(max_words, L)),
    assertz(setting(max_parses, P)),
    assertz(setting(max_rank, R)),
    assertz(setting(parse, Parse)),
    assertz(setting(options, Options)),
    default_word_capacity(C0), option(word_capacity(Capacity), Options, C0),
    assertz(setting(word_capacity, Capacity)).

% ---------------------------------------------------------------------------
% The word table. Word 1 is "no word", word 2 is a word that is not in the
% table, and the others follow in alphabetical order. The numbers after them
% are room for new words, and count as words that are not in the table.
% ---------------------------------------------------------------------------

load_words(Lexicon) :-
    findall(W, member(lex(W, _), Lexicon), Ws0),
    sort(Ws0, Ws),
    findall(W-Id, ( nth1(N, Ws, W), Id is N + 2 ), Words),
    assertz(setting(words, Words)),
    length(Ws, N0),
    setting(word_capacity, Capacity),
    ( N0 + 2 =< Capacity -> true ; refuse(more_words_than(Capacity)) ),
    findall(Flag, ( between(1, Capacity, Id), word_flag(Id, Words, Lexicon, Flag) ), Flags),
    assertz(data_table(t_flag, flag, [0 | Flags], 4)),
    forall(( nth1(Row, Lexicon, lex(W, C)), memberchk(W-Id, Words), nth1(Id, Flags, 0) ),
           assertz(word_row(Id, Row, C))).

words(Words) :- setting(words, Words).

% Why a word stops the sentence, in the order in which G1 reports it.
word_flag(1, _, _, 1) :- !.             % no word where there should be one
word_flag(Id, Words, _, 3) :-           % not in the table
    \+ memberchk(_-Id, Words), !.
word_flag(Id, Words, Lexicon, Flag) :-
    memberchk(W-Id, Words),
    findall(C, member(lex(W, C), Lexicon), Cs),
    (   ( member(C, Cs), \+ valid_class(C) ; \+ is_set(Cs) ) -> Flag = 2
    ;   length(Cs, N), max_classes(Max), N > Max -> Flag = 4
    ;   Flag = 0
    ), !.

% A table that says, for each word, how many ways it can fill a place.
word_table(Spec, Name, Max) :-
    (   data_table(Name, Spec, _, Max) -> true
    ;   last_word(Count),
        findall(N, ( between(1, Count, Id), groups(Spec, Id, Gs), length(Gs, N) ), Ns),
        max_list(Ns, Max),
        next_number(table, T),
        atom_concat(t_, T, Name),
        assertz(data_table(Name, Spec, [0 | Ns], Max))
    ).

last_word(Count) :- setting(word_capacity, Count).

% groups(+Spec, +Word, -Rows): the first row of each group of rows that count
% as one way.
groups(rows(Keys), Id, Rows) :-
    findall(Row, ( word_row(Id, Row, C), class_key(C, K), memberchk(K, Keys) ), Rows).
groups(tree(word(How), U, Family), Id, Rows) :-
    findall(G-(Row-K),
            ( word_row(Id, Row, C), class_key(C, K), memberchk(K, U), word_group(How, C, G) ),
            Pairs0),
    keysort(Pairs0, Pairs),
    group_pairs_by_key(Pairs, Groups),
    findall(Row, ( member(_-RowKeys, Groups), pairs_keys_values(RowKeys, Rs, Ks),
                   sort(Ks, Set), memberchk(Set, Family), min_list(Rs, Row) ), Rows0),
    sort(Rows0, Rows).

class_key(Class, Key) :-
    shape_key(Class0, Key),
    subsumes_term(Class0, Class), !.

shape_key(Shape, Key) :-
    grammar_productions:shape(Shape, _),
    copy_term(Shape, Key),
    term_variables(Key, Vs),
    maplist(=('$open'), Vs).

% ---------------------------------------------------------------------------
% Operations. A value is 0, 1, or a wire.
% ---------------------------------------------------------------------------

emit(Op, Low, High, W) :-
    term_hash(Op, Hash),
    (   wire(Hash, Op, W0) -> W = W0
    ;   next_number(wire, N),
        atom_concat(w, N, W),
        assertz(wire(Hash, Op, W)),
        assertz(wire_range(W, Low, High)),
        assertz(op_line(N, W, Op))
    ).

high(V, H) :- ( number(V) -> H = V ; wire_range(V, _, H) ).

exact(H) :- exact_max(Max), ( H < Max -> true ; refuse(count_above(Max)) ).

read_table(Table, Index, Max, V) :-
    ( Max =:= 0 -> V = 0 ; emit(read(Table, Index), 0, Max, V) ).

% The largest value a count can have, for each length of the sentence. Phrases
% that end the sentence at different words never add up, and a bound that
% ignored this would refuse word tables that are fine.
most(V, Mosts) :-
    (   \+ number(V), most_by_length(V, Mosts0) -> Mosts = Mosts0
    ;   high(V, H), setting(max_words, L), N is L + 1, length(Mosts, N), maplist(=(H), Mosts)
    ).

count(Op, Mosts, V) :-
    max_list(Mosts, High),
    exact(High),
    (   High =:= 0 -> V = 0
    ;   emit(Op, 0, High, V),
        ( most_by_length(V, _) -> true ; assertz(most_by_length(V, Mosts)) )
    ).

times(A, B, V) :-
    (   ( A == 0 ; B == 0 ) -> V = 0
    ;   A == 1 -> V = B
    ;   B == 1 -> V = A
    ;   high(A, HA), high(B, HB),
        sort(0, @=<, [HA-A, HB-B], [_-G, _-X]),
        most(A, As), most(B, Bs), maplist(product, As, Bs, Mosts),
        count(times(G, X), Mosts, V)
    ).

product(A, B, C) :- C is A * B.
sum(A, B, C) :- C is A + B.

% total(+Values, -Sum): all of them at least 0.
total(Values0, V) :-
    exclude(==(0), Values0, Values),
    (   Values == [] -> V = 0
    ;   Values = [V] -> true
    ;   sum_of_most(Values, Mosts0),
        max_list(Mosts0, High0), exact_max(Max), High0 >= Max, has_nested_parts
    ->  maplist(at_most_enough, Values, Capped),
        sum_of_most(Capped, Mosts1),
        max_list(Mosts1, High1), exact(High1),
        total(Capped, V)
    ;   sum_of_most(Values, Mosts),
        partition(number, Values, Numbers, Wires0),
        sum_list(Numbers, Bias),
        msort(Wires0, Wires),
        clumped(Wires, Terms),
        count(linear(Bias, Terms), Mosts, V)
    ).

sum_of_most(Values, Mosts) :-
    maplist(most, Values, [First | Rest]),
    foldl(maplist(sum), Rest, First, Mosts).

%  With nested phrases the bounds pass what float32 holds exactly, though no
%  real sentence comes near. So a term of such a sum stops at enough/1. Every
%  count is a sum of products of counts, so one below enough/1 is exact, and
%  any other is a lower bound, in the answer too. (It can be more than enough/1
%  itself: the sum of two cut terms is left as it is.) The status looks at the
%  trees alone, so max_parses has to be below enough/1 for incomplete(cap) to
%  follow from a cut number of trees, and max_rank for parse K to be right.
%  Nothing follows for the derivations of a sentence that is complete.
enough(1048576).        % 2^20
nested_limit(max_parses, 4096).
nested_limit(max_rank, 1024).

check_nested_limits :-
    (   has_nested_parts, nested_limit(Name, Most), setting(Name, N), N > Most
    ->  refuse(more_than_nested_phrases_allow(Name, Most))
    ;   true
    ).

at_most_enough(V, Capped) :-
    enough(Enough),
    high(V, High),
    (   High =< Enough -> Capped = V
    ;   bit(lt(V, Enough), Below),
        choose(Below, V, Enough, Capped),
        narrow(Capped, Enough),
        most(V, Mosts0),
        maplist([M0, M]>>( M is min(M0, Enough) ), Mosts0, Mosts),
        ( most_by_length(Capped, _) -> true ; assertz(most_by_length(Capped, Mosts)) )
    ).

% linear(+Bias, +[Value-Weight], -V)
linear(Bias0, Terms0, V) :-
    partition([X-_]>>number(X), Terms0, Numbers, Wires0),
    foldl([X-W, B0, B1]>>( B1 is B0 + X * W ), Numbers, Bias0, Bias),
    keysort(Wires0, Wires1),
    group_pairs_by_key(Wires1, Groups),
    findall(X-W, ( member(X-Ws, Groups), sum_list(Ws, W), W =\= 0 ), Terms),
    (   Terms == [] -> V = Bias
    ;   Bias =:= 0, Terms = [X-1] -> V = X
    ;   foldl(add_range, Terms, Bias-Bias, Low-High),
        exact(High), NegLow is -Low, exact(NegLow),
        emit(linear(Bias, Terms), Low, High, V)
    ).

add_range(X-W, L0-H0, L-H) :-
    wire_range(X, XL, XH),
    L is L0 + min(W * XL, W * XH),
    H is H0 + max(W * XL, W * XH).

bit(Expr, V) :- emit(bit(Expr), 0, 1, V).

% keep(+Bit, +V, -Kept): V where Bit is 1, otherwise 0.
keep(Bit, V, Kept) :-
    (   V == 0 -> Kept = 0
    ;   Bit == 1 -> Kept = V
    ;   Bit == 0 -> Kept = 0
    ;   V == 1 -> Kept = Bit
    ;   number(V) -> linear(0, [Bit-V], Kept)
    ;   wire_range(V, L, H), Low is min(0, L), High is max(0, H),
        emit(times(Bit, V), Low, High, Kept)
    ).

% choose(+Bit, +A, +B, -V): A where Bit is 1, otherwise B.
choose(Bit, A, B, V) :-
    linear(0, [A-1, B-(-1)], D),
    keep(Bit, D, K),
    linear(0, [B-1, K-1], V0),
    tighten(V0, A, B, V).

% The sum above can only be A or B, which is tighter than its range.
tighten(V, A, B, V) :-
    (   number(V) -> true
    ;   value_range(A, AL, AH), value_range(B, BL, BH),
        L is min(AL, BL), H is max(AH, BH),
        retract(wire_range(V, L0, H0)),
        L1 is max(L, L0), H1 is min(H, H0),
        assertz(wire_range(V, L1, H1))
    ).

value_range(V, L, H) :- ( number(V) -> L = V, H = V ; wire_range(V, L, H) ).

length_wire(in_2).
word_wire(I, W) :- N is I + 3, atom_concat(in_, N, W).

% 1 when the sentence has exactly K words.
ends_at(K, V) :-
    length_wire(N),
    setting(max_words, L),
    findall(B, ( between(0, L, Length), ( Length =:= K -> B = 1 ; B = 0 ) ), Mosts),
    count(bit(eq(N, K)), Mosts, V).

% ---------------------------------------------------------------------------
% Symbols: rows(Ref, Keys), or tree(Ref, Universe, Family) where one tree can
% have several derivations.
% ---------------------------------------------------------------------------

child_symbol(Mode, child(Ref, U, Family), Id) :-
    (   ( Mode == rows ; simple_ref(Ref, U) )
    ->  ord_union(Family, Keys),
        ( Ref = word(_) -> Symbol = rows(word(rows), Keys) ; Symbol = rows(Ref, Keys) )
    ;   Symbol = tree(Ref, U, Family)
    ),
    symbol_id(Symbol, Id).

symbol_id(Symbol, Id) :-
    (   symbol(Symbol, Id) -> true
    ;   next_number(symbol, Id),
        assertz(symbol(Symbol, Id)),
        (   Symbol =.. [_, word(_) | _] -> true
        ;   Symbol = rows(nt(X), Keys)
        ->  findall([K], member(K, Keys), Family),
            findall(C, clause_rule(X, C, _, _), Cs),
            symbol_alternatives(rows, X, Cs, want(Keys, Family), Alts),
            assertz(alternatives(Id, Alts))
        ;   Symbol = tree(nt(X), U, Family),
            findall(C, clause_rule(X, C, _, _), Cs),
            symbol_alternatives(tree, X, Cs, want(U, Family), Alts),
            assertz(alternatives(Id, Alts))
        )
    ).

symbol_alternatives(Mode, X, Clauses, Want, Alts) :-
    cases(Mode, X, Clauses, Want, Cases),
    maplist(case_alternative(Mode, X), Cases, Alts).

case_alternative(Mode, X, case(C, Children), alt(C, Parts)) :-
    maplist(child_symbol(Mode), Children, Ids),
    child_offsets(X, C, Offsets, _),
    pairs_keys_values(Parts, Ids, Offsets).

% How many words a symbol can cover. A recursive one has no upper limit, so
% the longest sentence is the limit.
find_spans :-
    setting(max_words, L),
    Top is L + 1,
    findall(Id, symbol(_, Id), Ids),
    forall(member(Id, Ids),
           ( symbol(Symbol, Id),
             ( Symbol =.. [_, word(_) | _] -> assertz(span(Id, 1, 1)) ; assertz(span(Id, Top, 0)) ) )),
    grow_spans(Top).

grow_spans(Top) :-
    findall(s(Id, Min, Max),
            ( alternatives(Id, Alts), span(Id, Min0, Max0),
              findall(A-B, ( member(alt(_, Ps), Alts), parts_span(Ps, Top, A, B), A < Top ), ABs),
              ABs \== [],
              pairs_keys_values(ABs, As, Bs),
              min_list([Min0 | As], Min), max_list([Max0 | Bs], Max1), Max is min(Max1, Top),
              Min-Max \== Min0-Max0 ),
            New),
    (   New == [] -> true
    ;   forall(member(s(Id, Min, Max), New),
               ( retract(span(Id, _, _)), assertz(span(Id, Min, Max)) )),
        grow_spans(Top)
    ).

parts_span(Parts, Top, Min, Max) :-
    foldl(add_span(Top), Parts, 0-0, Min-Max).

add_span(Top, Id-_, A0-B0, A-B) :-
    span(Id, X, Y), A is min(Top, A0 + X), B is min(Top, B0 + Y).

% ---------------------------------------------------------------------------
% The chart. cell(Key, I, J) counts the ways in which Key covers words I up
% to J, where J is a number or `end`, the end of the sentence. Key is a
% symbol y(Id), or the first few parts of a rule body, s([Id-Offset, ...]),
% so rules that begin alike share their beginning.
%
% Want is `count`, or `found` where only "any at all?" matters. A `found` cell
% whose number could grow large is cut to 0 or 1, so it can't overflow.
% ---------------------------------------------------------------------------

chart(Want, Key, I, J, V) :-
    (   cell(Want, Key, I, J, V0) -> ( V0 == busy -> refuse(endless_rule(Key)) ; V = V0 )
    ;   \+ fits(Key, I, J) -> V = 0
    ;   assertz(cell(Want, Key, I, J, busy)),
        fill(Want, Key, I, J, Alts, V1),
        ( Want == found, high(V1, H), H > 4096 -> bit(gt(V1, 0), V) ; V = V1 ),
        retract(cell(Want, Key, I, J, busy)),
        assertz(cell(Want, Key, I, J, V)),
        (   ( V == 0 ; Want == found ) -> true
        ;   next_number(cell, N), assertz(parts(N, Key, I, J, Alts))
        )
    ).

key_span(y(Id), Min, Max) :- span(Id, Min, Max).
key_span(s(Parts), Min, Max) :- setting(max_words, L), Top is L + 1, parts_span(Parts, Top, Min, Max).

fits(Key, I, J) :-
    key_span(Key, Min, Max),
    (   J == end -> setting(max_words, L), I + Min =< L
    ;   J - I >= Min, J - I =< Max
    ).

% fill(+Want, +Key, +I, +J, -Alternatives, -Value). An alternative is
%   go(Value, Clause, First, Last): First is none or at(Key, I, J), and Last
%   is none or at(Key, I, J, Offset).
fill(_, y(Id), I, J, [word(Spec, I)], V) :-
    symbol(Symbol, Id),
    (   Symbol = rows(word(_), Keys) -> Spec = rows(Keys)
    ;   Symbol = tree(word(_), _, _), Spec = Symbol
    ), !,
    word_table(Spec, Table, Max),
    word_wire(I, W),
    read_table(Table, W, Max, V0),
    (   J == end -> K is I + 1, ends_at(K, E), times(V0, E, V)
    ;   V = V0
    ).
fill(Want, y(Id), I, J, Alts, V) :-
    alternatives(Id, Cases),
    findall(go(V1, C, none, at(s(Parts), I, J, 0)),
            ( member(alt(C, Parts), Cases), chart(Want, s(Parts), I, J, V1), V1 \== 0 ), Alts),
    add_up(Alts, V).
fill(_, s([]), I, J, [], V) :-
    ( J == end -> ends_at(I, V) ; V = 1 ).
fill(Want, s([Id-Offset]), I, J, [go(V, 0, none, at(y(Id), I, J, Offset))], V) :- !,
    chart(Want, y(Id), I, J, V).
fill(Want, s(Parts), I, J, Alts, V) :-
    append(First, [Id-Offset], Parts),
    First = [_ | _],
    parts_from_to(First, I, From, To),
    findall(go(V1, 0, at(s(First), I, M), at(y(Id), M, J, Offset)),
            ( between(From, To, M),
              fits(y(Id), M, J),
              chart(Want, s(First), I, M, A), A \== 0,
              chart(Want, y(Id), M, J, B), B \== 0,
              times(A, B, V1) ), Alts),
    add_up(Alts, V).

parts_from_to(Parts, I, From, To) :-
    setting(max_words, L),
    key_span(s(Parts), Min, Max),
    From is I + Min,
    To is min(L, I + Max).

add_up(Alts, V) :- findall(V1, member(go(V1, _, _, _), Alts), Vs), total(Vs, V).

% ---------------------------------------------------------------------------
% One parse. path(Key, I, J, Active, Rank, Place) says that a cell is on the
% way to parse K when Active is 1. Rank is then its number among the cell's
% own parses, from 0, and Place is where the cell sits in the tree. Rank and
% Place are 0 when Active is 0, unless they are constants.
%
% At most one path reaches a cell for one parse. Two uses of the same phrase
% over the same words would have to lie inside each other. A phrase that holds
% one of its own kind over the same words is refused as an endless rule, so an
% inner one covers fewer words. Over no words they could lie side by side, so the way down
% stops at a phrase over no words: it has nothing to tag, and one parse only
% (check_trees_tell_apart/1).
% ---------------------------------------------------------------------------

follow(Root, Total, Pattern, Tags) :-
    asked_parse(Total, Active, Rank),
    assertz(path(Root, 0, end, Active, Rank, 0)),
    follow_down(Root, Pattern, Tags).

% Whether K, the first input, is one of Total parses, and which.
asked_parse(Total, Active, Rank) :-
    setting(max_rank, Cap),
    (   Total == 0 -> Active = 0 ; bit(and(ge(in_1, 0), and(lt(in_1, Total), lt(in_1, Cap))), Active) ),
    high(Total, H), Most is min(H, Cap) - 1,
    ( Most =< 0 -> Rank = 0 ; emit(times(Active, in_1), 0, Most, Rank) ).

% From the paths that are there down to the words.
follow_down(Root, Pattern, Tags) :-
    findall(N-c(Key, I, J, Alts), parts(N, Key, I, J, Alts), Cells0),
    sort(1, @>=, Cells0, Cells),
    foldl(follow_cell(Root), Cells, [], Picks),
    linear(0, Picks, Pattern),
    setting(max_words, L),
    Last is L - 1,
    findall(Spec, path(word(Spec, _), _, _, _, _, _), Specs0),
    sort(Specs0, Specs),
    row_table(Specs, Stride, Block),
    findall(Tag, ( between(0, Last, I), tag(I, Specs, Stride, Block, Tag) ), Tags).

follow_cell(Root, _-c(Key, I, J, Alts), Picks0, Picks) :-
    findall(p(A, R, P), ( path(Key, I, J, A, R, P), A \== 0 ), Paths),
    (   Paths == [] -> Picks = Picks0
    ;   merge_paths(Paths, A, R, P),
        cell(count, Key, I, J, V),
        follow_alternatives(Alts, V, A, R, P, Chosen),
        (   Key == Root
        ->  findall(Bit-C, member(C-Bit, Chosen), New), append(New, Picks0, Picks)
        ;   Picks = Picks0
        )
    ).

merge_paths([p(A, R, P)], A, R, P) :- !.
merge_paths(Paths, A, R, P) :-
    findall(X, member(p(X, _, _), Paths), As), total(As, A0), as_bit(A0, A),
    findall(X, member(p(_, X, _), Paths), Rs), total(Rs, R),
    findall(X, member(p(_, _, X), Paths), Ps0), sort(Ps0, Ps),
    (   Ps = [P0], number(P0) -> P = P0
    ;   findall(K, ( member(p(X, _, Y), Paths), ( number(Y) -> K = X-Y ; K = Y-1 ) ), Terms),
        linear(0, Terms, P),
        (   has_nested_parts
        ->  findall(H, ( member(p(_, _, Y), Paths), high(Y, H) ), Hs), max_list(Hs, H), narrow(P, H)
        ;   true
        )
    ).

% At most one of the paths is active, so their sum is 0 or 1.
as_bit(V, V) :- narrow(V, 1).

narrow(V, High) :-
    (   number(V) -> true
    ;   retract(wire_range(V, L, H)), H1 is min(H, High), assertz(wire_range(V, L, H1))
    ).

follow_alternatives([word(Spec, I)], _, A, R, P, []) :- !,
    assertz(path(word(Spec, I), I, word, A, R, P)).
follow_alternatives([], _, _, _, _, []) :- !.
follow_alternatives([Go], _, A, R, P, [C-A]) :- !,
    Go = go(_, C, _, _),
    follow_one(Go, A, R, P).
follow_alternatives(Alts, V, A, R, P, Chosen) :-
    follow_each(Alts, V, 0, A, R, P, Chosen).

follow_each([], _, _, _, _, _, []).
follow_each([Go | Alts], V, Before, A, R, P, [C-Bit | Chosen]) :-
    Go = go(V1, C, _, _),
    high(V, Total),
    count_so_far(Before, V1, After),
    (   Total =:= 1 -> bit(and(A, V1), Bit)
    ;   Before == 0 -> bit(and(A, lt(R, V1)), Bit)
    ;   Alts == [] -> bit(and(A, ge(R, Before)), Bit)
    ;   bit(and(A, and(ge(R, Before), lt(R, After))), Bit)
    ),
    high(V1, High),
    (   High =:= 1 -> R1 = 0
    ;   linear(0, [R-1, Before-(-1)], D),
        keep(Bit, D, R1),
        most_rank(High, Most),
        narrow(R1, Most), widen_low(R1)
    ),
    ( number(P) -> P1 = P ; keep(Bit, P, P1) ),
    follow_one(Go, Bit, R1, P1),
    follow_each(Alts, V, After, A, R, P, Chosen).

%  K is below max_rank, far below enough/1. So where a term had to be cut, K is
%  below After all the same, and no later alternative is taken: the choice, and
%  every rank handed down, is as it would be with the full counts.
count_so_far(Before, V1, After) :-
    high(Before, H0), high(V1, H1), exact_max(Max),
    (   H0 + H1 >= Max, has_nested_parts
    ->  at_most_enough(Before, B), at_most_enough(V1, V2),
        linear(0, [B-1, V2-1], After)
    ;   linear(0, [Before-1, V1-1], After)
    ).

most_rank(High, Most) :- setting(max_rank, Cap), Most is min(High, Cap) - 1.

% Where Bit is 1 the rank is at least Before, so the kept rank is not negative.
widen_low(V) :-
    (   number(V) -> true
    ;   retract(wire_range(V, _, H)), assertz(wire_range(V, 0, H))
    ).

% Split the rank between the two sides: Rank = First * (parses of Last) + Last.
follow_one(go(_, _, First, Last), A, R, P) :-
    (   First = none -> follow_side(Last, A, R, P)
    ;   First = at(K1, I1, J1), Last = at(K2, I2, J2, _),
        cell(count, K1, I1, J1, V1), cell(count, K2, I2, J2, V2),
        split_rank(R, V1, V2, R1, R2),
        ( I1 == J1 -> true ; assertz(path(K1, I1, J1, A, R1, P)) ),
        follow_side(Last, A, R2, P)
    ).

follow_side(at(_, _, _, hidden), _, _, _) :- !.
follow_side(at(_, I, I, _), _, _, _) :- !.
follow_side(at(y(Id), I, J, Offset), A, R, P) :- phrase_kind(Id, Kind), !,
    ( Offset == nested -> nested_place(P1) ; number(P) -> P1 is P + Offset ; linear(0, [P-1, A-Offset], P1) ),
    assertz(unopened(Kind, I, J, A, R, P1)).
follow_side(at(K, I, J, nested), A, R, _) :- !,
    nested_place(Place),
    assertz(path(K, I, J, A, R, Place)).
follow_side(at(K, I, J, Offset), A, R, P) :-
    (   Offset =:= 0 -> P1 = P
    ;   number(P) -> P1 is P + Offset
    ;   linear(0, [P-1, A-Offset], P1)
    ),
    assertz(path(K, I, J, A, R, P1)).

% Where the places of nested phrases start: after those of the whole sentence.
nested_place(Place) :- part_width(child(sentence/1, _), Place).

split_rank(R, V1, V2, R1, R2) :-
    high(V1, H1), high(V2, H2),
    (   R == 0 -> R1 = 0, R2 = 0
    ;   H2 =:= 1 -> R1 = R, R2 = 0
    ;   H1 =:= 1 -> R1 = 0, R2 = R
    ;   setting(max_rank, Cap),
        Width is Cap + 1,
        (   H2 =< Cap -> V = V2
        ;   bit(lt(V2, Cap), Small), choose(Small, V2, Cap, V)
        ),
        linear(0, [R-Width, V-1], Index),
        most_rank(H1, Most1),
        divide_table(Cap),
        read_table(t_divide, Index, Most1, R1),
        times(R1, V2, Taken),
        linear(0, [R-1, Taken-(-1)], R2),
        most_rank(H2, Most2),
        narrow(R2, Most2), widen_low(R2)
    ).

% t_divide[R * (Cap + 1) + V] = R // V, for the small ranks that can be asked.
divide_table(Cap) :-
    (   data_table(t_divide, _, _, _) -> true
    ;   Last is Cap - 1,
        findall(Q, ( between(0, Last, R), between(0, Cap, V), ( V =:= 0 -> Q = 0 ; Q is R // V ) ), Qs),
        assertz(data_table(t_divide, divide, Qs, Last))
    ).

% t_row[Place table * Block + Word * Stride + Rank]: the row of the word table.
row_table(Specs, Stride, Block) :-
    last_word(Count),
    findall(Max, ( member(Spec, Specs), word_table(Spec, _, Max) ), Maxes),
    max_list([1 | Maxes], Stride),
    Block is (Count + 1) * Stride,
    findall(Row,
            ( member(Spec, [none | Specs]), between(0, Count, Id),
              ( Spec == none -> Rows = [] ; Id =:= 0 -> Rows = [] ; groups(Spec, Id, Rows) ),
              between(1, Stride, N), ( nth1(N, Rows, Row) -> true ; Row = 0 ) ),
            Values),
    max_list([0 | Values], Most),
    tag_base(Base), ( Most < Base -> true ; refuse(word_table_rows(Most)) ),
    Top is Base - 1,
    assertz(data_table(t_row, row, Values, Top)).

tag(I, Specs, Stride, Block, Tag) :-
    findall(p(N, A, R, P), ( path(word(Spec, I), _, _, A, R, P), nth1(N, Specs, Spec) ), Hits),
    (   Hits == [] -> Tag = 0
    ;   findall(A-W, ( member(p(N, A, _, _), Hits), W is N * Block ), T1),
        findall(R-1, member(p(_, _, R, _), Hits), T2),
        word_wire(I, Word),
        append([[Word-Stride], T1, T2], Terms),
        linear(0, Terms, Index),
        data_table(t_row, _, _, Most),
        read_table(t_row, Index, Most, Row),
        findall(X, ( member(p(_, A, _, P), Hits),
                     ( number(P) -> P1 is P + 1, X = A-P1 ; member(X, [A-1, P-1]) ) ), Ps),
        linear(0, Ps, Place),
        (   has_nested_parts                    % one of the hits at most
        ->  findall(H, ( member(p(_, _, _, P), Hits), high(P, H0), H is H0 + 1 ), Hs),
            max_list(Hs, High), narrow(Place, High)
        ;   true
        ),
        tag_base(Base),
        linear(0, [Place-Base, Row-1], Tag)
    ).

% ---------------------------------------------------------------------------
% The whole kernel
% ---------------------------------------------------------------------------

%  Status codes, in the order in which G1 decides. `complete` is 0.
status_code(complete, 0).
status_code(malformed, 1).
status_code(incomplete(length), 2).
status_code(invalid_candidate, 3).
status_code(oov, 4).
status_code(incomplete(cap(classes)), 5).
status_code(incomplete(cap(parses)), 6).
status_code(unsupported, 7).
status_code(no_parse, 8).

build(Words, Export) :-
    last_word(WordCount),
    exact_max(Max), Min is -Max,
    setting(max_words, L),
    Last is L - 1,
    assertz(wire_range(in_1, Min, Max)),
    assertz(wire_range(in_2, Min, Max)),
    findall(W, ( between(0, Last, I), word_wire(I, W) ), WordWires),
    forall(member(W, WordWires), assertz(wire_range(W, 1, WordCount))),
    ( setting(one_level, phrase) -> kind_wire(KindWire), assertz(wire_range(KindWire, Min, Max)) ; true ),
    Sentence = nt(sentence/1),
    keys_of(Sentence, Keys),
    key_values(tree, Sentence, Keys, Sets),
    child_symbol(tree, child(Sentence, Keys, Sets), Trees),
    findall([K], member(K, Keys), Singles),
    child_symbol(rows, child(Sentence, Keys, Singles), Derivations),
    findall(C-Id, refused_symbol(C, Id), Refused),
    find_spans,
    find_phrase_kinds(Trees),
    (   setting(one_level, phrase) -> phrase_outputs(Outputs)
    ;   sentence_outputs(y(Trees), y(Derivations), Refused, Outputs)
    ),
    export(Outputs, WordWires, Words, WordCount, Export).

sentence_outputs(Trees, Derivations, Refused, Outputs) :-
    chart(count, Trees, 0, end, TreeCount),
    chart(count, Derivations, 0, end, DerivationCount),
    findall(C-V, ( member(C-Id, Refused), chart(found, y(Id), 0, end, V) ), RefusedCounts),
    first_refused(RefusedCounts, RefusedClause),
    status(TreeCount, RefusedClause, Status, Detail),
    Counts = [status-Status, detail-Detail, trees-TreeCount, derivations-DerivationCount,
              refused-RefusedClause],
    (   setting(parse, true)
    ->  follow(Trees, TreeCount, Pattern, Tags),
        named(tag_, Tags, TagOutputs),
        inner_outputs(Inner),
        append([Counts, [pattern-Pattern | TagOutputs], Inner], Outputs)
    ;   Outputs = Counts
    ).

named(Prefix, Values, Outputs) :-
    findall(Name-V, ( nth0(I, Values, V), atom_concat(Prefix, I, Name) ), Outputs).

% With one_level/1, a parse is read in pieces. A piece ends at each phrase of
% the kind that can hold itself, wherever it stands. The rules want such a
% phrase in one of a few ways, such as any noun phrase, or one that is plural,
% and count its parses accordingly. Each way is a kind, numbered from 1 in the
% standard order of the symbols, so that both kernels number them alike.
find_phrase_kinds(_) :- setting(one_level, none), !.
find_phrase_kinds(Trees) :-
    setting(max_words, L),
    ( L < 32 -> true ; refuse(one_level_with_more_words_than(31)) ),    % inner_I is 32 * kind + length
    symbols_below([Trees], [], Used),
    (   clause_rule(X, _, _, Items), member(Item, Items), nested_part(X, Item)
    ->  Item = child(Entry, _)
    ;   refuse(one_level_without_nested_phrases)
    ),
    findall(Symbol-Id, ( member(Id, Used), symbol(Symbol, Id), arg(1, Symbol, Ref), Ref == nt(Entry) ), Kinds0),
    sort(Kinds0, Kinds),
    forall(nth1(N, Kinds, _-Id), assertz(setting(phrase_kind(Id), N))).

phrase_kind(Id, Kind) :- setting(phrase_kind(Id), Kind).

% A row is the words of one phrase, its last column says of which kind, and K
% is one of its parses. A phrase has the same parses wherever it stands, in the
% same order, so K can be the number that the piece above handed down.
phrase_outputs(Outputs) :-
    kind_wire(Asked),
    nested_place(Place),
    findall(Id-Kind, phrase_kind(Id, Kind), Kinds),
    findall(Count,
            ( member(Id-Kind, Kinds), chart(count, y(Id), 0, end, V),
              bit(eq(Asked, Kind), Mine), times(Mine, V, Count) ), Counts),
    total(Counts, Total),
    forall(( nth1(N, Kinds, Id-_), nth1(N, Counts, Count) ),
           ( asked_parse(Count, Active, Rank), keep(Active, Place, P),
             assertz(path(y(Id), 0, end, Active, Rank, P)) )),
    follow_down(none, _, Tags),
    named(tag_, Tags, TagOutputs),
    inner_outputs(Inner),
    append([[trees-Total], TagOutputs, Inner], Outputs).

kind_wire(W) :- setting(max_words, L), N is L + 3, atom_concat(in_, N, W).

symbols_below([], Seen, Seen).
symbols_below([Id | Ids], Seen, Used) :-
    (   memberchk(Id, Seen) -> symbols_below(Ids, Seen, Used)
    ;   findall(Id1, ( alternatives(Id, Alts), member(alt(_, Parts), Alts), member(Id1-_, Parts) ), Below),
        append(Below, Ids, Todo),
        symbols_below(Todo, [Id | Seen], Used)
    ).

% Three numbers for each word, all 0 if no unopened phrase starts there:
%   inner_I         32 * its kind + its length
%   inner_place_I   where its places in the tree start
%   inner_k_I       which of its parses belongs to parse K
% No two of them start at the same word in one piece: each covers at least one.
% (A phrase without words can only show at the end of the row, with length 0.)
inner_outputs([]) :- setting(one_level, none), !.
inner_outputs(Outputs) :-
    setting(max_words, L), Last is L - 1,
    findall(What-(Where-Which),
            ( between(0, Last, I),
              findall(u(Kind, J, A, R, P), ( unopened(Kind, I, J, A, R, P), A \== 0 ), Us),
              findall(A-B, ( member(u(Kind, J, A, _, _), Us), ( J == end -> B is 32 * Kind - I ; B is 32 * Kind + J - I ) ), Fixed),
              findall(A, member(u(_, end, A, _, _), Us), Ends),
              maplist(to_the_end(L), Ends, Rests),
              findall(R-1, member(R, Rests), Terms), append(Fixed, Terms, All),
              linear(0, All, What),
              findall(H, ( phrase_kind(_, K), H is 32 * K + L ), Hs), max_list(Hs, High),
              narrow(What, High), widen_low(What),
              findall(V, ( member(u(_, _, A, _, P), Us), keep_place(A, P, V) ), Vs), total(Vs, Where),
              findall(R, member(u(_, _, _, R, _), Us), Rs), total(Rs, Which) ),
            Found),
    pairs_keys_values(Found, Whats, Rest), pairs_keys_values(Rest, Places, Ks),
    named(inner_, Whats, Out1), named(inner_place_, Places, Out2), named(inner_k_, Ks, Out3),
    append([Out1, Out2, Out3], Outputs).

% The number of words, for a phrase that ends the sentence: then it is at most L.
to_the_end(L, A, V) :- length_wire(N), emit(times(A, N), 0, L, V).

keep_place(A, P, V) :- ( number(P) -> keep(A, P, V) ; V = P ).

refused_symbol(C, Id) :-
    clause_rule(unsupported/1, C, _, _),
    keys_of(nt(unsupported/1), Keys),
    findall([K], member(K, Keys), Family),
    symbol_alternatives(rows, unsupported/1, [C], want(Keys, Family), Alts),
    next_number(symbol, Id),
    assertz(symbol(refused(C), Id)),
    assertz(alternatives(Id, Alts)).

% The first clause of unsupported//1 that fits, or 0.
first_refused([], 0).
first_refused([C-V | Rest], First) :-
    first_refused(Rest, Later),
    (   V == 0 -> First = Later
    ;   bit(gt(V, 0), Bit),
        choose(Bit, C, Later, First)
    ).

status(Trees, Refused, Status, Detail) :-
    setting(max_words, L),
    setting(max_parses, Cap),
    length_wire(N),
    Last is L - 1,
    numlist(0, Last, Up),
    reverse(Up, Down),
    foldl(first_stop, Down, 0, Stop),
    findall(Bit-1, ( between(1, 4, K), At is 32 * K, bit(ge(Stop, At), Bit) ), Bits),
    linear(0, Bits, Flag),
    linear(0, [Stop-1, Flag-(-32)], Position0),
    narrow(Position0, Last), widen_low(Position0),
    Bits = [_, Second-_ | _],
    linear(0, [Flag-1, Second-1], Stopped),
    status_code(incomplete(length), TooLong),
    status_code(malformed, Malformed),
    status_code(incomplete(cap(parses)), TooMany),
    status_code(unsupported, Unsupported),
    status_code(no_parse, NoParse),
    ( Trees == 0 -> S0 = NoParse ; bit(eq(Trees, 0), None), choose(None, NoParse, 0, S0) ),
    ( Refused == 0 -> S1 = S0 ; bit(gt(Refused, 0), Left), choose(Left, Unsupported, S0, S1) ),
    high(Trees, Most),
    ( Most =< Cap -> S2 = S1 ; bit(gt(Trees, Cap), Over), choose(Over, TooMany, S1, S2) ),
    bit(gt(Stop, 0), AnyStop),
    choose(AnyStop, Stopped, S2, S3),
    bit(gt(N, L), Long), choose(Long, TooLong, S3, S4),
    bit(lt(N, 0), Negative), choose(Negative, Malformed, S4, Status),
    bit(and(ge(N, 0), le(N, L)), Fits),
    keep(Fits, Position0, Detail).

% The word that stops the sentence: the first in G1's order of reasons, and
% the leftmost of those. Stop is 32 * reason + position, or 0.
first_stop(I, Best, Stop) :-
    length_wire(N),
    word_wire(I, W),
    read_table(t_flag, W, 4, Flag),
    linear(I, [Flag-32], Candidate),
    (   Best == 0 -> Better = gt(Flag, 0)
    ;   Better = and(gt(Flag, 0), or(eq(Best, 0), lt(Candidate, Best)))
    ),
    bit(and(gt(N, I), Better), Bit),
    choose(Bit, Candidate, Best, Stop).

export(Outputs, WordWires, Words, WordCount, Export) :-
    findall(Name-W, ( member(Name-V, Outputs), ( number(V) -> linear_constant(V, W) ; W = V ) ), Named),
    pairs_values(Named, OutWires),
    findall(N-(W-Op), op_line(N, W, Op), Lines0),
    sort(1, @>=, Lines0, Lines),
    foldl(need, OutWires, t, Needed),
    foldl(needed_line, Lines, Needed-[], _-Kept),
    findall(O, ( member(W-Op, Kept), op_json(Op, W, O) ), Ops0),
    findall(_{op:affine, out:W, bias:0, terms:[]}, member(W, [fail, bad, incomplete]), Constants),
    append(Ops0, Constants, Ops),
    ( setting(one_level, phrase) -> kind_wire(Kind), Kinds = [Kind] ; Kinds = [] ),
    append([[in_1, in_2], WordWires, Kinds], Inputs),
    findall(_{name:W, grid:[Low, High]},
            ( ( member(W, Inputs) ; member(W-_, Kept) ), wire_range(W, Low, High) ),
            Wires0, Wires1),
    Wires1 = [_{name:fail, grid:[0, 1]}, _{name:incomplete, grid:[0, 1]}, _{name:bad, grid:[0, 1]}],
    findall(T, ( member(O, Ops0), get_dict(table, O, T) ), Ts0),
    sort(Ts0, Ts),
    findall(_{name:T, size:Size, grid:[0, Max]},
            ( member(T, Ts), data_table(T, _, Vs, Max), length(Vs, Size) ), TableDecls),
    findall(T-Vs, ( member(T, Ts), data_table(T, _, Vs, _) ), TablePairs),
    dict_pairs(Tables, _, TablePairs),
    findall(W-0, ( member(D, Wires0), get_dict(name, D, W) ), StartPairs),
    dict_pairs(Start, _, StartPairs),
    length(Inputs, InCount),
    numlist(1, InCount, HeadInputs),
    pairs_keys(Named, Names),
    length(Names, OutCount),
    From is InCount + 1, To is InCount + OutCount,
    numlist(From, To, HeadOutputs),
    WordFrom = 3,
    setting(max_words, L), WordTo is WordFrom + L - 1,
    findall(P, ( member(P, HeadInputs), between(WordFrom, WordTo, P) ), IdInputs),
    append(OutWires, [bad], KernelOutputs),
    findall([Text, Id], ( member(W-Id, Words), atom_string(W, Text) ), WordList),
    findall([Text, Code], ( status_code(S, Code), format(string(Text), "~w", [S]) ), Statuses),
    setting(max_parses, Cap), setting(max_rank, MaxRank),
    chart_size(Size),
    Export0 = _{case:_{name:"grammar_chart", ops:Ops,
                      decls:_{wires:Wires0, tables:TableDecls},
                      state0:_{status:ok, tables:Tables, wires:Start}},
               inputs:Inputs, outputs:KernelOutputs, output_names:Names,
               head_inputs:HeadInputs, head_outputs:HeadOutputs, priors:[],
               ids:WordCount, id_inputs:IdInputs, lists:[], mode:[], checked:[],
               predicate:"grammar_chart", words:WordList, statuses:Statuses,
               max_words:L, max_parses:Cap, max_rank:MaxRank, chart:Size},
    (   setting(one_level, none) -> Export = Export0
    ;   setting(one_level, What), nested_place(NestedPlace),
        findall(N-Text, ( phrase_kind(Id, N), symbol(Symbol, Id), format(string(Text), "~q", [Symbol]) ), Kinds0),
        keysort(Kinds0, Kinds1), pairs_values(Kinds1, KindTexts),
        made_from(MadeFrom),
        Export = Export0.put(one_level, _{what:What, kinds:KindTexts, nested_place:NestedPlace,
                                          made_from:MadeFrom})
    ).

%% made_from(-Hash) is det.  Call it inside with_grammar/2.
% The SHA-256 of all that gives the numbers of the two kernels their meaning:
% the rules, the rows of the word table in order, and the limits.
made_from(Hash) :-
    setting(options, Options),
    rules_in_force(Options, Module),
    word_rows(Options, Lexicon),
    findall(Name-V, ( member(Name, [max_words, max_parses, max_rank, word_capacity]), setting(Name, V) ), Limits),
    with_output_to(string(Text),
        ( forall(Module:grammar_rule(R), ( write_canonical(R), nl )),
          forall(member(Row, Lexicon), ( write_canonical(Row), nl )),
          write_canonical(Limits) )),
    sha_hash(Text, Bytes, [algorithm(sha256), encoding(utf8)]),
    hash_atom(Bytes, Hash).

chart_size(_{cells:Cells, productions:Productions}) :-
    aggregate_all(count, parts(_, _, _, _, _), Cells),
    aggregate_all(count, prod(_, _, _, _), Productions).

linear_constant(V, W) :- emit(linear(V, []), V, V, W).

needed_line(_-(W-Op), Needed0-Kept0, Needed-Kept) :-
    (   get_assoc(W, Needed0, _)
    ->  op_inputs(Op, Is),
        foldl(need, Is, Needed0, Needed),
        Kept = [W-Op | Kept0]
    ;   Needed = Needed0, Kept = Kept0
    ).

need(W, Needed0, Needed) :- put_assoc(W, Needed0, y, Needed).

op_inputs(read(_, I), [I]).
op_inputs(times(G, V), [G, V]).
op_inputs(linear(_, Terms), Ws) :- pairs_keys(Terms, Ws).
op_inputs(bit(E), Ws) :- findall(W, expr_wire(E, W), Ws).

expr_wire(E, W) :-
    (   compound(E) -> arg(_, E, A), expr_wire(A, W)
    ;   atom(E), W = E
    ).

op_json(read(T, I), W, _{op:index_read, out:W, table:T, index:I}).
op_json(times(G, V), W, _{op:reglu, out:W, gate:G, val:V}).
op_json(linear(B, Terms), W, _{op:affine, out:W, bias:B, terms:Ts}) :-
    findall(_{x:X, w:K}, member(X-K, Terms), Ts).
op_json(bit(E), W, _{op:boolean, out:W, expr:J}) :- expr_json(E, J).

expr_json(E, J) :-
    (   compound(E) -> E =.. [Op, A, B], expr_json(A, X), expr_json(B, Y), J = _{op:Op, args:[X, Y]}
    ;   J = E
    ).

% ---------------------------------------------------------------------------
% In and out
% ---------------------------------------------------------------------------

%% grammar_chart_encode(+Inputs, +Options, -Codes) is det.
%  Inputs are what parse_sentence/3 takes. A code is row(Length, WordNumbers),
%  or `host` for broken input, which never reaches the kernel. Words past the
%  longest sentence are dropped: Length alone decides those rows.
grammar_chart_encode(Inputs, Options, Codes) :-
    rules_in_force(Options, _),             % words don't depend on it; a wrong name is an error
    word_rows(Options, Lexicon),
    default_max_words(L0), option(max_words(L), Options, L0),
    findall(W, member(lex(W, _), Lexicon), Ws0),
    sort(Ws0, Ws),
    findall(W-Id, ( nth1(N, Ws, W), Id is N + 2 ), Pairs),
    dict_pairs(Numbers, words, Pairs),
    maplist(encode_input(L, Numbers), Inputs, Codes).

encode_input(L, Numbers, Input, Code) :-
    read_input(Input, Read),
    (   Read = tokens(Tokens)
    ->  length(Tokens, Length),
        findall(Id, ( between(1, L, N),
                      (   nth1(N, Tokens, token(_, W, _))
                      ->  ( get_dict(W, Numbers, Id0) -> Id = Id0 ; Id = 2 )
                      ;   Id = 1
                      ) ), Ids),
        Code = row(Length, Ids)
    ;   Code = host
    ).

%% grammar_chart_decode(+Inputs, +Options, +Rows, -Results) is det.
%  Rows has, for each input, a list of the kernel's answers for K = 0, 1, ...
%  up to the number of trees (or the largest K that may be asked for). An
%  answer is the list of outputs. Results are terms as parse_sentence/3 gives
%  them, built from the kernel's numbers and the word table alone: no rule is
%  run.
%
%  K counts along the chart, which is not G1's order of parses. So the trees
%  are put in G1's order here. Nothing else is mended: an error is raised if a
%  tree comes twice, if the answers for one sentence differ in more than their
%  parse, if a number is left over, or if an answer is no tree of the grammar.
grammar_chart_decode(Inputs, Options, Rows, Results) :-
    word_rows(Options, Rows0),
    option(extra_words(Extra), Options, []),
    Lexicon =.. [rows | Rows0],
    with_grammar(Options, maplist(decode_input(Lexicon, Extra), Inputs, Rows, Results)).

decode_input(Lexicon, Extra, Input, Rows, Result) :-
    read_input(Input, Read),
    (   Read = stop(Status, Detail)
    ->  must_equal(Rows, []),
        Result = result(Status, Detail, none, [])
    ;   Read = tokens(Tokens),
        maplist(split_answer, Rows, Heads, Parses0),
        sort(Heads, Head),
        must_equal(one_sentence(Head), one_sentence([_])),
        Head = [[Code, Position, Found, Derivations, Refused]],
        (   status_code(Kind, Code),
            decode_status(Kind, Position, Found, Refused, Tokens, Extra, Status, Detail)
        ->  true
        ;   throw(error(grammar_chart_answer(status(Code, Position, Refused), none), _))
        ),
        setting(max_rank, MaxRank),
        length(Rows, Asked),
        Want is max(1, min(Found, MaxRank)),
        must_equal(Asked, Want),
        (   Found =:= 0
        ->  Parses0 = [Zeros], forall(member(Z, Zeros), must_equal(Z, 0)), Trees = []
        ;   ( Found =< MaxRank -> true ; refuse(more_trees_than(MaxRank)) ),
            maplist(decode_tree(Lexicon, Tokens), Parses0, Trees)
        ),
        (   stopped(Kind)
        ->  must_equal(counts(Found, Derivations, Refused), counts(0, 0, 0)),
            Result = result(Status, Detail, none, [])
        ;   must_equal(Position, 0),
            ( memberchk(Kind, [complete, no_parse]) -> must_equal(Refused, 0) ; true ),
            canonical_trees(Trees, Distinct),
            length(Distinct, Different),
            must_equal(Different, Found),
            setting(max_parses, Max),
            Kept is min(Max, Found),
            length(First, Kept),
            append(First, _, Distinct),
            numbered_parses(First, Parses),
            Result = result(Status, Detail, counts(Found, Derivations), Parses)
        )
    ).

%% decoded_trees(+Input, +Rows, -Trees) is det.
%  The tree of each answer, in the order of K. Call it inside with_grammar/2.
decoded_trees(Input, Rows, Trees) :-
    read_input(Input, Read),
    setting(options, Options),
    word_rows(Options, Rows0),
    Lexicon =.. [rows | Rows0],
    findall(Tree,
            ( Read = tokens(Tokens), member(Row, Rows), split_answer(Row, _, Parse),
              Parse \= [0 | _], decode_tree(Lexicon, Tokens, Parse, Tree) ),
            Trees).

split_answer([Code, Position, Found, Derivations, Refused | Parse],
             [Code, Position, Found, Derivations, Refused], Parse).

must_equal(Got, Want) :-
    ( subsumes_term(Want, Got) -> true ; throw(error(grammar_chart_answer(Got, Want), _)) ).

stopped(Kind) :-
    memberchk(Kind, [malformed, incomplete(length), invalid_candidate, oov, incomplete(cap(classes))]).

decode_status(complete, _, _, _, _, _, complete, none).
decode_status(no_parse, _, _, _, _, _, no_parse, none).
decode_status(unsupported, _, _, Refused, _, _, unsupported(Name), none) :-
    clause_rule(unsupported/1, Refused, unsupported(Name), _).
decode_status(incomplete(length), _, _, _, Tokens, _, incomplete(length), words(Words, Max)) :-
    length(Tokens, Words),
    setting(max_words, Max).
decode_status(incomplete(cap(parses)), _, Found, _, _, _, incomplete(cap), parses(Found, Max)) :-
    setting(max_parses, Max).
% The kernel names the word. What is wrong with it is read off the table.
decode_status(Kind, Position, _, _, Tokens, Extra, Status, Detail) :-
    memberchk(Kind, [invalid_candidate, oov, incomplete(cap(classes))]),
    nth0(Position, Tokens, Token),
    classify([Token], Extra, Classified),
    check_words(Classified, stop(Status, Detail)),
    (   Kind = incomplete(cap(_)) -> Status = incomplete(cap)
    ;   functor(Status, Name, _), functor(Kind, Name, _)
    ).

% decode_tree(+Lexicon, +Tokens, +Answer, -Tree): Pattern is the clause of
% sentence//1, and each tag says where in the tree a word goes and which row
% of the word table it uses. Every tag must be used, and be about its word.
decode_tree(Lexicon, Tokens, [Pattern | Tags], Tree) :-
    tag_base(Base),
    findall(word(Place, I, W, Class),
            ( nth0(I, Tags, Tag), Tag =\= 0,
              Place is Tag // Base, Row is Tag mod Base,
              (   nth0(I, Tokens, token(_, W, _)), arg(Row, Lexicon, lex(W, Class)) -> true
              ;   throw(error(grammar_chart_answer(Pattern, Tags), _))
              ) ), Words),
    (   findall(Head, build_tree(sentence/1, Pattern, 0, Head, Words, []), [sentence(Tree)]),
        ground(Tree)
    ->  true
    ;   throw(error(grammar_chart_answer(Pattern, Tags), _))
    ).

% build_tree(+NT, +Clause, +From, -Head, +Words0, -Words). The parts of a rule
% cover the sentence from left to right, so each takes its words from the front
% of the list. From is where the numbers of its places start.
build_tree(X, C, From, Head, Words0, Words) :-
    clause_rule(X, C, Head, Items),
    child_offsets(X, C, Offsets, _),
    parts(Items, Parts),
    foldl(build_part(From), Parts, Offsets, Words0, Words).

build_part(_, _, hidden, Words, Words) :- !.
build_part(From, leaf(I, W, Class), Offset, [word(Place, I, W, Class) | Words], Words) :- !,
    Place =:= From + Offset + 1.
build_part(From, child(Y, Goal), Offset, Words0, Words) :-
    ( Offset == nested -> nested_place(Low) ; Low is From + Offset ),
    clause_rule(Y, C, _, _),
    build_tree(Y, C, Low, Head, Words0, Words),
    shown_parts_agree(Y, Goal, Head),
    spelled_out_parts_agree(Goal, Head).

% A feature that the rule spells out, such as `past`. One that is left open is
% not looked at: for a word that is both singular and plural in one tree, the
% kernel names the first such row.
spelled_out_parts_agree(Goal, Head) :-
    forall(( arg(K, Goal, G), atomic(G), arg(K, Head, H) ), \+ G \= H).
