:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% The answers the bounded grammar must give (step G1, section 4.4 of
% docs/proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md). They were written by
% hand before the parser, so a mismatch is a question about the parser first.
%
%   fixture(Id, Group, Input, Options, Expected)
%   Expected = expect(Status, Detail, Derivations, Readings)
%
% Input is the sentence, or tokens(List) to hand the parser broken tokens.
% Status and Detail are what the parser must report. Derivations is `none`
% when the sentence was stopped before parsing. Readings lists the distinct
% parses in order, each written as
%
%   reading(Pattern, Verb, Roles)
%   reading(motion_purpose, Verb, Roles, IntendedVerb, IntendedRoles)
%
% A verb is v(Position, Surface, Lemma). A noun phrase is
% np(Start, Determiner, Adjectives, Noun). An adjective or noun is the word
% itself, or Surface/Lemma when they differ. Positions count words from 0. The test
% turns a reading into the parser's full output on its own, without using
% any parser code; full_facts/2 at the end spells four of them out.

:- module(bounded_grammar_fixtures, [
    fixture/5,
    fixture_count/1,
    held_out_words/1,
    full_facts/2
]).

:- discontiguous fixture/5.

% Raise this together with the list. A lost fixture then fails the suite.
fixture_count(102).

% ---------------------------------------------------------------------------
% One verb, one object
% ---------------------------------------------------------------------------

fixture(chase, transitive, "The cat chased the dog.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, chased, chase),
                [agent-np(0, the, [], cat), theme-np(3, the, [], dog)])])).

fixture(chase_swapped, transitive, "The dog chased the cat.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, chased, chase),
                [agent-np(0, the, [], dog), theme-np(3, the, [], cat)])])).

fixture(a_and_some, transitive, "A dog followed some cats.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, followed, follow),
                [agent-np(0, a, [], dog), theme-np(3, some, [], cats/cat)])])).

fixture(bare_plurals, transitive, "Dogs chased cats.", [],
    expect(complete, none, 1, [
        reading(transitive, v(1, chased, chase),
                [agent-np(0, none, [], dogs/dog), theme-np(2, none, [], cats/cat)])])).

fixture(bare_mass_noun, transitive, "The cat saw milk.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, saw, see),
                [agent-np(0, the, [], cat), theme-np(3, none, [], milk)])])).

fixture(some_mass_noun, transitive, "The dog bought some milk", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, bought, buy),
                [agent-np(0, the, [], dog), theme-np(3, some, [], milk)])])).

fixture(one_and_two_adjectives, transitive, "The cool cat chased the big old dog.", [],
    expect(complete, none, 1, [
        reading(transitive, v(3, chased, chase),
                [agent-np(0, the, [cool], cat), theme-np(4, the, [big, old], dog)])])).

% Two spellings of one adjective. The word as written is kept.
fixture(grey_is_gray, transitive, "The grey cat chased a gray dog.", [],
    expect(complete, none, 1, [
        reading(transitive, v(3, chased, chase),
                [agent-np(0, the, [grey/gray], cat), theme-np(4, a, [gray], dog)])])).

fixture(adjectives_without_determiner, transitive, "Big old dogs followed cool cats.", [],
    expect(complete, none, 1, [
        reading(transitive, v(3, followed, follow),
                [agent-np(0, none, [big, old], dogs/dog),
                 theme-np(4, none, [cool], cats/cat)])])).

fixture(walk_with_object, transitive, "The giant walked the dog.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, walked, walk),
                [agent-np(0, the, [], giant), theme-np(3, the, [], dog)])])).

% ---------------------------------------------------------------------------
% Passive: the same roles in the other word order
% ---------------------------------------------------------------------------

fixture(passive_of_chase, passive, "The dog was chased by the cat.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, chased, chase),
                [agent-np(5, the, [], cat), theme-np(0, the, [], dog)])])).

fixture(passive_of_chase_swapped, passive, "The cat was chased by the dog.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, chased, chase),
                [agent-np(5, the, [], dog), theme-np(0, the, [], cat)])])).

fixture(passive_plural, passive, "The old dogs were followed by a cool cat.", [],
    expect(complete, none, 1, [
        reading(passive, v(4, followed, follow),
                [agent-np(6, a, [cool], cat), theme-np(0, the, [old], dogs/dog)])])).

% "was" and "were" go with the first noun phrase, not with the agent.
fixture(was_with_plural_agent, passive, "The dog was chased by the cats.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, chased, chase),
                [agent-np(5, the, [], cats/cat), theme-np(0, the, [], dog)])])).

fixture(were_with_singular_agent, passive, "The dogs were chased by the cat.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, chased, chase),
                [agent-np(5, the, [], cat), theme-np(0, the, [], dogs/dog)])])).

fixture(passive_mass, passive, "Some milk was bought by giants.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, bought, buy),
                [agent-np(5, none, [], giants/giant), theme-np(0, some, [], milk)])])).

fixture(passive_irregular, passive, "The store was seen by the dogs.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, seen, see),
                [agent-np(5, the, [], dogs/dog), theme-np(0, the, [], store)])])).

% The same words as in giant_saw below, but the passive leaves one reading.
fixture(passive_giant_saw, passive, "The wood was cut by the giant saw.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, cut, cut),
                [agent-np(5, the, [giant], saw), theme-np(0, the, [], wood)])])).

% ---------------------------------------------------------------------------
% Motion, with and without a purpose
% ---------------------------------------------------------------------------

fixture(go_to_store, motion, "The cool cat went to the store.", [],
    expect(complete, none, 1, [
        reading(motion, v(3, went, go),
                [agent-np(0, the, [cool], cat), destination-np(5, the, [], store)])])).

fixture(run_to_store, motion, "The dog ran to a big store.", [],
    expect(complete, none, 1, [
        reading(motion, v(2, ran, run),
                [agent-np(0, the, [], dog), destination-np(4, a, [big], store)])])).

fixture(walk_to_stores, motion, "Cats walked to the old stores.", [],
    expect(complete, none, 1, [
        reading(motion, v(1, walked, walk),
                [agent-np(0, none, [], cats/cat),
                 destination-np(3, the, [old], stores/store)])])).

% The sentence the plan started from. The buyer is the traveller, and the
% purchase is intended, not reported as done.
fixture(buy_some_smokes, motion_purpose,
    "The cool cat went to the store to buy some smokes.", [],
    expect(complete, none, 1, [
        reading(motion_purpose, v(3, went, go),
                [agent-np(0, the, [cool], cat), destination-np(5, the, [], store)],
                v(8, buy, buy),
                [agent-np(0, the, [cool], cat), theme-np(9, some, [], smokes/smoke)])])).

fixture(run_to_see, motion_purpose, "The dogs ran to the store to see the cats.", [],
    expect(complete, none, 1, [
        reading(motion_purpose, v(2, ran, run),
                [agent-np(0, the, [], dogs/dog), destination-np(4, the, [], store)],
                v(7, see, see),
                [agent-np(0, the, [], dogs/dog), theme-np(8, the, [], cats/cat)])])).

% "light" is an adjective, a noun and a verb. Only the verb fits here.
fixture(light_as_verb, motion_purpose, "The cat went to the store to light a smoke.", [],
    expect(complete, none, 1, [
        reading(motion_purpose, v(2, went, go),
                [agent-np(0, the, [], cat), destination-np(4, the, [], store)],
                v(7, light, light),
                [agent-np(0, the, [], cat), theme-np(8, a, [], smoke)])])).

% ---------------------------------------------------------------------------
% Words with several classes, and sentences with several parses
% ---------------------------------------------------------------------------

fixture(light_twice, ambiguous_words, "The light cat saw the light.", [],
    expect(complete, none, 1, [
        reading(transitive, v(3, saw, see),
                [agent-np(0, the, [light], cat), theme-np(4, the, [], light)])])).

fixture(saw_as_noun, ambiguous_words, "The saw cut the wood.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, cut, cut),
                [agent-np(0, the, [], saw), theme-np(3, the, [], wood)])])).

% Two real parses: a giant looked at cut wood, or a huge saw sliced wood.
% "the giant saw" and "cut wood" are each possible, but never together.
fixture(giant_saw, two_parses, "The giant saw cut wood.", [],
    expect(complete, none, 2, [
        reading(transitive, v(2, saw, see),
                [agent-np(0, the, [], giant), theme-np(3, none, [cut], wood)]),
        reading(transitive, v(3, cut, cut),
                [agent-np(0, the, [giant], saw), theme-np(4, none, [], wood)])])).

% One more word settles it.
fixture(giant_saw_settled, two_parses, "The giant saw cut the wood.", [],
    expect(complete, none, 1, [
        reading(transitive, v(3, cut, cut),
                [agent-np(0, the, [giant], saw), theme-np(4, the, [], wood)])])).

% "axes" is the plural of two different nouns.
fixture(two_lemmas, two_parses, "The giant cut the axes.", [],
    expect(complete, none, 2, [
        reading(transitive, v(2, cut, cut),
                [agent-np(0, the, [], giant), theme-np(3, the, [], axes/axe)]),
        reading(transitive, v(2, cut, cut),
                [agent-np(0, the, [], giant), theme-np(3, the, [], axes/axis)])])).

fixture(two_lemmas_twice, two_parses, "The axes cut the axes.", [],
    expect(complete, none, 4, [
        reading(transitive, v(2, cut, cut),
                [agent-np(0, the, [], axes/axe), theme-np(3, the, [], axes/axe)]),
        reading(transitive, v(2, cut, cut),
                [agent-np(0, the, [], axes/axe), theme-np(3, the, [], axes/axis)]),
        reading(transitive, v(2, cut, cut),
                [agent-np(0, the, [], axes/axis), theme-np(3, the, [], axes/axe)]),
        reading(transitive, v(2, cut, cut),
                [agent-np(0, the, [], axes/axis), theme-np(3, the, [], axes/axis)])])).

% "the sheep" can be one or many. The output doesn't record number, so this
% is one reading with two derivations. The two counts must not be mixed.
fixture(one_or_many_sheep, derivations, "The dog chased the sheep.", [],
    expect(complete, none, 2, [
        reading(transitive, v(2, chased, chase),
                [agent-np(0, the, [], dog), theme-np(3, the, [], sheep)])])).

fixture(sheep_and_sheep, derivations, "The sheep chased the sheep.", [],
    expect(complete, none, 4, [
        reading(transitive, v(2, chased, chase),
                [agent-np(0, the, [], sheep), theme-np(3, the, [], sheep)])])).

fixture(a_sheep, derivations, "A sheep followed the dog.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, followed, follow),
                [agent-np(0, a, [], sheep), theme-np(3, the, [], dog)])])).

fixture(some_sheep, derivations, "The dog followed some sheep.", [],
    expect(complete, none, 1, [
        reading(transitive, v(2, followed, follow),
                [agent-np(0, the, [], dog), theme-np(3, some, [], sheep)])])).

fixture(sheep_was, derivations, "The sheep was seen by the dog.", [],
    expect(complete, none, 1, [
        reading(passive, v(3, seen, see),
                [agent-np(5, the, [], dog), theme-np(0, the, [], sheep)])])).

% ---------------------------------------------------------------------------
% no_parse: every word is known and nothing fits
% ---------------------------------------------------------------------------

% A valid sentence with junk after it must not be accepted.
fixture(word_after_sentence, no_parse, "The cat chased the dog dog.", [],
    expect(no_parse, none, 0, [])).
fixture(determiner_after_sentence, no_parse, "The cat chased the dog the.", [],
    expect(no_parse, none, 0, [])).
fixture(empty_text, no_parse, "", [],
    expect(no_parse, none, 0, [])).
fixture(only_a_full_stop, no_parse, " . ", [],
    expect(no_parse, none, 0, [])).
fixture(no_object, no_parse, "The cat chased.", [],
    expect(no_parse, none, 0, [])).
fixture(no_subject, no_parse, "Chased the dog.", [],
    expect(no_parse, none, 0, [])).
fixture(no_verb, no_parse, "The cat the dog.", [],
    expect(no_parse, none, 0, [])).
fixture(no_destination, no_parse, "The cat went.", [],
    expect(no_parse, none, 0, [])).
fixture(no_to, no_parse, "The cat went the store.", [],
    expect(no_parse, none, 0, [])).
fixture(no_purpose_object, no_parse, "The cat went to the store to buy.", [],
    expect(no_parse, none, 0, [])).
fixture(wrong_frame, no_parse, "The cat chased to the store.", [],
    expect(no_parse, none, 0, [])).
fixture(past_after_to, no_parse, "The cat went to the store to bought some smokes.", [],
    expect(no_parse, none, 0, [])).
fixture(past_in_passive, no_parse, "The dog was saw by the cat.", [],
    expect(no_parse, none, 0, [])).
fixture(participle_as_past, no_parse, "The cat seen the dog.", [],
    expect(no_parse, none, 0, [])).
fixture(bare_singular, no_parse, "Cat chased the dog.", [],
    expect(no_parse, none, 0, [])).
fixture(a_with_plural, no_parse, "A cats chased the dog.", [],
    expect(no_parse, none, 0, [])).
fixture(a_with_mass, no_parse, "The cat bought a milk.", [],
    expect(no_parse, none, 0, [])).
fixture(some_with_singular, no_parse, "Some cat chased the dog.", [],
    expect(no_parse, none, 0, [])).
fixture(was_with_plural, no_parse, "The dogs was chased by the cat.", [],
    expect(no_parse, none, 0, [])).
fixture(were_with_plural_agent, no_parse, "The dog were chased by the cats.", [],
    expect(no_parse, none, 0, [])).
fixture(were_with_singular, no_parse, "The dog were chased by the cat.", [],
    expect(no_parse, none, 0, [])).
% No rule recognises a clause inside a clause, so it isn't named.
fixture(nested_clauses, no_parse,
    "The cat that chased the dog that saw the sheep went to the store.", [],
    expect(no_parse, none, 0, [])).

% ---------------------------------------------------------------------------
% unsupported: a rule names the construction that is left out
% ---------------------------------------------------------------------------

fixture(second_sentence_junk, unsupported, "the cat chased the dog . dog", [],
    expect(unsupported(second_sentence), none, 0, [])).
fixture(second_sentence, unsupported, "The cat chased the dog. The dog chased the cat.", [],
    expect(unsupported(second_sentence), none, 0, [])).
fixture(with_after_object, unsupported, "The cat saw the dog with the light.", [],
    expect(unsupported(with_phrase), none, 0, [])).
fixture(with_after_subject, unsupported, "The cat with the light saw the dog.", [],
    expect(unsupported(with_phrase), none, 0, [])).
fixture(two_subjects, unsupported, "The cat and the dog chased the sheep.", [],
    expect(unsupported(coordination), none, 0, [])).
fixture(two_objects, unsupported, "The cat chased the dog and the sheep.", [],
    expect(unsupported(coordination), none, 0, [])).
fixture(two_clauses, unsupported, "The cat ran to the store and the dog followed the cat.", [],
    expect(unsupported(coordination), none, 0, [])).
fixture(relative_subject, unsupported, "The cat that chased the dog went to the store.", [],
    expect(unsupported(relative_clause), none, 0, [])).
fixture(relative_object, unsupported, "The cat chased the dog that followed the sheep.", [],
    expect(unsupported(relative_clause), none, 0, [])).
fixture(negated, unsupported, "The cat did not chase the dog.", [],
    expect(unsupported(negation), none, 0, [])).
fixture(passive_without_agent, unsupported, "The dog was chased.", [],
    expect(unsupported(agentless_passive), none, 0, [])).
fixture(three_adjectives, unsupported, "The cool big old cat chased the dog.", [],
    expect(unsupported(too_many_adjectives), none, 0, [])).
fixture(five_adjectives, unsupported, "The dog chased the cool big old light giant cat.", [],
    expect(unsupported(too_many_adjectives), none, 0, [])).
fixture(second_destination, unsupported, "The cat went to the store to the dog.", [],
    expect(unsupported(second_destination), none, 0, [])).
fixture(second_purpose, unsupported,
    "The cat went to the store to buy some smokes to see the dog.", [],
    expect(unsupported(second_purpose), none, 0, [])).
% Who does the seeing? Only motion sentences settle that here.
fixture(purpose_after_chase, unsupported, "The cat chased the dog to see the store.", [],
    expect(unsupported(purpose_without_motion), none, 0, [])).

% The parse is returned, but the status is not `complete`: the likelier
% reading, "went in order to cut wood", is outside this grammar.
fixture(went_to_cut_wood, unsupported_with_parse, "The cat went to cut wood.", [],
    expect(unsupported(purpose_without_destination), none, 1, [
        reading(motion, v(2, went, go),
                [agent-np(0, the, [], cat), destination-np(4, none, [cut], wood)])])).

% Within two adjectives the verb is "saw". The other reading, a light saw
% that cut wood, has three.
fixture(old_giant_light_saw, unsupported_with_parse, "The old giant light saw cut wood.", [],
    expect(unsupported(too_many_adjectives), none, 1, [
        reading(transitive, v(4, saw, see),
                [agent-np(0, the, [old, giant], light), theme-np(5, none, [cut], wood)])])).

% ---------------------------------------------------------------------------
% Unknown words, limits, and two faults at once
% ---------------------------------------------------------------------------

fixture(unknown_word, oov, "The zebra chased the yak.", [],
    expect(oov(zebra), token(1), none, [])).
fixture(unknown_after_valid_prefix, oov, "The cat chased the dog quickly.", [],
    expect(oov(quickly), token(5), none, [])).
fixture(question_mark, oov, "The cat chased the dog?", [],
    expect(oov(?), token(5), none, [])).
fixture(contraction, oov, "The cat didn't chase the dog.", [],
    expect(oov('didn\'t'), token(2), none, [])).

% 16 words is the limit, and also the longest sentence the grammar has.
fixture(sixteen_words, limits,
    "The cool old cat went to the big old store to buy some cool old smokes.", [],
    expect(complete, none, 1, [
        reading(motion_purpose, v(4, went, go),
                [agent-np(0, the, [cool, old], cat),
                 destination-np(6, the, [big, old], store)],
                v(11, buy, buy),
                [agent-np(0, the, [cool, old], cat),
                 theme-np(12, some, [cool, old], smokes/smoke)])])).
fixture(seventeen_words, limits,
    "The cool old cat went to the big old store to buy some cool old smokes dog.", [],
    expect(incomplete(length), words(17, 16), none, [])).
fixture(seventeen_with_unknown, limits,
    "The zebra old cat went to the big old store to buy some cool old smokes dog.", [],
    expect(incomplete(length), words(17, 16), none, [])).
fixture(seventeen_with_bad_record, limits,
    "The cool old cat went to the big old store to buy some cool old smokes dog.",
    [extra_words([lex(cat, noun(cat, dual, count))])],
    expect(incomplete(length), words(17, 16), none, [])).

% "cut" has exactly four classes in the table. A fifth is over the limit, so
% nothing is parsed from a word that was only partly read.
fixture(fifth_class, limits, "The giant cut the wood.",
    [extra_words([lex(cut, noun(cut, singular, count))])],
    expect(incomplete(cap), classes(2, cut, 5, 4), none, [])).
fixture(unknown_beats_fifth_class, limits, "The giant cut the yak.",
    [extra_words([lex(cut, noun(cut, singular, count))])],
    expect(oov(yak), token(4), none, [])).

% A full list is fine. A dropped parse is not.
fixture(parse_list_full, limits, "The giant saw cut wood.", [max_parses(2)],
    expect(complete, none, 2, [
        reading(transitive, v(2, saw, see),
                [agent-np(0, the, [], giant), theme-np(3, none, [cut], wood)]),
        reading(transitive, v(3, cut, cut),
                [agent-np(0, the, [giant], saw), theme-np(4, none, [], wood)])])).
fixture(parse_list_one_short, limits, "The giant saw cut wood.", [max_parses(1)],
    expect(incomplete(cap), parses(2, 1), 2, [
        reading(transitive, v(2, saw, see),
                [agent-np(0, the, [], giant), theme-np(3, none, [cut], wood)])])).
fixture(no_room_no_parse, limits, "The cat the dog.", [max_parses(0)],
    expect(no_parse, none, 0, [])).
fixture(cap_beats_unsupported, limits, "The cat went to cut wood.", [max_parses(0)],
    expect(incomplete(cap), parses(1, 0), 1, [])).

% A bad record in the word table is reported before anything it could spoil.
fixture(bad_record, bad_records, "The cat chased the dog.",
    [extra_words([lex(dog, noun(dog, dual, count))])],
    expect(invalid_candidate, class(4, dog, noun(dog, dual, count)), none, [])).
fixture(repeated_record, bad_records, "The cat chased the dog.",
    [extra_words([lex(dog, noun(dog, singular, count))])],
    expect(invalid_candidate, class(4, dog, noun(dog, singular, count)), none, [])).
fixture(bad_record_beats_unknown, bad_records, "The zebra chased the dog.",
    [extra_words([lex(dog, noun(dog, dual, count))])],
    expect(invalid_candidate, class(4, dog, noun(dog, dual, count)), none, [])).
fixture(late_bad_record_beats_full_list, bad_records, "The giant saw cut wood.",
    [max_parses(1), extra_words([lex(wood, timber)])],
    expect(invalid_candidate, class(4, wood, timber), none, [])).

% ---------------------------------------------------------------------------
% Broken input
% ---------------------------------------------------------------------------

fixture(not_text, malformed, 42, [],
    expect(malformed, input, none, [])).
fixture(wrong_position, malformed,
    tokens([token(0, dogs, span(0, 4)), token(2, chased, span(5, 11))]), [],
    expect(malformed, token(1), none, [])).
fixture(backward_span, malformed,
    tokens([token(0, dogs, span(4, 0))]), [],
    expect(malformed, token(0), none, [])).
fixture(malformed_beats_length, malformed,
    tokens([token(0, w, span(0, 1)), token(1, w, span(1, 2)), token(2, w, span(2, 3)),
            token(3, w, span(3, 4)), token(4, w, span(4, 5)), token(5, w, span(5, 6)),
            token(6, w, span(6, 7)), token(7, w, span(7, 8)), token(8, w, span(8, 9)),
            token(9, w, span(9, 10)), token(10, w, span(10, 11)), token(11, w, span(11, 12)),
            token(12, w, span(12, 13)), token(13, w, span(13, 14)), token(14, w, span(14, 15)),
            token(15, w, span(15, 16)), token(16, 7, span(16, 17))]), [],
    expect(malformed, token(16), none, [])).

% ---------------------------------------------------------------------------
% Word families the rules were never tried on. The test adds their rows.
% ---------------------------------------------------------------------------

held_out_words([
    lex(nurse,   noun(nurse, singular, count)),
    lex(letter,  noun(letter, singular, count)),
    lex(letters, noun(letter, plural, count)),
    lex(clinic,  noun(clinic, singular, count)),
    lex(quiet,   adjective(quiet)),
    lex(tired,   adjective(tired)),
    lex(wrote,   verb(write, past, transitive)),
    lex(written, verb(write, participle, transitive)),
    lex(write,   verb(write, base, transitive)),
    lex(read,    verb(read, past, transitive)),
    lex(read,    verb(read, participle, transitive)),
    lex(read,    verb(read, base, transitive)),
    lex(hurried, verb(hurry, past, motion))
]).

fixture(held_out_active, held_out, "The tired nurse wrote some letters.", [held_out],
    expect(complete, none, 1, [
        reading(transitive, v(3, wrote, write),
                [agent-np(0, the, [tired], nurse), theme-np(4, some, [], letters/letter)])])).
fixture(held_out_passive, held_out, "The letters were written by a quiet nurse.", [held_out],
    expect(complete, none, 1, [
        reading(passive, v(3, written, write),
                [agent-np(5, a, [quiet], nurse), theme-np(0, the, [], letters/letter)])])).
fixture(held_out_purpose, held_out, "A nurse hurried to the clinic to read the letter.", [held_out],
    expect(complete, none, 1, [
        reading(motion_purpose, v(2, hurried, hurry),
                [agent-np(0, a, [], nurse), destination-np(4, the, [], clinic)],
                v(7, read, read),
                [agent-np(0, a, [], nurse), theme-np(8, the, [], letter)])])).
fixture(held_out_wrong_form, held_out, "The letter was wrote by the nurse.", [held_out],
    expect(no_parse, none, 0, [])).
fixture(held_out_not_loaded, held_out, "The nurse wrote a letter.", [],
    expect(oov(nurse), token(1), none, [])).

% ---------------------------------------------------------------------------
% Four outputs written out in full
% ---------------------------------------------------------------------------

full_facts(buy_some_smokes, [[
    entity(h1, x1, cat),
    np(h1, x1, span(0, 3), head(2), det(the, definite)),
    modifier(h1, x1, cool, span(1, 2)),
    entity(h1, x2, store),
    np(h1, x2, span(5, 7), head(6), det(the, definite)),
    entity(h1, x3, smoke),
    np(h1, x3, span(9, 11), head(10), det(some, indefinite_quantity)),
    event(h1, e1, go, asserted),
    role(h1, e1, agent, x1),
    role(h1, e1, destination, x2),
    event(h1, e2, buy, intended),
    role(h1, e2, agent, x1),
    role(h1, e2, theme, x3),
    purpose(h1, e1, e2),
    unit(h1, u1, x1, span(1, 2), token, cool),
    unit(h1, u2, x1, span(2, 3), token, cat),
    unit(h1, u3, e1, span(3, 4), token, went),
    unit(h1, u4, x2, span(6, 7), token, store),
    unit(h1, u5, e2, span(8, 9), token, buy),
    unit(h1, u6, x3, span(10, 11), token, smokes)
]]).

full_facts(passive_of_chase, [[
    entity(h1, x1, dog),
    np(h1, x1, span(0, 2), head(1), det(the, definite)),
    entity(h1, x2, cat),
    np(h1, x2, span(5, 7), head(6), det(the, definite)),
    event(h1, e1, chase, asserted),
    role(h1, e1, agent, x2),
    role(h1, e1, theme, x1),
    unit(h1, u1, x1, span(1, 2), token, dog),
    unit(h1, u2, e1, span(3, 4), token, chased),
    unit(h1, u3, x2, span(6, 7), token, cat)
]]).

full_facts(grey_is_gray, [[
    entity(h1, x1, cat),
    np(h1, x1, span(0, 3), head(2), det(the, definite)),
    modifier(h1, x1, gray, span(1, 2)),
    entity(h1, x2, dog),
    np(h1, x2, span(4, 7), head(6), det(a, indefinite_singular)),
    modifier(h1, x2, gray, span(5, 6)),
    event(h1, e1, chase, asserted),
    role(h1, e1, agent, x1),
    role(h1, e1, theme, x2),
    unit(h1, u1, x1, span(1, 2), token, grey),
    unit(h1, u2, x1, span(2, 3), token, cat),
    unit(h1, u3, e1, span(3, 4), token, chased),
    unit(h1, u4, x2, span(5, 6), token, gray),
    unit(h1, u5, x2, span(6, 7), token, dog)
]]).

full_facts(giant_saw, [[
    entity(h1, x1, giant),
    np(h1, x1, span(0, 2), head(1), det(the, definite)),
    entity(h1, x2, wood),
    np(h1, x2, span(3, 5), head(4), det(none, unexpressed)),
    modifier(h1, x2, cut, span(3, 4)),
    event(h1, e1, see, asserted),
    role(h1, e1, agent, x1),
    role(h1, e1, theme, x2),
    unit(h1, u1, x1, span(1, 2), token, giant),
    unit(h1, u2, e1, span(2, 3), token, saw),
    unit(h1, u3, x2, span(3, 4), token, cut),
    unit(h1, u4, x2, span(4, 5), token, wood)
], [
    entity(h2, x1, saw),
    np(h2, x1, span(0, 3), head(2), det(the, definite)),
    modifier(h2, x1, giant, span(1, 2)),
    entity(h2, x2, wood),
    np(h2, x2, span(4, 5), head(4), det(none, unexpressed)),
    event(h2, e1, cut, asserted),
    role(h2, e1, agent, x1),
    role(h2, e1, theme, x2),
    unit(h2, u1, x1, span(1, 2), token, giant),
    unit(h2, u2, x1, span(2, 3), token, saw),
    unit(h2, u3, e1, span(3, 4), token, cut),
    unit(h2, u4, x2, span(4, 5), token, wood)
]]).
