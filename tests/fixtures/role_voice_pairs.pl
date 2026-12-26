:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Pairs of sentences with answers: does one settle the other? Voice, swapped
% roles, negation, reported speech, days and pronouns.
%
% bounded_grammar_fixtures.pl says what single sentences mean. This file says
% how two sentences compare. All of it is made up. One Claude session wrote
% the sentences and the answers. Other Claude sessions and Gemini read them
% blind; see role_voice_pairs_readings.tsv and role_voice_pairs_disputes.md.
% No person has checked it yet. Nothing has been scored on it.
%
% It can show that a mechanism works, not that it helps on real text. Six
% scenes repeat the same nine pairs, so those are not 54 separate samples.
%
%   pair(Id, Group, Given, Sentence1, Sentence2, Forward, Backward)
%
% Forward: if sentence 1 is true, is sentence 2 true? Backward: the reverse.
%
%   yes      it must be true
%   no       it can't be true
%   open     it could be either; sentence 1 doesn't settle it
%   depends  sentence 1 or 2 has two readings, and they give different answers
%
% How to read a pair:
%   1. The same words name the same people, animals and things in both
%      sentences ("the dog" is one dog), unless Given says otherwise. A name
%      and a description, such as "Sam" and "the nurse", may be two people.
%   2. Without a day, both sentences are about one occasion, the same in both.
%      If just one of them names a day, "chased" only says that it happened at
%      some time, so "chased on Monday" settles it. "Did not chase" is about
%      one unnamed occasion, so it says nothing about Monday. "Never" covers
%      every day.
%   3. More than one thing can happen on an occasion. The dog and the cat can
%      each chase the other, so swapped roles are `open`, not `no`, unless
%      both can't be true.
%   4. Judge what the sentence claims, not what is likely or hinted at. What
%      Alice said may be false. What she knew, or did not know, is taken as
%      fact: that is how this file reads "know", not a law of logic.
%   5. "Did not chase because ..." has two readings: no chase, for that reason,
%      or a chase, but for another reason.
%
% Two scores follow from the answers and should be reported apart: the same
% claim (yes and yes) and a conflict (no and no).
%
% Given is `none` or given(Text, Rename). Text is for the reader. Rename
% changes who is meant in sentence 2, as [dog-other_dog], or is [].
%
%   means(Sentence, Readings)
%
% says who did what to whom: a list of events, or either(List1, List2) for a
% sentence with two readings. ev(Verb, Polarity, Roles) uses the parser's role
% names, so `theme` is what the Notion note calls the patient. A role can hold
% an event: what Alice said is not claimed by the sentence itself.

:- module(role_voice_pairs, [
    pair/7,
    pair_count/1,
    means/2,
    swap_means_same/1,
    swap_cannot_hold/1
]).

% Raise this together with the list. A lost pair then fails the suite.
pair_count(127).

% For the checks on this file only. Swapping the two roles says the same thing:
swap_means_same(meet).
swap_means_same(married_to).
swap_means_same(shake_hands).

% Both orders can't be true together, under what the pair is given. In general
% they can: two finals, or two arrivals.
swap_cannot_hold(beat).             % given one final
swap_cannot_hold(arrive_before).    % given one arrival each
swap_cannot_hold(older).

% ---------------------------------------------------------------------------
% The pairs
% ---------------------------------------------------------------------------

% chase: dog and cat
pair(chase_voice, voice, none,
    "The dog chased the cat.", "The cat was chased by the dog.", yes, yes).
pair(chase_negated_voice, voice, none,
    "The cat was not chased by the dog.", "The dog did not chase the cat.", yes, yes).
pair(chase_swap, swap, none,
    "The dog chased the cat.", "The cat chased the dog.", open, open).
pair(chase_swap_passive, swap, none,
    "The dog chased the cat.", "The dog was chased by the cat.", open, open).
pair(chase_negated, negation, none,
    "The dog chased the cat.", "The dog did not chase the cat.", no, no).
pair(chase_negated_passive, negation, none,
    "The cat was chased by the dog.", "The dog did not chase the cat.", no, no).
pair(chase_negated_swap, negation, none,
    "The dog chased the cat.", "The cat did not chase the dog.", open, open).
pair(chase_agent_left_out, left_out, none,
    "The dog chased the cat.", "The cat was chased.", yes, open).
pair(chase_nobody_did, left_out, none,
    "The dog did not chase the cat.", "The cat was not chased.", open, yes).

% follow: giant and sheep
pair(follow_voice, voice, none,
    "The giant followed the sheep.", "The sheep was followed by the giant.", yes, yes).
pair(follow_negated_voice, voice, none,
    "The sheep was not followed by the giant.", "The giant did not follow the sheep.", yes, yes).
pair(follow_swap, swap, none,
    "The giant followed the sheep.", "The sheep followed the giant.", open, open).
pair(follow_swap_passive, swap, none,
    "The giant followed the sheep.", "The giant was followed by the sheep.", open, open).
pair(follow_negated, negation, none,
    "The giant followed the sheep.", "The giant did not follow the sheep.", no, no).
pair(follow_negated_passive, negation, none,
    "The sheep was followed by the giant.", "The giant did not follow the sheep.", no, no).
pair(follow_negated_swap, negation, none,
    "The giant followed the sheep.", "The sheep did not follow the giant.", open, open).
pair(follow_agent_left_out, left_out, none,
    "The sheep was followed.", "The giant followed the sheep.", open, yes).
pair(follow_nobody_did, left_out, none,
    "The sheep was not followed.", "The giant did not follow the sheep.", yes, open).

% see: cat and giant
pair(see_voice, voice, none,
    "The cat saw the giant.", "The giant was seen by the cat.", yes, yes).
pair(see_negated_voice, voice, none,
    "The giant was not seen by the cat.", "The cat did not see the giant.", yes, yes).
pair(see_swap, swap, none,
    "The cat saw the giant.", "The giant saw the cat.", open, open).
pair(see_swap_passive, swap, none,
    "The cat saw the giant.", "The cat was seen by the giant.", open, open).
pair(see_negated, negation, none,
    "The cat saw the giant.", "The cat did not see the giant.", no, no).
pair(see_negated_passive, negation, none,
    "The giant was seen by the cat.", "The cat did not see the giant.", no, no).
pair(see_negated_swap, negation, none,
    "The cat saw the giant.", "The giant did not see the cat.", open, open).
pair(see_agent_left_out, left_out, none,
    "The cat saw the giant.", "The giant was seen.", yes, open).
pair(see_nobody_did, left_out, none,
    "The cat did not see the giant.", "The giant was not seen.", open, yes).

% help: nurse and baker
pair(help_voice, voice, none,
    "The nurse helped the baker.", "The baker was helped by the nurse.", yes, yes).
pair(help_negated_voice, voice, none,
    "The baker was not helped by the nurse.", "The nurse did not help the baker.", yes, yes).
pair(help_swap, swap, none,
    "The nurse helped the baker.", "The baker helped the nurse.", open, open).
pair(help_swap_passive, swap, none,
    "The nurse helped the baker.", "The nurse was helped by the baker.", open, open).
pair(help_negated, negation, none,
    "The nurse helped the baker.", "The nurse did not help the baker.", no, no).
pair(help_negated_passive, negation, none,
    "The baker was helped by the nurse.", "The nurse did not help the baker.", no, no).
pair(help_negated_swap, negation, none,
    "The nurse helped the baker.", "The baker did not help the nurse.", open, open).
pair(help_agent_left_out, left_out, none,
    "The baker was helped.", "The nurse helped the baker.", open, yes).
pair(help_nobody_did, left_out, none,
    "The baker was not helped.", "The nurse did not help the baker.", yes, open).

% phone: teacher and driver
pair(phone_voice, voice, none,
    "The teacher phoned the driver.", "The driver was phoned by the teacher.", yes, yes).
pair(phone_negated_voice, voice, none,
    "The driver was not phoned by the teacher.", "The teacher did not phone the driver.", yes, yes).
pair(phone_swap, swap, none,
    "The teacher phoned the driver.", "The driver phoned the teacher.", open, open).
pair(phone_swap_passive, swap, none,
    "The teacher phoned the driver.", "The teacher was phoned by the driver.", open, open).
pair(phone_negated, negation, none,
    "The teacher phoned the driver.", "The teacher did not phone the driver.", no, no).
pair(phone_negated_passive, negation, none,
    "The driver was phoned by the teacher.", "The teacher did not phone the driver.", no, no).
pair(phone_negated_swap, negation, none,
    "The teacher phoned the driver.", "The driver did not phone the teacher.", open, open).
pair(phone_agent_left_out, left_out, none,
    "The teacher phoned the driver.", "The driver was phoned.", yes, open).
pair(phone_nobody_did, left_out, none,
    "The teacher did not phone the driver.", "The driver was not phoned.", open, yes).

% visit: singer and painter
pair(visit_voice, voice, none,
    "The singer visited the painter.", "The painter was visited by the singer.", yes, yes).
pair(visit_negated_voice, voice, none,
    "The painter was not visited by the singer.", "The singer did not visit the painter.", yes, yes).
pair(visit_swap, swap, none,
    "The singer visited the painter.", "The painter visited the singer.", open, open).
pair(visit_swap_passive, swap, none,
    "The singer visited the painter.", "The singer was visited by the painter.", open, open).
pair(visit_negated, negation, none,
    "The singer visited the painter.", "The singer did not visit the painter.", no, no).
pair(visit_negated_passive, negation, none,
    "The painter was visited by the singer.", "The singer did not visit the painter.", no, no).
pair(visit_negated_swap, negation, none,
    "The singer visited the painter.", "The painter did not visit the singer.", open, open).
pair(visit_agent_left_out, left_out, none,
    "The painter was visited.", "The singer visited the painter.", open, yes).
pair(visit_nobody_did, left_out, none,
    "The painter was not visited.", "The singer did not visit the painter.", yes, open).

% Swapping that changes nothing, and swapping that can't both be true
pair(meet_swap, swap_control, none,
    "The nurse met the baker.", "The baker met the nurse.", yes, yes).
pair(married_swap, swap_control, none,
    "The singer is married to the painter.", "The painter is married to the singer.", yes, yes).
pair(shake_hands_swap, swap_control, none,
    "The guard shook hands with the farmer.", "The farmer shook hands with the guard.", yes, yes).
pair(meet_negated_swap, swap_control, none,
    "The nurse met the baker.", "The baker did not meet the nurse.", no, no).
pair(married_negated_swap, swap_control, none,
    "The singer is married to the painter.", "The painter is not married to the singer.", no, no).
pair(beat_swap, swap_control,
    given("There was one final.", []),
    "The nurse beat the baker in the final.", "The baker beat the nurse in the final.", no, no).
pair(beat_swap_passive, swap_control,
    given("There was one final.", []),
    "The nurse beat the baker in the final.", "The nurse was beaten by the baker in the final.", no, no).
pair(older_swap, swap_control, none,
    "The singer is older than the painter.", "The painter is older than the singer.", no, no).
pair(arrive_before_swap, swap_control,
    given("The guard and the farmer each arrived once.", []),
    "The guard arrived before the farmer.", "The farmer arrived before the guard.", no, no).
pair(older_negated_swap, swap_control, none,
    "The singer is older than the painter.", "The painter is not older than the singer.", yes, open).

% Said, supposed, wanted: what the sentence itself claims
pair(said_voice, scope, none,
    "Alice said that the dog chased the cat.", "Alice said that the cat was chased by the dog.", yes, yes).
pair(said_is_not_so, scope, none,
    "Alice said that the dog chased the cat.", "The dog chased the cat.", open, open).
pair(quoted_is_not_so, scope, none,
    "Alice said, \"The dog chased the cat.\"", "The dog chased the cat.", open, open).
pair(said_does_not_conflict, scope, none,
    "Alice said that the dog chased the cat.", "The dog did not chase the cat.", open, open).
pair(said_or_not, scope, none,
    "Alice said that the dog chased the cat.", "Alice did not say that the dog chased the cat.", no, no).
pair(not_said_is_not_denied, scope, none,
    "Alice did not say that the dog chased the cat.", "The dog did not chase the cat.", open, open).
pair(denied_is_not_so, scope, none,
    "Alice denied that the dog chased the cat.", "The dog did not chase the cat.", open, open).
pair(knew_so_it_happened, scope, none,
    "Alice knew that the dog chased the cat.", "The dog chased the cat.", yes, open).
pair(did_not_know_but_it_happened, scope, none,
    "Alice did not know that the dog chased the cat.", "The dog chased the cat.", yes, open).
pair(did_not_know_conflicts, scope, none,
    "The dog did not chase the cat.", "Alice did not know that the dog chased the cat.", no, no).
pair(if_condition, scope, none,
    "If the dog chased the cat, the cat ran home.", "The dog chased the cat.", open, open).
pair(if_result, scope, none,
    "If the dog chased the cat, the cat ran home.", "The cat did not run home.", open, open).
pair(because_cause, scope, none,
    "Because the dog chased the cat, the cat ran home.", "The dog chased the cat.", yes, open).
pair(because_result, scope, none,
    "The cat ran home.", "Because the dog chased the cat, the cat ran home.", open, yes).
pair(wanted_is_not_did, scope, none,
    "The dog wanted to chase the cat.", "The dog chased the cat.", open, open).
pair(failed_to, scope, none,
    "The dog failed to catch the cat.", "The dog caught the cat.", no, no).
pair(managed_to, scope, none,
    "The dog managed to catch the cat.", "The dog did not catch the cat.", no, no).
pair(went_to_buy_is_not_bought, scope, none,
    "The giant went to the store to buy milk.", "The giant bought milk.", open, open).
pair(went_to_buy_still_went, scope, none,
    "The giant went to the store.", "The giant went to the store to buy milk.", open, yes).

% What does 'not' reach?
pair(chase_not_because_did, negation_scope, none,
    "The dog did not chase the cat because the guard shouted.", "The dog chased the cat.", depends, depends).
pair(chase_not_because_did_not, negation_scope, none,
    "The dog did not chase the cat because the guard shouted.", "The dog did not chase the cat.", depends, depends).
pair(chase_because_first_did, negation_scope, none,
    "Because the guard shouted, the dog did not chase the cat.", "The dog chased the cat.", no, no).
pair(chase_because_first_did_not, negation_scope, none,
    "Because the guard shouted, the dog did not chase the cat.", "The dog did not chase the cat.", yes, open).
pair(chase_but_not_because_did, negation_scope, none,
    "The dog chased the cat, but not because the guard shouted.", "The dog chased the cat.", yes, open).
pair(chase_but_not_because_did_not, negation_scope, none,
    "The dog chased the cat, but not because the guard shouted.", "The dog did not chase the cat.", no, no).
pair(help_not_because_did, negation_scope, none,
    "The nurse did not help the baker because the guard shouted.", "The nurse helped the baker.", depends, depends).
pair(help_not_because_did_not, negation_scope, none,
    "The nurse did not help the baker because the guard shouted.", "The nurse did not help the baker.", depends, depends).
pair(help_because_first_did, negation_scope, none,
    "Because the guard shouted, the nurse did not help the baker.", "The nurse helped the baker.", no, no).
pair(help_because_first_did_not, negation_scope, none,
    "Because the guard shouted, the nurse did not help the baker.", "The nurse did not help the baker.", yes, open).
pair(help_but_not_because_did, negation_scope, none,
    "The nurse helped the baker, but not because the guard shouted.", "The nurse helped the baker.", yes, open).
pair(help_but_not_because_did_not, negation_scope, none,
    "The nurse helped the baker, but not because the guard shouted.", "The nurse did not help the baker.", no, no).

% Days
pair(chase_same_day_negated, time, none,
    "The dog chased the cat on Monday.", "The dog did not chase the cat on Monday.", no, no).
pair(chase_other_day_negated, time, none,
    "The dog chased the cat on Monday.", "The dog did not chase the cat on Tuesday.", open, open).
pair(chase_other_day, time, none,
    "The dog chased the cat on Monday.", "The dog chased the cat on Tuesday.", open, open).
pair(chase_same_day_voice, time, none,
    "The dog chased the cat on Monday.", "On Monday, the cat was chased by the dog.", yes, yes).
pair(chase_day_left_out, time, none,
    "The dog chased the cat.", "The dog chased the cat on Monday.", open, yes).
pair(help_same_day_negated, time, none,
    "The nurse helped the baker on Monday.", "The nurse did not help the baker on Monday.", no, no).
pair(help_other_day_negated, time, none,
    "The nurse helped the baker on Monday.", "The nurse did not help the baker on Tuesday.", open, open).
pair(help_other_day, time, none,
    "The nurse helped the baker on Monday.", "The nurse helped the baker on Tuesday.", open, open).
pair(help_same_day_voice, time, none,
    "The nurse helped the baker on Monday.", "On Monday, the baker was helped by the nurse.", yes, yes).
pair(help_day_left_out, time, none,
    "The nurse helped the baker.", "The nurse helped the baker on Monday.", open, yes).
pair(undated_not_and_monday, time, none,
    "The dog did not chase the cat.", "The dog chased the cat on Monday.", open, open).
pair(undated_not_and_not_monday, time, none,
    "The dog did not chase the cat.", "The dog did not chase the cat on Monday.", open, open).
pair(not_monday_and_undated, time, none,
    "The dog did not chase the cat on Monday.", "The dog chased the cat.", open, open).
pair(never_and_monday, time, none,
    "The dog never chased the cat.", "The dog chased the cat on Monday.", no, no).
pair(never_and_not_monday, time, none,
    "The dog never chased the cat.", "The dog did not chase the cat on Monday.", yes, open).
pair(never_and_undated_not, time, none,
    "The dog did not chase the cat.", "The dog never chased the cat.", open, yes).
pair(before_and_after, time, none,
    "The dog chased the cat before the rain started.", "The rain started after the dog chased the cat.", yes, yes).

% Who is meant?
pair(name_repeated, reference, none,
    "The dog saw the cat. The dog chased the cat.", "The dog chased the cat.", yes, open).
pair(clear_it, reference, none,
    "The dog was hungry. It chased the cat.", "The dog chased the cat.", yes, open).
pair(clear_it_swapped, reference, none,
    "The dog was hungry. It chased the cat.", "The cat chased the dog.", open, open).
pair(unclear_it_dog, reference, none,
    "The dog chased the cat because it was hungry.", "The dog was hungry.", depends, open).
pair(unclear_it_cat, reference, none,
    "The dog chased the cat because it was hungry.", "The cat was hungry.", depends, open).
pair(unclear_it_does_not_matter, reference, none,
    "The dog chased the cat because it was hungry.", "The dog chased the cat.", yes, open).
pair(two_dogs_negated, reference,
    given("There are two dogs. Sentence 1 is about one of them and sentence 2 about the other. There is one cat.", [dog-other_dog]),
    "The dog chased the cat.", "The dog did not chase the cat.", open, open).
pair(two_dogs_voice, reference,
    given("There are two dogs. Sentence 1 is about one of them and sentence 2 about the other. There is one cat.", [dog-other_dog]),
    "The dog chased the cat.", "The cat was chased by the dog.", open, open).
pair(one_sam_voice, reference, none,
    "Sam helped the baker.", "The baker was helped by Sam.", yes, yes).
pair(one_sam_negated, reference, none,
    "Sam helped the baker.", "Sam did not help the baker.", no, no).
pair(two_sams_voice, reference,
    given("Two different people are called Sam. Sentence 1 is about one of them and sentence 2 about the other.", [sam-other_sam]),
    "Sam helped the baker.", "The baker was helped by Sam.", open, open).
pair(two_sams_negated, reference,
    given("Two different people are called Sam. Sentence 1 is about one of them and sentence 2 about the other.", [sam-other_sam]),
    "Sam helped the baker.", "Sam did not help the baker.", open, open).
pair(sam_and_the_nurse, reference, none,
    "Sam helped the baker.", "The nurse helped the baker.", open, open).
pair(sam_is_the_nurse, reference,
    given("Sam is the nurse.", [nurse-sam]),
    "Sam helped the baker.", "The nurse helped the baker.", yes, yes).
pair(sam_is_the_nurse_negated, reference,
    given("Sam is the nurse.", [nurse-sam]),
    "Sam helped the baker.", "The nurse did not help the baker.", no, no).

% ---------------------------------------------------------------------------
% What each sentence says
% ---------------------------------------------------------------------------

% chase
means("The dog chased the cat.",
    [ev(chase, positive, [agent-dog, theme-cat])]).
means("The cat was chased by the dog.",
    [ev(chase, positive, [agent-dog, theme-cat])]).
means("The cat chased the dog.",
    [ev(chase, positive, [agent-cat, theme-dog])]).
means("The dog was chased by the cat.",
    [ev(chase, positive, [agent-cat, theme-dog])]).
means("The dog did not chase the cat.",
    [ev(chase, negative, [agent-dog, theme-cat])]).
means("The cat was not chased by the dog.",
    [ev(chase, negative, [agent-dog, theme-cat])]).
means("The cat did not chase the dog.",
    [ev(chase, negative, [agent-cat, theme-dog])]).
means("The cat was chased.",
    [ev(chase, positive, [theme-cat])]).
means("The cat was not chased.",
    [ev(chase, negative, [theme-cat])]).

% follow
means("The giant followed the sheep.",
    [ev(follow, positive, [agent-giant, theme-sheep])]).
means("The sheep was followed by the giant.",
    [ev(follow, positive, [agent-giant, theme-sheep])]).
means("The sheep followed the giant.",
    [ev(follow, positive, [agent-sheep, theme-giant])]).
means("The giant was followed by the sheep.",
    [ev(follow, positive, [agent-sheep, theme-giant])]).
means("The giant did not follow the sheep.",
    [ev(follow, negative, [agent-giant, theme-sheep])]).
means("The sheep was not followed by the giant.",
    [ev(follow, negative, [agent-giant, theme-sheep])]).
means("The sheep did not follow the giant.",
    [ev(follow, negative, [agent-sheep, theme-giant])]).
means("The sheep was followed.",
    [ev(follow, positive, [theme-sheep])]).
means("The sheep was not followed.",
    [ev(follow, negative, [theme-sheep])]).

% see
means("The cat saw the giant.",
    [ev(see, positive, [agent-cat, theme-giant])]).
means("The giant was seen by the cat.",
    [ev(see, positive, [agent-cat, theme-giant])]).
means("The giant saw the cat.",
    [ev(see, positive, [agent-giant, theme-cat])]).
means("The cat was seen by the giant.",
    [ev(see, positive, [agent-giant, theme-cat])]).
means("The cat did not see the giant.",
    [ev(see, negative, [agent-cat, theme-giant])]).
means("The giant was not seen by the cat.",
    [ev(see, negative, [agent-cat, theme-giant])]).
means("The giant did not see the cat.",
    [ev(see, negative, [agent-giant, theme-cat])]).
means("The giant was seen.",
    [ev(see, positive, [theme-giant])]).
means("The giant was not seen.",
    [ev(see, negative, [theme-giant])]).

% help
means("The nurse helped the baker.",
    [ev(help, positive, [agent-nurse, theme-baker])]).
means("The baker was helped by the nurse.",
    [ev(help, positive, [agent-nurse, theme-baker])]).
means("The baker helped the nurse.",
    [ev(help, positive, [agent-baker, theme-nurse])]).
means("The nurse was helped by the baker.",
    [ev(help, positive, [agent-baker, theme-nurse])]).
means("The nurse did not help the baker.",
    [ev(help, negative, [agent-nurse, theme-baker])]).
means("The baker was not helped by the nurse.",
    [ev(help, negative, [agent-nurse, theme-baker])]).
means("The baker did not help the nurse.",
    [ev(help, negative, [agent-baker, theme-nurse])]).
means("The baker was helped.",
    [ev(help, positive, [theme-baker])]).
means("The baker was not helped.",
    [ev(help, negative, [theme-baker])]).

% phone
means("The teacher phoned the driver.",
    [ev(phone, positive, [agent-teacher, theme-driver])]).
means("The driver was phoned by the teacher.",
    [ev(phone, positive, [agent-teacher, theme-driver])]).
means("The driver phoned the teacher.",
    [ev(phone, positive, [agent-driver, theme-teacher])]).
means("The teacher was phoned by the driver.",
    [ev(phone, positive, [agent-driver, theme-teacher])]).
means("The teacher did not phone the driver.",
    [ev(phone, negative, [agent-teacher, theme-driver])]).
means("The driver was not phoned by the teacher.",
    [ev(phone, negative, [agent-teacher, theme-driver])]).
means("The driver did not phone the teacher.",
    [ev(phone, negative, [agent-driver, theme-teacher])]).
means("The driver was phoned.",
    [ev(phone, positive, [theme-driver])]).
means("The driver was not phoned.",
    [ev(phone, negative, [theme-driver])]).

% visit
means("The singer visited the painter.",
    [ev(visit, positive, [agent-singer, theme-painter])]).
means("The painter was visited by the singer.",
    [ev(visit, positive, [agent-singer, theme-painter])]).
means("The painter visited the singer.",
    [ev(visit, positive, [agent-painter, theme-singer])]).
means("The singer was visited by the painter.",
    [ev(visit, positive, [agent-painter, theme-singer])]).
means("The singer did not visit the painter.",
    [ev(visit, negative, [agent-singer, theme-painter])]).
means("The painter was not visited by the singer.",
    [ev(visit, negative, [agent-singer, theme-painter])]).
means("The painter did not visit the singer.",
    [ev(visit, negative, [agent-painter, theme-singer])]).
means("The painter was visited.",
    [ev(visit, positive, [theme-painter])]).
means("The painter was not visited.",
    [ev(visit, negative, [theme-painter])]).

% Swapping that changes nothing, and swapping that can't both be true
means("The nurse met the baker.",
    [ev(meet, positive, [agent-nurse, theme-baker])]).
means("The baker met the nurse.",
    [ev(meet, positive, [agent-baker, theme-nurse])]).
means("The singer is married to the painter.",
    [ev(married_to, positive, [agent-singer, theme-painter])]).
means("The painter is married to the singer.",
    [ev(married_to, positive, [agent-painter, theme-singer])]).
means("The guard shook hands with the farmer.",
    [ev(shake_hands, positive, [agent-guard, theme-farmer])]).
means("The farmer shook hands with the guard.",
    [ev(shake_hands, positive, [agent-farmer, theme-guard])]).
means("The baker did not meet the nurse.",
    [ev(meet, negative, [agent-baker, theme-nurse])]).
means("The painter is not married to the singer.",
    [ev(married_to, negative, [agent-painter, theme-singer])]).
means("The nurse beat the baker in the final.",
    [ev(beat, positive, [agent-nurse, theme-baker])]).
means("The baker beat the nurse in the final.",
    [ev(beat, positive, [agent-baker, theme-nurse])]).
means("The nurse was beaten by the baker in the final.",
    [ev(beat, positive, [agent-baker, theme-nurse])]).
means("The singer is older than the painter.",
    [ev(older, positive, [agent-singer, theme-painter])]).
means("The painter is older than the singer.",
    [ev(older, positive, [agent-painter, theme-singer])]).
means("The guard arrived before the farmer.",
    [ev(arrive_before, positive, [agent-guard, theme-farmer])]).
means("The farmer arrived before the guard.",
    [ev(arrive_before, positive, [agent-farmer, theme-guard])]).
means("The painter is not older than the singer.",
    [ev(older, negative, [agent-painter, theme-singer])]).

% Said, supposed, wanted: what the sentence itself claims
means("Alice said that the dog chased the cat.",
    [ev(say, positive, [agent-alice, content-ev(chase, positive, [agent-dog, theme-cat])])]).
means("Alice said that the cat was chased by the dog.",
    [ev(say, positive, [agent-alice, content-ev(chase, positive, [agent-dog, theme-cat])])]).
means("Alice said, \"The dog chased the cat.\"",
    [ev(say, positive, [agent-alice, content-ev(chase, positive, [agent-dog, theme-cat])])]).
means("Alice did not say that the dog chased the cat.",
    [ev(say, negative, [agent-alice, content-ev(chase, positive, [agent-dog, theme-cat])])]).
means("Alice denied that the dog chased the cat.",
    [ev(deny, positive, [agent-alice, content-ev(chase, positive, [agent-dog, theme-cat])])]).
means("Alice knew that the dog chased the cat.",
    [ev(know, positive, [holder-alice, content-ev(chase, positive, [agent-dog, theme-cat])]),
     ev(chase, positive, [agent-dog, theme-cat])]).
means("Alice did not know that the dog chased the cat.",
    [ev(know, negative, [holder-alice, content-ev(chase, positive, [agent-dog, theme-cat])]),
     ev(chase, positive, [agent-dog, theme-cat])]).
means("If the dog chased the cat, the cat ran home.",
    [ev(if, positive, [condition-ev(chase, positive, [agent-dog, theme-cat]), result-ev(run_home, positive, [agent-cat])])]).
means("The cat ran home.",
    [ev(run_home, positive, [agent-cat])]).
means("The cat did not run home.",
    [ev(run_home, negative, [agent-cat])]).
means("Because the dog chased the cat, the cat ran home.",
    [ev(because, positive, [cause-ev(chase, positive, [agent-dog, theme-cat]), result-ev(run_home, positive, [agent-cat])]),
     ev(chase, positive, [agent-dog, theme-cat]),
     ev(run_home, positive, [agent-cat])]).
means("The dog wanted to chase the cat.",
    [ev(want, positive, [holder-dog, content-ev(chase, positive, [agent-dog, theme-cat])])]).
means("The dog caught the cat.",
    [ev(catch, positive, [agent-dog, theme-cat])]).
means("The dog failed to catch the cat.",
    [ev(try, positive, [agent-dog, content-ev(catch, positive, [agent-dog, theme-cat])]),
     ev(catch, negative, [agent-dog, theme-cat])]).
means("The dog managed to catch the cat.",
    [ev(try, positive, [agent-dog, content-ev(catch, positive, [agent-dog, theme-cat])]),
     ev(catch, positive, [agent-dog, theme-cat])]).
means("The dog did not catch the cat.",
    [ev(catch, negative, [agent-dog, theme-cat])]).
means("The giant went to the store to buy milk.",
    [ev(go, positive, [agent-giant, destination-store, purpose-ev(buy, positive, [agent-giant, theme-milk])])]).
means("The giant bought milk.",
    [ev(buy, positive, [agent-giant, theme-milk])]).
means("The giant went to the store.",
    [ev(go, positive, [agent-giant, destination-store])]).

% What does 'not' reach?
means("The dog did not chase the cat because the guard shouted.",
    either([ev(because, positive, [cause-ev(shout, positive, [agent-guard]), result-ev(chase, negative, [agent-dog, theme-cat])]),
     ev(shout, positive, [agent-guard]),
     ev(chase, negative, [agent-dog, theme-cat])],
           [ev(because, negative, [cause-ev(shout, positive, [agent-guard]), result-ev(chase, positive, [agent-dog, theme-cat])]),
     ev(chase, positive, [agent-dog, theme-cat])])).
means("Because the guard shouted, the dog did not chase the cat.",
    [ev(because, positive, [cause-ev(shout, positive, [agent-guard]), result-ev(chase, negative, [agent-dog, theme-cat])]),
     ev(shout, positive, [agent-guard]),
     ev(chase, negative, [agent-dog, theme-cat])]).
means("The dog chased the cat, but not because the guard shouted.",
    [ev(because, negative, [cause-ev(shout, positive, [agent-guard]), result-ev(chase, positive, [agent-dog, theme-cat])]),
     ev(chase, positive, [agent-dog, theme-cat])]).
means("The nurse did not help the baker because the guard shouted.",
    either([ev(because, positive, [cause-ev(shout, positive, [agent-guard]), result-ev(help, negative, [agent-nurse, theme-baker])]),
     ev(shout, positive, [agent-guard]),
     ev(help, negative, [agent-nurse, theme-baker])],
           [ev(because, negative, [cause-ev(shout, positive, [agent-guard]), result-ev(help, positive, [agent-nurse, theme-baker])]),
     ev(help, positive, [agent-nurse, theme-baker])])).
means("Because the guard shouted, the nurse did not help the baker.",
    [ev(because, positive, [cause-ev(shout, positive, [agent-guard]), result-ev(help, negative, [agent-nurse, theme-baker])]),
     ev(shout, positive, [agent-guard]),
     ev(help, negative, [agent-nurse, theme-baker])]).
means("The nurse helped the baker, but not because the guard shouted.",
    [ev(because, negative, [cause-ev(shout, positive, [agent-guard]), result-ev(help, positive, [agent-nurse, theme-baker])]),
     ev(help, positive, [agent-nurse, theme-baker])]).

% Days
means("The dog chased the cat on Monday.",
    [ev(chase, positive, [agent-dog, theme-cat, time-monday])]).
means("The dog did not chase the cat on Monday.",
    [ev(chase, negative, [agent-dog, theme-cat, time-monday])]).
means("The dog did not chase the cat on Tuesday.",
    [ev(chase, negative, [agent-dog, theme-cat, time-tuesday])]).
means("The dog chased the cat on Tuesday.",
    [ev(chase, positive, [agent-dog, theme-cat, time-tuesday])]).
means("On Monday, the cat was chased by the dog.",
    [ev(chase, positive, [agent-dog, theme-cat, time-monday])]).
means("The nurse helped the baker on Monday.",
    [ev(help, positive, [agent-nurse, theme-baker, time-monday])]).
means("The nurse did not help the baker on Monday.",
    [ev(help, negative, [agent-nurse, theme-baker, time-monday])]).
means("The nurse did not help the baker on Tuesday.",
    [ev(help, negative, [agent-nurse, theme-baker, time-tuesday])]).
means("The nurse helped the baker on Tuesday.",
    [ev(help, positive, [agent-nurse, theme-baker, time-tuesday])]).
means("On Monday, the baker was helped by the nurse.",
    [ev(help, positive, [agent-nurse, theme-baker, time-monday])]).
means("The dog never chased the cat.",
    [ev(chase, negative, [agent-dog, theme-cat, time-ever])]).
means("The dog chased the cat before the rain started.",
    [ev(before, positive, [first-ev(chase, positive, [agent-dog, theme-cat]), second-ev(start, positive, [theme-rain])]),
     ev(chase, positive, [agent-dog, theme-cat]),
     ev(start, positive, [theme-rain])]).
means("The rain started after the dog chased the cat.",
    [ev(before, positive, [first-ev(chase, positive, [agent-dog, theme-cat]), second-ev(start, positive, [theme-rain])]),
     ev(chase, positive, [agent-dog, theme-cat]),
     ev(start, positive, [theme-rain])]).

% Who is meant?
means("The dog saw the cat. The dog chased the cat.",
    [ev(see, positive, [agent-dog, theme-cat]),
     ev(chase, positive, [agent-dog, theme-cat])]).
means("The dog was hungry. It chased the cat.",
    [ev(hungry, positive, [holder-dog]),
     ev(chase, positive, [agent-dog, theme-cat])]).
means("The dog chased the cat because it was hungry.",
    either([ev(because, positive, [cause-ev(hungry, positive, [holder-dog]), result-ev(chase, positive, [agent-dog, theme-cat])]),
     ev(hungry, positive, [holder-dog]),
     ev(chase, positive, [agent-dog, theme-cat])],
           [ev(because, positive, [cause-ev(hungry, positive, [holder-cat]), result-ev(chase, positive, [agent-dog, theme-cat])]),
     ev(hungry, positive, [holder-cat]),
     ev(chase, positive, [agent-dog, theme-cat])])).
means("The dog was hungry.",
    [ev(hungry, positive, [holder-dog])]).
means("The cat was hungry.",
    [ev(hungry, positive, [holder-cat])]).
means("Sam helped the baker.",
    [ev(help, positive, [agent-sam, theme-baker])]).
means("The baker was helped by Sam.",
    [ev(help, positive, [agent-sam, theme-baker])]).
means("Sam did not help the baker.",
    [ev(help, negative, [agent-sam, theme-baker])]).
