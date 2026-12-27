% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% What an outer word says about the clause inside it.
%
%   takes_as_fact(Word)               "noticed that P", "did not notice that P": P holds
%   settles(Word, IfTrue, IfDenied)   "managed to V" / "did not manage to V"
%
% The last two are what becomes of V: true, false, or none (nothing claimed).
% A word in neither table claims nothing about its clause: "said", "hoped",
% "tried", and every word nobody thought of. So a gap here gives `open`, never
% a conflict.

:- module(claim_words, [takes_as_fact/1, settles/3, softens/1, falls_short/1, only_if/1, joins/1]).

takes_as_fact(W) :- member(W, [
    know, realize, realise, notice, discover, learn, remember, forget, recall, regret, see,
    observe, find, understand, resent, reveal, detect, spot, mind, appreciate, overlook,
    ignore, recognize, recognise, acknowledge, perceive, sense, lament, hate, love, like, dislike, celebrate,
    % adjectives and nouns: "was glad that", "the fact that"
    glad, happy, sad, sorry, surprised, angry, proud, upset, aware, unaware, ashamed, pleased,
    amazed, shocked, relieved, embarrassed, annoyed, delighted, disappointed, thrilled,
    grateful, thankful, furious, jealous, odd, strange, lucky, sadden, please, annoy, surprise,
    shock, amaze, upset, bother, fact]).

% With "to V"
settles(to(W), true, false) :- member(W, [
    manage, remember, bother, dare, get, happen, deign, venture, condescend, begin, start,
    continue, proceed, live]).
settles(to(W), false, true) :- member(W, [fail, forget, neglect, omit]).
settles(to(W), false, none) :- member(W, [refuse, decline]).
settles(to(W), true, none) :- member(W, [force, cause, compel, lead, help, rush, hurry,
    persuade, convince, induce]).
settles(to(able), none, false).
settles(to(unable), false, none).
settles(to(too), false, none).
% With "V-ing"
settles(ing(W), true, false) :- member(W, [start, begin, keep, continue, risk]).
settles(ing(W), true, true) :- member(W, [stop, quit, cease, regret, resume]).
settles(ing(W), true, none) :- member(W, [finish, enjoy, see, hear, watch, catch, spend, go]).
settles(ing(W), false, none) :- member(W, [avoid, miss, resist, skip]).
settles(ing(end), true, none).            % "ended up winning"
settles(ing(wind), true, none).
% With a bare V: "made him leave", "saw her leave"
settles(bare(W), true, false) :- member(W, [make]).
settles(bare(W), true, none) :- member(W, [let, have, help, see, hear, watch, feel]).
% With "from V-ing", "in V-ing"
settles(from(W), false, none) :- member(W, [stop, prevent, keep, block,
    refrain, abstain, save, rescue]).
settles(for(W), true, true) :- member(W, [blame, thank, apologize, apologise, punish, praise, criticize,
    criticise, forgive, scold, arrest, fine, reward]).
settles(in(W), true, false) :- member(W, [succeed]).
settles(in(W), false, none) :- member(W, [fail]).
% With a whole clause, about truth itself
settles(that(W), true, false) :- member(W, [true, prove, correct, case]).
settles(that(W), true, none) :- member(W, [clear, obvious, evident, plain, certain, ensure, turn, happen]).
settles(that(W), false, true) :- member(W, [false, untrue, wrong, incorrect, lie, myth]).

% The sentence stops short of claiming it.
softens(W) :- member(W, [
    may, might, can, could, will, would, shall, should, must, ought,
    probably, perhaps, maybe, possibly, supposedly, allegedly, reportedly, apparently,
    presumably, likely, seemingly, conceivably, purportedly, potentially, accord, according,
    hardly, scarcely, rarely, seldom]).

% It didn't happen, though it came close.
falls_short(W) :- member(W, [almost, nearly]).

only_if(W) :- member(W, [if, unless, whether, lest, 'as if', 'as though', provided, supposing]).

% Both halves are claimed.
joins(W) :- member(W, [because, since, as, although, though, while, whereas, when, after,
                       before, once, until, till, by, despite, on, upon, whenever]).
