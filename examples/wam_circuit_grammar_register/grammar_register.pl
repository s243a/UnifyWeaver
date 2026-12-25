:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Grammar as context for filling in a missing word (A7, #4521, on the
% context gating of #4539 and the "normal" word-sense demo of #4559).
%
% Three ideas, each a small exact piece here and a trained piece in
% fill_demo.py:
%
%   1. The parse state is a context. After "the", a noun phrase is open,
%      so the rules that apply are the ones for "after a determiner". The
%      toy parser below (parse_state/2) turns the words left of the blank
%      into a state id, the same way the field picked the rules for
%      "normal".
%   2. The grammar is a soft constraint. fits(State, Class), "a word of
%      this class fits here", is answered by rule rows: mostly soft rules
%      (defaults, weighted in training), and a hard false only where the
%      toy grammar truly forbids a word ("the the", "with about").
%   3. A register picks the grammar. formal is the base grammar; casual
%      inherits it and overrides a few rules (subject drop, "gonna"). The
%      register is a context over the grammar, chosen by a classifier that
%      reads markers in the text itself ("lol", "furthermore"), never who
%      is speaking. These nest: the register picks the grammar rows, the
%      parse state picks the word's role, and the role and register pick
%      its sense ("can" the container or the modal; "sick" ill or great).
%      Each lookup in that chain has its own guard (fill_lookup/6), the
%      lesson #4559 found: an out-of-range read returns 0, and 0 is valid.
%
% All sentences in the demo are made up.
%
% Usage (from repo root):
%   swipl -q -g dump_tables -t halt examples/wam_circuit_grammar_register/grammar_register.pl
%       lexicon, states, classes, senses and every register's exact
%       answer to every fits(State, Class), as JSON
%   swipl -q -g parse_file -t halt examples/wam_circuit_grammar_register/grammar_register.pl \
%       -- sentences.json
%       parse state before the blank, for each list of left-context words
%   swipl -q -g infer_file -t halt examples/wam_circuit_grammar_register/grammar_register.pl \
%       -- cases.json
%       cir_run_context_infer/4 (register pick and route) on each
%       {state, class, scores, theta} case

:- module(grammar_register, [
    registers/1,            % -[Register]   context order
    states/1,               % -[State]      parse-state order
    classes/1,              % -[Class]      word-class order
    words/1,                % -[Word]       candidate order (no markers)
    all_words/1,            % -[Word]       words/1 then the sense demo's extra words
    concepts/1,             % -[Concept]    concept-id order
    sense_concept/2,        % ?Sense, ?Concept
    concept_anchor/2,       % ?Concept, ?Word
    senses/1,               % -[Sense]      sense-id order
    role/3,                 % ?Word, +State, -Class
    sense_of/4,             % ?Word, ?Class, ?Register, ?Sense
    word_sense/4,           % +Word, +Class, +Register, -Sense (plain by default)
    parse_state/2,          % +LeftWords, -State
    fits_spec/3,            % +State, +Class, -Spec (cir_context_tables/2 input)
    fits_tables/3,          % +State, +Class, -CtxTables
    fill_lookup/6,          % +RegId, +StateId, +WordId, -answer(T, B), -SenseId, -Status
    sense_vector/6,         % +RegId, +StateId, +WordId, +EmbTables, -Vector, -Status
    dump_tables/0,
    dump_tables_all/0,
    parse_file/0,
    vector_file/0,
    infer_file/0
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).
:- use_module(library(http/json)).
:- use_module('../../src/unifyweaver/targets/wam_circuit_contexts').
:- use_module('../../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../../src/unifyweaver/targets/wam_circuit_quantifiers', [belnap_code/3]).

% ---------------------------------------------------------------------------
% Registers, parse states, word classes
% ---------------------------------------------------------------------------

registers([formal, casual]).

states([start, after_det, after_adj, after_subj, after_aux,
        after_verb, after_obj, after_prep]).

classes([det, adj, noun, pron, verb, aux, slang_aux, prep]).

% ---------------------------------------------------------------------------
% Lexicon
% ---------------------------------------------------------------------------
%
% lex(Word, Class): the word's class wherever no role/3 override applies.
% Markers ("lol", "furthermore") are register cues; they are not fill
% candidates and the parser steps over them.

lex(the, det).  lex(a, det).  lex(this, det).  lex(my, det).
lex(big, adj).  lex(old, adj).  lex(quick, adj).  lex(new, adj).
lex(sick, adj). lex(cool, adj).
lex(dog, noun). lex(report, noun). lex(lunch, noun). lex(meeting, noun).
lex(team, noun). lex(data, noun). lex(plan, noun). lex(game, noun).
lex(we, pron).  lex(they, pron). lex(she, pron).  lex(it, pron).
lex(grabbed, verb). lex(wrote, verb). lex(read, verb). lex(reviewed, verb).
lex(saw, verb). lex(liked, verb). lex(sent, verb). lex(finish, verb).
lex(grab, verb). lex(send, verb). lex(was, verb). lex(is, verb).
lex(will, aux). lex(should, aux). lex(must, aux).
lex(gonna, slang_aux). lex(wanna, slang_aux).
lex(with, prep). lex(about, prep). lex(for, prep). lex(regarding, prep).
% Two words whose class depends on where they stand.
lex(can, aux).  lex(fly, verb).

% Two extra words for the sense-embedding demo (sense_demo.py). They are
% kept out of words/1 so the fill demo's candidate set stays as it was;
% all_words/1 has them.
extra_lex(cold, adj).
extra_lex(awesome, adj).

marker(lol). marker(hey). marker(yeah). marker(ok). marker(btw).
marker(furthermore). marker(therefore). marker(kindly). marker(accordingly).

%% words(-Words) is det.  Fill candidates, in id order.
words(Ws) :-
    findall(W, lex(W, _), Ws0),
    list_to_set(Ws0, Ws).

%% all_words(-Words) is det.  words/1, then the extra words.
all_words(Ws) :-
    words(W0),
    findall(W, extra_lex(W, _), W1),
    append(W0, W1, Ws).

%% role(?Word, +State, -Class) is nondet.
%  With Word bound, at most one Class; with Word unbound, every word.
%  The class a word plays in a parse state. Inside a noun phrase (after a
%  determiner or an adjective) "can" and "fly" are nouns; elsewhere they
%  keep their lexicon class (a modal, a verb).
role(W, S, noun) :-
    member(W, [can, fly]),
    memberchk(S, [after_det, after_adj]).
role(W, S, C) :-
    (   lex(W, C)
    ;   extra_lex(W, C)
    ),
    \+ ( memberchk(W, [can, fly]), memberchk(S, [after_det, after_adj]) ).

% ---------------------------------------------------------------------------
% Senses: the register and the role pick the sense
% ---------------------------------------------------------------------------
%
% sense_of(Word, Class, Register, Sense). A word with no entry has one
% sense, plain(Word) collapsed to the shared sense `plain`.

sense_of(can,  noun, _, container).
sense_of(can,  aux,  _, able).
sense_of(fly,  noun, _, insect).
sense_of(fly,  verb, _, travel_by_air).
sense_of(sick, adj, formal, ill).
sense_of(sick, adj, casual, great).
sense_of(cool, adj, formal, chilly).
sense_of(cool, adj, casual, excellent).
sense_of(cold, adj, _, cold_chilly).
sense_of(awesome, adj, _, awesome_great).

% New senses go at the end, so earlier sense ids stay as they were.
senses([plain, container, able, insect, travel_by_air, ill, great,
        chilly, excellent, cold_chilly, awesome_great]).

% Senses are word-specific; a concept groups senses of different words
% that mean the same thing ("sick" in casual praise and "cool" in casual
% praise are two senses with one concept). plain has the concept plain,
% which the embedding layers keep at the identity.
concepts([plain, praise, illness, cold_temp, container, able, insect,
          travel_by_air]).

sense_concept(plain, plain).
sense_concept(great, praise).
sense_concept(excellent, praise).
sense_concept(awesome_great, praise).
sense_concept(ill, illness).
sense_concept(chilly, cold_temp).
sense_concept(cold_chilly, cold_temp).
sense_concept(container, container).
sense_concept(able, able).
sense_concept(insect, insect).
sense_concept(travel_by_air, travel_by_air).

% concept_anchor(Concept, Word): a word whose own base vector stands for
% the concept. The rotation arm of sense_demo.py turns a word in the plane
% of its base vector and its concept's anchor, by a learned signed angle.
% A concept with no anchor leaves its words as they are.
concept_anchor(praise, awesome).
concept_anchor(cold_temp, cold).

word_sense(W, C, R, S) :-
    (   sense_of(W, C, R, S0) -> S = S0 ; S = plain ).

% ---------------------------------------------------------------------------
% The toy parser
% ---------------------------------------------------------------------------
%
% Left to right from `start`, with a flag for "a verb has been seen" (a
% noun before the verb is the subject, after it the object). Each word's
% class is its role in the current state, so "the can" makes "can" a noun.
%   det -> after_det     adj -> after_adj    prep -> after_prep
%   noun, pron -> after_subj (no verb yet) or after_obj
%   aux, slang_aux -> after_aux              verb -> after_verb
%   marker -> no change
% A word outside the lexicon leaves the state as it is, as a marker does.

%% parse_state(+LeftWords, -State) is det.
parse_state(Ws, S) :-
    foldl(step, Ws, start-false, S-_).

step(W, S0-V0, S-V) :-
    (   marker(W) -> S = S0, V = V0
    ;   role(W, S0, C) -> next(C, V0, S, V)
    ;   S = S0, V = V0
    ).

next(det, V, after_det, V).
next(adj, V, after_adj, V).
next(prep, V, after_prep, V).
next(noun, V, S, V) :- ( V == true -> S = after_obj ; S = after_subj ).
next(pron, V, S, V) :- ( V == true -> S = after_obj ; S = after_subj ).
next(aux, V, after_aux, V).
next(slang_aux, V, after_aux, V).
next(verb, _, after_verb, true).

% ---------------------------------------------------------------------------
% The grammar: fits(State, Class) in each register
% ---------------------------------------------------------------------------
%
% g(State, Class, Kind, Truth): the formal (base) grammar. Missing pairs
% have no rule, so the answer is unknown (a noun right after an object
% noun, say: a compound the toy grammar doesn't decide). Hard rules only
% where the toy grammar truly forbids the word.

g(start, det, soft, true).      g(start, pron, soft, true).
g(start, noun, soft, true).     g(start, adj, soft, true).
g(start, prep, soft, true).     g(start, verb, soft, false).
g(start, aux, soft, false).     g(start, slang_aux, soft, false).

g(after_det, adj, soft, true).  g(after_det, noun, soft, true).
g(after_det, det, hard, false). g(after_det, pron, soft, false).
g(after_det, verb, soft, false). g(after_det, aux, soft, false).
g(after_det, slang_aux, soft, false). g(after_det, prep, soft, false).

g(after_adj, adj, soft, true).  g(after_adj, noun, soft, true).
g(after_adj, det, hard, false). g(after_adj, pron, soft, false).
g(after_adj, verb, soft, false). g(after_adj, aux, soft, false).
g(after_adj, slang_aux, soft, false). g(after_adj, prep, soft, false).

g(after_subj, verb, soft, true). g(after_subj, aux, soft, true).
g(after_subj, slang_aux, soft, false). g(after_subj, det, soft, false).
g(after_subj, noun, soft, false). g(after_subj, pron, soft, false).
g(after_subj, adj, soft, false). g(after_subj, prep, soft, false).

g(after_aux, verb, soft, true). g(after_aux, det, soft, false).
g(after_aux, pron, soft, false). g(after_aux, noun, soft, false).
g(after_aux, aux, soft, false). g(after_aux, slang_aux, soft, false).
g(after_aux, prep, soft, false). g(after_aux, adj, soft, false).

g(after_verb, det, soft, true). g(after_verb, pron, soft, true).
g(after_verb, prep, soft, true). g(after_verb, noun, soft, true).
g(after_verb, adj, soft, true). g(after_verb, verb, soft, false).
g(after_verb, aux, soft, false). g(after_verb, slang_aux, soft, false).

g(after_obj, prep, soft, true). g(after_obj, verb, soft, false).
g(after_obj, aux, soft, false). g(after_obj, slang_aux, soft, false).
g(after_obj, det, soft, false). g(after_obj, pron, soft, false).

g(after_prep, det, soft, true). g(after_prep, noun, soft, true).
g(after_prep, pron, soft, true). g(after_prep, adj, soft, true).
g(after_prep, prep, hard, false). g(after_prep, verb, soft, false).
g(after_prep, aux, soft, false). g(after_prep, slang_aux, soft, false).

% casual(State, Class, Kind, Truth): casual overrides of the base rule
% with the same id. Subject drop ("gonna grab lunch", "wrote the report
% lol") and "gonna" right after a subject ("we gonna finish"). No hard
% rule is overridden: the hard rules are the same in both registers.
casual(start, verb, soft, true).
casual(start, aux, soft, true).
casual(start, slang_aux, soft, true).
casual(after_subj, slang_aux, soft, true).

rule_id(S, C, Id) :- atomic_list_concat([g, S, C], '_', Id).

%% fits_spec(+State, +Class, -Spec) is det.
fits_spec(S, C, [context(formal, none, Base), context(casual, formal, Over)]) :-
    rule_id(S, C, Id),
    (   g(S, C, K, T) -> Base = [rule(Id, K, T)] ; Base = [] ),
    (   casual(S, C, K2, T2) -> Over = [rule(Id, K2, T2)] ; Over = [] ).

%% fits_tables(+State, +Class, -CtxTables) is det.
fits_tables(S, C, T) :-
    fits_spec(S, C, Spec),
    cir_context_tables(Spec, T).

% ---------------------------------------------------------------------------
% JSON for the training demo
% ---------------------------------------------------------------------------

%% dump_tables is det.
%  {"registers", "states", "classes", "words", "senses", "markers",
%   "role": {State: [ClassIndex per word]},
%   "sense": {Register: {State: [SenseIndex per word]}},
%   "fits": {State: {Class: [{"truth", "basis", "for", "against"} per register]}}}
%  Every fits answer is the exact circuit's (cir_run_context_all/2).
dump_tables :-
    words(Ws),
    dump_tables(Ws).

%% dump_tables_all is det.  As dump_tables/0, over all_words/1.
dump_tables_all :-
    all_words(Ws),
    dump_tables(Ws).

dump_tables(Ws) :-
    registers(Rs), states(Ss), classes(Cs), senses(Ns), concepts(Ks),
    findall(KI, ( member(N, Ns), sense_concept(N, K), nth0(KI, Ks, K) ), SenseConcept),
    findall(AI, ( member(K, Ks),
                  (   concept_anchor(K, A), nth0(AI0, Ws, A) -> AI = AI0 ; AI = -1 ) ),
            Anchors),
    findall(M, marker(M), Ms),
    findall(S-Ix,
            ( member(S, Ss),
              findall(I, ( member(W, Ws), role(W, S, C), nth0(I, Cs, C) ), Ix) ),
            RolePairs),
    dict_pairs(Role, _, RolePairs),
    findall(R-RD,
            ( member(R, Rs),
              findall(S-Ix,
                      ( member(S, Ss),
                        findall(I, ( member(W, Ws), role(W, S, C),
                                     word_sense(W, C, R, N), nth0(I, Ns, N) ), Ix) ),
                      SP),
              dict_pairs(RD, _, SP) ),
            SensePairs),
    dict_pairs(Sense, _, SensePairs),
    findall(S-SD,
            ( member(S, Ss),
              findall(C-ADs,
                      ( member(C, Cs),
                        fits_tables(S, C, T),
                        cir_run_context_all(T, As),
                        maplist(answer_dict, As, ADs) ),
                      CP),
              dict_pairs(SD, _, CP) ),
            FitPairs),
    dict_pairs(Fits, _, FitPairs),
    json_write_dict(user_output,
                    _{registers: Rs, states: Ss, classes: Cs, words: Ws,
                      senses: Ns, concepts: Ks, sense_concept: SenseConcept,
                      concept_anchor: Anchors,
                      markers: Ms, role: Role, sense: Sense, fits: Fits},
                    [width(0)]),
    nl.

answer_dict(_-answer(Truth, Basis), _{truth: TS, basis: Basis, for: F, against: A}) :-
    belnap_code(Truth, F, A),
    atom_string(Truth, TS).

argv_file(File) :-
    current_prolog_flag(argv, Argv),
    (   append(_, ['--', File | _], Argv) -> true
    ;   Argv = [File | _] -> true
    ;   domain_error(json_file_argument, Argv)
    ).

read_json_file(Dict) :-
    argv_file(File),
    setup_call_cleanup(open(File, read, In),
                       json_read_dict(In, Dict, [value_string_as(atom)]),
                       close(In)).

%% parse_file is det.
%  Reads a JSON list of word lists (the words left of the blank) and
%  writes one JSON array of state names.
parse_file :-
    read_json_file(Lists),
    maplist([L, S]>>( maplist([X, A]>>atom_string(A, X), L, As),
                      parse_state(As, S) ), Lists, States),
    json_write(user_output, States, [width(0)]),
    nl.

%% infer_file is det.
%  Reads a JSON list of {"state", "class", "scores", "theta"} and writes
%  one JSON line per case: {"picked": Register or null, "answers":
%  [{"register", "truth", "basis"}, ...]} from the exact circuit.
infer_file :-
    read_json_file(Cases),
    forall(member(C, Cases), infer_case(C)).

infer_case(C) :-
    atom_string(S, C.state), atom_string(Cl, C.class),
    fits_tables(S, Cl, T),
    cir_run_context_infer(T, C.scores, C.theta, Result),
    (   Result = picked(R, answer(Tr, B))
    ->  atom_string(Tr, TS),
        Out = _{picked: R, answers: [_{register: R, truth: TS, basis: B}]}
    ;   Result = report(As),
        findall(_{register: R, truth: TS, basis: B},
                ( member(R-answer(Tr, B), As), atom_string(Tr, TS) ), ADs),
        Out = _{picked: null, answers: ADs}
    ),
    json_write_dict(user_output, Out, [width(0)]),
    nl.

% ---------------------------------------------------------------------------
% The nested lookup as one exact circuit
% ---------------------------------------------------------------------------
%
% fill_lookup(+RegId, +StateId, +WordId, -Answer, -SenseId, -Status)
% answers "does this word fit the blank, and in which sense" with three
% chained index_reads, each picking the next one's index:
%
%   class = role_tab[State * W + Word]            the parse state picks the role
%   fit   = fit_*[(Reg * S + State) * K + class]  the register picks the grammar
%   sense = sense_tab[(Reg * S + State) * W + Word]
%                                                 register and role pick the sense
%
% (The sense table is laid out by state, which fixes the role, so the
% sense read doesn't need the class.) An id out of range would read slot
% 0, which is a valid class or register, and raise incomplete; so every
% input gets its own guard, the reads use a safe index (guard * id, a
% reglu, as cir_lower_context_route/4 does), and every output is masked by
% the conjunction of the guards. The fit tables hold the exact per-register
% answers of fits_tables/3 (for, against, hard), so the routed answer
% equals cir_run_context_all/2's for every register, state and word.

fill_lookup(Reg, St, Wd, answer(Truth, Basis), SenseOut, Status) :-
    registers(Rs), states(Ss), classes(Cs), words(Ws), senses(Ns),
    length(Rs, R), length(Ss, S), length(Cs, K), length(Ws, W), length(Ns, NS),
    lookup_tables(Rs, Ss, Cs, Ws, Ns, RoleT, FT, AT, HT, SenseT),
    RW is S * W, RF is R * S * K, RS is R * S * W,
    cir_fp32_exact_int_max(M), MinM is -M,
    KMax is K - 1, NSMax is NS - 1, SK is S * K, SW is S * W,
    Decls = decls([ state_table(role_tab, size(RW), grid(0, KMax)),
                    state_table(fit_for, size(RF), grid(0, 1)),
                    state_table(fit_against, size(RF), grid(0, 1)),
                    state_table(fit_hard, size(RF), grid(0, 1)),
                    state_table(sense_tab, size(RS), grid(0, NSMax)) ],
                  [ state_wire(fail, grid(0, 1)), state_wire(incomplete, grid(0, 1)),
                    state_wire(in_reg, grid(MinM, M)),
                    state_wire(in_state, grid(MinM, M)),
                    state_wire(in_word, grid(MinM, M)),
                    state_wire(out_for, grid(0, 1)), state_wire(out_against, grid(0, 1)),
                    state_wire(out_hard, grid(0, 1)), state_wire(out_sense, grid(0, NSMax)),
                    state_wire(out_ok, grid(0, 1)) ]),
    cir_init_state(Decls, Si),
    foldl([Tab-Vs, Sa, Sb]>>cir_set_table(Sa, Tab, Vs, Sb),
          [role_tab-RoleT, fit_for-FT, fit_against-AT, fit_hard-HT, sense_tab-SenseT],
          Si, S1),
    foldl([Wn-V, Sa, Sb]>>cir_set_wire(Sa, Wn, V, Sb),
          [in_reg-Reg, in_state-St, in_word-Wd], S1, S0),
    guard_index_ops(W, S, R, GuardOps),
    Ops = [ % one guard per input, and a safe index for each (guard * id)
            reglu(sf_r, g_r, in_reg),
            reglu(sf_s, g_s, in_state),
            reglu(sf_w, g_w, in_word),
            % parse state and word -> role (class)
            affine(i1, 0, [W * sf_s, 1 * sf_w]),
            index_read(cls, role_tab, i1),
            % The class read gets its own guard before any arithmetic uses
            % it. role_tab's grid already keeps every entry in 0..K-1, so
            % today the guard never fires; it is there so that a chained
            % index is trusted only if the read that made it was. A bad
            % class goes to a read at -1 (incomplete, A4), and the next
            % index uses the guarded class (g_cls * cls).
            boolean(g_cls, and(ge(cls, 0), le(cls, KMax))),
            reglu(sf_cls, g_cls, cls),
            affine(cls_guard_ix, -1, [1 * sf_cls, 1 * g_cls]),
            index_read(cls_guard_read, fit_for, cls_guard_ix),
            boolean(m_all, and(g_all, g_cls)),
            % register and state -> the grammar row for that class
            affine(i2, 0, [SK * sf_r, K * sf_s, 1 * sf_cls]),
            index_read(f_raw, fit_for, i2),
            index_read(a_raw, fit_against, i2),
            index_read(h_raw, fit_hard, i2),
            % register and state -> the word's sense
            affine(i3, 0, [SW * sf_r, W * sf_s, 1 * sf_w]),
            index_read(n_raw, sense_tab, i3),
            % every output masked by the conjunction of the guards
            boolean(out_ok, or(m_all, 0)),
            boolean(out_for, and(m_all, f_raw)),
            boolean(out_against, and(m_all, a_raw)),
            boolean(out_hard, and(m_all, h_raw)),
            reglu(out_sense, m_all, n_raw) ],
    append(GuardOps, Ops, AllOps),
    cir_eval(Decls, AllOps, S0, Sf),
    cir_get_status(Sf, Status),
    maplist(cir_get_wire(Sf), [out_for, out_against, out_hard, out_ok, out_sense],
            [F, A, H, Ok, Sn]),
    once(belnap_code(Truth, F, A)),
    (   Truth == unknown -> Basis = none
    ;   H =:= 1 -> Basis = hard
    ;   Basis = soft
    ),
    (   Ok =:= 1 -> SenseOut = Sn ; SenseOut = none ).

% The guards. g_all is the conjunction; guard_read reads role_tab at
% State * W + Word when every input is in range and at -1 otherwise, so a
% bad input of any kind raises incomplete (A4), the way
% cir_lower_context_route/4 reads cx_score at the raw id first. The index
% is built from guarded parts, so a huge id is never multiplied.
guard_index_ops(W, S, R, Ops) :-
    RMax is R - 1, SMax is S - 1, WMax is W - 1,
    Ops = [ boolean(g_r, and(ge(in_reg, 0), le(in_reg, RMax))),
            boolean(g_s, and(ge(in_state, 0), le(in_state, SMax))),
            boolean(g_w, and(ge(in_word, 0), le(in_word, WMax))),
            boolean(g_all, and(g_r, and(g_s, g_w))),
            % g_all = 1: a valid index (state*W + word); 0: index -1
            reglu(g_s_part, g_all, in_state),
            reglu(g_w_part, g_all, in_word),
            affine(guard_ix, -1, [W * g_s_part, 1 * g_w_part, 1 * g_all]),
            index_read(guard_read, role_tab, guard_ix) ].

% The tables depend only on the grammar above, so they are built once.
:- dynamic lookup_cache/5.

lookup_tables(Rs, Ss, Cs, Ws, Ns, RoleT, FT, AT, HT, SenseT) :-
    (   lookup_cache(RoleT, FT, AT, HT, SenseT)
    ->  true
    ;   build_lookup_tables(Rs, Ss, Cs, Ws, Ns, RoleT, FT, AT, HT, SenseT),
        assertz(lookup_cache(RoleT, FT, AT, HT, SenseT))
    ).

build_lookup_tables(Rs, Ss, Cs, Ws, Ns, RoleT, FT, AT, HT, SenseT) :-
    findall(I, ( member(St, Ss), member(Wd, Ws), role(Wd, St, C), nth0(I, Cs, C) ), RoleT),
    findall(F-A-H,
            ( member(R, Rs), member(St, Ss), member(C, Cs),
              fits_tables(St, C, T),
              cir_run_context_all(T, As),
              memberchk(R-answer(Tr, B), As),
              belnap_code(Tr, F, A),
              ( B == hard -> H = 1 ; H = 0 ) ),
            Trip),
    findall(F, member(F-_-_, Trip), FT),
    findall(A, member(_-A-_, Trip), AT),
    findall(H, member(_-_-H, Trip), HT),
    findall(I, ( member(R, Rs), member(St, Ss), member(Wd, Ws),
                 role(Wd, St, C), word_sense(Wd, C, R, N), nth0(I, Ns, N) ), SenseT).

% ---------------------------------------------------------------------------
% Sense embeddings: the sense id reads a row of a delta table
% ---------------------------------------------------------------------------
%
% sense_vector(+RegId, +StateId, +WordId, +EmbTables, -Vector, -Status)
% is the exact lookup of the sense-embedding demo (sense_demo.py), over
% all_words/1. A word's vector in a sense is its raw-word row plus the
% delta row of its sense (or of the sense's concept):
%
%   sense = sense_tab[(Reg * S + State) * W + Word]   as in fill_lookup/6
%   row   = sense, or concept_tab[sense] in concept mode
%   v_d   = word_emb[Word * D + d] + delta[row * D + d]      d = 0 .. D-1
%
% EmbTables = emb(Mode, D, WordEmb, Delta), Mode sense or concept, the
% two tables quantized separately to integers (one scale, chosen by the
% caller) and flattened row-major: WordEmb has W * D entries and Delta
% NS * D (sense) or NK * D (concept). Row 0 of Delta is plain's, and must
% be all zero: a word with one sense is its raw-word vector.
%
% This is a lookup and an integer sum only; the dot product with the
% context, the blend over registers and the rotation or low-rank arms
% stay on the real-valued soft side. W * D and NRows * D must be exact
% indices (checked before anything is built). Each v_d is checked by the
% exact evaluator: a sum past +-2^24 is refused (a domain error), never
% saturated. On an invalid route both reads are masked to 0 before the
% sum, so it stays incomplete rather than failing on values it never
% uses. Register, state and word are guarded before any address
% arithmetic, and so is each chained read (sense, concept): a bad input
% raises incomplete (a guard read at -1) and Vector is none, never a zero
% vector standing in for a real one.

sense_vector(Reg, St, Wd, emb(Mode, D, ET, DT), Vector, Status) :-
    must_be(oneof([sense, concept]), Mode),
    must_be(positive_integer, D),
    registers(Rs), states(Ss), all_words(Ws), senses(Ns), concepts(Ks),
    length(Rs, R), length(Ss, S), length(Ws, W), length(Ns, NS), length(Ks, NK),
    (   Mode == sense -> NRows = NS ; NRows = NK ),
    WD is W * D, RD is NRows * D,
    % index bounds first, before any table is checked or built: every
    % address w*D + d and row*D + d must be an exact index
    cir_fp32_exact_int_max(IMax),
    (   WD =< IMax, RD =< IMax -> true
    ;   domain_error(emb_index_bound(IMax), D)
    ),
    check_emb_table(word_emb, ET, WD),
    check_emb_table(delta, DT, RD),
    length(Row0, D), append(Row0, _, DT),
    (   maplist(==(0), Row0) -> true ; domain_error(plain_delta_row_zero, Row0) ),
    sense_vector_tables(Ss, Ws, Rs, Ns, Ks, SenseT, ConceptT),
    cir_fp32_exact_int_max(M), MinM is -M,
    RMax is R - 1, SMax is S - 1, WMax is W - 1, NSMax is NS - 1, NKMax is NK - 1,
    RSW is R * S * W, SW is S * W, DMax is D - 1,
    findall(state_wire(V, grid(MinM, M)),
            ( between(0, DMax, I), atom_concat(sv_out_, I, V) ), OutWires),
    Decls = decls([ state_table(sense_tab, size(RSW), grid(0, NSMax)),
                    state_table(concept_tab, size(NS), grid(0, NKMax)),
                    state_table(word_emb, size(WD), grid(MinM, M)),
                    state_table(delta, size(RD), grid(MinM, M)) ],
                  [ state_wire(fail, grid(0, 1)), state_wire(incomplete, grid(0, 1)),
                    state_wire(in_reg, grid(MinM, M)),
                    state_wire(in_state, grid(MinM, M)),
                    state_wire(in_word, grid(MinM, M)),
                    state_wire(out_ok, grid(0, 1)) | OutWires ]),
    cir_init_state(Decls, Si),
    foldl([Tab-Vs, Sa, Sb]>>cir_set_table(Sa, Tab, Vs, Sb),
          [sense_tab-SenseT, concept_tab-ConceptT, word_emb-ET, delta-DT], Si, S1),
    foldl([Wn-V, Sa, Sb]>>cir_set_wire(Sa, Wn, V, Sb),
          [in_reg-Reg, in_state-St, in_word-Wd], S1, S0),
    Guards = [ boolean(g_r, and(ge(in_reg, 0), le(in_reg, RMax))),
               boolean(g_s, and(ge(in_state, 0), le(in_state, SMax))),
               boolean(g_w, and(ge(in_word, 0), le(in_word, WMax))),
               boolean(g_in, and(g_r, and(g_s, g_w))),
               reglu(sf_r, g_in, in_reg),
               reglu(sf_s, g_in, in_state),
               reglu(sf_w, g_in, in_word),
               % a bad input reads sense_tab at -1: incomplete
               affine(gi_ix, -1, [SW * sf_r, W * sf_s, 1 * sf_w, 1 * g_in]),
               index_read(gi_read, sense_tab, gi_ix),
               % register and state -> the word's sense
               affine(i_n, 0, [SW * sf_r, W * sf_s, 1 * sf_w]),
               index_read(sn, sense_tab, i_n),
               boolean(g_n, and(ge(sn, 0), le(sn, NSMax))),
               reglu(sf_n, g_n, sn),
               affine(gn_ix, -1, [1 * sf_n, 1 * g_n]),
               index_read(gn_read, sense_tab, gn_ix) ],
    (   Mode == sense
    ->  RowOps = [ affine(row, 0, [1 * sf_n]), boolean(g_row, or(g_n, 0)) ]
    ;   RowOps = [ index_read(kn, concept_tab, sf_n),
                   boolean(g_k, and(ge(kn, 0), le(kn, NKMax))),
                   reglu(row, g_k, kn),
                   affine(gk_ix, -1, [1 * row, 1 * g_k]),
                   index_read(gk_read, concept_tab, gk_ix),
                   boolean(g_row, and(g_n, g_k)) ]
    ),
    Mask = [ boolean(m_all, and(g_in, g_row)), boolean(out_ok, or(m_all, 0)) ],
    findall(Op,
            ( between(0, DMax, I),
              atom_concat(sv_ei_, I, EI), atom_concat(sv_e_, I, E),
              atom_concat(sv_di_, I, DI), atom_concat(sv_d_, I, Dl),
              atom_concat(sv_em_, I, EM), atom_concat(sv_dm_, I, DM),
              atom_concat(sv_out_, I, Out),
              member(Op, [ affine(EI, I, [D * sf_w]),
                           index_read(E, word_emb, EI),
                           affine(DI, I, [D * row]),
                           index_read(Dl, delta, DI),
                           % masked before the sum, so an invalid route
                           % can't overflow on values it never uses
                           reglu(EM, m_all, E),
                           reglu(DM, m_all, Dl),
                           affine(Out, 0, [1 * EM, 1 * DM]) ]) ),
            VecOps),
    append([Guards, RowOps, Mask, VecOps], Ops),
    cir_eval(Decls, Ops, S0, Sf),
    cir_get_status(Sf, Status),
    cir_get_wire(Sf, out_ok, Ok),
    (   Ok =:= 1
    ->  findall(V, ( between(0, DMax, I), atom_concat(sv_out_, I, Wn),
                     cir_get_wire(Sf, Wn, V) ), Vector)
    ;   Vector = none
    ).

check_emb_table(Name, T, N) :-
    must_be(list, T),
    (   length(T, N) -> true ; domain_error(emb_table_size(Name, N), T) ),
    cir_fp32_exact_int_max(M),
    (   forall(member(X, T), ( integer(X), X >= -M, X =< M ))
    ->  true
    ;   domain_error(emb_table_on_exact_grid(Name), T)
    ).

:- dynamic sense_vector_cache/2.

sense_vector_tables(Ss, Ws, Rs, Ns, Ks, SenseT, ConceptT) :-
    (   sense_vector_cache(SenseT, ConceptT)
    ->  true
    ;   findall(I, ( member(R, Rs), member(St, Ss), member(Wd, Ws),
                     role(Wd, St, C), word_sense(Wd, C, R, N), nth0(I, Ns, N) ), SenseT),
        findall(KI, ( member(N, Ns), sense_concept(N, K), nth0(KI, Ks, K) ), ConceptT),
        assertz(sense_vector_cache(SenseT, ConceptT))
    ).

%% vector_file is det.
%  Reads {"mode", "d", "word_emb", "delta", "cases": [[Reg, State, Word], ...]}
%  and writes one JSON line per case: {"vector": [...] or null, "status"}.
vector_file :-
    read_json_file(J),
    atom_string(Mode, J.mode),
    Tabs = emb(Mode, J.d, J.word_emb, J.delta),
    forall(member([R, S, W], J.cases),
           ( sense_vector(R, S, W, Tabs, V, St),
             ( V == none -> VJ = null ; VJ = V ),
             json_write_dict(user_output, _{vector: VJ, status: St}, [width(0)]),
             nl )).
