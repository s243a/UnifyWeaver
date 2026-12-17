:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% wam_rust_lowered_emitter.pl — WAM-lowered Rust emission
%
% Emits one Rust function per deterministic predicate.
% Simple register operations are inlined as direct Rust code; complex
% instructions delegate to vm methods from state.rs.
%
% For multi-clause predicates (try_me_else), only clause 1 is lowered.
% Clause 2+ stays in the interpreter's instruction array for backtrack.
%
% Modelled on wam_go_lowered_emitter.pl (475 lines) and
% wam_fsharp_lowered_emitter.pl (646 lines).

:- module(wam_rust_lowered_emitter, [
    wam_rust_lowerable/3,
    lower_predicate_to_rust/4,
    is_deterministic_pred_rust/1,
    rust_lowered_func_name/2,
    rust_lowered_dispatch_profile/4,
    rust_heads_mutually_exclusive/1
]).

:- use_module(library(lists)).
:- use_module(wam_ite_structurer, [structure_ite/2, split_commit/3, is_commit/1]).
:- use_module(wam_clause_chain, [clause_chain/2]).
:- use_module(wam_rust_target, [escape_rust_string/2, wam_line_to_rust_instr/4]).
:- use_module(wam_rust_reg, [rust_reg_literal/2]).
:- use_module(wam_text_parser, [wam_classify_constant_token/2,
                                 wam_tokenize_line/2]).

% =====================================================================
% Parsing
% =====================================================================

parse_wam_text(WamText, Instrs) :-
    atom_string(WamText, S),
    split_string(S, "\n", "", Lines),
    parse_lines(Lines, Instrs).

% Lines are split by the shared quote-aware tokenizer (wam_text_parser), as
% the instruction-table path does: a quoted constant keeps its spaces and
% commas ('say "hi"', 'a,b'), its escapes are resolved ('c\\d' is the atom
% c\d), and the conjunction functor ",/2" stays one token. Splitting on
% space and comma used to cut such constants apart, so the instruction no
% longer matched instr_from_parts/2 and was silently dropped.
parse_lines([], []).
parse_lines([Line|Rest], Instrs) :-
    wam_tokenize_line(Line, CleanParts),
    (   CleanParts == []
    ->  parse_lines(Rest, Instrs)
    ;   CleanParts = [First|_],
        (   sub_string(First, _, 1, 0, ":")
        ->  parse_lines(Rest, Instrs)
        ;   instr_from_parts(CleanParts, Instr)
        ->  Instrs = [Instr|RestInstrs],
            parse_lines(Rest, RestInstrs)
        ;   parse_lines(Rest, Instrs)
        )
    ).

instr_from_parts(["get_constant", C, Ai], get_constant(C, Ai)).
instr_from_parts(["get_variable", Xn, Ai], get_variable(Xn, Ai)).
instr_from_parts(["get_value", Xn, Ai], get_value(Xn, Ai)).
instr_from_parts(["get_structure", F, Ai], get_structure(F, Ai)).
instr_from_parts(["get_list", Ai], get_list(Ai)).
instr_from_parts(["get_nil", Ai], get_nil(Ai)).
instr_from_parts(["get_integer", N, Ai], get_integer(N, Ai)).
instr_from_parts(["unify_variable", Xn], unify_variable(Xn)).
instr_from_parts(["unify_value", Xn], unify_value(Xn)).
instr_from_parts(["unify_constant", C], unify_constant(C)).
instr_from_parts(["put_variable", Xn, Ai], put_variable(Xn, Ai)).
instr_from_parts(["put_value", Xn, Ai], put_value(Xn, Ai)).
instr_from_parts(["put_constant", C, Ai], put_constant(C, Ai)).
instr_from_parts(["put_structure", F, Ai], put_structure(F, Ai)).
instr_from_parts(["put_list", Ai], put_list(Ai)).
instr_from_parts(["set_variable", Xn], set_variable(Xn)).
instr_from_parts(["set_value", Xn], set_value(Xn)).
instr_from_parts(["set_constant", C], set_constant(C)).
instr_from_parts(["call", P, N], call(P, N)).
instr_from_parts(["execute", P], execute(P)).
instr_from_parts(["proceed"], proceed).
instr_from_parts(["fail"], fail).
instr_from_parts(["allocate"], allocate).
instr_from_parts(["deallocate"], deallocate).
instr_from_parts(["builtin_call", Op, Ar], builtin_call(Op, Ar)).
instr_from_parts(["call_foreign", Pred, Ar], call_foreign(Pred, Ar)).
instr_from_parts(["try_me_else", L], try_me_else(L)).
instr_from_parts(["retry_me_else", L], retry_me_else(L)).
instr_from_parts(["trust_me"], trust_me).
instr_from_parts(["jump", L], jump(L)).
instr_from_parts(["cut_ite"], cut_ite).
% M144: Y-level soft cut, now the Rust compile path's default ITE form
% (ite_use_y_level(true)). The shared structurer's is_commit/1 already
% accepts cut(Yn); get_level is a no-op in the lowered if/else since
% the structurer consumes the commit.
instr_from_parts(["get_level", Y], get_level(Y)).
instr_from_parts(["cut", Y], cut(Y)).

% =====================================================================
% Label-preserving parse + if-then-else structuring
% =====================================================================
%
%  The base parser drops label lines, so the boundaries of an
%  (C -> T ; E) / \+ / once block are lost. The previous emitter simply
%  no-op'd try_me_else/cut_ite/jump/trust_me, which dropped the structure
%  entirely and emitted the condition, then- and else-branches as one flat
%  conjunction (e.g. unifying the output with BOTH branch values), so the
%  lowered function always failed.
%
%  parse_wam_text_labeled keeps label(Name) markers (and cut_ite) so
%  structure_ite can fold each block into an ite(Cond,Then,Else) term.
%  Rust's get_reg derefs through the binding table, so trail save/undo
%  alone restores a failed condition's bindings — no register snapshot is
%  needed (unlike the Go backend). Mirrors the shared wam_ite_structurer.

parse_wam_text_labeled(WamText, Instrs) :-
    atom_string(WamText, S),
    split_string(S, "\n", "", Lines),
    parse_lines_labeled(Lines, Instrs).

parse_lines_labeled([], []).
parse_lines_labeled([Line|Rest], Instrs) :-
    wam_tokenize_line(Line, CleanParts),
    (   CleanParts == []
    ->  parse_lines_labeled(Rest, Instrs)
    ;   CleanParts = [First|_],
        (   sub_string(First, _, 1, 0, ":")
        ->  sub_string(First, 0, _, 1, LabelStr),
            Instrs = [label(LabelStr)|More],   % keep as string to match try_me_else/jump args
            parse_lines_labeled(Rest, More)
        ;   instr_from_parts(CleanParts, Instr)
        ->  Instrs = [Instr|More],
            parse_lines_labeled(Rest, More)
        ;   parse_lines_labeled(Rest, Instrs)
        )
    ).

% structure_ite/2, split_commit/3 and is_commit/1 are shared across the
% lowered backends — see wam_ite_structurer.pl.

%% rust_base_instrs(+WamCode, -Instrs)  — base (label-stripped) parse or list.
rust_base_instrs(WamCode, Instrs) :-
    ( is_list(WamCode) -> Instrs = WamCode ; parse_wam_text(WamCode, Instrs) ).

%% rust_structured_clause1(+WamCode, -Structured) is semidet.
rust_structured_clause1(WamCode, Structured) :-
    ( is_list(WamCode) -> LInstrs = WamCode ; parse_wam_text_labeled(WamCode, LInstrs) ),
    \+ ( LInstrs = [try_me_else(_)|_] ),   % not predicate-level multi-clause
    take_to_proceed(LInstrs, C1L),
    structure_ite(C1L, Structured),
    \+ member(try_me_else(_), Structured),
    \+ member(trust_me, Structured),
    \+ member(retry_me_else(_), Structured).

%% rust_supported_structured(+StructuredInstr)
rust_supported_structured(ite(C, T, E)) :- !,
    forall(member(I, C), rust_supported_structured(I)),
    forall(member(I, T), rust_supported_structured(I)),
    forall(member(I, E), rust_supported_structured(I)).
rust_supported_structured(I) :- rust_supported(I).

% =====================================================================
% Lowerability
% =====================================================================

%% wam_rust_lowerable(+Pred/Arity, +WamCode, -Reason)
%  True if the predicate can be lowered to a direct Rust function.
wam_rust_lowerable(PI, WamCode, Reason) :-
    ( PI = _M0:P0/A0 -> true ; PI = P0/A0 ),
    (   % F11 (self-tail-recursion -> native loop) takes precedence over every
        % other class: a predicate that IS a single-recursive-clause tail loop
        % compiles to a `loop { }` instead of a per-recursion re-dispatch. Idea
        % adapted from mprolog's tail_recursive/independ_head (see the F11
        % header block below). Gated behind the module flag `rust_f11_flag`
        % (default off — the tier measured net-negative on B2, so it is banked
        % OFF; enable via the f11_tail_loop(true) option or UW_F11_ON=1).
        % Declines for anything that does not fit the shape, so the checks below
        % still run.
        rust_f11_flag_on,
        wam_rust_f11_lowerable(P0/A0, WamCode, _F11Clauses, _RecIdx)
    ->  Reason = tail_loop
    ;   wam_rust_lowerable_nonf11(WamCode, Reason)
    ).

%% rust_f11_flag_on is semidet — true when F11 lowering is enabled for this run.
rust_f11_flag_on :- catch(nb_getval(rust_f11_flag, true), _, fail).

%% wam_rust_lowerable_nonf11(+WamCode, -Reason)
%  The pre-F11 classifier (unchanged) for every non-tail-loop shape.
wam_rust_lowerable_nonf11(WamCode, Reason) :-
    rust_base_instrs(WamCode, Instrs),
    clause1_instrs(Instrs, C1),
    (   % T5: multi-clause predicate discriminating on a distinct
        % first-argument constant lowers to a bound-checked if-cascade over
        % ALL clauses (no interpreter hop for clauses 2+ when A1 is bound).
        % Takes precedence over multi_clause_1.
        rust_clause_chain_lowerable(Instrs, _Guards)
    ->  Reason = clause_chain
    ;   % No internal ITE: existing deterministic / multi-clause path.
        \+ member(try_me_else(_), C1),
        forall(member(I, C1), rust_supported(I))
    ->  ( is_deterministic_pred_rust(Instrs)
        ->  Reason = deterministic
        ;   % T4: every clause is a clean supported deterministic body — lower
            % them ALL inline (tried in order with restore-between), so the
            % function never returns to the interpreter for clauses 2+. Takes
            % precedence over multi_clause_1 (clause-1 only).
            rust_all_clauses_lowerable(Instrs)
        ->  Reason = multi_clause_n
        ;   Reason = multi_clause_1
        )
    ;   % Clause-1 has an inner choice point: lower only if it is a pure
        % (C -> T ; E) / \+ / once block whose pieces are all supported.
        \+ ( Instrs = [try_me_else(_)|_] ),   % single-clause predicate
        rust_structured_clause1(WamCode, Structured),
        forall(member(I, Structured), rust_supported_structured(I)),
        Reason = ite_lowered
    ).

clause1_instrs([], []).
clause1_instrs([try_me_else(_)|Rest], C1) :- !,
    take_to_proceed(Rest, C1).
clause1_instrs(Instrs, Instrs).

%% rust_lowered_dispatch_profile(+PI, +WamCode, +Reason, -Profile) is semidet.
%
%  What a caller needs in order to decide whether a LOWERED predicate may be
%  reached from an interpreted `call`/`execute` (D55's "sound intermediate";
%  the whole-predicate determinism-class idea is credited in
%  `docs/proposals/MPROLOG_MINING_NOTES.md`, finding F2).
%
%  Only the two classes whose first solution is their only solution are
%  profiled:
%
%    * `deterministic` — a single clause with no choice-point instruction at
%      all;
%    * `ite_lowered` — a single clause whose only inner choice point is a
%      committed `(C -> T ; E)` / `\+` / `once` block, which the structurer has
%      already folded away;
%    * `clause_chain` — a first-argument constant cascade in which every
%      discriminator is a distinct ATOM and every clause remainder is itself
%      choice-point free. Guards are returned so the call site can check that
%      the first argument really is one of them before dispatching: with an
%      unbound or non-matching first argument the cascade returns `false`
%      meaning "declined", which an interpreted caller must not read as
%      "failed".
%
%  Profile = `dispatch_profile(Calls, Builtins, Foreigns, Guards)`, where
%  Calls are the `call/2`/`execute/1` targets ("name/arity" strings), Builtins
%  the `builtin_call/2` operators, Foreigns the `call_foreign/2` targets, and
%  Guards the atom discriminators (`[]` for `deterministic`). Fails for any
%  other class.
rust_lowered_dispatch_profile(PI, WamCode, Reason,
                              dispatch_profile(Calls, Builtins, Foreigns, Guards)) :-
    rust_base_instrs(WamCode, Instrs),
    (   Reason == tail_loop
    ->  Guards = [],
        ( PI = _M:P0/A0 -> true ; PI = P0/A0 ),
        wam_rust_f11_lowerable(P0/A0, WamCode, F11Clauses, RecIdx),
        format(string(SelfKey0), '~w/~w', [P0, A0]),
        % Body = every clause's goals, flattened, with the ONE tail self-call
        % (the loop back-edge) removed — it is not a runtime callee.
        nth0(RecIdx, F11Clauses, RecCl0),
        rust_f11_recursive_body(RecCl0, RecBody0),
        findall(Other, ( nth0(J, F11Clauses, ClJ), J =\= RecIdx, Other = ClJ ), OtherCls),
        append([RecBody0|OtherCls], AllStruct),
        rust_flatten_structured(AllStruct, Body),
        SelfKey = SelfKey0
    ;   Reason == deterministic
    ->  Guards = [], SelfKey = '',
        clause1_instrs(Instrs, Body0),
        rust_flatten_structured(Body0, Body)
    ;   Reason == ite_lowered
    ->  Guards = [], SelfKey = '',
        rust_structured_clause1(WamCode, Structured),
        rust_flatten_structured(Structured, Body)
    ;   Reason == clause_chain, SelfKey = ''
    ->  rust_clause_chain_lowerable(Instrs, G0),
        findall(A,
                ( member(guard(V, _), G0),
                  wam_classify_constant_token(V, atom(A)) ),
                Guards),
        length(G0, NG),
        length(Guards, NG),          % every discriminator must be an atom
        findall(Rem, member(guard(_, Rem), G0), Rems),
        append(Rems, Body1),
        rust_flatten_structured(Body1, Body)
    ),
    findall(P, ( member(I, Body), ( I = call(P, _) ; I = execute(P) ),
                 \+ rust_key_match(P, SelfKey) ), Calls),
    findall(Op, ( member(I, Body), I = builtin_call(Op, _) ), Builtins),
    findall(F, ( member(I, Body), I = call_foreign(F, _) ), Foreigns).

%% rust_flatten_structured(+Instrs, -Flat)
%  Flatten `ite(Cond, Then, Else)` blocks so the profile above sees every goal
%  the lowered function can actually run, not just the top level.
rust_flatten_structured([], []).
rust_flatten_structured([ite(C, T, E)|Rest], Flat) :- !,
    rust_flatten_structured(C, FC),
    rust_flatten_structured(T, FT),
    rust_flatten_structured(E, FE),
    rust_flatten_structured(Rest, FR),
    append([FC, FT, FE, FR], Flat).
rust_flatten_structured([I|Rest], [I|Flat]) :-
    rust_flatten_structured(Rest, Flat).

take_to_proceed([], []).
take_to_proceed([proceed|_], [proceed]) :- !.
take_to_proceed([I|Rest], [I|More]) :- take_to_proceed(Rest, More).

%% rust_split_clauses(+Instrs, -Clauses) is semidet.
%  Split a multi-clause predicate (opens with try_me_else) at the choice-point
%  separators into per-clause instruction lists (T4 / multi_clause_n).
rust_split_clauses([try_me_else(_)|Rest], [Clause|More]) :-
    rust_collect_clause(Rest, Clause, After),
    rust_split_more(After, More).

rust_split_more([], []).
rust_split_more([retry_me_else(_)|Rest], [Clause|More]) :- !,
    rust_collect_clause(Rest, Clause, After),
    rust_split_more(After, More).
rust_split_more([trust_me|Rest], [Clause|More]) :- !,
    rust_collect_clause(Rest, Clause, After),
    rust_split_more(After, More).

rust_collect_clause([], [], []).
rust_collect_clause([retry_me_else(L)|Rest], [], [retry_me_else(L)|Rest]) :- !.
rust_collect_clause([trust_me|Rest], [], [trust_me|Rest]) :- !.
rust_collect_clause([I|Rest], [I|More], After) :-
    rust_collect_clause(Rest, More, After).

%% rust_all_clauses_lowerable(+Instrs) is semidet.
%  True when EVERY clause is a clean supported deterministic body (no inner
%  choice point, ends in a terminal) — the T4 (multi_clause_n) condition.
rust_all_clauses_lowerable(Instrs) :-
    rust_split_clauses(Instrs, Clauses),
    Clauses = [_, _ | _],
    forall(member(Cl, Clauses),
           ( \+ member(try_me_else(_), Cl),
             forall(member(I, Cl), rust_supported(I)),
             last(Cl, Last), rust_clause_terminal(Last) )).

rust_clause_terminal(proceed).
rust_clause_terminal(fail).
rust_clause_terminal(execute(_)).

%% rust_clause_chain_lowerable(+Instrs, -Guards) is semidet.
%  True when the predicate is a distinct-first-argument-constant clause
%  chain (T5) and every clause's remainder is a supported deterministic
%  body. Guards is the shared front-end's guard(Const, Remainder) list.
rust_clause_chain_lowerable(Instrs, Guards) :-
    clause_chain(Instrs, chain(Guards)),
    forall(member(guard(_, Rem), Guards),
           ( is_deterministic_pred_rust(Rem),
             forall(member(I, Rem), rust_supported(I)) )).

%% is_deterministic_pred_rust(+Instrs)
%  True if the instruction list has no choice point instructions.
is_deterministic_pred_rust(Instrs) :-
    \+ member(try_me_else(_), Instrs),
    \+ member(retry_me_else(_), Instrs),
    \+ member(trust_me, Instrs).

rust_supported(allocate).
rust_supported(deallocate).
rust_supported(get_constant(_, _)).
rust_supported(get_variable(_, _)).
rust_supported(get_value(_, _)).
rust_supported(get_structure(_, _)).
rust_supported(get_list(_)).
rust_supported(get_nil(_)).
rust_supported(get_integer(_, _)).
rust_supported(unify_variable(_)).
rust_supported(unify_value(_)).
rust_supported(unify_constant(_)).
rust_supported(put_constant(_, _)).
rust_supported(put_variable(_, _)).
rust_supported(put_value(_, _)).
rust_supported(put_structure(_, _)).
rust_supported(put_list(_)).
rust_supported(set_variable(_)).
rust_supported(set_value(_)).
rust_supported(set_constant(_)).
rust_supported(call(_, _)).
rust_supported(execute(_)).
rust_supported(proceed).
rust_supported(fail).
rust_supported(builtin_call(_, _)).
rust_supported(call_foreign(_, _)).
rust_supported(try_me_else(_)).
rust_supported(trust_me).
rust_supported(cut_ite).
rust_supported(cut(_)).       % M144: Y-level soft cut commit
rust_supported(get_level(_)). % M144: cut-level capture (no-op when lowered)
rust_supported(jump(_)).

% =====================================================================
% F11 — self-tail-recursion -> native loop (Stage 1 of the lowered-tier
% throughput plan, docs/proposals/WAM_RUST_LOWERED_TIER_THROUGHPUT_PLAN.md)
% =====================================================================
%
% ATTRIBUTION. The recognition test below (a single genuinely-tail-recursive
% clause plus mutually-exclusive base clauses, compiled to one flat loop with
% no per-recursion choice point or environment re-dispatch) is an idea adapted
% from Kenichi Sasagawa's M-Prolog / N-Prolog `tail_recursive/6` +
% `independ_head/1` (`jump.pl:2210-2270`), finding F11 in
% docs/proposals/MPROLOG_MINING_NOTES.md. Idea only — no mprolog code was
% copied. mprolog is distributed under the Modified BSD licence; per its terms
% this adapted logic carries the notice below.
%
%   Modified BSD notice (for the mprolog-derived F11 recognition idea):
%   Copyright (c) Kenichi Sasagawa. M-Prolog / N-Prolog, Modified BSD licence
%   (https://github.com/sasagawa888/mprolog). Redistribution and use in source
%   and binary forms, with or without modification, are permitted provided that
%   the copyright notice and this notice are retained. This UnifyWeaver code is
%   an independent reimplementation of the *idea*, not a copy of mprolog source.
%
% SOUNDNESS. F11 is a first-solution native tier, dispatched from an interpreted
% call/execute through the same `lowered_call` -> `lowered_dispatch` guard as the
% D55 sound intermediate. Two properties keep it sound:
%   1. Clause selection is deterministic. The base clause(s) and the single
%      recursive clause are mutually exclusive (the WAM compiler proved it by
%      emitting switch_on_term / switch_on_structure first-argument indexing, or
%      the heads differ structurally, e.g. [] vs [_|_]). At most one clause's
%      head matches a given goal, so the loop's first solution is the predicate's
%      only solution. If more than one clause could match, F11 declines.
%   2. Body cross-calls cannot corrupt the caller. Each user call/execute in a
%      lowered body runs the interpreter (`vm.run()`) inside a raised
%      `backtrack_floor` (D71) that confines its backtracking to choice points it
%      itself created; a callee that fails returns cleanly rather than resuming a
%      caller's alternative (mprolog F3's negative example: the nondet->det
%      crossing). Should a call nonetheless leave a live choice point, the
%      runtime `lowered_dispatch` guard rolls the whole call back and defers to
%      the interpreter (decline-if-unsure). So a non-deterministic body execution
%      is never committed; only genuinely deterministic runs take the fast path.
%
% Note we do NOT require independ_head for correctness the way mprolog does: our
% emission runs the real head-unification instructions (get_value handles a
% repeated head variable), so a repeated head variable is safe. Determinism is
% carried instead by the mutual-exclusivity check above.

%% rust_heads_mutually_exclusive(+Heads) is semidet.
%  True when the clause heads are pairwise non-unifiable, i.e. at most one clause
%  can match any goal. This is the determinism carrier for F11: it makes the
%  loop's first solution the predicate's ONLY solution, so committing to it and
%  never leaving a choice point cannot drop an answer an interpreted caller would
%  have found by backtracking into another clause. Checked on FRESH copies so the
%  test never binds the real heads.
rust_heads_mutually_exclusive(Heads) :-
    \+ ( append(_, [H1|Rest], Heads),
         member(H2, Rest),
         \+ \+ ( copy_term(H1, H1c), copy_term(H2, H2c), H1c = H2c ) ).

%% wam_rust_f11_lowerable(+Pred/Arity, +WamCode, -Clauses, -RecIdx) is semidet.
%  True when the predicate is a single-recursive-clause tail loop. Clauses is
%  the per-clause structured instruction list (inner ITE folded), RecIdx the
%  0-based index of the one recursive (tail self-call) clause.
wam_rust_f11_lowerable(Pred/Arity, WamCode, Clauses, RecIdx) :-
    ( is_list(WamCode) -> LInstrs = WamCode ; parse_wam_text_labeled(WamCode, LInstrs) ),
    format(string(SelfKey), '~w/~w', [Pred, Arity]),
    rust_f11_split_clauses(LInstrs, RawClauses),
    RawClauses = [_|_],
    maplist(rust_f11_structure_clause, RawClauses, Clauses),
    % Exactly one clause is recursive: its terminal is `execute SelfKey`.
    findall(I, ( nth0(I, Clauses, Cl), rust_clause_tail_is(Cl, SelfKey) ), RecIdxs),
    RecIdxs = [RecIdx],
    % Every clause is fully structurable/supported with no residual predicate
    % choice point (all ITE folded) — a malformed split fails here, so we then
    % decline rather than emit wrong code.
    forall(member(Cl2, Clauses),
           ( forall(member(SI, Cl2), rust_supported_structured(SI)),
             \+ member(try_me_else(_), Cl2),
             \+ member(retry_me_else(_), Cl2),
             \+ member(trust_me, Cl2) )),
    % Single recursive clause: no OTHER clause calls or executes self, and the
    % recursive clause's only self reference is the tail call.
    forall(( nth0(J, Clauses, ClJ), J =\= RecIdx ),
           \+ rust_struct_refs_pred(ClJ, SelfKey)),
    nth0(RecIdx, Clauses, RecCl),
    rust_f11_recursive_body(RecCl, _Body0),          % strips exactly one tail exec
    \+ rust_struct_refs_pred_nontail(RecCl, SelfKey),
    % PURE-BODY restriction (Stage 1 shipped bank): no clause makes ANY user
    % call/execute other than the single recursive tail self-call. A body that
    % re-enters the interpreter (`vm.run()`) can reach a NON-deterministic
    % callee (e.g. a store-backed seek that enumerates rows); confining that
    % soundly across both lanes needs the Stage 2 direct lowered->lowered
    % deterministic-call convention (O1). Until then F11 lowers only predicates
    % whose iteration is self-contained (head match + pure builtins + the loop),
    % which is safe on the term AND store lanes. See the throughput plan §5.
    rust_f11_body_pure(Clauses, SelfKey).

%% rust_f11_body_pure(+Clauses, +SelfKey) is semidet.
%  True when no clause contains a user call/execute except the one tail self
%  reference. Pure builtins (builtin_call) and structural ops are allowed.
rust_f11_body_pure(Clauses, SelfKey) :-
    forall(member(Cl, Clauses),
           ( rust_struct_flat(Cl, Flat),
             forall(member(I, Flat),
                    ( I = call(_, _) -> fail
                    ; I = execute(P) -> rust_key_match(P, SelfKey)
                    ; true )) )).

%% rust_f11_split_clauses(+LabeledInstrs, -Clauses)
%  Split a labelled instruction stream into per-clause instruction lists. A
%  clause runs up to and including its first terminal (proceed/fail/execute);
%  predicate-level choice-point separators (try_me_else/retry_me_else/trust_me)
%  and clause labels are skipped between clauses. Inner-ITE separators sit
%  BEFORE the terminal and stay inside the clause for the structurer to fold.
rust_f11_split_clauses([], []) :- !.
rust_f11_split_clauses(Instrs, [Clause|More]) :-
    rust_f11_skip_seps(Instrs, Instrs1),
    Instrs1 = [_|_],
    rust_f11_collect_clause(Instrs1, Clause, Rest),
    rust_f11_split_clauses(Rest, More).

rust_f11_skip_seps([try_me_else(_)|R], R2) :- !, rust_f11_skip_seps(R, R2).
rust_f11_skip_seps([retry_me_else(_)|R], R2) :- !, rust_f11_skip_seps(R, R2).
rust_f11_skip_seps([trust_me|R], R2) :- !, rust_f11_skip_seps(R, R2).
rust_f11_skip_seps([label(_)|R], R2) :- !, rust_f11_skip_seps(R, R2).
rust_f11_skip_seps(R, R).

rust_f11_collect_clause([I|R], [I], R) :- rust_f11_terminal(I), !.
rust_f11_collect_clause([I|R], [I|More], Rest) :- rust_f11_collect_clause(R, More, Rest).

rust_f11_terminal(proceed).
rust_f11_terminal(fail).
rust_f11_terminal(execute(_)).

%% rust_f11_structure_clause(+RawClause, -StructuredClause) is semidet.
rust_f11_structure_clause(Raw, Struct) :- structure_ite(Raw, Struct).

%% rust_clause_tail_is(+StructuredClause, +SelfKey) — last goal is execute SelfKey.
rust_clause_tail_is(Cl, SelfKey) :-
    last(Cl, execute(P)),
    rust_key_match(P, SelfKey).

rust_key_match(P, SelfKey) :- ( P == SelfKey -> true ; atom_string(P, S), S == SelfKey ).

%% rust_f11_recursive_body(+RecClause, -BodyWithoutTail) — strip the one tail exec.
rust_f11_recursive_body(Cl, Body) :- append(Body, [execute(_)], Cl).

%% rust_struct_refs_pred(+StructuredInstrs, +SelfKey) — any call/execute to self.
rust_struct_refs_pred(Instrs, SelfKey) :-
    rust_struct_flat(Instrs, Flat),
    member(I, Flat),
    ( I = call(P, _) ; I = execute(P) ),
    rust_key_match(P, SelfKey), !.

%% rust_struct_refs_pred_nontail — a self reference that is NOT the final tail exec.
rust_struct_refs_pred_nontail(Cl, SelfKey) :-
    rust_f11_recursive_body(Cl, Body),
    rust_struct_refs_pred(Body, SelfKey).

%% rust_struct_flat(+StructuredInstrs, -Flat) — flatten ite(C,T,E) blocks.
rust_struct_flat([], []).
rust_struct_flat([ite(C,T,E)|Rest], Flat) :- !,
    rust_struct_flat(C, FC), rust_struct_flat(T, FT), rust_struct_flat(E, FE),
    rust_struct_flat(Rest, FR), append([FC,FT,FE,FR], Flat).
rust_struct_flat([I|Rest], [I|Flat]) :- rust_struct_flat(Rest, Flat).

%% emit_f11_tail_loop(+FuncName, +Pred, +Arity, +Clauses, +RecIdx, +FK, -RustLines)
%  Emit the tail-loop function: try each clause in source order inside a
%  `loop { }`; the base clauses return on their terminal, the one recursive
%  clause rebinds the argument registers (its body's put_* before the stripped
%  tail call already do so) and `continue`s the loop instead of re-dispatching.
%  F11 bodies are pure (rust_f11_body_pure): head match + pure builtins + the
%  loop, with no user call/execute except the tail self-call, so the same body
%  emission as the proven ite_lowered tier is reused verbatim.
emit_f11_tail_loop(FuncName, Pred, Arity, Clauses, RecIdx, ForeignPreds, RustLines) :-
    rust_lo_vm(VmT),
    format(string(Header),
'// ~w — lowered from ~w/~w (F11 self-tail-recursion -> native loop)
pub fn ~w(vm: &mut ~w) -> bool {', [FuncName, Pred, Arity, FuncName, VmT]),
    % The clauses are mutually exclusive (rust_pred_heads_exclusive), so clause
    % ORDER does not change which one matches. Emit the RECURSIVE clause FIRST:
    % during the recursion it is the one that matches every iteration but the
    % last, so trying it first skips a failed base-clause head-match plus its
    % `restore_regs` (which clears the whole register file) on every iteration —
    % that per-iteration restore was the O2 snapshot cost the plan warned of.
    nth0(RecIdx, Clauses, RecCl),
    findall(BCl, ( nth0(J, Clauses, BCl), J =\= RecIdx ), BaseCls),
    with_output_to(string(Body),
        ( format("    loop {~n"),
          % R2b: one lowered clause scope per iteration (heap-cell design
          % section 8): rewound before each later clause, closed on success,
          % rewound and closed after the last failure.
          format("        let _f11 = vm.lo_scope_open();~n"),
          rust_f11_emit_recursive(RecCl, BaseCls, ForeignPreds),
          rust_f11_emit_bases(BaseCls, ForeignPreds),
          format("        return false;~n"),
          format("    }~n") )),
    format(string(Footer), '}', []),
    RustLines = [Header, Body, Footer].

%% rust_f11_emit_recursive(+RecClause, +BaseClauses, +FK) — the one
%  tail-recursive clause. Runs head+body up to the (stripped) tail call, then
%  `continue`s the loop with the argument registers rebound by the body's
%  put_* instructions.
rust_f11_emit_recursive(Cl, BaseCls, ForeignPreds) :-
    rust_f11_recursive_body(Cl, Body),
    format("        // recursive clause -> loop~n"),
    rust_lo_vm(VmT),
    format("        if (|vm: &mut ~w| -> bool {~n", [VmT]),
    emit_instrs(Body, "            ", ForeignPreds),
    format("            true~n"),
    format("        })(vm) { vm.lo_scope_close(_f11); continue; }~n"),
    rust_lo_scope_after_failure(BaseCls, '_f11', "        ").

%% rust_f11_emit_bases(+BaseClauses, +FK) — the non-recursive clauses in order.
rust_f11_emit_bases([], _).
rust_f11_emit_bases([Cl|Rest], ForeignPreds) :-
    rust_lo_vm(VmT),
    format("        if (|vm: &mut ~w| -> bool {~n", [VmT]),
    emit_instrs(Cl, "            ", ForeignPreds),
    format("            false~n"),
    format("        })(vm) { vm.lo_scope_close(_f11); return true; }~n"),
    rust_lo_scope_after_failure(Rest, '_f11', "        "),
    rust_f11_emit_bases(Rest, ForeignPreds).

%% rust_lo_scope_after_failure(+LaterClauses, +Token, +Indent)
%  After a failed clause attempt: rewind the clause scope when another clause
%  follows, rewind and close it after the last one.
rust_lo_scope_after_failure([], Tok, I) :- !,
    format("~wvm.lo_scope_rewind_close(~w);~n", [I, Tok]).
rust_lo_scope_after_failure(_, Tok, I) :-
    format("~wvm.lo_scope_rewind(&~w);~n", [I, Tok]).

% =====================================================================
% Function name generation
% =====================================================================

%% rust_lowered_func_name(+Functor/Arity, -RustFuncName)
%  Generates a valid Rust function name.
%  foo/2 -> "lowered_foo_2", my_pred/3 -> "lowered_my_pred_3"
rust_lowered_func_name(Functor/Arity, Name) :-
    atom_string(Functor, FStr),
    sanitize_rust_ident(FStr, SanStr),
    format(atom(Name), 'lowered_~w_~w', [SanStr, Arity]).

sanitize_rust_ident(In, Out) :-
    string_codes(In, Codes),
    maplist(rust_safe_code, Codes, OutCodes),
    string_codes(OutStr, OutCodes),
    atom_string(Out, OutStr).

rust_safe_code(C, C) :-
    (   C >= 0'a, C =< 0'z -> true
    ;   C >= 0'A, C =< 0'Z -> true
    ;   C >= 0'0, C =< 0'9 -> true
    ;   C =:= 0'_ -> true
    ),
    !.
rust_safe_code(_, 0'_).

% =====================================================================
% Emission
% =====================================================================

%% lower_predicate_to_rust(+Pred/Arity, +WamCode, +Options, -RustLines)
%  Emit a Rust function for the predicate.
lower_predicate_to_rust(PI, WamCode, Options, RustLines) :-
    % R5 (heap-cell rewrite, design section 8): every lowered function is
    % emitted twice, for the `Value` machine (`fn lowered_p_n(vm: &mut
    % WamState)`) and as its cell twin (`fn lowered_p_n_cells(vm: &mut
    % CellWam)`), which runs natively on the heap-cell machine. The twin has
    % the same structure (clause scopes, ITE scopes, loops, guards); its
    % instructions run through the cell machine's own step arms.
    setup_call_cleanup(nb_setval(rust_lo_cells, false),
                       lower_predicate_to_rust_(PI, WamCode, Options, ValueLines),
                       true),
    setup_call_cleanup(nb_setval(rust_lo_cells, true),
                       lower_predicate_to_rust_(PI, WamCode, Options, CellLines),
                       nb_setval(rust_lo_cells, false)),
    append(ValueLines, CellLines, RustLines).

%% rust_lo_cells is semidet: emitting the cell twin.
rust_lo_cells :- catch(nb_getval(rust_lo_cells, true), _, fail).

%% rust_lo_vm(-Type) / rust_lo_suffix(-Suffix): the machine type and the
%  function-name suffix of the function being emitted.
rust_lo_vm(T) :- ( rust_lo_cells -> T = 'crate::state::cell_wam::CellWam' ; T = 'WamState' ).
rust_lo_suffix(S) :- ( rust_lo_cells -> S = '_cells' ; S = '' ).

lower_predicate_to_rust_(PI, WamCode, Options, RustLines) :-
    ( PI = _M:Pred/Arity -> true ; PI = Pred/Arity ),
    rust_lowered_func_name(Pred/Arity, FuncName0),
    rust_lo_suffix(Suffix),
    atom_concat(FuncName0, Suffix, FuncName),
    rust_lo_vm(VmT),
    rust_base_instrs(WamCode, Instrs),
    clause1_instrs(Instrs, C1Instrs),
    (   member(foreign_pred_keys(ForeignPreds0), Options)
    ->  maplist(foreign_key_string, ForeignPreds0, ForeignPreds)
    ;   ForeignPreds = []
    ),
    nb_setval(rust_ite_ctr, 0),
    rust_lo_frame_size(Instrs, Frame),
    nb_setval(rust_lo_frame, Frame),
    % D147: the lowered predicate's indicator, for the context of an
    % existence_error raised by a call with no label (emit_one/2).
    format(atom(CallerKey), '~w/~w', [Pred, Arity]),
    nb_setval(rust_lowered_caller, CallerKey),
    (   % F11 self-tail-recursion -> native loop takes precedence over every
        % other lowering (see the F11 section above), gated by rust_f11_flag.
        rust_f11_flag_on,
        wam_rust_f11_lowerable(Pred/Arity, WamCode, F11Clauses, RecIdx)
    ->  emit_f11_tail_loop(FuncName, Pred, Arity, F11Clauses, RecIdx, ForeignPreds, RustLines)
    ;   % T5/T6 first-argument-constant dispatch takes precedence.
        rust_clause_chain_lowerable(Instrs, Guards)
    ->  emit_clause_chain_rust(FuncName, Pred, Arity, Guards, ForeignPreds, Options, RustLines)
    ;   % T4: a multi-clause predicate whose clauses are all supported
        % deterministic bodies (but not a distinct-first-arg chain) — lower
        % every clause inline, tried in order with a restore between attempts.
        \+ is_deterministic_pred_rust(Instrs),
        rust_all_clauses_lowerable(Instrs)
    ->  emit_multi_clause_n_rust(FuncName, Pred, Arity, Instrs, ForeignPreds, RustLines)
    ;   % Emit the plain clause-1 when it has no inner choice point;
        % otherwise fold its ITE block(s) into structured form (ite/3).
        (   \+ member(try_me_else(_), C1Instrs)
        ->  EmitInstrs = C1Instrs
        ;   rust_structured_clause1(WamCode, EmitInstrs)
        ),
        with_output_to(string(Body), emit_instrs(EmitInstrs, "    ", ForeignPreds)),
        format(string(Header),
'// ~w — lowered from ~w/~w
pub fn ~w(vm: &mut ~w) -> bool {', [FuncName, Pred, Arity, FuncName, VmT]),
        format(string(Footer), '}', []),
        RustLines = [Header, Body, Footer]
    ).

%% emit_clause_chain_rust(+FuncName, +Pred, +Arity, +Guards, +FK, +Options, -RustLines)
%  Multi-clause first-argument dispatch with two back-ends sharing the
%  `wam_clause_chain` front-end's guard list:
%
%   * T5 (default) — an if-cascade comparing the first arg against each
%     clause's distinct discriminator in place (allocation-free
%     `match_reg_atom`).
%   * T6 (gated) — when every discriminator is an atom AND there are at least
%     `t6_min_clauses` of them, emit a native two-stage `match`: a string
%     `match` that maps the first arg's atom to a `Copy` selector index (the
%     immutable borrow ends there, so the clause body can take `&mut vm`),
%     then an integer `match` (a jump table) dispatching to the remainder.
%
%  T6 is gated because for few clauses the compiler flattens the if-cascade to
%  equivalent code (an earlier array-dispatch experiment lost to the compiler),
%  so the native switch only pays off once the linear scan is long enough — see
%  docs/reports/wam_rust_dispatch_alloc_perf.md.
%
%  Both back-ends treat an unbound / non-matching first arg as a `false`
%  return, deferring to the entry wrapper's interpreter fallback (sound: the
%  wrapper's fresh re-run enumerates clauses, and a genuine no-match also
%  fails there). Each clause remainder self-terminates (`proceed` -> `return
%  true`).
emit_clause_chain_rust(FuncName, Pred, Arity, Guards, ForeignPreds, Options, RustLines) :-
    (   rust_t6_applicable(Guards, Options)
    ->  emit_clause_chain_match_rust(FuncName, Pred, Arity, Guards, ForeignPreds, RustLines)
    ;   emit_clause_chain_cascade_rust(FuncName, Pred, Arity, Guards, ForeignPreds, RustLines)
    ).

%% rust_t6_applicable(+Guards, +Options) is semidet.
%  True when first-arg indexing (T6 native match) should be used instead of the
%  T5 if-cascade: every discriminator is an atom (so a string `match` applies)
%  and the clause count meets the gate threshold.
rust_t6_applicable(Guards, Options) :-
    rust_t6_min_clauses(Options, Min),
    length(Guards, N),
    N >= Min,
    forall(member(guard(V, _), Guards), wam_classify_constant_token(V, atom(_))).

%% rust_t6_min_clauses(+Options, -N)
%  Clause-count gate for T6. Override with the `t6_min_clauses(N)` option;
%  defaults to a conservative threshold above which the native `match` beats
%  the compiler-flattened if-cascade (see the perf report).
rust_t6_min_clauses(Options, N) :-
    ( member(t6_min_clauses(N), Options) -> true ; N = 8 ).

% --- T5 back-end: if-cascade ---
emit_clause_chain_cascade_rust(FuncName, Pred, Arity, Guards, ForeignPreds, RustLines) :-
    rust_lo_vm(VmT),
    format(string(Header),
'// ~w — lowered from ~w/~w (T5 first-argument dispatch)
pub fn ~w(vm: &mut ~w) -> bool {', [FuncName, Pred, Arity, FuncName, VmT]),
    with_output_to(string(Body),
        ( % The per-guard dispatch compares the first argument in place (no
          % `let t5a1 = get_reg(...)` clone, no `Value::Atom("...")` per guard).
          % An unbound / non-matching first arg matches no guard and returns
          % false, deferring to the entry wrapper's interpreter fallback exactly
          % as the old explicit is_unbound() check did.
          emit_rust_guards(Guards, ForeignPreds),
          format("    false~n") )),
    format(string(Footer), '}', []),
    RustLines = [Header, Body, Footer].

% --- T6 back-end: native two-stage match (string switch -> jump table) ---
emit_clause_chain_match_rust(FuncName, Pred, Arity, Guards, ForeignPreds, RustLines) :-
    rust_lo_vm(VmT),
    format(string(Header),
'// ~w — lowered from ~w/~w (T6 first-argument indexing / native match)
pub fn ~w(vm: &mut ~w) -> bool {', [FuncName, Pred, Arity, FuncName, VmT]),
    with_output_to(string(Body),
        ( format("    // String switch -> Copy selector (immutable borrow ends here).~n"),
          format("    let _t6sel: i64 = match vm.match_reg_atom_str(\"A1\") {~n"),
          emit_rust_t6_selectors(Guards, 0),
          format("        _ => return false,  // unbound (defer to interpreter) or no clause matches~n"),
          format("    };~n"),
          format("    match _t6sel {  // integer jump table~n"),
          emit_rust_t6_arms(Guards, 0, ForeignPreds),
          format("        _ => {}~n"),
          format("    }~n"),
          format("    false~n") )),
    format(string(Footer), '}', []),
    RustLines = [Header, Body, Footer].

emit_rust_t6_selectors([], _).
emit_rust_t6_selectors([guard(V, _) | Rest], I) :-
    wam_classify_constant_token(V, atom(Name)),
    escape_rust_string(Name, Esc),
    format("        Some(\"~w\") => ~w,~n", [Esc, I]),
    I1 is I + 1,
    emit_rust_t6_selectors(Rest, I1).

emit_rust_t6_arms([], _, _).
emit_rust_t6_arms([guard(_, Rem) | Rest], I, ForeignPreds) :-
    format("        ~w => {~n", [I]),
    emit_instrs(Rem, "            ", ForeignPreds),
    format("        }~n"),
    I1 is I + 1,
    emit_rust_t6_arms(Rest, I1, ForeignPreds).

emit_rust_guards([], _).
emit_rust_guards([guard(V, Rem) | Rest], ForeignPreds) :-
    wam_classify_constant_token(V, Class),
    ( Class = atom(Name)
    ->  escape_rust_string(Name, Esc),
        format("    if vm.match_reg_atom(\"A1\", \"~w\") == Some(true) {~n", [Esc])
    ;   rust_val_literal(V, RustVal),
        (   rust_lo_cells
        ->  format("    if vm.lo_reg_is(\"A1\", &~w) {~n", [RustVal])
        ;   format("    if vm.get_reg(\"A1\").map_or(false, |__v| __v == ~w) {~n", [RustVal])
        )
    ),
    emit_instrs(Rem, "        ", ForeignPreds),
    format("    }~n"),
    emit_rust_guards(Rest, ForeignPreds).

%% emit_multi_clause_n_rust(+FuncName, +Pred, +Arity, +Instrs, +FK, -RustLines)
%  Emit T4: capture the clause-entry state, then try every clause inline as an
%  immediately-invoked closure (its `proceed` returns true, its failures return
%  false), restoring the entry state between attempts. The first clause that
%  succeeds wins (first-solution / deterministic-prefix semantics); on total
%  failure it returns false. The interpreter is never entered for the
%  predicate — clauses 2+ run natively, unlike multi_clause_1.
emit_multi_clause_n_rust(FuncName, Pred, Arity, Instrs, ForeignPreds, RustLines) :-
    rust_split_clauses(Instrs, Clauses),
    rust_lo_vm(VmT),
    format(string(Header),
'// ~w — lowered from ~w/~w (T4 all-clauses inline)
pub fn ~w(vm: &mut ~w) -> bool {', [FuncName, Pred, Arity, FuncName, VmT]),
    with_output_to(string(Body),
        ( % R2b: one lowered clause scope for all the attempts (heap-cell
          % design section 8): rewound before each later clause, closed on
          % success, rewound and closed after the last failure.
          format("    let _t4 = vm.lo_scope_open();~n"),
          emit_rust_clauses(Clauses, ForeignPreds),
          format("    false~n") )),
    format(string(Footer), '}', []),
    RustLines = [Header, Body, Footer].

emit_rust_clauses([], _).
emit_rust_clauses([Cl | Rest], ForeignPreds) :-
    rust_lo_vm(VmT),
    format("    if (|vm: &mut ~w| -> bool {~n", [VmT]),
    emit_instrs(Cl, "        ", ForeignPreds),
    format("    })(vm) { vm.lo_scope_close(_t4); return true; }~n"),
    rust_lo_scope_after_failure(Rest, '_t4', "    "),
    emit_rust_clauses(Rest, ForeignPreds).

%% emit_instrs(+Instrs, +Indent, +ForeignPreds)
%  Emit Rust code for a list of instructions.
emit_instrs([], _, _).
emit_instrs([Instr|Rest], Ind, ForeignPreds) :-
    (   Instr = ite(_, _, Else)
    ->  rust_ite_else_ax_check(Else, Rest)
    ;   true
    ),
    emit_one(Instr, Ind, ForeignPreds),
    emit_instrs(Rest, Ind, ForeignPreds).

% ---------------------------------------------------------------------
% R0b: the lowered if-then-else else path reads no A/X register it did not
% write itself.
% ---------------------------------------------------------------------
%
%  The runtime trail records Y registers only (R0b,
%  docs/reports/wam_rust_r0b_register_trail_audit.md). When a lowered ITE
%  condition fails, `vm.unwind_trail_to(_ite_mark)` undoes the condition's
%  bindings and Y writes, but any A/X register the condition wrote (lowered
%  `put_reg`, delegated `vm.step` arms, a nested `run()`) keeps the
%  condition's value. That is sound only while the else branch, and the code
%  after the ITE on the else path, writes every A/X register before reading
%  it. The WAM compiler guarantees this today (a variable live across an ITE
%  is permanent, so it lives in a Y register); this check makes a compiler
%  change that breaks it fail at generation time instead of silently reading
%  a register the condition clobbered.
%
%  A call/execute/proceed/fail ends the path: a callee overwrites every A/X
%  register, so nothing after it can depend on values from before the ITE.
%  Nested ITEs: their condition and then branch continue from the current
%  written set, their else branch restarts from it, and the code after them
%  sees only the registers both branches wrote.

rust_ite_else_ax_check(Else, Rest) :-
    append(Else, Rest, Path),
    rust_ax_flow(Path, [], Result),
    (   Result = unwritten_read(Reg, Instr)
    ->  throw(error(lowered_ite_else_reads_ax_before_write(Reg, Instr),
                    context(rust_ite_else_ax_check/2, _)))
    ;   true
    ).

%% rust_ax_flow(+Instrs, +Written, -Result)
%  Result is ok(WrittenAfter) (`stop` once a call ends the path) or
%  unwritten_read(Reg, Instr) for the first A/X read with no prior write.
rust_ax_flow(_, stop, ok(stop)) :- !.
rust_ax_flow([], W, ok(W)).
rust_ax_flow([ite(C, T, E)|Rest], W0, Result) :- !,
    rust_ax_flow(C, W0, RC),
    (   RC = ok(Wc)
    ->  rust_ax_flow(T, Wc, RT),
        (   RT = ok(Wt)
        ->  rust_ax_flow(E, W0, RE),
            (   RE = ok(We)
            ->  rust_ax_meet(Wt, We, W1),
                rust_ax_flow(Rest, W1, Result)
            ;   Result = RE
            )
        ;   Result = RT
        )
    ;   Result = RC
    ).
rust_ax_flow([I|Rest], W0, Result) :-
    rust_ax_effect(I, Reads0, Writes0, Ends),
    maplist(rust_ax_name, Reads0, Reads),
    maplist(rust_ax_name, Writes0, Writes),
    (   member(R, Reads), rust_ax_reg(R), \+ memberchk(R, W0)
    ->  Result = unwritten_read(R, I)
    ;   Ends == true
    ->  Result = ok(stop)
    ;   include(rust_ax_reg, Writes, AX),
        append(AX, W0, W1),
        rust_ax_flow(Rest, W1, Result)
    ).

%% rust_ax_name(+Reg, -String): register operands arrive as strings from the
%  text parser and may be atoms in a pre-parsed instruction list.
rust_ax_name(R, S) :-
    (   atom(R) -> atom_string(R, S)
    ;   S = R
    ).

rust_ax_meet(stop, W, W) :- !.
rust_ax_meet(W, stop, W) :- !.
rust_ax_meet(W1, W2, W) :- intersection(W1, W2, W).

%% rust_ax_reg(+Name) is semidet: an A or X register name ("A1", "X12").
rust_ax_reg(Name) :-
    string_codes(Name, [P, D|_]),
    memberchk(P, `AX`),
    code_type(D, digit).

%% rust_ax_effect(+Instr, -Reads, -Writes, -EndsPath)
%  Register reads and writes of one lowered instruction (any class; the
%  caller keeps the A/X ones), and whether the path ends there.
rust_ax_effect(get_constant(_, A), [A], [], false) :- !.
rust_ax_effect(get_integer(_, A), [A], [], false) :- !.
rust_ax_effect(get_nil(A), [A], [], false) :- !.
rust_ax_effect(get_variable(X, A), [A], [X], false) :- !.
rust_ax_effect(get_value(X, A), [X, A], [], false) :- !.
rust_ax_effect(get_structure(_, A), [A], [], false) :- !.
rust_ax_effect(get_list(A), [A], [], false) :- !.
rust_ax_effect(unify_variable(X), [], [X], false) :- !.
rust_ax_effect(unify_value(X), [X], [], false) :- !.
rust_ax_effect(set_variable(X), [], [X], false) :- !.
rust_ax_effect(set_value(X), [X], [], false) :- !.
rust_ax_effect(put_constant(_, A), [], [A], false) :- !.
rust_ax_effect(put_variable(X, A), [], [X, A], false) :- !.
rust_ax_effect(put_value(X, A), [X], [A], false) :- !.
rust_ax_effect(put_structure(_, A), [], [A], false) :- !.
rust_ax_effect(put_list(A), [], [A], false) :- !.
rust_ax_effect(builtin_call(_, N), Reads, [], false) :- !,
    rust_arg_regs(N, Reads).
rust_ax_effect(call_foreign(_, N), Reads, [], false) :- !,
    rust_arg_regs(N, Reads).
rust_ax_effect(call(_, N), Reads, [], true) :- !,
    rust_arg_regs(N, Reads).
rust_ax_effect(execute(P), Reads, [], true) :- !,
    split_string(P, "/", "", Parts),
    last(Parts, NA),
    rust_arg_regs(NA, Reads).
rust_ax_effect(proceed, [], [], true) :- !.
rust_ax_effect(fail, [], [], true) :- !.
rust_ax_effect(_, [], [], false).

%% rust_arg_regs(+N, -Regs): ["A1", .., "AN"] for an arity given as text.
rust_arg_regs(N0, Regs) :-
    (   number(N0) -> N = N0
    ;   catch(atom_number(N0, N), _, fail) -> true
    ;   N = 0
    ),
    (   integer(N), N > 0
    ->  numlist(1, N, Is),
        findall(R, ( member(K, Is), format(string(R), "A~w", [K]) ), Regs)
    ;   Regs = []
    ).

emit_one(Instr, I, ForeignPreds) :-
    rust_lo_cells,
    Instr \= ite(_, _, _),
    !,
    emit_one_cells(Instr, I, ForeignPreds).
emit_one(call(PredStr, NStr), I, ForeignPreds) :-
    member(PredStr, ForeignPreds), !,
    format("~w// call ~w via foreign kernel~n", [I, PredStr]),
    escape_rust_string(PredStr, EPred),
    format("~wif !vm.step(&Instruction::CallForeign(\"~w\".to_string(), ~w)) { return false; }~n",
           [I, EPred, NStr]).
emit_one(execute(PredStr), I, ForeignPreds) :-
    member(PredStr, ForeignPreds),
    sub_atom(PredStr, _, 1, ArityLen, '/'),
    sub_atom(PredStr, _, ArityLen, 0, ArityAtom),
    atom_number(ArityAtom, Arity), !,
    format("~w// execute ~w via foreign kernel~n", [I, PredStr]),
    escape_rust_string(PredStr, EPred),
    format("~wreturn vm.step(&Instruction::CallForeign(\"~w\".to_string(), ~w));~n",
           [I, EPred, Arity]).
% --- If-then-else (structured; see wam_ite_structurer) ---
% The condition runs in an immediately-invoked closure so its `return
% false` means "condition failed"; inside then/else, `return false`
% returns from the lowered function. Before the else branch the machine is
% rolled back to the state before the condition (`lowered_ite_rollback`,
% bug-fix batch 1 B5): the environment stack snapshot (a `call` in the
% condition whose callee failed left the callee's frame on top, so the else
% branch used to read its Y registers from the wrong frame), the condition's
% bindings, and any choice points the condition left. No register snapshot
% is needed: A/X registers are not restored (R0b), and
% rust_ite_else_ax_check/2 (called from emit_instrs/3) checks that the else
% path writes every A/X register before reading it.
emit_one(ite(Cond, Then, Else), I, ForeignPreds) :- !,
    nb_getval(rust_ite_ctr, N0), N is N0 + 1, nb_setval(rust_ite_ctr, N),
    string_concat(I, "    ", I2),
    % R2b: the condition runs inside a lowered ITE scope (heap-cell design
    % section 6.6, section 8): closed when it succeeds, rewound and closed
    % (today's lowered_ite_rollback) before the else branch.
    format("~wlet _ite_s~w = vm.lo_ite_open();~n", [I, N]),
    rust_lo_vm(VmT),
    format("~wlet _ite_cond~w = (|vm: &mut ~w| -> bool {~n", [I, N, VmT]),
    emit_instrs(Cond, I2, ForeignPreds),
    format("~w    true~n", [I]),
    format("~w})(vm);~n", [I]),
    format("~wif _ite_cond~w {~n", [I, N]),
    format("~w    vm.lo_ite_close(_ite_s~w);~n", [I, N]),
    emit_instrs(Then, I2, ForeignPreds),
    format("~w} else {~n", [I]),
    format("~w    vm.lo_ite_rewind_close(_ite_s~w);~n", [I, N]),
    emit_instrs(Else, I2, ForeignPreds),
    format("~w}~n", [I]).
emit_one(Instr, I, _) :-
    emit_one(Instr, I).

% ---------------------------------------------------------------------
% R5: the cell twin's instructions.
% ---------------------------------------------------------------------
%
%  Every instruction of a cell twin runs through the heap-cell machine's own
%  step arm (`CellWam::lo_exec`), with the instruction and its pre-encoded
%  constant (`lo_prep`: an atom or small integer as an immediate cell, other
%  constants imported at use, a functor id, the frame size of `allocate`)
%  built once per call site in a `static`. The instruction literal is the
%  shared table's own (`wam_line_to_rust_instr/4`), so the twin runs exactly
%  the interpreter's semantics for it. `call`/`execute` run the callee
%  nested under a backtrack floor (`lo_call`/`lo_execute`), as the `Value`
%  twin does; a foreign-kernel call is a `CallForeign` step.

emit_one_cells(proceed, I, _) :- !,
    format("~wreturn true;~n", [I]).
emit_one_cells(fail, I, _) :- !,
    format("~wreturn false;~n", [I]).
emit_one_cells(try_me_else(_), _, _) :- !.
emit_one_cells(trust_me, _, _) :- !.
emit_one_cells(cut_ite, _, _) :- !.
emit_one_cells(cut(_), _, _) :- !.
emit_one_cells(get_level(_), _, _) :- !.
emit_one_cells(jump(_), _, _) :- !.
emit_one_cells(call(PredStr, NStr), I, ForeignPreds) :-
    member(PredStr, ForeignPreds), !,
    format("~w// call ~w via foreign kernel~n", [I, PredStr]),
    rust_lo_cell_step(call_foreign(PredStr, NStr), I, false).
emit_one_cells(execute(PredStr), I, ForeignPreds) :-
    member(PredStr, ForeignPreds),
    sub_atom(PredStr, _, 1, ArityLen, '/'),
    sub_atom(PredStr, _, ArityLen, 0, ArityAtom),
    atom_number(ArityAtom, Arity), !,
    format("~w// execute ~w via foreign kernel~n", [I, PredStr]),
    format(string(NStr), "~w", [Arity]),
    rust_lo_cell_step(call_foreign(PredStr, NStr), I, true).
emit_one_cells(call(PredStr, _), I, _) :- !,
    escape_rust_string(PredStr, EPred),
    format("~w// call ~w~n", [I, PredStr]),
    rust_lowered_caller_escaped(ECaller),
    format("~wif !vm.lo_call(\"~w\", \"~w\") { return false; }~n",
           [I, EPred, ECaller]).
emit_one_cells(execute(PredStr), I, _) :- !,
    escape_rust_string(PredStr, EPred),
    format("~w// execute ~w (tail call)~n", [I, PredStr]),
    rust_lowered_caller_escaped(ECaller),
    format("~wreturn vm.lo_execute(\"~w\", \"~w\");~n", [I, EPred, ECaller]).
emit_one_cells(Instr, I, _) :-
    rust_lo_cell_step(Instr, I, false).

%% rust_lo_cell_step(+Instr, +Indent, +Tail)
%  One instruction as a cached `lo_exec` step (`Tail`: its result is the
%  function's).
rust_lo_cell_step(Instr, I, Tail) :-
    rust_lo_instr_parts(Instr, Parts),
    (   wam_line_to_rust_instr(Parts, lowered/0, [], Expr)
    ->  true
    ;   throw(error(rust_lowered_cells_unsupported(Instr), context(rust_lo_cell_step/3, _)))
    ),
    nb_getval(rust_lo_frame, Frame),
    format("~w// ~w~n", [I, Instr]),
    format("~w{~n", [I]),
    format("~w    static LO: std::sync::OnceLock<(Instruction, crate::state::cell_wam::PcInfo)> = std::sync::OnceLock::new();~n", [I]),
    format("~w    let (__i, __p) = LO.get_or_init(|| crate::state::cell_wam::lo_prep(~w, ~w));~n", [I, Expr, Frame]),
    (   Tail == true
    ->  format("~w    return vm.lo_exec(__i, __p);~n", [I])
    ;   format("~w    if !vm.lo_exec(__i, __p) { return false; }~n", [I])
    ),
    format("~w}~n", [I]).

%% rust_lo_instr_parts(+Instr, -Parts): the WAM text parts of a parsed
%  instruction (the tokens wam_line_to_rust_instr/4 reads).
rust_lo_instr_parts(get_nil(Ai), ["get_constant", "[]", AiS]) :- !,
    rust_lo_text(Ai, AiS).
rust_lo_instr_parts(get_integer(N, Ai), ["get_constant", NS, AiS]) :- !,
    rust_lo_text(N, NS), rust_lo_text(Ai, AiS).
rust_lo_instr_parts(Instr, [NameS|ArgsS]) :-
    Instr =.. [Name|Args],
    atom_string(Name, NameS),
    maplist(rust_lo_text, Args, ArgsS).

rust_lo_text(X, S) :- ( string(X) -> S = X ; format(string(S), "~w", [X]) ).

%% rust_lo_frame_size(+Instrs, -N): the largest Y register a lowered
%  function's instructions name (its `allocate` frame size on cells).
rust_lo_frame_size(Instrs, N) :-
    findall(K, ( rust_lo_flat_member(I, Instrs), I =.. [_|Args],
                 member(A, Args), rust_lo_text(A, S),
                 string_concat("Y", D, S), number_string(K, D), integer(K) ), Ks),
    max_list([0|Ks], N).

rust_lo_flat_member(I, Instrs) :-
    member(X, Instrs),
    (   X = ite(C, T, E)
    ->  ( rust_lo_flat_member(I, C) ; rust_lo_flat_member(I, T) ; rust_lo_flat_member(I, E) )
    ;   I = X
    ).

foreign_key_string(Key, String) :-
    (   string(Key)
    ->  String = Key
    ;   atom_string(Key, String)
    ).

% --- Terminal instructions ---

emit_one(proceed, I) :-
    format("~wreturn true;~n", [I]).

emit_one(fail, I) :-
    format("~wreturn false;~n", [I]).

% --- Head unification (get_*) ---

% get_constant — the hot head-match. For an ATOM constant we compare the
% register against the &str in place (vm.match_reg_atom), avoiding the two heap
% allocations the old `get_reg() != Value::Atom("...".to_string())` form paid
% per comparison. Integer/other constants keep the (allocation-free, Copy)
% Value comparison.
% get_constant — the hot head-match. `head_constant` matches the constant
% against the register and, when the register is an unbound variable, BINDS
% that variable (not just the register). Binding the variable is what makes a
% lowered function correct when it is reached as a subroutine (D55 dispatch),
% where the caller passed its own variable in the argument register; it is
% harmless — the register is still set — when the function is the top-level
% entry. It keeps the two allocation-free comparison arms for the common
% already-bound case (an atom compared in place; a Copy literal compared).
emit_one(get_constant(CStr, AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    wam_classify_constant_token(CStr, Class),
    ( Class = atom(Name)
    ->  escape_rust_string(Name, Esc),
        format("~w// get_constant ~w, ~w~n", [I, CStr, AiStr]),
        format("~w{~n", [I]),
        format("~w    match vm.match_reg_atom(\"~w\", \"~w\") {~n", [I, Ai, Esc]),
        format("~w        Some(true) => {}~n", [I]),
        format("~w        Some(false) => return false,~n", [I]),
        format("~w        None => {~n", [I]),
        format("~w            if !vm.head_constant(\"~w\", Value::Atom(\"~w\".into())) { return false; }~n", [I, Ai, Esc]),
        format("~w        }~n", [I]),
        format("~w    }~n", [I]),
        format("~w}~n", [I])
    ;   rust_val_literal(CStr, RustVal),
        format("~w// get_constant ~w, ~w~n", [I, CStr, AiStr]),
        format("~w{~n", [I]),
        format("~w    let _a = vm.get_reg(\"~w\").unwrap_or(Value::Uninit);~n", [I, Ai]),
        format("~w    if _a.is_unbound() || _a == Value::Uninit {~n", [I]),
        format("~w        if !vm.head_constant(\"~w\", ~w) { return false; }~n", [I, Ai, RustVal]),
        format("~w    } else if _a != ~w {~n", [I, RustVal]),
        format("~w        return false;~n", [I]),
        format("~w    }~n", [I]),
        format("~w}~n", [I])
    ).

emit_one(get_integer(NStr, AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    format("~w// get_integer ~w, ~w~n", [I, NStr, AiStr]),
    format("~w{~n", [I]),
    format("~w    let _a = vm.get_reg(\"~w\").unwrap_or(Value::Uninit);~n", [I, Ai]),
    format("~w    if _a.is_unbound() || _a == Value::Uninit {~n", [I]),
    format("~w        if !vm.head_constant(\"~w\", Value::Integer(~w)) { return false; }~n", [I, Ai, NStr]),
    format("~w    } else if _a != Value::Integer(~w) {~n", [I, NStr]),
    format("~w        return false;~n", [I]),
    format("~w    }~n", [I]),
    format("~w}~n", [I]).

emit_one(get_nil(AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    format("~w// get_nil ~w~n", [I, AiStr]),
    format("~w{~n", [I]),
    format("~w    match vm.match_reg_atom(\"~w\", \"[]\") {~n", [I, Ai]),
    format("~w        Some(true) => {}~n", [I]),
    format("~w        Some(false) => return false,~n", [I]),
    format("~w        None => {~n", [I]),
    format("~w            if !vm.head_constant(\"~w\", Value::Atom(\"[]\".into())) { return false; }~n", [I, Ai]),
    format("~w        }~n", [I]),
    format("~w    }~n", [I]),
    format("~w}~n", [I]).

emit_one(get_variable(XnStr, AiStr), I) :-
    rust_reg_name(XnStr, Xn), rust_reg_name(AiStr, Ai),
    format("~w// get_variable ~w, ~w~n", [I, XnStr, AiStr]),
    format("~wif let Some(v) = vm.get_reg(\"~w\") { vm.put_reg(\"~w\", v); }~n", [I, Ai, Xn]).

emit_one(get_value(XnStr, AiStr), I) :-
    rust_reg_name(XnStr, Xn), rust_reg_name(AiStr, Ai),
    format("~w// get_value ~w, ~w~n", [I, XnStr, AiStr]),
    format("~w{~n", [I]),
    format("~w    let va = vm.get_reg(\"~w\").unwrap_or(Value::Uninit);~n", [I, Ai]),
    format("~w    let vx = vm.get_reg(\"~w\").unwrap_or(Value::Uninit);~n", [I, Xn]),
    format("~w    if !vm.unify(&va, &vx) { return false; }~n", [I]),
    format("~w}~n", [I]).

emit_one(get_structure(FStr, AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    format("~w// get_structure ~w, ~w (delegate to step)~n", [I, FStr, AiStr]),
    rust_reg_literal(Ai, RAi),
    escape_rust_string(FStr, EFStr),
    format("~wif !vm.step(&Instruction::GetStructure(Functor::new(\"~w\"), ~w)) { return false; }~n", [I, EFStr, RAi]).

emit_one(get_list(AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    format("~w// get_list ~w (delegate to step)~n", [I, AiStr]),
    rust_reg_literal(Ai, RAi),
    format("~wif !vm.step(&Instruction::GetList(~w)) { return false; }~n", [I, RAi]).

% --- Body construction (put_*) ---

emit_one(put_constant(CStr, AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    rust_val_literal(CStr, RustVal),
    format("~w// put_constant ~w, ~w~n", [I, CStr, AiStr]),
    format("~wvm.put_reg(\"~w\", ~w);~n", [I, Ai, RustVal]).

emit_one(put_variable(XnStr, AiStr), I) :-
    rust_reg_name(XnStr, Xn), rust_reg_name(AiStr, Ai),
    format("~w// put_variable ~w, ~w~n", [I, XnStr, AiStr]),
    format("~w{~n", [I]),
    format("~w    let v = Value::Unbound(WamState::fresh_var_sym(b'V', vm.var_counter));~n", [I]),
    format("~w    vm.var_counter += 1;~n", [I]),
    format("~w    vm.put_reg(\"~w\", v.clone());~n", [I, Xn]),
    format("~w    vm.put_reg(\"~w\", v);~n", [I, Ai]),
    format("~w}~n", [I]).

emit_one(put_value(XnStr, AiStr), I) :-
    rust_reg_name(XnStr, Xn), rust_reg_name(AiStr, Ai),
    format("~w// put_value ~w, ~w~n", [I, XnStr, AiStr]),
    format("~wif let Some(v) = vm.get_reg(\"~w\") { vm.put_reg(\"~w\", v); }~n", [I, Xn, Ai]).

emit_one(put_structure(FStr, AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    format("~w// put_structure ~w, ~w (delegate to step)~n", [I, FStr, AiStr]),
    rust_reg_literal(Ai, RAi),
    escape_rust_string(FStr, EFStr),
    format("~wif !vm.step(&Instruction::PutStructure(Functor::new(\"~w\"), ~w)) { return false; }~n", [I, EFStr, RAi]).

emit_one(put_list(AiStr), I) :-
    rust_reg_name(AiStr, Ai),
    format("~w// put_list ~w (delegate to step)~n", [I, AiStr]),
    rust_reg_literal(Ai, RAi),
    format("~wif !vm.step(&Instruction::PutList(~w)) { return false; }~n", [I, RAi]).

% --- Unify instructions (delegate to step) ---

emit_one(unify_variable(XnStr), I) :-
    rust_reg_name(XnStr, Xn),
    format("~w// unify_variable ~w (delegate to step)~n", [I, XnStr]),
    rust_reg_literal(Xn, RXn),
    format("~wif !vm.step(&Instruction::UnifyVariable(~w)) { return false; }~n", [I, RXn]).

emit_one(unify_value(XnStr), I) :-
    rust_reg_name(XnStr, Xn),
    format("~w// unify_value ~w (delegate to step)~n", [I, XnStr]),
    rust_reg_literal(Xn, RXn),
    format("~wif !vm.step(&Instruction::UnifyValue(~w)) { return false; }~n", [I, RXn]).

emit_one(unify_constant(CStr), I) :-
    rust_val_literal(CStr, RustVal),
    format("~w// unify_constant ~w (delegate to step)~n", [I, CStr]),
    format("~wif !vm.step(&Instruction::UnifyConstant(~w)) { return false; }~n", [I, RustVal]).

% --- Set instructions (delegate to step) ---

emit_one(set_variable(XnStr), I) :-
    rust_reg_name(XnStr, Xn),
    format("~w// set_variable ~w (delegate to step)~n", [I, XnStr]),
    rust_reg_literal(Xn, RXn),
    format("~wif !vm.step(&Instruction::SetVariable(~w)) { return false; }~n", [I, RXn]).

emit_one(set_value(XnStr), I) :-
    rust_reg_name(XnStr, Xn),
    format("~w// set_value ~w (delegate to step)~n", [I, XnStr]),
    rust_reg_literal(Xn, RXn),
    format("~wif !vm.step(&Instruction::SetValue(~w)) { return false; }~n", [I, RXn]).

emit_one(set_constant(CStr), I) :-
    rust_val_literal(CStr, RustVal),
    format("~w// set_constant ~w (delegate to step)~n", [I, CStr]),
    format("~wif !vm.step(&Instruction::SetConstant(~w)) { return false; }~n", [I, RustVal]).

% --- Environment instructions ---

emit_one(allocate, I) :-
    format("~w// allocate~n", [I]),
    format("~wvm.step(&Instruction::Allocate);~n", [I]).

emit_one(deallocate, I) :-
    format("~w// deallocate~n", [I]),
    format("~wvm.step(&Instruction::Deallocate);~n", [I]).

% --- Control instructions ---

% R-1a: the nested `vm.run()` of a lowered call/execute runs under a
% backtrack floor at the call's entry depth (rule L3 of the heap-cell design,
% the mechanism `call_goal_once` uses), so a callee that fails returns false
% here instead of resuming a choice point older than the call.
emit_one(call(PredStr, _NStr), I) :-
    format("~w// call ~w~n", [I, PredStr]),
    escape_rust_string(PredStr, EPred),
    format("~w{~n", [I]),
    format("~w    let saved_cp = vm.cp;~n", [I]),
    format("~w    if let Some(&pc) = vm.labels.get(\"~w\") {~n", [I, EPred]),
    format("~w        vm.pc = pc;~n", [I]),
    format("~w        let saved_floor = vm.backtrack_floor;~n", [I]),
    format("~w        vm.backtrack_floor = vm.choice_points.len();~n", [I]),
    format("~w        let ok = vm.run();~n", [I]),
    format("~w        vm.backtrack_floor = saved_floor;~n", [I]),
    format("~w        if !ok { return false; }~n", [I]),
    rust_lowered_caller_escaped(ECaller),
    format("~w    } else { return vm.unresolved_lowered_call(\"~w\", \"~w\"); }~n",
           [I, EPred, ECaller]),
    format("~w    vm.cp = saved_cp;~n", [I]),
    format("~w}~n", [I]).

emit_one(execute(PredStr), I) :-
    format("~w// execute ~w (tail call)~n", [I, PredStr]),
    escape_rust_string(PredStr, EPred),
    format("~wif let Some(&pc) = vm.labels.get(\"~w\") {~n", [I, EPred]),
    format("~w    vm.pc = pc;~n", [I]),
    format("~w    let saved_floor = vm.backtrack_floor;~n", [I]),
    format("~w    vm.backtrack_floor = vm.choice_points.len();~n", [I]),
    format("~w    let ok = vm.run();~n", [I]),
    format("~w    vm.backtrack_floor = saved_floor;~n", [I]),
    format("~w    return ok;~n", [I]),
    format("~w}~n", [I]),
    rust_lowered_caller_escaped(ECaller),
    format("~wreturn vm.unresolved_lowered_call(\"~w\", \"~w\");~n", [I, EPred, ECaller]).

%  D147: a lowered call/execute whose callee has no label fails as before when
%  the callee is a known procedure (a builtin, a dynamic predicate, ...), and
%  raises existence_error(procedure, PI) when nothing defines it
%  (WamState::unresolved_lowered_call).
rust_lowered_caller_escaped(ECaller) :-
    (   catch(nb_getval(rust_lowered_caller, Caller), _, fail)
    ->  true
    ;   Caller = ''
    ),
    escape_rust_string(Caller, ECaller).

emit_one(builtin_call(OpStr, NStr), I) :-
    format("~w// builtin_call ~w ~w~n", [I, OpStr, NStr]),
    escape_rust_string(OpStr, EscOp),
    format("~wif !vm.step(&Instruction::BuiltinCall(\"~w\".to_string(), ~w)) { return false; }~n", [I, EscOp, NStr]).

emit_one(call_foreign(PredStr, ArStr), I) :-
    format("~w// call_foreign ~w ~w~n", [I, PredStr, ArStr]),
    escape_rust_string(PredStr, EPred),
    format("~wif !vm.step(&Instruction::CallForeign(\"~w\".to_string(), ~w)) { return false; }~n", [I, EPred, ArStr]).

% --- Choicepoint / ITE related (consumed during lowering) ---

emit_one(try_me_else(_), _) :- !.
emit_one(trust_me, _) :- !.
emit_one(cut_ite, _) :- !.
emit_one(cut(_), _) :- !.        % M144: commit consumed by the structurer
emit_one(get_level(_), _) :- !.  % M144: level capture: no-op in lowered if/else
emit_one(jump(_), _) :- !.

% --- Fallback ---

emit_one(Instr, I) :-
    format("~w// TODO: lowered emission for ~w~n", [I, Instr]).

% =====================================================================
% Helpers
% =====================================================================

%% rust_reg_name(+RegStr, -Name)
%  Pass through register name (A1, X2, Y3 etc.) — used for get_reg/put_reg calls.
rust_reg_name(RegStr, Name) :-
    atom_string(RegA, RegStr),
    atom_string(RegA, Name).

%% rust_val_literal(+Str, -RustLiteral)
%  Convert a WAM constant to a Rust value literal.
%
%  Uses the shared wam_classify_constant_token/2 so quoted atoms like
%  `'42'` are classified as atoms (with the outer quotes stripped to
%  `42`) instead of being formatted verbatim with the quote characters
%  baked into the F# string.  This mirrors the F# target's #2422 fix
%  and the existing approach in the Haskell / Go / C++ / Elixir /
%  Python lowered emitters, all of which already delegate to this
%  classifier.
rust_val_literal(Str, RustVal) :-
    wam_classify_constant_token(Str, Class),
    (   Class = integer(N)
    ->  format(atom(RustVal), 'Value::Integer(~w)', [N])
    ;   Class = float(F)
    ->  format(atom(RustVal), 'Value::Float(~w)', [F])
    ;   Class = atom(Name),
        escape_rust_string(Name, EName),
        format(atom(RustVal), 'Value::Atom("~w".into())', [EName])
    ).
