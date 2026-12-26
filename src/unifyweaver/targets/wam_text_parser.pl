:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% wam_text_parser.pl - Shared WAM-text parser building blocks
%
% Per WAM_ITEMS_API_PHILOSOPHY.md and WAM_ITEMS_API_SPECIFICATION.md
% (PR #2086): each WAM target used to ship its own tokenizer +
% recogniser, with subtle bugs that drifted across targets (the
% quote-aware tokenizer fix from PR #2076 lived only in the C++
% target until this module landed; the ,/2 fix from PR #2084 same).
% This module is the single source of truth.
%
% Public predicates:
%   wam_tokenize_line/2        - quote-aware tokenizer (whitespace-
%                                separated, with bare-comma logic that
%                                preserves ",/N"-shaped functor names).
%   wam_recognise_label/2      - one-token line ending in ':' → label
%                                name string.
%   wam_recognise_instruction/2 - token list → standard WAM
%                                instruction term, or fail.
%   wam_text_to_items/2        - high-level: WAM text → list of
%                                label(Name) and instruction items in
%                                source order. Unrecognised lines
%                                silently skipped (the long-standing
%                                tolerance behaviour of every target''s
%                                parser).
%
% The instruction-term shapes are the catalogue from
% WAM_ITEMS_API_SPECIFICATION.md §2 — every target consumes them
% the same way.

:- module(wam_text_parser, [
    wam_tokenize_line/2,           % +Line, -Tokens
    wam_recognise_label/2,         % +Tokens, -LabelName
    wam_recognise_instruction/2,   % +Tokens, -Item
    wam_text_to_items/2,           % +WamText, -Items
    wam_check_aggregates/2,        % +PredIndicator, +Lines
    wam_classify_constant_token/2, % +Token, -Class
    wam_constant_token_is_string/1 % +Token
]).

:- use_module(library(lists)).

% =====================================================================
% wam_text_to_items/2
% =====================================================================

%% wam_text_to_items(+WamText, -Items) is det.
%
%  Items is a list interleaving label(NameStr) and instruction terms
%  in source order. Anything that fails to recognise as either is
%  silently skipped — keeps the format forward-compatible with new
%  instructions that haven''t been added to wam_recognise_instruction
%  yet (and matches every target''s historical tolerance behaviour).
wam_text_to_items(WamText, Items) :-
    atom_string(WamText, S),
    split_string(S, "\n", "", Lines),
    parse_lines(Lines, Items).

parse_lines([], []).
parse_lines([Line|Rest], Items) :-
    wam_tokenize_line(Line, Tokens),
    (   Tokens == []
    ->  parse_lines(Rest, Items)
    ;   wam_recognise_label(Tokens, Name)
    ->  Items = [label(Name)|More],
        parse_lines(Rest, More)
    ;   wam_recognise_instruction(Tokens, Instr)
    ->  Items = [Instr|More],
        parse_lines(Rest, More)
    ;   parse_lines(Rest, Items)
    ).

% =====================================================================
% Tokenizer
% =====================================================================

%% wam_check_aggregates(+PredIndicator, +Lines) is det.
%
%  Throws error(wam_unmatched_aggregate(PredIndicator, Instr), _) unless every
%  `begin_aggregate` in the WAM text of a predicate has its `end_aggregate`,
%  nested ones included, and no clause ends in between. A target takes the
%  place to go on after an aggregate from that pair, and most of them put the
%  code of all predicates in one array, where a missing `end_aggregate` would
%  be found in the next predicate.
wam_check_aggregates(PredIndicator, Lines) :-
    (   member(Line, Lines), sub_string(Line, _, _, _, "_aggregate")
    ->  check_aggregates(Lines, [], PredIndicator)
    ;   true
    ).

check_aggregates([], Open, PI) :-
    ( Open = [Begin | _] -> unmatched_aggregate(PI, Begin) ; true ).
check_aggregates([Line | Lines], Open, PI) :-
    wam_tokenize_line(Line, Tokens),
    (   Tokens = ["begin_aggregate" | _]
    ->  check_aggregates(Lines, [Tokens | Open], PI)
    ;   Tokens = ["end_aggregate" | _]
    ->  (   Open = [_ | Outer]
        ->  check_aggregates(Lines, Outer, PI)
        ;   unmatched_aggregate(PI, Tokens)
        )
    ;   Tokens = [Op | _], memberchk(Op, ["proceed", "execute"]), Open = [Begin | _]
    ->  unmatched_aggregate(PI, Begin)
    ;   check_aggregates(Lines, Open, PI)
    ).

unmatched_aggregate(PI, Tokens) :-
    atomic_list_concat(Tokens, ' ', Instr),
    throw(error(wam_unmatched_aggregate(PI, Instr), _)).

%% wam_tokenize_line(+Line, -Tokens) is det.
%
%  Splits a WAM-text line into tokens. Whitespace separates; bare
%  commas are separators except when immediately followed by ''/''
%  (so the conjunction functor ",/N" survives as one token). Inside
%  quotes, backslash escapes the following character, matching
%  wam_target:quote_wam_constant/2.
%
%  Quoted regions preserve their surrounding quotes attached to the
%  token: ''foo bar'' produces "''foo bar''"; `"hello world"` produces
%  the token `"hello world"` (outer double quotes kept). Single quotes
%  are the atom-vs-number discriminator; double quotes mark a Prolog
%  string spelling. Use wam_classify_constant_token/2 (still returns
%  atom(Name) for both) and wam_constant_token_is_string/1 for the
%  string signal. Keywords like `get_constant` and register names are
%  never quoted in WAM TEXT, so the instruction recognisers (which
%  pattern-match on bare strings) are unaffected.
wam_tokenize_line(Line, Tokens) :-
    string_chars(Line, Chars),
    tokenize_chars(Chars, Tokens).

tokenize_chars([], []).
tokenize_chars([C|Cs], Tokens) :-
    (   ws(C)
    ->  tokenize_chars(Cs, Tokens)
    ;   C == '\''
    ->  read_quoted(Cs, QChars, Rest),
        % Preserve the outer quotes attached to the token so
        % atom-vs-number is recoverable downstream.
        string_chars(Tok, ['\''|QChars]),
        Tokens = [Tok|More],
        tokenize_chars(Rest, More)
    ;   C == '"'
    ->  read_dquoted(Cs, QChars, Rest),
        string_chars(Tok, ['"'|QChars]),
        Tokens = [Tok|More],
        tokenize_chars(Rest, More)
    ;   C == ',' , \+ ( Cs = ['/'|_] )
    ->  % Bare comma (not part of ",/N") is the WAM printer''s
        % argument separator — discard.
        tokenize_chars(Cs, Tokens)
    ;   read_unquoted([C|Cs], TChars, Rest),
        string_chars(Tok, TChars),
        Tokens = [Tok|More],
        tokenize_chars(Rest, More)
    ).

ws(' ').
ws('\t').

% read_quoted/3 returns the inner (escape-resolved) chars WITH the
% trailing closing quote appended, so the caller prepends the opening
% quote and ends up with the quote-bracketed token verbatim.
read_quoted([], [], []).
read_quoted(['\''|Rest], ['\''], Rest) :- !.
read_quoted(['\\', C|Cs], [C|More], Rest) :- !,
    read_quoted(Cs, More, Rest).
read_quoted([C|Cs], [C|More], Rest) :-
    read_quoted(Cs, More, Rest).

% Double-quoted region: same escape rules, delimiter is `"`.
read_dquoted([], [], []).
read_dquoted(['"'|Rest], ['"'], Rest) :- !.
read_dquoted(['\\', C|Cs], [C|More], Rest) :- !,
    read_dquoted(Cs, More, Rest).
read_dquoted([C|Cs], [C|More], Rest) :-
    read_dquoted(Cs, More, Rest).

%% wam_classify_constant_token(+Token, -Class) is det.
%
%  Classify a WAM TEXT constant token (as produced by
%  wam_tokenize_line/2 or any tokenizer following the same
%  quote-preserving convention) into one of:
%
%    atom(NameStr)      - Token came from a quoted region (outer ''
%                         or outer `"..."` present), OR is
%                         bare-but-non-numeric. NameStr is the atom
%                         name with the outer quotes stripped.
%                         Double-quoted tokens STILL classify as
%                         atom(Name) — no `string(_)` Class — so
%                         existing consumers are unchanged.
%    integer(N)         - Bare token that parses as an integer.
%    float(F)           - Bare token that parses as a float.
%
%  The atom-vs-number discriminator is the presence of outer quotes:
%  bare `5` is the integer; quoted ''5'' is the atom. Double-quoted
%  `"hi"` is atom(hi) plus wam_constant_token_is_string/1. This matches
%  the format produced by wam_target:quote_wam_constant/2.
wam_classify_constant_token(Token, Class) :-
    (   string(Token) -> Str = Token
    ;   atom(Token)   -> atom_string(Token, Str)
    ;   number(Token) -> number_string(Token, Str)
    ;   Str = Token
    ),
    string_chars(Str, Chars),
    (   Chars = ['\''|Rest], append(Inner, ['\''], Rest)
    ->  string_chars(Name, Inner),
        Class = atom(Name)
    ;   Chars = ['"'|Rest], append(Inner, ['"'], Rest)
    ->  string_chars(Name, Inner),
        Class = atom(Name)
    ;   catch(number_string(N, Str), _, fail), integer(N)
    ->  Class = integer(N)
    ;   catch(number_string(F, Str), _, fail), float(F)
    ->  Class = float(F)
    ;   Class = atom(Str)
    ).

%% wam_constant_token_is_string(+Token) is semidet.
%  True iff Token has outer double quotes (Prolog string spelling
%  from quote_wam_constant/2). The classifier still returns atom(_)
%  for those tokens; only string-aware emitters (JS) read this.
wam_constant_token_is_string(Token) :-
    (   string(Token) -> Str = Token
    ;   atom(Token)   -> atom_string(Token, Str)
    ;   fail
    ),
    string_chars(Str, Chars),
    Chars = ['"'|Rest],
    append(_, ['"'], Rest).

read_unquoted([], [], []).
read_unquoted([C|Cs], [], [C|Cs]) :- ws(C), !.
read_unquoted([',' | Cs], [], [',' | Cs]) :-
    \+ ( Cs = ['/'|_] ), !.
read_unquoted([C|Cs], [C|More], Rest) :-
    read_unquoted(Cs, More, Rest).

% =====================================================================
% Label / instruction recognisers
% =====================================================================

%% wam_recognise_label(+Tokens, -LabelName) is semidet.
%
%  Recognises a label line. A label is a single token ending in '':''.
%  Strips the colon, returns the LabelName as a string.
wam_recognise_label([First|_], LabelName) :-
    sub_string(First, _, 1, 0, ":"),
    string_length(First, Len),
    L1 is Len - 1,
    sub_string(First, 0, L1, _, LabelName).

%% wam_recognise_instruction(+Tokens, -Item) is semidet.
%
%  Recognises a standard WAM instruction line. Returns the
%  corresponding item term per the catalogue in
%  WAM_ITEMS_API_SPECIFICATION.md §2. Fails (no exception) on
%  unrecognised tokens — caller can chain its own
%  extension-recogniser.
wam_recognise_instruction(["get_constant", C, Ai],     get_constant(C, Ai)).
wam_recognise_instruction(["get_variable", Xn, Ai],    get_variable(Xn, Ai)).
wam_recognise_instruction(["get_value", Xn, Ai],       get_value(Xn, Ai)).
wam_recognise_instruction(["get_structure", F, Ai],    get_structure(F, Ai)).
wam_recognise_instruction(["get_list", Ai],            get_list(Ai)).
wam_recognise_instruction(["get_nil", Ai],             get_nil(Ai)).
wam_recognise_instruction(["get_integer", N, Ai],      get_integer(N, Ai)).
wam_recognise_instruction(["get_float", F, Ai],        get_float(F, Ai)).
wam_recognise_instruction(["unify_variable", Xn],      unify_variable(Xn)).
wam_recognise_instruction(["unify_value", Xn],         unify_value(Xn)).
wam_recognise_instruction(["unify_constant", C],       unify_constant(C)).
wam_recognise_instruction(["unify_nil"],               unify_nil).
wam_recognise_instruction(["unify_void", N],           unify_void(N)).
wam_recognise_instruction(["put_variable", Xn, Ai],    put_variable(Xn, Ai)).
wam_recognise_instruction(["put_value", Xn, Ai],       put_value(Xn, Ai)).
wam_recognise_instruction(["put_unsafe_value", Yn, Ai], put_unsafe_value(Yn, Ai)).
wam_recognise_instruction(["put_constant", C, Ai],     put_constant(C, Ai)).
wam_recognise_instruction(["put_nil", Ai],             put_nil(Ai)).
wam_recognise_instruction(["put_integer", N, Ai],      put_integer(N, Ai)).
wam_recognise_instruction(["put_float", F, Ai],        put_float(F, Ai)).
wam_recognise_instruction(["put_structure", F, Ai],    put_structure(F, Ai)).
wam_recognise_instruction(["put_list", Ai],            put_list(Ai)).
wam_recognise_instruction(["set_variable", Xn],        set_variable(Xn)).
wam_recognise_instruction(["set_value", Xn],           set_value(Xn)).
wam_recognise_instruction(["set_local_value", Xn],     set_local_value(Xn)).
wam_recognise_instruction(["set_constant", C],         set_constant(C)).
wam_recognise_instruction(["set_nil"],                 set_nil).
wam_recognise_instruction(["set_integer", N],          set_integer(N)).
wam_recognise_instruction(["set_void", N],             set_void(N)).
wam_recognise_instruction(["call", P, N],              call(P, N)).
wam_recognise_instruction(["execute", P],              execute(P)).
wam_recognise_instruction(["proceed"],                 proceed).
wam_recognise_instruction(["fail"],                    fail).
wam_recognise_instruction(["allocate"],                allocate).
wam_recognise_instruction(["deallocate"],              deallocate).
wam_recognise_instruction(["builtin_call", Op, Ar],    builtin_call(Op, Ar)).
wam_recognise_instruction(["call_foreign", Pred, Ar],  call_foreign(Pred, Ar)).
wam_recognise_instruction(["arg", N, Reg, OutReg],     arg(N, Reg, OutReg)).
wam_recognise_instruction(["try_me_else", L],          try_me_else(L)).
wam_recognise_instruction(["retry_me_else", L],        retry_me_else(L)).
wam_recognise_instruction(["trust_me"],                trust_me).
%% Indexed-dispatch chain ops (issue #2400) — emitted by
%% build_term_index_with_chains in wam_target.pl for switch_on_term /
%% switch_on_constant / switch_on_structure targets with >1 matching
%% clauses.  Carry the destination body label; CP push uses the
%% in-chain fall-through PC (= the next chain instruction).
wam_recognise_instruction(["try", L],                  try(L)).
wam_recognise_instruction(["retry", L],                retry(L)).
wam_recognise_instruction(["trust", L],                trust(L)).
wam_recognise_instruction(["jump", L],                 jump(L)).
wam_recognise_instruction(["cut_ite"],                 cut_ite).
% M17 soft-cut for if-then-else / negation: get_level Yn snapshots the
% choicepoint level into Yn; cut Yn truncates choicepoints back to it.
wam_recognise_instruction(["get_level", Yn],           get_level(Yn)).
wam_recognise_instruction(["cut", Yn],                 cut(Yn)).
wam_recognise_instruction(["begin_aggregate", K, V, R], begin_aggregate(K, V, R)).
wam_recognise_instruction(["begin_aggregate", K, V, R, W],
                                                       begin_aggregate(K, V, R, W)).
wam_recognise_instruction(["end_aggregate", R],        end_aggregate(R)).
% Indexing instructions: variable-arity tail tokens captured as a list,
% target-side decoders parse them per the dispatch-table convention.
wam_recognise_instruction(["switch_on_constant"                | Es], switch_on_constant(Es)).
wam_recognise_instruction(["switch_on_constant_fallthrough"    | Es], switch_on_constant_fallthrough(Es)).
wam_recognise_instruction(["switch_on_constant_a2"             | Es], switch_on_constant_a2(Es)).
wam_recognise_instruction(["switch_on_constant_a2_fallthrough" | Es], switch_on_constant_a2_fallthrough(Es)).
wam_recognise_instruction(["switch_on_structure"               | Es], switch_on_structure(Es)).
wam_recognise_instruction(["switch_on_structure_a2"            | Es], switch_on_structure_a2(Es)).
wam_recognise_instruction(["switch_on_term"                    | Ts], switch_on_term(Ts)).
wam_recognise_instruction(["switch_on_term_a2"                 | Ts], switch_on_term_a2(Ts)).
