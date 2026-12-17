:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% pattern_stache.pl - structural template dispatcher (dialect version 1)
%
% Implements the pattern_stache dialect specified in
% docs/design/SPEC_pattern_stache.md: {{match}}/{{case}} dispatch where
% case values are Prolog TERMS matched by unification against ground
% dict values, and case bodies may reference variables bound by the
% match.  Graduated from the prototype in
% prototypes/mu_cosine/pattern_stache/ after serving two consumers with
% the matching machinery unchanged (reports alongside the prototype).
%
% ADDITIVE BY CONSTRUCTION.  This module is a separate engine for a
% separate file extension (.stache).  It does not import, modify, or
% share a code path with template_system.pl, whose string semantics 67
% targets depend on; the block scanner below is a copy, not an import.
% No .mustache file can reach this parser (the loader refuses the
% extension), and no configuration option exists that could route one
% here — the decision is in the artifact (PROJECT_PHILOSOPHY §4).
%
% FAIL CLOSED.  A .stache file without the dialect header is an error;
% an unknown dialect version is an error; a case value that does not
% read as a term is an error; a nonground dispatch value is an error;
% a non-linear pattern is an error; an unreachable case is an error at
% load.  Order-dependent overlap (unifiable, neither subsumes) is
% never silent: it warns, and first-match-wins applies.
%
% Contract summary (normative text is the SPEC):
%   - loader: .stache extension + {{! dialect(pattern_stache, 1) }} as
%     the FIRST non-empty line; load-time case checks;
%   - patterns: first-order, LINEAR, guard-free terms read with the
%     standard operator table pinned to this module;
%   - dispatch: first case unifying with the ground dict value commits;
%     body failure or error never reconsiders the selection;
%   - bindings: prepended to the dict as a child scope for the case
%     body only; they shadow outer keys lexically and silently;
%   - interpolation: {{Key}} renders ~w (display), {{q:Key}} renders
%     ~q (re-readable); unknown keys are left verbatim.

:- module(pattern_stache, [
    load_stache_file/2,        % +Path, -Template
    render_stache/3,           % +Template, +Dict, -Result
    render_stache_file/3,      % +Path, +Dict, -Result
    check_stache_template/1,   % +Template (case syntax, linearity, overlap)
    read_case_pattern/3        % +CaseText, -Pattern, -VarNames
]).

:- use_module(library(lists)).
:- use_module(library(apply)).

%% ============================================
%% LOADER
%% ============================================
%
% The dialect has its own load step rather than a try_source/4
% strategy: source strategies answer "where does the text come from"
% (file/cache/generated), the dialect answers "how is it parsed", and
% cached or generated templates have no extension.  The loaded
% template is a tagged term, stache(Version, Body), so render paths
% branch on the tag, never on configuration.

%% load_stache_file(+Path, -Template)
%  Load a .stache file, enforcing the extension, the dialect header,
%  and the load-time case checks.  Template is stache(Version, Body)
%  with the header line removed from Body.
load_stache_file(Path, stache(Version, Body)) :-
    (   file_name_extension(_, stache, Path)
    ->  true
    ;   throw(error(pattern_stache(not_a_stache_file(Path)), _))
    ),
    read_file_to_string(Path, Text, []),
    strip_dialect_header(Path, Text, Version, Body),
    check_stache_template(stache(Version, Body)),
    remember_compiled(Body).

%% ============================================
%% PARSE ONCE
%% ============================================
%
% A template's text never depends on the dict, so everything the
% renderer needs to know about it is found at load: where the
% {{match}} blocks are, each case as an already-read pattern with its
% body, and where the placeholders sit.  load_stache_file/2 stores that
% tree; render_stache/3 then only looks the dispatch value up, unifies
% it with the patterns in order, and fills placeholders.
%
% The loaded template stays stache(Version, Body) with Body a string:
% callers and tests read that term.  The parsed tree is kept beside it,
% keyed by the body text itself (a hash to find it, the text to confirm
% it), so the same text always has the same tree and a changed file is
% simply a different key.  It is a cache of a pure function of the text,
% not configuration: no option reaches it and it cannot change output.
%
% Only loaded templates are stored.  A template given directly as a
% string or as stache(V, "...") has not been through the load-time
% checks, and is rendered by the scanning renderer below exactly as
% before, one block at a time, so a malformed case in a branch that is
% never taken still goes unnoticed, as it always did.
%
% The tree:
%   leaf(Segments)
%   block(BeforeSegments, Key, Cases, DefaultTree, AfterTree)
%     Cases = [case(Pattern, VarNames, BodyTree), ...] in file order
%   Segments = [lit(String) | hole(Tag, Marker), ...]
%     Tag is the text inside {{...}}; Marker the whole {{...}}, which is
%     what an unknown key renders as.

:- dynamic compiled_stache/3.       % compiled_stache(Hash, Body, Tree)

remember_compiled(Body) :-
    term_hash(Body, Hash),
    (   compiled_stache(Hash, Body0, _), Body0 == Body
    ->  true
    ;   compile_text(Body, Tree),
        assertz(compiled_stache(Hash, Body, Tree))
    ).

compiled_tree(Body, Tree) :-
    string(Body),
    term_hash(Body, Hash),
    compiled_stache(Hash, Body0, Tree),
    Body0 == Body,
    !.

%% compile_text(+Text, -Tree)
%  The same parse the scanning renderer performs (find_match_block/5,
%  parse_match_cases/3), done once and for every branch.
compile_text(Text, Tree) :-
    (   find_match_block(Text, Key, Before, MatchBody, After)
    ->  parse_match_cases(MatchBody, Cases0, Default),
        placeholder_segments(Before, BeforeSegs),
        maplist([case(P, Vs, B), case(P, Vs, T)]>>compile_text(B, T), Cases0, Cases),
        compile_text(Default, DefaultTree),
        compile_text(After, AfterTree),
        Tree = block(BeforeSegs, Key, Cases, DefaultTree, AfterTree)
    ;   placeholder_segments(Text, Segs),
        Tree = leaf(Segs)
    ).

%% strip_dialect_header(+Path, +Text, -Version, -Body)
%  The header must be the FIRST non-empty line — fixed position, not
%  scanned for, so a {{! dialect(...) }} inside a case body can never
%  be taken for a header.  An unknown version is an error, never a
%  best-effort parse with the newest available reader.
strip_dialect_header(Path, Text, Version, Body) :-
    split_string(Text, "\n", "", Lines),
    (   append(Blank, [HeaderLine|Rest], Lines),
        \+ ( member(B, Blank), \+ blank_line(B) ),
        \+ blank_line(HeaderLine)
    ->  (   parse_dialect_header(HeaderLine, Version)
        ->  (   Version == 1
            ->  atomic_list_concat(Rest, '\n', BodyAtom),
                atom_string(BodyAtom, Body)
            ;   throw(error(pattern_stache(unsupported_dialect_version(Path, Version)), _))
            )
        ;   throw(error(pattern_stache(missing_dialect_header(Path)), _))
        )
    ;   throw(error(pattern_stache(missing_dialect_header(Path)), _))
    ).

blank_line(Line) :- split_string(Line, "", " \t\r", [""]).

%% parse_dialect_header(+Line, -Version)
%  Header shape: {{! dialect(pattern_stache, V) }}.  The pragma value
%  is a Prolog term read directly — no bespoke parser, and it extends
%  by adding arguments rather than by re-parsing.
parse_dialect_header(Line, Version) :-
    split_string(Line, "", " \t\r", [Trimmed]),
    string_concat("{{!", T1, Trimmed),
    string_concat(Pragma, "}}", T1),
    catch(term_string(PragmaTerm, Pragma), _, fail),
    PragmaTerm = dialect(pattern_stache, Version).

%% ============================================
%% LOAD-TIME CHECKS
%% ============================================

%% check_stache_template(+Template)
%  Walk every {{match}} block (including nested ones) and check that
%  each case value reads as a term, is linear, and that no case is
%  unreachable.  Runs at LOAD, before any dict exists: a broken
%  template fails when it is loaded, not when the offending case is
%  first needed.
check_stache_template(stache(_, Body)) :-
    check_stache_structure(Body),
    check_blocks_in(Body).

% Validate the structural tags independently of the rendering scanner: the
% latter deliberately fails when it cannot find a complete block.
check_stache_structure(Text) :-
    scan_stache_tags(Text, []).

scan_stache_tags(Text, Stack) :-
    (   sub_string(Text, Open, 2, _, "{{")
    ->  Start is Open + 2,
        sub_string(Text, Start, _, 0, Tail),
        (   sub_string(Tail, End, 2, _, "}}")
        ->  sub_string(Tail, 0, End, _, Tag),
            tag_structure(Tag, Stack, NextStack),
            After is End + 2,
            sub_string(Tail, After, _, 0, Rest),
            scan_stache_tags(Rest, NextStack)
        ;   ( structural_tag_start(Tail)
            -> structure_error(unterminated_tag(Tail))
            ;  finish_stache_stack(Stack)
            )
        )
    ;   finish_stache_stack(Stack)
    ).

structural_tag_start(Tag) :-
    split_string(Tag, " \t\r\n", " \t\r\n", [Name|_]),
    memberchk(Name, ["match", "case", "default", "/match"]).

tag_structure(Tag, Stack, Next) :-
    split_string(Tag, " \t\r\n", " \t\r\n", Words),
    (   Words = ["match", Key], Key \= "",
        string_concat("match ", Key, Tag)
    ->  Next = [match(false)|Stack]
    ;   Words = ["case"|_]
    ->  (   Stack = [match(false)|_], sub_string(Tag, 0, 5, _, "case ")
        ->  Next = Stack
        ;   structure_error(misplaced_case(Tag))
        )
    ;   Tag = "default"
    ->  (   Stack = [match(false)|Rest]
        ->  Next = [match(true)|Rest]
        ;   structure_error(misplaced_default)
        )
    ;   Tag = "/match"
    ->  (   Stack = [_|Rest]
        ->  Next = Rest
        ;   structure_error(unexpected_match_close)
        )
    ;   structural_tag_start(Tag)
    ->  structure_error(malformed_tag(Tag))
    ;   Next = Stack
    ).

finish_stache_stack([]).
finish_stache_stack([_|_]) :- structure_error(unclosed_match).

structure_error(Reason) :-
    throw(error(pattern_stache(malformed_structure(Reason)), _)).

check_blocks_in(Text) :-
    (   find_match_block(Text, _Key, _Before, MatchBody, After)
    ->  parse_match_cases(MatchBody, Cases, Default),
        check_case_list(Cases),
        forall(member(case(_, _, CaseBody), Cases), check_blocks_in(CaseBody)),
        check_blocks_in(Default),
        check_blocks_in(After)
    ;   true
    ).

%% check_case_list(+Cases)
%  The overlap trichotomy, decided by subsumes_term/2:
%    earlier subsumes later  -> later can never fire  -> ERROR
%    later subsumes earlier  -> specific-before-general refinement -> silent
%    unify, neither subsumes -> genuinely order-dependent -> WARNING
%  The refinement row is load-bearing in a witnessed consumer; a flat
%  overlap ban would reject real templates.
check_case_list(Cases) :-
    forall(
        ( nth1(I, Cases, case(PI, _, _)),
          nth1(J, Cases, case(PJ, _, _)),
          I < J
        ),
        check_case_pair(I, PI, J, PJ)
    ).

check_case_pair(I, PI, J, PJ) :-
    copy_term(PI, A),
    copy_term(PJ, B),
    (   subsumes_term(A, B)
    ->  throw(error(pattern_stache(unreachable_case(case_index(J), subsumed_by(case_index(I)), pattern(PJ))), _))
    ;   subsumes_term(B, A)
    ->  true
    ;   unifiable(A, B, _)
    ->  print_message(warning, pattern_stache(order_dependent_overlap(I, PI, J, PJ)))
    ;   true
    ).

%% ============================================
%% CASE PATTERN READING
%% ============================================

%% read_case_pattern(+CaseText, -Pattern, -VarNames)
%  Read the text of a {{case ...}} tag as a Prolog term.
%    - variable_names(VarNames) recovers Name=Var pairs — the channel
%      from the pattern into the body's scope.  `_` yields no pair, so
%      it is a true wildcard that binds nothing.
%    - module(pattern_stache) pins the operator table to this module:
%      the standard table, unaffected by op/3 declarations made
%      elsewhere in the process.
%    - a syntax error is wrapped so the message names the case text.
%    - linearity is enforced here: a variable occurring twice in one
%      pattern is a load error, because non-linear patterns are
%      outside the v1 contract (SPEC, deliberate exclusions).
read_case_pattern(CaseText, Pattern, VarNames) :-
    catch(
        read_term_from_atom(CaseText, Pattern,
                            [variable_names(VarNames), module(pattern_stache)]),
        error(syntax_error(Why), _),
        throw(error(pattern_stache(bad_case_pattern(CaseText, syntax_error(Why))), _))
    ),
    (   pattern_is_linear(Pattern)
    ->  true
    ;   throw(error(pattern_stache(nonlinear_pattern(CaseText)), _))
    ).

%% pattern_is_linear(+Pattern)
%  True when no variable occurs more than once.  Each occurrence of
%  `_` is a distinct variable, so wildcards never trip this.
pattern_is_linear(Pattern) :-
    variable_occurrences(Pattern, Occurrences),
    \+ ( append(_, [V|Rest], Occurrences),
         member(W, Rest),
         V == W
       ).

variable_occurrences(Term, [Term]) :-
    var(Term),
    !.
variable_occurrences(Term, Occurrences) :-
    compound(Term),
    !,
    Term =.. [_|Args],
    maplist(variable_occurrences, Args, Nested),
    append(Nested, Occurrences).
variable_occurrences(_, []).

%% ============================================
%% RENDERING
%% ============================================

%% render_stache_file(+Path, +Dict, -Result)
render_stache_file(Path, Dict, Result) :-
    load_stache_file(Path, Template),
    render_stache(Template, Dict, Result).

%% render_stache(+Template, +Dict, -Result)
%  Template is stache(Version, Body) from load_stache_file/2, or a
%  plain string/atom (accepted for direct calls and tests; the header
%  requirement is the loader's job, not the renderer's).
render_stache(stache(_, Body), Dict, Result) :-
    !,
    (   compiled_tree(Body, Tree)             % loaded: parsed once, at load
    ->  render_tree(Tree, Dict, Result)
    ;   render_body(Body, Dict, Result)       % given directly: scanned now
    ).
render_stache(Text, Dict, Result) :-
    atom_string(Text, S),
    render_body(S, Dict, Result).

render_body(Text, Dict, Result) :-
    expand_match_blocks(Text, Dict, Result).

%% expand_match_blocks(+Template, +Dict, -Result)
%  Render each source segment once in its own scope. Substituting the
%  concatenated result again would reinterpret placeholder-shaped data
%  inserted by a selected case (for example an atom named {{K}}).
expand_match_blocks(Template, Dict, Result) :-
    (   find_match_block(Template, Key, Before, MatchBody, After)
    ->  parse_match_cases(MatchBody, Cases, Default),
        resolve_match_term(Key, Dict, Cases, Default, Body, ChildDict),
        substitute_placeholders(Before, Dict, BeforeDone),
        expand_match_blocks(Body, ChildDict, BodyDone),
        expand_match_blocks(After, Dict, AfterDone),
        string_concat(BeforeDone, BodyDone, P1),
        string_concat(P1, AfterDone, Result)
    ;   substitute_placeholders(Template, Dict, Result)
    ).

%% render_tree(+Tree, +Dict, -Result)
%  expand_match_blocks/3 over a parsed tree: the same order of work
%  (select the case, then the text before the block, the selected
%  body in its child scope, the text after), with no scanning.
render_tree(leaf(Segs), Dict, Result) :-
    fill_segments(Segs, Dict, Result).
render_tree(block(BeforeSegs, Key, Cases, Default, After), Dict, Result) :-
    resolve_match_term(Key, Dict, Cases, Default, Body, ChildDict),
    fill_segments(BeforeSegs, Dict, BeforeDone),
    render_tree(Body, ChildDict, BodyDone),
    render_tree(After, Dict, AfterDone),
    string_concat(BeforeDone, BodyDone, P1),
    string_concat(P1, AfterDone, Result).

%% resolve_match_term(+Key, +Dict, +Cases, +Default, -Body, -ChildDict)
%
%  Binding propagation: on a successful match the pattern's
%  variable_names pairs are PREPENDED to the incoming dict.  Lookup
%  everywhere in this module is member/2, so a prepended binding
%  shadows an outer key of the same name for the body's scope and only
%  there — the caller's Dict is untouched.
%
%  Determinism: the condition of the if-then-else contains ONLY the
%  dict lookup and the unification test.  member/2 enumerates cases,
%  but `->` prunes those choice points the moment one pattern unifies.
%  Body expansion happens after the commit, so nothing that goes wrong
%  inside the body — a nested block rendering empty, or an exception —
%  can reconsider the case selection.
%
%  Dict contract: the dict value must be GROUND.  A nonground value
%  could be bound BY the pattern — dispatch deciding the data instead
%  of the data deciding the dispatch.  Callers that carry residual
%  (nonground) goals route them away from dispatch upstream; this
%  check is the engine's backstop, not the mode system.
resolve_match_term(Key, Dict, Cases, Default, Body, ChildDict) :-
    (   member(Key=Value, Dict)
    ->  (   ground(Value)
        ->  true
        ;   throw(error(pattern_stache(nonground_dispatch(Key, Value)), _))
        ),
        (   member(case(Pattern0, VarNames0, CaseBody), Cases),
            copy_term(Pattern0-VarNames0, Pattern-VarNames),
            Pattern = Value                       % unify; -> commits below
        ->  Body = CaseBody,
            append(VarNames, Dict, ChildDict)     % bindings shadow outer keys
        ;   Body = Default,
            ChildDict = Dict
        )
    ;   % key absent from dict: default, no bindings
        Body = Default,
        ChildDict = Dict
    ).

%% substitute_placeholders(+Text, +Dict, -Result)
%  Scan only the source template. Inserted values must remain literal even
%  when they contain a placeholder for another key in the dict.
substitute_placeholders(Text, Dict, Result) :-
    placeholder_segments(Text, Segs),
    fill_segments(Segs, Dict, Result).

%% fill_segments(+Segments, +Dict, -Result)
%  Deterministic: the segment is the first argument of fill_segment/3,
%  so first-argument indexing picks the one clause that applies (with
%  the dict first, both clauses matched every call and each render left
%  a choicepoint behind).
fill_segments(Segs, Dict, Result) :-
    fill_segment_list(Segs, Dict, Parts),
    atomics_to_string(Parts, Result).

fill_segment_list([], _, []).
fill_segment_list([Seg|Segs], Dict, [Part|Parts]) :-
    fill_segment(Seg, Dict, Part),
    fill_segment_list(Segs, Dict, Parts).

fill_segment(lit(S), _, S).
fill_segment(hole(Tag, Marker), Dict, S) :-
    (   placeholder_value(Tag, Dict, Value)
    ->  S = Value
    ;   S = Marker                            % unknown key: left verbatim
    ).

%% placeholder_segments(+Text, -Segments)
%  Where the placeholders of a source text are.  A "{{" that opens
%  before an earlier one has closed makes the earlier one literal text.
placeholder_segments(Text, Segs) :-
    (   sub_string(Text, Open, 2, _, "{{"),
        TagStart is Open + 2,
        sub_string(Text, Close, 2, _, "}}"),
        Close >= TagStart
    ->  (   sub_string(Text, InnerOpen, 2, _, "{{"),
            InnerOpen > Open,
            InnerOpen < Close
        ->  sub_string(Text, 0, InnerOpen, _, Prefix),
            sub_string(Text, InnerOpen, _, 0, Remainder),
            placeholder_segments(Remainder, Tail),
            Segs = [lit(Prefix)|Tail]
        ;   TagLen is Close - TagStart,
            sub_string(Text, 0, Open, _, Before),
            sub_string(Text, TagStart, TagLen, _, Tag),
            SuffixStart is Close + 2,
            sub_string(Text, SuffixStart, _, 0, Suffix),
            MarkerLen is SuffixStart - Open,
            sub_string(Text, Open, MarkerLen, _, Marker),
            placeholder_segments(Suffix, Tail),
            Segs = [lit(Before), hole(Tag, Marker)|Tail]
        )
    ;   Segs = [lit(Text)]
    ).

placeholder_value(Tag, Dict, Replacement) :-
    (   sub_string(Tag, 0, 2, _, "q:")
    ->  sub_string(Tag, 2, _, 0, KeyText),
        Format = '~q'
    ;   KeyText = Tag,
        Format = '~w'
    ),
    member(Key=Value, Dict),
    format(string(KeyText), '~w', [Key]),
    !,
    format(string(Replacement), Format, [Value]).

%% ============================================
%% BLOCK SCANNING
%% ============================================
%
% Copied from template_system.pl's balanced depth-counting scanner so
% this engine shares no code path with the string dialect.  The one
% behavioural change is in tag parsing: a {{case ...}} value is kept
% as TEXT here and read as a term by parse_match_cases/3 below.
% Depth-awareness note: nested {{match}} blocks are scanned correctly
% and current behaviour is characterized by tests, but nesting is
% outside the v1 contract (SPEC, deliberate exclusions).

find_match_block(Str, Key, Before, Body, After) :-
    sub_string(Str, OpenIdx, 8, _, "{{match "),
    AfterOpen is OpenIdx + 8,
    sub_string(Str, AfterOpen, _, 0, Tail),
    sub_string(Tail, EndRel, 2, _, "}}"),
    sub_string(Tail, 0, EndRel, _, KeyStr),
    KeyStr \= "",
    atom_string(Key, KeyStr),
    BodyStart is AfterOpen + EndRel + 2,
    sub_string(Str, BodyStart, _, 0, BodyAndAfter),
    find_balanced_match_close(BodyAndAfter, 1, 0, CloseRel),
    sub_string(BodyAndAfter, 0, CloseRel, _, Body),
    CloseEnd is CloseRel + 10,
    sub_string(BodyAndAfter, CloseEnd, _, 0, After),
    sub_string(Str, 0, OpenIdx, _, Before).

find_balanced_match_close(Str, Depth, Pos, ClosePos) :-
    sub_string(Str, Pos, _, 0, Rest),
    (   Depth =:= 0
    ->  ClosePos = Pos
    ;   Rest \= "",
        next_match_event(Rest, EventType, EventOffset, EventLen),
        AbsOffset is Pos + EventOffset,
        NextPos is AbsOffset + EventLen,
        (   EventType = open
        ->  Depth1 is Depth + 1,
            find_balanced_match_close(Str, Depth1, NextPos, ClosePos)
        ;   EventType = close,
            Depth1 is Depth - 1,
            (   Depth1 =:= 0
            ->  ClosePos = AbsOffset
            ;   find_balanced_match_close(Str, Depth1, NextPos, ClosePos)
            )
        )
    ).

next_match_event(Str, Type, Offset, Len) :-
    (   sub_string(Str, OpenIdx, 8, _, "{{match ") -> true ; OpenIdx = 999999999 ),
    (   sub_string(Str, CloseIdx, 10, _, "{{/match}}") -> true ; CloseIdx = 999999999 ),
    OpenIdx + CloseIdx < 1999999998,
    (   OpenIdx < CloseIdx
    ->  Type = open, Offset = OpenIdx, Len = 8
    ;   Type = close, Offset = CloseIdx, Len = 10
    ).

%% parse_match_cases(+Body, -Cases, -Default)
%  Cases is a list of case(Pattern, VarNames, CaseBody); Default is a
%  string ("" when no {{default}} is present — a non-matching match
%  block with no default renders as empty).
parse_match_cases(Body, Cases, Default) :-
    split_match_segments(Body, Segments),
    extract_cases(Segments, Cases, Default).

split_match_segments(Body, Segments) :-
    split_match_segments_(Body, [], Segments).

split_match_segments_("", Acc, Segments) :-
    reverse(Acc, Segments).
split_match_segments_(Body, Acc, Segments) :-
    Body \= "",
    (   find_next_case_marker(Body, Type, Value, Before, After)
    ->  (   Before \= "", Acc = []
        ->  % Leading text before first case — discard (whitespace/comments)
            split_match_segments_(After, [segment(Type, Value, "")|Acc], Segments)
        ;   Before \= "", Acc = [segment(PrevType, PrevVal, _)|RestAcc]
        ->  split_match_segments_(After, [segment(Type, Value, "")|[segment(PrevType, PrevVal, Before)|RestAcc]], Segments)
        ;   split_match_segments_(After, [segment(Type, Value, "")|Acc], Segments)
        )
    ;   (   Acc = [segment(PrevType, PrevVal, _)|RestAcc]
        ->  reverse([segment(PrevType, PrevVal, Body)|RestAcc], Segments)
        ;   Segments = []
        )
    ).

find_next_case_marker(Str, Type, Value, Before, After) :-
    find_next_case_marker_(Str, 0, 0, Type, Value, MarkerIdx, AfterIdx),
    sub_string(Str, 0, MarkerIdx, _, Before),
    sub_string(Str, AfterIdx, _, 0, After).

find_next_case_marker_(Str, Pos, Depth, Type, Value, MarkerIdx, AfterIdx) :-
    sub_string(Str, Pos, _, 0, Rest),
    Rest \= "",
    find_earliest_tag(Rest, TagType, TagOffset, TagVal, TagAfterRel),
    AbsIdx is Pos + TagOffset,
    AbsAfter is Pos + TagAfterRel,
    (   TagType = match_open
    ->  Depth1 is Depth + 1,
        find_next_case_marker_(Str, AbsAfter, Depth1, Type, Value, MarkerIdx, AfterIdx)
    ;   TagType = match_close
    ->  Depth1 is Depth - 1,
        (   Depth1 >= 0
        ->  find_next_case_marker_(Str, AbsAfter, Depth1, Type, Value, MarkerIdx, AfterIdx)
        ;   fail
        )
    ;   (TagType = case_tag ; TagType = default_tag),
        (   Depth =:= 0
        ->  (TagType = case_tag -> Type = case_seg ; Type = default_seg),
            Value = TagVal, MarkerIdx = AbsIdx, AfterIdx = AbsAfter
        ;   find_next_case_marker_(Str, AbsAfter, Depth, Type, Value, MarkerIdx, AfterIdx)
        )
    ).

%  The earliest tag is the earliest of the first tag of each kind.
%  (Collecting every remaining tag and sorting them, as this did, made
%  one block cost the square of its case count to split.)  Each
%  tag_candidate/5 clause enumerates its kind in text order and, for a
%  given start, the nearest "}}" first, so its first solution is the one
%  a sort of all solutions would put first; two kinds cannot start at
%  the same place.
find_earliest_tag(Str, TagType, Offset, Value, AfterOffset) :-
    findall(Idx-Type-Val-After,
            ( member(Type, [match_open, match_close, case_tag, default_tag]),
              once(tag_candidate(Str, Idx, Type, Val, After)) ),
            Candidates),
    Candidates \= [],
    sort(Candidates, [Offset-TagType-Value-AfterOffset|_]).

tag_candidate(Str, Idx, match_open, '', After) :-
    sub_string(Str, Idx, 8, _, "{{match "),
    Start is Idx + 8,
    sub_string(Str, Start, _, 0, Tail),
    sub_string(Tail, EndRel, 2, _, "}}"),
    After is Start + EndRel + 2.
tag_candidate(Str, Idx, match_close, '', After) :-
    sub_string(Str, Idx, 10, _, "{{/match}}"),
    After is Idx + 10.
tag_candidate(Str, Idx, case_tag, Val, After) :-
    sub_string(Str, Idx, 7, _, "{{case "),
    Start is Idx + 7,
    sub_string(Str, Start, _, 0, Tail),
    sub_string(Tail, EndRel, 2, _, "}}"),
    sub_string(Tail, 0, EndRel, _, ValStr),
    atom_string(Val, ValStr),          % kept as TEXT; term read happens later
    After is Start + EndRel + 2.
tag_candidate(Str, Idx, default_tag, '', After) :-
    sub_string(Str, Idx, 11, _, "{{default}}"),
    After is Idx + 11.

%% extract_cases(+Segments, -Cases, -Default)
%  This is where the dialect diverges from the string parser: each
%  case value is read as a term (and checked for linearity), here.
extract_cases([], [], "").
extract_cases(Segments, Cases, Default) :-
    Segments \= [],
    include(is_case_seg, Segments, CaseSegs),
    maplist(seg_to_case, CaseSegs, Cases),
    (   member(segment(default_seg, _, DefBody), Segments)
    ->  Default = DefBody
    ;   Default = ""
    ).

is_case_seg(segment(case_seg, _, _)).

seg_to_case(segment(case_seg, CaseText, Body), case(Pattern, VarNames, Body)) :-
    read_case_pattern(CaseText, Pattern, VarNames).

%% ============================================
%% MESSAGES
%% ============================================

:- multifile prolog:message//1.

prolog:message(pattern_stache(order_dependent_overlap(I, PI, J, PJ))) -->
    [ 'pattern_stache: order-dependent overlap between case ~w (~q) and case ~w (~q); first match wins'-[I, PI, J, PJ] ].
