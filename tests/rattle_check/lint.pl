:- encoding(utf8).
% Rattle-subset lint (check 5) and std allowlist (check 6) over emitted text.
% Usage: lint_rattle_source(+Text, -Problems)  (Problems = [] when clean)
:- module(rattle_lint, [lint_rattle_source/2, allowlist_problems/2]).
:- use_module(library(readutil)).
:- use_module(library(lists)).

forbidden("extern crate").
forbidden("static mut").
forbidden("union ").
forbidden("asm!").
forbidden("core::arch").
forbidden("include_bytes!").
forbidden("repr(C)").
forbidden("proc_macro").

glob_import("std::vec::*").
glob_import("std::io::*").
glob_import("std::fs::*").
glob_import("alloc::vec::*").
glob_import("core::slice::*").

lint_rattle_source(Text0, Problems) :-
    text_to_string(Text0, Text),
    findall(forbidden(S), (forbidden(S), sub_string(Text, _, _, _, S)), P1),
    findall(glob_import(S), (glob_import(S), sub_string(Text, _, _, _, S)), P2),
    findall(crate_use(C), non_std_use(Text, C), P3),
    macro_problems(Text, P4),
    confinement_problems(Text, P5),
    append([P1, P2, P3, P4, P5], Problems).

% `use X::...` or `use X;` where X is not std/core/alloc/crate/self/super
non_std_use(Text, Crate) :-
    split_string(Text, "\n", " \t", Lines),
    member(L, Lines),
    string_concat("use ", Rest, L),
    split_string(Rest, ":;{ ", "", [Crate|_]),
    Crate \== "",
    \+ memberchk(Crate, ["std","core","alloc","crate","self","super"]).

%% allowlist_problems(+Text, -Unknown): method calls `.name(` absent from the allowlist
allowlist_problems(Text0, Unknown) :-
    text_to_string(Text0, Text),
    source_dir(Dir),
    atom_concat(Dir, '/std_allowlist.txt', F),
    read_file_to_string(F, A, []),
    split_string(A, "\n", " \r", Ls),
    exclude(is_comment, Ls, Names),
    findall(M, called_method(Text, M), Ms0), sort(Ms0, Ms),
    exclude([M]>>memberchk(M, Names), Ms, Unknown).

is_comment(L) :- ( L == "" ; sub_string(L, 0, 1, _, "#") ).

%% macro_problems(+Text, -Problems): name!( / name![ / name!{ whose name is
%% missing from rattle_macros.txt, or is marked helper.
macro_problems(Text, Problems) :-
    load_macros(Allowed, Helpers),
    findall(M, called_macro(Text, M), Ms0), sort(Ms0, Ms),
    findall(P, (member(M, Ms), macro_problem(M, Allowed, Helpers, P)), Problems).

macro_problem(M, _Allowed, Helpers, helper_macro(M)) :-
    memberchk(M, Helpers), !.
macro_problem(M, Allowed, _Helpers, unknown_macro(M)) :-
    \+ memberchk(M, Allowed).

load_macros(Allowed, Helpers) :-
    source_dir(Dir),
    atom_concat(Dir, '/rattle_macros.txt', F),
    read_file_to_string(F, A, []),
    split_string(A, "\n", " \r", Ls),
    exclude(is_comment, Ls, Lines),
    findall(N, (member(L, Lines), macro_line(L, N, public)), Allowed),
    findall(N, (member(L, Lines), macro_line(L, N, helper)), Helpers).

macro_line(L, Name, Kind) :-
    split_string(L, " ", " ", Parts),
    Parts = [Name|_],
    Name \== "",
    (   memberchk("helper", Parts) -> Kind = helper ; Kind = public ).

called_macro(Text, M) :-
    string_codes(Text, Codes),
    phrase(scan_macros(Ms), Codes),
    member(M, Ms).

% Collect names in name!(, name![ or name!{; skip comments and strings.
scan_macros(Ms) --> skip_comment_or_string, !, scan_macros(Ms).
scan_macros(Ms) --> ident_start(C), ident(Cs), ws, "!", ws, macro_delim, !,
    { string_codes(M, [C|Cs]), Ms = [M|T] }, scan_macros(T).
scan_macros(Ms) --> [_], !, scan_macros(Ms).
scan_macros([]) --> [].

ident_start(C) --> [C], { code_type(C, csym), \+ code_type(C, digit) }.
macro_delim --> ("(" ; "[" ; "{").

skip_comment_or_string --> "//", skip_line.
skip_comment_or_string --> "/*", skip_block.
skip_comment_or_string --> "\"", skip_string.

skip_line --> "\n", !.
skip_line --> [_], !, skip_line.
skip_line --> [].

skip_block --> "*/", !.
skip_block --> [_], !, skip_block.
skip_block --> [].

skip_string --> "\\", [_], !, skip_string.
skip_string --> "\"", !.
skip_string --> [_], !, skip_string.
skip_string --> [].

called_method(Text, M) :-
    string_codes(Text, Codes),
    phrase(scan(Ms), Codes),
    member(M, Ms).

% scan: collect names in `.name(` (spaces allowed before the paren); deterministic
scan(Ms) --> [0'.], ident(Cs), ws, "(", { Cs = [C|_], \+ code_type(C, digit) }, !,
    { string_codes(N, Cs), Ms = [N|T] }, scan(T).
scan(Ms) --> [_], !, scan(Ms).
scan([]) --> [].
ident([C|T]) --> [C], { code_type(C, csym) }, !, ident(T).
ident([]) --> [].
ws --> [C], { code_type(C, space) }, !, ws.
ws --> [].

%% confinement_problems(+Text, -Problems): .rt rules for printing macros.
%% A fn whose body calls print!/println!/eprint!/eprintln!/dbg! needs
%% #[unconfined]. An #[unconfined] fn may not have ensures or #[total].
%% Rust-dialect text (.rs / "Rust dialect") is left alone: those crates
%% default to unconfined, and the generator's dialect main prints.
confinement_problems(Text, []) :-
    rust_dialect_text(Text), !.
confinement_problems(Text, Problems) :-
    string_codes(Text, Codes),
    scan_fns(Codes, Fns),
    findall(P, (member(Fn, Fns), confinement_problem(Fn, P)), Problems).

rust_dialect_text(Text) :-
    (   sub_string(Text, _, _, _, "Rust dialect")
    ;   sub_string(Text, _, _, _, "dialect(Rust)")
    ), !.

confinement_problem(fn(Name, Attrs, _Header, Body), print_without_unconfined(Name)) :-
    body_prints(Body),
    \+ memberchk(unconfined, Attrs).
confinement_problem(fn(Name, Attrs, Header, _Body), unconfined_ensures(Name)) :-
    memberchk(unconfined, Attrs),
    sub_string(Header, _, _, _, "ensures").
confinement_problem(fn(Name, Attrs, _Header, _Body), unconfined_total(Name)) :-
    memberchk(unconfined, Attrs),
    memberchk(total, Attrs).

body_prints(Body) :-
    called_macro(Body, M),
    memberchk(M, ["print", "println", "eprint", "eprintln", "dbg"]),
    !.

% Collect fn(Name, Attrs, Header, Body) by scanning for the `fn` keyword.
scan_fns(Codes, Fns) :-
    length(Codes, Len),
    scan_fns_(Codes, Len, 0, [], Rev),
    reverse(Rev, Fns).

scan_fns_(Codes, Len, I, Acc, Fns) :-
    (   next_fn(Codes, Len, I, FnStart)
    ->  attrs_before(Codes, FnStart, Attrs),
        fn_name_after(Codes, Len, FnStart, Name, AfterName),
        header_and_body(Codes, Len, AfterName, Header, Body, AfterBody),
        scan_fns_(Codes, Len, AfterBody, [fn(Name, Attrs, Header, Body)|Acc], Fns)
    ;   Fns = Acc
    ).

next_fn(Codes, Len, I, FnStart) :-
    I < Len,
    (   skip_noncode_at(Codes, Len, I, I1)
    ->  next_fn(Codes, Len, I1, FnStart)
    ;   word_at(Codes, Len, I, "fn"),
        FnStart = I
    ;   I2 is I + 1,
        next_fn(Codes, Len, I2, FnStart)
    ).

word_at(Codes, Len, I, Word) :-
    string_codes(Word, WC),
    length(WC, N),
    End is I + N,
    End =< Len,
    match_codes(Codes, I, WC),
    (   I =:= 0 -> true ; I0 is I - 1, nth0(I0, Codes, Prev), \+ code_type(Prev, csym) ),
    (   End =:= Len -> true ; nth0(End, Codes, Next), \+ code_type(Next, csym) ).

match_codes(_, _, []).
match_codes(Codes, I, [C|T]) :-
    nth0(I, Codes, C),
    I1 is I + 1,
    match_codes(Codes, I1, T).

fn_name_after(Codes, Len, FnStart, Name, AfterName) :-
    I0 is FnStart + 2,
    skip_ws(Codes, Len, I0, I1),
    read_ident(Codes, Len, I1, Name, AfterName).

read_ident(Codes, Len, I, Name, After) :-
    nth0(I, Codes, C),
    code_type(C, csym),
    \+ code_type(C, digit),
    read_ident_(Codes, Len, I, Cs),
    string_codes(Name, Cs),
    length(Cs, N),
    After is I + N.

read_ident_(Codes, Len, I, [C|T]) :-
    I < Len,
    nth0(I, Codes, C),
    code_type(C, csym),
    !,
    I1 is I + 1,
    read_ident_(Codes, Len, I1, T).
read_ident_(_, _, _, []).

skip_ws(Codes, Len, I, J) :-
    (   I < Len, nth0(I, Codes, C), code_type(C, space)
    ->  I1 is I + 1, skip_ws(Codes, Len, I1, J)
    ;   J = I
    ).

% Walk from after the fn name to the body '{', skipping contract clauses.
header_and_body(Codes, Len, Start, Header, Body, AfterBody) :-
    find_body_brace(Codes, Len, Start, Brace),
    slice_codes(Codes, Start, Brace, HeaderCodes),
    string_codes(Header, HeaderCodes),
    Brace1 is Brace + 1,
    skip_balanced_from(Codes, Len, Brace1, 0, AfterBody),
    slice_codes(Codes, Brace, AfterBody, BodyCodes),
    string_codes(Body, BodyCodes).

find_body_brace(Codes, Len, I, Brace) :-
    I < Len,
    (   skip_noncode_at(Codes, Len, I, I1)
    ->  find_body_brace(Codes, Len, I1, Brace)
    ;   nth0(I, Codes, 0'{)
    ->  Brace = I
    ;   read_ident(Codes, Len, I, Word, AfterWord)
    ->  skip_ws(Codes, Len, AfterWord, J),
        (   J < Len, nth0(J, Codes, 0'{), clause_word(Word)
        ->  J1 is J + 1,
            skip_balanced_from(Codes, Len, J1, 0, AfterClause),
            find_body_brace(Codes, Len, AfterClause, Brace)
        ;   I1 is I + 1,
            find_body_brace(Codes, Len, I1, Brace)
        )
    ;   I1 is I + 1,
        find_body_brace(Codes, Len, I1, Brace)
    ).

clause_word("requires").
clause_word("ensures").
clause_word("panics_only_if").
clause_word("total_if").
clause_word("limited_to").

skip_balanced_from(Codes, Len, I, Depth, After) :-
    I < Len,
    (   skip_noncode_at(Codes, Len, I, I1)
    ->  skip_balanced_from(Codes, Len, I1, Depth, After)
    ;   nth0(I, Codes, 0'{)
    ->  I1 is I + 1, D1 is Depth + 1, skip_balanced_from(Codes, Len, I1, D1, After)
    ;   nth0(I, Codes, 0'})
    ->  (   Depth =:= 0
        ->  After is I + 1
        ;   I1 is I + 1, D1 is Depth - 1, skip_balanced_from(Codes, Len, I1, D1, After)
        )
    ;   I1 is I + 1,
        skip_balanced_from(Codes, Len, I1, Depth, After)
    ).

slice_codes(Codes, Start, End, Slice) :-
    Len is End - Start,
    length(Prefix, Start),
    length(Slice, Len),
    append(Prefix, Rest, Codes),
    append(Slice, _, Rest).

skip_noncode_at(Codes, Len, I, J) :-
    nth0(I, Codes, C),
    (   C =:= 0'/, I1 is I + 1, I1 < Len, nth0(I1, Codes, C1),
        (   C1 =:= 0'/ -> skip_line_at(Codes, Len, I1, J)
        ;   C1 =:= 0'* -> I2 is I + 2, skip_block_at(Codes, Len, I2, J)
        )
    ;   C =:= 0'" -> I1 is I + 1, skip_string_at(Codes, Len, I1, J)
    ).

skip_line_at(Codes, Len, I, J) :-
    (   I >= Len -> J = Len
    ;   nth0(I, Codes, 0'\n) -> J is I + 1
    ;   I1 is I + 1, skip_line_at(Codes, Len, I1, J)
    ).

skip_block_at(Codes, Len, I, J) :-
    (   I >= Len -> J = Len
    ;   nth0(I, Codes, 0'*), I1 is I + 1, I1 < Len, nth0(I1, Codes, 0'/)
    ->  J is I + 2
    ;   I1 is I + 1, skip_block_at(Codes, Len, I1, J)
    ).

skip_string_at(Codes, Len, I, J) :-
    (   I >= Len -> J = Len
    ;   nth0(I, Codes, 0'\\) -> I1 is I + 2, skip_string_at(Codes, Len, I1, J)
    ;   nth0(I, Codes, 0'") -> J is I + 1
    ;   I1 is I + 1, skip_string_at(Codes, Len, I1, J)
    ).

% Attributes and pub/async/etc. immediately before `fn`.
attrs_before(Codes, FnStart, Attrs) :-
    skip_ws_back(Codes, FnStart, I0),
    skip_fn_qualifiers_back(Codes, I0, I1),
    collect_attrs_back(Codes, I1, [], Attrs).

skip_ws_back(Codes, I, J) :-
    (   I > 0, I0 is I - 1, nth0(I0, Codes, C), code_type(C, space)
    ->  skip_ws_back(Codes, I0, J)
    ;   J = I
    ).

skip_fn_qualifiers_back(Codes, I, J) :-
    skip_ws_back(Codes, I, I0),
    (   ident_before(Codes, I0, Word, I1),
        memberchk(Word, ["pub", "async", "const", "unsafe", "default"])
    ->  skip_fn_qualifiers_back(Codes, I1, J)
    ;   I0 > 0, nth0_prev(Codes, I0, 0'))
    ->  matching_open_paren(Codes, I0, I1),
        skip_fn_qualifiers_back(Codes, I1, J)
    ;   J = I0
    ).

nth0_prev(Codes, I, C) :-
    I > 0, I0 is I - 1, nth0(I0, Codes, C).

ident_before(Codes, I, Word, Start) :-
    I > 0,
    I0 is I - 1,
    nth0(I0, Codes, C),
    code_type(C, csym),
    ident_before_(Codes, I0, Start0),
    slice_codes(Codes, Start0, I, WC),
    string_codes(Word, WC),
    Start = Start0.

ident_before_(Codes, I, Start) :-
    (   I > 0, I0 is I - 1, nth0(I0, Codes, C), code_type(C, csym)
    ->  ident_before_(Codes, I0, Start)
    ;   Start = I
    ).

matching_open_paren(Codes, CloseAfter, OpenAt) :-
    % CloseAfter points just after ')'
    I is CloseAfter - 1,
    match_paren_back(Codes, I, 0, OpenAt).

match_paren_back(Codes, I, Depth, OpenAt) :-
    I >= 0,
    nth0(I, Codes, C),
    (   C =:= 0') -> D1 is Depth + 1, I1 is I - 1, match_paren_back(Codes, I1, D1, OpenAt)
    ;   C =:= 0'( ->
        (   Depth =< 1 -> OpenAt = I
        ;   D1 is Depth - 1, I1 is I - 1, match_paren_back(Codes, I1, D1, OpenAt)
        )
    ;   I1 is I - 1, match_paren_back(Codes, I1, Depth, OpenAt)
    ).

collect_attrs_back(Codes, I, Acc, Attrs) :-
    skip_ws_back(Codes, I, I0),
    (   I0 > 0, nth0_prev(Codes, I0, 0'])
    ->  attr_open_before(Codes, I0, Open, AttrText),
        attr_kind(AttrText, Kind),
        collect_attrs_back(Codes, Open, [Kind|Acc], Attrs)
    ;   reverse(Acc, Attrs)
    ).

attr_open_before(Codes, CloseAfter, Open, AttrText) :-
    I is CloseAfter - 1,
    match_bracket_back(Codes, I, 0, Close),
    (   Close > 0, nth0_prev(Codes, Close, 0'#)
    ->  Open is Close - 1
    ;   Open = Close
    ),
    slice_codes(Codes, Open, CloseAfter, TC),
    string_codes(AttrText, TC).

match_bracket_back(Codes, I, Depth, OpenAt) :-
    I >= 0,
    nth0(I, Codes, C),
    (   C =:= 0'] -> D1 is Depth + 1, I1 is I - 1, match_bracket_back(Codes, I1, D1, OpenAt)
    ;   C =:= 0'[ ->
        (   Depth =< 1 -> OpenAt = I
        ;   D1 is Depth - 1, I1 is I - 1, match_bracket_back(Codes, I1, D1, OpenAt)
        )
    ;   I1 is I - 1, match_bracket_back(Codes, I1, Depth, OpenAt)
    ).

attr_kind(Text, unconfined) :- sub_string(Text, _, _, _, "unconfined"), !.
attr_kind(Text, total) :- sub_string(Text, _, _, _, "total"), !.
attr_kind(_, other).

:- prolog_load_context(directory, D), assertz(src_dir(D)).
source_dir(D) :- src_dir(D).
