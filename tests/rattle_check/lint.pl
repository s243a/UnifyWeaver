:- encoding(utf8).
% Rattle-subset lint (check 5) and std allowlist (check 6) over emitted text.
% Usage: lint_rattle_source(+Text, -Problems)  (Problems = [] when clean)
%        lint_rattle_source(+Text, +Options, -Problems)
% Options: form(plain) or form(dialect). /2 uses form(plain).
:- module(rattle_lint, [lint_rattle_source/2, lint_rattle_source/3, allowlist_problems/2]).
:- use_module(library(readutil)).
:- use_module(library(lists)).

% maraca-pl checks Rattle syntax as Rattle's parser reads it. Load it when
% the submodule is present; otherwise the later text checks still run.
:- prolog_load_context(directory, LintDir),
   atom_concat(LintDir, '/maraca-pl/prolog/maraca_syntax.pl', MaracaFile),
   (   exists_file(MaracaFile)
   ->  use_module(MaracaFile)
   ;   true
   ).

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
    lint_rattle_source(Text0, [form(plain)], Problems).

lint_rattle_source(Text0, Options, Problems) :-
    catch(lint_rattle_source_(Text0, Options, Problems), Error,
          lint_unreadable(Error, Problems)).

lint_unreadable(unreadable(Reason), [unreadable(Reason)]) :- !.
lint_unreadable(Error, [unreadable(Error)]).

lint_rattle_source_(Text0, Options, Problems) :-
    text_to_string(Text0, Text),
    lint_form(Options, Form),
    (   maraca_refusal(Text, Refusal)
    ->  Problems = [syntax(Refusal)]
    ;   findall(forbidden(S), (forbidden(S), sub_string(Text, _, _, _, S)), P1),
        findall(glob_import(S), (glob_import(S), sub_string(Text, _, _, _, S)), P2),
        findall(crate_use(C), non_std_use(Text, C), P3),
        macro_problems(Text, P4),
        direct_print_problems(Text, Form, P5),
        format_problems(Text, P6),
        append([P1, P2, P3, P4, P5, P6], Problems)
    ).

lint_form(Options, Form) :-
    (   memberchk(form(Form0), Options)
    ->  Form = Form0
    ;   Form = plain
    ),
    (   memberchk(Form, [plain, dialect])
    ->  true
    ;   throw(unreadable(bad_form(Form)))
    ).

% When maraca-pl is loaded, refuse first and skip the checks below.
maraca_refusal(Text, Result) :-
    current_predicate(maraca_syntax:rt_check_text/2),
    maraca_syntax:rt_check_text(Text, Result),
    Result \== ok.

% `use X::...` or `use X;` where X is not std/core/alloc/crate/self/super
non_std_use(Text, Crate) :-
    split_string(Text, "\n", " \t", Lines),
    member(L, Lines),
    string_concat("use ", Rest, L),
    split_string(Rest, ":;{ ", "", [Crate|_]),
    Crate \== "",
    \+ memberchk(Crate, ["std","core","alloc","crate","self","super"]).

%% allowlist_problems(+Text, -Unknown): method calls `.name(` absent from the allowlist,
%% outside contract clauses and ghost blocks (scan//1)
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

% scan: collect names in `.name(` (spaces allowed before the paren); deterministic.
% A contract clause (`requires { ... }`, `ensures { ... }` and the other clause
% words) and a `ghost { ... }` block hold AnTT, not Rust, so they are skipped:
% `specs.RightSumsFit (pos 0)` names a definition, not a method. Words are read
% whole, so `xrequires {` is not a clause. Comments, string literals and char
% literals are read as whole units first, so a clause word or a brace inside one
% can't start or end a skipped block (dot's review of bd0ba3b); a method name in a
% comment or string is not code and is not collected.
scan(Ms) --> opaque, !, scan(Ms).
scan(Ms) --> [0'.], ident(Cs), ws, "(", { Cs = [C|_], \+ code_type(C, digit) }, !,
    { string_codes(N, Cs), Ms = [N|T] }, scan(T).
scan(Ms) --> ident([C|Cs]), !,
    (   { string_codes(W, [C|Cs]), antt_block_word(W) }, ws_opaque, "{"
    ->  skip_block(0), scan(Ms)
    ;   scan(Ms)
    ).
scan(Ms) --> [_], !, scan(Ms).
scan([]) --> [].

antt_block_word(W) :- clause_word(W).
antt_block_word("ghost").

% After the opening brace: up to its closing brace, nested braces included,
% with comments and literals read whole.
skip_block(D) --> opaque, !, skip_block(D).
skip_block(D) --> "{", !, { D1 is D + 1 }, skip_block(D1).
skip_block(0) --> "}", !.
skip_block(D) --> "}", !, { D1 is D - 1 }, skip_block(D1).
skip_block(D) --> [_], !, skip_block(D).
skip_block(_) --> [].

% Space and comments between a clause word and its brace.
ws_opaque --> [C], { code_type(C, space) }, !, ws_opaque.
ws_opaque --> line_comment, !, ws_opaque.
ws_opaque --> block_comment, !, ws_opaque.
ws_opaque --> [].

% A comment, string or char literal, read as one unit. An unclosed one runs to
% the end of the text. `'a` with no closing quote is a lifetime, not a literal.
opaque --> line_comment.
opaque --> block_comment.
opaque --> raw_string.
opaque --> plain_string.
opaque --> char_literal.

line_comment --> "//", !, to_line_end.
to_line_end --> "\n", !.
to_line_end --> [_], !, to_line_end.
to_line_end --> [].

block_comment --> "/*", !, block_comment_rest(0).
block_comment_rest(D) --> "/*", !, { D1 is D + 1 }, block_comment_rest(D1).
block_comment_rest(0) --> "*/", !.
block_comment_rest(D) --> "*/", !, { D1 is D - 1 }, block_comment_rest(D1).
block_comment_rest(D) --> [_], !, block_comment_rest(D).
block_comment_rest(_) --> [].

raw_string --> ( "br" ; "r" ), hashes(N), "\"", !, raw_rest(N).
hashes(N) --> "#", !, hashes(N0), { N is N0 + 1 }.
hashes(0) --> [].
raw_rest(N) --> "\"", hashes_exactly(N), !.
raw_rest(N) --> [_], !, raw_rest(N).
raw_rest(_) --> [].
hashes_exactly(0) --> !.
hashes_exactly(N) --> "#", { N1 is N - 1 }, hashes_exactly(N1).

plain_string --> ( "b\"" ; "\"" ), !, string_rest.
string_rest --> "\\", [_], !, string_rest.
string_rest --> "\"", !.
string_rest --> [_], !, string_rest.
string_rest --> [].

char_literal --> "'\\", !, char_escape_rest.
char_literal --> "'", [C], "'", { C \== 0'\n }.
char_escape_rest --> "'", !.
char_escape_rest --> [C], { C \== 0'\n }, !, char_escape_rest.
char_escape_rest --> [].
ident([C|T]) --> [C], { code_type(C, csym) }, !, ident(T).
ident([]) --> [].
ws --> [C], { code_type(C, space) }, !, ws.
ws --> [].

%% direct_print_problems(+Text, +Form, -Problems): printing macros, not all IO.
%% In plain form a fn whose body calls print!/println!/eprint!/eprintln!/dbg!
%% needs #[unconfined]. An #[unconfined] fn may not have ensures or #[total].
%% Dialect form follows the crate-root rule: functions with no IO clause are
%% already unconfined, so the print check is skipped.
%% This check covers generated code without nested items. It does not look at
%% a fn nested inside another fn's body: it can miss a nested fn that prints,
%% or blame the outer fn.
direct_print_problems(_Text, dialect, []) :- !.
direct_print_problems(Text, plain, Problems) :-
    string_codes(Text, Codes),
    scan_fns(Codes, Fns),
    findall(P, (member(Fn, Fns), direct_print_problem(Fn, P)), Problems).

direct_print_problem(fn(Name, Attrs, _Header, Body), print_without_unconfined(Name)) :-
    body_prints(Body),
    \+ memberchk(unconfined, Attrs).
direct_print_problem(fn(Name, Attrs, Header, _Body), unconfined_ensures(Name)) :-
    memberchk(unconfined, Attrs),
    memberchk(tok(ident, "ensures"), Header).
direct_print_problem(fn(Name, Attrs, _Header, _Body), unconfined_total(Name)) :-
    memberchk(unconfined, Attrs),
    memberchk(total, Attrs).

body_prints(Body) :-
    called_macro(Body, M),
    memberchk(M, ["print", "println", "eprint", "eprintln", "dbg"]),
    !.

% Collect fn(Name, Attrs, Header, Body) with one forward token walk.
scan_fns(Codes, Fns) :-
    tokenize(Codes, Tokens),
    scan_fn_items(Tokens, [], [], Fns).

scan_fn_items([], _Attrs, Acc, Fns) :-
    reverse(Acc, Fns).
scan_fn_items([tok(punct, "#"), tok(punct, "[")|T], Attrs, Acc, Fns) :-
    !,
    take_attr_tokens(T, AttrToks, Rest),
    attr_kind_tokens(AttrToks, Kind),
    scan_fn_items(Rest, [Kind|Attrs], Acc, Fns).
scan_fn_items([tok(ident, Q)|T], Attrs, Acc, Fns) :-
    fn_qualifier(Q),
    !,
    (   Q == "pub", T = [tok(punct, "(")|T1]
    ->  skip_balanced_tokens(T1, "(", ")", Rest)
    ;   Rest = T
    ),
    scan_fn_items(Rest, Attrs, Acc, Fns).
scan_fn_items([tok(ident, "fn")|T], Attrs, Acc, Fns) :-
    !,
    (   fn_item_after(T, Name, HeaderToks, BodyToks, Rest)
    ->  reverse(Attrs, AttrList),
        tokens_text(BodyToks, Body),
        scan_fn_items(Rest, [], [fn(Name, AttrList, HeaderToks, Body)|Acc], Fns)
    ;   % Function-pointer type: `fn(` with no item name.
        scan_fn_items(T, [], Acc, Fns)
    ).
scan_fn_items([_|T], _Attrs, Acc, Fns) :-
    scan_fn_items(T, [], Acc, Fns).

fn_qualifier("pub").
fn_qualifier("async").
fn_qualifier("const").
fn_qualifier("unsafe").
fn_qualifier("default").
fn_qualifier("extern").

% `fn name` is an item. `fn(` is a function-pointer type.
fn_item_after([tok(ident, Name)|T], Name, HeaderToks, BodyToks, Rest) :-
    !,
    header_and_body_tokens(T, HeaderToks, BodyToks, Rest).
fn_item_after([tok(punct, "<")|T], Name, HeaderToks, BodyToks, Rest) :-
    !,
    skip_balanced_tokens(T, "<", ">", AfterGen),
    fn_item_after(AfterGen, Name, HeaderToks, BodyToks, Rest).

header_and_body_tokens(Tokens, Header, Body, Rest) :-
    header_and_body_tokens_(Tokens, 0, [], HeaderRev, Body, Rest),
    reverse(HeaderRev, Header).

header_and_body_tokens_([], _Depth, Header, Header, [], []) .
header_and_body_tokens_([tok(punct, ";")|Rest], 0, Header, Header, [], Rest) :- !.
header_and_body_tokens_([tok(ident, Word), tok(punct, "{")|T], 0, Header, HeaderOut, Body, Rest) :-
    clause_word(Word),
    !,
    take_balanced_tokens(T, "{", "}", _Inner, AfterClause),
    header_and_body_tokens_(AfterClause, 0, [tok(punct, "}"), tok(punct, "{"), tok(ident, Word)|Header], HeaderOut, Body, Rest).
header_and_body_tokens_([tok(punct, "{")|T], 0, Header, Header, Body, Rest) :-
    !,
    take_balanced_tokens(T, "{", "}", Inner, Rest),
    append([tok(punct, "{")|Inner], [tok(punct, "}")], Body).
header_and_body_tokens_([Tok|T], Depth, Header, HeaderOut, Body, Rest) :-
    token_depth_delta(Tok, Delta),
    Depth1 is Depth + Delta,
    (   Depth1 < 0
    ->  throw(unreadable(unbalanced_delimiter))
    ;   header_and_body_tokens_(T, Depth1, [Tok|Header], HeaderOut, Body, Rest)
    ).

clause_word("requires").
clause_word("ensures").
clause_word("panics_only_if").
clause_word("total_if").
clause_word("limited_to").

token_depth_delta(tok(punct, P), 1) :- memberchk(P, ["(", "[", "{"]), !.
token_depth_delta(tok(punct, P), -1) :- memberchk(P, [")", "]", "}"]), !.
token_depth_delta(_, 0).

take_attr_tokens(Tokens, AttrToks, Rest) :-
    take_balanced_tokens(Tokens, "[", "]", AttrToks, Rest).

attr_kind_tokens(Toks, unconfined) :-
    memberchk(tok(ident, "unconfined"), Toks), !.
attr_kind_tokens(Toks, total) :-
    memberchk(tok(ident, "total"), Toks), !.
attr_kind_tokens(_, other).

skip_balanced_tokens(Tokens, Open, Close, Rest) :-
    take_balanced_tokens(Tokens, Open, Close, _, Rest).

take_balanced_tokens(Tokens, Open, Close, Inner, Rest) :-
    take_balanced_tokens_(Tokens, Open, Close, 0, [], InnerRev, Rest),
    reverse(InnerRev, Inner).

take_balanced_tokens_([], _Open, _Close, _Depth, _Acc, _Inner, _) :-
    throw(unreadable(unclosed_delimiter)).
take_balanced_tokens_([tok(punct, Close)|Rest], _Open, Close, 0, Acc, Acc, Rest) :- !.
take_balanced_tokens_([tok(punct, Open)|T], Open, Close, Depth, Acc, Inner, Rest) :-
    !,
    D1 is Depth + 1,
    take_balanced_tokens_(T, Open, Close, D1, [tok(punct, Open)|Acc], Inner, Rest).
take_balanced_tokens_([tok(punct, Close)|T], Open, Close, Depth, Acc, Inner, Rest) :-
    Depth > 0,
    !,
    D1 is Depth - 1,
    take_balanced_tokens_(T, Open, Close, D1, [tok(punct, Close)|Acc], Inner, Rest).
take_balanced_tokens_([Tok|T], Open, Close, Depth, Acc, Inner, Rest) :-
    take_balanced_tokens_(T, Open, Close, Depth, [Tok|Acc], Inner, Rest).

tokens_text(Tokens, Text) :-
    findall(S, member(tok(_, S), Tokens), Parts),
    atomics_to_string(Parts, " ", Text).

%% tokenize(+Codes, -Tokens): one forward walk. Tokens keep strings, raw
%% strings, char literals, and lifetimes as single units.
tokenize(Codes, Tokens) :-
    tokenize_(Codes, [], Rev),
    reverse(Rev, Tokens).

tokenize_([], Acc, Acc).
tokenize_([C|T], Acc, Out) :-
    (   code_type(C, space)
    ->  tokenize_(T, Acc, Out)
    ;   C =:= 0'/, T = [0'/|T1]
    ->  skip_line_codes(T1, Rest),
        tokenize_(Rest, Acc, Out)
    ;   C =:= 0'/, T = [0'*|T1]
    ->  skip_block_codes(T1, 1, Rest),
        tokenize_(Rest, Acc, Out)
    ;   C =:= 0'"
    ->  read_string_codes(T, Inner, Rest),
        string_codes(S, [0'"|Inner]),
        tokenize_(Rest, [tok(string, S)|Acc], Out)
    ;   raw_string_start([C|T], Hashes, AfterOpen)
    ->  read_raw_string_codes(AfterOpen, Hashes, Inner, Rest),
        length(HashList, Hashes),
        maplist(=(0'#), HashList),
        append([0'r|HashList], [0'"|Inner], RawCodes),
        string_codes(S, RawCodes),
        tokenize_(Rest, [tok(raw_string, S)|Acc], Out)
    ;   C =:= 0'b, byte_string_start(T, Kind, AfterOpen)
    ->  read_byte_or_raw(Kind, AfterOpen, Inner, Rest),
        string_codes(S, Inner),
        tokenize_(Rest, [tok(string, S)|Acc], Out)
    ;   C =:= 0''
    ->  read_char_or_lifetime(T, Tok, Rest),
        tokenize_(Rest, [Tok|Acc], Out)
    ;   ident_start_code(C)
    ->  read_ident_codes(T, Cs, Rest),
        string_codes(S, [C|Cs]),
        tokenize_(Rest, [tok(ident, S)|Acc], Out)
    ;   code_type(C, digit)
    ->  read_number_codes([C|T], Cs, Rest),
        string_codes(S, Cs),
        tokenize_(Rest, [tok(number, S)|Acc], Out)
    ;   string_codes(P, [C]),
        tokenize_(T, [tok(punct, P)|Acc], Out)
    ).

ident_start_code(C) :-
    code_type(C, csym),
    \+ code_type(C, digit).

read_ident_codes([C|T], [C|Cs], Rest) :-
    code_type(C, csym),
    !,
    read_ident_codes(T, Cs, Rest).
read_ident_codes(Rest, [], Rest).

read_number_codes([C|T], [C|Cs], Rest) :-
    ( code_type(C, digit) ; C =:= 0'_ ; C =:= 0'. ; code_type(C, csym) ),
    !,
    read_number_codes(T, Cs, Rest).
read_number_codes(Rest, [], Rest).

skip_line_codes([], []).
skip_line_codes([0'\n|T], T) :- !.
skip_line_codes([_|T], Rest) :-
    skip_line_codes(T, Rest).

skip_block_codes([], _Depth, _) :-
    throw(unreadable(unclosed_comment)).
skip_block_codes([0'/, 0'*|T], Depth, Rest) :-
    !,
    D1 is Depth + 1,
    skip_block_codes(T, D1, Rest).
skip_block_codes([0'*, 0'/|T], Depth, Rest) :-
    !,
    (   Depth =:= 1
    ->  Rest = T
    ;   D1 is Depth - 1,
        skip_block_codes(T, D1, Rest)
    ).
skip_block_codes([_|T], Depth, Rest) :-
    skip_block_codes(T, Depth, Rest).

read_string_codes([], _, _) :-
    throw(unreadable(unterminated_string)).
read_string_codes([0'\\, C|T], [0'\\, C|Inner], Rest) :-
    !,
    read_string_codes(T, Inner, Rest).
read_string_codes([0'"|T], [0'"], T) :- !.
read_string_codes([C|T], [C|Inner], Rest) :-
    read_string_codes(T, Inner, Rest).

raw_string_start([0'r|T], Hashes, AfterOpen) :-
    count_hashes(T, 0, Hashes, AfterHashes),
    AfterHashes = [0'"|AfterOpen].

count_hashes([0'#|T], N, Hashes, Rest) :-
    !,
    N1 is N + 1,
    count_hashes(T, N1, Hashes, Rest).
count_hashes(Rest, N, N, Rest).

read_raw_string_codes([], _, _, _) :-
    throw(unreadable(unterminated_raw_string)).
read_raw_string_codes([0'"|T], Hashes, Inner, Rest) :-
    raw_close(T, Hashes, After),
    !,
    length(HashList, Hashes),
    maplist(=(0'#), HashList),
    append([0'"|HashList], [], Inner),
    Rest = After.
read_raw_string_codes([C|T], Hashes, [C|Inner], Rest) :-
    read_raw_string_codes(T, Hashes, Inner, Rest).

raw_close(T, 0, T) :- !.
raw_close([0'#|T], N, Rest) :-
    N > 0,
    N1 is N - 1,
    raw_close(T, N1, Rest).

byte_string_start([0'"|T], string, T).
byte_string_start([0''|T], char, T).
byte_string_start([0'r|T], raw(Hashes), AfterOpen) :-
    count_hashes(T, 0, Hashes, AfterHashes),
    AfterHashes = [0'"|AfterOpen].

read_byte_or_raw(string, Codes, Inner, Rest) :-
    read_string_codes(Codes, Body, Rest),
    append([0'b, 0'"|Body], [], Inner).
read_byte_or_raw(char, Codes, Inner, Rest) :-
    read_char_codes(Codes, Body, Rest),
    append([0'b, 0''|Body], [], Inner).
read_byte_or_raw(raw(Hashes), Codes, Inner, Rest) :-
    read_raw_string_codes(Codes, Hashes, Body, Rest),
    length(HashList, Hashes),
    maplist(=(0'#), HashList),
    append([0'b, 0'r|HashList], [0'"|Body], Inner).

% '"' '{' and '\'' are chars; 'a is a lifetime.
read_char_or_lifetime(Codes, Tok, Rest) :-
    (   char_literal_ahead(Codes)
    ->  read_char_codes(Codes, Inner, Rest),
        string_codes(S, [0''|Inner]),
        Tok = tok(char, S)
    ;   Codes = [C|_], ident_start_code(C)
    ->  read_ident_codes(Codes, Cs, Rest),
        string_codes(S, [0''|Cs]),
        Tok = tok(lifetime, S)
    ;   throw(unreadable(bad_char_or_lifetime))
    ).

char_literal_ahead([0'\\, _|T]) :-
    !,
    skip_to_char_quote(T).
char_literal_ahead([C, 0''|_]) :-
    C =\= 0'',
    C =\= 0'\n.

skip_to_char_quote([0''|_]) :- !.
skip_to_char_quote([0'\\, _|T]) :-
    !,
    skip_to_char_quote(T).
skip_to_char_quote([_|T]) :-
    skip_to_char_quote(T).

read_char_codes([], _, _) :-
    throw(unreadable(unterminated_char)).
read_char_codes([0'\\, C|T], [0'\\, C|Inner], Rest) :-
    !,
    read_char_codes(T, Inner, Rest).
read_char_codes([0''|T], [0''], T) :- !.
read_char_codes([C|T], [C|Inner], Rest) :-
    read_char_codes(T, Inner, Rest).

%% format_problems(+Text, -Problems): format/print/write templates must be a
%% string literal or concat! of string literals, and positional holes must
%% match the arguments that follow. Named holes need no argument; {{ and }}
%% are escapes.
format_problems(Text, Problems) :-
    string_codes(Text, Codes),
    tokenize(Codes, Tokens),
    collect_format_calls(Tokens, Calls),
    findall(P, (member(Call, Calls), format_call_problem(Call, P)), Problems).

format_macro("format", 0).
format_macro("print", 0).
format_macro("println", 0).
format_macro("eprint", 0).
format_macro("eprintln", 0).
format_macro("write", 1).
format_macro("writeln", 1).
format_macro("panic", 0).
format_macro("assert", 1).

collect_format_calls([], []).
collect_format_calls([tok(ident, Name), tok(punct, "!"), tok(punct, Open)|T], [call(Name, Args)|Rest]) :-
    format_macro(Name, _),
    matching_delim_tok(Open, Close),
    !,
    take_balanced_tokens(T, Open, Close, Inner, After),
    tokens_concat(Inner, ArgText),
    split_args(ArgText, Args),
    collect_format_calls(After, Rest).
collect_format_calls([_|T], Calls) :-
    collect_format_calls(T, Calls).

matching_delim_tok("(", ")").
matching_delim_tok("[", "]").
matching_delim_tok("{", "}").

matching_delim(0'(, 0')).
matching_delim(0'[, 0']).
matching_delim(0'{, 0'}).

tokens_concat(Tokens, Text) :-
    findall(S, member(tok(_, S), Tokens), Parts),
    atomics_to_string(Parts, Text).

split_args(Text, Args) :-
    string_codes(Text, Codes),
    split_arg_list(Codes, [], [], Rev),
    reverse(Rev, Args0),
    maplist(trim_arg, Args0, Args1),
    exclude(=(""), Args1, Args).

trim_arg(S0, S) :-
    normalize_space(string(S), S0).

split_arg_list([], Cur, Acc, [S|Acc]) :-
    reverse(Cur, RC),
    string_codes(S, RC).
split_arg_list([0'\\, C|T], Cur, Acc, Args) :-
    !,
    split_arg_list(T, [C, 0'\\|Cur], Acc, Args).
split_arg_list([0'"|T], Cur, Acc, Args) :-
    !,
    take_string_codes(T, Str, Rest),
    reverse([0'"|Str], RevStr),
    append(RevStr, Cur, Cur1),
    split_arg_list(Rest, Cur1, Acc, Args).
split_arg_list([0'r|T], Cur, Acc, Args) :-
    raw_string_codes([0'r|T], Raw, Rest),
    !,
    reverse(Raw, RevRaw),
    append(RevRaw, Cur, Cur1),
    split_arg_list(Rest, Cur1, Acc, Args).
split_arg_list([C|T], Cur, Acc, Args) :-
    memberchk(C, [0'(, 0'[, 0'{]),
    !,
    matching_delim(C, Close),
    take_group(T, C, Close, 0, Group, Rest),
    reverse(Group, RevG),
    append(RevG, [C|Cur], Cur1),
    split_arg_list(Rest, Cur1, Acc, Args).
split_arg_list([0',|T], Cur, Acc, Args) :-
    !,
    reverse(Cur, RC),
    string_codes(S, RC),
    split_arg_list(T, [], [S|Acc], Args).
split_arg_list([C|T], Cur, Acc, Args) :-
    split_arg_list(T, [C|Cur], Acc, Args).

take_string_codes([], [0'"], []).
take_string_codes([0'\\, C|T], [0'\\, C|Rest], After) :-
    !,
    take_string_codes(T, Rest, After).
take_string_codes([0'"|T], [0'"], T) :- !.
take_string_codes([C|T], [C|Rest], After) :-
    take_string_codes(T, Rest, After).

take_group([], _Open, Close, _Depth, [Close], []).
take_group([C|T], Open, Close, Depth, [C|Rest], After) :-
    C =:= Open, !,
    D1 is Depth + 1,
    take_group(T, Open, Close, D1, Rest, After).
take_group([C|T], _Open, Close, Depth, [C], T) :-
    C =:= Close, Depth =:= 0, !.
take_group([C|T], Open, Close, Depth, [C|Rest], After) :-
    C =:= Close, !,
    D1 is Depth - 1,
    take_group(T, Open, Close, D1, Rest, After).
take_group([0'"|T], Open, Close, Depth, [0'"|Rest], After) :-
    !,
    take_string_codes(T, Str, RestT),
    append(Str, RestG, Rest),
    take_group(RestT, Open, Close, Depth, RestG, After).
take_group([C|T], Open, Close, Depth, [C|Rest], After) :-
    take_group(T, Open, Close, Depth, Rest, After).

format_call_problem(call(Name, Args), Problem) :-
    format_macro(Name, Skip),
    length(Prefix, Skip),
    (   append(Prefix, Rest, Args)
    ->  format_needed(Name, Rest, Problem)
    ;   Problem = format_unchecked(Name)
    ).

% Macros that may omit the template.
format_needed(Name, [], _) :-
    memberchk(Name, ["print", "println", "eprint", "eprintln", "writeln", "panic", "assert"]),
    !,
    fail.
format_needed(Name, [], format_unchecked(Name)) :- !.
format_needed(Name, [Template|Follow], Problem) :-
    (   template_text(Template, Text)
    ->  (   named_follow_args(Follow)
        ->  Problem = format_unchecked(Name)
        ;   analyze_template(Text, unbalanced)
        ->  Problem = format_braces(Name)
        ;   analyze_template(Text, unchecked)
        ->  Problem = format_unchecked(Name)
        ;   analyze_template(Text, ok(Holes)),
            length(Follow, N),
            Holes =\= N,
            Problem = format_holes(Name, Holes, N)
        )
    ;   Problem = format_unchecked(Name)
    ).

template_text(Template, Text) :-
    string_literal_contents(Template, Text), !.
template_text(Template, Text) :-
    raw_string_literal_contents(Template, Text).

string_literal_contents(Template, Text) :-
    normalize_space(string(T), Template),
    string_codes(T, Codes),
    Codes = [0'"|Rest],
    take_string_codes(Rest, InnerAndQuote, Leftover),
    Leftover == [],
    append(Contents, [0'"], InnerAndQuote),
    string_codes(Text, Contents).

raw_string_literal_contents(Template, Text) :-
    normalize_space(string(T), Template),
    string_codes(T, Codes),
    raw_string_codes(Codes, Raw, []),
    raw_string_inner(Raw, Inner),
    string_codes(Text, Inner).

raw_string_codes([0'r|T], Raw, Rest) :-
    count_hash_codes(T, 0, Hashes, AfterHashes),
    AfterHashes = [0'"|Body],
    take_raw_body(Body, Hashes, InnerAndClose, Rest),
    length(HashList, Hashes),
    maplist(=(0'#), HashList),
    append([0'r|HashList], [0'"|InnerAndClose], Raw).

count_hash_codes([0'#|T], N, Hashes, Rest) :-
    !,
    N1 is N + 1,
    count_hash_codes(T, N1, Hashes, Rest).
count_hash_codes(Rest, N, N, Rest).

take_raw_body([], _, _, _) :-
    fail.
take_raw_body([0'"|T], Hashes, Inner, Rest) :-
    hash_codes_follow(T, Hashes, Rest),
    !,
    length(HashList, Hashes),
    maplist(=(0'#), HashList),
    append([0'"|HashList], [], Inner).
take_raw_body([C|T], Hashes, [C|Inner], Rest) :-
    take_raw_body(T, Hashes, Inner, Rest).

hash_codes_follow(T, 0, T) :- !.
hash_codes_follow([0'#|T], N, Rest) :-
    N > 0,
    N1 is N - 1,
    hash_codes_follow(T, N1, Rest).

raw_string_inner(Raw, Inner) :-
    Raw = [0'r|Rest0],
    count_hash_codes(Rest0, 0, Hashes, [0'"|Body]),
    length(Close, Hashes),
    append(Inner, [0'"|Close], Body).

named_follow_args(Follow) :-
    member(Arg, Follow),
    named_arg(Arg),
    !.

named_arg(Arg) :-
    normalize_space(string(A), Arg),
    string_codes(A, Codes),
    Codes = [C|_],
    ident_start_code(C),
    read_ident_codes(Codes, _, Rest),
    skip_ws_codes(Rest, [0'=|_]).

skip_ws_codes([C|T], Rest) :-
    code_type(C, space), !,
    skip_ws_codes(T, Rest).
skip_ws_codes(Rest, Rest).

% Check only automatic {} / {:spec} holes and {{ }} escapes.
analyze_template(Text, Result) :-
    string_codes(Text, Codes),
    analyze_codes(Codes, 0, ok, Result).

analyze_codes([], N, Status, Result) :-
    finish_analyze(Status, N, Result).
analyze_codes([0'{, 0'{|T], N, Status, Result) :-
    !,
    analyze_codes(T, N, Status, Result).
analyze_codes([0'}, 0'}|T], N, Status, Result) :-
    !,
    analyze_codes(T, N, Status, Result).
analyze_codes([0'}|_], _, _, unbalanced) :- !.
analyze_codes([0'{|T], N, Status, Result) :-
    !,
    (   take_checked_hole(T, Inner, Rest)
    ->  hole_kind(Inner, Kind),
        combine_hole(Status, Kind, Status1),
        (   Kind == positional -> N1 is N + 1 ; N1 = N ),
        analyze_codes(Rest, N1, Status1, Result)
    ;   Result = unbalanced
    ).
analyze_codes([_|T], N, Status, Result) :-
    analyze_codes(T, N, Status, Result).

finish_analyze(unchecked, _, unchecked) :- !.
finish_analyze(ok, N, ok(N)).

combine_hole(unchecked, _, unchecked) :- !.
combine_hole(_, unchecked, unchecked) :- !.
combine_hole(ok, positional, ok).

take_checked_hole([0'}|T], [], T) :- !.
take_checked_hole([C|T], [C|R], After) :-
    C =\= 0'},
    take_checked_hole(T, R, After).

hole_kind([], positional) :- !.
hole_kind([0':|Spec], Kind) :-
    !,
    (   spec_from_arg(Spec) -> Kind = unchecked ; Kind = positional ).
hole_kind(Inner, unchecked) :-
    Inner = [_|_].

spec_from_arg(Spec) :-
    (   memberchk(0'*, Spec)
    ;   memberchk(0'$, Spec)
    ),
    !.

:- prolog_load_context(directory, D), assertz(src_dir(D)).
source_dir(D) :- src_dir(D).
