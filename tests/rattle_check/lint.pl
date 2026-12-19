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
    append([P1, P2, P3], Problems).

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

:- prolog_load_context(directory, D), assertz(src_dir(D)).
source_dir(D) :- src_dir(D).
