:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% wam_rust_reg.pl - register operands of the Rust WAM instruction encoding.
%
% R1 (docs/proposals/wam_rust_heap_cell_rewrite_design.md §4): an
% `Instruction` carries a decoded register operand (`Reg`, a u16, see
% templates/targets/rust_wam/instructions.rs.mustache) instead of the
% register's name. The generators emit it as a constructor call:
%
%     A<n>  ->  Reg::a(n)      (flat register-file index n-1)
%     X<n>  ->  Reg::x(n)      (flat index n+99)
%     Y<n>  ->  Reg::y(n)      (slot n-1 of the topmost environment frame)
%
% These are exactly the slots the runtime's name decoder
% (`WamState::reg_index`, `is_y_reg_name`, `YRegs::slot`) assigns to the same
% names, so an instruction behaves as it did when it carried the name.
%
% The shared compiler also emits names outside that pattern: the
% findall/bagof/setof/aggregate_all template scratch registers `_XT<N>`
% (wam_target.pl construct_template/7), which hold the sub-compounds of a
% compound template while A1 holds its root. They used to decode by the
% generic rule (any prefix other than A/X/Y -> flat slot 0, A1's slot), so
% `set_variable _XT0` overwrote the root and the aggregate collected the
% last sub-compound instead of the template (bug-fix batch 1, B6). They are
% now X registers counted down from X99: `_XT<N>` is X(99 - N mod 99), the
% same slot the runtime decoder (`reg_index_parse`) gives the name. Any
% other non-canonical name keeps the raw encoding, `Reg(<u16>)`.

:- module(wam_rust_reg, [
    rust_reg_literal/2,     % +RegName, -RustExpr
    rust_reg_code/2,        % +RegName, -U16 (the Reg encoding)
    rust_wam_fit_registers/3,   % +PI, +WamCode0, -WamCode
    rust_check_arity/1,     % +PI
    rust_wam_max_x/2        % +WamCode, -MaxX
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(wam_text_parser, [wam_tokenize_line/2]).

%% rust_reg_literal(+Name, -Expr) is det.
%  Name is a register token (atom or string, e.g. "A1", 'Y3', "_XT0").
%  Throws domain_error(wam_rust_register, Name) for a name the encoding
%  cannot represent exactly: a `Y<digit>...` name the runtime keys by text
%  (Y0, Y01, Y1x, more than five digits) or a name whose first character is
%  not ASCII (the runtime's decoder panics on it).
rust_reg_literal(Name, Expr) :-
    atom_codes(Name, Cs),
    (   rust_reg_canonical(Cs, Bank, N)
    ->  format(string(Expr), 'Reg::~w(~w)', [Bank, N])
    ;   rust_xt_x_number(Cs, K)
    ->  format(string(Expr), 'Reg::x(~w)', [K])
    ;   rust_reg_code(Name, Code)
    ->  format(string(Expr), 'Reg(~w)', [Code])
    ;   throw(error(domain_error(wam_rust_register, Name),
                    context(rust_reg_literal/2, _)))
    ).

% A/X/Y + 1..5 decimal digits, no leading zero, n >= 1 (n <= 32767 for Y).
rust_reg_canonical([P, D0|Ds], Bank, N) :-
    memberchk(P-Bank, [0'A-a, 0'X-x, 0'Y-y]),
    D0 >= 0'1, D0 =< 0'9,
    length(Ds, L), L =< 4,
    forall(member(D, Ds), (D >= 0'0, D =< 0'9)),
    number_codes(N, [D0|Ds]),
    (   Bank == y -> N =< 32767 ; true ).

%% rust_reg_code(+Name, -Code) is semidet.
%  The u16 encoding of `Reg::from_name(Name)` (instructions.rs.mustache).
rust_reg_code(Name, Code) :-
    atom_codes(Name, Cs),
    (   rust_is_y_name(Cs)
    ->  rust_reg_canonical(Cs, y, N),
        Code is 0x8000 \/ N
    ;   Cs = [C0|_], C0 > 127
    ->  fail
    ;   rust_reg_index(Cs, Idx),
        (   Idx >= 600 -> Flat = 0x3FFF ; Flat = Idx ),
        (   Cs = [0'A|_] -> AF = 0x4000 ; AF = 0 ),
        Code is AF \/ Flat
    ).

% WamState::is_y_reg_name: len > 1, byte 0 'Y', byte 1 an ASCII digit.
rust_is_y_name([0'Y, D|_]) :- D >= 0'0, D =< 0'9.

% WamState::reg_index (D123 fast path + reg_index_parse), as an unbounded
% integer; anything >= 600 is out of range, as `usize::MAX` from a wrapping
% subtraction is.
rust_reg_index([P, D], Idx) :-
    memberchk(P, [0'A, 0'X, 0'Y]), D >= 0'0, D =< 0'9, !,
    N is D - 0'0,
    rust_reg_bank_index(P, N, Idx).
rust_reg_index([P, D0, D1], Idx) :-
    memberchk(P, [0'A, 0'X, 0'Y]),
    D0 >= 0'0, D0 =< 0'9, D1 >= 0'0, D1 =< 0'9, !,
    N is (D0 - 0'0) * 10 + (D1 - 0'0),
    rust_reg_bank_index(P, N, Idx).
rust_reg_index(Cs, Idx) :-
    rust_xt_x_number(Cs, K), !,
    Idx is K + 99.
rust_reg_index([], 0) :- !.
rust_reg_index([P|Rest], Idx) :-
    rust_usize_parse(Rest, N),
    (   memberchk(P, [0'A, 0'X, 0'Y])
    ->  rust_reg_bank_index(P, N, Idx)
    ;   Idx = 0
    ).

rust_reg_bank_index(0'A, N, Idx) :- ( N =:= 0 -> Idx = 1000000 ; Idx is N - 1 ).
rust_reg_bank_index(0'X, N, Idx) :- Idx is N + 99.
rust_reg_bank_index(0'Y, N, Idx) :- Idx is N + 199.

%% rust_xt_x_number(+Codes, -K) is semidet.
%  `_XT<digits>` (a value below 2^64): the template scratch register is X<K>,
%  K = 99 - N mod 99 (WamState::reg_index_parse).
rust_xt_x_number([0'_, 0'X, 0'T|Ds], K) :-
    Ds \== [],
    forall(member(D, Ds), (D >= 0'0, D =< 0'9)),
    number_codes(N, Ds),
    N < 18446744073709551616,
    K is 99 - N mod 99.

% `str::parse::<usize>().unwrap_or(0)`: an optional leading '+', then one or
% more ASCII digits, value below 2^64; anything else is 0.
rust_usize_parse(Cs0, N) :-
    (   Cs0 = [0'+|Cs] -> true ; Cs = Cs0 ),
    (   Cs \== [],
        forall(member(D, Cs), (D >= 0'0, D =< 0'9)),
        number_codes(N0, Cs),
        N0 < 18446744073709551616
    ->  N = N0
    ;   N = 0
    ).

% =====================================================================
% Register limits (D160, docs/reports/wam_rust_register_limits.md)
% =====================================================================
%
% The flat register file has room for A1..A200 on both machines (a choice
% point saves no slot above that), for X1..X500 on the `Value` machine
% (MAX_REGS = 600) and for X1..X100 on the heap-cell machine (NREGS = 200).
% A write past the end is out of range at run time, so the generator settles
% it: rust_wam_fit_registers/3 refuses a predicate that fits neither machine,
% and the generated crate's PROGRAM_MAX_X (rust_wam_max_x/2) sends a program
% that only fits the `Value` machine there, also with UW_WAM_CELLS set.

rust_value_max_x(500).
rust_max_a(200).

%% rust_wam_fit_registers(+PI, +WamCode0, -WamCode) is det.
%  WamCode is WamCode0 with its template scratch registers moved where they
%  clash (rust_wam_place_scratch/2). Throws
%  representation_error(wam_rust_registers) when a clause then needs
%    * an X register above X500 or an argument register above A200, or
%    * both A<n> and X<n-100> for an n above 100: they are the same slot.
rust_wam_fit_registers(PI, WamCode0, WamCode) :-
    rust_wam_place_scratch(WamCode0, WamCode),
    rust_wam_lines(WamCode, Lines),
    rust_wam_clauses(Lines, Clauses),
    forall(member(Clause, Clauses), rust_wam_check_clause(PI, Clause)).

%% rust_check_arity(+PI) is det.
%  Refuse a predicate with more arguments than there are argument registers,
%  whatever it is compiled to (its Rust wrapper sets A1..A<arity>).
rust_check_arity(PI) :-
    ( PI = _:_/Arity -> true ; PI = _/Arity ),
    rust_max_a(LimA),
    (   Arity =< LimA -> true ; rust_too_many_args(PI, Arity, LimA) ).

rust_too_many_args(PI, N, LimA) :-
    format(string(Msg),
           '~w: a clause has a goal or head with ~w arguments; the Rust WAM has room for ~w. Pass some of them in one compound term',
           [PI, N, LimA]),
    rust_register_error(PI, Msg).

%  The arguments of the head and of every goal count, also those no
%  instruction names (an argument passed on in place, an unused one).
rust_wam_check_clause(PI, Lines) :-
    rust_check_arity(PI),
    PI = _/Arity,
    rust_wam_clause_regs(Lines, As0, Xs0, Ts),
    findall(N, ( member(L, Lines), rust_wam_goal_arity(L, N) ), Ns),
    max_list([Arity|Ns], MaxN),
    ( MaxN > 0 -> numlist(1, MaxN, Implicit) ; Implicit = [] ),
    append(As0, Implicit, As),
    rust_wam_scratch_xs(Ts, Ks),
    append(Xs0, Ks, Xs),
    max_list([0|As], MaxA),
    max_list([0|Xs], MaxX),
    rust_max_a(LimA),
    rust_value_max_x(LimX),
    (   MaxX > LimX
    ->  format(string(Msg),
               '~w: a clause needs ~w temporary registers; the Rust WAM has ~w. Split its largest term over several goals or predicates',
               [PI, MaxX, LimX]),
        rust_register_error(PI, Msg)
    ;   MaxA > LimA
    ->  rust_too_many_args(PI, MaxA, LimA)
    ;   MaxA > 100,
        member(A, As), A > 100,
        X is A - 100,
        memberchk(X, Xs)
    ->  format(string(Msg),
               '~w: a clause uses argument ~w and temporary X~w, which share a register in the Rust WAM. Use at most 100 arguments',
               [PI, A, X]),
        rust_register_error(PI, Msg)
    ;   true
    ).

rust_register_error(PI, Msg) :-
    throw(error(representation_error(wam_rust_registers), context(PI, Msg))).

%% rust_wam_max_x(+WamCode, -MaxX) is det.
%  The highest X register WamCode names (scratch registers included), or 0.
rust_wam_max_x(WamCode, MaxX) :-
    rust_wam_lines(WamCode, Lines),
    rust_wam_clause_regs(Lines, _, Xs, Ts),
    rust_wam_scratch_xs(Ts, Ks),
    append(Xs, Ks, All),
    max_list([0|All], MaxX).

rust_wam_scratch_xs(Ts, Ks) :-
    findall(K, ( member(T, Ts), K is 99 - T mod 99 ), Ks).

%% rust_wam_place_scratch(+WamCode0, -WamCode) is det.
%  `_XT<N>` is X(99 - N mod 99) (rust_reg_literal/2), counted down from X99
%  to stay clear of the clause's own X registers. In a large clause the two
%  meet, or N wraps round; the template under construction then overwrote a
%  live register (a cyclic term, or a wrong answer). In such a clause
%  `_XT<N>` becomes the register N + 1 above the highest X of the clause.
rust_wam_place_scratch(WamCode0, WamCode) :-
    (   \+ sub_string(WamCode0, _, _, _, "_XT")
    ->  WamCode = WamCode0
    ;   rust_wam_lines(WamCode0, Lines0),
        rust_wam_clauses(Lines0, Clauses0),
        maplist(rust_wam_place_clause, Clauses0, Clauses),
        (   Clauses == Clauses0
        ->  WamCode = WamCode0
        ;   append(Clauses, Lines),
            atomic_list_concat(Lines, '\n', WamCode)
        )
    ).

rust_wam_place_clause(Lines0, Lines) :-
    rust_wam_clause_regs(Lines0, _, Xs, Ts),
    max_list([0|Xs], MaxX),
    max_list([-1|Ts], MaxT),
    (   MaxX + MaxT + 1 =< 99
    ->  Lines = Lines0
    ;   maplist(rust_wam_place_line(MaxX), Lines0, Lines)
    ).

%  Only the last operand of an instruction can name a scratch register.
rust_wam_place_line(MaxX, Line0, Line) :-
    rust_wam_line_regs(Line0, Regs),
    (   last(Regs, t(N))
    ->  format(string(Name), "_XT~w", [N]),
        sub_string(Line0, Before, _, After, Name),
        sub_string(Line0, _, After, 0, Rest),
        split_string(Rest, "", " \t", [""])
    ->  sub_string(Line0, 0, Before, _, Head),
        K is MaxX + N + 1,
        format(string(Line), "~wX~w", [Head, K])
    ;   Line = Line0
    ).

rust_wam_lines(WamCode, Lines) :-
    atom_string(WamCode, Str),
    split_string(Str, "\n", "", Lines).

%% rust_wam_clauses(+Lines, -Clauses): the lines clause by clause. A clause
%  starts at a label that is not an if-then-else or disjunction label.
rust_wam_clauses(Lines, Clauses) :-
    rust_wam_clauses(Lines, [], Clauses).

rust_wam_clauses([], Cur, [Clause]) :- reverse(Cur, Clause).
rust_wam_clauses([L|Ls], Cur, Clauses) :-
    (   Cur \== [], rust_wam_clause_label(L)
    ->  reverse(Cur, Clause),
        Clauses = [Clause|Rest],
        rust_wam_clauses(Ls, [L], Rest)
    ;   rust_wam_clauses(Ls, [L|Cur], Clauses)
    ).

rust_wam_clause_label(L) :-
    split_string(L, "", " \t", [T]),
    sub_string(T, _, 1, 0, ":"),
    \+ sub_string(T, _, _, _, " "),
    \+ sub_string(T, 0, _, _, "L_ite_").

%% rust_wam_clause_regs(+Lines, -As, -Xs, -Ts): the numbers of the A, X and
%  `_XT` registers the lines name.
rust_wam_clause_regs(Lines, As, Xs, Ts) :-
    maplist(rust_wam_line_regs, Lines, Rss),
    append(Rss, Rs),
    findall(N, member(a(N), Rs), As0), sort(As0, As),
    findall(N, member(x(N), Rs), Xs0), sort(Xs0, Xs),
    findall(N, member(t(N), Rs), Ts0), sort(Ts0, Ts).

%% rust_wam_goal_arity(+Line, -N) is semidet: Line calls a predicate or a
%  builtin with N arguments.
rust_wam_goal_arity(Line, N) :-
    rust_wam_line_tokens(Line, [Op|Args]),
    (   memberchk(Op, ["call", "builtin_call", "call_foreign"])
    ->  last(Args, NS)
    ;   Op == "execute",
        last(Args, P),
        split_string(P, "/", "", Parts),
        last(Parts, NS)
    ),
    catch(number_string(N, NS), _, fail),
    integer(N).

rust_wam_line_tokens(Line, Toks) :-
    wam_tokenize_line(Line, Toks0),
    maplist(rust_wam_strip_comma, Toks0, Toks1),
    exclude(==(""), Toks1, Toks).

%% rust_wam_line_regs(+Line, -Regs): its A/X/_XT operands, in order. An atom
%  constant can read like a register, so the operands that hold constants,
%  functors, predicate names and labels are left out.
rust_wam_line_regs(Line, Regs) :-
    rust_wam_line_tokens(Line, Toks),
    (   Toks = [Op|Args0],
        rust_wam_reg_operands(Op, Args0, Args)
    ->  findall(R, ( member(A, Args), rust_wam_reg(A, R) ), Regs)
    ;   Regs = []
    ).

rust_wam_strip_comma(T0, T) :-
    (   string_concat(T1, ",", T0) -> T = T1 ; T = T0 ).

rust_wam_reg_operands(Op, [_|Args], Args) :-
    memberchk(Op, ["get_constant", "put_constant", "get_structure",
                   "put_structure", "begin_aggregate"]), !.
rust_wam_reg_operands("par_aggregate", [_, _, _|Args], Args) :- !.
rust_wam_reg_operands(Op, Args, Args) :-
    memberchk(Op, ["get_variable", "get_value", "get_list", "arg",
                   "unify_variable", "unify_value", "put_variable",
                   "put_value", "put_list", "set_variable", "set_value",
                   "end_aggregate"]).

rust_wam_reg(T, R) :-
    string_codes(T, Cs),
    (   Cs = [0'A|Ds] -> R = a(N)
    ;   Cs = [0'X|Ds] -> R = x(N)
    ;   Cs = [0'_, 0'X, 0'T|Ds], R = t(N)
    ),
    Ds \== [],
    forall(member(D, Ds), (D >= 0'0, D =< 0'9)),
    number_codes(N, Ds).
