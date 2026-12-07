:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% WAM Circuit IR — Milestone 2c compound terms / general unification tests.

:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/targets/wam_circuit_target').
:- use_module('../src/unifyweaver/targets/wam_target',
              [compile_predicate_to_wam_items/3]).
:- use_module(library(lists)).
:- use_module(library(plunit)).
:- use_module(library(random)).
:- use_module(library(debug), [assertion/1]).
:- use_module('wam_circuit_nested_oracle.pl', [oracle_run/4]).

% ---------------------------------------------------------------------------
% Fixtures
% ---------------------------------------------------------------------------

:- dynamic user:wcc2_wrap/2, user:wcc2_first/2, user:wcc2_swap/2,
           user:wcc2_nest/1, user:wcc2_mkwrap/1, user:wcc2_callnest/1,
           user:wcc2_pass_y/1, user:wcc2_mid_y/1, user:wcc2_use_y/2,
           user:wcc2_same/2, user:wcc2_mid/1, user:wcc2_deep3/1,
           user:wcc2_sib/1, user:wcc2_id/2, user:wcc2_mk/1,
           user:wcc2_deepfx/1, user:wcc2_dot/1,
           user:wcc2_pf/1, user:wcc2_box/2, user:wcc2_entry/2,
           user:wcc2_s/1, user:wcc2_ycall/1, user:wcc2_mid_s/1,
           user:wcc2_inner_s/1, user:wcc2_ytwo/1,
           user:wcc2_rnd_fact/1, user:wcc2_rnd_goal/1, user:wcc2_rnd_hb/2,
           user:wcc2_probe/2, user:wcc2_probe_deep/2,
           user:wcc2_probe_dealloc/2,
           user:wcc2_needc/2, user:wcc2_argcall/1, user:wcc2_argexec/1,
           user:wcc2_ofuzz_any/1,
           user:wcc_probe_tail/2, user:wcc_dot_oracle/1.

% Callee for hand-written Y-across-call fuzz clauses. One clause, so the
% circuit accepts it. The argument is required to be c: a callee that
% ignores its argument would not catch a flatten that swapped registers.
user:wcc2_ofuzz_any(c).

% Second argument must be c. Argument-register probes pass the inner
% f-argument in A1 and the outer p-argument in A2.
user:wcc2_needc(_, c).
user:wcc2_argcall(p(f(X), Y)) :- user:wcc2_needc(X, Y).
user:wcc2_argexec(p(f(X), Y)) :- user:wcc2_needc(X, Y).

% Dot's callee. Second argument must be c. The reference is
% oracle(p(f(_), Y)) :- wcc_probe_tail(_, Y): p(f(a), c) succeeds
% and p(f(c), a) fails.
user:wcc_probe_tail(_, c).
user:wcc_dot_oracle(p(f(_), Y)) :- user:wcc_probe_tail(_, Y).

user:wcc2_wrap(X, f(X)).
user:wcc2_first([H|_], H).
user:wcc2_swap(p(X, Y), p(Y, X)).
user:wcc2_nest(g(f(a), [b, c])).
user:wcc2_mkwrap(Z) :- wcc2_wrap(a, Z).
user:wcc2_callnest(Z) :- wcc2_swap(p(a, f(b)), Z).
user:wcc2_pass_y(Z) :- wcc2_mid_y(Y), wcc2_use_y(Y, Z).
user:wcc2_mid_y(f(a)).
user:wcc2_use_y(f(a), ok).
user:wcc2_same(X, X).
user:wcc2_mid(p(a, f(b), c)).
user:wcc2_deep3(h(g(f(a)))).
% Shared var first seen nested then reused at outer level (flatten repair).
user:wcc2_sib(p(f(X), X)).
% Body-order quirk from shared wam_target: set_value before set_variable.
user:wcc2_id(X, X).
user:wcc2_mk(Z) :- wcc2_id(p(f(W), W), Z).
% Variable first seen two levels deep, reused at the top level.
user:wcc2_deepfx(p(g(f(X)), X)).
% Nested sibling fresh-X collision: p(f(g(a), h(b)), c).
user:wcc2_pf(p(f(g(a), h(b)), c)).
% Deferred nest reads an X register that a later argument reuses.
% probe(p(X, f(X), Y), Y). The inner unify_value must keep X, not Y.
user:wcc2_probe(p(X, f(X), Y), Y).
% Same reuse, read two levels inside the deferred block.
user:wcc2_probe_deep(p(X, f(g(X)), Y), Y).
% X2 is the inner f-argument and then the outer Y. The read is after
% deallocate. SWI keeps the outer Y.
user:wcc2_probe_dealloc(p(f(_), Y), Y).
% Head variable threaded into a body structure (sharing across the call).
user:wcc2_box(T, T).
user:wcc2_entry(X, Z) :- wcc2_box(pair(X, X), Z).
% Y survives a call, then is placed inside a structure.
user:wcc2_inner_s(a).
user:wcc2_s(Y) :- wcc2_inner_s(Y).
user:wcc2_ycall(Z) :- wcc2_s(Y), wcc2_box(f(Y), Z).
% Two calls, and the caller's Y is nested again on the second.
user:wcc2_mid_s(Y) :- wcc2_inner_s(Y).
user:wcc2_ytwo(Z) :- wcc2_mid_s(Y), wcc2_box(f(Y), W), wcc2_box(g(W), Z).

% Literal '.'/2 compound — must stay distinct from list '[|]'/2.
% Do not write wcc2_dot('.'(a,[])) as a source fact: SWI reads that as
% dict function notation ('.'/3). Assert the '.'/2 term explicitly.
:- Dot =.. ['.', a, []], retractall(user:wcc2_dot(_)), assertz(user:wcc2_dot(Dot)).

% deep2 from control suite — Y-slot regression after call mid2
:- dynamic user:wcc_deep2/1, user:wcc_mid2/1, user:wcc_inner/1,
           user:wcc_pick/2, user:wcc_use/2.
user:wcc_deep2(Z) :- wcc_mid2(Y), wcc_use(Y, Z).
user:wcc_mid2(X) :- wcc_inner(Q), wcc_pick(Q, X).
user:wcc_inner(a).
user:wcc_pick(a, b).
user:wcc_use(b, c).

cmp_opts(Opts) :-
    % Keep max_pdl modest: PDL capacity is covered by a dedicated test.
    Opts = [heap_size(32), deref_k(4), max_env(8), max_pdl(4),
            max_functors(16), max_steps(96)].

small_opts(Opts) :-
    Opts = [heap_size(16), deref_k(4), max_env(4), max_pdl(4),
            max_functors(8), max_steps(64)].

% Heap, PDL and step budget from the term, not the suite defaults.
% Copies=2 is the query structure plus the one the clause builds
% (heap = 2 * term cells + margin). A fact matches the query in place,
% so Copies=1. PDL is term depth + 1.
sized_term_opts(Term, Copies, Opts) :-
    sized_terms_opts([Term], Copies, Opts).

sized_terms_opts(Terms, Copies, Opts) :-
    maplist(term_cells, Terms, CellsL),
    maplist(term_depth, Terms, DepthL),
    max_list(CellsL, Cells),
    max_list(DepthL, Depth),
    Heap is Cells * Copies + 4,
    Pdl is Depth + 1,
    Steps is Cells * 4 + 32,
    Opts = [heap_size(Heap), deref_k(4), max_env(4), max_pdl(Pdl),
            max_functors(8), max_steps(Steps)].

% Write-mode get_structure allocates a STR cell in front of the FUN
% cell. term_cells/2 already counts the FUN and the arguments, so an
% open query needs one extra cell per nested compound. The in-place
% margin of 4 covers four nests; this head has six.
open_write_opts(Term, Opts0, Opts) :-
    term_cells(Term, Cells),
    compound_nodes(Term, 0, Nodes),
    Need is Cells + max(0, Nodes - 1),
    memberchk(heap_size(Heap0), Opts0),
    Heap is max(Heap0, Need),
    (   Heap =:= Heap0
    ->  Opts = Opts0
    ;   selectchk(heap_size(Heap0), Opts0, heap_size(Heap), Opts)
    ).

compound_nodes(A, N, N) :- (var(A) ; atomic(A)), !.
compound_nodes([H|T], N0, N) :- !,
    N1 is N0 + 1,
    compound_nodes(H, N1, N2),
    compound_nodes(T, N2, N).
compound_nodes(A, N0, N) :-
    compound(A), !,
    functor(A, _, Arity),
    N1 is N0 + 1,
    compound_node_args(1, Arity, A, N1, N).

compound_node_args(I, Arity, _, N, N) :- I > Arity, !.
compound_node_args(I, Arity, T, N0, N) :-
    arg(I, T, A),
    compound_nodes(A, N0, N1),
    I1 is I + 1,
    compound_node_args(I1, Arity, T, N1, N).

term_cells(Term, Cells) :-
    write_cells(Term, 0, Extra),
    Cells is Extra + 1.

% A variable or atom is written into a cell the caller already counted.
write_cells(A, N, N) :- (var(A) ; atomic(A)), !.
write_cells([H|T], N0, N) :- !,
    N1 is N0 + 2,
    write_cells(H, N1, N2),
    write_cells(T, N2, N).
write_cells(A, N0, N) :-
    compound(A), !,
    functor(A, _, Arity),
    N1 is N0 + 1 + Arity,
    write_args(1, Arity, A, N1, N).

write_args(I, Arity, _, N, N) :- I > Arity, !.
write_args(I, Arity, T, N0, N) :-
    arg(I, T, A),
    write_cells(A, N0, N1),
    I1 is I + 1,
    write_args(I1, Arity, T, N1, N).

term_depth(T, 0) :- (var(T) ; atomic(T)), !.
term_depth([H|T], D) :- !,
    term_depth(H, DH),
    term_depth(T, DT),
    D is max(DH, DT) + 1.
term_depth(T, D) :-
    compound(T), !,
    functor(T, _, N),
    depth_args(1, N, T, 0, M),
    D is M + 1.

depth_args(I, N, _, M, M) :- I > N, !.
depth_args(I, N, T, M0, M) :-
    arg(I, T, A),
    term_depth(A, DA),
    M1 is max(M0, DA),
    I1 is I + 1,
    depth_args(I1, N, T, M1, M).

case_wall(Label, Opts, Goal) :-
    statistics(walltime, [T0|_]),
    call(Goal),
    statistics(walltime, [T1|_]),
    Ms is T1 - T0,
    memberchk(heap_size(H), Opts),
    memberchk(max_pdl(P), Opts),
    memberchk(max_steps(S), Opts),
    format(user_error, 'case ~w wall_ms=~w heap=~w pdl=~w steps=~w~n',
           [Label, Ms, H, P, S]).

same_text(A, B) :-
    (atom(A) ; string(A)), (atom(B) ; string(B)), !,
    atom_string(A, SA), atom_string(B, SB), SA == SB.
same_text(A, B) :- A == B.

same_item(A, B) :-
    (   (atom(A) ; string(A)), (atom(B) ; string(B))
    ->  same_text(A, B)
    ;   number(A), number(B)
    ->  A =:= B
    ;   is_list(A), is_list(B)
    ->  maplist(same_item, A, B)
    ;   A =.. [F|As], B =.. [F|Bs],
        maplist(same_item, As, Bs)
    ).

items_without_label([label(_)|Is], Is) :- !.
items_without_label(Is, Is).

%% Both inner nests of one f/2 (g/1 and h/1) are live together once
%% flatten has written both heads and before either nest reads them.
%% Those two head registers must differ. Names and the X-bank size
%% are not part of the check.
inner_nest_heads_differ(Flat) :-
    findall(live(G, H), f2_inner_live(Flat, G, H), Lives),
    assertion(Lives = [live(G1, H1), live(G2, H2)]),
    assertion(\+ same_text(G1, H1)),
    assertion(\+ same_text(G2, H2)).

f2_inner_live(Flat, G, H) :-
    append(_, [get_structure(F, _),
               unify_variable(G),
               unify_variable(H),
               get_structure(GFun, GR),
               unify_constant(_),
               get_structure(HFun, HR)
              |_], Flat),
    same_text(F, "f/2"),
    same_text(GFun, "g/1"),
    same_text(HFun, "h/1"),
    same_text(G, GR),
    same_text(H, HR).

:- begin_tests(wam_circuit_compound).

% =====================================================================
% Flatten transformation
% =====================================================================

test(flatten_nest_order) :-
    compile_predicate_to_wam_items(wcc2_nest/1, [], Items0),
    items_without_label(Items0, Items),
    flatten_wam_items(Items, Flat),
    Expect = [
        get_structure("g/2", "A1"),
        unify_variable("X1"),
        unify_variable("X2"),
        get_structure("f/1", "X1"),
        unify_constant("a"),
        get_list("X2"),
        unify_constant("b"),
        unify_variable("X3"),
        get_list("X3"),
        unify_constant("c"),
        unify_constant("[]"),
        proceed
    ],
    assertion(same_item(Flat, Expect)).

test(flatten_mid_arg_nest) :-
    compile_predicate_to_wam_items(wcc2_mid/1, [], Items0),
    items_without_label(Items0, Items),
    flatten_wam_items(Items, Flat),
    Expect = [
        get_structure("p/3", "A1"),
        unify_constant("a"),
        unify_variable("X1"),
        unify_constant("c"),
        get_structure("f/1", "X1"),
        unify_constant("b"),
        proceed
    ],
    assertion(same_item(Flat, Expect)).

test(flatten_three_deep) :-
    compile_predicate_to_wam_items(wcc2_deep3/1, [], Items0),
    items_without_label(Items0, Items),
    flatten_wam_items(Items, Flat),
    Expect = [
        get_structure("h/1", "A1"),
        unify_variable("X1"),
        get_structure("g/1", "X1"),
        unify_variable("X2"),
        get_structure("f/1", "X2"),
        unify_constant("a"),
        proceed
    ],
    assertion(same_item(Flat, Expect)).

% Two sibling f/2 nests each reuse nest-head X2. Flatten makes both
% inner heads live at once. Lowest-free X renaming may reuse any
% non-overlapping X, so this test does not pin register names or the
% X-bank size. It calls the reaching-definition check, requires the
% two live inner-nest heads to differ, and runs the four queries.
test(flatten_sibling_fresh_x_no_collision) :-
    Items = [
        get_structure("p/2", "A1"),
        unify_variable("X1"),
        get_structure("f/2", "X1"),
        unify_variable("X2"),
        get_structure("g/1", "X2"),
        unify_constant("a"),
        unify_variable("X2"),
        get_structure("h/1", "X2"),
        unify_constant("b"),
        unify_variable("X3"),
        get_structure("f/2", "X3"),
        unify_variable("X2"),
        get_structure("g/1", "X2"),
        unify_constant("c"),
        unify_variable("X2"),
        get_structure("h/1", "X2"),
        unify_constant("d"),
        proceed
    ],
    wam_circuit_target:flatten_aligned(Items, Orig, Fixed),
    wam_circuit_target:segment_conflicts(Orig, Fixed, Conflicts),
    assertion(Conflicts == []),
    maplist(wam_circuit_target:iid_core, Fixed, _, Cores),
    wam_circuit_target:untag_logical_vars(Cores, Flat),
    flatten_wam_items(Items, FlatPub),
    assertion(same_item(Flat, FlatPub)),
    inner_nest_heads_differ(Flat),
    % The hand-written items are the collision: each sibling f/2 reuses
    % nest-head X2. Run that program, not the wcc2_pf fact, which never
    % reuses a nest-head register.
    Head = p(f(g(a), h(b)), f(g(c), h(d))),
    WrongInner = p(f(g(a), h(b)), f(g(c), h(b))),
    Swapped = p(f(g(a), h(d)), f(g(c), h(b))),
    sized_terms_opts([Head, WrongInner, Swapped], 1, Opts0),
    open_write_opts(Head, Opts0, Opts),
    case_wall(flatten_sibling_fresh_x, Opts, (
        compile_wam_items_to_circuit(wcc2_flatx/1, Items, Opts, C),
        wam_circuit_run(C, [Head], ok, AnsOk),
        assertion(AnsOk == [Head]),
        wam_circuit_run(C, [WrongInner], fail, _),
        wam_circuit_run(C, [Swapped], fail, _),
        wam_circuit_run(C, [p(_X, _Y)], ok, AnsO),
        assertion(AnsO =@= [Head])
    )).

% Hand-written probe(p(X, f(X), Y), Y) reuses X2 for Y. Flatten used to
% move that write ahead of the f/1 block, so unify_value X2 read Y.
probe_items(Items) :-
    Items = [
        get_structure("p/3", "A1"),
        unify_variable("X2"),
        unify_variable("X3"),
        get_structure("f/1", "X3"),
        unify_value("X2"),
        unify_variable("X2"),
        get_value("X2", "A2"),
        proceed
    ].

probe_deep_items(Items) :-
    Items = [
        get_structure("p/3", "A1"),
        unify_variable("X2"),
        unify_variable("X3"),
        get_structure("f/1", "X3"),
        unify_variable("X4"),
        get_structure("g/1", "X4"),
        unify_value("X2"),
        unify_variable("X2"),
        get_value("X2", "A2"),
        proceed
    ].

test(probe_deferred_read_keeps_x) :-
    probe_items(Items),
    Good = p(a, f(a), c),
    Bad = p(a, f(c), c),
    sized_terms_opts([Good, Bad], 1, Opts0),
    open_write_opts(p(_, f(_), _), Opts0, Opts),
    case_wall(probe_deferred_read, Opts, (
        compile_wam_items_to_circuit(wcc2_probe/2, Items, Opts, C),
        wam_circuit_run(C, [Good, c], ok, AnsOk),
        assertion(AnsOk == [Good, c]),
        assertion(wcc2_probe(Good, c)),
        wam_circuit_run(C, [Bad, c], fail, _),
        assertion(\+ wcc2_probe(Bad, c)),
        wam_circuit_run(C, [p(_, f(_), _), _], ok, AnsO),
        assertion((wcc2_probe(P, Y), AnsO =@= [P, Y]))
    )).

% Same deferred read as probe_deferred_read_keeps_x, but the second X2
% write and the final read are spelled X02. That is the same register
% as X2 once the encoder's parser canonicalizes it.
probe_x02_items(Items) :-
    Items = [
        get_structure("p/3", "A1"),
        unify_variable("X2"),
        unify_variable("X3"),
        get_structure("f/1", "X3"),
        unify_value("X2"),
        unify_variable("X02"),
        get_value("X02", "A2"),
        proceed
    ].

test(probe_x02_spelling_same_register) :-
    probe_x02_items(Items),
    Good = p(a, f(a), c),
    Bad = p(a, f(c), c),
    sized_terms_opts([Good, Bad], 1, Opts0),
    open_write_opts(p(_, f(_), _), Opts0, Opts),
    case_wall(probe_x02_spelling, Opts, (
        compile_wam_items_to_circuit(wcc2_probe_x02/2, Items, Opts, C),
        wam_circuit_run(C, [Good, c], ok, AnsOk),
        assertion(AnsOk == [Good, c]),
        assertion(wcc2_probe(Good, c)),
        wam_circuit_run(C, [Bad, c], fail, _),
        assertion(\+ wcc2_probe(Bad, c))
    )).

test(probe_deep_deferred_read_keeps_x) :-
    probe_deep_items(Items),
    Good = p(a, f(g(a)), c),
    Bad = p(a, f(g(c)), c),
    sized_terms_opts([Good, Bad], 1, Opts0),
    open_write_opts(p(_, f(g(_)), _), Opts0, Opts),
    case_wall(probe_deep_deferred_read, Opts, (
        compile_wam_items_to_circuit(wcc2_probe_deep/2, Items, Opts, C),
        wam_circuit_run(C, [Good, c], ok, AnsOk),
        assertion(AnsOk == [Good, c]),
        assertion(wcc2_probe_deep(Good, c)),
        wam_circuit_run(C, [Bad, c], fail, _),
        assertion(\+ wcc2_probe_deep(Bad, c)),
        wam_circuit_run(C, [p(_, f(g(_)), _), _], ok, AnsO),
        assertion((wcc2_probe_deep(P, Y), AnsO =@= [P, Y]))
    )).

% =====================================================================
% Real-compiler fixtures vs SWI-Prolog
% =====================================================================

test(wrap_ground_and_share) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_wrap/2, Opts, C),
    wam_circuit_run(C, [a, _Y], ok, AnsG),
    assertion(AnsG == [a, f(a)]),
    assertion(wcc2_wrap(a, f(a))),
    wam_circuit_run(C, [_X, _Y2], ok, Ans),
    assertion(Ans =@= [X2, f(X2)]),
    assertion(wcc2_wrap(X2, f(X2))).

test(first_list_head) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_first/2, Opts, C),
    wam_circuit_run(C, [[a, b], _H], ok, Ans),
    assertion(Ans == [[a, b], a]),
    assertion(wcc2_first([a, b], a)).

test(swap_pair) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_swap/2, Opts, C),
    wam_circuit_run(C, [p(a, b), _Z], ok, Ans),
    assertion(Ans == [p(a, b), p(b, a)]),
    assertion(wcc2_swap(p(a, b), p(b, a))).

test(nest_write_read_fail) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_nest/1, Opts, C),
    assertion(same_item(C.instructions, [
        get_structure("g/2", "A1"),
        unify_variable("X1"),
        unify_variable("X2"),
        get_structure("f/1", "X1"),
        unify_constant("a"),
        get_list("X2"),
        unify_constant("b"),
        unify_variable("X3"),
        get_list("X3"),
        unify_constant("c"),
        unify_constant("[]"),
        proceed
    ])),
    wam_circuit_run(C, [_T], ok, AnsW),
    assertion(AnsW == [g(f(a), [b, c])]),
    assertion(wcc2_nest(g(f(a), [b, c]))),
    wam_circuit_run(C, [g(f(a), [b, c])], ok, _),
    wam_circuit_run(C, [g(f(a), [b])], fail, _),
    assertion(\+ wcc2_nest(g(f(a), [b]))).

test(mkwrap_and_callnest_put_bind) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_mkwrap/1, Opts, C1),
    wam_circuit_run(C1, [_Z], ok, Ans1),
    assertion(Ans1 == [f(a)]),
    assertion(wcc2_mkwrap(f(a))),
    compile_predicate_to_circuit(wcc2_callnest/1, Opts, C2),
    wam_circuit_run(C2, [_Z2], ok, Ans2),
    assertion(Ans2 == [p(f(b), a)]),
    assertion(wcc2_callnest(p(f(b), a))).

test(pass_compound_through_y) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_pass_y/1, Opts, C),
    wam_circuit_run(C, [_Z], ok, Ans),
    assertion(Ans == [ok]),
    assertion(wcc2_pass_y(ok)).

test(mid_arg_and_deep3_swi_parity) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_mid/1, Opts, C1),
    wam_circuit_run(C1, [_T], ok, Ans1),
    assertion(Ans1 == [p(a, f(b), c)]),
    assertion(wcc2_mid(p(a, f(b), c))),
    compile_predicate_to_circuit(wcc2_deep3/1, Opts, C2),
    wam_circuit_run(C2, [_U], ok, Ans2),
    assertion(Ans2 == [h(g(f(a)))]),
    assertion(wcc2_deep3(h(g(f(a))))).

% =====================================================================
% Flatten first-occurrence repair (sib / mk / deepfx)
% =====================================================================

test(flatten_sib_variable_value_forms) :-
    compile_predicate_to_wam_items(wcc2_sib/1, [], Items0),
    items_without_label(Items0, Items),
    flatten_wam_items(Items, Flat),
    % After flatten+repair: outer unify_variable X2, then nest's unify_value X2.
    Expect = [
        get_structure("p/2", "A1"),
        unify_variable("X1"),
        unify_variable("X2"),
        get_structure("f/1", "X1"),
        unify_value("X2"),
        proceed
    ],
    assertion(same_item(Flat, Expect)).

test(sib_swi_parity_share) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_sib/1, Opts, C),
    wam_circuit_run(C, [p(f(a), a)], ok, AnsOk),
    assertion(AnsOk == [p(f(a), a)]),
    assertion(wcc2_sib(p(f(a), a))),
    wam_circuit_run(C, [p(f(a), b)], fail, _),
    assertion(\+ wcc2_sib(p(f(a), b))),
    wam_circuit_run(C, [p(f(_Y), c)], ok, AnsY),
    assertion(AnsY == [p(f(c), c)]),
    assertion((wcc2_sib(p(f(Y2), c)), Y2 == c)),
    wam_circuit_run(C, [_T], ok, AnsT),
    assertion(AnsT =@= [p(f(X), X)]),
    assertion((wcc2_sib(T), T =@= p(f(W), W))).

test(mk_body_share_swi_parity) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_mk/1, Opts, C),
    wam_circuit_run(C, [_Z], ok, Ans),
    assertion(Ans =@= [p(f(W), W)]),
    assertion((wcc2_mk(Z), Z =@= p(f(W2), W2))).

test(deepfx_two_level_share) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_deepfx/1, Opts, C),
    wam_circuit_run(C, [p(g(f(a)), a)], ok, AnsOk),
    assertion(AnsOk == [p(g(f(a)), a)]),
    assertion(wcc2_deepfx(p(g(f(a)), a))),
    wam_circuit_run(C, [p(g(f(a)), b)], fail, _),
    wam_circuit_run(C, [_T], ok, AnsT),
    assertion(AnsT =@= [p(g(f(X)), X)]).

test(dot_compound_distinct_from_list) :-
    cmp_opts(Opts),
    Dot =.. ['.', a, []],
    compile_predicate_to_circuit(wcc2_same/2, Opts, CSame),
    % Query load + unify: list [a] must not match literal '.'/2 compound.
    wam_circuit_run(CSame, [[a], Dot], fail, _),
    assertion(\+ ([a] = Dot)),
    compile_predicate_to_circuit(wcc2_dot/1, Opts, CDot),
    wam_circuit_run(CDot, [_D], ok, Ans),
    assertion(Ans == [Dot]),
    assertion(Ans \== [[a]]),
    assertion((wcc2_dot(D), D == Dot, D \== [a])).

% =====================================================================
% Unification / PDL
% =====================================================================

test(same_structure_unify_and_fail) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_same/2, Opts, C),
    wam_circuit_run(C, [f(_, b), f(a, _)], ok, Ans),
    assertion(Ans == [f(a, b), f(a, b)]),
    wam_circuit_run(C, [f(a), g(a)], fail, _),
    wam_circuit_run(C, [f(a), f(a, b)], fail, _).

test(list_get_list_unifies_with_cons_structure) :-
    % first/2 uses get_list; same/2 can unify a list built either way.
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc2_same/2, Opts, C),
    wam_circuit_run(C, [[a, b], '[|]'(a, '[|]'(b, []))], ok, _).

test(pdl_capacity_one_incomplete_two_ok) :-
    % Unify two separately built copies of f(g(a),b): needs rem>1 push
    % so max_pdl(1) overflows; max_pdl(2) succeeds.
    Term = f(g(a), b),
    Opts1 = [heap_size(64), deref_k(4), max_pdl(1), max_steps(64)],
    compile_predicate_to_circuit(wcc2_same/2, Opts1, C1),
    copy_term(Term, TermA), copy_term(Term, TermB),
    wam_circuit_run(C1, [TermA, TermB], St1, _),
    assertion(St1 == incomplete),
    Opts2 = [heap_size(64), deref_k(4), max_pdl(2), max_steps(64)],
    compile_predicate_to_circuit(wcc2_same/2, Opts2, C2),
    copy_term(Term, TermC), copy_term(Term, TermD),
    wam_circuit_run(C2, [TermC, TermD], St2, Ans2),
    assertion(St2 == ok),
    assertion(Ans2 == [Term, Term]).

test(heap_overflow_write_incomplete_unchanged) :-
    % Tiny heap: building f/1 needs STR+FUN+arg.
    Opts = [heap_size(2), deref_k(4), max_steps(16), max_pdl(4)],
    compile_predicate_to_circuit(wcc2_wrap/2, Opts, C),
    wam_circuit_run(C, [a, _Y], St, _),
    assertion(St == incomplete).

% =====================================================================
% Direct Y-slot regression (deep2 after call mid2)
% =====================================================================

test(deep2_y_slot_after_call_mid2) :-
    cmp_opts(Opts),
    compile_predicate_to_circuit(wcc_deep2/1, Opts, C),
    cir_op_call(OCall),
    once(nth0(CallP, C.code_op, OCall)),
    AfterCall is CallP + 1,
    setup_deep2_state(C, S0),
    once(step_until_p(C, S0, AfterCall, 96, SDone)),
    cir_get_wire(SDone, p, AfterCall),
    cir_get_wire(SDone, fail, 0),
    cir_get_wire(SDone, incomplete, 0),
    % deep2's Y1 (first permanent) holds mid2's result: constant b.
    cir_get_wire(SDone, e, E),
    cir_get_wire(SDone, env_top, Top),
    assertion(E < Top),
    MaxY = C.config.max_y,
    Idx is E * MaxY + 0,
    cir_get_table(SDone, env_y_tag, YT),
    cir_get_table(SDone, env_y_val, YV),
    nth0(Idx, YT, Tag),
    nth0(Idx, YV, Val),
    assertion(cir_tag_ref(Tag)),
    once(deref_to_const(SDone, Val, C.constants, b)).

setup_deep2_state(C, State) :-
    cir_init_state(C.decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    cir_tag_ref(REF),
    cir_decl_table(C.decls, heap_tag, H, _),
    length(HTags0, H), maplist(=(0), HTags0),
    length(HVals0, H), maplist(=(0), HVals0),
    nth0(0, HTags0, _, HT), nth0(0, HTags1, REF, HT),
    nth0(0, HVals0, _, HV), nth0(0, HVals1, 0, HV),
    cir_set_table(S1, heap_tag, HTags1, S2),
    cir_set_table(S2, heap_val, HVals1, S3),
    cir_set_wire(S3, heap_top, 1, S4),
    cir_decl_table(C.decls, reg_tag, RA, _),
    length(RTags0, RA), maplist(=(0), RTags0),
    length(RVals0, RA), maplist(=(0), RVals0),
    nth0(0, RTags0, _, RT), nth0(0, RTags1, REF, RT),
    nth0(0, RVals0, _, RV), nth0(0, RVals1, 0, RV),
    cir_set_table(S4, reg_tag, RTags1, S5),
    cir_set_table(S5, reg_val, RVals1, S6),
    cir_set_table(S6, code_op, C.code_op, S7),
    cir_set_table(S7, code_a1, C.code_a1, S8),
    cir_set_table(S8, code_a2, C.code_a2, S9),
    (   get_dict(functor_arity, C, FA)
    ->  cir_set_table(S9, functor_arity, FA, S10)
    ;   S10 = S9
    ),
    cir_set_wire(S10, p, 0, S11),
    cir_set_wire(S11, done, 0, S12),
    cir_set_wire(S12, cp, C.code_len, S13),
    cir_set_wire(S13, e, C.config.max_env, S14),
    cir_set_wire(S14, env_top, 0, S15),
    State = S15.put(deref_k, C.config.deref_k).

step_until_p(C, S0, TargetP, Left, S) :-
    cir_get_wire(S0, p, P),
    cir_get_wire(S0, fail, Fail),
    cir_get_wire(S0, incomplete, Inc),
    cir_get_wire(S0, done, Done),
    (   Fail =:= 1 -> S = S0
    ;   Inc =:= 1 -> S = S0
    ;   Done =:= 1 -> S = S0
    ;   P =:= TargetP -> S = S0
    ;   Left =< 0 -> S = S0
    ;   cir_run_step_ops(C.decls, C.compiled_ops, S0, S1),
        Left1 is Left - 1,
        step_until_p(C, S1, TargetP, Left1, S)
    ),
    !.

deref_to_const(S, Addr, Consts, Atom) :-
    cir_get_table(S, heap_tag, Ts),
    cir_get_table(S, heap_val, Vs),
    nth0(Addr, Ts, T),
    nth0(Addr, Vs, V),
    (   cir_tag_ref(T), V =\= Addr
    ->  deref_to_const(S, V, Consts, Atom)
    ;   cir_tag_con(T),
        member(Atom0-V, Consts),
        Atom0 == Atom
    ).

% =====================================================================
% Randomized step parity with STR/LIS/FUN + PDL
% =====================================================================

test(randomized_compound_step_parity, [true(NTrials =:= 40)]) :-
    set_random(seed(9102)),
    NTrials = 40,
    forall(between(1, NTrials, _), random_compound_step_trial).

random_compound_step_trial :-
    ( random(2) =:= 0 -> K = 4 ; K = 8 ),
    H is 8 + random(4),
    R is 2 + random(2),
    CodeLen is 2 + random(3),
    MaxImm = 32,
    cir_step_decls(H, R, R, CodeLen, MaxImm, 4, 2, 8, 8, Decls),
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    State0 = S1.put(deref_k, K),
    random_fill_compound_heap(State0, H, S2),
    random_code_compound(CodeLen, R, Op, A1, A2),
    cir_set_table(S2, code_op, Op, S3),
    cir_set_table(S3, code_a1, A1, S4),
    cir_set_table(S4, code_a2, A2, S5),
    % Install trivial functor_arity
    cir_decl_table(Decls, functor_arity, MF, _),
    length(FA, MF), maplist(=(1), FA),
    cir_set_table(S5, functor_arity, FA, S6),
    Halt is random(5),
    (   Halt =:= 0 -> cir_set_wire(S6, fail, 1, S7), S7a = S7.put(status, fail)
    ;   Halt =:= 1 -> cir_set_wire(S6, incomplete, 1, S7), S7a = S7.put(status, incomplete)
    ;   Halt =:= 2 -> cir_set_wire(S6, done, 1, S7), S7a = S7
    ;   S7a = S6
    ),
    P is random(CodeLen),
    cir_set_wire(S7a, p, P, S8),
    Config = config{decls: Decls, deref_k: K, heap_size: H, reg_size: R,
                    compounds: 1},
    cir_lower_step(Config, CodeLen, Ops),
    cir_compile_ops(Decls, Ops, Compiled),
    cir_run_step_ops(Decls, Compiled, S8, CirS),
    ref_wam_step(S8, RefS, _),
    assertion(states_equal_compound(CirS, RefS)).

random_fill_compound_heap(S0, H, S) :-
    HT is 1 + random(H),
    cir_get_table(S0, heap_tag, T0),
    cir_get_table(S0, heap_val, V0),
    fill_heap(0, H, HT, T0, V0, T, V),
    cir_set_table(S0, heap_tag, T, S1),
    cir_set_table(S1, heap_val, V, S2),
    cir_set_wire(S2, heap_top, HT, S3),
    SP is random(HT),
    cir_set_wire(S3, struct_ptr, SP, S4),
    % Maybe seed one PDL entry. cir_set_table requires full-width lists.
    (   random(3) =:= 0, HT >= 2
    ->  cir_get_table(S4, pdl_a1, A1s0),
        cir_get_table(S4, pdl_a2, A2s0),
        cir_get_table(S4, pdl_rem, Rems0),
        cir_list_replace(A1s0, 0, 0, A1s),
        cir_list_replace(A2s0, 0, 1, A2s),
        cir_list_replace(Rems0, 0, 1, Rems),
        cir_set_table(S4, pdl_a1, A1s, S5),
        cir_set_table(S5, pdl_a2, A2s, S6),
        cir_set_table(S6, pdl_rem, Rems, S7),
        cir_set_wire(S7, pdl_top, 1, S)
    ;   S = S4
    ).

fill_heap(I, H, _, T, V, T, V) :- I >= H, !.
fill_heap(I, H, HT, T0, V0, T, V) :-
    Kind is random(6),
    (   Kind =:= 0 -> Tag = 0, Val = I
    ;   Kind =:= 1 -> Tag = 0, Val is random(max(1, HT))
    ;   Kind =:= 2 -> Tag = 1, Val is 1 + random(5)
    ;   Kind =:= 3 -> Tag = 2, Val is random(max(1, HT))  % STR
    ;   Kind =:= 4 -> Tag = 3, Val is random(max(1, HT))  % LIS
    ;   Tag = 4, Val is 1 + random(3)                     % FUN
    ),
    cir_list_replace(T0, I, Tag, T1),
    cir_list_replace(V0, I, Val, V1),
    I1 is I + 1,
    fill_heap(I1, H, HT, T1, V1, T, V).

cir_list_replace([_|T], 0, V, [V|T]) :- !.
cir_list_replace([H|T], I, V, [H|T2]) :-
    I > 0, I1 is I - 1,
    cir_list_replace(T, I1, V, T2).

random_code_compound(CodeLen, R, Op, A1, A2) :-
    length(Op, CodeLen), length(A1, CodeLen), length(A2, CodeLen),
    maplist(random_one_instr(R), Op, A1, A2).

random_one_instr(R, Op, A1, A2) :-
    cir_reg_x_base(XB),
    Kind is random(10),
    (   Kind =:= 0 -> cir_op_get_constant(Op), A1 is 1+random(5), A2 is random(R)
    ;   Kind =:= 1 -> cir_op_proceed(Op), A1=0, A2=0
    ;   Kind =:= 2 -> cir_op_unify_value(Op), A1 is random(R), A2=0
    ;   Kind =:= 3 -> cir_op_get_structure(Op), A1 is 1+random(3), A2 is random(R)
    ;   Kind =:= 4 -> cir_op_get_list(Op), A1 is random(R), A2=0
    ;   Kind =:= 5 -> cir_op_put_structure(Op), A1 is 1+random(3),
                      (random(2)=:=0 -> A2 is XB+random(R) ; A2 is random(R))
    ;   Kind =:= 6 -> cir_op_put_list(Op),
                      (random(2)=:=0 -> A1 is XB+random(R) ; A1 is random(R)), A2=0
    ;   Kind =:= 7 -> cir_op_unify_variable(Op), A1 is XB+random(R), A2=0
    ;   Kind =:= 8 -> cir_op_set_variable(Op), A1 is XB+random(R), A2=0
    ;   cir_op_set_constant(Op), A1 is 1+random(5), A2=0
    ).

states_equal_compound(A, B) :-
    cir_get_status(A, St), cir_get_status(B, St),
    forall(member(W, [fail, incomplete, done, p, heap_top, struct_ptr,
                      mode_read, pdl_top, cp, e, env_top]),
           (   (cir_get_wire(A, W, VA), cir_get_wire(B, W, VB))
           ->  VA =:= VB
           ;   true
           )),
    forall(member(T, [heap_tag, heap_val, reg_tag, reg_val, pdl_a1, pdl_a2, pdl_rem]),
           (   (cir_get_table(A, T, TA), cir_get_table(B, T, TB))
           ->  TA == TB
           ;   true
           )).

test(pf_nested_sibling_accept_c_reject_h) :-
    Good = p(f(g(a), h(b)), c),
    Bad = p(f(g(a), h(b)), h(b)),
    sized_terms_opts([Good, Bad], 1, Opts),
    case_wall(pf_nested_sibling, Opts, (
        compile_predicate_to_circuit(wcc2_pf/1, Opts, C),
        wam_circuit_run(C, [Good], ok, AnsG),
        assertion(AnsG == [Good]),
        assertion(wcc2_pf(Good)),
        wam_circuit_run(C, [Bad], fail, _),
        assertion(\+ wcc2_pf(Bad)),
        wam_circuit_run(C, [_T], ok, AnsO),
        assertion(AnsO =@= [Good]),
        assertion((wcc2_pf(T), T =@= Good))
    )).

test(entry_head_body_share) :-
    sized_terms_opts([pair(a, a), pair(a, b), pair(b, b)], 2, Opts),
    case_wall(entry_head_body, Opts, (
        compile_predicate_to_circuit(wcc2_entry/2, Opts, C),
        wam_circuit_run(C, [a, _Z], ok, AnsG),
        assertion(AnsG == [a, pair(a, a)]),
        assertion(wcc2_entry(a, pair(a, a))),
        wam_circuit_run(C, [_X, _Z2], ok, AnsO),
        assertion(AnsO =@= [X, pair(X, X)]),
        assertion((wcc2_entry(X2, Z2), Z2 =@= pair(X2, X2))),
        wam_circuit_run(C, [a, pair(a, b)], fail, _),
        assertion(\+ wcc2_entry(a, pair(a, b))),
        wam_circuit_run(C, [a, pair(b, b)], fail, _),
        assertion(\+ wcc2_entry(a, pair(b, b)))
    )).

test(ycall_y_after_call_and_two_call_nest) :-
    sized_term_opts(f(a), 2, Opts1),
    case_wall(ycall, Opts1, (
        compile_predicate_to_circuit(wcc2_ycall/1, Opts1, C1),
        wam_circuit_run(C1, [_Z], ok, Ans1),
        assertion(Ans1 == [f(a)]),
        assertion(wcc2_ycall(f(a)))
    )),
    sized_term_opts(g(f(a)), 2, Opts2),
    case_wall(ytwo, Opts2, (
        compile_predicate_to_circuit(wcc2_ytwo/1, Opts2, C2),
        wam_circuit_run(C2, [_Z2], ok, Ans2),
        assertion(Ans2 == [g(f(a))]),
        assertion(wcc2_ytwo(g(f(a))))
    )).

% X written inside the clause is still that X after deallocate.
% SWI accepts [p(f(a),c), c] and rejects [p(f(a),c), a].
test(probe_x_survives_deallocate) :-
    Items = [
        allocate,
        get_structure("p/2", "A1"),
        unify_variable("X1"),
        get_structure("f/1", "X1"),
        unify_variable("X2"),
        unify_variable("X2"),
        deallocate,
        get_value("X2", "A2"),
        proceed
    ],
    Good = p(f(a), c),
    Bad = p(f(a), c),
    sized_terms_opts([Good, Bad], 1, Opts0),
    open_write_opts(p(f(_), _), Opts0, Opts),
    case_wall(probe_x_survives_deallocate, Opts, (
        compile_wam_items_to_circuit(wcc2_probe_dealloc/2, Items, Opts, C),
        wam_circuit_run(C, [Good, c], ok, AnsOk),
        assertion(AnsOk == [Good, c]),
        assertion(wcc2_probe_dealloc(Good, c)),
        wam_circuit_run(C, [Bad, a], fail, _),
        assertion(\+ wcc2_probe_dealloc(Bad, a))
    )).

% Dot's argument-register probes. The callee requires c in its second
% argument. Original order puts the inner f-argument in A1 and the outer
% p-argument in A2, then calls. SWI accepts p(f(a), c) and rejects
% p(f(c), a). The execute list is the tail-call form of the same setup.
arg_call_items(Items) :-
    Items = [
        allocate,
        get_structure("p/2", "A1"),
        unify_variable("X1"),
        get_structure("f/1", "X1"),
        unify_variable("X2"),
        unify_variable("X3"),
        put_value("X2", "A1"),
        put_value("X3", "A2"),
        call("wcc2_needc/2", "2"),
        deallocate,
        proceed
    ].

arg_exec_items(Items) :-
    Items = [
        allocate,
        get_structure("p/2", "A1"),
        unify_variable("X1"),
        get_structure("f/1", "X1"),
        unify_variable("X2"),
        unify_variable("X3"),
        put_value("X2", "A1"),
        put_value("X3", "A2"),
        deallocate,
        execute("wcc2_needc/2")
    ].

arg_probe_opts(Opts) :-
    Good = p(f(a), c),
    Bad = p(f(c), a),
    sized_terms_opts([Good, Bad], 1, Opts0),
    open_write_opts(p(f(_), _), Opts0, Opts1),
    memberchk(max_steps(S0), Opts1),
    S is max(S0, 1024),
    selectchk(max_steps(S0), Opts1, max_steps(S), Opts).

test(probe_call_reads_arguments) :-
    arg_call_items(Items),
    arg_probe_opts(Opts),
    Good = p(f(a), c),
    Bad = p(f(c), a),
    case_wall(probe_call_reads_arguments, Opts, (
        compile_wam_items_to_circuit(wcc2_argcall/1, Items, Opts, C),
        wam_circuit_run(C, [Good], ok, AnsOk),
        assertion(AnsOk == [Good]),
        assertion(wcc2_argcall(Good)),
        wam_circuit_run(C, [Bad], fail, _),
        assertion(\+ wcc2_argcall(Bad)),
        wam_circuit_run(C, [p(f(_), _)], ok, AnsO),
        assertion(AnsO =@= [p(f(_), c)])
    )).

test(probe_execute_reads_arguments) :-
    arg_exec_items(Items),
    arg_probe_opts(Opts),
    Good = p(f(a), c),
    Bad = p(f(c), a),
    case_wall(probe_execute_reads_arguments, Opts, (
        compile_wam_items_to_circuit(wcc2_argexec/1, Items, Opts, C),
        wam_circuit_run(C, [Good], ok, AnsOk),
        assertion(AnsOk == [Good]),
        assertion(wcc2_argexec(Good)),
        wam_circuit_run(C, [Bad], fail, _),
        assertion(\+ wcc2_argexec(Bad)),
        wam_circuit_run(C, [p(f(_), _)], ok, AnsO),
        assertion(AnsO =@= [p(f(_), c)])
    )).

% Dot's exact probes. Both argument writes are unify_variable(A2): the
% inner one is f's argument, the outer one is Y. Flatten moves f's write
% after Y's write, so the call would read f's argument. Argument
% registers are not renamed, so compilation is rejected. The error names
% the execute or the call, and A2. SWI still accepts p(f(a), c) and
% rejects p(f(c), a). The lists above (put_value of distinct X registers)
% are a different program and stay as the acceptance cases.
dot_probe_opts(Opts) :-
    Opts = [heap_size(12), deref_k(4), max_env(2), max_pdl(2),
            max_functors(4), max_steps(30)].

test(dot_probe_execute_rejects_a2,
     [throws(error(wam_circuit_unsupported(
                       execute("wcc_probe_tail/2"), "A2"), _))]) :-
    assertion(user:wcc_dot_oracle(p(f(a), c))),
    assertion(\+ user:wcc_dot_oracle(p(f(c), a))),
    dot_probe_opts(Opts),
    compile_wam_items_to_circuit(wcc_dot_probe/1,
        [get_structure("p/2", "A1"),
         unify_variable("X1"),
         get_structure("f/1", "X1"),
         unify_variable("A2"),
         unify_variable("A2"),
         execute("wcc_probe_tail/2")],
        Opts, _).

test(dot_probe_call_rejects_a2,
     [throws(error(wam_circuit_unsupported(
                       call("wcc_probe_tail/2", "2"), "A2"), _))]) :-
    assertion(user:wcc_dot_oracle(p(f(a), c))),
    assertion(\+ user:wcc_dot_oracle(p(f(c), a))),
    dot_probe_opts(Opts),
    compile_wam_items_to_circuit(wcc_dot_probe/1,
        [allocate,
         get_structure("p/2", "A1"),
         unify_variable("X1"),
         get_structure("f/1", "X1"),
         unify_variable("A2"),
         unify_variable("A2"),
         call("wcc_probe_tail/2", "2"),
         deallocate,
         proceed],
        Opts, _).

% Same ordinary-call list with the arity operand changed from "2" to
% "1". The callee is still wcc_probe_tail/2. The read check uses that
% declared arity. The mismatched operand is rejected on its own, naming
% the call and both counts, and is not used as the read count.
test(dot_probe_call_arity_operand_rejected,
     [throws(error(wam_circuit_unsupported(
                       call("wcc_probe_tail/2", "1"), arity(2, 1)), _))]) :-
    dot_probe_opts(Opts),
    compile_wam_items_to_circuit(wcc_dot_probe/1,
        [allocate,
         get_structure("p/2", "A1"),
         unify_variable("X1"),
         get_structure("f/1", "X1"),
         unify_variable("A2"),
         unify_variable("A2"),
         call("wcc_probe_tail/2", "1"),
         deallocate,
         proceed],
        Opts, _).

% Flatten moves the nested put_structure(f/1, A2) past the later
% set_variable(A2), so the call's read of A2 sees a different write.
% Argument registers are not renamed.
test(call_arg_writer_reorder_rejected,
     [throws(error(wam_circuit_unsupported(
                       execute("wcc2_needc/2"), "A2"), _))]) :-
    compile_wam_items_to_circuit(wcc2_arg_reorder/1,
        [put_structure("p/2", "X1"),
         set_variable("A2"),
         put_structure("f/1", "A2"),
         set_constant("a"),
         set_variable("A2"),
         put_value("X1", "A1"),
         execute("wcc2_needc/2")],
        [heap_size(8), deref_k(2), max_env(2), max_pdl(2), max_steps(32)],
        _).

% Dot's probe with every X2 turned into Y1, inside allocate/deallocate.
% Y is a clause slot, not an X temporary: flattening must not rename it.
% The deferred unify_value(Y1) would see the later write of Y1, so this
% is rejected at compile time and produces no answer.
test(probe_y1_reorder_rejected,
     [throws(error(wam_circuit_unsupported(unify_value("Y1"), "Y1"), _))]) :-
    Items = [
        allocate,
        get_structure("p/3", "A1"),
        unify_variable("Y1"),
        unify_variable("X3"),
        get_structure("f/1", "X3"),
        unify_value("Y1"),
        unify_variable("Y1"),
        get_value("Y1", "A2"),
        deallocate,
        proceed
    ],
    compile_wam_items_to_circuit(wcc2_probe_y/2, Items,
        [heap_size(8), deref_k(2), max_env(4), max_pdl(2),
         max_functors(4), max_steps(16)], _).

% Register banks: A1..A128 encode as 0..127, X1..X128 as 128..255,
% Y as 256+index. Crossing the bank is a compile-time error.
test(x128_flat_keeps_register) :-
    Items = [
        allocate,
        put_constant("a", "X128"),
        put_constant("b", "X1"),
        get_variable("Y1", "A2"),
        put_constant("c", "X1"),
        get_value("X1", "A1"),
        get_constant("d", "Y1"),
        deallocate,
        proceed
    ],
    Opts = [heap_size(8), deref_k(4), max_env(4), max_pdl(4),
            max_functors(4), max_steps(64)],
    case_wall(x128_flat_keeps_register, Opts, (
        compile_wam_items_to_circuit(wcc2_x128/2, Items, Opts, C),
        get_dict(instructions, C, Ins),
        assertion(memberchk(put_constant("c", "X1"), Ins)),
        assertion(memberchk(put_constant("a", "X128"), Ins)),
        assertion(memberchk(get_constant("d", "Y1"), Ins)),
        wam_circuit_run(C, [c, d], ok, Ans),
        assertion(Ans == [c, d])
    )).

test(x129_exceeds_x_bank,
     [throws(error(wam_circuit_unsupported(
                       bank_limit(put_constant("a", "X129"), "X129", 128),
                       "X129"), _))]) :-
    compile_wam_items_to_circuit(wcc2_x129/0,
        [put_constant("a", "X129"), proceed],
        [heap_size(4), deref_k(2), max_pdl(1), max_steps(8)], _).

test(a128_in_bank) :-
    Items = [
        get_constant("a", "A1"),
        put_constant("b", "A128"),
        get_constant("b", "A128"),
        proceed
    ],
    Opts = [heap_size(4), deref_k(2), max_env(2), max_pdl(1),
            max_functors(4), max_steps(16)],
    case_wall(a128_in_bank, Opts, (
        compile_wam_items_to_circuit(wcc2_a128/1, Items, Opts, C),
        wam_circuit_run(C, [a], ok, Ans),
        assertion(Ans == [a])
    )).

test(a129_exceeds_a_bank,
     [throws(error(wam_circuit_unsupported(
                       bank_limit(put_constant("a", "A129"), "A129", 128),
                       "A129"), _))]) :-
    compile_wam_items_to_circuit(wcc2_a129/0,
        [put_constant("a", "A129"), proceed],
        [heap_size(4), deref_k(2), max_pdl(1), max_steps(8)], _).

test(y_beyond_max_y_rejected,
     [throws(error(wam_circuit_unsupported(
                       bank_limit(get_variable("Y2", "A1"), "Y2", 1),
                       "Y2"), _))]) :-
    compile_wam_items_to_circuit(wcc2_ycap/1,
        [allocate, get_variable("Y2", "A1"), deallocate, proceed],
        [heap_size(4), max_y(1), deref_k(2), max_pdl(1), max_steps(8)], _).

% Y is a frame slot. After deallocate this clause has no live frame, so
% the trailing get_value(Y2) is rejected. Seed 20261207 produced this
% shape; it is not a runtime disagreement.
test(y_after_deallocate_rejected,
     [throws(error(wam_circuit_unsupported(
                       get_value("Y2", "A2"), "Y2"), _))]) :-
    compile_wam_items_to_circuit(wcc2_y_after_dealloc/2,
        [allocate, get_variable("Y2", "A1"), deallocate,
         get_value("Y2", "A2"), proceed],
        [heap_size(4), deref_k(2), max_env(4), max_pdl(1), max_steps(16)], _).

% Nested-term parity vs SWI-Prolog.
% CI compiles four small programs: a sibling-shared fact, a depth-4
% nested fact, a nested term passed through a calling rule, and a
% head/body goal that reuses one variable in both sibling subtrees.
% CI checks the term itself on every program. Open-variable read-back
% (=@=) runs on the sibling-shared fact. A mutated functor must fail
% on the two facts, where get_structure rejects it on the first
% instruction. The calling-rule cases do not repeat that circuit
% failure: the rule builds the body before unifying, so a mismatch
% costs the same as a success (~10s). SWI still rejects those mutants.
% WAM_CIRCUIT_RANDOM_TERMS=1 runs the open query and the circuit
% failure on the generated terms too. The CI step does not set it.
%
test(randomized_nested_term_parity) :-
    statistics(walltime, [T0|_]),
    (   getenv('WAM_CIRCUIT_RANDOM_TERMS', '1')
    ->  Mode = generated, NTerms = 5,
        generated_nested_cases(Sib, Nested, Extra, GoalTerm),
        check_rnd_fact(Sib, yes, M1),
        check_rnd_fact(Nested, yes, M2),
        check_rnd_fact(Extra, yes, M3),
        check_rnd_goal_term(GoalTerm, yes, yes, GoalM),
        HbFail = yes,
        Ms = [M1, M2, M3, GoalM]
    ;   Mode = fixed, NTerms = 4,
        fixed_nested_cases(Sib, Nested, GoalTerm),
        check_rnd_fact(Sib, yes, M1),
        check_rnd_fact(Nested, no, M2),
        check_rnd_goal_term(GoalTerm, no, no, GoalM),
        HbFail = no,
        Ms = [M1, M2, GoalM]
    ),
    check_rnd_hb(HbFail, HbM),
    sum_list([HbM|Ms], Mismatches),
    statistics(walltime, [T1|_]),
    Wall is T1 - T0,
    format(user_error,
           'randomized_nested_term_parity mode=~w terms=~w mismatches=~w wall_ms=~w~n',
           [Mode, NTerms, Mismatches, Wall]),
    assertion(Mismatches =:= 0).

% Sibling variable, a depth-4 nested fact, and a smaller nested term
% for the calling rule (two heap copies of the depth-4 term would
% widen the step net).
fixed_nested_cases(Sib, Nested, Goal) :-
    Sib = p(f(g(Sx), h(Sx)), c),
    Nested = p(f(g(h(a)), b), c),
    Goal = f(g(a), b).

% Seeded generator: sibling fact, two random nested facts, and the
% first random term again as a goal argument. Not used by CI.
generated_nested_cases(Sib, R1, R2, R1) :-
    set_random(seed(424242)),
    Sib = p(f(g(Sx), h(Sx)), c),
    gen_term(4, [], 4, _, R1),
    gen_term(4, [], 4, _, R2).

check_rnd_fact(Term, Open, M) :-
    statistics(walltime, [T0|_]),
    retractall(user:wcc2_rnd_fact(_)),
    assertz(user:wcc2_rnd_fact(Term)),
    sized_term_opts(Term, 1, Opts),
    compile_predicate_to_circuit(wcc2_rnd_fact/1, Opts, C),
    copy_term(Term, Q),
    (   wam_circuit_run(C, [Q], ok, Ans),
        Ans =@= [Term],
        copy_term(Term, SWI),
        call(user:wcc2_rnd_fact(SWI)),
        Ans =@= [SWI],
        (   Open == yes
        ->  wam_circuit_run(C, [_Open], ok, AnsO),
            AnsO =@= [Term]
        ;   true
        ),
        copy_term(Term, Mut0),
        mutate_root(Mut0, Mut),
        wam_circuit_run(C, [Mut], fail, _),
        \+ call(user:wcc2_rnd_fact(Mut))
    ->  M = 0
    ;   format(user_error, 'mismatch fact ~q~n', [Term]),
        M = 1
    ),
    statistics(walltime, [T1|_]),
    Ms is T1 - T0,
    memberchk(heap_size(H), Opts),
    memberchk(max_pdl(P), Opts),
    format(user_error, 'case rnd_fact wall_ms=~w heap=~w pdl=~w ~q~n',
           [Ms, H, P, Term]).

% Goal argument is the nested term inside id/2. One circuit: the query
% copy and the body structure share the heap, so Copies=2.
check_rnd_goal_term(Term, Open, Fail, M) :-
    statistics(walltime, [T0|_]),
    retractall(user:wcc2_rnd_goal(_)),
    assertz((user:wcc2_rnd_goal(Z) :- user:wcc2_id(Term, Z))),
    sized_term_opts(Term, 2, Opts),
    compile_predicate_to_circuit(wcc2_rnd_goal/1, Opts, C),
    copy_term(Term, Q),
    (   wam_circuit_run(C, [Q], ok, Ans),
        Ans =@= [Term],
        copy_term(Term, SWI),
        call(user:wcc2_rnd_goal(SWI)),
        Ans =@= [SWI],
        (   Open == yes
        ->  wam_circuit_run(C, [_Open], ok, AnsO),
            AnsO =@= [Term]
        ;   true
        ),
        copy_term(Term, Mut0),
        mutate_root(Mut0, Mut),
        (   Fail == yes
        ->  wam_circuit_run(C, [Mut], fail, _)
        ;   true
        ),
        \+ call(user:wcc2_rnd_goal(Mut))
    ->  M = 0
    ;   format(user_error, 'mismatch goal ~q~n', [Term]),
        M = 1
    ),
    statistics(walltime, [T1|_]),
    Ms is T1 - T0,
    memberchk(heap_size(H), Opts),
    memberchk(max_pdl(P), Opts),
    format(user_error, 'case rnd_goal wall_ms=~w heap=~w pdl=~w ~q~n',
           [Ms, H, P, Term]).

% Same variable in both sibling subtrees, and across the head/body call.
% The failing query is a different functor, not a second full copy of
% the structure: two copies of this term push the heap into the slow
% circuit size this test is avoiding.
check_rnd_hb(Fail, M) :-
    statistics(walltime, [T0|_]),
    retractall(user:wcc2_rnd_hb(_, _)),
    assertz((user:wcc2_rnd_hb(X, Z) :-
                 user:wcc2_id(f(g(X), h(X)), Z))),
    Body = f(g(_), h(_)),
    sized_term_opts(Body, 2, Opts),
    compile_predicate_to_circuit(wcc2_rnd_hb/2, Opts, C),
    (   wam_circuit_run(C, [a, _Z], ok, AnsG),
        AnsG == [a, f(g(a), h(a))],
        wcc2_rnd_hb(a, f(g(a), h(a))),
        (wcc2_rnd_hb(X2, Z2), Z2 =@= f(g(X2), h(X2))),
        (   Fail == yes
        ->  wam_circuit_run(C, [a, c], fail, _)
        ;   true
        ),
        \+ wcc2_rnd_hb(a, c)
    ->  M = 0
    ;   format(user_error, 'mismatch head/body~n', []),
        M = 1
    ),
    statistics(walltime, [T1|_]),
    Ms is T1 - T0,
    memberchk(heap_size(H), Opts),
    memberchk(max_pdl(P), Opts),
    format(user_error, 'case rnd_head_body wall_ms=~w heap=~w pdl=~w~n',
           [Ms, H, P]).

rnd_fun(F) :-
    N is random(4),
    nth0(N, [f, g, h, p], F).

rnd_leaf(Vars, Term) :-
    (   Vars \== [], random(3) =:= 0
    ->  length(Vars, L), I is random(L), nth0(I, Vars, Term)
    ;   N is random(4), nth0(N, [a, b, c, d], Term)
    ).

gen_term(D, Vars, B0, B, Term) :-
    (   (D =< 0 ; B0 =< 0)
    ->  rnd_leaf(Vars, Term), B = B0
    ;   random(5) =:= 0
    ->  rnd_leaf(Vars, Term), B = B0
    ;   Arity is random(4),
        rnd_fun(F),
        B1 is B0 - 1, D1 is D - 1,
        gen_args(Arity, D1, Vars, B1, B, Args),
        plant_sibling_var(Args, Args1),
        Term =.. [F|Args1]
    ).

gen_args(0, _, _, B, B, []) :- !.
gen_args(N, D, Vars, B0, B, [A|As]) :-
    N > 0,
    gen_term(D, Vars, B0, B1, A),
    N1 is N - 1,
    gen_args(N1, D, Vars, B1, B, As).

plant_sibling_var([A, B|Rest], [A2, B2|Rest]) :-
    random(2) =:= 0, !,
    plant_one_var(A, A2, V),
    plant_one_var(B, B2, V).
plant_sibling_var(Args, Args).

plant_one_var(T, V, V) :- (var(T) ; atomic(T)), !.
plant_one_var(T, T2, V) :-
    T =.. [F, A|As],
    (   As == []
    ->  plant_one_var(A, A2, V), T2 =.. [F, A2]
    ;   random(2) =:= 0
    ->  plant_one_var(A, A2, V), T2 =.. [F, A2|As]
    ;   As = [B|More],
        plant_one_var(B, B2, V), T2 =.. [F, A, B2|More]
    ).

mutate_root(Term, Mut) :-
    compound(Term), !,
    Term =.. [F|Args],
    (F == zzmut -> F2 = zznxt ; F2 = zzmut),
    Mut =.. [F2|Args].
mutate_root(Term, zzmut(Term)).

test(absorbing_halt_and_inactive_compound) :-
    small_opts(Opts),
    compile_predicate_to_circuit(wcc2_wrap/2, Opts, C),
    cir_init_state(C.decls, S0),
    cir_set_wire(S0, fail, 1, S1),
    S1a = S1.put(status, fail),
    cir_set_table(S1a, code_op, C.code_op, S2),
    cir_set_table(S2, code_a1, C.code_a1, S3),
    cir_set_table(S3, code_a2, C.code_a2, S4),
    cir_run_step_ops(C.decls, C.compiled_ops, S4, S5),
    cir_get_wire(S5, fail, 1),
    cir_get_wire(S5, p, 0).

% Original-order interpreter, no circuit. The two dot fixtures, an open
% deallocate query, a put_structure, a Y read after deallocate, and a list.
test(nested_oracle_original_order) :-
    Dealloc = [
        allocate,
        get_structure("p/2", "A1"),
        unify_variable("X1"),
        get_structure("f/1", "X1"),
        unify_variable("X2"),
        unify_variable("X2"),
        deallocate,
        get_value("X2", "A2"),
        proceed
    ],
    oracle_run(Dealloc, [p(f(a), c), c], ok, [p(f(a), c), c]),
    oracle_run(Dealloc, [p(f(a), c), a], fail, []),
    oracle_run(Dealloc, [_, _], ok, OpenD),
    assertion(OpenD =@= [p(f(_), Y), Y]),
    probe_x02_items(X02),
    oracle_run(X02, [p(a, f(a), c), c], ok, [p(a, f(a), c), c]),
    oracle_run(X02, [p(a, f(c), c), c], fail, []),
    oracle_run(X02, [_, _], ok, OpenX),
    assertion(OpenX =@= [p(A, f(A), Z), Z]),
    oracle_run([put_structure("f/1", "A1"), set_constant("a"), proceed],
               [_], ok, [f(a)]),
    catch(oracle_run([allocate, get_variable("Y1", "A1"), deallocate,
                      get_value("Y1", "A2"), proceed],
                     [a, a], _, _),
          error(oracle_invalid_program(get_value("Y1", "A2"), "Y1"), _),
          true),
    oracle_run([get_list("A1"), unify_constant("a"), unify_constant("[]"),
                proceed],
               [_], ok, [[a]]).

% Seeded clauses compiled once, then checked against the original-order
% oracle. WAM_CIRCUIT_ORACLE_FUZZ=1 adds the larger set. A mismatch is a
% test failure; the program, query, and both answers are printed.
test(nested_oracle_fuzz) :-
    set_random(seed(20261207)),
    statistics(walltime, [T0|_]),
    ofuzz_plan(ci, CiKinds),
    ofuzz_run_kinds(CiKinds, 0, 0, 0, 0, CClauses, CQueries, CRej, CMis),
    statistics(walltime, [T1|_]),
    CMs is T1 - T0,
    format(user_error,
           'case oracle_fuzz mode=ci clauses=~w queries=~w rejections=~w mismatches=~w wall_ms=~w~n',
           [CClauses, CQueries, CRej, CMis, CMs]),
    (   getenv('WAM_CIRCUIT_ORACLE_FUZZ', Flag), Flag \== '', Flag \== '0'
    ->  statistics(walltime, [E0|_]),
        ofuzz_plan(extra, ExtraKinds),
        ofuzz_run_kinds(ExtraKinds, 0, 0, 0, 0,
                        LClauses, LQueries, LRej, LMis),
        statistics(walltime, [E1|_]),
        LMs is E1 - E0,
        format(user_error,
               'case oracle_fuzz mode=large clauses=~w queries=~w rejections=~w mismatches=~w wall_ms=~w~n',
               [LClauses, LQueries, LRej, LMis, LMs])
    ;   LMis = 0
    ),
    CMis =:= 0,
    LMis =:= 0.

ofuzz_plan(ci, [nest, sib, dealloc, spell]).
ofuzz_plan(extra, Kinds) :-
    findall(gen(N), between(1, 300, N), Kinds).

ofuzz_run_kinds([], C, Q, R, M, C, Q, R, M) :- !.
ofuzz_run_kinds([Kind|Kinds], C0, Q0, R0, M0, C, Q, R, M) :-
    ofuzz_one(Kind, C0, Q0, R0, M0, C1, Q1, R1, M1),
    ofuzz_run_kinds(Kinds, C1, Q1, R1, M1, C, Q, R, M).

ofuzz_one(Kind, C0, Q0, R0, M0, C, Q, R, M) :-
    statistics(walltime, [T0|_]),
    fuzz_items(Kind, Items, Arity),
    C is C0 + 1,
    ofuzz_name(Kind, C0, Name),
    PI = Name/Arity,
    ofuzz_oracle_class(Items, Arity, OClass),
    (   OClass = invalid(OInstr, OReg)
    ->  ofuzz_compile(PI, Items, [a], Circuit),
        (   Circuit = rejected(Why, What)
        ->  R is R0 + 1, Q = Q0, M = M0,
            format(user_error, 'oracle_fuzz reject kind=~w why=~q what=~q~nprogram=~q~n',
                   [Kind, Why, What, Items])
        ;   R = R0, Q = Q0, M is M0 + 1,
            format(user_error,
                   'oracle_fuzz MISMATCH kind=~w~nprogram=~q~nquery=[]~noracle_status=invalid~noracle_answer=~q~ncircuit_status=~q~ncircuit_answer=~q~n',
                   [Kind, Items, oracle_invalid_program(OInstr, OReg),
                    Circuit, Circuit])
        )
    ;   OClass = runnable(Good, Queries),
        ofuzz_compile(PI, Items, Good, Circuit),
        (   Circuit = rejected(Why, What)
        ->  R = R0, Q = Q0, M is M0 + 1,
            format(user_error,
                   'oracle_fuzz MISMATCH kind=~w~nprogram=~q~nquery=~q~noracle_status=ok~noracle_answer=~q~ncircuit_status=rejected~ncircuit_answer=~q~n',
                   [Kind, Items, Good, Good, rejected(Why, What)])
        ;   Circuit = compile_error(Err)
        ->  R = R0, Q = Q0, M is M0 + 1,
            format(user_error,
                   'oracle_fuzz MISMATCH kind=~w~nprogram=~q~nquery=~q~noracle_status=ok~noracle_answer=~q~ncircuit_status=compile_error~ncircuit_answer=~q~n',
                   [Kind, Items, Good, Good, Err])
        ;   Circuit = circuit(CRun),
            ofuzz_queries(CRun, Items, Kind, Queries, Q0, Q, M0, M),
            R = R0
        )
    ),
    statistics(walltime, [T1|_]),
    Ms is T1 - T0,
    format(user_error, 'case oracle_fuzz_~w wall_ms=~w~n', [Kind, Ms]).

ofuzz_name(gen(N), _, Name) :- !,
    format(atom(Name), 'wcc2_ofuzz_g~d', [N]).
ofuzz_name(Kind, C0, Name) :-
    format(atom(Name), 'wcc2_ofuzz_~w_~d', [Kind, C0]).

ofuzz_oracle_class(Items, Arity, invalid(Instr, Reg)) :-
    length(Template, Arity),
    catch(oracle_run(Items, Template, _, _),
          error(oracle_invalid_program(Instr, Reg), _),
          true),
    nonvar(Instr), !.
ofuzz_oracle_class(Items, Arity, runnable(Good, Queries)) :-
    length(Template, Arity),
    oracle_run(Items, Template, ok, Open),
    ofuzz_ground(Open, Good),
    (   ofuzz_rejecting(Items, Good, Bad)
    ->  Queries = [Good, Bad]
    ;   Queries = [Good]
    ), !.

ofuzz_compile(PI, Items, Sample, Result) :-
    sized_terms_opts([Sample], 1, Opts0),
    ofuzz_step_floor(Opts0, Opts1),
    open_write_opts(Sample, Opts1, Opts),
    catch(compile_wam_items_to_circuit(PI, Items, Opts, Circuit),
          Err,
          ofuzz_compile_error(Err, Result)),
    (   var(Result)
    ->  Result = circuit(Circuit)
    ;   true
    ).

ofuzz_compile_error(error(wam_circuit_unsupported(Why, What), _),
                    rejected(Why, What)) :- !.
ofuzz_compile_error(Err, compile_error(Err)).

% Tiny ground queries size a step budget the runner can exhaust before
% proceed. The floor only lets the run finish; it does not change a
% completed answer.
ofuzz_step_floor(Opts0, Opts) :-
    memberchk(max_steps(S0), Opts0),
    S is max(S0, 1024),
    (   S =:= S0
    ->  Opts = Opts0
    ;   selectchk(max_steps(S0), Opts0, max_steps(S), Opts)
    ).

ofuzz_queries(_, _, _, [], Q, Q, M, M) :- !.
ofuzz_queries(Circuit, Items, Kind, [Query|Rest], Q0, Q, M0, M) :-
    copy_term(Query, QOracle),
    copy_term(Query, QCircuit),
    oracle_run(Items, QOracle, OS, OA),
    catch(wam_circuit_run(Circuit, QCircuit, CS, CA),
          RunErr,
          (CS = error, CA = RunErr)),
    Q1 is Q0 + 1,
    (   ofuzz_agree(OS, OA, CS, CA)
    ->  M1 = M0
    ;   M1 is M0 + 1,
        format(user_error,
               'oracle_fuzz MISMATCH kind=~w~nprogram=~q~nquery=~q~noracle_status=~q~noracle_answer=~q~ncircuit_status=~q~ncircuit_answer=~q~n',
               [Kind, Items, Query, OS, OA, CS, CA])
    ),
    ofuzz_queries(Circuit, Items, Kind, Rest, Q1, Q, M1, M).

ofuzz_agree(ok, OA, ok, CA) :- !, OA =@= CA.
ofuzz_agree(fail, _, fail, _) :- !.

ofuzz_ground(Open, Ground) :-
    copy_term(Open, Ground),
    term_variables(Ground, Vs),
    ofuzz_bind_vars(Vs, 0).

ofuzz_bind_vars([], _) :- !.
ofuzz_bind_vars([V|Vs], I) :-
    (   nth0(I, [a, b, c, d, e, f, g, h], V)
    ->  true
    ;   format(atom(V), 'v~d', [I])
    ),
    I1 is I + 1,
    ofuzz_bind_vars(Vs, I1).

ofuzz_rejecting(Items, Good, Bad) :-
    ofuzz_reject_at(Items, Good, 0, Bad), !.
ofuzz_rejecting(Items, Good, Bad) :-
    Good = [_, _|_],
    append(Front, [Last], Good),
    Last \== zz,
    append(Front, [zz], Bad),
    oracle_run(Items, Bad, fail, _), !.

ofuzz_reject_at(Items, Good, I, Bad) :-
    I < 24, !,
    ofuzz_replace_atomic(Good, I, zz, Cand),
    I1 is I + 1,
    (   is_list(Cand), Cand \=@= Good, oracle_run(Items, Cand, fail, _)
    ->  Bad = Cand
    ;   ofuzz_reject_at(Items, Good, I1, Bad)
    ).

ofuzz_replace_atomic(Term, Index, Const, Out) :-
    copy_term(Term, Copy),
    ofuzz_rebuild(Copy, Index, 0, Const, Out, _).

ofuzz_rebuild(Term, _, Seen, _, Term, Seen) :-
    var(Term), !.
ofuzz_rebuild(Term, Index, Seen0, Const, Out, Seen) :-
    atomic(Term), !,
    Seen is Seen0 + 1,
    ( Seen0 =:= Index -> Out = Const ; Out = Term ).
ofuzz_rebuild([H|T], Index, Seen0, Const, [H2|T2], Seen) :- !,
    ofuzz_rebuild(H, Index, Seen0, Const, H2, Seen1),
    (   T == []
    ->  T2 = [],
        Seen = Seen1
    ;   ofuzz_rebuild(T, Index, Seen1, Const, T2, Seen)
    ).
ofuzz_rebuild(Term, Index, Seen0, Const, Out, Seen) :-
    compound(Term), !,
    Term =.. [F|Args],
    ofuzz_rebuild_args(Args, Index, Seen0, Const, Args2, Seen),
    Out =.. [F|Args2].

ofuzz_rebuild_args([], _, Seen, _, [], Seen) :- !.
ofuzz_rebuild_args([A|As], Index, Seen0, Const, [B|Bs], Seen) :-
    ofuzz_rebuild(A, Index, Seen0, Const, B, Seen1),
    ofuzz_rebuild_args(As, Index, Seen1, Const, Bs, Seen).

fuzz_items(nest, Items, 1) :-
    random_member(F, [f, g, h]),
    random_member(C, [a, b, c, d]),
    random_member(XN, [1, 2, 3]),
    format(string(X), 'X~d', [XN]),
    format(string(FS), '~w/1', [F]),
    atom_string(C, CS),
    Items = [
        get_structure("p/1", "A1"),
        unify_variable(X),
        get_structure(FS, X),
        unify_constant(CS),
        proceed
    ].
fuzz_items(sib, Items, 1) :-
    random_member(F, [f, g, h]),
    random_member(G, [f, g, h]),
    random_member(C1, [a, b, c, d]),
    random_member(C2, [a, b, c, d]),
    random_member(XN, [1, 2, 3]),
    format(string(X), 'X~d', [XN]),
    format(string(FS), '~w/1', [F]),
    format(string(GS), '~w/1', [G]),
    atom_string(C1, A1),
    atom_string(C2, A2),
    Items = [
        get_structure("p/2", "A1"),
        unify_variable(X),
        get_structure(FS, X),
        unify_constant(A1),
        unify_variable(X),
        get_structure(GS, X),
        unify_constant(A2),
        proceed
    ].
fuzz_items(dealloc, Items, 2) :-
    random_member(F, [f, g, h]),
    format(string(FS), '~w/1', [F]),
    Items = [
        allocate,
        get_structure("p/2", "A1"),
        unify_variable("X1"),
        get_structure(FS, "X1"),
        unify_variable("X2"),
        unify_variable("X2"),
        deallocate,
        get_value("X2", "A2"),
        proceed
    ].
fuzz_items(spell, Items, 2) :-
    random_member(F, [f, g, h]),
    format(string(FS), '~w/1', [F]),
    Items = [
        get_structure("p/3", "A1"),
        unify_variable("X2"),
        unify_variable("X3"),
        get_structure(FS, "X3"),
        unify_value("X2"),
        unify_variable("X02"),
        get_value("X02", "A2"),
        proceed
    ].
fuzz_items(put, Items, 1) :-
    random_member(F, [f, g, h]),
    random_member(C, [a, b, c, d]),
    format(string(FS), '~w/1', [F]),
    atom_string(C, CS),
    Items = [
        put_structure(FS, "A1"),
        set_constant(CS),
        proceed
    ].
fuzz_items(ypair, Items, 2) :-
    random_member(YN, [1, 2]),
    format(string(Y), 'Y~d', [YN]),
    Items = [
        allocate,
        get_variable(Y, "A1"),
        deallocate,
        get_value(Y, "A2"),
        proceed
    ].
fuzz_items(list, Items, 1) :-
    random_member(C, [a, b, c, d]),
    atom_string(C, CS),
    Items = [
        get_list("A1"),
        unify_constant(CS),
        unify_constant("[]"),
        proceed
    ].
fuzz_items(gen(N), Items, Arity) :-
    Shape is N mod 14,
    gen_shape(Shape, Items, Arity).

gen_shape(0, Items, Arity) :- fuzz_items(nest, Items, Arity).
gen_shape(1, Items, Arity) :- deep_nest(3, Items, Arity).
gen_shape(2, Items, Arity) :- deep_nest(4, Items, Arity).
gen_shape(3, Items, Arity) :- fuzz_items(sib, Items, Arity).
gen_shape(4, Items, Arity) :- fuzz_items(dealloc, Items, Arity).
gen_shape(5, Items, Arity) :- fuzz_items(spell, Items, Arity).
gen_shape(6, Items, Arity) :- fuzz_items(put, Items, Arity).
gen_shape(7, Items, Arity) :- fuzz_items(list, Items, Arity).
gen_shape(8, Items, Arity) :- y_inside_frame(Items, Arity).
gen_shape(9, Items, Arity) :- fuzz_items(ypair, Items, Arity).
gen_shape(10, Items, Arity) :- y_before_allocate(Items, Arity).
gen_shape(11, Items, Arity) :- y_around_call(Items, Arity).
gen_shape(12, Items, Arity) :- put_nest_call(Items, Arity).
gen_shape(13, Items, Arity) :- put_nest_exec(Items, Arity).

% p(f(g(...(c)))) in original order, one X reused at every level.
deep_nest(Depth, Items, 1) :-
    random_member(C, [a, b, c, d]),
    random_member(XN, [1, 2, 3]),
    format(string(X), 'X~d', [XN]),
    atom_string(C, CS),
    length(Fs, Depth),
    maplist(random_member_fun, Fs),
    deep_items(Fs, X, CS, Body),
    append([get_structure("p/1", "A1"), unify_variable(X)|Body], [proceed], Items).

random_member_fun(F) :-
    random_member(F, [f, g, h]).

deep_items([F], X, CS, [get_structure(FS, X), unify_constant(CS)]) :- !,
    format(string(FS), '~w/1', [F]).
deep_items([F|Fs], X, CS, [get_structure(FS, X), unify_variable(X)|Rest]) :-
    format(string(FS), '~w/1', [F]),
    deep_items(Fs, X, CS, Rest).

y_inside_frame(Items, 2) :-
    random_member(YN, [1, 2, 3]),
    format(string(Y), 'Y~d', [YN]),
    Items = [
        allocate,
        get_variable(Y, "A1"),
        put_value(Y, "A2"),
        deallocate,
        proceed
    ].

y_before_allocate(Items, 2) :-
    random_member(YN, [1, 2, 3]),
    format(string(Y), 'Y~d', [YN]),
    Items = [
        get_variable(Y, "A1"),
        allocate,
        put_value(Y, "A2"),
        deallocate,
        proceed
    ].

% Nested put_structure builds both callee arguments. Slots a1 and a2
% nest into an X register (bind-through) and put the outer structure in
% an A register. Slot an nests into an A register: the inner
% put_structure writes A2, and that write is the one the call reads.
% Every fact pins a constant or a ground structure in each argument.
% The query variable is placed in the argument the fact unifies with
% Outer, so an open query succeeds and a wrong constant fails.
put_nest_call(Items, 1) :-
    put_nest_goal(call, Items).

put_nest_exec(Items, 1) :-
    put_nest_goal(execute, Items).

put_nest_goal(Kind, Items) :-
    random_member(Outer, [a, b, c, d]),
    random_member(Inner, [a, b, c, d]),
    random_member(F, [f, g, h]),
    random_member(G, [p, q, r]),
    random_member(Slot, [a1, a2, an]),
    atom_string(Inner, InnerS),
    format(string(FS), '~w/1', [F]),
    format(string(GS), '~w/1', [G]),
    format(atom(Callee), 'wcc2_ofuzz_n_~w_~w_~w_~w_~w',
           [G, F, Inner, Outer, Slot]),
    InnerTerm =.. [F, Inner],
    Struct =.. [G, InnerTerm],
    (   Slot == a1
    ->  % Both arguments are the built structure. The query is copied
        % into the second, so feeding the open answer back succeeds
        % and a mutated structure fails.
        assert_fuzz_fact(Callee, [Struct, Struct])
    ;   Slot == a2
    ->  assert_fuzz_fact(Callee, [Outer, Struct])
    ;   assert_fuzz_fact(Callee, [Outer, InnerTerm])
    ),
    format(string(Tok), '~w/2', [Callee]),
    put_nest_items(Slot, GS, FS, InnerS, Tok, Kind, Items).

put_nest_items(a1, GS, FS, InnerS, Tok, Kind, Items) :-
    Head = [
        get_variable("X1", "A1"),
        put_structure(GS, "A1"),
        set_variable("X2"),
        put_structure(FS, "X2"),
        set_constant(InnerS),
        put_value("X1", "A2")
    ],
    put_nest_tail(Kind, Tok, Head, Items).
put_nest_items(a2, GS, FS, InnerS, Tok, Kind, Items) :-
    Head = [
        get_variable("X1", "A1"),
        put_value("X1", "A1"),
        put_structure(GS, "A2"),
        set_variable("X2"),
        put_structure(FS, "X2"),
        set_constant(InnerS)
    ],
    put_nest_tail(Kind, Tok, Head, Items).
put_nest_items(an, GS, FS, InnerS, Tok, Kind, Items) :-
    Head = [
        get_variable("X1", "A1"),
        put_structure(GS, "X2"),
        set_variable("A2"),
        put_structure(FS, "A2"),
        set_constant(InnerS),
        put_value("X1", "A1")
    ],
    put_nest_tail(Kind, Tok, Head, Items).

% call saves CP and returns. Without a frame, the caller's proceed
% sees that saved CP and never reaches the sentinel, so the run stops
% on the step budget after the callee has already bound the query.
% allocate/deallocate around the call restores the query's CP first.
put_nest_tail(call, Tok, Head, Items) :-
    append([allocate|Head], [call(Tok, "2"), deallocate, proceed], Items).
put_nest_tail(execute, Tok, Head, Items) :-
    append(Head, [execute(Tok)], Items).

assert_fuzz_fact(Name, Args) :-
    length(Args, Arity),
    Head =.. [Name|Args],
    (   current_predicate(user:Name/Arity)
    ->  true
    ;   dynamic(user:Name/Arity),
        assertz(user:Head)
    ).

% Y is written before the call and read after it, still inside the frame.
% The callee requires c, so the query's first argument is that constant.
y_around_call(Items, 2) :-
    random_member(YN, [1, 2, 3]),
    format(string(Y), 'Y~d', [YN]),
    Items = [
        allocate,
        get_variable(Y, "A1"),
        put_value(Y, "A1"),
        call("wcc2_ofuzz_any/1", "1"),
        get_value(Y, "A2"),
        deallocate,
        proceed
    ].

% Call/execute argument conflicts. The shapes above never reuse a
% register across a deferred nest, so this path was only dot's exact
% probes. Three generators cover it. Seed 20261207.
%
%   a_reuse    An A register is written inside a nested block and again
%              by the next argument of the same structure (dot's
%              pattern). Flatten moves the inner write past the later
%              one, then call or execute reads that register. Which A
%              register, the nesting depth, call versus execute, and a
%              callee that pins that argument all vary.
%              role=conflict is that read. role=control is the same
%              form where the call does not read across the moved
%              block: the A register is overwritten before the call,
%              or nothing is reordered. Controls must compile and
%              match the oracle. Their counts are a separate line.
%   x_put      The same reuse on an X register, then put_value into an
%              argument the callee reads. The query root stays in A1.
%              Renaming is what keeps the later write; a rejection is
%              still agreement, and a different answer is not. CI runs
%              one program. The rest, including the other pinned
%              program, are opt-in.
%   call_arity call's second count is not the arity in P/N.
%
% Agreement for conflicts is unchanged. The circuit matches the
% nested-order oracle, or compile raises wam_circuit_unsupported/2.
% The oracle still treats an invalid program as invalid. A control
% that is rejected does not get that allowance. A different answer is
% printed in full and the test stops. The CI set is the small grid;
% WAM_CIRCUIT_ORACLE_FUZZ=1 adds the larger random set.
test(nested_oracle_conflict_fuzz) :-
    set_random(seed(20261207)),
    format(user_error, 'case conflict_fuzz seed=20261207~n', []),
    conflict_modes(Modes),
    conflict_run_modes(Modes).

conflict_modes(Modes) :-
    (   getenv('WAM_CIRCUIT_ORACLE_FUZZ', Flag), Flag \== '', Flag \== '0'
    ->  Modes = [ci, extra]
    ;   Modes = [ci]
    ).

% Rejects are cheap. x_put and a_reuse controls run the circuit, so CI
% keeps one x_put program and two controls (one overwrite, one flat).
% The opt-in set is the rest.
conflict_plan(ci, [shape(a_reuse, 8), shape(a_reuse_control, 2),
                   shape(x_put, 1), shape(call_arity, 4)]).
conflict_plan(extra, [shape(a_reuse, 36), shape(a_reuse_control, 8),
                      shape(x_put, 9), shape(call_arity, 16)]).

conflict_run_modes([]) :- !.
conflict_run_modes([Mode|Modes]) :-
    conflict_plan(Mode, Plan),
    conflict_run_plan(Mode, Plan),
    conflict_run_modes(Modes).

conflict_run_plan(_, []) :- !.
conflict_run_plan(Mode, [shape(Shape, N)|Rest]) :-
    statistics(walltime, [T0|_]),
    cf_new(St0),
    catch(conflict_run_n(Mode, Shape, 1, N, St0, St),
          conflict_stop(StMid),
          conflict_stopped(Mode, Shape, T0, StMid)),
    (   var(St)
    ->  true
    ;   statistics(walltime, [T1|_]),
        Ms is T1 - T0,
        conflict_print(Mode, Shape, St, Ms)
    ),
    conflict_run_plan(Mode, Rest).

conflict_stopped(Mode, Shape, T0, St) :-
    statistics(walltime, [T1|_]),
    Ms is T1 - T0,
    conflict_print(Mode, Shape, St, Ms),
    fail.

conflict_run_n(_, _, I, N, St, St) :- I > N, !.
conflict_run_n(Mode, Shape, I, N, St0, St) :-
    conflict_case(Mode, Shape, I, Items, Queries, Depth),
    conflict_one(Mode, Shape, I, Items, Queries, Depth, St0, St1),
    I1 is I + 1,
    conflict_run_n(Mode, Shape, I1, N, St1, St).

% cf(Programs, Queries, Mismatches, CallArg, Arity, YFrame, Other, Samples)
cf_new(cf(0, 0, 0, 0, 0, 0, 0, [])).

conflict_print(Mode, Shape, cf(P, Q, M, CA, AR, YF, OT, Samples), Ms) :-
    Rej is CA + AR + YF + OT,
    conflict_label(Shape, Label, Role),
    (   Role == na
    ->  format(user_error,
               'case conflict_fuzz mode=~w shape=~w programs=~w queries=~w mismatches=~w rejections=~w call_execute_argument=~w arity_mismatch=~w y_frame=~w other=~w wall_ms=~w~n',
               [Mode, Label, P, Q, M, Rej, CA, AR, YF, OT, Ms])
    ;   format(user_error,
               'case conflict_fuzz mode=~w shape=~w role=~w programs=~w queries=~w mismatches=~w rejections=~w call_execute_argument=~w arity_mismatch=~w y_frame=~w other=~w wall_ms=~w~n',
               [Mode, Label, Role, P, Q, M, Rej, CA, AR, YF, OT, Ms])
    ),
    conflict_print_samples(Samples).

conflict_label(a_reuse, a_reuse, conflict) :- !.
conflict_label(a_reuse_control, a_reuse, control) :- !.
conflict_label(Shape, Shape, na).

conflict_print_samples([]) :- !.
conflict_print_samples([other(Why, What)|Rest]) :-
    format(user_error,
           'case conflict_fuzz other_reason why=~q what=~q~n',
           [Why, What]),
    conflict_print_samples(Rest).

conflict_one(Mode, Shape, I, Items, Queries, Depth, St0, St) :-
    conflict_pi(Mode, Shape, I, PI),
    Queries = [Sample|_],
    conflict_oracle_class(Items, Sample, Class),
    conflict_compile(PI, Items, Sample, Depth, Result),
    conflict_account(Shape, Items, Queries, Class, Result, St0, St).

conflict_pi(Mode, Shape, I, PI) :-
    format(atom(Name), 'wcc2_cfq_~w_~w_~d', [Mode, Shape, I]),
    PI = Name/1.

conflict_oracle_class(Items, Sample, Class) :-
    catch(oracle_run(Items, Sample, Status, Answer),
          error(oracle_invalid_program(Instr, Reg), _),
          Class = invalid(Instr, Reg)),
    (   var(Class)
    ->  Class = runnable(Status, Answer)
    ;   true
    ).

conflict_compile(PI, Items, Sample, Depth, Result) :-
    conflict_opts(Sample, Depth, Opts),
    catch(compile_wam_items_to_circuit(PI, Items, Opts, Circuit),
          Err,
          conflict_compile_error(Err, Result)),
    (   var(Result)
    ->  Result = circuit(Circuit)
    ;   true
    ).

conflict_compile_error(error(wam_circuit_unsupported(Why, What), Ctx),
                       rejected(Why, What, Ctx)) :- !.
conflict_compile_error(Err, compile_error(Err)).

conflict_opts(Sample, Depth, Opts) :-
    sized_terms_opts([Sample], 1, Opts0),
    ofuzz_step_floor(Opts0, Opts1),
    open_write_opts(Sample, Opts1, Opts2),
    K is max(4, Depth + 3),
    (   selectchk(deref_k(_), Opts2, deref_k(K), Opts)
    ->  true
    ;   Opts = [deref_k(K)|Opts2]
    ).

% A program the oracle rejects is agreement only when compile rejects
% too. A program the oracle can run is agreement on the same answer or
% on wam_circuit_unsupported/2. Anything else is a mismatch.
% A control must compile and match. Rejection is not an allowed answer
% for it: the call does not read across a moved block.
control_class_view(invalid(Instr, Reg), invalid, oracle_invalid_program(Instr, Reg)).
control_class_view(runnable(OS, OA), OS, OA).

conflict_account(a_reuse_control, Items, Queries, Class,
                 rejected(Why, What, Ctx), St0, St) :- !,
    cf_count_program(St0, St1),
    cf_count_mismatch(St1, St),
    control_class_view(Class, OS, OA),
    conflict_mismatch(a_reuse_control, Items, Queries, OS, OA,
                      rejected, rejected(Why, What, Ctx), St).
conflict_account(a_reuse_control, Items, Queries, invalid(Instr, Reg),
                 Result, St0, St) :- !,
    cf_count_program(St0, St1),
    cf_count_mismatch(St1, St),
    conflict_mismatch(a_reuse_control, Items, Queries,
                      invalid, oracle_invalid_program(Instr, Reg),
                      Result, Result, St).

conflict_account(_Shape, _Items, _Queries, invalid(_Instr, _Reg),
                 rejected(Why, What, Ctx), St0, St) :- !,
    cf_count_program(St0, St1),
    cf_count_reject(Why, What, Ctx, St1, St).
conflict_account(Shape, Items, Queries, invalid(Instr, Reg), Result, St0, St) :- !,
    cf_count_program(St0, St1),
    cf_count_mismatch(St1, St),
    conflict_mismatch(Shape, Items, Queries,
                      invalid, oracle_invalid_program(Instr, Reg),
                      Result, Result, St).
conflict_account(_Shape, _Items, _Queries, runnable(_, _),
                 rejected(Why, What, Ctx), St0, St) :- !,
    cf_count_program(St0, St1),
    cf_count_reject(Why, What, Ctx, St1, St).
conflict_account(Shape, Items, Queries, runnable(_, _), circuit(C), St0, St) :- !,
    cf_count_program(St0, St1),
    conflict_queries(Shape, Items, C, Queries, St1, St).
conflict_account(Shape, Items, Queries, runnable(OS, OA),
                 compile_error(Err), St0, St) :-
    cf_count_program(St0, St1),
    cf_count_mismatch(St1, St),
    conflict_mismatch(Shape, Items, Queries, OS, OA, compile_error, Err, St).

conflict_queries(_, _, _, [], St, St) :- !.
conflict_queries(Shape, Items, Circuit, [Query|Rest], St0, St) :-
    copy_term(Query, QOracle),
    copy_term(Query, QCircuit),
    oracle_run(Items, QOracle, OS, OA),
    catch(wam_circuit_run(Circuit, QCircuit, CS, CA),
          RunErr,
          (CS = error, CA = RunErr)),
    cf_count_query(St0, St1),
    (   ofuzz_agree(OS, OA, CS, CA)
    ->  conflict_queries(Shape, Items, Circuit, Rest, St1, St)
    ;   cf_count_mismatch(St1, St),
        conflict_mismatch(Shape, Items, Query, OS, OA, CS, CA, St)
    ).

conflict_mismatch(Shape, Items, Query, OS, OA, CS, CA, St) :-
    conflict_label(Shape, Label, Role),
    (   Role == na
    ->  RoleTxt = ''
    ;   format(atom(RoleTxt), ' role=~w', [Role])
    ),
    format(user_error,
           'conflict_fuzz MISMATCH shape=~w~w~nprogram=~q~nquery=~q~noracle_status=~q~noracle_answer=~q~ncircuit_status=~q~ncircuit_answer=~q~n',
           [Label, RoleTxt, Items, Query, OS, OA, CS, CA]),
    throw(conflict_stop(St)).

cf_count_program(cf(P, Q, M, CA, AR, YF, OT, S),
                 cf(P1, Q, M, CA, AR, YF, OT, S)) :-
    P1 is P + 1.
cf_count_query(cf(P, Q, M, CA, AR, YF, OT, S),
               cf(P, Q1, M, CA, AR, YF, OT, S)) :-
    Q1 is Q + 1.
cf_count_mismatch(cf(P, Q, M, CA, AR, YF, OT, S),
                  cf(P, Q, M1, CA, AR, YF, OT, S)) :-
    M1 is M + 1.

cf_count_reject(Why, What, Ctx,
                cf(P, Q, M, CA, AR, YF, OT, S0),
                cf(P, Q, M, CA1, AR1, YF1, OT1, S)) :-
    conflict_reason(Why, What, Ctx, Reason),
    cf_bucket(Reason, Why, What, CA, AR, YF, OT, S0, CA1, AR1, YF1, OT1, S).

conflict_reason(_Why, arity(_, _), _Ctx, arity_mismatch) :- !.
conflict_reason(_Why, _What, context(_, Msg), y_frame) :-
    Msg == 'Y register used with no live frame', !.
conflict_reason(call(_, _), Reg, _Ctx, call_execute_argument) :-
    conflict_reg_letter(Reg, 'A'), !.
conflict_reason(execute(_), Reg, _Ctx, call_execute_argument) :-
    conflict_reg_letter(Reg, 'A'), !.
conflict_reason(_, _, _, other).

conflict_reg_letter(Reg, Letter) :-
    (   string(Reg)
    ->  string_chars(Reg, Chars)
    ;   atom(Reg),
        atom_chars(Reg, Chars)
    ),
    Chars = [C|Digits],
    Digits \== [],
    number_chars(N, Digits),
    integer(N),
    N >= 1,
    atom_chars(Letter, [C]).

cf_bucket(call_execute_argument, _, _, CA, AR, YF, OT, S,
          CA1, AR, YF, OT, S) :- !,
    CA1 is CA + 1.
cf_bucket(arity_mismatch, _, _, CA, AR, YF, OT, S,
          CA, AR1, YF, OT, S) :- !,
    AR1 is AR + 1.
cf_bucket(y_frame, _, _, CA, AR, YF, OT, S,
          CA, AR, YF1, OT, S) :- !,
    YF1 is YF + 1.
cf_bucket(other, Why, What, CA, AR, YF, OT, S0,
          CA, AR, YF, OT1, S) :-
    OT1 is OT + 1,
    cf_note_other(Why, What, S0, S).

cf_note_other(Why, What, Samples, Samples) :-
    memberchk(other(Why, What), Samples), !.
cf_note_other(_, _, Samples, Samples) :-
    length(Samples, N), N >= 8, !.
cf_note_other(Why, What, Samples, [other(Why, What)|Samples]).

% --- generators -------------------------------------------------------

conflict_case(Mode, a_reuse, I, Items, Queries, Depth) :-
    !,
    a_reuse_axes(Mode, I, AIndex, Depth, Kind),
    conflict_pair(Outer, Inner),
    random_member(OuterFun, [p, q, r]),
    length(Funs, Depth),
    maplist(random_member_fun, Funs),
    pinned_args(AIndex, AIndex, Outer, Args),
    conflict_callee(Mode, a_reuse, I, Args, Tok),
    format(string(AReg), 'A~d', [AIndex]),
    reuse_head(OuterFun, Funs, AReg, Body),
    conflict_finish(Kind, Body, Tok, AIndex, AIndex, Items),
    reuse_queries(OuterFun, Funs, Inner, Outer, Queries).

% Same instructions as a conflict, except the call's read of A is not
% one that flatten moves. overwrite writes the pinned constant into
% that A register after the structure. flat has no nest, so the two
% writes stay in source order. beside nests a constant and writes A
% once, as the following argument.
conflict_case(Mode, a_reuse_control, I, Items, Queries, Depth) :-
    !,
    control_axes(Mode, I, Form, AIndex, Depth, Kind),
    conflict_pair(Outer, Inner),
    random_member(OuterFun, [p, q, r]),
    format(string(AReg), 'A~d', [AIndex]),
    pinned_args(AIndex, AIndex, Outer, Args),
    conflict_callee(Mode, a_reuse_control, I, Args, Tok),
    control_program(Form, OuterFun, AReg, AIndex, Kind, Tok,
                    Outer, Inner, Depth, Items, Queries).

conflict_case(Mode, x_put, I, Items, Queries, Depth) :-
    !,
    x_put_axes(Mode, I, Dest, Depth, Kind),
    conflict_pair(Outer, Inner),
    random_member(OuterFun, [p, q, r]),
    length(Funs, Depth),
    maplist(random_member_fun, Funs),
    random_member(Off, [1, 2, 3, 4]),
    XN is Depth + Off,
    format(string(XReg), 'X~d', [XN]),
    format(string(AReg), 'A~d', [Dest]),
    pinned_args(Dest, Dest, Outer, Args),
    conflict_callee(Mode, x_put, I, Args, Tok),
    reuse_head(OuterFun, Funs, XReg, Body0),
    append(Body0, [put_value(XReg, AReg)], Body),
    conflict_finish(Kind, Body, Tok, Dest, Dest, Items),
    reuse_queries(OuterFun, Funs, Inner, Outer, Queries).

conflict_case(Mode, call_arity, I, Items, Queries, 1) :-
    !,
    arity_axes(Mode, I, Declared, Operand),
    random_member(Const, [a, b, c, d]),
    length(FactArgs, Declared),
    maplist(=(Const), FactArgs),
    conflict_callee(Mode, call_arity, I, FactArgs, Tok),
    arity_body(Declared, Const, Body),
    conflict_finish(call, Body, Tok, Declared, Operand, Items),
    Queries = [[Const], [zz]].

% CI pins the axes the conflict depends on. Functors and the pinned
% constant still come from the seed. The opt-in draw is unpinned.
a_reuse_axes(ci, 1, 1, 1, execute) :- !.
a_reuse_axes(ci, 2, 2, 1, call) :- !.
a_reuse_axes(ci, 3, 3, 2, execute) :- !.
a_reuse_axes(ci, 4, 4, 2, call) :- !.
a_reuse_axes(ci, 5, 2, 3, execute) :- !.
a_reuse_axes(ci, 6, 1, 2, call) :- !.
a_reuse_axes(ci, 7, 3, 1, call) :- !.
a_reuse_axes(ci, 8, 4, 3, execute) :- !.
a_reuse_axes(extra, _, A, Depth, Kind) :-
    random_member(A, [1, 2, 3, 4]),
    random_member(Depth, [1, 2, 3]),
    random_member(Kind, [call, execute]).

x_put_axes(ci, 1, 2, 1, call) :- !.
% The execute program used to be in the CI pair. It runs under the
% opt-in set so CI keeps a single x_put execution.
x_put_axes(extra, 1, 3, 2, execute) :- !.
x_put_axes(extra, _, Dest, Depth, Kind) :-
    random_member(Dest, [2, 3, 4]),
    random_member(Depth, [1, 2, 3]),
    random_member(Kind, [call, execute]).

control_axes(ci, 1, overwrite, 2, 1, call) :- !.
control_axes(ci, 2, flat, 2, 1, execute) :- !.
control_axes(extra, _, Form, A, Depth, Kind) :-
    random_member(Form, [overwrite, flat, beside]),
    random_member(A, [2, 3, 4]),
    random_member(Depth, [1, 2, 3]),
    random_member(Kind, [call, execute]).

control_program(overwrite, OuterFun, AReg, AIndex, Kind, Tok,
                Outer, Inner, Depth, Items, Queries) :-
    !,
    length(Funs, Depth),
    maplist(random_member_fun, Funs),
    reuse_head(OuterFun, Funs, AReg, Body0),
    atom_string(Outer, CS),
    append(Body0, [put_constant(CS, AReg)], Body),
    conflict_finish(Kind, Body, Tok, AIndex, AIndex, Items),
    nest_term(Funs, Inner, InnerTerm),
    Good =.. [OuterFun, InnerTerm, Inner],
    Queries = [[Good], [zz]].
control_program(flat, OuterFun, AReg, AIndex, Kind, Tok,
                Outer, Inner, _Depth, Items, Queries) :-
    !,
    format(string(OS), '~w/2', [OuterFun]),
    Body = [
        get_structure(OS, "A1"),
        unify_variable(AReg),
        unify_variable(AReg)
    ],
    conflict_finish(Kind, Body, Tok, AIndex, AIndex, Items),
    Good =.. [OuterFun, Inner, Outer],
    Bad =.. [OuterFun, Outer, Inner],
    Queries = [[Good], [Bad]].
control_program(beside, OuterFun, AReg, AIndex, Kind, Tok,
                Outer, Inner, Depth, Items, Queries) :-
    length(Funs, Depth),
    maplist(random_member_fun, Funs),
    atom_string(Inner, InnerS),
    beside_head(OuterFun, Funs, AReg, InnerS, Body),
    conflict_finish(Kind, Body, Tok, AIndex, AIndex, Items),
    nest_term(Funs, Inner, InnerTerm),
    Good =.. [OuterFun, InnerTerm, Outer],
    Bad =.. [OuterFun, InnerTerm, Inner],
    Queries = [[Good], [Bad]].

beside_head(OuterFun, Funs, AReg, InnerS, Body) :-
    format(string(OS), '~w/2', [OuterFun]),
    beside_nest(1, Funs, InnerS, Nest),
    append(Nest, [unify_variable(AReg)], After),
    Body = [get_structure(OS, "A1"), unify_variable("X1")|After].

beside_nest(Level, [F], InnerS, [get_structure(FS, X), unify_constant(InnerS)]) :- !,
    conflict_x(Level, X),
    format(string(FS), '~w/1', [F]).
beside_nest(Level, [F|Fs], InnerS, [get_structure(FS, X), unify_variable(XN)|Rest]) :-
    conflict_x(Level, X),
    Level1 is Level + 1,
    conflict_x(Level1, XN),
    format(string(FS), '~w/1', [F]),
    beside_nest(Level1, Fs, InnerS, Rest).

arity_axes(ci, 1, 1, 0) :- !.
arity_axes(ci, 2, 1, 2) :- !.
arity_axes(ci, 3, 2, 1) :- !.
arity_axes(ci, 4, 3, 0) :- !.
arity_axes(extra, _, Declared, Operand) :-
    random_member(Declared, [1, 2, 3]),
    numlist(0, 6, Ms0),
    selectchk(Declared, Ms0, Ms),
    random_member(Operand, Ms).

conflict_pair(Outer, Inner) :-
    random_member(Outer, [a, b, c, d]),
    selectchk(Outer, [a, b, c, d], Rest),
    random_member(Inner, Rest).

pinned_args(Arity, Pos, Const, Args) :-
    length(Args, Arity),
    nth1(Pos, Args, Const).

conflict_callee(Mode, Shape, I, Args, Tok) :-
    length(Args, Arity),
    format(atom(Name), 'wcc2_cf_~w_~w_~d', [Mode, Shape, I]),
    assert_fuzz_fact(Name, Args),
    format(string(Tok), '~w/~d', [Name, Arity]).

% p(f(g(...)), Later). The nested block writes Conflict; the following
% argument writes it again. Flatten emits the second write first.
reuse_head(OuterFun, Funs, Conflict, Body) :-
    format(string(OS), '~w/2', [OuterFun]),
    nest_block(1, Funs, Conflict, Nest),
    append(Nest, [unify_variable(Conflict)], After),
    Body = [get_structure(OS, "A1"), unify_variable("X1")|After].

nest_block(Level, [F], Conflict, [get_structure(FS, X), unify_variable(Conflict)]) :- !,
    conflict_x(Level, X),
    format(string(FS), '~w/1', [F]).
nest_block(Level, [F|Fs], Conflict,
           [get_structure(FS, X), unify_variable(XN)|Rest]) :-
    conflict_x(Level, X),
    Level1 is Level + 1,
    conflict_x(Level1, XN),
    format(string(FS), '~w/1', [F]),
    nest_block(Level1, Fs, Conflict, Rest).

nest_term([F], Arg, Term) :- !,
    Term =.. [F, Arg].
nest_term([F|Fs], Arg, Term) :-
    nest_term(Fs, Arg, Inner),
    Term =.. [F, Inner].

reuse_queries(OuterFun, Funs, Inner, Outer, [[Good], [Bad]]) :-
    nest_term(Funs, Inner, InnerTerm),
    nest_term(Funs, Outer, SwappedInner),
    Good =.. [OuterFun, InnerTerm, Outer],
    Bad =.. [OuterFun, SwappedInner, Inner].

conflict_x(N, Reg) :-
    format(string(Reg), 'X~d', [N]).

conflict_finish(execute, Body, Tok, _Declared, _Operand, Items) :- !,
    append(Body, [execute(Tok)], Items).
conflict_finish(call, Body, Tok, _Declared, Operand, Items) :-
    format(string(Count), '~d', [Operand]),
    append([allocate|Body], [call(Tok, Count), deallocate, proceed], Items).

% Pass A1 through and, for arity > 1, pin the other arguments to Const
% so the callee's declared arity is what the oracle actually calls.
arity_body(1, _Const, [
    get_variable("X1", "A1"),
    put_value("X1", "A1")
]) :- !.
arity_body(N, Const, Body) :-
    N > 1,
    atom_string(Const, CS),
    arity_puts(2, N, CS, Puts),
    append([get_variable("X1", "A1"), put_value("X1", "A1")], Puts, Body).

arity_puts(I, N, _, []) :- I > N, !.
arity_puts(I, N, CS, [put_constant(CS, Reg)|Rest]) :-
    format(string(Reg), 'A~d', [I]),
    I1 is I + 1,
    arity_puts(I1, N, CS, Rest).

:- end_tests(wam_circuit_compound).
