:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_body_shape.pl - classify predicate bodies for GPU row lowering.
%
% First slice of docs/proposals/PTX_PREDICATE_BODIES.md (section 6, item 1).
% It labels each clause of a predicate, and of every predicate it calls,
% with the body shapes of that note (S1-S6), or with the reason a goal has
% none and the tier it would fall back to. It generates no code.
%
%   ?- ptx_body_shape(near/4, Program, Report).
%
% Program is a list of clauses and directives (`:- D`). The directives it
% reads:
%
%   :- mode(near(+, +, +, -)).          declared mode (+ input, - output),
%                                       spelled as the repository's mode/1
%   :- ptx_table(parent/2, [key([1])]). a fact table loaded later; key(Ps):
%                                       at most one fact per key;
%                                       max_answers(N): at most N facts per
%                                       value of a call's bound arguments.
%                                       Each is a load check in the report's
%                                       obligations, and facts in Program
%                                       are checked against it now;
%                                       ids(Ps): those columns hold IDs
%                                       (checked in 1..N by the row
%                                       lowering, slice 3);
%                                       padding(Steps): how the row lowering
%                                       pads a scan's table, e.g. [3, 7]
%                                       (PTX_STEPPED_PADDING_DESIGN.md). It
%                                       changes no answer
%   :- ptx_bound(anc/2, max_depth(64)). bound on a recursion's depth
%   :- ptx_named(tree_distance/3).      has a named method (its own kernel)
%   :- ptx_disjoint(root/1, parent/2).  no key has facts in both tables,
%                                       checked when the facts are loaded
%   :- ptx_list_output(all/2, 2, max_length(8)).
%                                       head output 2 of all/2 is a list
%                                       of at most 8 answers, built by
%                                       one findall/3 in the predicate's
%                                       own clauses (note S5, §10.4). A
%                                       list that stays inside a clause
%                                       needs no declaration (§10.8). An
%                                       answer is an integer or a flat term
%                                       such as Y-D (§10.9)
%   :- dynamic(root/1).                 a fact table with no declared key
%
% Static facts in Program are a table too; their functionality is checked
% on the facts themselves.
%
% Only the predicate asked about needs a mode. Callees take the mode of
% each call: an argument bound at the call is an input. Determinism is
% inferred and checked for that mode, never taken from a declaration
% (note section 1, [dot]). Outside an aggregate, "at most one answer" means
% at most one distinct answer: a goal whose arguments are all bound is a
% yes/no test, and two proofs of it are one answer. Inside an aggregate
% every proof counts, as in SWI's aggregate_all(count, ...), so the same
% goal is classified by its number of proofs ([dot] on #4515).
%
% The report is a dict:
%
%   report{predicate, mode, verdict, determinism, role, shapes,
%          clauses, callees, obligations, hints}
%
%   verdict      lowerable, or refused(Reason, tier(Tier)) with Tier one of
%                wam, host, array, none (no tier: a mode error or an
%                unknown predicate)
%   determinism  det(single_clause | exclusive(Proofs) | walk(unroll(K)))
%                or test (no outputs), or none when refused
%   role         production, or parity_check when the predicate has a
%                named method (note section 4: the generic lowering of a
%                predicate with named methods is a parity check)
%   clauses      [clause(I, shapes(Ss), Labels) | clause(I, refused(G, R))]
%   callees      [callee(PI, ModeHead, Kind, How, Clauses)]
%   obligations  checks the classification relies on that only the loaded
%                facts can settle, e.g. load_check(at_most_one(parent/2,
%                key([1])))
%   hints        materialize(PI): a callee whose answer depends on one input
%                and whose body walks or aggregates (note S4, way 3)
%
% Labels (one per goal; nested for if-then-else, negation, aggregates):
%   S1  member(PI, key(Ps))   lookup(PI, key(Ps))   scan(PI, max(N))
%       first(PI, key(Ps))   the key's first fact (§10.11)
%   S2  arith(Prims)  compare(Op, Prims)  match(const|eq)  bind(const|var)
%       with Prims a subset of [affine, reglu_product, select]
%   S3  if_then_else(Cond, Then, Else)  negation(Labels)  fail
%   S4  recursive_call(PI)
%   S5  aggregate(Op, slots(N), Labels)   N = per-row slots of the generic
%       unrolling (the product of the enumeration and test sizes inside)
%       findall(max_length(M), slots(N), Labels)   a list output (§10.4)
%       findall(local, slots(N), Labels)   a list the clause keeps (§10.8)
%       findall(returned, slots(N), Labels)   a list a helper hands to its
%       caller (§10.12)
%       written_list(Kind, slots(N))   L = [...] with N items; Kind as for
%       findall (§10.14)
%       list_length   list_nth(0|1)   a read of either (§10.8)
%       list_fold(slots(N), Labels)   foldl/4 over either (§10.9): the
%       step's labels, run once per slot
%   S6  call(PI, inline, test|det|enum(N))   call(PI, prior_launch)
%
% Tested by tests/test_ptx_body_shape.pl.

:- module(ptx_body_shape, [
    ptx_body_shape/3,          % +Name/Arity, +Program, -Report
    ptx_body_shape_file/4,     % +File, +Directives, +Name/Arity, -Report
    ptx_body_shape_print/1,    % +Report
    shape_reason_tier/2,       % +Reason, -Tier
    ptx_shape_context/2,       % +Program, -Context
    ptx_clauses_overlap/4      % +Context, +Name/Arity, +Mode, -Overlap
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(ordsets)).
:- use_module(library(pairs)).
:- use_module(ptx_list_fold).

% ---------------------------------------------------------------------------
% Entry points

%% ptx_body_shape(+Name/Arity, +Program, -Report)
ptx_body_shape(PI, Program0, Report) :-
    must_be(list, Program0),
    ptx_fold_program(Program0, Program, Taken),   % the steps of folds over flat terms (§10.9)
    build_ctx(Program, Ctx0),
    Ctx = Ctx0.put(fold_names_taken, Taken),
    (   PI = Name/Arity, atom(Name), integer(Arity)
    ->  true
    ;   type_error(predicate_indicator, PI)
    ),
    (   memberchk(named(PI), Ctx.named) -> Role = parity_check ; Role = production ),
    (   ctx_mode(Ctx, PI, Mode)
    ->  mode_head(PI, Mode, ModeHead),
        once(classify_pred(PI, Mode, det, Ctx, [], Pred)),
        top_verdict(Pred, Verdict, Det),
        Pred = pred(_, _, _, _, Clauses, Obls0, Hints0, Callees0, work(Work, Items), OutLists),
        ( Items == true -> Slots = Work ; Slots = none ),
        sort(Obls0, Obls),
        sort(Hints0, Hints),
        dedup_callees(Callees0, Callees),
        pred_shapes(Pred, Callees, Shapes)
    ;   ModeHead = none,
        Verdict = refused(no_mode(PI), tier(none)),
        Det = none, Shapes = [], Clauses = [], Callees = [],
        Obls = [], Hints = [], Slots = none, OutLists = []
    ),
    Report = report{predicate:PI, mode:ModeHead, verdict:Verdict,
                    determinism:Det, role:Role, shapes:Shapes,
                    clauses:Clauses, callees:Callees,
                    obligations:Obls, hints:Hints, item_slots:Slots,
                    list_outputs:OutLists}.

%% ptx_body_shape_file(+File, +Directives, +Name/Arity, -Report)
%  Read File's clauses (without loading it) and add Directives, a list of
%  directive bodies such as mode(tree_distance(+, +, -)).
ptx_body_shape_file(File, Directives, PI, Report) :-
    read_program(File, Terms),
    findall((:- D), member(D, Directives), Extra),
    append(Terms, Extra, Program),
    ptx_body_shape(PI, Program, Report).

read_program(File, Terms) :-
    setup_call_cleanup(
        open(File, read, In),
        read_terms(In, Terms),
        close(In)).

read_terms(In, Terms) :-
    read_term(In, T, []),
    (   T == end_of_file
    ->  Terms = []
    ;   Terms = [T|Rest],
        read_terms(In, Rest)
    ).

top_verdict(pred(_, _, Kind, How, _, _, _, _, _, _), Verdict, Det) :-
    (   Kind = refused(R)
    ->  Verdict = refused(R, tier(T)), shape_reason_tier(R, T), Det = none
    ;   Kind = enum(_, Why)
    ->  shape_reason_tier(Why, T), Verdict = refused(Why, tier(T)), Det = none
    ;   Kind = test(_)
    ->  Verdict = lowerable, Det = test
    ;   Verdict = lowerable, Det = det(How)
    ).

% ---------------------------------------------------------------------------
% Program context

%% ptx_shape_context(+Program, -Context)
%  Program read once, for ptx_clauses_overlap/4.
ptx_shape_context(Program, Ctx) :- build_ctx(Program, Ctx).

%% ptx_clauses_overlap(+Context, +PI, +Mode, -Overlap)
%  Overlap is none when every two clauses of PI exclude each other in Mode (a
%  list of + and -), else I-J, the first two that are not shown to. The proof
%  is the classifier's own (S3), so its obligations hold here too.
ptx_clauses_overlap(Ctx, PI, Mode, Overlap) :-
    pred_clauses(Ctx, PI, Cls),
    once(exclusive_all(Mode, Ctx, Cls, _, _, Overlap)).

build_ctx(Program, Ctx) :-
    foldl(add_item, Program,
          ctx{clauses:[], modes:[], tables:[], bounds:[], named:[],
              disjoint:[], dynamic:[], lists:[], list_args:[], widths:[]}, Ctx0),
    reverse(Ctx0.clauses, Cls),
    Ctx = Ctx0.put(clauses, Cls).

add_item((:- D), C0, C) :- !, add_directive(D, C0, C).
add_item((H :- B), C0, C) :- !, add_clause(H, B, C0, C).
add_item(H, C0, C) :- add_clause(H, true, C0, C).

add_clause(H, B, C0, C) :-
    (   callable(H) -> true ; type_error(callable, H) ),
    C = C0.put(clauses, [H-B|C0.clauses]).

add_directive(mode(Spec), C0, C) :- !,
    Spec =.. [Name|Ms],
    length(Ms, Arity),
    (   maplist(mode_arg, Ms) -> true ; domain_error(mode_spec, Spec) ),
    C = C0.put(modes, [mode(Name/Arity, Ms)|C0.modes]).
add_directive(ptx_table(PI, Opts), C0, C) :- !,
    check_table_decl(PI, Opts),
    C = C0.put(tables, [table(PI, Opts)|C0.tables]).
add_directive(ptx_bound(PI, max_depth(K)), C0, C) :- !,
    must_be(nonneg, K),
    C = C0.put(bounds, [bound(PI, K)|C0.bounds]).
add_directive(ptx_named(PI), C0, C) :- !,
    C = C0.put(named, [named(PI)|C0.named]).
add_directive(ptx_list_output(PI, Pos, max_length(M)), C0, C) :- !,
    (   PI = N/A, atom(N), integer(A), integer(Pos), Pos >= 1, Pos =< A
    ->  true
    ;   domain_error(ptx_list_output, ptx_list_output(PI, Pos, max_length(M)))
    ),
    must_be(nonneg, M),
    % [dot] on 9cff8d7: two different maxima for one output would let the
    % classifier, the lowering and the oracle each read another one.
    (   member(list_output(PI, Pos, M0), C0.lists), M0 \== M
    ->  domain_error(one_ptx_list_output_per_position,
                     ptx_list_output(PI, Pos, max_length(M0)) - max_length(M))
    ;   true
    ),
    C = C0.put(lists, [list_output(PI, Pos, M)|C0.lists]).
% The row lowering's widths([PI-W, ..]), which it checks: no scan of PI goes
% over more than W facts. The load checks stay those of the declaration.
add_directive('$ptx_scan_width'(PI, W), C0, C) :- !,
    C = C0.put(widths, [PI-W|C0.widths]).
add_directive(ptx_disjoint(A, B), C0, C) :- !,
    C = C0.put(disjoint, [disjoint(A, B)|C0.disjoint]).
add_directive(dynamic(Spec), C0, C) :- !,
    pi_list(Spec, PIs),
    append(PIs, C0.dynamic, Ds),
    C = C0.put(dynamic, Ds).
add_directive(_, C, C).                 % other directives are not about shapes

check_table_decl(PI, Opts) :-
    (   PI = N/A, atom(N), integer(A), A >= 0 -> true
    ;   type_error(predicate_indicator, PI)
    ),
    must_be(list, Opts),
    forall(member(O, Opts), table_option(O, A)).

table_option(key(Ps), A) :- !,
    (   is_list(Ps), Ps \== [],
        forall(member(P, Ps), ( integer(P), P >= 1, P =< A )),
        sort(Ps, S), length(S, L), length(Ps, L)
    ->  true
    ;   domain_error(key_positions_within(1, A), key(Ps))
    ).
table_option(ids(Ps), A) :- !,
    (   is_list(Ps),
        forall(member(P, Ps), ( integer(P), P >= 1, P =< A ))
    ->  true
    ;   domain_error(id_positions_within(1, A), ids(Ps))
    ).
table_option(max_answers(N), _) :- !,
    (   integer(N), N >= 1 -> true ; domain_error(positive_integer, max_answers(N)) ).
table_option(padding(Ss), _) :- !,
    (   is_list(Ss), Ss \== [],
        forall(member(S, Ss), ( integer(S), S >= 1 )),
        sort(Ss, Ss)
    ->  true
    ;   domain_error(ascending_positive_integers, padding(Ss))
    ).
table_option(O, _) :-
    domain_error(ptx_table_option, O).

mode_arg(+).
mode_arg(-).

pi_list(V, _) :- var(V), !, instantiation_error(V).
pi_list((A, B), L) :- !, pi_list(A, LA), pi_list(B, LB), append(LA, LB, L).
pi_list(L, L) :- is_list(L), !.
pi_list(PI, [PI]).

ctx_mode(Ctx, PI, Mode) :- memberchk(mode(PI, Mode), Ctx.modes).

mode_head(Name/_, Mode, Head) :- Head =.. [Name|Mode].

pred_clauses(Ctx, Name/Arity, Cls) :-
    functor(H, Name, Arity),
    findall(H1-B1, ( member(H0-B0, Ctx.clauses),
                     subsumes_term(H, H0),
                     copy_term(H0-B0, H1-B1) ), Cls).

% A predicate is a fact table when it is declared one, or declared dynamic
% with no clauses, or every clause is a ground fact.
% A declared table may also have facts in the program; they are checked
% against the declaration. A declared table with any other clause is
% refused: the declaration would hide a computed relation ([dot] on #4515).
table_kind(Ctx, PI, Kind) :-
    memberchk(table(PI, Opts), Ctx.tables), !,
    pred_clauses(Ctx, PI, Cls),
    (   forall(member(C, Cls), ground_fact(C))
    ->  Kind = declared(Opts, Cls)
    ;   Kind = declared_with_rules
    ).
table_kind(Ctx, PI, Kind) :-
    pred_clauses(Ctx, PI, Cls),
    (   Cls == []
    ->  memberchk(PI, Ctx.dynamic), Kind = declared([], [])
    ;   forall(member(H-B, Cls), (B == true, ground(H))),
        Kind = static(Cls)
    ).

ground_fact(H-B) :- B == true, ground(H).

% ---------------------------------------------------------------------------
% Classifying a predicate for one mode
%
% pred(PI, Mode, Kind, How, Clauses, Obligations, Hints, Callees, Work, Lists)
%   Kind: test(Cost) | det(Cost) | enum(Size, Why) | refused(Reason)
%   Size: an integer, or unbounded(Why)
%   Work: work(N, Items). N bounds the slots one call goes over: each fact
%         slot, list item and call, as often as the proofs before it reach it.
%         Items is true when a list's items are among them (member/2, §10.10)
%         or when a list goes from one predicate to another (§10.12)
%   Lists: Pos-list(Shape, Slots) for each output that is a list (§10.12)
%
% Ctx.list_args holds the same pairs for the inputs that are lists: a call
% is classified for the shape and the slots of the lists it hands on. A
% recursive call hands on the same ones (§10.13).

classify_pred(PI, Mode, Cx, Ctx, Stack, Pred) :-
    classify_pred(PI, Mode, Mode, Cx, Ctx, Stack, Pred).

classify_pred(PI, Mode, TMode, Cx, Ctx, Stack, Pred) :-
    (   table_kind(Ctx, PI, TK)
    ->  classify_table(PI, TMode, TK, Cx, Pred0),
        scan_width(Ctx, Pred0, Pred)
    ;   pred_clauses(Ctx, PI, Cls), Cls \== []
    ->  classify_rules(PI, Mode, Cx, Ctx, Stack, Cls, Pred)
    ;   Pred = pred(PI, Mode, refused(unknown_predicate(PI)), none, [], [], [], [], work(1, false), [])
    ).

% frames(+K, +Calls, -N): the calls of a recursion with K levels below the
% first, each frame making Calls: 1 + Calls + ... + Calls^K. A declared depth
% can be large, so the sum stops at 2^53, past any limit it is compared with
% ([dot] on #4627).
frames(_, 0, 1) :- !.
frames(K, 1, N) :- !, N is K + 1.
frames(K, C, N) :- frames(K, C, 1, N).

frames(K, C, N0, N) :-
    Cap is 2**53,
    (   K =:= 0 -> N = N0
    ;   N0 >= Cap -> N = Cap
    ;   N1 is 1 + C * N0, K1 is K - 1, frames(K1, C, N1, N)
    ).

% Tables (S1). Outside an aggregate a call with no outputs only asks
% whether a fact exists. Inside one, it counts proofs, so duplicate facts
% count as SWI counts them ([dot] on #4515).
classify_table(PI, Mode, TK, Cx, pred(PI, Mode, Kind, facts, [], Obls, [], [], work(Work, false), [])) :-
    positions(Mode, +, Bs),
    positions(Mode, -, Os),
    (   TK == declared_with_rules
    ->  Kind = refused(declared_table_has_rules(PI)), Obls = []
    ;   Os == [], Cx \== agg
    ->  Kind = test(1), Obls = []
    ;   Bs == []
    ->  Kind = refused(table_axis(PI)), Obls = []
    ;   table_answers(PI, TK, Bs, Kind, Obls)
    ),
    ( Kind = enum(N, _), integer(N) -> Work = N ; Work = 1 ).

% scan_width(+Ctx, +Pred0, -Pred): a scan of at most W facts, where the
% lowering has set that width (the rows over it end incomplete).
scan_width(Ctx, pred(PI, Mode, enum(N, Why), facts, Cs, Os, Hs, As, work(_, I), Ls),
           pred(PI, Mode, enum(W, Why), facts, Cs, Os, Hs, As, work(W, I), Ls)) :-
    integer(N), memberchk(PI-W, Ctx.widths), W < N, !.
scan_width(_, Pred, Pred).

% table_answers(+PI, +TableKind, +BoundPositions, -Kind, -Obligations)
table_answers(PI, static(Cls), Bs, Kind, []) :-
    static_answers(Cls, Bs, Max),
    (   Max =< 1 -> Kind = det(1) ; Kind = enum(Max, nondeterministic(PI)) ).
table_answers(PI, declared(Opts, Facts), Bs, Kind, Obls) :-
    (   memberchk(key(Key), Opts), subset(Key, Bs)
    ->  Decl = key(Key), Limit = 1, Ps = Key,
        K0 = det(1), O0 = [load_check(at_most_one(PI, key(Key)))]
    ;   memberchk(max_answers(N), Opts)
    ->  Decl = max_answers(N), Limit = N, Ps = Bs,
        K0 = enum(N, nondeterministic(PI)),
        O0 = [load_check(at_most_answers(N, PI, key(Bs)))]
    ;   Decl = none
    ),
    (   Decl == none
    ->  Kind = enum(unbounded(unbounded(PI)), nondeterministic(PI)), Obls = []
    ;   Facts \== [], static_answers(Facts, Ps, Max), Max > Limit
    ->  Kind = refused(table_exceeds_declaration(PI, Decl, Max)), Obls = []
    ;   Kind = K0, Obls = O0
    ).

table_label(PI, Mode, Kind, Label) :-
    positions(Mode, +, Bs),
    (   Kind = enum(N, _) -> ( integer(N) -> Label = scan(PI, max(N)) ; Label = scan(PI, unbounded) )
    ;   \+ memberchk(-, Mode) -> Label = member(PI, key(Bs))
    ;   Kind = test(_) -> Label = member(PI, key(Bs))
    ;   Label = lookup(PI, key(Bs))
    ).

static_answers(Cls, Bs, Max) :-
    findall(Key, ( member(H-_, Cls), H =.. [_|As], args_at(Bs, As, Key) ), Keys),
    msort(Keys, Sorted),
    clumped_counts(Sorted, Counts),
    max_list([0|Counts], Max).

clumped_counts(Sorted, Counts) :-
    findall(K-1, member(K, Sorted), Pairs),
    clumped_pairs(Pairs, Counts).

clumped_pairs([], []).
clumped_pairs([K-_|T], [N|Ns]) :-
    take_same(K, T, 1, N, Rest),
    clumped_pairs(Rest, Ns).

take_same(K, [K1-_|T], N0, N, Rest) :- K1 == K, !, N1 is N0 + 1, take_same(K, T, N1, N, Rest).
take_same(_, Rest, N, N, Rest).

positions(Mode, M, Ps) :-
    findall(I, nth1(I, Mode, M), Ps).

args_at([], _, []).
args_at([P|Ps], As, [V|Vs]) :- nth1(P, As, V), args_at(Ps, As, Vs).

% Rules.
classify_rules(PI, Mode, Cx, Ctx, Stack, Cls, Pred) :-
    Env = env(PI, Mode, Ctx, [PI|Stack]),
    numlist_for(Cls, Is),
    maplist(classify_clause(Env, Cx), Is, Cls, CRs),
    collect_extras(CRs, Obls0, Hints, Callees),
    (   member(cr(_, refused(_, R), _), CRs)
    ->  Kind = refused(R), How = none, Obls = Obls0, Lists = []
    ;   list_outputs(PI, Mode, CRs, Lists, R), R \== none
    ->  Kind = refused(R), How = none, Obls = Obls0
    ;   list_outputs(PI, Mode, CRs, Lists, none),
        combine_clauses(PI, Mode, Cx, Ctx, Cls, CRs, Kind, How, Obls1),
        append(Obls0, Obls1, Obls)
    ),
    maplist(clause_report, CRs, Clauses),
    rules_work(How, CRs, Work),
    Pred = pred(PI, Mode, Kind, How, Clauses, Obls, Hints, Callees, Work, Lists).

% list_outputs(+PI, +Mode, +ClauseResults, -Lists, -Refused): the outputs
% that are lists (note §10.12), Pos-list(Shape, Slots). Such an output is a
% list of one shape in every clause; its slots are those of all the clauses,
% one after the other. Refused is why not, or none.
list_outputs(PI, Mode, CRs, Lists, R) :-
    positions(Mode, -, Ps),
    foldl(list_output(CRs), Ps, Lists0, none, Bad),
    exclude(==(none), Lists0, Lists),
    (   ( Bad \== none ; Lists \== [] ), member(cr(_, _, X), CRs), X.rec > 0
    ->  R = list_through_recursion(PI)
    ;   Bad \== none
    ->  R = list_output_not_a_list_in_every_clause(PI, Bad)
    ;   R = none
    ).

list_output(CRs, P, List, Bad0, Bad) :-
    findall(L, ( member(cr(_, _, X), CRs), H = X.head, arg(P, H, A),
                 ( list_value(A, X, L0) -> L = L0 ; L = none ) ), Ls),
    sort(Ls, Set),
    (   Set == [none]
    ->  List = none, Bad = Bad0
    ;   findall(S, member(list(S, _), Set), Ss), ptx_list_shapes(Ss, Shape),
        \+ memberchk(none, Set)
    ->  findall(N, member(list(_, N), Ls), Ns), sum_list(Ns, N1),
        List = P-list(Shape, N1), Bad = Bad0
    ;   List = none, Bad = P
    ).

% list_value(+A, +St, -List): A is a list there, list(Shape, Slots). One that
% a first-proof search has built can't be read after it (gone, note §10.10).
list_value(A, St, L) :-
    var(A), member(list(A1, Shape, N), St.lists), A1 == A, !,
    ( Shape == gone -> refuse(list_not_built_here(output)) ; L = list(Shape, N) ).

% A call goes over every clause, and a bounded recursion over them again for
% each call of itself, level by level.
rules_work(How, CRs, work(N, Items)) :-
    findall(W-C, ( member(cr(_, _, X), CRs), W = X.work, C = X.self ), WCs),
    pairs_keys_values(WCs, Ws, Cs),
    sum_list(Ws, N0),
    sum_list(Cs, Calls),
    (   ( How = walk(unroll(K)) ; How = walk(test(K)) ; How = walk(enumerate(S)), K is S - 1 )
    ->  frames(K, Calls, Frames), N is (N0 + 1) * Frames
    ;   N is N0 + 1
    ),
    ( member(cr(_, _, X), CRs), X.items == true -> Items = true ; Items = false ).

numlist_for(L, Is) :- length(L, N), numlist(1, N, Is0), ( N == 0 -> Is = [] ; Is = Is0 ).

collect_extras(CRs, Obls, Hints, Callees) :-
    findall(O, ( member(cr(_, _, X), CRs), member(O, X.obls) ), Obls),
    findall(H, ( member(cr(_, _, X), CRs), member(H, X.hints) ), Hints),
    findall(C, ( member(cr(_, _, X), CRs), member(C, X.callees) ), Callees).

clause_report(cr(I, ok(Labels), _), clause(I, shapes(Ss), Labels)) :- !,
    labels_shapes(Labels, Ss).
clause_report(cr(I, refused(G, R), _), clause(I, refused(G, R))).

% Inside an aggregate a predicate with no outputs still counts its proofs,
% so it is classified as if it had outputs ([dot] on #4515).
combine_clauses(PI, Mode, Cx, Ctx, Cls, CRs, Kind, How, Obls) :-
    (   ( memberchk(-, Mode) ; enumerates(Cx) ) -> HasOut = true ; HasOut = false ),
    findall(I-X, member(cr(I, ok(_), X), CRs), Infos),
    findall(I-R, ( member(I-X, Infos), R = X.rec, R > 0 ), RecIs),
    (   RecIs \== []
    ->  combine_recursion(PI, Mode, Ctx, Cls, Infos, RecIs, HasOut, Kind, How, Obls)
    ;   HasOut == false
    ->  findall(X, member(_-X, Infos), Xs0), maplist(get_slots, Xs0, Ss),
        max_list([1|Ss], Cost), Kind = test(Cost), How = test, Obls = []
    ;   Infos = [_-X]
    ->  How = single_clause, Obls = [],
        (   X.size == 1 -> Kind = det(X.slots) ; Kind = enum(X.size, X.why) )
    ;   exclusive_all(Mode, Ctx, Cls, Proofs, Obls, Overlap)
    ->  (   Overlap = none
        ->  How = exclusive(Proofs),
            findall(X, member(_-X, Infos), Xs), maplist(get_size, Xs, Sizes),
            (   forall(member(S, Sizes), S == 1)
            ->  maplist(get_slots, Xs, Sls), max_list(Sls, C), Kind = det(C)
            ;   max_size(Sizes, Max), first_why(Xs, Why), Kind = enum(Max, Why)
            )
        ;   How = overlapping(Overlap), Obls = [],
            findall(X, member(_-X, Infos), Xs), maplist(get_size, Xs, Sizes),
            sum_size(Sizes, Sum),
            Kind = enum(Sum, overlapping_clauses(PI, Overlap))
        )
    ).

get_slots(X, X.slots).
get_size(X, X.size).

first_why(Xs, Why) :- member(X, Xs), X.size \== 1, !, Why = X.why.

combine_recursion(PI, Mode, Ctx, Cls, Infos, RecIs, HasOut, Kind, How, Obls) :-
    (   member(_-R, RecIs), R > 1
    ->  Kind = refused(nonlinear_recursion(PI)), How = none, Obls = []
    ;   \+ memberchk(bound(PI, _), Ctx.bounds)
    ->  Kind = refused(unbounded(PI)), How = none, Obls = []
    ;   member(I-_, RecIs), memberchk(I-X, Infos), X.fanout \== none
    ->  Kind = refused(unbounded(PI, fanout(X.fanout))), How = none, Obls = []
    ;   memberchk(bound(PI, K), Ctx.bounds),
        Steps is K + 1,
        findall(S, ( member(I-X, Infos), \+ memberchk(I-_, RecIs), S = X.size ), BaseSizes),
        sum_size(BaseSizes, BaseSum),
        (   HasOut == false
        ->  Kind = test(Steps), How = walk(test(K)), Obls = []
        ;   exclusive_all(Mode, Ctx, Cls, _, Obls0, none),
            forall(member(S, BaseSizes), S == 1)
        ->  Kind = det(Steps), How = walk(unroll(K)), Obls = Obls0
        ;   mul_size(Steps, BaseSum, Size),
            Kind = enum(Size, nondeterministic(PI)),
            How = walk(enumerate(Steps)), Obls = []
        )
    ).

max_size(Sizes, Max) :-
    (   member(S, Sizes), S = unbounded(_) -> Max = S ; max_list(Sizes, Max) ).

sum_size(Sizes, Sum) :-
    (   member(S, Sizes), S = unbounded(_) -> Sum = S ; sum_list(Sizes, Sum) ).

mul_size(unbounded(W), _, unbounded(W)) :- !.
mul_size(_, unbounded(W), unbounded(W)) :- !.
mul_size(A, B, C) :- C is A * B.

% ---------------------------------------------------------------------------
% Clause exclusivity (S3, T5): every pair of clauses must exclude each other
% in the mode, by their input heads or by their first guards.

exclusive_all(Mode, Ctx, Cls, Proofs, Obls, Overlap) :-
    length(Cls, N),
    findall(I-J, ( between(1, N, I), between(1, N, J), I < J ), Pairs),
    pair_proofs(Pairs, Mode, Ctx, Cls, [], Ps, [], Os, Overlap),
    sort(Ps, Proofs),
    sort(Os, Obls).

pair_proofs([], _, _, _, Ps, Ps, Os, Os, none).
pair_proofs([I-J|T], Mode, Ctx, Cls, Ps0, Ps, Os0, Os, Overlap) :-
    nth1(I, Cls, C1),
    nth1(J, Cls, C2),
    (   exclusive_pair(Mode, Ctx, C1, C2, Proof, O)
    ->  append(O, Os0, Os1),
        pair_proofs(T, Mode, Ctx, Cls, [Proof|Ps0], Ps, Os1, Os, Overlap)
    ;   Ps = Ps0, Os = Os0, Overlap = I-J
    ).

exclusive_pair(Mode, Ctx, C1, C2, Proof, Obls) :-
    copy_term(C1, H1-B1),
    copy_term(C2, H2-B2),
    H1 =.. [_|A1], H2 =.. [_|A2],
    positions(Mode, +, Bs),
    args_at(Bs, A1, In1),
    args_at(Bs, A2, In2),
    (   \+ In1 = In2
    ->  Proof = heads, Obls = []
    ;   In1 = In2,
        first_goal(B1, G1),
        first_goal(B2, G2),
        guards_disjoint(Ctx, G1, G2, Proof, Obls)
    ).

first_goal((A, _), G) :- !, first_goal(A, G).
first_goal(G, G).

guards_disjoint(_, G1, G2, guards, []) :-
    comparison(G1, X1, Y1, S1),
    comparison(G2, X2, Y2, S2),
    (   X1 == X2, Y1 == Y2 -> T2 = S2
    ;   X1 == Y2, Y1 == X2 -> flip_rel(S2, T2)
    ),
    ord_intersection(S1, T2, []), !.
guards_disjoint(_, G1, G2, negation, []) :-
    (   G2 = (\+ N), N == G1
    ;   G1 = (\+ N), N == G2
    ), !.
guards_disjoint(Ctx, G1, G2, disjoint(P1, P2), [load_check(disjoint_keys(P1, P2))]) :-
    callable(G1), callable(G2),
    G1 =.. [N1, K1|_], G2 =.. [N2, K2|_],
    K1 == K2,
    functor(G1, N1, Ar1), functor(G2, N2, Ar2),
    P1 = N1/Ar1, P2 = N2/Ar2,
    (   memberchk(disjoint(P1, P2), Ctx.disjoint)
    ;   memberchk(disjoint(P2, P1), Ctx.disjoint)
    ), !.

% comparison(+Goal, -Left, -Right, -Relation): Relation is the ordered set
% of outcomes of Left vs Right (lt, eq, gt) the goal accepts.
comparison(G, X, Y, S) :-
    compound(G), G =.. [Op, X, Y],
    rel(Op, S).

rel(<,   [lt]).
rel(=<,  [eq, lt]).
rel(=:=, [eq]).
rel(=\=, [gt, lt]).
rel(>=,  [eq, gt]).
rel(>,   [gt]).

flip_rel(S, F) :- maplist(flip1, S, F0), sort(F0, F).
flip1(lt, gt).
flip1(gt, lt).
flip1(eq, eq).

% ---------------------------------------------------------------------------
% One clause

classify_clause(Env, Cx, I, H-B, cr(I, Result, Extras)) :-
    var_counts(H-B, Counts),
    St0 = st{bound:[], size:1, slots:1, rec:0, fanout:none, why:none,
             obls:[], hints:[], callees:[], head:H, body:B, lists:[],
             work:0, self:0, items:false, maybe:[]},
    catch(( head_in(H, Env, St0, St1, HLabels, OutArgs),
            body(B, Env, Counts, Cx, St1, St2, BLabels),
            outputs_bound(OutArgs, St2, OLabels),
            append([HLabels, BLabels, OLabels], Labels),
            Result = ok(Labels),
            Extras = St2
          ),
          shape_refused(R, G),
          ( shown(G, H, R, Shown, RShown),
            Result = refused(Shown, RShown),
            Extras = St0 )).

shown(G, H, R, Shown, RShown) :-
    (   G == none -> T = H ; T = G ),
    copy_term(T-R, Shown-RShown),
    numbervars(Shown-RShown, 0, _).

refuse(R) :- throw(shape_refused(R, none)).

head_in(H, Env, St0, St, Labels, OutArgs) :-
    Env = env(_, Mode, _, _),
    H =.. [_|As],
    pairs_keys_values(Pairs, Mode, As),
    numlist_for(As, Ps),
    foldl(head_arg(Env), Ps, Pairs, St0-[]-[], St-Labels0-OutArgs0),
    reverse(Labels0, Labels),
    reverse(OutArgs0, OutArgs).

% An input that is a list (§10.12) is a variable of the head, met there once
% as an input, and its uses in the clause are those of any list.
head_arg(Env, P, (+)-A, St0-L-O, St-L-O) :-
    Env = env(_, _, Ctx, _),
    memberchk(P-list(Shape, N), Ctx.list_args), !,
    (   var(A) -> true ; refuse(list_argument_pattern(A)) ),
    list_uses(A, Env, St0, 1, arg(P)),
    add_list(A, Shape, N, St0, St).
head_arg(_, _, M-A, S0, S) :- head_arg(M-A, S0, S).

head_arg((+)-A, St0-L-O, St-L1-O) :- !,
    (   var(A)
    ->  (   is_bound(A, St0) -> L1 = [match(eq)|L], St = St0
        ;   L1 = L, add_bound([A], St0, St)
        )
    ;   atomic(A) -> L1 = [match(const)|L], St = St0
    ;   refuse(compound_term(A))
    ).
head_arg((-)-A, St-L-O, St-L-[A|O]) :-
    (   var(A) -> true
    ;   atomic(A) -> true
    ;   refuse(compound_term(A))
    ).

outputs_bound(OutArgs, St, Labels) :-
    foldl(output_arg(St), OutArgs, [], Labels0),
    reverse(Labels0, Labels).

output_arg(St, A, L, [bind(How)|L]) :-
    (   atomic(A) -> How = const
    ;   is_bound(A, St) -> How = var
    ;   refuse(output_not_bound(A))
    ).

% ---------------------------------------------------------------------------
% Bodies. Cx is det (one answer per row), agg (inside an aggregate) or first
% (inside a search for a first proof, note §10.11). In the last two a bounded
% enumeration is allowed. In agg every proof counts; in first a call with
% nothing left to bind is a yes/no test, as in det.

enumerates(agg).
enumerates(first).

body(G, _, _, Cx, St0, _, _) :-
    \+ enumerates(Cx), maybe_bound(G, St0, V), !,
    throw(shape_refused(maybe_bound(V), G)).
body(G, Env, Counts, Cx, St0, St, Labels) :-
    catch(goal(G, Env, Counts, Cx, St0, St, Labels),
          shape_refused(R, W),
          ( W == none -> throw(shape_refused(R, G)) ; throw(shape_refused(R, W)) )).

% maybe_bound(+G, +St, -V): G, no control construct, mentions a variable that
% an if-then-else before it binds in one branch only. A row has no wire for
% "bound in this row and free in that one", and to take it as free would let
% Z = 2 succeed where the branch taken had said Z = 1: refused ([dot] on
% #4627). In an enumeration each branch goes on by itself, with its own
% bindings, so there it is no question.
maybe_bound(G, St, V) :-
    nonvar(G), \+ control(G),
    mentions_maybe(G, St, V).

mentions_maybe(G, St, V) :-
    St.maybe \== [],
    term_variables(G, Vs), member(V, Vs), var_in(V, St.maybe),
    \+ is_bound(V, St), !.                    % bound on every path since

control((_, _)).
control((_ ; _)).
control((_ -> _)).
control(\+ _).
control(once(_)).

goal(V, _, _, _, _, _, _) :- var(V), !, refuse(meta_call(V)).
goal(true, _, _, _, St, St, []) :- !.
goal((A, B), Env, Counts, Cx, St0, St, Labels) :- !,
    body(A, Env, Counts, Cx, St0, St1, LA),
    body(B, Env, Counts, Cx, St1, St, LB),
    append(LA, LB, Labels).
goal((C -> T ; E), Env, Counts, Cx, St0, St, [if_then_else(LC, LT, LE)]) :- !,
    if_then_else(C, T, E, Env, Counts, Cx, St0, St, LC, LT, LE).
goal((C -> T), Env, Counts, Cx, St0, St, [if_then_else(LC, LT, LE)]) :- !,
    if_then_else(C, T, fail, Env, Counts, Cx, St0, St, LC, LT, LE).
goal((_ ; _), _, _, _, _, _, _) :- !, refuse(disjunction).
goal((\+ G), Env, Counts, Cx, St0, St, [negation(L)]) :- !,
    first_proof(G, Env, Counts, Cx, St0, SG, L),
    slots_after(St0, SG.slots, St1),
    merge_extras(SG, St1, St).
goal(!, _, _, _, _, _, _) :- !, refuse(cut).
goal(fail, _, _, _, St, St, [fail]) :- !.
goal(false, _, _, _, St, St, [fail]) :- !.
goal(once(G), Env, Counts, Cx, St0, St, L) :- !,
    first_proof(G, Env, Counts, Cx, St0, SG, L),
    slots_after(St0, SG.slots, St1),
    merge_extras(SG, St1.put(_{bound:SG.bound, maybe:SG.maybe, lists:SG.lists}), St).
goal(X is E, _, _, _, St0, St, [L]) :- !,
    arith_prims(E, St0, Ps),
    (   var(X), \+ is_bound(X, St0)
    ->  L = arith(Ps), add_bound([X], St0, St)
    ;   arith_prims(X, St0, PX), ord_union(Ps, PX, P2),
        L = compare(=:=, P2), St = St0
    ).
goal(G, _, _, _, St, St, [compare(Op, Ps)]) :-
    comparison(G, X, Y, _), !,
    functor(G, Op, _),
    arith_prims(X, St, PX), arith_prims(Y, St, PY),
    ord_union(PX, PY, Ps).
goal(X = Y, Env, _, Cx, St0, St, [L]) :-
    written_goal(X = Y, V, W), !,
    (   is_bound(V, St0) -> refuse(findall_list_not_fresh) ; true ),
    list_home(Env, V, Cx, St0, (=)/2, Kind),
    written_items(W, St0, Shape, N),
    add_list(V, Shape, N, St0, St),
    L = written_list(Kind, slots(N)).
goal(X = Y, _, _, _, St0, St, [L]) :- !, unify_goal(X, Y, St0, St, L).
goal(X == Y, _, _, _, St, St, [compare(==, [])]) :- !, both_bound(X, Y, St).
goal(X \== Y, _, _, _, St, St, [compare(\==, [])]) :- !, both_bound(X, Y, St).
goal(X \= Y, _, _, _, St, St, [compare(\=, [])]) :- !, both_bound(X, Y, St).
goal(aggregate_all(Spec, G, R), Env, Counts, _, St0, St, [aggregate(Op, slots(N), L)]) :- !,
    aggregate_spec(Spec, Op, E),
    sub_body(G, Env, Counts, agg, St0, SG, L),
    finite(SG.size),
    (   E == none -> true ; arith_prims(E, SG, _) ),
    N = SG.slots,
    (   var(R), \+ is_bound(R, St0)
    ->  add_bound([R], St0, St1)
    ;   St1 = St0
    ),
    slots_after(St1, N, St2),
    merge_extras(SG, St2, St).
goal(findall(T, G, L), Env, Counts, Cx, St0, St, [findall(Kind, slots(N), Lab)]) :- !,
    (   var(L), \+ is_bound(L, St0) -> true ; refuse(findall_list_not_fresh) ),
    list_home(Env, L, Cx, St0, findall/3, Kind),
    sub_body(G, Env, Counts, agg, St0, SG, Lab),
    finite(SG.size),
    (   ptx_term_shape(T, Shape, Fields),
        forall(member(X, Fields), ( integer(X) -> true ; var(X), is_bound(X, SG) ))
    ->  true
    ;   refuse(findall_template(T))
    ),
    N = SG.slots,
    add_list(L, Shape, N, St0, St1),
    slots_after(St1, N, St2),
    merge_extras(SG, St2, St).
goal(G, env(_, _, Ctx, _), _, _, St0, St, [Label]) :-
    list_consumer(G, L, Label, Reads, Out),
    functor(G, F, A),
    \+ user_pred(Ctx, F/A), !,                % the program's own length/2 wins
    list_built(L, F/A, St0, Shape, N),
    maplist(list_index(F/A, St0), Reads),
    (   ( Label == list_length ; Shape == scalar )
    ->  (   atomic(Out) -> true ; var(Out) -> true ; refuse(compound_term(Out)) )
    ;   % An element that is a flat term is read into its fields: a row has
        % no wire for the term itself.
        ptx_item_fields(Out, Shape, _) -> true
    ;   refuse(list_element_shape(F/A, Shape))
    ),
    add_bound(Out, St0, St1),
    add_work(N, St1, St).
goal(G, env(_, _, Ctx, _), Counts, Cx, St0, St, [list_member(How, slots(N))]) :-
    list_member(G, E, L, PI), \+ user_pred(Ctx, PI), !,
    list_built(L, PI, St0, Shape, N),
    ( ptx_item_fields(E, Shape, Es) -> true ; refuse(list_element_shape(PI, Shape)) ),
    add_work(N, St0, St1),
    (   PI == memberchk/2
    ->  How = first, add_bound(Es, St1.put(items, true), St)
    ;   enumerates(Cx)
    ->  How = each, member_each(PI, Es, N, St1, St)
    ;   % Where no one counts its proofs, a call with nothing left to bind is
        % a yes/no test, as a table's is.
        forall(( member(X, Es), var(X), \+ is_bound(X, St0) ), singleton(X, Counts))
    ->  How = test, St = St1.put(items, true)
    ;   refuse(nondeterministic(PI))
    ).
goal(foldl(S, L, A0, A), Env, Counts, _, St0, St, [list_fold(slots(N), Labels)]) :-
    Env = env(_, _, Ctx, _),
    \+ user_pred(Ctx, foldl/4), !,
    list_built(L, foldl/4, St0, Shape, N),
    fold_step(S, Shape, A0, A, Env, Counts, St0, SS, Labels),
    add_bound(A, St0, St1),
    slots_after(St1, N * SS.slots, St2),
    merge_extras(SS.put(_{work:N * (1 + SS.work), self:N * SS.self}), St2, St).
goal('$fold_step_shape'(T), _, _, _, _, _, _) :- !, refuse(fold_step_shape(T)).
goal(G, _, _, _, _, _, _) :-
    functor(G, F, A),
    variable_length(F/A), !,
    refuse(variable_length_output(F/A)).
goal(G, _, _, _, _, _, _) :-
    functor(G, F, A),
    side_effect(F/A), !,
    refuse(side_effect(F/A)).
goal(G, _, _, _, _, _, _) :-
    functor(G, call, A), A >= 1, !,
    refuse(meta_call(call/A)).
goal(G, Env, Counts, Cx, St0, St, Labels) :-
    callable(G),
    functor(G, F, A),
    Env = env(_, _, Ctx, _),
    (   user_pred(Ctx, F/A)
    ->  call_goal(G, F/A, Env, Counts, Cx, St0, St, Labels)
    ;   predicate_property(system:G, built_in)
    ->  refuse(no_primitive(F/A))
    ;   refuse(unknown_predicate(F/A))
    ).

user_pred(Ctx, PI) :-
    (   memberchk(named(PI), Ctx.named)
    ;   memberchk(table(PI, _), Ctx.tables)
    ;   memberchk(PI, Ctx.dynamic)
    ;   PI = N/A, functor(H, N, A), memberchk(H-_, Ctx.clauses)
    ), !.

% list_home(+Env, +L, +Cx, +St, +Builder, -Kind): L is about to be bound to a
% list, by a findall/3, by L = [...] or by a call of a helper that returns one.
% Kind is
%   max_length(M)  a list output (note §10.4): L is an output of the predicate
%                  asked about, in its own clause, declared with
%                  `:- ptx_list_output(PI, Pos, max_length(M))`;
%   returned       an output of a helper's clause (§10.12). It is the
%                  caller's list then; it has no columns, so no declaration
%                  and no maximum, whatever the helper has when it is asked
%                  about itself;
%   local          a list that stays inside the clause (§10.8): not in the
%                  head, and as little declared or limited, because it is
%                  never stored: its readers fold over the answers' slots,
%                  which the classifier has bounded. That may be in a callee
%                  or an enumeration too.
%
% Either way only what may hold a list may mention L: a row has no term for
% one, so it can't be unified, compared, computed with or put in a term.
list_home(Env, L, Cx, St, Builder, Kind) :-
    Env = env(PI, _, Ctx, Stack),
    (   arg(Pos, St.head, X), X == L
    ->  (   Stack \= [PI] -> Kind = returned
        ;   Cx \== det -> refuse(findall_not_in_top_clause)
        ;   memberchk(list_output(PI, Pos, M), Ctx.lists) -> Kind = max_length(M)
        ;   refuse(variable_length_output(Builder))
        ),
        Where = Pos
    ;   Kind = local, Where = local
    ),
    list_uses(L, Env, St, 0, Where).

% list_uses(+L, +Env, +St, +Inputs, +Where): every occurrence of L in the
% clause is one that a list may have: the list argument of a goal that builds
% or reads one, an argument of a call of rules (or of a fold's closure), and
% an output of the head (one, for the columns of the predicate asked about).
% Inputs is 1 when the head receives L.
list_uses(L, env(_, Mode, Ctx, Stack), St, Inputs, Where) :-
    H = St.head, H =.. [_|As],
    pairs_keys_values(MAs, Mode, As),
    aggregate_all(count, ( member((-)-A, MAs), A == L ), Outs0),
    ( Stack = [_] -> Outs is min(1, Outs0) ; Outs = Outs0 ),
    term_occurrences(H-St.body, Vs),
    count_eq(Vs, L, All),
    list_places_of(St.body, L, Ctx, Places),
    (   All =:= Inputs + Outs + Places -> true ; refuse(findall_list_used(Where)) ).

add_list(L, Shape, N, St0, St) :-
    add_bound([L], St0, St1),
    St = St1.put(lists, [list(L, Shape, N)|St1.lists]).

count_eq(Vs, V, N) :- include(==(V), Vs, Es), length(Es, N).

% list_places_of(+Body, +L, +Ctx, -N): how often L is, in the goals of Body
% at any depth, where a list may be. The control constructs and the goals
% inside \+, once/1, findall/3 and aggregate_all/3 are searched, nothing
% else: such a term elsewhere is data.
list_places_of(G, _, _, 0) :- var(G), !.
list_places_of(G, L, Ctx, N) :-
    inner_goals(G, Gs), !,
    foldl(add_list_places(L, Ctx), Gs, 0, N0),
    ( G = findall(_, _, L1), L1 == L -> N is N0 + 1 ; N = N0 ).
list_places_of(G, L, _, N) :-
    written_goal(G, V, _), !,
    ( V == L -> N = 1 ; N = 0 ).
list_places_of(G, L, Ctx, N) :-
    callable(G), list_places(G, Ctx, Ts), !,
    count_eq(Ts, L, N).
list_places_of(_, _, _, 0).

list_places(G, Ctx, Ts) :-
    functor(G, F, A), user_pred(Ctx, F/A), !,
    \+ memberchk(named(F/A), Ctx.named), \+ table_kind(Ctx, F/A, _),
    G =.. [_|Ts].
list_places(G, _, [L]) :- ( list_consumer(G, L, _, _, _) ; list_member(G, _, L, _) ), !.
list_places(foldl(S, L, _, _), _, [L|Ts]) :- ( callable(S) -> S =.. [_|Ts] ; Ts = [] ).

% (No lambda: yall copies the clause's variables, and L is found by identity.)
add_list_places(L, Ctx, G, N0, N) :- list_places_of(G, L, Ctx, K), N is N0 + K.

inner_goals((A, B), [A, B]).
inner_goals((A ; B), [A, B]).
inner_goals((A -> B), [A, B]).
inner_goals(\+ A, [A]).
inner_goals(once(A), [A]).
inner_goals(findall(_, A, _), [A]).
inner_goals(aggregate_all(_, A, _), [A]).

% list_consumer(+Goal, -List, -Label, -Indexes, -Out) (note §10.8).
list_consumer(length(L, N), L, list_length, [], N).
list_consumer(nth0(I, L, E), L, list_nth(0), [I], E).
list_consumer(nth1(I, L, E), L, list_nth(1), [I], E).

% list_member(+Goal, -Element, -List, -PI): the goals that go over a list's
% items (note §10.10).
list_member(member(E, L), E, L, member/2).
list_member(memberchk(E, L), E, L, memberchk/2).

% One proof for each item that matches, as SWI counts them, also when the
% call has nothing left to bind ([dot]).
member_each(PI, Es, N, St0, St) :-
    add_bound(Es, St0, St1),
    mul_size(St0.size, N, Size),
    Slots is St0.slots * N,
    (   N \== 1, St0.fanout == none -> F = PI, W = nondeterministic(PI)
    ;   F = St0.fanout, W = St0.why
    ),
    St = St1.put(_{size:Size, slots:Slots, fanout:F, why:W, items:true}).

% searches(+G, +Env): G is a goal that looks for the first item that fits.
searches(G, env(_, _, Ctx, _)) :-
    ptx_member_search(G), \+ user_pred(Ctx, member/2).

% first_proof(+G, +Env, +Counts, +Cx, +St0, -SG, -Labels): the goal of once/1,
% of \+ or of a condition (Cx is the context around it), of which only the
% first proof matters. One with at most one answer is a body like any other.
% One that tries a list's items (searches/2), or that is refused because a
% call in it may have several answers, is a search: an enumeration that stops
% at its first proof (notes §10.10, §10.11).
first_proof(G, Env, Counts, Cx, St0, SG, L) :-
    (   searches(G, Env)
    ->  search(G, Env, Counts, Cx, St0, SG, L)
    ;   catch(( sub_body(G, Env, Counts, det, St0, SG0, L0), How = one ),
              shape_refused(R, W), How = refused(R, W)),
        (   How == one -> SG = SG0, L = L0
        ;   several_answers(R)
        ->  (   first_fact(G, Env, St0, SG, L) -> true
            ;   search(G, Env, Counts, Cx, St0, SG, L)
            )
        ;   throw(shape_refused(R, W))
        )
    ).

% several_answers(?Reason): what a goal with more than one answer is refused
% for where only one is allowed.
several_answers(nondeterministic(_)).
several_answers(overlapping_clauses(_, _)).

% first_fact(+G, +Env, +St0, -SG, -Labels): G is one table call, and each
% argument that isn't bound is a variable that occurs in it once. The key's
% first fact is the answer, whatever it is, so nothing is searched, and a table
% with no declared bound is fine: one slot is read however many facts there
% are ([dot]). What a declaration says of the facts is checked as for any call.
first_fact(G, env(_, _, Ctx, _), St0, SG, [first(PI, key(Bs))]) :-
    callable(G), functor(G, F, A), PI = F/A,
    \+ memberchk(named(PI), Ctx.named),
    table_kind(Ctx, PI, TK),
    G =.. [_|As],
    findall(M, ( member(X, As), ( bound_or_atomic(X, St0) -> M = (+) ; M = (-) ) ), Mode),
    positions(Mode, -, Os), args_at(Os, As, Xs),
    maplist(var, Xs), distinct_vars(Xs),
    positions(Mode, +, Bs),
    classify_table(PI, Mode, TK, first, pred(_, _, enum(_, _), _, _, Obls, _, _, _, _)),
    add_bound(Xs, St0.put(_{size:1, slots:1, obls:Obls, hints:[], callees:[], work:1, self:0}), SG).

% search(...): several proofs are fine, but not a recursion for each of them,
% and a list built in the search can't be read after it.
%
% An enumeration doesn't ask maybe_bound/3, but what an if-then-else before
% the search may have bound comes from outside it. So that is asked here, for
% the whole goal ([dot] on #4627).
search(G, Env, Counts, Cx, St0, SG, L) :-
    (   \+ enumerates(Cx), mentions_maybe(G, St0, V) -> refuse(maybe_bound(V)) ; true ),
    sub_body(G, Env, Counts, first, St0, SG0, L),
    finite(SG0.size),
    (   SG0.rec > St0.rec, SG0.fanout \== none
    ->  Env = env(PI, _, _, _), refuse(unbounded(PI, fanout(SG0.fanout)))
    ;   true
    ),
    length(SG0.lists, NL1), length(St0.lists, NL0), New is NL1 - NL0,
    length(Built, New), append(Built, _, SG0.lists),
    maplist(list_gone, Built, Gone), append(Gone, St0.lists, Ls),
    SG = SG0.put(_{size:1, fanout:St0.fanout, why:St0.why, lists:Ls, items:true}).

list_gone(list(L, _, _), list(L, gone, 0)).

% list_built(+L, +Reader, +St, -Shape, -Slots): L is a list that a findall/3
% or a helper before this goal, on its path, has built, or that the clause's
% predicate has received, or one written here (note §10.14).
list_built(L, Reader, St, Shape, N) :-
    (   var(L), member(list(L1, Shape, N), St.lists), L1 == L, Shape \== gone
    ->  true
    ;   ptx_written_list(L, W)
    ->  written_items(W, St, Shape, N)
    ;   refuse(list_not_built_here(Reader))
    ).

% written_goal(+G, -V, -Written): G is V = [...], or [...] = V, for a variable
% V. The list is all there is to it: V is bound to it, or G is refused.
written_goal(G, V, W) :-
    nonvar(G), ( G = (V = T) ; G = (T = V) ),
    var(V), ptx_written_list(T, W), !.

% written_items(+Written, +St, -Shape, -Slots): each item is there, so there is
% a slot for each. A variable in one is bound before the list is reached: SWI
% would share an unbound one with whatever the item is matched with.
written_items(no(Why), _, _, _) :- refuse(Why).
written_items(items(Shape, Items), St, Shape, N) :-
    term_variables(Items, Vs),
    (   member(V, Vs), \+ is_bound(V, St) -> refuse(list_item_unbound(V)) ; true ),
    (   member(V, Vs), is_list_var(V, St) -> refuse(list_item(V)) ; true ),
    length(Items, N).

% fold_step(+Step, +ElemShape, +A0, +A, ..., -StepState, -Labels): foldl/4's
% step, classified once for a call whose element and accumulator are bound
% and whose next accumulator is not (note §10.9).
%   - A0 is bound, an integer or a flat term, and A an unbound result of the
%     same shape: with A bound SWI would test it inside the last step, before
%     goals that come later there.
%   - The step has at most one proof for each element, not only one distinct
%     answer: a second proof would run the rest of the list again ([dot]).
%     So it is classified as inside an aggregate, where every proof counts.
%   - What the closure adds to the call is bound, and the step is not a
%     predicate this clause is part of.
%   - An empty list has no element: the step isn't looked at, and there is
%     nothing to say about the closure either.
fold_step(S, ES, A0, A, Env, Counts, St0, SS, Labels) :-
    Env = env(_, _, Ctx, Stack),
    (   ptx_term_shape(A0, AS, A0s), forall(member(X, A0s), bound_or_atomic(X, St0))
    ->  true
    ;   refuse(fold_seed(A0))
    ),
    (   ptx_term_shape(A, AS, As), maplist(var, As),
        \+ ( member(X, As), is_bound(X, St0) ), distinct_vars(As)
    ->  true
    ;   refuse(fold_result(A))
    ),
    (   ES == empty
    ->  sub_body(true, Env, Counts, agg, St0, SS, Labels)
    ;   fold_step_(S, ES, AS, Ctx, Stack, Env, Counts, St0, SS, Labels)
    ).

fold_step_(S, ES, AS, Ctx, Stack, Env, Counts, St0, SS, Labels) :-
    (   nonvar(S), ptx_fold_step(S, ES, AS, PI, G, args(Es, Accs, Nexts))
    ->  true
    ;   refuse(meta_call(S))
    ),
    PI = New/_,
    (   memberchk(New, Ctx.fold_names_taken) -> refuse(fold_step_name_taken(New)) ; true ),
    S =.. [_|Extra],
    (   member(X, Extra), var(X), \+ is_bound(X, St0) -> refuse(fold_closure_unbound(S)) ; true ),
    (   memberchk(PI, Stack) -> refuse(mutual_recursion(PI)) ; true ),
    add_bound([Es, Accs], St0, St1),
    sub_body(G, Env, Counts, agg, St1, SS, Labels),
    (   member(X, Nexts), is_list_var(X, SS) -> refuse(fold_result_is_a_list(PI)) ; true ),
    (   SS.size == 1 -> true ; refuse(fold_step_nondeterministic(PI)) ).

is_list_var(X, St) :- member(list(L, _, _), St.lists), L == X, !.

distinct_vars(Vs) :- term_variables(Vs, Us), length(Vs, N), length(Us, N).

% An unbound index enumerates the list in SWI: not one answer.
list_index(PI, St, I) :-
    (   var(I) -> ( is_bound(I, St) -> true ; refuse(list_index_unbound(PI)) )
    ;   atomic(I) -> true
    ;   refuse(compound_term(I))
    ).

variable_length(findall/3).
variable_length(findall/4).
variable_length(bagof/3).
variable_length(setof/3).
variable_length(aggregate_all/4).

side_effect(assert/1).
side_effect(asserta/1).
side_effect(assertz/1).
side_effect(retract/1).
side_effect(retractall/1).
side_effect(write/1).
side_effect(writeln/1).
side_effect(print/1).
side_effect(format/1).
side_effect(format/2).
side_effect(format/3).
side_effect(nl/0).
side_effect(read/1).
side_effect(read_term/2).
side_effect(nb_setval/2).
side_effect(b_setval/2).

aggregate_spec(count, count, none) :- !.
aggregate_spec(sum(E), sum, E) :- !.
aggregate_spec(max(E), max, E) :- !.
aggregate_spec(min(E), min, E) :- !.
aggregate_spec(bag(_), _, _) :- !, refuse(variable_length_output(aggregate_all/3)).
aggregate_spec(set(_), _, _) :- !, refuse(variable_length_output(aggregate_all/3)).
aggregate_spec(S, _, _) :- refuse(no_primitive(aggregate_all(S))).

finite(unbounded(Why)) :- !, refuse(Why).
finite(_).

% A sub-body (aggregate goal, negation, branch) starts its own size and
% slot counts; its bindings are dropped by the caller where Prolog drops
% them.
sub_body(G, Env, Counts, Cx, St0, St, L) :-
    St1 = St0.put(_{size:1, slots:1, obls:[], hints:[], callees:[], work:0, self:0}),
    body(G, Env, Counts, Cx, St1, St, L).

merge_extras(Sub, St0, St) :-
    append(St0.obls, Sub.obls, O),
    append(St0.hints, Sub.hints, H),
    append(St0.callees, Sub.callees, C),
    Rec is max(St0.rec, Sub.rec),                 % rec is threaded, not reset
    ( Sub.items == true -> Items = true ; Items = St0.items ),
    St1 = St0.put(_{obls:O, hints:H, callees:C, rec:Rec, items:Items}),
    add_work(Sub.work, Sub.self, St1, St).

% slots_after(+St0, +N, -St): a goal that has at most one answer has gone over N
% slots for each proof before it. There may have been none, of an empty list
% (§10.14): the proof is still there, and what follows it isn't free ([dot] on
% #4668).
slots_after(St0, N, St) :-
    Slots is St0.slots * max(1, N),
    St = St0.put(slots, Slots).

% add_work(+N, +Calls, ...): N more slots, and Calls more calls of the
% predicate itself, for each proof that reaches this goal.
add_work(N, St0, St) :- add_work(N, 0, St0, St).

add_work(N, Calls, St0, St) :-
    (   integer(St0.size)
    ->  Work is St0.work + St0.size * N,
        Self is St0.self + St0.size * Calls,
        St = St0.put(_{work:Work, self:Self})
    ;   St = St0                                  % refused later: no bound
    ).

if_then_else(C, T, E, Env, Counts, Cx, St0, St, LC, LT, LE) :-
    first_proof(C, Env, Counts, Cx, St0, SC, LC),
    sub_body(T, Env, Counts, Cx, SC, ST, LT),
    sub_body(E, Env, Counts, Cx, St0.put(rec, SC.rec), SE, LE),
    % A branch that ends in fail says nothing about what comes after.
    (   ends_in_fail(E) -> Both = ST.bound
    ;   ends_in_fail(T) -> Both = SE.bound
    ;   intersect_vars(ST.bound, SE.bound, Both)
    ),
    union_vars(ST.bound, SE.bound, Any),
    exclude(in_vars(Both), Any, One),
    union_vars(ST.maybe, SE.maybe, Maybe0),
    union_vars(Maybe0, One, Maybe),
    union_vars(St0.bound, Both, Bound),
    exclude(in_vars(St0.bound), Both, New),
    foldl(branch_list(T, E, ST, SE), New, St0.lists, Lists),
    max_size([ST.size, SE.size], BrSize),
    mul_size(St0.size, BrSize, Size),
    BrSlots is max(ST.slots, SE.slots),
    slots_after(St0, SC.slots, StC),
    Slots is StC.slots * BrSlots,
    merge_extras(SC, St0, S1),
    merge_extras(ST, S1, S2),
    merge_extras(SE, S2, S3),
    Rec is ST.rec + SE.rec - SC.rec,
    branch_fanout(St0, ST, SE, F, W),
    St = S3.put(_{bound:Bound, lists:Lists, maybe:Maybe, size:Size, slots:Slots, rec:Rec, fanout:F, why:W}).

in_vars(Vs, V) :- var_in(V, Vs).

% branch_list(+Then, +Else, +StThen, +StElse, +V, ...): V is bound after an
% if-then-else. It is a list there when each branch that can succeed has bound
% it to one, all of one shape (§10.12); its slots are those of both.
branch_list(T, E, ST, SE, V, Ls0, Ls) :-
    (   ends_in_fail(E) -> branch_value(V, ST, A), B = none, One = true
    ;   ends_in_fail(T) -> branch_value(V, SE, A), B = none, One = true
    ;   branch_value(V, ST, A), branch_value(V, SE, B), One = false
    ),
    (   A == none, B == none -> Ls = Ls0
    ;   One == true -> A = list(S, N), Ls = [list(V, S, N)|Ls0]
    ;   A = list(S1, N1), B = list(S2, N2), ptx_list_shapes([S1, S2], S)
    ->  N is N1 + N2, Ls = [list(V, S, N)|Ls0]
    ;   refuse(list_not_in_both_branches(V))
    ).

branch_value(V, St, L) :-
    (   member(list(V1, S, N), St.lists), V1 == V -> L = list(S, N) ; L = none ).

ends_in_fail(G) :- var(G), !, fail.
ends_in_fail((_, G)) :- !, ends_in_fail(G).
ends_in_fail(fail).
ends_in_fail(false).

branch_fanout(St0, ST, SE, F, W) :-
    (   St0.fanout \== none -> F = St0.fanout, W = St0.why
    ;   ST.fanout \== none -> F = ST.fanout, W = ST.why
    ;   F = SE.fanout, W = SE.why
    ).

unify_goal(X, Y, St0, St, L) :-
    (   var(X), is_bound(X, St0), var(Y), is_bound(Y, St0)
    ->  L = compare(=, []), St = St0
    ;   var(X), \+ is_bound(X, St0), bound_or_atomic(Y, St0)
    ->  bind_label(Y, L), add_bound([X], St0, St)
    ;   var(Y), \+ is_bound(Y, St0), bound_or_atomic(X, St0)
    ->  bind_label(X, L), add_bound([Y], St0, St)
    ;   atomic(X), atomic(Y)
    ->  L = compare(=, []), St = St0
    ;   var(X), is_bound(X, St0), atomic(Y)
    ->  L = compare(=, []), St = St0
    ;   var(Y), is_bound(Y, St0), atomic(X)
    ->  L = compare(=, []), St = St0
    ;   compound(X) -> refuse(compound_term(X))
    ;   compound(Y) -> refuse(compound_term(Y))
    ;   refuse(unbound_unification)
    ).

bind_label(V, bind(How)) :- ( atomic(V) -> How = const ; How = var ).

bound_or_atomic(T, St) :- ( atomic(T) -> true ; var(T), is_bound(T, St) ).

both_bound(X, Y, St) :-
    (   bound_or_atomic(X, St), bound_or_atomic(Y, St)
    ->  true
    ;   refuse(insufficiently_instantiated(X, Y))
    ).

% ---------------------------------------------------------------------------
% Calls to user predicates (S1 tables, S4 recursion, S6 calls)

call_goal(G, Callee, Env, Counts, Cx, St0, St, Labels) :-
    Env = env(Self, SelfMode, Ctx, Stack),
    G =.. [_|As],
    (   list_places(G, Ctx, _) -> Lists = true ; Lists = false ),    % its arguments may be lists
    maplist(arg_mode(St0, Counts, Cx, Lists), As, AMs),
    maplist(callee_mode, AMs, CMode),
    maplist(table_mode, AMs, TMode),
    (   memberchk(out, AMs) -> IsTest = false
    ;   Cx == agg -> IsTest = false             % proofs are counted
    ;   IsTest = true
    ),
    out_vars(As, AMs, Outs),
    (   Lists == true -> call_lists(As, 1, Callee, St0, ListArgs) ; ListArgs = [] ),
    (   Callee == Self
    ->  (   CMode == SelfMode -> true ; refuse(mode_changes_in_recursion(Self, SelfMode, CMode)) ),
        lists_unchanged(Self, G, St0.head, ListArgs, Ctx.list_args),
        Rec is St0.rec + 1,
        add_work(1, 1, St0, St1),
        add_bound(Outs, St1.put(rec, Rec), St),
        Labels = [recursive_call(Self)]
    ;   memberchk(Callee, Stack)
    ->  refuse(mutual_recursion(Callee))
    ;   memberchk(named(Callee), Ctx.named)
    ->  add_bound(Outs, St0, St1),
        mode_head(Callee, CMode, MH),
        add_callee(callee(Callee, MH, named, prior_launch, []), St1, St),
        Labels = [call(Callee, prior_launch)]
    ;   CCtx = Ctx.put(list_args, ListArgs),
        (   IsTest == true
        ->  classify_test(Callee, CMode, TMode, CCtx, Stack, Pred)
        ;   classify_pred(Callee, CMode, TMode, Cx, CCtx, Stack, Pred)
        ),
        Pred = pred(_, _, Kind, How, Clauses, PObls, PHints, PCallees, work(PWork, PItems), ListOuts),
        (   Kind = refused(R) -> throw(shape_refused(R, none)) ; true ),
        call_weight(Kind, IsTest, Cx, Weight, SizeMul, Tag),
        add_work(PWork, St0, StW),
        % A predicate whose helpers pass lists is under max_items(N) too: what
        % they go over multiplies from call to call (§10.12, [dot]).
        (   ( PItems == true ; ListArgs \== [] ; ListOuts \== [] ) -> Items = true
        ;   Items = St0.items
        ),
        mul_size(St0.size, SizeMul, Size),
        Slots is St0.slots * Weight,
        foldl(returned_list(ListOuts, Env, Callee, Cx), AMs, As, 1-StW, _-StL),
        add_bound(Outs, StL.put(_{size:Size, slots:Slots, items:Items}), St1),
        (   SizeMul \== 1, St1.fanout == none
        ->  Kind = enum(_, Why), St2 = St1.put(_{fanout:Callee, why:Why})
        ;   St2 = St1
        ),
        append([St2.obls, PObls], O),
        append([St2.hints, PHints], H0),
        (   ListArgs == [], ListOuts == []
        ->  materialize_hint(Callee, CMode, Kind, How, Clauses, IsTest, H0, H)
        ;   H = H0
        ),
        append([St2.callees, PCallees], C0),
        foldl(list_mode(ListArgs), CMode, LMode, 1, _),
        mode_head(Callee, LMode, MH),
        (   How == facts
        ->  C = C0,
            (   IsTest == true
            ->  positions(CMode, +, Bs), Label = member(Callee, key(Bs))
            ;   table_label(Callee, CMode, Kind, Label)
            )
        ;   C = [callee(Callee, MH, Tag, How, Clauses)|C0],
            Label = call(Callee, inline, Tag)
        ),
        St = St2.put(_{obls:O, hints:H, callees:C}),
        Labels = [Label]
    ).

% call_lists(+Args, +Pos, +Callee, +St, -ListArgs): the arguments that are
% lists here (§10.12), Pos-list(Shape, Slots) in order.
call_lists([], _, _, _, []).
call_lists([A|As], P, Callee, St, Ls) :-
    P1 is P + 1,
    (   ( is_list_var(A, St) ; ptx_written_list(A, _) )
    ->  list_built(A, Callee, St, Shape, N), Ls = [P-list(Shape, N)|Ls1]
    ;   Ls = Ls1
    ),
    call_lists(As, P1, Callee, St, Ls1).

% lists_unchanged(+PI, +Call, +Head, +Given, +Received): a recursive call hands
% on each list that the clause has received, the same one at the same argument,
% and no other (note §10.13). So every level has the lists of the first call,
% with the shape and the slots that the predicate is classified for here. A
% list built on the way down is another one at each level: it is refused, as
% two lists that change places are, or a number where the list was.
lists_unchanged(PI, Call, Head, Given, Received) :-
    append(Given, Received, Ls),
    forall(member(P-_, Ls),
           (   memberchk(P-_, Given), memberchk(P-_, Received),
               arg(P, Call, A), arg(P, Head, H), A == H
           ->  true
           ;   refuse(list_changes_in_recursion(PI, P))
           )).

% returned_list(+ListOuts, ...): an output that the callee returns as a list
% is one for the caller's clause, which may use it only as such.
returned_list(ListOuts, Env, Callee, Cx, AM, A, P-St0, P1-St) :-
    P1 is P + 1,
    (   AM == out, memberchk(P-list(Shape, N), ListOuts)
    ->  list_home(Env, A, Cx, St0, Callee, _),
        add_list(A, Shape, N, St0, St)
    ;   St = St0
    ).

list_mode(ListArgs, M0, M, P, P1) :-
    P1 is P + 1,
    ( memberchk(P-list(Shape, _), ListArgs) -> M = list(Shape) ; M = M0 ).

% classify_test(...): a call with nothing left to bind, whose proofs no one
% counts. Its rules are classified as they are elsewhere. When that fails
% because a goal in them may have several answers, the call is a search for
% its first proof (note §10.11): every clause and every answer may be tried.
% So is one of a recursion that may have several answers: each level's call
% of the next one has outputs, whether or not the first one's are read.
classify_test(PI, Mode, TMode, Ctx, Stack, Pred) :-
    classify_pred(PI, Mode, TMode, det, Ctx, Stack, Pred0),
    Pred0 = pred(_, _, Kind, How, _, _, _, _, _, _),
    (   ( Kind = refused(R), several_answers(R) ; How = walk(enumerate(_)) )
    ->  classify_pred(PI, Mode, TMode, first, Ctx, Stack,
                      pred(PI, Mode, Kind1, How1, Cls, Obls, Hints, Callees, work(N, _), Ls)),
        Pred = pred(PI, Mode, Kind1, How1, Cls, Obls, Hints, Callees, work(N, true), Ls)
    ;   Pred = Pred0
    ).

% call_weight(+Kind, +IsTest, +Cx, -Weight, -SizeMultiplier, -Tag)
call_weight(test(C), _, _, C, 1, test).
call_weight(det(C), true, _, C, 1, test) :- !.
call_weight(det(C), false, _, C, 1, det).
call_weight(enum(N, Why), true, _, N, 1, test) :- !,
    finite(N), ( integer(N) -> true ; refuse(Why) ).
call_weight(enum(_, Why), false, det, _, _, _) :- !, refuse(Why).
call_weight(enum(N, _), false, _, W, N, enum(N)) :-
    ( integer(N) -> W = N ; W = 1 ).

add_callee(C, St0, St) :- St = St0.put(callees, [C|St0.callees]).

% Arguments: in (bound or constant), out (unbound), void (a singleton the
% body never reads; outside an aggregate it makes the call a test).
arg_mode(St, Counts, Cx, Lists, A, M) :-
    (   var(A)
    ->  (   is_bound(A, St) -> M = in
        ;   Cx \== agg, singleton(A, Counts) -> M = void
        ;   M = out
        )
    ;   atomic(A) -> M = in
    ;   Lists == true, A = [_|_] -> M = in     % a written list (§10.14)
    ;   refuse(compound_term(A))
    ).

callee_mode(in, +).
callee_mode(out, -).
callee_mode(void, -).

% For a fact table a void argument is neither input nor output: the call
% asks only whether a fact with that key exists.
table_mode(in, +).
table_mode(out, -).
table_mode(void, ?).

out_vars([], [], []).
out_vars([A|As], [M|Ms], Outs) :-
    (   M == out -> Outs = [A|Outs1] ; Outs = Outs1 ),
    out_vars(As, Ms, Outs1).

materialize_hint(Callee, CMode, Kind, How, Clauses, false, H0, [Hint|H0]) :-
    How \== facts,
    positions(CMode, +, [_]),
    memberchk(-, CMode),
    (   How = walk(_)
    ;   member(clause(_, shapes(Ss), _), Clauses), memberchk(s5, Ss)
    ), !,
    (   Kind = enum(N, _) -> Hint = padded_rows(Callee, max(N))
    ;   Hint = materialize(Callee)
    ).
materialize_hint(_, _, _, _, _, _, H, H).

% ---------------------------------------------------------------------------
% Arithmetic (S2). Exact integer mode only.

arith_prims(E, St, Ps) :-
    arith_prims_(E, St, Ps0),
    sort(Ps0, Ps).

arith_prims_(V, St, []) :- var(V), !,
    (   is_bound(V, St) -> true ; refuse(unbound_in_arithmetic(V)) ).
arith_prims_(N, _, []) :- integer(N), !.
arith_prims_(N, _, _) :- number(N), !, refuse(not_exact(N)).
arith_prims_(E, St, Ps) :-
    compound(E), E =.. [Op|Args], length(Args, Ar),
    arith_op(Op/Ar, Args, Prim), !,
    args_prims(Args, St, Pss),
    append([[Prim]|Pss], Ps).
arith_prims_(E, _, _) :-
    (   compound(E) -> functor(E, Op, _) ; Op = E ),
    (   not_exact_op(Op) -> refuse(not_exact(Op)) ; refuse(no_primitive(Op)) ).

args_prims([], _, []).
args_prims([A|As], St, [P|Ps]) :- arith_prims_(A, St, P), args_prims(As, St, Ps).

arith_op((+)/2, _, affine).
arith_op((-)/2, _, affine).
arith_op((-)/1, _, affine).
arith_op((+)/1, _, affine).
arith_op((*)/2, [A, B], P) :-
    (   ground_int_expr(A) ; ground_int_expr(B) ) -> P = affine ; P = reglu_product.
arith_op(min/2, _, select).
arith_op(max/2, _, select).
arith_op(abs/1, _, select).
arith_op(sign/1, _, select).

ground_int_expr(E) :- ground(E), catch(V is E, _, fail), integer(V).

not_exact_op(Op) :-
    memberchk(Op, [**, ^, sqrt, exp, log, log2, sin, cos, tan, asin, acos,
                   atan, atan2, float, pi, e, random_float, cot, sinh, cosh,
                   tanh]).

% ---------------------------------------------------------------------------
% Variable sets

is_bound(V, St) :- member(X, St.bound), X == V, !.

add_bound(Vs0, St0, St) :-
    term_variables(Vs0, Vs),
    union_vars(St0.bound, Vs, B),
    St = St0.put(bound, B).

union_vars(A, [], A).
union_vars(A, [V|Vs], C) :-
    (   var_in(V, A) -> A1 = A ; A1 = [V|A] ),
    union_vars(A1, Vs, C).

intersect_vars([], _, []).
intersect_vars([V|Vs], B, C) :-
    (   var_in(V, B) -> C = [V|C1] ; C = C1 ),
    intersect_vars(Vs, B, C1).

var_in(V, L) :- member(X, L), X == V, !.

var_counts(T, Counts) :-
    term_occurrences(T, Vs),
    msort_vars(Vs, Counts).

term_occurrences(T, [T]) :- var(T), !.
term_occurrences(T, Vs) :-
    compound(T), !,
    T =.. [_|As],
    maplist(term_occurrences, As, Vss),
    append(Vss, Vs).
term_occurrences(_, []).

msort_vars(Vs, Counts) :-
    foldl(count_var, Vs, [], Counts).

count_var(V, C0, C) :-
    (   select(X-N, C0, Rest), X == V
    ->  N1 is N + 1, C = [X-N1|Rest]
    ;   C = [V-1|C0]
    ).

singleton(V, Counts) :- member(X-1, Counts), X == V, !.

% ---------------------------------------------------------------------------
% Shapes (S1-S6) of a label list

labels_shapes(Labels, Shapes) :-
    findall(S, ( label_in(L, Labels), label_shape(L, S) ), Ss),
    sort(Ss, Shapes).

label_in(L, Labels) :-
    member(L0, Labels),
    (   L = L0
    ;   L0 = if_then_else(A, B, C), append([A, B, C], Sub), label_in(L, Sub)
    ;   L0 = negation(Sub), label_in(L, Sub)
    ;   L0 = aggregate(_, _, Sub), label_in(L, Sub)
    ;   L0 = findall(_, _, Sub), label_in(L, Sub)
    ;   L0 = list_fold(_, Sub), label_in(L, Sub)
    ).

label_shape(member(_, _), s1).
label_shape(lookup(_, _), s1).
label_shape(scan(_, _), s1).
label_shape(first(_, _), s1).
label_shape(arith(_), s2).
label_shape(compare(_, _), s2).
label_shape(if_then_else(_, _, _), s3).
label_shape(negation(_), s3).
label_shape(recursive_call(_), s4).
label_shape(aggregate(_, _, _), s5).
label_shape(findall(_, _, _), s5).
label_shape(written_list(_, _), s5).
label_shape(list_length, s5).
label_shape(list_nth(_), s5).
label_shape(list_fold(_, _), s5).
label_shape(list_member(_, _), s5).
label_shape(call(_, _, _), s6).
label_shape(call(_, prior_launch), s6).

pred_shapes(pred(_, _, _, How, Clauses, _, _, _, _, _), Callees, Shapes) :-
    findall(S, ( member(clause(_, shapes(Ss), _), Clauses), member(S, Ss) ), S0),
    findall(S, ( member(callee(_, _, _, H, Cs), Callees),
                 ( member(clause(_, shapes(Ss), _), Cs), member(S, Ss)
                 ; how_shape(H, S) ) ), S1),
    findall(S, how_shape(How, S), S2),
    append([S0, S1, S2], All),
    sort(All, Shapes).

how_shape(exclusive(_), s3).
how_shape(walk(_), s4).

dedup_callees(Cs0, Cs) :- dedup_callees(Cs0, [], Cs).

dedup_callees([], _, []).
dedup_callees([C|T], Seen, Out) :-
    C = callee(P, M, _, _, _),
    (   memberchk(P-M, Seen) -> Out = Out1 ; Out = [C|Out1] ),
    dedup_callees(T, [P-M|Seen], Out1).

% ---------------------------------------------------------------------------
% Fallback tier of each refusal reason (note section 4)

shape_reason_tier(nondeterministic(_), wam).
shape_reason_tier(overlapping_clauses(_, _), wam).
shape_reason_tier(disjunction, wam).
shape_reason_tier(cut, wam).
shape_reason_tier(compound_term(_), wam).
shape_reason_tier(unbound_unification, wam).
shape_reason_tier(maybe_bound(_), wam).
shape_reason_tier(mutual_recursion(_), wam).
shape_reason_tier(mode_changes_in_recursion(_, _, _), wam).
shape_reason_tier(no_primitive(_), host).
shape_reason_tier(side_effect(_), host).
shape_reason_tier(meta_call(_), host).
shape_reason_tier(variable_length_output(_), host).
shape_reason_tier(findall_list_not_fresh, host).
shape_reason_tier(findall_not_in_top_clause, host).
shape_reason_tier(findall_list_used(_), host).
shape_reason_tier(findall_template(_), host).
shape_reason_tier(list_argument_pattern(_), host).
shape_reason_tier(list_output_not_a_list_in_every_clause(_, _), host).
shape_reason_tier(list_not_in_both_branches(_), host).
shape_reason_tier(list_through_recursion(_), host).
shape_reason_tier(list_changes_in_recursion(_, _), host).
shape_reason_tier(list_not_built_here(_), host).
shape_reason_tier(list_tail_open, host).
shape_reason_tier(list_item(_), host).
shape_reason_tier(list_item_unbound(_), host).
shape_reason_tier(list_items_differ(_), host).
shape_reason_tier(list_index_unbound(_), host).
shape_reason_tier(list_element_shape(_, _), host).
shape_reason_tier(fold_seed(_), host).
shape_reason_tier(fold_result(_), host).
shape_reason_tier(fold_result_is_a_list(_), host).
shape_reason_tier(fold_closure_unbound(_), host).
shape_reason_tier(fold_step_shape(_), host).
shape_reason_tier(fold_step_name_taken(_), host).
shape_reason_tier(fold_step_nondeterministic(_), host).
shape_reason_tier(unbounded(_), host).
shape_reason_tier(unbounded(_, _), host).
shape_reason_tier(not_exact(_), array).
shape_reason_tier(nonlinear_recursion(_), array).
shape_reason_tier(table_axis(_), array).
shape_reason_tier(unknown_predicate(_), none).
shape_reason_tier(table_exceeds_declaration(_, _, _), none).
shape_reason_tier(declared_table_has_rules(_), none).
shape_reason_tier(no_mode(_), none).
shape_reason_tier(output_not_bound(_), none).
shape_reason_tier(unbound_in_arithmetic(_), none).
shape_reason_tier(insufficiently_instantiated(_, _), none).

% ---------------------------------------------------------------------------
% Printing

%% ptx_body_shape_print(+Report)
ptx_body_shape_print(R) :-
    format("~w, mode ~w: ~p~n", [R.predicate, R.mode, R.verdict]),
    format("  determinism: ~p~n  role: ~w~n  shapes: ~w~n",
           [R.determinism, R.role, R.shapes]),
    print_clauses(R.predicate, R.clauses),
    forall(member(callee(P, M, Tag, How, Cs), R.callees),
           ( format("  callee ~w, mode ~w: ~w (~p)~n", [P, M, Tag, How]),
             print_clauses(P, Cs) )),
    forall(member(O, R.obligations), format("  obligation: ~p~n", [O])),
    forall(member(H, R.hints), format("  hint: ~p~n", [H])).

print_clauses(PI, Cs) :-
    forall(member(C, Cs),
           (   C = clause(I, shapes(Ss), Ls)
           ->  format("    ~w clause ~w ~w: ~p~n", [PI, I, Ss, Ls])
           ;   C = clause(I, refused(G, Why)),
               format("    ~w clause ~w refused at ~p: ~p~n", [PI, I, G, Why])
           )).
