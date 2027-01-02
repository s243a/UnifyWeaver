:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_row_lower.pl - compile a classified predicate body to a Circuit IR
% row circuit (slices 2 to 4 of docs/proposals/PTX_PREDICATE_BODIES.md).
%
%   ?- ptx_row_lower(near/4, Program, Facts, [], Export).
%
% Steps, in this order:
%
% 1. Classify (ptx_body_shape/3). Anything but `lowerable` is refused.
% 2. Load the facts and run every load check the classifier listed, and
%    those of each named callee (ptx_fact_load.pl). A failed check refuses
%    the load: no circuit is built ([dot] on #4515).
% 3. Compile the clauses to Circuit IR ops for one row: one thread per
%    input row, shared read-only tables, as ptx_codegen.emit_row_ptx runs.
%
% Shapes compiled in this slice:
%
%   S1  lookups and membership tests on a fact table, keyed by one or two
%       declared ID inputs (`:- ptx_id_inputs(PI, Ps)`), as dense tables
%       over the IDs 1..N (a present column and one column per other
%       argument). N comes from ids(N), `:- ptx_id_domain(N)` or a named
%       tree, never from the facts. A declared ID input outside 1..N is a
%       `bad` row (code = its head position), checked by the host op
%       before anything runs; valid IDs with no fact are a logical fail
%       of the lookup ([dot], note S1; [dot] on #4528).
%   S2  integer arithmetic, one op per expression node, so the exact-mode
%       checks see the same intermediate values SWI computes: +, -, unary
%       minus, multiplication by a constant (affine), a product of two
%       variables (reglu(X, Y) - reglu(-X, Y)), min, max, abs, sign;
%       comparisons; =, ==, \==, \=.
%   S3  if-then-else, negation, and several clauses as a first-answer
%       chain ( B1 -> true ; B2 -> true ; fail ), which is Prolog's first
%       answer and, as the classifier has proved the clauses exclusive,
%       the only one.
%   S6  calls to rule predicates are inlined. A call to a predicate with
%       a named method (ptx_named/1) runs as its own launch first: only
%       as one of the leading goals of a single-clause predicate, with
%       head inputs as its inputs (prior launches; their status is
%       composed by the host op, ptx_rows.py).
%
%   S4  (slice 3) linear recursion with a declared bound,
%       `:- ptx_bound(PI, max_depth(K))`, unrolled: the first call of PI
%       is level 0, a recursive call made at level D is level D + 1, and
%       levels 0..K are compiled. A recursive call at level K + 1 that
%       runs makes the row `incomplete` (note S4, way 2; the classifier
%       has checked that the recursion is linear and bounded).
%       With loop(passes(P)), a pass kernel instead: each recursion site
%       is unrolled L levels and carries a state between passes (note §8,
%       "Looped passes" below).
%
% Keys (S1) are declared ID inputs, or values read from a table column
% declared to hold IDs (`:- ptx_table(parent/2, [key([1]), ids([2])])`),
% whose values are checked in 1..N when the table is built (slice 3).
% `:- ptx_tree(root/1, parent/2)` adds the load check that those facts
% form one tree (the addendum's valid_tree/0, ptx_fact_load.pl).
%
%   S5  (slice 4) aggregate_all(count | sum(E) | max(E) | min(E), G, R)
%       over an enumeration bounded per row: G's proofs are unrolled in
%       SWI's order, one slot per proof, each with its own existence wire
%       ("Aggregates" below).
%       findall(T, G, L) into a head output declared with
%       `:- ptx_list_output(PI, Pos, max_length(M))`: its length and M
%       padded elements as kernel outputs, more than M answers incomplete
%       (note §10.4), each answer stored at its position (§10.7).
%       findall/3 into a variable that stays in its clause needs no
%       declaration; length/2, nth0/3 and nth1/3 read either kind of list
%       by folding over the answers' slots (§10.8, "Reading a list").
%       The template may be a flat term such as Y-D: a wire per field and
%       slot, a block of columns per field in a list output. foldl/4 runs
%       a step over either kind of list (§10.9, "Folding over a list").
%       member/2 is one proof for each item that matches (§10.10, "Trying
%       a list's items").
%       Aggregates may sit inside a looped site (§10.5).
%
% Refused here (later slices): keys that are neither
% declared ID inputs nor ID columns, keys of more than two arguments,
% non-integer constants.
%
% Statuses, per goal, under the wire R ("this goal runs"):
%   ok          the goal succeeded            (a 0/1 wire)
%   fail        the goal failed logically     (0/1 wires, exclusive)
%   bad         an unknown ID reached a key   (Pos-Wire pairs)
%   incomplete  a recursion passed its bound  (inc-Wire pairs)
% ok + sum(fail) + sum(bad) + sum(incomplete) = R. Bad and incomplete
% travel in one list, so `\+` and the condition of an if-then-else pass
% both through unchanged ([dot], note S3). A goal reads every arithmetic input
% through reglu(R, X), so a goal that does not run (an untaken branch,
% or a goal after one that failed) computes on zeros and can't raise an
% exact-mode check ([dot], note S3). Lookups read with safe keys (the
% key when it runs and is valid, else 1), so no read leaves its table.
%
% Export (a dict, written as JSON by scripts/ptx_rows.pl):
%   predicate, mode, ids (N), inputs (kernel input wires, in order:
%   head inputs, then prior outputs, then prior_ok), outputs (kernel
%   output wires: head outputs, then bad), head_inputs and head_outputs
%   (positions), priors, checked (the load checks that ran), case
%   (the Circuit IR case: name, decls, state0, ops).
%
% Tested by tests/test_ptx_row_lower.pl (Prolog) and tests/test_ptx_rows.py
% (parity with SWI through the PTX simulator).

:- module(ptx_row_lower, [
    ptx_row_lower/5,           % +Name/Arity, +Program, +Facts, +Options, -Export
    ptx_row_source/1,          % +Options (throws unless they are one valid list)
    ptx_row_options/3,         % +Own, +Plan, -Options
    ptx_row_widths/2,          % +Options, -Widths
    ptx_row_id_domain/4        % +Program, +Tables, +Options, -N
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).
:- use_module(library(assoc)).
:- use_module(library(yall)).
:- use_module(library(occurs)).
:- use_module(ptx_body_shape).
:- use_module(ptx_fact_load).
:- use_module(ptx_list_fold).

fp32_exact_max(16777216).

% ---------------------------------------------------------------------------
% Entry point

%% ptx_row_lower(+PI, +Program, +Facts, +Options, -Export)
%  Options: ids(N), the ID domain 1..N (see ptx_row_id_domain/4);
%  max_depth(K) for a named tree_distance/3 (default: the program's
%  ptx_bound(anc/2, max_depth(K)));
%  loop(passes(P)) or loop(levels_per_pass(L)): compile a pass kernel
%  for looped passes (note §8) instead of unrolling each recursion to
%  its bound.
%  loop(max_ops(N)): a limit on the kernel's ops; the compiler picks the
%  fewest passes whose kernel fits, the single pass when it does (note
%  §9). plan_work(W) caps the planner's emission work per candidate
%  (§9.2).
%  loop(in_kernel): run the pass kernel in a loop inside one row-kernel
%  launch (note §11), its body chosen by the options above (default
%  loop(passes(2))); loop(trips) adds the trips each row ran as an output.
%  list_pack(store) (the default) or list_pack(select): how a findall/3
%  list is packed into its columns (note §10.7).
%  list_reads(guarded) (the default) or list_reads(all): whether a table
%  scan under findall/3 reads a slot's value cells only where the slot has
%  a fact (note §10.7).
%  max_items(N) (default 8192, at most 2^24): refuse a predicate that uses member/2, or
%  searches facts or clauses for the first that fits, when its goals may go over more than
%  N slots in a row (notes §10.10, §10.11).
%  widths([PI-W, ..]): a scan of the fact table PI goes over at most W facts.
%  A row with a live scan of a key that has more ends incomplete, never cut
%  short, so a wider method or the host can take it. A table left out keeps
%  the width of its widest key (PTX_STEPPED_PADDING_DESIGN.md).
%  Under loop(max_ops(N)) the in-kernel loop is the default when the
%  limit forces passes (note §11.10); loop(host_passes) keeps host passes.
%
%  ID inputs are declared: `:- ptx_id_inputs(near/4, [1, 2]).` names the
%  head inputs that are IDs. Only those may reach a table key or a named
%  callee. The host op checks them before anything runs: the first one
%  outside 1..N makes the row bad(its position) ([dot] on #4528).
ptx_row_lower(PI, ProgramA, Facts, Options, Export) :-
    ptx_row_source(Options),
    ptx_row_widths(Options, Widths),
    check_widths(Widths, ProgramA),
    findall((:- '$ptx_scan_width'(T, W)), member(T-W, Widths), WidthDs),
    append(ProgramA, WidthDs, Program0),
    ptx_body_shape(PI, Program0, Report),
    (   Report.verdict == lowerable
    ->  true
    ;   refuse(classifier(Report.verdict))
    ),
    forall(member(T-_, Widths),
           (   memberchk(load_check(at_most_answers(_, T, _)), Report.obligations) -> true
           ;   refuse(width_of_no_scan(T))
           )),
    max_items(Options, MaxItems),
    (   integer(Report.item_slots), Report.item_slots > MaxItems
    ->  refuse(list_items_past_limit(Report.item_slots, max_items(MaxItems)))
    ;   true
    ),
    ptx_fold_program(Program0, Program, _),    % the steps of folds over flat terms (§10.9)
    % Only a named prior launch reads max_depth(K); it is no bound for a
    % recursion that is lowered from its clauses.
    (   memberchk(max_depth(K), Options),
        \+ memberchk(callee(_, _, named, prior_launch, _), Report.callees)
    ->  domain_error(ptx_max_depth_of_a_prior_launch(use(ptx_bound/2)), max_depth(K))
    ;   true
    ),
    ptx_load_facts(Report, Program, Facts, Loaded0),
    named_obligations(Report, Program0, NamedObls),
    findall(load_check(tree(RP, PP)), member((:- ptx_tree(RP, PP)), Program), TreeObls),
    append(NamedObls, TreeObls, ExtraObls),
    ptx_check_obligations(ExtraObls, Loaded0.tables),
    append(Loaded0.checked, ExtraObls, Checked0),
    sort(Checked0, Checked),
    ptx_row_id_domain(Program, Loaded0.tables, Options, N),
    id_inputs(PI, Report.mode, Program, N, IdPos),
    in_kernel_option(Options, InKernel, Options1),
    budget_option(Options1, Budget),
    ptx_shape_context(Program, Shape),
    Ctx0 = ctx{program:Program, shape:Shape, tables:Loaded0.tables, n:N, checked:Checked,
               named:Named, options:Options1, id_inputs:IdPos, loop:none,
               list_outputs:Report.list_outputs, widths:Widths},
    findall(P, member((:- ptx_named(P)), Program), Named),
    catch(( Budget == none
          ->  loop_option(Options1, Loop),
              Ctx = Ctx0.put(loop, Loop),
              once(compile_top(PI, Report.mode, Ctx, Export00))
          ;   budget_compile(PI, Report.mode, Ctx0, Budget, Export00)
          ),
          ptx_several_answers(Why), refuse(Why)),
    in_kernel_export(InKernel, Export00, Export0),
    maplist(term_text, Checked, CheckedText),
    ( N == none -> NJ = null ; NJ = N ),
    Export = Export0.put(_{checked:CheckedText, ids:NJ, id_inputs:IdPos}).

%% ptx_row_source(+Options)
%  One list of options, as someone wrote it: every option is one that
%  ptx_row_lower/5 reads, with a value it accepts, and no setting is made
%  twice with different values (the schedule is one setting: passes(P),
%  levels_per_pass(L) or max_ops(N)). So no option is ever ignored:
%  max_ops(2000) without its loop(...) used to give the single pass at any
%  size. ids(N) twice is ptx_row_id_domain/4's to refuse.
ptx_row_source(Options) :-
    must_be(list, Options),
    maplist(row_option, Options),
    findall(S-O, ( member(O, Options), row_setting(O, S) ), SOs0),
    sort(SOs0, SOs),
    (   append(_, [S1-O1, S1-O2|_], SOs)
    ->  domain_error(one_ptx_row_option(S1), [O1, O2])
    ;   true
    ).

%% ptx_row_options(+Own, +Plan, -Options)
%  A method's own options and the plan's, two sources each valid by itself
%  ([dot] on #4613). Where both make the same setting, the method's own
%  holds, in either direction: a fixed schedule over a limit, or a limit
%  over a fixed schedule. What only served the plan's schedule goes with
%  it: its plan_work(W), and host_passes under a fixed schedule, which is
%  host passes already. The other mode flags are not schedules and stay.
%  ids(N) from both must agree (ptx_row_id_domain/4).
ptx_row_options(Own, Plan, Options) :-
    ptx_row_source(Own),
    ptx_row_source(Plan),
    exclude(shadowed(Own, Plan), Plan, Rest),
    append(Own, Rest, Options).

shadowed(Own, _, O) :-
    row_setting(O, S), member(O1, Own), row_setting(O1, S), !.
shadowed(Own, Plan, O) :-
    memberchk(loop(max_ops(_)), Plan),
    member(loop(L), Own), row_schedule(L), !,
    (   O = plan_work(_) -> true
    ;   O == loop(host_passes), L \= max_ops(_)
    ).

row_setting(loop(L), schedule) :- row_schedule(L).
row_setting(max_depth(_), max_depth).
row_setting(plan_work(_), plan_work).
row_setting(list_pack(_), list_pack).
row_setting(list_reads(_), list_reads).
row_setting(max_items(_), max_items).
row_setting(widths(_), widths).

row_schedule(passes(_)).
row_schedule(levels_per_pass(_)).
row_schedule(max_ops(_)).

row_mode(in_kernel).
row_mode(trips).
row_mode(host_passes).

% row_option(+O): throws unless O is an option with a value it takes. The
% ID domain's own check says more about a bad ids(N).
row_option(O) :- \+ ground(O), !, instantiation_error(O).
row_option(ids(_)) :- !.
row_option(max_depth(K)) :- !, must_be(nonneg, K).
row_option(plan_work(W)) :- !, at_least_one(W, plan_work, W).
row_option(list_pack(P)) :- !, list_pack([list_pack(P)], _).
row_option(list_reads(R)) :- !, list_reads([list_reads(R)], _).
% At most 2^24, as many as a row can count exactly, and below the 2^53 where
% the classifier's bound of a deep recursion stops ([dot] on #4627).
row_option(max_items(N)) :- !,
    at_least_one(N, max_items, N),
    fp32_exact_max(M),
    ( N =< M -> true ; domain_error(max_items, N) ).
row_option(widths(Ws)) :- !,
    (   is_list(Ws), Ws \== [],
        forall(member(X, Ws), ( X = N/A-W, atom(N), integer(A), integer(W), W >= 1 )),
        findall(PI, member(PI-_, Ws), PIs), sort(PIs, Unique), same_length(PIs, Unique)
    ->  true
    ;   domain_error(one_positive_width_per_table, widths(Ws))
    ).
row_option(loop(L)) :- !, row_loop(L).
row_option(O) :-
    ( row_schedule(O) ; row_mode(O) ), !,
    domain_error(ptx_row_option(use(loop(O))), O).
row_option(O) :-
    domain_error(ptx_row_option, O).

row_loop(L) :- row_mode(L), !.
row_loop(max_ops(N)) :- !, at_least_one(N, max_ops, N).
row_loop(L) :- row_schedule(L), !, arg(1, L, N), at_least_one(N, loop_option, L).
row_loop(L) :- domain_error(loop_option, L).

at_least_one(N, Domain, Culprit) :-
    (   integer(N), N >= 1 -> true ; domain_error(Domain, Culprit) ).

%% ptx_row_widths(+Options, -Widths)
%  The PI-W pairs of widths([PI-W, ..]), or [].
ptx_row_widths(Options, Widths) :-
    ( memberchk(widths(Ws), Options) -> sort(Ws, Widths) ; Widths = [] ).

% Each table is one the program declares for scans, and W is no more than it
% may have: a typo must not leave a kernel at its full width.
check_widths([], _) :- !.
check_widths(Widths, Program) :-
    forall(member(PI-W, Widths),
           (   member((:- ptx_table(PI, Opts)), Program), memberchk(max_answers(N), Opts)
           ->  ( W =< N -> true ; refuse(width_over_max_answers(PI-W, N)) )
           ;   refuse(width_of_no_table_with_max_answers(PI))
           )).

%% ptx_row_id_domain(+Program, +Tables, +Options, -N)
%  The ID domain 1..N, from an explicit source only, never guessed from
%  the facts ([dot] on #4528): the option ids(N), the directive
%  `:- ptx_id_domain(N).`, or the tree of a named tree_distance/3 or of
%  a `:- ptx_tree(Root, Parent)` directive (its node count; the tree's
%  load check makes the nodes exactly 1..N). Sources that are given must agree. N is `none` when no
%  source is given. N must be at most 2^24 (IDs are exact float32).
ptx_row_id_domain(Program, Tables, Options, N) :-
    findall(option-V, member(ids(V), Options), S1),
    findall(directive-V, member((:- ptx_id_domain(V)), Program), S2),
    (   memberchk((:- ptx_named(tree_distance/3)), Program),
        memberchk(root/1-Rs, Tables), memberchk(parent/2-Ps, Tables)
    ->  length(Rs, NR), length(Ps, NP), V3 is NR + NP, S3 = [tree-V3]
    ;   S3 = []
    ),
    findall(tree-V4,
            ( member((:- ptx_tree(RP, PP)), Program),
              ( memberchk(RP-Rs4, Tables) -> true ; Rs4 = [] ),
              ( memberchk(PP-Ps4, Tables) -> true ; Ps4 = [] ),
              length(Rs4, NR4), length(Ps4, NP4), V4 is NR4 + NP4 ),
            S4),
    append([S1, S2, S3, S4], Srcs),
    pairs_values(Srcs, Vs0),
    sort(Vs0, Vs),
    (   Vs == [] -> N = none
    ;   Vs = [N]
    ->  (   integer(N), N >= 1 -> true ; refuse(id_domain(N)) ),
        fp32_exact_max(M),
        (   N =< M -> true ; refuse(id_domain_not_exact(N)) )
    ;   refuse(id_domains_disagree(Srcs))
    ).

id_inputs(Name/Arity, ModeHead, Program, N, IdPos) :-
    (   member((:- ptx_id_inputs(Name/Arity, IdPos0)), Program)
    ->  must_be(list(positive_integer), IdPos0), sort(IdPos0, IdPos)
    ;   IdPos = []
    ),
    ModeHead =.. [_|Mode],
    forall(member(P, IdPos),
           (   nth1(P, Mode, +) -> true ; refuse(id_input_not_an_input(Name/Arity, P)) )),
    (   IdPos \== [], N == none -> refuse(no_id_domain) ; true ).

% The load checks of each named callee's own definition (for
% tree_distance/3: one root, one parent per node, disjoint keys).
named_obligations(Report, Program, Obls) :-
    findall(O,
            ( member(callee(PI, ModeHead, named, prior_launch, _), Report.callees),
              ModeHead =.. [_|Mode],
              callee_report(PI, Mode, Program, R),
              member(O, R.obligations) ),
            Obls0),
    sort(Obls0, Obls).

callee_report(PI, Mode, Program, R) :-
    PI = Name/_,
    Spec =.. [Name|Mode],
    exclude(is_mode_of(PI), Program, P1),
    append(P1, [(:- mode(Spec))], P2),
    ptx_body_shape(PI, P2, R),
    (   R.verdict == lowerable -> true
    ;   refuse(named_callee(PI, R.verdict))
    ).

is_mode_of(N/A, (:- mode(S))) :- functor(S, N, A).

refuse(Why) :-
    throw(error(ptx_row_refused(Why), context(ptx_row_lower/5, _))).

% several(+Why): a goal compiled for its only answer may have more. The
% nearest goal of which only the first proof matters catches it and is
% compiled as a search (note §10.11); with none around it, the predicate is
% refused with Why.
several(Why) :- throw(ptx_several_answers(Why)).

term_text(T, S) :- format(string(S), "~q", [T]).

% ---------------------------------------------------------------------------
% Compile state: a dict threaded through the compiler.
%   n       wire counter
%   ops     emitted ops (reversed); nops, their number
%   wires   declared wires w(Name, Lo, Hi) (reversed)
%   tables  t(Name, Values, Lo, Hi) (reversed)
%   tabkey  (PI-Key)-tab(Present, Cols) cache
%   priors  prior launches (in order)
%   susp    suspension points of looped sites, susp(S, Run, ArgWires) (§8)
%   sites   looped recursion sites (export info, reversed)
%   state   state wire pairs In-Out of looped sites (reversed)
%   resum   the suspended wire of each looped site (resumable = their sum)
%   agg     inside an aggregate (S5), agg(Alive, Slots, Errors): the wire
%           "no error yet in this enumeration", the answers collected so
%           far and the error pairs so far (both reversed); else none
%           (findall/3 keeps e(Exists, Values, IdStatuses, NextPosition)
%           per slot, a value and a status per field of its template, the
%           position only with stores, §10.7 to §10.9)
%   lists   list outputs of the export (findall/3, note §10.4), reversed
%   items   the list items that member/2 has gone over so far (§10.10)
%   scans   scan(PI, Key, Input, W, Wider) of each scan with a width, and
%   steps   the stepped tables, steps(PI, Key, ..), once each (both reversed)
%   under   Ok-Alive, two wires of which the first implies the second:
%           member/2's last proof and the "no error yet" it ran under

%   cse     assoc Kind-Op -> wire: an op already emitted with the same
%           inputs is reused (all ops are pure; tables are read-only).
%           Unrolled recursions repeat many masks, tests and validity
%           checks, so this keeps the kernel smaller (slice 3).

init_state(st{n:0, ops:[], nops:0, wires:[], tables:[], tabkey:[], priors:[], cse:C,
               susp:[], sites:[], state:[], resum:[], agg:none, lists:[],
               items:0, scans:[], steps:[], under:none}) :-
    empty_assoc(C).

fresh(Prefix, Lo, Hi, W, St0, St) :-
    N is St0.n + 1,
    format(atom(W), '~w~d', [Prefix, N]),
    St = St0.put(_{n:N, wires:[w(W, Lo, Hi)|St0.wires]}).

declare(W, Lo, Hi, St0, St) :-
    St = St0.put(wires, [w(W, Lo, Hi)|St0.wires]).

emit(Op, St0, St) :-
    N is St0.nops + 1,
    plan_tick(op(N)),
    St = St0.put(_{ops:[Op|St0.ops], nops:N}).

value_wire(W, St0, St) :-
    fp32_exact_max(M), Lo is -M,
    fresh(v, Lo, M, W, St0, St).

bool_wire(W, St0, St) :- fresh(b, 0, 1, W, St0, St).

% op_wire(+Kind, +Op, -Out): the wire of Op (a dict without `out`), a
% fresh bool or value wire, or the wire of the same op emitted before.
% The cache key is ground: an anonymous dict's tag is a fresh variable,
% so two separately built `_{...}` ops are never == ([dot] on #4531).
op_wire(Kind, Op, Out, St0, St) :-
    canon(Op, COp),
    Key = Kind-COp,
    (   get_assoc(Key, St0.cse, Out0)
    ->  plan_tick(hit), Out = Out0, St = St0
    ;   (   Kind == bool -> bool_wire(Out, St0, S1) ; value_wire(Out, St0, S1) ),
        emit(Op.put(out, Out), S1, S2),
        put_assoc(Key, S2.cse, Out, C),
        St = S2.put(cse, C)
    ).

% Wire references are atoms (wire names) or integers (literals).

% b_and(+A, +B, -Out)
b_and(A, B, Out, St0, St) :-
    (   A == 0 -> Out = 0, St = St0
    ;   B == 0 -> Out = 0, St = St0
    ;   A == 1 -> Out = B, St = St0
    ;   B == 1 -> Out = A, St = St0
    ;   A == B -> Out = A, St = St0
    ;   op_wire(bool, _{op:boolean, expr:_{op:and, args:[A, B]}}, Out, St0, St)
    ).

% canon(+Term, -Ground): dicts as d(SortedPairs), recursively.
canon(T, C) :-
    (   is_dict(T)
    ->  dict_pairs(T, _, Ps),
        findall(K-V, ( member(K-V0, Ps), canon(V0, V) ), CPs),
        C = d(CPs)
    ;   is_list(T)
    ->  maplist(canon, T, C)
    ;   C = T
    ).

b_and_list([], 1, St, St).
b_and_list([A|As], Out, St0, St) :-
    b_and_list(As, O1, St0, St1),
    b_and(A, O1, Out, St1, St).

b_not(A, Out, St0, St) :-
    (   A == 0 -> Out = 1, St = St0
    ;   A == 1 -> Out = 0, St = St0
    ;   op_wire(bool, _{op:boolean, expr:_{op:not, args:[A]}}, Out, St0, St)
    ).

% b_cmp(+Op, +A, +B, -Out): Op in eq, neq, lt, le, gt, ge.
b_cmp(Op, A, B, Out, St0, St) :-
    (   integer(A), integer(B)
    ->  ( cmp_holds(Op, A, B) -> Out = 1 ; Out = 0 ), St = St0
    ;   op_wire(bool, _{op:boolean, expr:_{op:Op, args:[A, B]}}, Out, St0, St)
    ).

cmp_holds(eq, A, B) :- A =:= B.
cmp_holds(neq, A, B) :- A =\= B.
cmp_holds(lt, A, B) :- A < B.
cmp_holds(le, A, B) :- A =< B.
cmp_holds(gt, A, B) :- A > B.
cmp_holds(ge, A, B) :- A >= B.

% sum(+Terms, +Bias, -Out, +Kind): Terms are W-Coef. Kind is value or
% bool (the grid of the result). Folds constants and zero weights.
sum(Terms0, Bias0, Out, Kind, St0, St) :-
    foldl(fold_term, Terms0, []-Bias0, Terms1-Bias),
    reverse(Terms1, Terms),
    (   Terms == []
    ->  Out = Bias, St = St0
    ;   Terms = [W-1], Bias =:= 0
    ->  Out = W, St = St0
    ;   findall(_{w:C, x:W}, member(W-C, Terms), Ts),
        op_wire(Kind, _{op:affine, bias:Bias, terms:Ts}, Out, St0, St)
    ).

fold_term(_-C, Ts-B, Ts-B) :- C =:= 0, !.
fold_term(W-C, Ts-B0, Ts-B) :- integer(W), !, B is B0 + W * C.
fold_term(W-C, Ts-B, [W-C|Ts]-B).

% bool_sum(+Wires, -Out): the sum of exclusive 0/1 wires.
bool_sum(Ws, Out, St0, St) :-
    findall(W-1, member(W, Ws), Ts),
    sum(Ts, 0, Out, bool, St0, St).

% mask(+R, +X, -Out): X when R is 1, else 0 (R a 0/1 wire).
mask(R, X, Out, St0, St) :-
    (   R == 1 -> Out = X, St = St0
    ;   R == 0 -> Out = 0, St = St0
    ;   X == 0 -> Out = 0, St = St0
    ;   X == 1 -> Out = R, St = St0
    ;   op_wire(value, _{op:reglu, gate:R, val:X}, Out, St0, St)
    ).

% product of two values: reglu(X, Y) - reglu(-X, Y) (note S2).
product(X, Y, Out, St0, St) :-
    (   integer(X), integer(Y)
    ->  P is X * Y, exact_const(P), Out = P, St = St0
    ;   integer(X)
    ->  sum([Y-X], 0, Out, value, St0, St)
    ;   integer(Y)
    ->  sum([X-Y], 0, Out, value, St0, St)
    ;   op_wire(value, _{op:reglu, gate:X, val:Y}, P1, St0, S2),
        sum([X-(-1)], 0, NX, value, S2, S3),
        op_wire(value, _{op:reglu, gate:NX, val:Y}, P2, S3, S5),
        sum([P1-1, P2-(-1)], 0, Out, value, S5, St)
    ).

% select(+C, +X, +Y, -Out): X when C is 1, else Y.
select(C, X, Y, Out, St0, St) :-
    mask(C, X, MX, St0, S1),
    b_not(C, NC, S1, S2),
    mask(NC, Y, MY, S2, S3),
    sum([MX-1, MY-1], 0, Out, value, S3, St).

exact_const(V) :-
    fp32_exact_max(M),
    (   integer(V), V >= -M, V =< M -> true ; refuse(not_exact(V)) ).

% ---------------------------------------------------------------------------
% Environments: a list of Var-b(Wire, Pos). Pos is the head input position
% of an ID-checkable input, or none.

env_get(Env, V, W, P) :-
    member(X-b(W, P), Env), X == V, !.

env_bound(Env, V) :- env_get(Env, V, _, _).

env_put(Env, V, W, P, [V-b(W, P)|Env]).

% A term's wire: a bound variable or an integer constant.
term_wire(Env, T, W) :-
    (   var(T) -> env_get(Env, T, W, _), ( W = list(_, _, _, _) -> refuse(findall_list_used(value)) ; true )
    ;   integer(T) -> exact_const(T), W = T
    ;   refuse(non_integer_constant(T))
    ).

bound_term(Env, T) :-
    (   var(T) -> env_bound(Env, T) ; true ).

% ---------------------------------------------------------------------------
% Top level

compile_top(PI, ModeHead, Ctx, Export) :-
    PI = Name/Arity,
    ModeHead =.. [_|Mode],
    length(Args, Arity),
    Goal =.. [Name|Args],
    init_state(St0),
    declare(fail, 0, 1, St0, St1),
    declare(incomplete, 0, 1, St1, St2),
    findall(I, nth1(I, Mode, +), InPos),
    findall(I, nth1(I, Mode, -), OutPos),
    foldl(top_input(Args, Ctx.id_inputs), InPos, []-[]-St2, Env0-InWires0-St3),
    reverse(InWires0, InWires),
    pred_clauses(Ctx, PI, Cls),
    (   Ctx.loop \== none, bounded(Ctx, PI)
    ->  PInfos = [], PriorWires = [],
        site(Goal, PI, 1, Ctx, [], Env0, Env2, Ok, Fs, Bs, St3, St5)
    ;   Cls = [H-B], H =.. [_|HArgs], distinct_vars(HArgs)
    ->  H = Goal,
        split_priors(B, Ctx, Priors, Rest),
        (   Priors == []
        ->  St4 = St3, R0 = 1, Env1 = Env0, PInfos = [], PriorWires = []
        ;   foldl(prior_launch(Ctx), Priors, Env0-[]-St3, Env1-PInfos0-S1),
            reverse(PInfos0, PInfos),
            declare(prior_ok, 0, 1, S1, St4),
            R0 = prior_ok,
            findall(W, ( member(P, PInfos), member(W, P.out_wires) ), PW0),
            append(PW0, [prior_ok], PriorWires)
        ),
        goal(Rest, R0, Ctx.put(_{head:H, clause:(H-B)}), [PI-0], Env1, Env2, Ok, Fs, Bs, St4, St5)
    ;   PInfos = [], PriorWires = [],
        call_clauses(Goal, Cls, 1, Ctx, [PI-0], Env0, Env2, Ok, Fs, Bs, St3, St5)
    ),
    % fail, bad, outputs
    findall(_{w:1, x:W}, ( member(W, Fs), atom(W) ), FTerms),
    findall(1, ( member(W, Fs), W == 1 ), FConst),
    sum_list(FConst, FBias),
    emit(_{op:affine, out:fail, bias:FBias, terms:FTerms}, St5, St6),
    declare(bad, 0, Arity, St6, St7),
    findall(_{w:P, x:W}, ( member(P-W, Bs), integer(P), atom(W) ), BTerms),
    findall(P, ( member(P-W, Bs), integer(P), W == 1 ), BConst),
    sum_list(BConst, BBias),
    emit(_{op:affine, out:bad, bias:BBias, terms:BTerms}, St7, St7a),
    findall(_{w:1, x:W}, ( member(inc-W, Bs), atom(W) ), ITerms),
    findall(1, ( member(inc-W, Bs), W == 1 ), IConst),
    sum_list(IConst, IBias),
    emit(_{op:affine, out:incomplete, bias:IBias, terms:ITerms}, St7a, St7b),
    loop_outputs(Ctx, St7b, St8, LoopExport),
    foldl(top_output(Args, Env2, Ctx.list_outputs, Ok), OutPos, []-St8, OutWires0-St9),
    reverse(OutWires0, OutWires1),
    append(OutWires1, OutWires),
    append(OutWires, [bad], KOut),
    append(InWires, PriorWires, KIn),
    build_case(PI, St9, Case),
    maplist(mode_text, Mode, ModeText),
    term_text(PI, PIText),
    reverse(St9.lists, Lists),
    Export0 = _{predicate:PIText, mode:ModeText, inputs:KIn, outputs:KOut,
               head_inputs:InPos, head_outputs:OutPos, priors:PInfos,
               lists:Lists, case:Case},
    (   LoopExport == none -> Export1 = Export0 ; Export1 = Export0.put(LoopExport) ),
    width_export(St9, Export1, Export).

distinct_vars(As) :-
    maplist(var, As),
    sort(As, S), length(S, L), length(As, L).

mode_text(+, "+").
mode_text(-, "-").

top_input(Args, IdPos, I, Env0-Ws-St0, Env-[W|Ws]-St) :-
    format(atom(W), 'in_~d', [I]),
    fp32_exact_max(M), Lo is -M,
    declare(W, Lo, M, St0, St),
    nth1(I, Args, V),
    (   memberchk(I, IdPos) -> Pos = I ; Pos = none ),
    env_put(Env0, V, W, Pos, Env).

% A head output is one kernel output wire, or for a list output
% (findall/3, note §10.4) its length then its padded elements; when they
% are flat terms (§10.9), a block of M columns for each field in turn.
% A list that is empty wherever the row gets to has the columns of the shape
% it has in the program: what built the other ones may have stored them before
% it turned out that no row gets past them (§10.14).
top_output(Args, Env, Lists, Ok, I, Ws-St0, [Out|Ws]-St) :-
    nth1(I, Args, V),
    (   env_get(Env, V, X, _) -> true ; refuse(output_not_bound(I)) ),
    (   X = list(C, Es0, Shape0, _)
    ->  (   Shape0 == empty, memberchk(I-list(Shape, _), Lists) -> true ; Shape = Shape0 ),
        shape_size(Shape, NF),
        (   Es0 = stored(Pos, M)               % its stores name position Pos
        ->  (   Pos == I -> true ; refuse(list_output_at_two_positions(Pos, I)) ),
            Pack = store
        ;   Shape0 == empty
        ->  length(Es0, M), findall(E, ( between(1, NF, _), member(E, Es0) ), Es), Pack = select
        ;   Es = Es0, length(Es, NE), M is NE // NF, Pack = select
        ),
        format(atom(WL), 'out_~d_len', [I]),
        list_columns(Shape, I, M, WEs),
        out_wire(Ok, WL, C, St0, S1),
        (   Pack == store -> S2 = S1 ; foldl(out_wire(Ok), WEs, Es, S1, S2) ),
        Out = [WL|WEs],
        L0 = _{position:I, max_length:M, length:WL, elements:WEs, pack:Pack},
        (   Shape = F/N
        ->  term_text(F, FText), L = L0.put(_{functor:FText, fields:N})
        ;   L = L0
        ),
        St = S2.put(lists, [L|S2.lists])
    ;   format(atom(W), 'out_~d', [I]),
        out_wire(Ok, W, X, St0, St),
        Out = [W]
    ).

% The element columns of list output I: e1 .. eM, or f1_e1 .. f1_eM, f2_e1 ..
list_columns(empty, I, M, Ws) :- list_columns(scalar, I, M, Ws).
list_columns(scalar, I, M, Ws) :-
    findall(W, ( between(1, M, J), format(atom(W), 'out_~d_e~d', [I, J]) ), Ws).
list_columns(_/N, I, M, Ws) :-
    findall(W, ( between(1, N, K), between(1, M, J),
                 format(atom(W), 'out_~d_f~d_e~d', [I, K, J]) ), Ws).

shape_size(scalar, 1).
shape_size(empty, 1).                       % its columns are those of integers (§10.14)
shape_size(_/N, N).

out_wire(Ok, W, X, St0, St) :-
    fp32_exact_max(M), Lo is -M,
    declare(W, Lo, M, St0, St1),
    (   Ok == 1, atom(X)
    ->  emit(_{op:affine, out:W, bias:0, terms:[_{w:1, x:X}]}, St1, St)
    ;   mask(Ok, X, MX, St1, St2),
        (   integer(MX)
        ->  emit(_{op:affine, out:W, bias:MX, terms:[]}, St2, St)
        ;   emit(_{op:affine, out:W, bias:0, terms:[_{w:1, x:MX}]}, St2, St)
        )
    ).

pred_clauses(Ctx, Name/Arity, Cls) :-
    get_dict(marked, Ctx, Name/Arity-Marked), !,
    copy_term(Marked, Cls).
pred_clauses(Ctx, Name/Arity, Cls) :-
    functor(H, Name, Arity),
    findall(H-B, ( member(C, Ctx.program), C \= (:- _),
                   ( C = (H :- B) -> true ; C = H, B = true ) ), Cls).

% ---------------------------------------------------------------------------
% Prior launches: leading calls to named predicates.

split_priors(B, Ctx, Priors, Rest) :-
    conj_list(B, Gs),
    leading_named(Gs, Ctx, Priors, RestGs),
    list_conj(RestGs, Rest).

conj_list((A, B), L) :- !, conj_list(A, LA), conj_list(B, LB), append(LA, LB, L).
conj_list(G, [G]).

list_conj([], true).
list_conj([G], G) :- !.
list_conj([G|Gs], (G, R)) :- list_conj(Gs, R).

leading_named([G|Gs], Ctx, [G|Ps], Rest) :-
    callable(G), functor(G, N, A), memberchk(N/A, Ctx.named), !,
    leading_named(Gs, Ctx, Ps, Rest).
leading_named(Gs, _, [], Gs).

prior_launch(Ctx, G, Env0-Ps-St0, Env-[P|Ps]-St) :-
    functor(G, Name, Arity),
    G =.. [_|Args],
    length(Ps, K0), K is K0 + 1,
    foldl(prior_arg(K, Env0), Args, 1-[]-[]-[]-Env0-St0,
          _-InPos0-BadMap0-OutWs0-Env-St),
    reverse(InPos0, InPos), reverse(BadMap0, BadMap), reverse(OutWs0, OutWs),
    named_data(Name/Arity, Ctx, Data),
    term_text(Name/Arity, PIText),
    P = _{predicate:PIText, name:Name, arity:Arity, in_positions:InPos,
          bad_map:BadMap, out_wires:OutWs, data:Data}.

prior_arg(K, Env0, A, J-In-BM-Out-Env-St0, J1-In1-BM1-Out1-Env1-St) :-
    J1 is J + 1,
    (   var(A), env_get(Env0, A, _, Pos), integer(Pos)
    ->  In1 = [Pos|In], BM1 = [[J, Pos]|BM], Out1 = Out, Env1 = Env, St = St0
    ;   var(A), \+ env_bound(Env, A)
    ->  format(atom(W), 'p~d_out~d', [K, J]),
        fp32_exact_max(M), Lo is -M,
        declare(W, Lo, M, St0, St),
        env_put(Env, A, W, none, Env1),
        In1 = In, BM1 = BM, Out1 = [W|Out]
    ;   var(A), env_bound(Env0, A)
    ->  refuse(prior_input_not_a_declared_id(J))
    ;   refuse(prior_launch_argument(A))
    ).

% Data a named op needs on the host. Only tree_distance/3 has a named op.
named_data(tree_distance/3, Ctx, _{parents:Parents, max_depth:K}) :- !,
    (   memberchk(root/1-Roots, Ctx.tables) -> true ; Roots = [] ),
    (   memberchk(parent/2-PRows, Ctx.tables) -> true ; PRows = [] ),
    (   Roots = [root(R)] -> true ; refuse(named_op_data(tree_distance/3, roots(Roots))) ),
    findall(C-P, member(parent(C, P), PRows), CPs),
    msort([R-0|CPs], Pairs),
    pairs_keys_values(Pairs, Nodes, Parents),
    length(Nodes, NN),
    numlist(1, NN, Expected),
    (   Nodes == Expected -> true ; refuse(named_op_data(tree_distance/3, nodes_not_1_to_n)) ),
    (   memberchk(max_depth(K), Ctx.options) -> true
    ;   member((:- ptx_bound(anc/2, max_depth(K))), Ctx.program) -> true
    ;   refuse(named_op_data(tree_distance/3, no_max_depth))
    ),
    % #4498's op reads row offsets up to n * (max_depth + 1) in float32.
    fp32_exact_max(M),
    (   NN * (K + 1) =< M -> true
    ;   refuse(named_op_data(tree_distance/3, too_large(NN, max_depth(K))))
    ).
named_data(PI, _, _) :-
    refuse(no_named_op(PI)).

% ---------------------------------------------------------------------------
% Clauses of a predicate as a first-answer chain:
%   ( B1' -> true ; B2' -> true ; ... ; fail )
% where Bi' unifies the call's arguments with clause i's head, runs its
% body, and binds the call's outputs.

call_clauses(Goal, Cls, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    distinct_outputs(Goal, Env0),
    Goal =.. [_|Args],
    chain(Cls, Args, R, Ctx, Stack, Env0, Results, [], Bs0, St0, St1, LastF),
    findall(O, member(res(O, _), Results), Oks),
    (   Results = [res(Ok, E1)]
    ->  out_vars(Args, Env0, Outs),
        bind_outs_single(Outs, E1, Env0, Env), St = St1
    ;   bool_sum(Oks, Ok, St1, St2),
        out_vars(Args, Env0, Outs),
        foldl(bind_out_chain(Results), Outs, Env0-St2, Env-St)
    ),
    Fs = LastF, Bs = Bs0.

% A rule call with the same unbound variable as two outputs needs the two
% answers to unify, which the output binding does not do: refused
% ([dot] on 08ad5fa: aliased(X, A) :- ts(X, A, A)).
distinct_outputs(Goal, Env0) :-
    Goal =.. [_|Args],
    include(unbound_var(Env0), Args, Outs0),
    unique_vars(Outs0, Outs),
    length(Outs0, N0), length(Outs, N),
    (   N0 =:= N -> true
    ;   functor(Goal, F, A), refuse(repeated_output(F/A))
    ).

out_vars(Args, Env0, Outs) :-
    include(unbound_var(Env0), Args, Outs0),
    unique_vars(Outs0, Outs).

unbound_var(Env, V) :- var(V), \+ env_bound(Env, V).

unique_vars([], []).
unique_vars([V|Vs], [V|Us]) :-
    exclude(==(V), Vs, Vs1),
    unique_vars(Vs1, Us).

bind_outs_single([], _, Env, Env).
bind_outs_single([V|Vs], E1, Env0, Env) :-
    (   env_get(E1, V, W, P) -> true ; refuse(output_not_bound(V)) ),
    env_put(Env0, V, W, P, Env1),
    bind_outs_single(Vs, E1, Env1, Env).

bind_out_chain(Results, V, Env0-St0, Env-St) :-
    findall(O-W-P, ( member(res(O, E), Results), O \== 0,
                     ( env_get(E, V, W, P) -> true ; refuse(output_not_bound(V)) ) ),
            OWPs),
    findall(O-W, member(O-W-_, OWPs), OWs),
    findall(P, member(_-_-P, OWPs), Ps),
    (   Ps = [P0|Ps1] -> foldl(pos_merge, Ps1, P0, Pos) ; Pos = none ),
    (   OWs == [], member(res(_, E1), Results), env_get(E1, V, W1, _), W1 = list(_, _, _, _)
    ->  Out = W1, St = St0                    % never reached, and still a list
    ;   merge_answers(OWs, Out, St0, St)
    ),
    env_put(Env0, V, Out, Pos, Env).

% merge_answers(+OkWires, -Out): the answer of the clause that succeeded
% (the Ok wires are exclusive). A list output (§10.4) merges its length
% and each element the same way; its elements have one shape (§10.9), and an
% empty list goes with any (§10.14): it has no element to add. A list with no
% columns is its slots (merge_slots/4).
merge_answers(OWs, Out, St0, St) :-
    (   OWs = [_-list(slots, none, _, _)|_]
    ->  one_shape(OWs, Shape),
        (   forall(member(_-W, OWs), W = list(slots, none, _, _))
        ->  true ; refuse(list_output_not_a_list_in_every_clause)
        ),
        merge_slots(OWs, Slots, St0, St),
        Out = list(slots, none, Shape, Slots)
    ;   OWs = [_-list(_, stored(Pos, M), _, _)|_]
    ->  % §10.7: the clause that succeeded stored last, so only the length
        % is merged.
        one_shape(OWs, Shape),
        (   forall(member(_-W, OWs), W = list(_, stored(Pos, M), _, _))
        ->  true ; refuse(list_output_not_a_list_in_every_clause)
        ),
        findall(O-C, member(O-list(C, _, _, _), OWs), OCs),
        merge_answers(OCs, C1, St0, St),
        Out = list(C1, stored(Pos, M), Shape, merged)
    ;   OWs = [_-list(_, _, _, _)|_]
    ->  one_shape(OWs, Shape),
        include(has_shape(Shape), OWs, EWs), EWs = [_-list(_, Es0, _, _)|_],
        length(Es0, M),
        (   forall(member(_-list(_, Es, _, _), EWs), length(Es, M))
        ->  true ; refuse(list_output_not_a_list_in_every_clause)
        ),
        findall(O-C, member(O-list(C, _, _, _), OWs), OCs),
        merge_answers(OCs, C1, St0, S1),
        (   M =:= 0 -> Js = [] ; numlist(1, M, Js) ),
        foldl(merge_elem(EWs), Js, Es1, S1, St),
        Out = list(C1, Es1, Shape, merged)
    ;   member(_-list(_, _, _, _), OWs)
    ->  refuse(list_output_not_a_list_in_every_clause)
    ;   foldl(masked_term, OWs, []-St0, Ts-S1),
        sum(Ts, 0, Out, value, S1, St)
    ).

one_shape(OWs, Shape) :-
    (   findall(S, ( member(_-W, OWs), ( W = list(_, _, S0, _) -> S = S0 ; S = none ) ), Ss),
        ptx_list_shapes(Ss, Shape), Shape \== none
    ->  true
    ;   refuse(list_output_not_a_list_in_every_clause)
    ).

has_shape(Shape, _-list(_, _, Shape, _)).

% merge_slots(+OkLists, -Slots): the slots of a list that one of several
% clauses or branches has built (note §10.12), one clause's after the other's.
% At most one of them succeeds, as the classifier has proved: two answers
% would be two lists, not a longer one ([dot]). So each slot is guarded by its
% clause's success, and those of a clause that failed after it had built the
% list count for nothing. With one clause there is nothing to tell apart: what
% reads the list runs only where that clause has succeeded.
merge_slots([_-list(_, _, _, Slots)], Slots, St, St) :- !.
merge_slots(OLs, Slots, St0, St) :-
    foldl(clause_slots, OLs, Slotss, St0, St),
    append(Slotss, Slots),
    length(Slots, NS),
    list_positions_exact(NS).

clause_slots(Ok-list(_, _, _, Slots0), Slots, St0, St) :-
    foldl(clause_slot(Ok), Slots0, Slots, St0, St).

clause_slot(Ok, e(O0, Vs, Ps, _), e(O, Vs, Ps, none), St0, St) :- b_and(Ok, O0, O, St0, St).

merge_elem(OWs, J, E, St0, St) :-
    findall(O-X, ( member(O-list(_, Es, _, _), OWs), nth1(J, Es, X) ), OXs),
    merge_answers(OXs, E, St0, St).

masked_term(O-W, Ts-St0, [M-1|Ts]-St) :- mask(O, W, M, St0, St).

% chain(+Clauses, +Args, +R, ...) -> Results res(Ok, Env), bad terms, and
% the fail wires of the last clause.
chain([C|Cs], Args, R, Ctx, Stack, Env0, [res(Ok, E1)|Rs], Bs0, Bs, St0, St, LastF) :-
    C = H-B,
    H =.. [_|HArgs],
    head_goals(Args, HArgs, Env0, HGs, PendOut),
    clause_goal(HGs, B, G0),
    goal(G0, R, Ctx.put(_{head:H, clause:C}), Stack, Env0, E0, Ok0, F, B1, St0, St1),
    append(Bs0, B1, Bs2),
    bind_pending(PendOut, E0, E1),
    Ok = Ok0,
    (   Cs == []
    ->  Rs = [], Bs = Bs2, St = St1, LastF = F
    ;   bool_sum(F, R2, St1, St2),
        chain(Cs, Args, R2, Ctx, Stack, Env0, Rs, Bs2, Bs, St2, St, LastF)
    ).

clause_goal([], B, B) :- !.
clause_goal(HGs, B, G) :- list_conj(HGs, HG), G = (HG, B).

% head_goals(+CallArgs, +HeadArgs, +Env, -Goals, -PendingOutputs)
% A call argument that is bound (or a constant) is matched with the head
% argument: head(Var) =  call value. An unbound call argument is an
% output: it takes the head argument's value after the body.
head_goals([], [], _, [], []).
head_goals([A|As], [H|Hs], Env, Gs, Ps) :-
    (   bound_term(Env, A)
    ->  Gs = ['$head'(H, A)|Gs1], Ps = Ps1
    ;   Gs = Gs1, Ps = [A-H|Ps1]
    ),
    head_goals(As, Hs, Env, Gs1, Ps1).

bind_pending([], E, E).
bind_pending([V-H|Ps], E0, E) :-
    (   var(H)
    ->  (   env_get(E0, H, W, P) -> true ; refuse(output_not_bound(H)) )
    ;   integer(H) -> exact_const(H), W = H, P = none
    ;   refuse(non_integer_constant(H))
    ),
    (   env_bound(E0, V)
    ->  E1 = E0                  % the same output variable twice: keep the first
    ;   env_put(E0, V, W, P, E1)
    ),
    bind_pending(Ps, E1, E).

% ---------------------------------------------------------------------------
% Goals: goal(+G, +R, +Ctx, +Stack, +Env0, -Env, -Ok, -Fails, -Bads)

goal(G, _, _, _, _, _, _, _, _, _, _) :- var(G), !, refuse(meta_call).
goal(true, R, _, _, Env, Env, R, [], [], St, St) :- !.
goal(fail, R, _, _, Env, Env, 0, [R], [], St, St) :- !.
goal(false, R, _, _, Env, Env, 0, [R], [], St, St) :- !.
goal((A, B), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :- !,
    goal(A, R, Ctx, Stack, Env0, Env1, Ok1, F1, B1, St0, St1),
    goal(B, Ok1, Ctx, Stack, Env1, Env, Ok, F2, B2, St1, St),
    append(F1, F2, Fs), append(B1, B2, Bs).
goal((C -> T ; E), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :- !,
    ite(C, T, E, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
goal((C -> T), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :- !,
    ite(C, T, fail, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
goal((_ ; _), _, _, _, _, _, _, _, _, _, _) :- !, refuse(disjunction).
goal(\+ G, R, Ctx, Stack, Env, Env, Ok, [GOk], Bs, St0, St) :- !,
    first_proof(none, G, R, Ctx, Stack, Env, _, GOk, GF, Bs, St0, St1),
    bool_sum(GF, Ok, St1, St).
goal(once(G), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :- !,
    first_proof(once(G), G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
goal('$head'(H, A), R, _, _, Env0, Env, Ok, Fs, [], St0, St) :- !,
    head_match(H, A, R, Env0, Env, Ok, Fs, St0, St).
goal(X is E, R, _, _, Env0, Env, Ok, Fs, [], St0, St) :- !,
    expr(E, R, Env0, W, St0, St1),
    (   var(X), \+ env_bound(Env0, X)
    ->  env_put(Env0, X, W, none, Env), Ok = R, Fs = [], St = St1
    ;   Env = Env0,
        expr(X, R, Env0, WX, St1, St2),
        test(eq, WX, W, R, Ok, Fs, St2, St)
    ).
goal(G, R, _, _, Env, Env, Ok, Fs, [], St0, St) :-
    arith_compare(G, Op, X, Y), !,
    expr(X, R, Env, WX, St0, St1),
    expr(Y, R, Env, WY, St1, St2),
    test(Op, WX, WY, R, Ok, Fs, St2, St).
goal(X = Y, R, Ctx, Stack, Env0, Env, Ok, [], Bs, St0, St) :-
    ( V = X, L = Y ; V = Y, L = X ),
    var(V), ptx_written_list(L, _), !,
    (   env_bound(Env0, V) -> refuse(findall_list_not_fresh) ; true ),
    written_list(L, Env0, W),
    env_put(Env0, V, W, none, Env1),
    returned_list(Ctx, Stack, V, r(Env1, R, [])-St0, r(Env, Ok, Bs)-St).
goal(X = Y, R, _, _, Env0, Env, Ok, Fs, [], St0, St) :- !,
    unify(X, Y, R, Env0, Env, Ok, Fs, St0, St).
goal(X == Y, R, _, _, Env, Env, Ok, Fs, [], St0, St) :- !,
    both_wires(Env, X, Y, WX, WY),
    test(eq, WX, WY, R, Ok, Fs, St0, St).
goal(X \== Y, R, _, _, Env, Env, Ok, Fs, [], St0, St) :- !,
    both_wires(Env, X, Y, WX, WY),
    test(neq, WX, WY, R, Ok, Fs, St0, St).
goal(X \= Y, R, _, _, Env, Env, Ok, Fs, [], St0, St) :- !,
    both_wires(Env, X, Y, WX, WY),
    test(neq, WX, WY, R, Ok, Fs, St0, St).
goal(aggregate_all(Spec, G, Res), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :- !,
    aggregate(Spec, G, Res, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
% An aggregate whose range site_plan/7 used (rule 3, §10.5, §5A): the
% planner's range must hold for what the enumeration emits ([dot]).
goal('$agg_range'(Info, aggregate_all(Spec, G, Res)), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs,
     St0, St) :- !,
    aggregate_(Info, Spec, G, Res, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
goal(findall(T, G, L), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :- !,
    findall_list(T, G, L, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
goal(G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    G = foldl(S, L, A0, A), list_goal(G, Ctx), !,
    fold_list(S, L, A0, A, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
goal(G, R, Ctx, _, Env0, Env, Ok, Fs, [], St0, St) :-
    G = member(E, L), list_goal(G, Ctx), !,
    (   outer_vars(G, Ctx, Env0, []) -> Env = Env0 ; several(nondeterministic(member/2)) ),
    list_has(E, L, member/2, R, Ctx, Env0, Ok, Fs, St0, St).
goal(G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    G = memberchk(E, L), list_goal(G, Ctx), !,
    search(G, '$list_member'(E, L, memberchk/2), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
goal(G, R, Ctx, _, Env0, Env, Ok, Fs, [], St0, St) :-
    list_goal(G, Ctx), !,
    read_list(G, R, Env0, Env, Ok, Fs, St0, St).
goal(G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    callable(G),
    functor(G, N, A),
    (   memberchk(N/A, Ctx.named)
    ->  refuse(prior_launch_not_leading(N/A))
    ;   memberchk(N/A-Rows, Ctx.tables)
    ->  catch(lookup(every, G, N/A, Rows, R, Ctx, Env0, Env, Ok, Fs, Bs, St0, St),
              ptx_several_answers(Why),
              (   first_fact(G, Ctx, Env0), outer_vars(G, Ctx, Env0, [])
              ->  lookup(first, G, N/A, Rows, R, Ctx, Env0, Env, Ok, Fs, Bs, St0, St)
              ;   several(Why)
              ))
    ;   pred_clauses(Ctx, N/A, []), \+ memberchk(N/A-_, Stack)
    ->  refuse(no_primitive(N/A))
    ;   outer_vars(G, Ctx, Env0, [])         % a test: its first proof is enough
    ->  % Once a rule has needed a search, so do the calls of it in that
        % search: to try each first would double the work at every level.
        ( get_dict(searched, Ctx, Ss) -> true ; Ss = [] ),
        (   memberchk(N/A, Ss) -> true
        ;   catch(( rule(G, N/A, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St), Done = true ),
                  ptx_several_answers(_), true)
        ),
        (   Done == true -> true
        ;   Env = Env0,
            search(none, '$clauses'(G), R, Ctx.put(searched, [N/A|Ss]), Stack, Env0, _, Ok, Fs, Bs, St0, St)
        )
    ;   one_answer(G, N/A, Ctx, Env0),
        rule(G, N/A, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St)
    ).

% A call of a rule, compiled for one answer: the first clause that succeeds.
rule(G, N/A, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    (   memberchk('$site'(N/A, S, L, Lvl), Stack),
        memberchk(N/A-Level, Stack)
    ->  rec_bound(N/A, Ctx, K),
        site_call(G, N/A, Level, S, L, Lvl, K, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St)
    ;   memberchk(N/A-Level, Stack)          % the innermost frame of N/A
    ->  rec_bound(N/A, Ctx, K),
        Level1 is Level + 1,
        (   Level1 =< K
        ->  pred_clauses(Ctx, N/A, Cls),
            call_clauses(G, Cls, R, Ctx, [N/A-Level1|Stack], Env0, Env, Ok, Fs, Bs, St0, St)
        ;   past_bound(G, R, Env0, Env, Ok, Fs, Bs), St = St0
        )
    ;   Ctx.loop \== none, bounded(Ctx, N/A), \+ in_recursion(Ctx, Stack),
        \+ memberchk('$agg', Stack)
    ->  site(G, N/A, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St)
    ;   pred_clauses(Ctx, N/A, Cls),
        call_clauses(G, Cls, R, Ctx, [N/A-0|Stack], Env0, Env1, Ok1, Fs, Bs1, St0, St1),
        G =.. [_|Args],
        out_vars(Args, Env0, Outs),
        foldl(returned_list(Ctx, Stack), Outs, r(Env1, Ok1, Bs1)-St1, r(Env, Ok, Bs)-St)
    ).

% one_answer(+G, +PI, +Ctx, +Env): the clauses of a call whose answer is used
% exclude each other, by the classifier's own proof. Else a goal after it may
% need a later clause's answer: \+ ( two(Y), Y > 3 ) with two(1). two(5).
one_answer(G, PI, Ctx, Env) :-
    G =.. [_|Args],
    findall(M, ( member(A, Args), ( bound_term(Env, A) -> M = (+) ; M = (-) ) ), Mode),
    ptx_clauses_overlap(Ctx.shape, PI, Mode, Overlap),
    (   Overlap == none -> true ; several(overlapping_clauses(PI, Overlap)) ).

% The declared bound of a recursion (the classifier refuses one without).
rec_bound(PI, Ctx, K) :-
    (   member((:- ptx_bound(PI, max_depth(K))), Ctx.program)
    ->  must_be(nonneg, K)
    ;   refuse(unbounded(PI))
    ).

% A recursive call past the bound: when it runs, the row is incomplete
% (note S4, way 2). It never succeeds, so its outputs are never read
% live; they are bound to 0 for the goals after it, which run on zeros.
past_bound(G, R, Env0, Env, 0, [], [inc-R]) :-
    G =.. [_|Args],
    out_vars(Args, Env0, Outs),
    foldl([V, E0, E]>>env_put(E0, V, 0, none, E), Outs, Env0, Env).

% ---------------------------------------------------------------------------
% Looped passes (note §8): a bounded recursion compiled as a pass of L
% levels that reads and writes a per-row state, instead of all K + 1
% levels in one kernel. Only with the option loop(passes(P)) or
% loop(levels_per_pass(L)).
%
% Each call site of a bounded recursion (outside any recursion) carries
% a state: phase (0 not started, 1 suspended, 2 done), level (levels used
% before this pass), the inputs of the suspended call, the running sum of
% each output, and the outputs once done. In a pass the site starts from
% the state (phase 1) or from the caller's values (phase 0), or reads its
% outputs (phase 2). It is unrolled L levels; a recursive call at level L
% suspends: it writes its inputs to the state and succeeds with outputs
% 0, so the additive goals after it add up this pass's share of the sum.
% A call at global level level + d > K makes the row incomplete, as in
% slice 3 (the bound wins over the pass boundary, [dot]). A suspended row
% is `incomplete` with the `resumable` output 1.
%
% site_plan/7 decides which recursions may be resumed (note §8.2); the
% others are unrolled to their bound inside the pass kernel, as before.

loop_option(Options, Loop) :-
    (   memberchk(loop(L0), Options)
    ->  (   L0 = passes(P), integer(P), P >= 1 -> Loop = L0
        ;   L0 = levels_per_pass(L), integer(L), L >= 1 -> Loop = L0
        ;   L0 = max_ops(_) -> domain_error(loop_option_with_max_ops, L0)
        ;   domain_error(loop_option, L0)
        )
    ;   Loop = none
    ).

% in_kernel_option(+Options, -InKernel, -Options1) (notes §11.4, §11.10):
% InKernel is none or in_kernel(Trips, How): Trips true with loop(trips),
% How explicit (loop(in_kernel)) or default (loop(max_ops(N)) with no
% mode given: the size limit picks the in-kernel loop, §11.10).
% loop(host_passes) keeps host passes under a limit; it needs max_ops (a
% fixed schedule is host passes already, and alone it picks no body), and
% contradicts in_kernel and trips. Options1 drops the mode flags, and adds
% loop(passes(2)) when in_kernel has no other loop option to choose its
% body. loop(trips) needs the in-kernel loop.
in_kernel_option(Options, InKernel, Options1) :-
    exclude([O]>>( O == loop(in_kernel) ; O == loop(trips) ; O == loop(host_passes) ),
            Options, Rest),
    ( memberchk(loop(trips), Options) -> T = true ; T = false ),
    (   memberchk(loop(host_passes), Options)
    ->  (   memberchk(loop(in_kernel), Options)
        ->  domain_error(loop_mode, [in_kernel, host_passes])
        ;   T == true
        ->  domain_error(loop_trips_without_in_kernel, loop(trips))
        ;   memberchk(loop(max_ops(_)), Rest)
        ->  InKernel = none, Options1 = Rest
        ;   domain_error(loop_host_passes_without_max_ops, loop(host_passes))
        )
    ;   memberchk(loop(in_kernel), Options)
    ->  InKernel = in_kernel(T, explicit),
        (   memberchk(loop(_), Rest) -> Options1 = Rest
        ;   append(Rest, [loop(passes(2))], Options1)
        )
    ;   memberchk(loop(max_ops(_)), Rest)
    ->  InKernel = in_kernel(T, default), Options1 = Rest
    ;   T == true
    ->  domain_error(loop_trips_without_in_kernel, loop(trips))
    ;   InKernel = none, Options1 = Rest
    ).

% in_kernel_export(+InKernel, +E0, -E): with the in-kernel loop and a pass
% kernel, loop.in_kernel = {max_trips: T, trips: B}, T the export's
% max_passes_needed (§9.3). A single pass (a limit it fits) stays as it
% is. T must fit the f32 trip counter (1..2^24, §11.2 [dot]): past it, an
% explicit loop(in_kernel) is refused, and the size limit's default falls
% back to host passes (§11.10), unless loop(trips) asked for the loop.
in_kernel_export(none, E, E).
in_kernel_export(in_kernel(Trips, How), E0, E) :-
    (   get_dict(loop, E0, Loop)
    ->  max_passes_needed(E0, T),
        fp32_exact_max(TMax),
        (   T =< TMax
        ->  E = E0.put(loop, Loop.put(in_kernel, _{max_trips:T, trips:Trips}))
        ;   How == default, Trips == false
        ->  E = E0
        ;   refuse(in_kernel_trips(max_trips(T), most(TMax)))
        )
    ;   E = E0
    ).

levels_per_pass(passes(P), K, L) :- L is (K + P) // P.     % ceil((K + 1) / P)
levels_per_pass(levels_per_pass(L), _, L).

bounded(Ctx, PI) :-
    memberchk((:- ptx_bound(PI, max_depth(_))), Ctx.program).

% A frame of a bounded recursion is on the stack: a call here is inside
% a recursion, so it is unrolled, never a site of its own.
in_recursion(Ctx, Stack) :-
    member(P-_, Stack), P = _/_, bounded(Ctx, P), !.

site(G, PI, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    distinct_outputs(G, Env0),
    rec_bound(PI, Ctx, K),
    levels_per_pass(Ctx.loop, K, L),
    G =.. [_|Args],
    findall(I, ( nth1(I, Args, A), bound_term(Env0, A) ), InPos),
    length(Args, Ar),
    numlist(1, Ar, All),
    subtract(All, InPos, OutPos),
    term_text(PI, PIText),
    site_plan(PI, Ctx, K, OutPos, Args, Env0, Verdict),
    (   Verdict = no(Why)
    ->  term_text(Why, WhyText),
        Info = _{predicate:PIText, resumed:false, reason:WhyText, bound:K},
        S1 = St0.put(sites, [Info|St0.sites]),
        pred_clauses(Ctx, PI, Cls),
        call_clauses(G, Cls, R, Ctx, [PI-0|Stack], Env0, Env, Ok, Fs, Bs, S1, St)
    ;   Verdict = ok(Aggs, Marked),
        (   Marked == none -> CtxS = Ctx ; CtxS = Ctx.put(marked, Marked) ),
        site_resumed(G, PI, K, L, InPos, OutPos, R, CtxS, Stack, Env0, Env, Ok, Fs, Bs, St0, S9),
        include([I]>>(get_dict(resumed, I, true)), St0.sites, Prev),
        length(Prev, NPrev), S is NPrev + 1,
        Info0 = _{predicate:PIText, site:S, resumed:true, levels_per_pass:L,
                  bound:K, inputs:InPos, outputs:OutPos},
        findall(N, member(agg(count, N, _, _), Aggs), Caps),
        maplist(addend_range_json, Aggs, Ranges),
        (   Caps == [] -> Info1 = Info0 ; Info1 = Info0.put(count_caps, Caps) ),
        (   Ranges == [] -> Info = Info1 ; Info = Info1.put(addend_ranges, Ranges) ),
        St = S9.put(sites, [Info|S9.sites])
    ).

% The export's view of an aggregate addend's range (agg_addend/5).
addend_range_json(agg(Op, N, TL-TH, RL-RH),
                  _{op:Op, slots:NJ, template:[TL, TH], range:[RL, RH]}) :-
    ( N == none -> NJ = null ; NJ = N ).

site_resumed(G, PI, K, L, InPos, OutPos, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    include([I]>>(get_dict(resumed, I, true)), St0.sites, Prev),
    length(Prev, NPrev), S is NPrev + 1,
    G =.. [_|Args],
    fp32_exact_max(M), Lo is -M, K1 is K + 1,
    % state inputs
    site_wire(S, phase, in, PhIn), site_wire(S, level, in, LvIn),
    declare(PhIn, 0, 2, St0, S0a), declare(LvIn, 0, K1, S0a, S0b),
    maplist(site_wire_i(S, arg, in), InPos, ArgIns),
    maplist(site_wire_i(S, acc, in), OutPos, AccIns),
    maplist(site_wire_i(S, out, in), OutPos, OutIns),
    append([ArgIns, AccIns, OutIns], VIns),
    foldl(declare_value(Lo, M), VIns, S0b, S1),
    b_cmp(eq, PhIn, 1, IsSusp, S1, S2),
    b_cmp(eq, PhIn, 2, IsDone, S2, S3),
    b_not(IsDone, NotDone, S3, S4),
    b_and(R, NotDone, Run, S4, S5),
    b_and(Run, IsSusp, SRun, S5, S6),
    b_minus(Run, SRun, NRun, S6, S7),
    mask(SRun, LvIn, Lvl, S7, S8),
    % the call's inputs: the state's (suspended) or the caller's (new)
    findall(W-P, ( member(I, InPos), nth1(I, Args, A), term_wire(Env0, A, W),
                   ( var(A) -> env_get(Env0, A, _, P) ; P = none ) ), EWPs),
    pairs_keys_values(EWPs, EWs, EPs),
    foldl(pick(SRun, NRun), ArgIns, EWs, ArgWs, S8, S9),
    site_positions(G, PI, S, L, Lvl, Run, ArgWs, EPs, InPos, OutPos, Ctx, Stack,
                   Env0, ArgPs, S9),
    site_body(G, PI, S, L, Lvl, Run, ArgWs, ArgPs, InPos, OutPos, Ctx, Stack,
              Env0, OWs, Ok0, Fs, Bs0, Susp, S9, S10),
    findall(RG, member(susp(_, RG, _, _), Susp), RGs),
    bool_sum(RGs, SuspT, S10, S11),
    b_minus(Ok0, SuspT, OkDone, S11, S12),
    b_and(R, IsDone, DoneR, S12, S13),
    % outputs: running sum plus this pass's share
    site_outputs(AccIns, OutIns, OWs, SRun, DoneR, OkDone, Totals, OutVals, S13, S14),
    % state outputs
    sum([DoneR-2, OkDone-2, SuspT-1], 0, PhNext, value, S14, S15),
    sum([Lvl-1], L, LvSum, value, S15, S16),
    mask(SuspT, LvSum, LvNext, S16, S17),
    length(InPos, NIn), numlist(1, NIn, InIdx),
    foldl(susp_arg(Susp), InIdx, ArgNexts, S17, S18),
    foldl(mask(SuspT), Totals, AccNexts, S18, S19),
    site_wire(S, phase, out, PhOut), site_wire(S, level, out, LvOut),
    maplist(site_wire_i(S, arg, out), InPos, ArgOuts),
    maplist(site_wire_i(S, acc, out), OutPos, AccOuts),
    maplist(site_wire_i(S, out, out), OutPos, OutOuts),
    append([[PhOut, LvOut], ArgOuts, AccOuts, OutOuts], SOuts),
    append([[PhNext, LvNext], ArgNexts, AccNexts, OutVals], SVals),
    append([[PhIn, LvIn], ArgIns, AccIns, OutIns], SIns),
    foldl(copy_out, SOuts, SVals, S19, S20),
    pairs_keys_values(NewPairs, SIns, SOuts),
    reverse(NewPairs, RevPairs),
    append(RevPairs, S20.state, State),
    % the caller's view: done before or done now; suspended is incomplete
    bool_sum([DoneR, OkDone], Ok, S20, S21),
    args_at(OutPos, Args, OutVars),
    foldl([V, W, E0, E]>>env_put(E0, V, W, none, E), OutVars, OutVals, Env0, Env),
    (   SuspT == 0 -> Bs = Bs0 ; append(Bs0, [inc-SuspT], Bs) ),
    St = S21.put(_{state:State, resum:[SuspT|S21.resum]}).

site_wire(S, Field, Dir, W) :- format(atom(W), 's~d_~w_~w', [S, Field, Dir]).
site_wire_i(S, Field, Dir, I, W) :- format(atom(W), 's~d_~w~d_~w', [S, Field, I, Dir]).

% pick(+C1, +C2, +X, +Y, -Out): C1 * X + C2 * Y, C1 and C2 exclusive.
pick(C1, C2, X, Y, Out, St0, St) :-
    scaled(C1, X, T1, St0, S1),
    scaled(C2, Y, T2, S1, S2),
    append(T1, T2, Ts),
    sum(Ts, 0, Out, value, S2, St).

% scaled(+C, +X, -Terms): the terms of C * X (C a 0/1 wire or constant).
scaled(C, X, Ts, St0, St) :-
    (   integer(X) -> Ts = [C-X], St = St0
    ;   mask(C, X, MX, St0, St), Ts = [MX-1]
    ).

site_outputs([], [], [], _, _, _, [], [], St, St).
site_outputs([A|As], [O|Os], [W|Ws], SRun, DoneR, OkDone, [T|Ts], [V|Vs], St0, St) :-
    site_output(SRun, DoneR, OkDone, A, O, W, T, V, St0, S1),
    site_outputs(As, Os, Ws, SRun, DoneR, OkDone, Ts, Vs, S1, St).

site_output(SRun, DoneR, OkDone, AccIn, OutIn, OW, Total, OutVal, St0, St) :-
    mask(SRun, AccIn, AccCur, St0, S1),
    sum([AccCur-1, OW-1], 0, Total, value, S1, S2),
    scaled(DoneR, OutIn, T1, S2, S3),
    scaled(OkDone, Total, T2, S3, S4),
    append(T1, T2, Ts),
    sum(Ts, 0, OutVal, value, S4, St).

susp_arg(Susp, I, Out, St0, St) :-
    findall(RG-W, ( member(susp(_, RG, Ws, _), Susp), nth1(I, Ws, W) ), RWs),
    foldl(scaled_acc, RWs, []-St0, Ts-S1),
    sum(Ts, 0, Out, value, S1, St).

copy_out(Name, W, St0, St) :-
    fp32_exact_max(M), Lo is -M,
    declare(Name, Lo, M, St0, S1),
    (   integer(W)
    ->  emit(_{op:affine, out:Name, bias:W, terms:[]}, S1, St)
    ;   emit(_{op:affine, out:Name, bias:0, terms:[_{w:1, x:W}]}, S1, St)
    ).

% site_body: the site's call unrolled L levels from the inputs ArgWs.
% Returns the outputs' wires and the suspension points of this site.
site_body(G, PI, S, L, Lvl, Run, ArgWs, ArgPs, InPos, OutPos, Ctx, Stack,
          Env0, OWs, Ok, Fs, Bs, Susp, St0, St) :-
    G =.. [Name|Args],
    length(Args, Ar), length(Args2, Ar),
    G2 =.. [Name|Args2],
    foldl(put_in(Args2), InPos, ArgWs, ArgPs, Env0, EnvA),
    pred_clauses(Ctx, PI, Cls),
    S1 = St0.put(susp, []),
    call_clauses(G2, Cls, Run, Ctx, ['$site'(PI, S, L, Lvl), PI-0|Stack],
                 EnvA, EnvB, Ok, Fs, Bs, S1, S2),
    Susp = S2.susp,
    St = S2.put(susp, St0.susp),
    findall(W, ( member(J, OutPos), nth1(J, Args2, V),
                 ( env_get(EnvB, V, W, _) -> true ; refuse(output_not_bound(J)) ) ), OWs).

put_in(Args2, I, W, P, E0, E) :- nth1(I, Args2, V), env_put(E0, V, W, P, E).

% The ID status (pos) of each input of the call: the caller's merged with
% what the suspended calls hand on, to a fixpoint (at most 3 rounds).
site_positions(G, PI, S, L, Lvl, Run, ArgWs, EPs, InPos, OutPos, Ctx, Stack,
               Env0, Ps, St0) :-
    site_positions_(3, EPs, EPs, G, PI, S, L, Lvl, Run, ArgWs, InPos, OutPos,
                    Ctx, Stack, Env0, Ps, St0).

site_positions_(N, EPs, Ps0, G, PI, S, L, Lvl, Run, ArgWs, InPos, OutPos,
                Ctx, Stack, Env0, Ps, St0) :-
    plan_scratch(site_body(G, PI, S, L, Lvl, Run, ArgWs, Ps0, InPos, OutPos, Ctx, Stack,
                           Env0, _, _, _, _, Susp, St0, _)),
    findall(SPs, member(susp(_, _, _, SPs), Susp), SPss),
    merge_positions([EPs|SPss], Ps1),
    (   Ps1 == Ps0
    ->  Ps = Ps0
    ;   N =< 1
    ->  maplist([_, none]>>true, Ps0, Ps)
    ;   N1 is N - 1,
        site_positions_(N1, EPs, Ps1, G, PI, S, L, Lvl, Run, ArgWs, InPos, OutPos,
                        Ctx, Stack, Env0, Ps, St0)
    ).

merge_positions([P0|Pss], Ps) :-
    foldl([Q, A, B]>>maplist(pos_merge, A, Q, B), Pss, P0, Ps).

% A recursive call inside a looped site (Level is the caller's level in
% this pass, Lvl the levels used before this pass).
site_call(G, PI, Level, S, L, Lvl, K, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    Level1 is Level + 1,
    Lim is K - Level1,
    (   Lim < 0 -> Past = 1, S1 = St0
    ;   b_cmp(gt, Lvl, Lim, Past, St0, S1)
    ),
    b_and(R, Past, RP, S1, S2),
    b_minus(R, RP, RG, S2, S3),
    (   RP == 0 -> BP = [] ; BP = [inc-RP] ),
    (   Level1 < L
    ->  pred_clauses(Ctx, PI, Cls),
        call_clauses(G, Cls, RG, Ctx, [PI-Level1|Stack], Env0, Env, Ok, Fs, B1, S3, St),
        append(BP, B1, Bs)
    ;   % suspend: hand on the inputs, succeed with outputs 0
        G =.. [_|Args],
        findall(W-P, ( member(A, Args), bound_term(Env0, A), term_wire(Env0, A, W),
                       ( var(A) -> env_get(Env0, A, _, P) ; P = none ) ), WPs),
        pairs_keys_values(WPs, Ws, Ps),
        out_vars(Args, Env0, Outs),
        foldl([V, E0, E]>>env_put(E0, V, 0, none, E), Outs, Env0, Env),
        Ok = RG, Fs = [], Bs = BP,
        St = S3.put(susp, [susp(S, RG, Ws, Ps)|S3.susp])
    ).

% The state and `resumable` outputs of the kernel, and their export.
loop_outputs(Ctx, St0, St, Export) :-
    (   Ctx.loop == none
    ->  Export = none, St = St0
    ;   reverse(St0.state, Pairs),
        pairs_keys_values(Pairs, Ins, Outs),
        bool_sum(St0.resum, RW, St0, S1),
        declare(resumable, 0, 1, S1, S2),
        (   integer(RW)
        ->  emit(_{op:affine, out:resumable, bias:RW, terms:[]}, S2, St)
        ;   emit(_{op:affine, out:resumable, bias:0, terms:[_{w:1, x:RW}]}, S2, St)
        ),
        reverse(St0.sites, Sites),
        (   Ctx.loop = passes(P) -> LD = _{passes:P} ; Ctx.loop = levels_per_pass(LL), LD = _{passes:null, levels_per_pass:LL} ),
        Export = _{loop:LD.put(sites, Sites), state_inputs:Ins, state_outputs:Outs,
                   resumable:resumable}
    ).

% ---------------------------------------------------------------------------
% A kernel size limit that picks the pass count (note §9)
%
% loop(max_ops(N)) bounds the ops of the generated row kernel (its final
% case.ops, after CSE, which happens as ops are emitted). The named prior
% launches are separate kernels and are not counted. The planner tries,
% fewest passes first: the single pass; then, if it does not fit, a probe
% at one level per pass (loop(levels_per_pass(1))), which shows which
% sites resume and their bounds; then pass kernels for P = 2, 3, ...,
% generated one at a time from the resumed sites' bounds only, each P the
% next at which a resumed site's levels per pass change. The first that
% fits is the export.
%
% A candidate stops when its kernel passes N ops (too_large: on the final
% emission path ops only accumulate, so it cannot fit), or when the
% planner's emission work passes plan_work(W) (default 20 N; stopped: may
% or may not fit). Emission work counts every op emitted and every CSE
% hit, scratch bodies that the compiler discards included (the ID-status
% fixpoint of site_positions/14); a scratch body counts towards the work
% only, never towards the size, since its op count need not be the final
% body's ([dot] on 97ab1fe). It is a count of emission steps, not a time
% or memory limit.

budget_option(Options, Budget) :-
    (   memberchk(loop(max_ops(N)), Options)
    ->  (   integer(N), N >= 1 -> true ; domain_error(max_ops, N) ),
        forall(( member(loop(L), Options), L \= max_ops(_) ),
               domain_error(loop_option_with_max_ops, L)),
        (   memberchk(plan_work(W), Options)
        ->  (   integer(W), W >= 1 -> true ; domain_error(plan_work, W) )
        ;   W is 20 * N
        ),
        Budget = budget(N, W)
    ;   memberchk(plan_work(W), Options)
    ->  domain_error(plan_work_without_max_ops, W)
    ;   Budget = none
    ).

% plan_tick(+Kind): count one op emitted (op(N), N the kernel's ops so
% far, from the state the compiler threads) or one CSE hit (hit) while a
% budgeted candidate compiles; stop it at either limit. The work count is
% global, so it counts all emission work, including states the compiler
% drops. Inside a scratch body the size is not checked.
plan_tick(Kind) :-
    (   nb_current(ptx_row_plan, plan(MaxOps, MaxWork))
    ->  flag(ptx_row_plan_work, Wk, Wk + 1),
        (   Wk >= MaxWork -> throw(ptx_row_plan_stop(stopped)) ; true ),
        (   Kind = op(Ops), MaxOps \== none, Ops > MaxOps,
            \+ nb_current(ptx_row_scratch, true)
        ->  throw(ptx_row_plan_stop(too_large))
        ;   true
        )
    ;   true
    ).

% plan_scratch(:Goal): Goal compiles a body whose state is discarded. The
% mark is backtrackable, so it holds exactly while Goal runs or is
% backtracked into.
plan_scratch(Goal) :-
    (   nb_current(ptx_row_scratch, Old) -> true ; Old = false ),
    b_setval(ptx_row_scratch, true),
    call(Goal),
    b_setval(ptx_row_scratch, Old).

% plan_candidate(+PI, +Mode, +Ctx, +MaxOps, +MaxWork, -Result)
%  Result: fits(Export, Ops), too_large or stopped.
plan_candidate(PI, Mode, Ctx, MaxOps, MaxWork, Result) :-
    flag(ptx_row_plan_work, _, 0),
    setup_call_cleanup(
        nb_setval(ptx_row_plan, plan(MaxOps, MaxWork)),
        catch(plan_compile(PI, Mode, Ctx, Result),
              ptx_row_plan_stop(Why),
              Result = Why),
        nb_delete(ptx_row_plan)).

% A helper, so that the dict access runs after compile_top/4 (functional
% notation inside catch/3 would be evaluated before it).
plan_compile(PI, Mode, Ctx, fits(Export, Ops)) :-
    b_setval(ptx_row_scratch, false),
    once(compile_top(PI, Mode, Ctx, Export)),
    length(Export.case.ops, Ops).

budget_compile(PI, Mode, Ctx0, budget(N, W), Export) :-
    plan_candidate(PI, Mode, Ctx0, N, W, R1),
    T1 = _{passes:1, levels:null, result:R1S, ops:R1Ops},
    (   R1 = fits(E1, O1)
    ->  R1S = "fits", R1Ops = O1,
        budget_export(E1, 1, O1, null, N, W, true, [T1], Export)
    ;   atom_string(R1, R1S), R1Ops = null,
        plan_candidate(PI, Mode, Ctx0.put(loop, levels_per_pass(1)), none, W, ProbeR),
        (   ProbeR = fits(PE, PO)
        ->  site_bounds(PE, BKs, Unresumed),
            (   BKs == []
            ->  Trials = [T1], Chosen = none
            ;   first_passes(BKs, P0),
                plan_scan(P0, BKs, PI, Mode, Ctx0, N, W, [T1], Trials, Chosen)
            ),
            (   Chosen = chosen(P, E, Ops)
            ->  stopped_before(Trials, Complete),
                budget_export(E, P, Ops, PO, N, W, Complete, Trials, Export)
            ;   stopped_before(Trials, true)
            ->  maplist(site_reason, Unresumed, Why),
                refuse(kernel_too_large(max_ops(N), probe_ops(PO), unresumed(Why)))
            ;   refuse(kernel_size_unknown(max_ops(N), plan_work(W)))
            )
        ;   refuse(kernel_size_unknown(max_ops(N), plan_work(W)))
        )
    ).

budget_export(E0, P, Ops, Probe, N, W, Complete, Trials, Export) :-
    max_passes_needed(E0, MPN),
    Rec = _{max_ops:N, plan_work:W, ops:Ops, passes:P, probe_ops:Probe,
            complete:Complete, max_passes_needed:MPN, trials:Trials},
    Export = E0.put(budget, Rec).

% true when no trial stopped on the work limit.
stopped_before(Trials, Complete) :-
    (   member(T, Trials), get_dict(result, T, "stopped") -> Complete = false ; Complete = true ).

% The resumed sites' bounds, Pred-K pairs (each once), and the sites not
% resumed, from the probe's export.
site_bounds(PE, BKs, Unresumed) :-
    findall(Pr-K, ( member(S, PE.loop.sites), get_dict(resumed, S, true),
                    get_dict(predicate, S, Pr), get_dict(bound, S, K) ), BKs0),
    sort(BKs0, BKs),
    include(unresumed_site, PE.loop.sites, Unresumed).

unresumed_site(S) :- get_dict(reason, S, _).

site_reason(S, Pr-Why) :- get_dict(predicate, S, Pr), get_dict(reason, S, Why).

% first_passes(+BKs, -P): 2, or none if every bound is 0 (one level each,
% the single pass already).
first_passes(BKs, P) :-
    (   member(_-K, BKs), K >= 1 -> P = 2 ; P = none ).

% next_passes(+P, +BKs, -P1): the next pass count at which some site's
% levels per pass change, or none once every site is at one level. For
% L = ceil((K + 1) / P) > 1, the first P' with fewer levels is
% ceil((K + 1) / (L - 1)) ([dot] on 97ab1fe).
next_passes(P, BKs, P1) :-
    findall(Q, ( member(_-K, BKs), levels_per_pass(passes(P), K, L), L > 1,
                 Q is (K + L - 1) // (L - 1) ), Qs),
    (   Qs == [] -> P1 = none ; min_list(Qs, P1) ).

% pass_candidates(+BKs, -Ps): every candidate pass count in order (for the
% tests; the planner generates them one at a time).
pass_candidates(BKs, Ps) :-
    first_passes(BKs, P0),
    pass_candidates_(P0, BKs, Ps).

pass_candidates_(none, _, []) :- !.
pass_candidates_(P, BKs, [P|Ps]) :-
    next_passes(P, BKs, P1),
    pass_candidates_(P1, BKs, Ps).

% budget_levels(+P, +BKs, -Levels): levels per pass of each resumed bound.
budget_levels(P, BKs, Ls) :-
    findall(L, ( member(_-K, BKs), levels_per_pass(passes(P), K, L) ), Ls).

plan_scan(none, _, _, _, _, _, _, Acc, Trials, none) :- !, reverse(Acc, Trials).
plan_scan(P, BKs, PI, Mode, Ctx0, N, W, Acc, Trials, Chosen) :-
    budget_levels(P, BKs, Ls),
    findall(_{predicate:Pr, bound:K, levels:L},
            ( nth1(I, BKs, Pr-K), nth1(I, Ls, L) ), LD),
    plan_candidate(PI, Mode, Ctx0.put(loop, passes(P)), N, W, R),
    (   R = fits(E, Ops)
    ->  T = _{passes:P, levels:LD, result:"fits", ops:Ops},
        reverse([T|Acc], Trials),
        Chosen = chosen(P, E, Ops)
    ;   atom_string(R, RS),
        T = _{passes:P, levels:LD, result:RS, ops:null},
        next_passes(P, BKs, P1),
        plan_scan(P1, BKs, PI, Mode, Ctx0, N, W, [T|Acc], Trials, Chosen)
    ).

% max_passes_needed(+Export, -M): a conservative bound on the passes any
% row needs (note §9.3). Sites run in sequence, and a site starts in the
% pass its predecessor finishes, so M = sum over the resumed sites of
% ceil((K + 1) / L), minus one per site after the first. 1 without loop.
max_passes_needed(Export, M) :-
    (   get_dict(loop, Export, Loop)
    ->  findall(Np, ( member(S, Loop.sites), get_dict(resumed, S, true),
                      Np is (S.bound + S.levels_per_pass) // S.levels_per_pass ),
                Ns),
        length(Ns, NS),
        sum_list(Ns, Sum),
        (   NS =:= 0 -> M = 1 ; M is Sum - (NS - 1) )
    ;   M = 1
    ).

% Which recursions can be resumed (note §8.2)
%
% site_plan(+PI, +Ctx, +K, +OutPos, +Args, +Env0, -Verdict): ok, or
% no(Why), and then the site is unrolled to its bound as in slice 3.
%   1. linear, not nested: no other bounded recursion in PI's clauses or
%      their callees; one clause has the recursive call, and it is the
%      last, so a failed call fails the caller;
%   2. after the call only `Out is Out0 + E` or `Out = Out0`, with Out0
%      the call's output or an earlier such Out, E bound before the call;
%      each head output comes from the call's output in the same position;
%      the call's outputs and each destination are fresh, so these goals
%      bind and never test ([dot]);
%   3. E's variables and the base outputs are bound only to integer
%      constants, or E's to an aggregate's result with a range
%      (agg_addend/5), and, per occurrence and signed ([dot]),
%      max(0, Bhi) + (K + 1) * Ehi =< 2^24 and
%      min(0, Blo) + (K + 1) * Elo >= -2^24, Ehi (Elo) the sum of the
%      terms' positive (negative) parts;
%   4. the call is not in an if-then-else condition, under \+ or in a
%      disjunction.
% Verdict ok(Aggs, Marked): Aggs the ranges agg(Op, N, T, R) of the
% aggregates rule 3 used (one per occurrence, in the order of E's terms),
% Marked none or PI-Clauses, the site's clauses with each such aggregate
% marked '$agg_range'(Info, Agg), so that its lowering checks the range
% (goal/11).

site_plan(PI, Ctx, K, OutPos, Args, Env0, Verdict) :-
    catch(( plan_checks(PI, Ctx, K, OutPos, Args, Env0, Aggs, Marked),
            Verdict = ok(Aggs, Marked) ),
          plan_no(Why), Verdict = no(Why)).

no(Why) :- throw(plan_no(Why)).

plan_checks(PI, Ctx, K, OutPos, Args, Env0, Aggs, Marked) :-
    % The state between passes has no list, so a recursion that is given one is
    % unrolled to its bound in every pass (note §10.13).
    (   member(A0, Args),
        ( var(A0) -> env_get(Env0, A0, list(_, _, _, _), _) ; ptx_written_list(A0, _) )
    ->  no(list_argument)
    ;   true
    ),
    (   forall(member(J, OutPos), ( nth1(J, Args, A), var(A), \+ env_bound(Env0, A) ))
    ->  true ; no(output_given_at_call)
    ),
    nested_check(Ctx, PI),
    pred_clauses(Ctx, PI, Cls),
    findall(I, ( nth1(I, Cls, _-B), contains_call(B, PI) ), RecIs),
    length(Cls, NC),
    (   RecIs = [NC] -> true
    ;   RecIs = [_] -> no(recursive_clause_not_last)
    ;   no(several_recursive_clauses)
    ),
    foldl(clause_plan(PI, Ctx, OutPos, NC), Cls, iv(0, 0, 0, 0)-[], iv(EP, EN, BLo, BHi)-Counts0),
    % Signed (§5A): the positive and the negative parts of a level's
    % addend terms bound every partial sum in any order, with or without
    % the base, from above and from below ([dot]).
    fp32_exact_max(M),
    Hi is max(0, BHi) + (K + 1) * EP,
    Lo is min(0, BLo) + (K + 1) * EN,
    (   Hi > M -> no(total_not_bounded(Hi))
    ;   Lo < -M -> no(total_not_bounded(Lo))
    ;   true
    ),
    reverse(Counts0, Counts),
    pairs_values(Counts, Aggs),
    (   Counts == []
    ->  Marked = none
    ;   maplist(mark_counts(Counts), Cls, MCls),
        Marked = PI-MCls
    ).

clause_plan(PI, Ctx, OutPos, NC, H-B, iv(P0, N0, BL0, BH0)-C0, iv(P, N, BL, BH)-C) :-
    H =.. [_|HArgs],
    args_at(OutPos, HArgs, HOs),
    leaves(B, Leaves),
    (   contains_call(B, PI)
    ->  rec_path(B, PI, Call, Before, After),
        Call =.. [_|CArgs],
        args_at(OutPos, CArgs, CallOuts),
        (   maplist(var, CallOuts) -> true ; no(output_given_at_recursive_call) ),
        % [dot] on 329ddfa: the call's outputs and every destination after
        % it must be fresh, so `is` and `=` there bind and never test.
        length(HArgs, Ar), numlist(1, Ar, AllPos), subtract(AllPos, OutPos, InPos),
        args_at(InPos, HArgs, HIns), args_at(InPos, CArgs, CIns),
        term_variables([Before, HIns, CIns], Bound0),
        (   forall(member(V, CallOuts), \+ memberchk_eq(V, Bound0)),
            unique_vars(CallOuts, U), length(U, NU), length(CallOuts, NU)
        ->  true ; no(recursive_output_not_fresh)
        ),
        append(Bound0, CallOuts, Bound1),
        fresh_destinations(After, Bound1),
        pairs_keys_values(Carried0, CallOuts, OutPos),
        additive(After, Carried0, Carried, [], ETerms),
        maplist(output_slot(Carried), HOs, OutPos),
        Cnt = cnt(PI, Ctx, OutPos, NC, H-B),
        reverse(ETerms, ETermsInOrder),
        foldl(addend_iv(Cnt, Leaves, After, HArgs), ETermsInOrder, 0-0-C0, CP-CN-C),
        P is max(P0, CP), N is min(N0, CN),
        foldl(base_iv(Leaves, After), HOs, BL0-BH0, BL-BH)
    ;   P = P0, N = N0, C = C0,
        foldl(base_iv(Leaves, []), HOs, BL0-BH0, BL-BH)
    ).

% addend_iv(+Cnt, +Leaves, +Excl, +HArgs, +Sign-Term, +P0-N0-C0, -P-N-C):
% the term's interval, times its sign, adds its positive part to P and
% its negative part to N. Each occurrence of a variable adds its own
% bound, so in `D is D0 + C + C` a count C with cap N gives 2N ([dot]).
addend_iv(Cnt, Leaves, Excl, HArgs, S-T, P0-N0-C0, P-N-C) :-
    (   integer(T)
    ->  Lo0 = T, Hi0 = T, C = C0
    ;   \+ ( member(H, HArgs), H == T ), const_var(T, Leaves, Excl, Lo0-Hi0)
    ->  C = C0
    ;   agg_addend(Cnt, HArgs, T, Agg, Info),
        Info = agg(_, _, _, Lo0-Hi0),
        C = [Agg-Info|C0]
    ),
    (   S > 0 -> Lo = Lo0, Hi = Hi0 ; Lo is -Hi0, Hi is -Lo0 ),
    P is P0 + max(0, Hi),
    N is N0 + min(0, Lo).

% An aggregate's result as the addend (§10.5; findall design-space note
% §5A, [dot] on the plans). V is an addend after the recursive call; it
% may be the result of aggregate_all(Spec, G, V), Spec count, sum(X),
% max(X) or min(X), when
%   - that aggregate is the first goal mentioning V on the path that has
%     succeeded when the call runs (dom_items/3): a conjunct of the
%     clause or of the branch holding the call, or of the condition of an
%     if-then-else whose then-branch holds it (a failed condition's
%     bindings are undone, so an else-branch never borrows them);
%   - V is not in the head or in G (identity, not unification);
%   - its range is known (agg_info/6).
% Info is agg(Op, N, TLo-THi, RLo-RHi): N the slots (count and sum; none
% for max and min), TLo..THi each proof's value (with 0, the value of a
% slot with no proof), RLo..RHi the result's. Anything else keeps the
% site unrolled with the reason.
agg_addend(cnt(PI, Ctx, OutPos, NC, H-B), HArgs, V, Agg, Info) :-
    findall(Op, ( sub_term(T, B), compound(T), compound_name_arity(T, aggregate_all, 3),
                  arg(3, T, R), R == V, arg(1, T, S), spec_op(S, Op) ), Ops),
    (   Ops == [] -> no(addend_not_constant) ; true ),
    (   member(Op, Ops), \+ memberchk(Op, [count, sum, max, min]) -> no(addend_no_range(Op)) ; true ),
    (   member(X, HArgs), X == V -> agg_no(Ops, result_not_fresh) ; true ),
    dom_items(B, PI, Items),
    (   member(It, Items), item_goal(It, G0), occurs_var(V, G0) -> true
    ;   agg_no(Ops, not_on_path)
    ),
    (   It = dom(Agg), compound(Agg), compound_name_arity(Agg, aggregate_all, 3),
        arg(3, Agg, R), R == V
    ->  arg(2, Agg, AG),
        (   occurs_var(V, AG) -> agg_no(Ops, result_not_fresh) ; true )
    ;   It = dom(G1), \+ binds_count_inside(G1, V)
    ->  agg_no(Ops, result_not_fresh)
    ;   agg_no(Ops, not_on_path)
    ),
    agg_info(PI, Ctx, OutPos, NC, H-B, Agg, Info).

% The reasons keep #4571's names when every aggregate binding V is a count.
agg_no(Ops, Why) :-
    (   forall(member(O, Ops), O == count) -> atom_concat(count_, Why, R)
    ;   atom_concat(aggregate_, Why, R)
    ),
    no(R).

% agg_info(+PI, +Ctx, +OutPos, +NC, +H-B, +Agg, -Info)
%   count:  N slots (cap_label/7), result 0..N;
%   sum(X): N slots, X's values TLo..THi (with 0), result
%           N·TLo..N·THi (every partial sum of the enumeration is too);
%   max(X), min(X): X's values TLo..THi (with 0), the result one of
%           them; no proof fails the clause before the call.
agg_info(PI, Ctx, OutPos, NC, H-B, Agg, agg(Op, N, TLo-THi, RLo-RHi)) :-
    arg(1, Agg, Spec), spec_op(Spec, Op),
    (   Op == count
    ->  cap_label(PI, Ctx, OutPos, NC, H-B, Agg, N),
        TLo = 1, THi = 1, RLo = 0, RHi = N
    ;   template_range(Ctx, H-B, Agg, TLo-THi),
        (   Op == sum
        ->  cap_label(PI, Ctx, OutPos, NC, H-B, Agg, N),
            RLo is N * TLo, RHi is N * THi
        ;   N = none, RLo = TLo, RHi = THi
        )
    ).

% template_range(+Ctx, +H-B, +Agg, -Lo-Hi): the template of sum/max/min
% is an integer, or a variable that occurs nowhere in the clause but in
% Agg (by identity) and whose first mention among the top-level goals of
% Agg's goal is a fact table goal (one the load built, Ctx.tables) with
% it at column J: then Lo..Hi is the hull of 0 and column J of every
% loaded fact, the same facts the lowering builds its tables from. The
% lowering checks each slot against it (agg_range_check/4).
template_range(Ctx, H-B, Agg, Lo-Hi) :-
    arg(1, Agg, Spec), spec_op(Spec, Op), arg(1, Spec, X),
    (   integer(X), Op == sum            % max/min: a variable only (agg_template/1)
    ->  Lo0 = X, Hi0 = X
    ;   var(X)
    ->  strip_occurrence(Agg, B, B1),
        (   occurs_var(X, H-B1) -> no(aggregate_template_not_fresh) ; true ),
        arg(2, Agg, G), conj_list(G, Gs),
        (   member(G1, Gs), occurs_var(X, G1) -> true ; no(addend_template_range_unknown(Op)) ),
        (   callable(G1), functor(G1, F, A), memberchk(F/A-Rows, Ctx.tables),
            G1 =.. [_|As], nth1(J, As, Y), Y == X
        ->  true
        ;   no(addend_template_range_unknown(Op))
        ),
        findall(Vj, ( member(Row, Rows), arg(J, Row, Vj) ), Vs),
        (   maplist(integer, Vs) -> true ; no(addend_template_range_unknown(Op)) ),
        min_list([0|Vs], Lo0), max_list([0|Vs], Hi0)
    ;   no(addend_template_range_unknown(Op))
    ),
    Lo1 is min(0, Lo0), Hi1 is max(0, Hi0),
    (   agg_range_test_shrink(D), integer(D), D >= 0
    ->  Lo = Lo1, Hi is max(0, Hi1 - D)
    ;   Lo = Lo1, Hi = Hi1
    ).

% Tests only, per thread: lowers the planner's template maximum by D
% (D >= 0; it can only tighten it), so that a test can show the lowering
% refusing a slot outside the planned range (agg_range_mismatch, [dot]).
:- thread_local agg_range_test_shrink/1.

% strip_occurrence(+Agg, +T, -T2): T with the occurrence Agg (by
% identity) replaced by true.
strip_occurrence(Agg, T, T2) :-
    (   var(T) -> T2 = T
    ;   T == Agg -> T2 = true
    ;   compound(T) -> T =.. [F|As], maplist(strip_occurrence(Agg), As, As2), T2 =.. [F|As2]
    ;   T2 = T
    ).

spec_op(S, Op) :- ( compound(S) -> functor(S, Op, _) ; Op = S ).

item_goal(dom(G), G).
item_goal(nondom(G), G).

binds_count_inside(G, V) :-
    sub_term(T, G), compound(T), compound_name_arity(T, aggregate_all, 3),
    arg(3, T, R), R == V, !.

% dom_items(+Body, +PI, -Items): the goals before the recursive call on its
% path, in order, as dom(G) when G has succeeded whenever the call runs
% and nondom(C) for the condition of an if-then-else whose else-branch
% holds the call. rec_path/5 has checked the shape.
dom_items(B, PI, Items) :-
    conj_list(B, Gs),
    append(Pre, [G|_], Gs), contains_call(G, PI), !,
    maplist(dom_item, Pre, PreItems),
    dom_in(G, PI, Inner),
    append(PreItems, Inner, Items).

% (maplist, not findall: the items keep the clause's variables.)
dom_item(G, dom(G)).

dom_in(G, PI, []) :- functor(G, N, A), N/A == PI, !.
dom_in((C -> T ; E), PI, Items) :- !,
    (   contains_call(T, PI)
    ->  conj_list(C, Cs), maplist(dom_item, Cs, CI),
        dom_items(T, PI, TI), append(CI, TI, Items)
    ;   dom_items(E, PI, EI), Items = [nondom(C)|EI]
    ).
dom_in((C -> T), PI, Items) :- !,
    conj_list(C, Cs), maplist(dom_item, Cs, CI),
    dom_items(T, PI, TI), append(CI, TI, Items).
dom_in(once(G), PI, Items) :- !, dom_items(G, PI, Items).

% cap_label(+PI, +Ctx, +OutPos, +NC, +H-B, +Agg, -N): the classifier's
% slots for the occurrence Agg in clause NC of PI, classified in the call's
% mode. The clause's labels are the head's, the body's in order, then the
% outputs' (ptx_body_shape), so the body is walked against them.
cap_label(PI, Ctx, OutPos, NC, H-B, Agg, N) :-
    PI = _/Ar,
    numlist(1, Ar, All),
    findall(M, ( member(J, All), ( memberchk(J, OutPos) -> M = (-) ; M = (+) ) ), Mode),
    (   catch(callee_report(PI, Mode, Ctx.program, Rep), _, fail),
        memberchk(clause(NC, shapes(_), Labels), Rep.clauses)
    ->  true
    ;   no(count_range_unknown)
    ),
    % The cap holds only under the load checks the classifier relied on.
    (   forall(member(O, Rep.obligations), memberchk(O, Ctx.checked))
    ->  true
    ;   no(count_cap_not_load_checked)
    ),
    H =.. [_|HArgs],
    head_label_count(Mode, HArgs, NH),
    length(HL, NH),
    (   append(HL, BL, Labels), lab_body(B, BL, _, Agg, N0), integer(N0)
    ->  (   count_cap_test_offset(D), integer(D), D =< 0 -> N is N0 + D ; N = N0 )
    ;   no(count_range_unknown)
    ).

% Tests only, per thread: lowers the planner's caps by -D (D =< 0; it can
% only tighten them), so that a test can show the lowering refusing a cap
% below the slots it emits (count_range_mismatch, [dot]).
:- thread_local count_cap_test_offset/1.

% The classifier's head labels: one per input that is a constant or a
% variable already seen among the earlier inputs.
head_label_count(Mode, HArgs, N) :-
    foldl([M, A, Seen0-N0, Seen-N1]>>(
              (   M == (+)
              ->  (   var(A), \+ memberchk_eq(A, Seen0) -> Seen = [A|Seen0], N1 = N0
                  ;   Seen = Seen0, N1 is N0 + 1
                  )
              ;   Seen = Seen0, N1 = N0
              )),
          Mode, HArgs, []-0, _-N).

% lab_body(+Goal, +Labels0, -Labels, +Agg, ?N): Goal's labels are a
% prefix of Labels0; N is bound to the slots of the occurrence Agg.
lab_body(G, L0, L, Agg, N) :- lab_goal(G, L0, L, Agg, N).

lab_goal((A, B), L0, L, Agg, N) :- !, lab_body(A, L0, L1, Agg, N), lab_body(B, L1, L, Agg, N).
lab_goal(true, L0, L, _, _) :- !, L = L0.
lab_goal(once(G), L0, L, Agg, N) :- !, lab_body(G, L0, L, Agg, N).
lab_goal((C -> T ; E), L0, L, Agg, N) :- !,
    L0 = [if_then_else(LC, LT, LE)|L],
    lab_body(C, LC, [], Agg, N), lab_body(T, LT, [], Agg, N), lab_body(E, LE, [], Agg, N).
lab_goal((C -> T), L0, L, Agg, N) :- !,
    L0 = [if_then_else(LC, LT, [fail])|L],
    lab_body(C, LC, [], Agg, N), lab_body(T, LT, [], Agg, N).
lab_goal(\+ G, L0, L, Agg, N) :- !,
    L0 = [negation(LG)|L], lab_body(G, LG, [], Agg, N).
lab_goal(G, L0, L, Agg, N) :-
    compound(G), compound_name_arity(G, aggregate_all, 3), !,
    L0 = [aggregate(_, slots(S), LG)|L],
    (   G == Agg -> N = S ; true ),
    arg(2, G, AG), lab_body(AG, LG, [], Agg, N).
lab_goal(G, L0, L, Agg, N) :-
    compound(G), compound_name_arity(G, findall, 3), !,
    L0 = [findall(_, slots(_), LG)|L],
    arg(2, G, FG), lab_body(FG, LG, [], Agg, N).
lab_goal(_, [_|L], L, _, _).

% mark_counts(+Counts, +H-B, -H-B2): each aggregate addend's occurrence
% (by identity) wrapped as '$agg_range'(Info, Agg), the clause's
% variables shared.
mark_counts(Counts, H-B, H-B2) :- mark_term(Counts, B, B2).

mark_term(Counts, T, T2) :-
    (   var(T) -> T2 = T
    ;   member(A-I, Counts), A == T -> T2 = '$agg_range'(I, T)
    ;   compound(T) -> T =.. [F|As], maplist(mark_term(Counts), As, As2), T2 =.. [F|As2]
    ;   T2 = T
    ).

base_iv(Leaves, Excl, HO, L0-H0, L-H) :-
    (   integer(HO) -> L is min(L0, HO), H is max(H0, HO)
    ;   var(HO), const_var(HO, Leaves, Excl, CL-CH) -> L is min(L0, CL), H is max(H0, CH)
    ;   no(base_output_not_constant)
    ).

% const_var(+X, +Leaves, +Excl, -Lo-Hi): every goal of Leaves (not in
% Excl) that mentions X binds it to an integer constant; Lo..Hi is the
% hull of 0 and those constants.
const_var(X, Leaves, Excl, Lo-Hi) :-
    exclude(in_eq(Excl), Leaves, Ls1),
    include(occurs_var(X), Ls1, Gs),
    maplist(const_binding(X), Gs, Cs),
    min_list([0|Cs], Lo), max_list([0|Cs], Hi).

const_binding(X, G, C) :-
    (   G = (Y = C0) -> true
    ;   G = (C0 = Y) -> true
    ;   G = (Y is C0) -> true
    ),
    Y == X, integer(C0), !,
    C = C0.

occurs_var(X, T) :- sub_term(S, T), S == X, !.

memberchk_eq(X, L) :- member(Y, L), Y == X, !.

% args_at(+Positions, +Args, -Terms): the arguments at Positions (the
% terms themselves, not copies as findall/3 would make).
args_at([], _, []).
args_at([P|Ps], Args, [T|Ts]) :- nth1(P, Args, T), args_at(Ps, Args, Ts).

% Carried values are Var-Slot pairs: the output position of the recursive
% call the value comes from. Each head output must come from its own slot
% ([dot] on c530cb9: a pass combines outputs position by position).
carried_term(C0, _-T) :- var(T), slot_of(T, C0, _).

slot_of(V, Pairs, S) :- member(X-S0, Pairs), X == V, !, S = S0.

output_slot(Carried, HO, J) :-
    (   var(HO), slot_of(HO, Carried, S)
    ->  ( S == J -> true ; no(output_from_another_slot) )
    ;   no(output_not_accumulated)
    ).

declare_value(Lo, Hi, W, St0, St) :- declare(W, Lo, Hi, St0, St).

in_list(L, X) :- memberchk(X, L).
in_eq(L, X) :- memberchk_eq(X, L).

scaled_acc(RG-W, T0-St0, T-St) :- scaled(RG, W, T1, St0, St), append(T0, T1, T).

% additive(+Goals, +Carried0, -Carried, +Terms0, -Terms): Terms the
% addend terms Sign-Term (Term an integer or a variable), reversed.
additive([], C, C, V, V).
additive([G|Gs], C0, C, V0, V) :-
    (   G = (X is Ex), var(X)
    ->  add_terms(Ex, 1, Ts, G),
        partition(carried_term(C0), Ts, CTs, Others),
        (   CTs = [1-CV] -> slot_of(CV, C0, Slot) ; no(not_additive_after_call) ),
        reverse(Others, ROthers),
        append(ROthers, V0, V1),
        additive(Gs, [X-Slot|C0], C, V1, V)
    ;   ( G = (X = Y) ; G = (Y = X) ), var(X), var(Y), slot_of(Y, C0, Slot)
    ->  additive(Gs, [X-Slot|C0], C, V0, V)
    ;   term_text(G, T), no(after_call(T))
    ).

add_terms(T, S, [S-T], _) :- var(T), !.
add_terms(A + B, S, Ts, G) :- !, add_terms(A, S, T1, G), add_terms(B, S, T2, G), append(T1, T2, Ts).
add_terms(A - B, S, Ts, G) :- !, NS is -S, add_terms(A, S, T1, G), add_terms(B, NS, T2, G), append(T1, T2, Ts).
add_terms(T, S, [S-T], _) :- integer(T), !.
add_terms(_, _, _, G) :- term_text(G, T), no(not_additive_after_call(T)).

% rec_path(+Body, +PI, -Call, -Before, -After): the recursive call, the
% goals that run before it on its path (an if-then-else's condition
% included), and the goals after it, in order, through conjunctions,
% if-then-else branches and once.
rec_path(B, PI, Call, Before, After) :-
    conj_list(B, Gs),
    append(Pre, [G|Post], Gs), contains_call(G, PI), !,
    (   member(P, Post), contains_call(P, PI) -> no(two_recursive_calls) ; true ),
    rec_in_goal(G, PI, Call, InBefore, Inner),
    append(Pre, InBefore, Before),
    append(Inner, Post, After).

rec_in_goal(G, PI, G, [], []) :- functor(G, N, A), N/A == PI, !.
rec_in_goal((C -> T ; E), PI, Call, [C|Before], After) :- !,
    (   contains_call(C, PI) -> no(recursive_call_in_condition) ; true ),
    (   contains_call(T, PI), contains_call(E, PI) -> no(two_recursive_calls) ; true ),
    (   contains_call(T, PI) -> rec_path(T, PI, Call, Before, After)
    ;   rec_path(E, PI, Call, Before, After)
    ).
rec_in_goal((C -> T), PI, Call, [C|Before], After) :- !,
    (   contains_call(C, PI) -> no(recursive_call_in_condition) ; true ),
    rec_path(T, PI, Call, Before, After).
rec_in_goal(once(G), PI, Call, Before, After) :-
    \+ ptx_member_search(G), !, rec_path(G, PI, Call, Before, After).
rec_in_goal(G, _, _, _, _) :- functor(G, F, A), no(recursive_call_under(F/A)).

% Each `is` or `=` goal after the call binds a variable that is still
% fresh there (other goals are left to additive/7, which refuses them).
fresh_destinations([], _).
fresh_destinations([G|Gs], Bound) :-
    (   G = (X is _)
    ->  Dest = X
    ;   G = (A = B)
    ->  (   var(A), \+ memberchk_eq(A, Bound) -> Dest = A
        ;   var(B), \+ memberchk_eq(B, Bound) -> Dest = B
        ;   Dest = taken
        )
    ;   Dest = none
    ),
    (   Dest == none
    ->  fresh_destinations(Gs, Bound)
    ;   var(Dest), \+ memberchk_eq(Dest, Bound)
    ->  fresh_destinations(Gs, [Dest|Bound])
    ;   no(destination_not_fresh)
    ).

contains_call(G, PI) :-
    sub_term(T, G), callable(T), functor(T, N, A), N/A == PI, !.

% leaves(+Body, -Goals): the goals of a body, through control constructs.
leaves(G, [G]) :- var(G), !.
leaves((A, B), L) :- !, leaves(A, LA), leaves(B, LB), append(LA, LB, L).
leaves((A ; B), L) :- !, leaves(A, LA), leaves(B, LB), append(LA, LB, L).
leaves((A -> B), L) :- !, leaves(A, LA), leaves(B, LB), append(LA, LB, L).
leaves(\+ A, L) :- !, leaves(A, L).
leaves(once(A), L) :- !, leaves(A, L).
% An aggregate's or a findall's goal is searched too (§10.5): a bounded
% recursion there is nested inside the site, and a constant binding
% there binds only inside the enumeration, so the aggregate is kept as a
% goal of its own as well (const_var/4 then sees a non-constant use).
leaves(aggregate_all(S, G, R), [aggregate_all(S, G, R)|L]) :- !, leaves(G, L).
leaves(findall(T, G, R), [findall(T, G, R)|L]) :- !, leaves(G, L).
% A fold's step is a call too (§10.9): the author's clauses of it, which call
% what the rewritten ones call.
leaves(foldl(S, L, A, B), [foldl(S, L, A, B), G]) :-
    ptx_fold_step(S, scalar, scalar, _, G, _), !.
leaves(G, [G]).

% No other bounded recursion among PI's callees, transitively.
nested_check(Ctx, PI) :- nested_check_(Ctx, PI, [PI], [PI], _).

nested_check_(_, _, [], Seen, Seen).
nested_check_(Ctx, Root, [P|Ps], Seen0, Seen) :-
    pred_clauses(Ctx, P, Cls),
    findall(Q, ( member(_-B, Cls), leaves(B, Ls), member(G, Ls), callable(G),
                 functor(G, N, A), Q = N/A, Q \== Root,
                 \+ memberchk(Q-_, Ctx.tables),
                 pred_clauses(Ctx, Q, QC), QC \== [] ), Qs0),
    sort(Qs0, Qs),
    (   member(Q, Qs), bounded(Ctx, Q) -> term_text(Q, T), no(nested_recursion(T)) ; true ),
    exclude(in_list(Seen0), Qs, New),
    append(Seen0, New, Seen1),
    append(Ps, New, Ps1),
    nested_check_(Ctx, Root, Ps1, Seen1, Seen).

arith_compare(G, Op, X, Y) :-
    compound(G), G =.. [F, X, Y],
    arith_rel(F, Op).

arith_rel(<, lt).
arith_rel(=<, le).
arith_rel(>, gt).
arith_rel(>=, ge).
arith_rel(=:=, eq).
arith_rel(=\=, neq).

% test(+Op, +A, +B, +R, -Ok, -Fails)
test(Op, A, B, R, Ok, [F], St0, St) :-
    b_cmp(Op, A, B, C, St0, S1),
    b_and(R, C, Ok, S1, S2),
    b_minus(R, Ok, F, S2, St).

% b_minus(+R, +Ok, -F): R and not Ok, for Ok a wire that implies R.
b_minus(R, Ok, F, St0, St) :- sum([R-1, Ok-(-1)], 0, F, bool, St0, St).

both_wires(Env, X, Y, WX, WY) :-
    (   term_wire(Env, X, WX), term_wire(Env, Y, WY) -> true
    ;   refuse(insufficiently_instantiated(X, Y))
    ).

% A list (note §10.12) is handed on as it is: the callee's variable stands
% for the caller's slots, and no op is emitted. So is one written in the call
% (§10.14).
head_match(H, A, R, Env0, Env, Ok, Fs, St, St) :-
    (   var(A) -> env_get(Env0, A, L, P), L = list(_, _, _, _)
    ;   ptx_written_list(A, _), written_list(A, Env0, L), P = none
    ), !,
    (   var(H), \+ env_bound(Env0, H) -> true ; refuse(findall_list_used(argument)) ),
    env_put(Env0, H, L, P, Env), Ok = R, Fs = [].
head_match(H, A, R, Env0, Env, Ok, Fs, St0, St) :-
    term_wire(Env0, A, WA),
    (   var(A) -> env_get(Env0, A, _, PA) ; PA = none ),
    (   var(H), \+ env_bound(Env0, H)
    ->  env_put(Env0, H, WA, PA, Env), Ok = R, Fs = [], St = St0
    ;   term_wire(Env0, H, WH),
        Env = Env0,
        test(eq, WH, WA, R, Ok, Fs, St0, St)
    ).

unify(X, Y, R, Env0, Env, Ok, Fs, St0, St) :-
    (   var(X), \+ env_bound(Env0, X), bound_term(Env0, Y)
    ->  term_wire(Env0, Y, W),
        (   var(Y) -> env_get(Env0, Y, _, P) ; P = none ),
        env_put(Env0, X, W, P, Env), Ok = R, Fs = [], St = St0
    ;   var(Y), \+ env_bound(Env0, Y), bound_term(Env0, X)
    ->  unify(Y, X, R, Env0, Env, Ok, Fs, St0, St)
    ;   bound_term(Env0, X), bound_term(Env0, Y)
    ->  Env = Env0,
        both_wires(Env0, X, Y, WX, WY),
        test(eq, WX, WY, R, Ok, Fs, St0, St)
    ;   refuse(insufficiently_instantiated(X, Y))
    ).

% ite(+C, +T, +E, ...): the condition's own status ([dot], note S3).
ite(C, T, E, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    goal(once(C), R, Ctx, Stack, Env0, EnvC, COk, CF, CB, St0, St1),
    bool_sum(CF, RE, St1, St2),
    goal(T, COk, Ctx, Stack, EnvC, EnvT, TOk, TF, TB, St2, St3),
    goal(E, RE, Ctx, Stack, Env0, EnvE, EOk, EF, EB, St3, St4),
    bool_sum([TOk, EOk], Ok, St4, St5),
    append(TF, EF, Fs),
    append([CB, TB, EB], Bs),
    merge_envs(Env0, TOk-EnvT, EOk-EnvE, Env, St5, St).

% Variables bound after the if-then-else: those bound in both branches,
% or all of one branch's when the other never succeeds.
merge_envs(Env0, TOk-EnvT, EOk-EnvE, Env, St0, St) :-
    (   EOk == 0, TOk == 0                    % neither is ever reached: after a written
    ->  new_vars(EnvT, EnvE, Vs),             % list over its width, say (§10.14)
        include(binds_one_of(Vs), EnvE, More),
        append(More, EnvT, Env), St = St0
    ;   EOk == 0 -> Env = EnvT, St = St0
    ;   TOk == 0 -> Env = EnvE, St = St0
    ;   new_vars(Env0, EnvT, NT),
        include(env_bound(EnvE), NT, Both),
        foldl(merge_var(TOk-EnvT, EOk-EnvE), Both, Env0-St0, Env-St)
    ).

binds_one_of(Vs, V-_) :- memberchk_eq(V, Vs).

new_vars(Env0, Env, Vs) :-
    pairs_keys(Env, Ks),
    include(unbound_var(Env0), Ks, Vs0),
    unique_vars(Vs0, Vs).

merge_var(TOk-EnvT, EOk-EnvE, V, Env0-St0, Env-St) :-
    env_get(EnvT, V, WT, PT),
    env_get(EnvE, V, WE, PE),
    (   WT == WE
    ->  W = WT, St = St0
    ;   ( WT = list(_, _, _, _) ; WE = list(_, _, _, _) )
    ->  OWs = [TOk-WT, EOk-WE],
        merge_answers(OWs, W1, St0, S1),
        (   W1 = list(C, Es, Shape, merged)     % a list output: read after this too
        ->  merge_slots(OWs, Slots, S1, St), W = list(C, Es, Shape, Slots)
        ;   W = W1, St = S1
        )
    ;   mask(TOk, WT, MT, St0, S1),
        mask(EOk, WE, ME, S1, S2),
        sum([MT-1, ME-1], 0, W, value, S2, St)
    ),
    pos_merge(PT, PE, P),
    env_put(Env0, V, W, P, Env).

% pos_merge(+P1, +P2, -P): the ID status of a value that is one of two.
% An integer position means "a head input that may be an unknown ID";
% `valid` means "always an ID in 1..N when live"; none means neither.
pos_merge(P, P, P) :- !.
pos_merge(valid, P, P) :- integer(P), !.
pos_merge(P, valid, P) :- integer(P), !.
pos_merge(_, _, none).

% ---------------------------------------------------------------------------
% Arithmetic (S2). Every variable read goes through mask(R, _).

expr(V, R, Env, W, St0, St) :- var(V), !,
    (   env_bound(Env, V) -> term_wire(Env, V, W0) ; refuse(unbound_in_arithmetic(V)) ),
    mask(R, W0, W, St0, St).
expr(N, _, _, N, St, St) :- integer(N), !, exact_const(N).
expr(N, _, _, _, _, _) :- number(N), !, refuse(not_exact(N)).
expr(A + B, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    sum([WA-1, WB-1], 0, W0, value, S2, S3),
    exact_fold(R, W0, W, S3, St).
expr(A - B, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    sum([WA-1, WB-(-1)], 0, W0, value, S2, S3),
    exact_fold(R, W0, W, S3, St).
expr(-A, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1),
    sum([WA-(-1)], 0, W, value, S1, St).
expr(+A, R, Env, W, St0, St) :- !,
    expr(A, R, Env, W, St0, St).
expr(A * B, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    (   integer(WA), integer(WB)
    ->  W0 is WA * WB, exact_fold(R, W0, W, S2, St)
    ;   product(WA, WB, W, S2, St)
    ).

% exact_fold(+R, +W0, -W): a node whose inputs are all constants folds to
% a constant, which the exact-mode check would never see. Outside ±2^24
% it becomes an op that fails its check exactly when the goal runs (R),
% so the row is check_failed exactly when SWI's is ([dot] on #4543:
% 9000000 + 8000000 - 8000000 must not pass). Unconditional (R = 1): an
% affine with the constant as its bias, which fails its static check.
% Under a wire R: R · 2^24 + R · sign(W0), whose running sum leaves the
% exact range when R is 1 and is 0 otherwise (an op's weights must be
% exact, so the constant itself can't be a weight). Its value is only
% read on rows that are check_failed.
exact_fold(R, W0, W, St0, St) :-
    fp32_exact_max(M),
    (   integer(W0), abs(W0) > M
    ->  (   R == 1
        ->  op_wire(value, _{op:affine, bias:W0, terms:[]}, W, St0, St)
        ;   R == 0
        ->  W = 0, St = St0
        ;   Sg is sign(W0),
            Big is Sg * M,
            op_wire(value, _{op:affine, bias:0,
                             terms:[_{w:Big, x:R}, _{w:Sg, x:R}]}, W, St0, St)
        )
    ;   W = W0, St = St0
    ).
expr(max(A, B), R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    b_cmp(ge, WA, WB, C, S2, S3),
    select(C, WA, WB, W, S3, St).
expr(min(A, B), R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    b_cmp(le, WA, WB, C, S2, S3),
    select(C, WA, WB, W, S3, St).
expr(abs(A), R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1),
    sum([WA-(-1)], 0, NA, value, S1, S2),
    b_cmp(ge, WA, 0, C, S2, S3),
    select(C, WA, NA, W, S3, St).
expr(sign(A), R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1),
    b_cmp(gt, WA, 0, P, S1, S2),
    b_cmp(lt, WA, 0, N, S2, S3),
    sum([P-1, N-(-1)], 0, W, value, S3, St).
expr(E, _, _, _, _, _) :-
    (   compound(E) -> functor(E, F, A), Op = F/A ; Op = E ),
    refuse(no_primitive(Op)).

% ---------------------------------------------------------------------------
% Aggregates (S5, slice 4): aggregate_all(Spec, G, R) over an enumeration
% bounded per row.
%
% G is compiled as an enumeration, in continuation-passing style: every
% proof of G, in SWI's depth-first order, reaches the continuation with
% its own existence wire (1 when this proof exists for the row) and its
% own bindings. Inside G every proof counts, as in SWI (the classifier's
% rule, [dot] on #4515): a rule call tries every clause, a table call
% with more than one fact per key reads one slot per fact, in fact order,
% and a bounded recursion enumerates its levels. The collector at the end
% adds one slot (existence wire, value of the template) per proof.
%
% Padding is masked on both sides ([dot], note S5): a slot that does not
% exist has existence 0, and everything after it in its proof runs under
% that wire, so a missing ancestor can neither count nor match another
% missing one.
%
% Errors (an unknown ID at a key, a recursion past its bound) end the
% whole aggregate, as an exception ends SWI's aggregate_all/3. The wire
% Alive ("no error yet") is threaded through the enumeration in SWI's
% order: every step runs under its proof's wire and Alive, and Alive
% loses the step's errors. So the errors are exclusive, the first one in
% SWI's order wins, and nothing after it runs (or can raise a check).
%
% Control inside G: an if-then-else's condition, \+, once/1 and nested
% aggregates are deterministic (goal/11, first answer); the branches of an
% if-then-else are enumerated. Results: count and sum(E) always succeed
% (the sum is a chain of additions, one op each, so the exact-mode checks
% see SWI's running sums); max(E) and min(E) fail when there is no proof.

aggregate(Spec, G, Res, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    aggregate_(none, Spec, G, Res, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).

aggregate_(Cap, Spec, G, Res, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    agg_spec(Spec, Op, E),
    % SWI seeds max/min's state with the template: a template already
    % bound on entry is the answer when there is no proof ([dot] on
    % 83712ff: aggregate_all(min(X), X < 0, R) gives R = X).
    (   memberchk(Op, [max, min]), env_bound(Env0, E)
    ->  refuse(aggregate_template_bound(Spec))
    ;   true
    ),
    % Inside a resumed looped site (§8) the aggregate runs at its level like
    % any other deterministic goal: site_plan/7 has kept the recursion
    % itself out of every aggregate (recursive_call_under(aggregate_all/3))
    % and every other bounded recursion out of the site (nested_recursion),
    % so no suspension or level count happens inside the enumeration
    % (§10.5).
    Saved = St0.agg,
    S1 = St0.put(agg, agg(R, [], [])),
    enum(G, R, Ctx.put(first, false), ['$agg'|Stack], Env0, k_collect(Op, E), S1, S2),
    S2.agg = agg(Alive, Slots0, Errs0),
    % The slots emitted, before the reduction, against the planner's range.
    agg_range_check(Cap, Op, Slots0, S2),
    reverse(Slots0, Slots),
    reverse(Errs0, Bs),
    S3 = S2.put(agg, Saved),
    agg_reduce(Op, Slots, Total, Has, S3, S4),
    b_and(Alive, Has, Ok0, S4, S5),
    b_minus(Alive, Ok0, F0, S5, S6),
    % The result unifies, as SWI's does ([dot] on #4543): a variable, or
    % an integer; aggregate_all(count, G, 1+0) is not evaluated.
    (   var(Res), \+ env_bound(Env0, Res)
    ->  env_put(Env0, Res, Total, none, Env), Ok = Ok0, Fs = [F0], St = S6
    ;   Env = Env0,
        term_wire(Env0, Res, WR),
        test(eq, Total, WR, Ok0, Ok, F1, S6, St),
        append([F0], F1, Fs)
    ).

% agg_range_check(+Info, +Op, +Slots, +St): none, or the planner's
% agg(Op, N, TLo-THi, _) (agg_addend/5). Count and sum: at most N slots
% (count_range_mismatch). Sum, max and min: each slot's value, by the
% interval of its wire over the ops emitted (op_interval/4), within
% TLo..THi (agg_range_mismatch). The slot of no proof is 0, in range.
agg_range_check(none, _, _, _) :- !.
agg_range_check(agg(POp, N, TLo-THi, _), Op, Slots, St) :-
    (   POp == Op -> true ; refuse(agg_range_mismatch(planned(POp), lowered(Op))) ),
    length(Slots, NSlots),
    (   ( N == none ; NSlots =< N ) -> true
    ;   refuse(count_range_mismatch(cap(N), slots(NSlots)))
    ),
    (   Op == count
    ->  true
    ;   ops_by_out(St, ByOut),
        forall(member(s(_, V), Slots),
               (   op_interval(V, ByOut, St, Lo-Hi),
                   (   Lo >= TLo, Hi =< THi -> true
                   ;   refuse(agg_range_mismatch(Op, range(TLo, THi), slot(Lo, Hi)))
                   )
               ))
    ).

ops_by_out(St, A) :-
    findall(O-Op, ( member(Op, St.ops), get_dict(out, Op, O) ), Ps),
    list_to_assoc_first(Ps, A).

list_to_assoc_first(Ps, A) :-
    empty_assoc(A0),
    foldl([K-V, X0, X]>>( get_assoc(K, X0, _) -> X = X0 ; put_assoc(K, X0, V, X) ), Ps, A0, A).

% op_interval(+W, +ByOut, +St, -Lo-Hi): a sound interval of wire W from
% the op that computes it: an integer; index_read, the table's range
% (add_table/4); reglu(G, X) = relu(G) · X; affine, the weighted sum;
% boolean, 0..1; any other wire, the whole exact grid.
op_interval(W, _, _, W-W) :- integer(W), !.
op_interval(W, ByOut, St, Lo-Hi) :-
    (   get_assoc(W, ByOut, Op)
    ->  op_interval_(Op.op, Op, ByOut, St, Lo-Hi)
    ;   declared_interval(W, St, Lo-Hi)
    ).

op_interval_(index_read, Op, _, St, Lo-Hi) :- !,
    get_dict(table, Op, T),
    (   memberchk(t(T, _, Lo, Hi), St.tables) -> true ; full_grid(Lo-Hi) ).
op_interval_(reglu, Op, ByOut, St, Lo-Hi) :- !,
    op_interval(Op.gate, ByOut, St, GL0-GH0),
    op_interval(Op.val, ByOut, St, VL-VH),
    GL is max(0, GL0), GH is max(0, GH0),
    findall(P, ( member(G, [GL, GH]), member(V, [VL, VH]), P is G * V ), Ps),
    min_list(Ps, Lo), max_list(Ps, Hi).
op_interval_(affine, Op, ByOut, St, Lo-Hi) :- !,
    get_dict(bias, Op, B), get_dict(terms, Op, Ts),
    foldl(affine_term_interval(ByOut, St), Ts, B-B, Lo-Hi).
op_interval_(boolean, _, _, _, 0-1) :- !.     % a boolean expression: 0 or 1
op_interval_(_, _, _, _, I) :- full_grid(I).

affine_term_interval(ByOut, St, T, L0-H0, L-H) :-
    get_dict(x, T, X), get_dict(w, T, W),
    op_interval(X, ByOut, St, XL-XH),
    (   W >= 0 -> L is L0 + W * XL, H is H0 + W * XH
    ;   L is L0 + W * XH, H is H0 + W * XL
    ).

% Any other wire, an input or another op's result, gets the whole exact
% grid, whatever range it is declared with ([dot]: a narrow declared
% range is not assumed unless an op above establishes it).
declared_interval(_, _, I) :- full_grid(I).

full_grid(Lo-Hi) :- fp32_exact_max(M), Lo is -M, Hi = M.

agg_spec(count, count, none) :- !.
agg_spec(sum(E), sum, E) :- !.
agg_spec(max(E), max, E) :- !, agg_template(max(E)).
agg_spec(min(E), min, E) :- !, agg_template(min(E)).

% SWI's max/min keep the template itself as the state before the first
% proof, so with no proof aggregate_all(min(W - 1), G, M) gives M = W - 1
% unevaluated instead of failing. Only a variable template, unbound when
% the aggregate starts (checked in aggregate/13), fails as documented:
% other templates are refused ([dot] on #4543: match SWI).
agg_template(S) :-
    arg(1, S, E),
    (   var(E) -> true ; refuse(aggregate_template_not_a_variable(S)) ).
agg_spec(S, _, _) :- refuse(no_primitive(aggregate_all(S))).

% findall(T, G, L) with a declared maximum length (note §10.4). G is
% enumerated as an aggregate's goal is (one slot per proof, in SWI's
% order, errors ending it); the template is a variable or an integer, as
% the classifier checked, and is not evaluated. L is the list: its length
% (the number of proofs) and M padded elements, element j the value of
% the j-th proof (0 past the length). A slot's position is the number of
% proofs before it; list_pack/2 says how it reaches its column. More than M
% proofs, with no error first, make the row incomplete: M is a bound like
% max_depth, and SWI's longer list is not computed. Such a list is only in
% the clauses of the predicate being lowered, where L is a head output
% declared with `:- ptx_list_output(PI, Pos, max_length(M))`.
%
% A list whose variable is not in the clause's head stays in the clause
% (§10.8): it has no columns, no maximum and no declaration, and may be in
% a callee or inside an enumeration. The environment holds
% list(Length, Elements, Shape, Slots) for both: Length a wire (or slots,
% for a local list, whose length is computed where it is read), Elements the
% columns' source (none for a local list), Shape scalar or the template's
% Functor/Arity (§10.9) and Slots the answers in order, which read_list/8
% and fold_list/15 go over.
findall_list(T, G, L, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    (   var(L), \+ env_bound(Env0, L) -> true ; refuse(findall_list_not_fresh) ),
    (   ptx_term_shape(T, Shape, Fields) -> true ; refuse(findall_template(T)) ),
    forall(member(X, Fields),
           ( var(X) -> true ; integer(X) -> exact_const(X) ; refuse(findall_template(T)) )),
    (   list_output_of(L, Ctx, Stack, findall/3, Pos, M)
    ->  findall_out(Pos, M, Shape, Fields, G, L, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St)
    ;   findall_slots(local, Fields, G, R, Ctx, Stack, Env0, Alive, Slots, Bs, St0, St),
        Ok = Alive, Fs = [],
        env_put(Env0, L, list(slots, none, Shape, Slots), none, Env)
    ).

% list_output_of(+L, +Ctx, +Stack, +Builder, -Pos, -M): L is a list output of
% the row, at head position Pos of its own clause and with M columns.
list_output_of(L, Ctx, [PI-0], Builder, Pos, M) :-
    get_dict(head, Ctx, H), arg(Pos, H, X), X == L, !,
    (   member((:- ptx_list_output(PI, Pos, max_length(M))), Ctx.program)
    ->  true
    ;   refuse(variable_length_output(Builder))
    ).

% returned_list(+Ctx, +Stack, +V, ...): V is an output of a helper that the
% clause has just called, or has just been bound to a written list.
% When it is a list and V a list output of the row, the list is stored now,
% from its slots, and one over its maximum makes the row incomplete before any
% goal after it (note §10.12), as a findall/3 in the clause itself would.
% An item of a written list (§10.14) exists on every row, also on one that
% doesn't get here or where the helper failed after it, so it is stored under
% the wire of that success ([dot] on #4668). (Without stores the columns are
% masked where they are merged and put out.)
returned_list(Ctx, Stack, V, r(Env0, Ok0, Bs0)-St0, r(Env, Ok, Bs)-St) :-
    env_get(Env0, V, W, _),
    (   W = list(slots, none, Shape, Slots0),
        list_output_of(V, Ctx, Stack, call, Pos, M)
    ->  list_out_pack(Pos, M, Ctx, Pack, _),
        (   Pack == store
        ->  format(atom(Name), 'out_~d', [Pos]),
            foldl(store_returned(Name, Ok0), Slots0, Slots, 0-St0, Count-S1),
            Elems = stored(Pos, M)
        ;   foldl(mask_returned, Slots0, Slots, St0, S0),
            shape_size(Shape, NF),
            list_slots(Slots, M, NF, Count, Elems, S0, S1)
        ),
        list_width(Slots, M, Count, Ok0, Ok, Bs0, Bs, S1, St),
        env_put(Env0, V, list(Count, Elems, Shape, Slots), none, Env)
    ;   Env = Env0, Ok = Ok0, Bs = Bs0, St = St0
    ).

store_returned(Name, Ok, e(O0, Vs, Ps, _), e(O, Vs, Ps, Next), P0-St0, Next-St) :-
    ( O0 == 1 -> O = Ok ; O = O0 ),
    store_at(Name, O, Vs, P0, Next, St0, St).

mask_returned(e(O, Vs0, Ps, _), e(O, Vs, Ps, none), St0, St) :- foldl(mask(O), Vs0, Vs, St0, St).

% findall_slots(+Op, +Fields, ...): the enumeration of G. Slots are the
% answers, e(Exists, Values, IdStatuses, Next), in SWI's order, with a value
% and a status for each of the template's Fields; Alive says that no error
% ended it.
findall_slots(Op, Fields, G, R, Ctx, Stack, Env0, Alive, Slots, Bs, St0, St) :-
    list_reads(Ctx.options, Reads),
    Saved = St0.agg,
    S1 = St0.put(agg, agg(R, [], [])),
    enum(G, R, Ctx.put(_{slot_reads:Reads, first:false}), ['$agg'|Stack], Env0, k_collect(Op, Fields), S1, S2),
    S2.agg = agg(Alive, Slots0, Errs0),
    length(Slots0, NS),
    list_positions_exact(NS),
    reverse(Slots0, Slots),
    reverse(Errs0, Bs),
    St = S2.put(agg, Saved).

% list_positions_exact(+NS): every number the lowering derives from a list's
% slots is a count of some of them, so 0..NS: the answers before a slot
% (nth0's positions, list_store's), those up to it (nth1's) and the length.
% They are exact f32 integers, and comparing one with an index is exact,
% when NS =< 2^24; past it the list is refused, never rounded ([dot] on
% #4612). (The kernel checks each running sum as well.)
list_positions_exact(NS) :-
    fp32_exact_max(M),
    ( NS =< M -> true ; refuse(list_positions_past_exact_range(NS)) ).

findall_out(Pos, M, Shape, Fields, G, L, R, Ctx, Stack, Env0, Env, Ok, [], Bs, St0, St) :-
    list_out_pack(Pos, M, Ctx, Pack, Op),
    findall_slots(Op, Fields, G, R, Ctx, Stack, Env0, Alive, Slots, Bs0, St0, S3),
    (   Pack == store
    ->  ( last(Slots, e(_, _, _, Count)) -> true ; Count = 0 ),
        Elems = stored(Pos, M), S4 = S3
    ;   shape_size(Shape, NF),
        list_slots(Slots, M, NF, Count, Elems, S3, S4)
    ),
    list_width(Slots, M, Count, Alive, Ok, Bs0, Bs, S4, St),
    env_put(Env0, L, list(Count, Elems, Shape, Slots), none, Env).

list_out_pack(Pos, M, Ctx, Pack, Op) :-
    list_pack(Ctx.options, Pack0),
    ( M =:= 0 -> Pack = select ; Pack = Pack0 ),      % no element columns
    (   Pack == store
    ->  format(atom(Name), 'out_~d', [Pos]), Op = store(Name)
    ;   Op = findall
    ).

% list_width: more answers than the list's M columns, where its builder has
% succeeded (Ok0), make the row incomplete.
list_width(Slots, M, Count, Ok0, Ok, Bs0, Bs, St0, St) :-
    length(Slots, NS),
    (   NS =< M
    ->  Over = 0, S2 = St0
    ;   b_cmp(gt, Count, M, Gt, St0, S1),
        b_and(Ok0, Gt, Over, S1, S2)
    ),
    b_minus(Ok0, Over, Ok, S2, St),
    (   Over == 0 -> Bs = Bs0 ; append(Bs0, [inc-Over], Bs) ).

% ---------------------------------------------------------------------------
% Reading a list (note §10.8): length(L, N), nth0(I, L, E), nth1(I, L, E)
% with L bound by a findall/3 earlier in the clause.
%
% A read is a fold over the answers' slots, in this circuit. It never
% loads the columns that list_store writes: the slots hold the same
% values, need no order between a store and a load, and are there for a
% list with no columns too. A list output over its maximum has made the row
% incomplete before any goal after it runs, so a read only ever sees the
% whole list; a local list has no maximum.
%
% length: the number of slots that exist, as aggregate_all(count, G, N)
% computes it, so a list that only its length is read from costs what the
% count costs. SWI's length/2 raises on a negative length: check_failed.
% nth0, nth1: slot j answers when it exists and its position (from 0 or
% from 1) is the index; at most one does. No slot does when the index is
% negative (or 0 for nth1) or past the end, and the goal fails, as SWI's
% do. The index is only compared, never computed with, so an index at the
% edge of the exact range can't fail a check that SWI has not.

list_goal(G, Ctx) :-
    compound(G), functor(G, N, A),
    memberchk(N/A, [length/2, nth0/3, nth1/3, foldl/4, member/2, memberchk/2]),
    \+ memberchk(N/A, Ctx.named),
    \+ memberchk(N/A-_, Ctx.tables),
    pred_clauses(Ctx, N/A, []).

read_list(length(L, N), R, Env0, Env, Ok, Fs, St0, St) :-
    list_slots_of(L, length/2, Env0, Count0, _, Slots),
    (   Count0 == slots
    ->  findall(O-1, member(e(O, _, _, _), Slots), Ts),
        sum(Ts, 0, Count, value, St0, S1)
    ;   Count = Count0, S1 = St0
    ),
    (   var(N), \+ env_bound(Env0, N)
    ->  env_put(Env0, N, Count, none, Env), Ok = R, Fs = [], St = S1
    ;   Env = Env0,
        term_wire(Env0, N, WN),
        negative_length(WN, R, S1, S2),
        test(eq, Count, WN, R, Ok, Fs, S2, St)
    ).
read_list(nth0(I, L, E), R, Env0, Env, Ok, Fs, St0, St) :-
    list_slots_of(L, nth0/3, Env0, _, Shape, Slots),
    read_nth(0, I, Shape, Slots, E, R, Env0, Env, Ok, Fs, St0, St).
read_list(nth1(I, L, E), R, Env0, Env, Ok, Fs, St0, St) :-
    list_slots_of(L, nth1/3, Env0, _, Shape, Slots),
    read_nth(1, I, Shape, Slots, E, R, Env0, Env, Ok, Fs, St0, St).

list_slots_of(L, PI, Env, Count, Shape, Slots) :-
    (   var(L), env_get(Env, L, list(Count, _, Shape, Slots), _), is_list(Slots)
    ->  true
    ;   ptx_written_list(L, _)
    ->  written_list(L, Env, list(Count, _, Shape, Slots))
    ;   refuse(list_not_built_here(PI))
    ).

% written_list(+L, +Env, -List): a list written in the program (note §10.14)
% as the list value of its items: a slot for each, there on every row, with the
% wires and the ID statuses of its fields. No op is emitted. What reads the
% list runs under its own wire, as the slots of a helper with one clause are
% read. An integer is no ID by its value alone ([dot]): used as a key where the
% item is told from the others, it is checked as a constant there.
written_list(L, Env, list(slots, none, Shape, Slots)) :-
    ptx_written_list(L, W),
    (   W = items(Shape, Items) -> true ; W = no(Why), refuse(Why) ),
    length(Items, NS),
    list_positions_exact(NS),
    maplist(written_slot(Env), Items, Slots).

written_slot(Env, Fields, e(1, Vs, Ps, none)) :-
    maplist(written_field(Env), Fields, Vs, Ps).

written_field(Env, X, W, P) :-
    (   var(X) -> ( env_get(Env, X, W0, P) -> true ; refuse(list_item_unbound) ),
        ( W0 = list(_, _, _, _) -> refuse(list_item) ; W = W0 )
    ;   exact_const(X), W = X, P = none
    ).

% negative_length(+N, +R): the row is check_failed where the goal runs
% with N < 0: SWI's domain error, not a failure. A row circuit has one way
% to raise, an op whose value leaves the exact range (exact_fold/5), so
% this one's value is the sentinel -2^24 - 1. It is what the row's failed
% check reports; it is not N ([dot] on #4612). R is 0 after an earlier
% failure or error, and then the op's value is 0 and raises nothing.
negative_length(N, R, St0, St) :-
    b_cmp(lt, N, 0, Neg, St0, S1),
    b_and(R, Neg, Bad, S1, S2),
    fp32_exact_max(M),
    Past is -M - 1,
    (   Bad == 0 -> St = S2 ; exact_fold(Bad, Past, _, S2, St) ).

% The element is read field by field (one field for an integer element). A
% field of the pattern E that is not bound yet takes the field's value; any
% other is unified with it, a variable that an earlier field of E bound
% included, and the read fails when one differs.
read_nth(Base, I, Shape, Slots, E, R, Env0, Env, Ok, Fs, St0, St) :-
    (   bound_term(Env0, I) -> true ; refuse(list_index_unbound) ),
    (   ptx_item_fields(E, Shape, Pats) -> true ; refuse(list_element_shape(Shape)) ),
    term_wire(Env0, I, WI),
    foldl(nth_slot(Base, WI), Slots, nth(0, [])-St0, nth(_, Hits)-S1),
    findall(H-1, member(h(H, _, _), Hits), HTs),
    sum(HTs, 0, Found, bool, S1, S2),
    b_and(R, Found, Live, S2, S3),
    length(Pats, NF),
    numlist(1, NF, Ks),
    foldl(read_field(Hits), Pats, Ks, f(Env0, Live)-S3, f(Env, Ok)-S4),
    Fs = [F],
    b_minus(R, Ok, F, S4, St).

read_field(Hits, X, K, f(Env0, Ok0)-St0, f(Env, Ok)-St) :-
    foldl(hit_term(K), Hits, []-St0, VTs-S1),
    sum(VTs, 0, V, value, S1, S2),
    (   var(X), \+ env_bound(Env0, X)
    ->  findall(P, ( member(h(_, _, Ps), Hits), nth1(K, Ps, P) ), Ps1),
        (   Ps1 = [P0|Ps2] -> foldl(pos_merge, Ps2, P0, Pos) ; Pos = valid ),   % no slot: never live
        env_put(Env0, X, V, Pos, Env), Ok = Ok0, St = S2
    ;   Env = Env0,
        term_wire(Env0, X, WX),
        b_cmp(eq, V, WX, Same, S2, S3),
        b_and(Ok0, Same, Ok, S3, St)
    ).

% nth_slot: Pos is the number of answers before this slot; a slot that
% exists has position Pos from 0, and Next = Pos + 1 from 1. Hits are
% h(Hit, Values, IdStatuses) for the slots that can match, last first.
nth_slot(Base, WI, e(O, Vs, Ps, _), nth(Pos, Hs)-St0, nth(Next, Hs1)-St) :-
    sum([Pos-1, O-1], 0, Next, value, St0, S1),
    ( Base =:= 0 -> At = Pos ; At = Next ),
    hit(O, At, WI, Hit, S1, St),
    (   Hit == 0 -> Hs1 = Hs ; Hs1 = [h(Hit, Vs, Ps)|Hs] ).

hit(O, At, WI, Hit, St0, St) :-
    (   integer(At), integer(WI)
    ->  ( At =:= WI -> Hit = O ; Hit = 0 ), St = St0
    ;   O == 0 -> Hit = 0, St = St0
    ;   O == 1 -> b_cmp(eq, At, WI, Hit, St0, St)
    ;   op_wire(bool, _{op:boolean, expr:_{op:and, args:[O, _{op:eq, args:[At, WI]}]}},
                Hit, St0, St)
    ).

hit_term(K, h(H, Vs, _), Ts-St0, [M-1|Ts]-St) :- nth1(K, Vs, V), mask(H, V, M, St0, St).

% ---------------------------------------------------------------------------
% Folding over a list (note §10.9): foldl(Step, L, A0, A) with L bound by a
% findall/3 earlier in the clause.
%
% The step is compiled once per slot, in the answers' order, each time as
% the deterministic call Step(Element, Acc, Next) under "the fold is still
% running and this slot has an answer". So:
%   - a slot with no answer keeps the accumulator, whatever its position;
%   - the first step that fails or raises ends the fold: Run loses it, and
%     no later slot runs (nor can raise a check), as in SWI's foldl/4;
%   - nothing is reassociated ([dot]): a running sum is checked at each
%     element, in order;
%   - no answers give the seed back.
% The findall/3 has succeeded before R is 1, so an error in a later answer,
% or a list over its maximum, has already ended the row.
%
% The accumulator has a wire and an ID status per field. A field's status
% covers the seed and every step that may have set it (pos_merge/3): one
% that starts from a plain number is no key, even when each step puts an ID
% there.

fold_list(Step, L, A0, A, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    list_slots_of(L, foldl/4, Env0, _, ES, Slots),
    (   ptx_term_shape(A0, AS, Seeds) -> true ; refuse(fold_seed(A0)) ),
    (   ptx_term_shape(A, AS, Outs), distinct_vars(Outs),
        \+ ( member(X, Outs), env_bound(Env0, X) )
    ->  true
    ;   refuse(fold_result(A))
    ),
    maplist(seed_value(Env0), Seeds, Acc0),
    foldl(fold_slot(Step, ES, AS, Ctx, ['$agg'|Stack], Env0), Slots,
          fold(R, Acc0, [], [])-St0, fold(Ok, Acc, Fs, Bs)-St),
    foldl(bind_field, Outs, Acc, Env0, Env).

seed_value(Env, X, W-P) :-
    (   var(X) -> ( env_get(Env, X, W, P) -> true ; refuse(fold_seed(X)) )
    ;   term_wire(Env, X, W), P = none
    ).

fold_slot(Step, ES, AS, Ctx, Stack, Env0, e(O, Vs, Ps, _),
          fold(Run0, Acc0, Fs0, Bs0)-St0, fold(Run, Acc, Fs, Bs)-St) :-
    b_and(Run0, O, Go, St0, S1),
    (   Go == 0
    ->  Run = Run0, Acc = Acc0, Fs = Fs0, Bs = Bs0, St = S1
    ;   (   ptx_fold_step(Step, ES, AS, _, G, args(EVs, AVs, NVs)) -> true
        ;   refuse(meta_call(Step))
        ),
        pairs_keys_values(Elem, Vs, Ps),
        foldl(bind_field, EVs, Elem, Env0, Env1),
        foldl(bind_field, AVs, Acc0, Env1, Env2),
        goal(G, Go, Ctx, Stack, Env2, Env3, OkG, F1, B1, S1, S2),
        foldl(next_acc(Go, Env3), NVs, Acc0, Acc, S2, S3),
        append(Fs0, F1, Fs),
        append(Bs0, B1, Bs),
        (   F1 == [], B1 == []
        ->  Run = Run0, St = S3
        ;   sum([Run0-1, Go-(-1), OkG-1], 0, Run, bool, S3, St)
        )
    ).

bind_field(X, W-P, Env0, Env) :- env_put(Env0, X, W, P, Env).

% The step's value where it ran, else the accumulator as it was. The ID
% status is merged even where the step always runs: a seed that is no ID stays
% in it ([dot] on #4623).
next_acc(Go, Env, X, W0-P0, W-P, St0, St) :-
    (   env_get(Env, X, W1, P1) -> true ; refuse(output_not_bound(X)) ),
    (   W1 == W0 -> W = W0, St = St0
    ;   select(Go, W1, W0, W, St0, St)
    ),
    pos_merge(P0, P1, P).

% ---------------------------------------------------------------------------
% Trying a list's items (note §10.10): member(E, L) with L bound by a
% findall/3 earlier in the clause.
%
% Inside an enumeration (the goal of findall/3 or aggregate_all/3, and what
% it calls) it is one proof for each answer slot whose item matches E, in
% the answers' order, passed to the continuation like a table scan's facts.
% So every match counts, equal ones too, and one that is already bound is
% compared once per item ([dot]: member(a, [a, a]) has two proofs).
%
% E is matched field by field. A field that is not bound yet takes the
% slot's own wire and ID status, with no op: nothing reads it but under the
% proof's wire. Any other is compared, a variable an earlier field of E
% bound included. The list's findall/3 is complete before any item is tried,
% so its errors, and a list over its maximum, come first.

enum_member(E, L, PI, R, Ctx, Env0, K, St0, St) :-
    list_slots_of(L, PI, Env0, _, Shape, Slots),
    (   ptx_item_fields(E, Shape, Pats) -> true ; refuse(list_element_shape(PI, Shape)) ),
    count_items(Slots, Ctx, St0, S1),
    foldl(member_slot(Pats, R, Env0, K), Slots, S1, St).

member_slot(Pats, R, Env0, K, e(O, Vs, Ps, _), St0, St) :-
    St0.agg = agg(A, _, _),                    % an earlier item's proof may have ended it
    under_alive(R, A, Run, St0, S1),
    item_match(Pats, Vs, Ps, Env0, Env, Conds),
    b_all([Run, O|Conds], Ok, S1, S2),
    (   Ok == 0 -> St = S2 ; cont(K, Ok, Env, S2.put(under, Ok-A), St) ).

% The first proof (note §10.10): once(G), \+ G and the condition of an
% if-then-else, where G tries a list's items (searches/2), and memberchk/2,
% whose goal is the one item. G is enumerated in SWI's order as above, and
% the first proof ends it as an error does: Alive loses its wire. So
%   - no goal after the first proof runs, nor can raise, for a later item,
%     and an error before it ends the row, as in SWI ([dot]);
%   - at most one proof's wire is 1, and the bindings are that proof's;
%   - Alive at the end is "G has no proof": the goal's failure.
% The proof is committed: what runs after it never comes back for another.
%
% Whole is the goal as it stands in the clause, or none for \+, which
% exports no binding. Only variables that occur outside Whole are bound
% after it (outer_vars/4), each a masked sum over the proofs.

searches(G, Ctx) :- ptx_member_search(G), list_goal(member(_, _), Ctx).

% first_proof(+Whole, +G, ...): the goal of once/1 (a condition's too) or of
% \+, of which only the first proof matters. A goal with at most one answer is
% compiled as it stands. One that may have several, by its clauses or by the
% facts loaded, is a search over them (note §10.11). For a table call alone,
% with new variables in every place but its key, that is the key's first fact:
% nothing in the call or after it in G can turn that one down ([dot]).
first_proof(Whole, G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    (   searches(G, Ctx)
    ->  search(Whole, G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St)
    ;   catch(goal(G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St),
              ptx_several_answers(_),
              (   first_fact(G, Ctx, Env0)
              ->  functor(G, N, A), memberchk(N/A-Rows, Ctx.tables),
                  lookup(first, G, N/A, Rows, R, Ctx, Env0, Env, Ok, Fs, Bs, St0, St)
              ;   search(Whole, G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St)
              ))
    ).

% first_fact(+G, +Ctx, +Env): any fact with the key of the table call G is an
% answer of it: each other argument is a variable, not bound yet, and in G
% once.
first_fact(G, Ctx, Env) :-
    callable(G), functor(G, N, A),
    memberchk(N/A-_, Ctx.tables),
    scan_key(G, N/A, Ctx, Env, Args, Key),
    length(Args, L), numlist(1, L, Is0),
    subtract(Is0, Key, Is),
    maplist(arg_of(Args), Is, Xs),
    distinct_vars(Xs),
    \+ ( member(X, Xs), env_bound(Env, X) ).

% When G is the item alone and binds none of them, it is only a test that
% some item matches (list_has/10).

search(Whole, G, R, Ctx, _, Env0, Env0, Ok, Fs, [], St0, St) :-
    (   G = member(E, L), PI = member/2 ; G = '$list_member'(E, L, PI) ),
    (   Whole == none -> true ; outer_vars(Whole, Ctx, Env0, []) ), !,
    list_has(E, L, PI, R, Ctx, Env0, Ok, Fs, St0, St).
search(Whole, G, R, Ctx, Stack, Env0, Env, Ok, [Alive], Bs, St0, St) :-
    Saved = St0.agg,
    S1 = St0.put(agg, agg(R, [], [])),
    enum(G, R, Ctx.put(first, true), ['$agg'|Stack], Env0, k_first, S1, S2),
    S2.agg = agg(Alive, Proofs0, Errs0),
    reverse(Proofs0, Proofs),
    reverse(Errs0, Bs),
    findall(O, member(res(O, _), Proofs), Oks),
    bool_sum(Oks, Ok, S2.put(agg, Saved), S3),
    (   Whole == none
    ->  Env = Env0, St = S3
    ;   outer_vars(Whole, Ctx, Env0, Vs),
        foldl(bind_first(Proofs), Vs, Env0-S3, Env-St)
    ).

% With no proof to compile, a variable is an ID that nothing reads live. One
% that no proof binds stays unbound.
bind_first([], V, Env0-St, Env-St) :- !, env_put(Env0, V, 0, valid, Env).
bind_first(Proofs, V, Env0-St0, Env-St) :-
    (   member(res(_, E), Proofs), env_bound(E, V)
    ->  bind_out_chain(Proofs, V, Env0-St0, Env-St)
    ;   Env = Env0, St = St0
    ).

% outer_vars(+G, +Ctx, +Env, -Vs): the variables of G that are not bound yet
% and occur in the clause outside G too.
outer_vars(G, Ctx, Env, Vs) :-
    term_variables(G, Vs0),
    exclude(env_bound(Env), Vs0, Vs1),
    (   get_dict(clause, Ctx, C) -> include(occurs_outside(G, C), Vs1, Vs) ; Vs = Vs1 ).

occurs_outside(G, C, V) :-
    occurrences_of_var(V, G, NG), occurrences_of_var(V, C, NC), NC =\= NG.

% list_has(+E, +L, ...): some item matches E, and nothing of E is needed
% after it: the matches are counted, not told apart.
list_has(E, L, PI, R, Ctx, Env0, Ok, [F], St0, St) :-
    list_slots_of(L, PI, Env0, _, Shape, Slots),
    (   ptx_item_fields(E, Shape, Pats) -> true ; refuse(list_element_shape(PI, Shape)) ),
    count_items(Slots, Ctx, St0, S1),
    foldl(item_hit(Pats, Env0), Slots, []-S1, Ts-S2),
    sum(Ts, 0, Count, value, S2, S3),
    b_cmp(gt, Count, 0, Some, S3, S4),
    b_and(R, Some, Ok, S4, S5),
    b_minus(R, Ok, F, S5, St).

item_hit(Pats, Env0, e(O, Vs, Ps, _), Ts0-St0, Ts-St) :-
    item_match(Pats, Vs, Ps, Env0, _, Conds),
    b_all([O|Conds], Hit, St0, St),
    ( Hit == 0 -> Ts = Ts0 ; Ts = [Hit-1|Ts0] ).

% count_items: the lowering's own count against max_items(N). The
% classifier's bound was checked before anything was compiled; this one
% also holds where a list is gone over again for each proof of a recursion.
count_items(Slots, Ctx, St0, St) :-
    length(Slots, S),
    add_items(S, Ctx, St0, St).

add_items(S, Ctx, St0, St) :-
    N is St0.items + S,
    max_items(Ctx.options, Max),
    (   N =< Max -> true ; refuse(list_items_past_limit(N, max_items(Max))) ),
    St = St0.put(items, N).

max_items(Options, N) :-
    (   memberchk(max_items(N0), Options) -> N = N0 ; N = 8192 ).

% item_match(+Pats, +Values, +IdStatuses, +Env0, -Env, -Conds): Conds are
% the tests that the item is an instance of the pattern: boolean
% expressions, or 0 when two constants differ.
item_match([], [], [], Env, Env, []).
item_match([X|Xs], [V|Vs], [P|Ps], Env0, Env, Conds) :-
    (   var(X), \+ env_bound(Env0, X)
    ->  env_put(Env0, X, V, P, Env1), Conds = Conds1
    ;   Env1 = Env0,
        term_wire(Env0, X, W),
        (   W == V -> Conds = Conds1
        ;   integer(W), integer(V) -> Conds = [0|Conds1]
        ;   Conds = [_{op:eq, args:[V, W]}|Conds1]
        )
    ),
    item_match(Xs, Vs, Ps, Env1, Env, Conds1).

% b_all(+Conds, -Out): the conjunction of wires and boolean expressions, as
% one op.
b_all(Conds0, Out, St0, St) :-
    (   memberchk(0, Conds0)
    ->  Out = 0, St = St0
    ;   exclude(==(1), Conds0, Conds1),
        list_to_set(Conds1, Conds),            % (by ==)
        (   Conds == [] -> Out = 1, St = St0
        ;   Conds = [W], atom(W) -> Out = W, St = St0
        ;   and_expr(Conds, Expr),
            op_wire(bool, _{op:boolean, expr:Expr}, Out, St0, St)
        )
    ).

and_expr([C], C) :- !.
and_expr([C|Cs], _{op:and, args:[C, E]}) :- and_expr(Cs, E).

% under_alive(+Ok, +Alive, -Out): Ok and Alive, without an op when Ok is the
% wire of member/2's last proof and nothing has raised since.
under_alive(Ok, A, Out, St0, St) :-
    (   St0.under == Ok-A -> Out = Ok, St = St0 ; b_and(Ok, A, Out, St0, St) ).

% ---------------------------------------------------------------------------
% How a list output is packed.

% list_pack(+Options, -Pack): store (the default) or select.
%
% store (note §10.7): each proof is stored at its stable position, the
% number of proofs before it, by one list_store op emitted as the proof is
% collected: S stores instead of the S * M masked terms of select. The
% length wire says how many are valid, and the kernel fills the columns
% from the length to M with 0 once the row's status is known, from 0 when
% the row has no answer. A clause that collects a list and then fails
% leaves its stores behind; a clause that runs after it stores later, and
% the clause that succeeds is the last that runs, so the first `length`
% columns are always the successful clause's ([dot]'s case: [7,8,9] then a
% failing guard, then [0], gives length 1 and columns 0,0,0,0).
% The lowering must keep this invariant ([dot]): the clause that succeeds
% stores its whole prefix, position 0 to length - 1, itself, and nothing
% stores into the list after it. Across passes or trips (§8, §11) the pass
% that decides the row builds the whole prefix again; it never relies on
% an earlier pass's stores.
% select (the first form, kept as a baseline): element j sums
% mask(position == j - 1, value) over the slots.
list_pack(Options, Pack) :-
    findall(P, member(list_pack(P), Options), Ps0),
    sort(Ps0, Ps),
    (   Ps == [] -> Pack = store
    ;   Ps = [Pack], memberchk(Pack, [store, select]) -> true
    ;   domain_error(list_pack, Ps)
    ).

% list_reads(+Options, -Reads): guarded (the default) or all.
%
% guarded (note §10.7): a slot's value cells carry `when`, the slot's
% present flag, so the kernel does no load for a slot without a fact.
% scan_slot_tables writes 0 in every such cell, so the wire's value is the
% same either way. Only the flag guards the load, never the row's status
% or the list's width: every value that exists is still read, and a late
% error in one still wins ([dot]).
list_reads(Options, Reads) :-
    findall(P, member(list_reads(P), Options), Ps0),
    sort(Ps0, Ps),
    (   Ps == [] -> Reads = guarded
    ;   Ps = [Reads], memberchk(Reads, [guarded, all]) -> true
    ;   domain_error(list_reads, Ps)
    ).

list_slots(Slots, M, NF, Count, Elems, St0, St) :-
    foldl(slot_position, Slots, Ps, 0-St0, Count-S1),
    findall(K-J, ( between(1, NF, K), between(1, M, J) ), KJs),
    foldl(list_elem(Slots, Ps), KJs, Elems, S1, St).

slot_position(e(O, _, _, _), P0, P0-St0, P-St) :-
    sum([P0-1, O-1], 0, P, value, St0, St).

list_elem(Slots, Ps, K-J, E, St0, St) :-
    J0 is J - 1,
    foldl(elem_term(K, J0), Slots, Ps, []-St0, Ts-S1),
    sum(Ts, 0, E, value, S1, St).

elem_term(K, J0, e(_, Vs, _, _), P, Ts0-St0, Ts-St) :-
    b_cmp(eq, P, J0, At, St0, S1),
    (   At == 0 -> Ts = Ts0, St = S1
    ;   nth1(K, Vs, V), mask(At, V, MV, S1, St), Ts = [MV-1|Ts0]
    ).

% agg_reduce(+Op, +Slots, -Total, -Has): Slots are s(Exists, Value), the
% value already 0 when the slot does not exist. Has is 1 when some slot
% exists (always 1 for count and sum, which succeed with 0).
agg_reduce(count, Slots, Total, 1, St0, St) :-
    findall(O-1, member(s(O, _), Slots), Ts),
    sum(Ts, 0, Total, value, St0, St).
agg_reduce(sum, Slots, Total, 1, St0, St) :-
    foldl(sum_slot, Slots, 0-St0, Total-St).
agg_reduce(max, Slots, Total, Has, St0, St) :-
    foldl(best_slot(gt), Slots, 0-0-St0, Total-Has-St).
agg_reduce(min, Slots, Total, Has, St0, St) :-
    foldl(best_slot(lt), Slots, 0-0-St0, Total-Has-St).

sum_slot(s(O, V), P0-St0, P-St) :-
    sum([P0-1, V-1], 0, P1, value, St0, S1),
    exact_fold(O, P1, P, S1, St).          % a folded running sum is checked too

% The slot replaces the best so far when it exists and there is none yet,
% or it is better (SWI: M is max(M0, X)).
best_slot(Cmp, s(O, V), B0-H0-St0, B-H-St) :-
    b_cmp(Cmp, V, B0, Better, St0, S1),
    b_not(H0, NoneYet, S1, S2),
    b_or(NoneYet, Better, Take0, S2, S3),
    b_and(O, Take0, Take, S3, S4),
    select(Take, V, B0, B, S4, S5),
    b_or(H0, O, H, S5, St).

b_or(A, B, Out, St0, St) :-
    (   A == 1 -> Out = 1, St = St0
    ;   B == 1 -> Out = 1, St = St0
    ;   A == 0 -> Out = B, St = St0
    ;   B == 0 -> Out = A, St = St0
    ;   A == B -> Out = A, St = St0
    ;   op_wire(bool, _{op:boolean, expr:_{op:or, args:[A, B]}}, Out, St0, St)
    ).

% enum(+G, +R, +Ctx, +Stack, +Env, +K, St0, St): every proof of G under
% the wire R, in SWI's order, passed to the continuation K.
enum(G, _, _, _, _, _, _, _) :- var(G), !, refuse(meta_call).
enum(true, R, _, _, Env, K, St0, St) :- !, cont(K, R, Env, St0, St).
enum(fail, _, _, _, _, _, St, St) :- !.
enum(false, _, _, _, _, _, St, St) :- !.
enum((A, B), R, Ctx, Stack, Env, K, St0, St) :- !,
    enum(A, R, Ctx, Stack, Env, k_conj(B, Ctx, Stack, K), St0, St).
enum((C -> T ; E), R, Ctx, Stack, Env0, K, St0, St) :- !,
    enum_ite(C, T, E, R, Ctx, Stack, Env0, K, St0, St).
enum((C -> T), R, Ctx, Stack, Env0, K, St0, St) :- !,
    enum_ite(C, T, fail, R, Ctx, Stack, Env0, K, St0, St).
enum((_ ; _), _, _, _, _, _, _, _) :- !, refuse(disjunction).
enum(G, R, Ctx, _, Env0, K, St0, St) :-
    G = member(E, L), list_goal(G, Ctx), !,
    enum_member(E, L, member/2, R, Ctx, Env0, K, St0, St).
enum('$list_member'(E, L, PI), R, Ctx, _, Env0, K, St0, St) :- !,
    enum_member(E, L, PI, R, Ctx, Env0, K, St0, St).
enum(G, R, Ctx, Stack, Env0, K, St0, St) :-
    ( det_goal(G) -> true ; list_goal(G, Ctx) -> true ; yes_no(G, Ctx, Env0) ), !,
    det_step(G, R, Ctx, Stack, Env0, Env, Ok, _, St0, S1),
    (   Ok == 0 -> St = S1 ; cont(K, Ok, Env, S1, St) ).
enum('$clauses'(G), R, Ctx, Stack, Env0, K, St0, St) :- !,    % a test's own search
    enum_call(G, R, Ctx, Stack, Env0, K, St0, St).
enum(G, R, Ctx, Stack, Env0, K, St0, St) :-
    enum_call(G, R, Ctx, Stack, Env0, K, St0, St).

enum_call(G, R, Ctx, Stack, Env0, K, St0, St) :-
    callable(G),
    functor(G, N, A),
    (   memberchk(N/A, Ctx.named)
    ->  refuse(named_call_in_aggregate(N/A))
    ;   memberchk(N/A-Rows, Ctx.tables)
    ->  enum_table(G, N/A, Rows, R, Ctx, Stack, Env0, K, St0, St)
    ;   pred_clauses(Ctx, N/A, Cls), Cls \== []
    ->  (   memberchk(N/A-Level, Stack)          % the innermost frame of N/A
        ->  rec_bound(N/A, Ctx, KB),
            Level1 is Level + 1,
            (   Level1 =< KB
            ->  enum_clauses(G, Cls, R, Ctx, [N/A-Level1|Stack], Env0, K, St0, St)
            ;   enum_error(R, inc, St0, St)      % past the bound: incomplete
            )
        ;   enum_clauses(G, Cls, R, Ctx, [N/A-0|Stack], Env0, K, St0, St)
        )
    ;   refuse(no_primitive(N/A))
    ).

% yes_no(+G, +Ctx, +Env): in a search for a first proof (not in an aggregate,
% where every proof counts), a call with nothing left to bind is a test. A
% second proof of it would leave the goals after it as they were, so the first
% is taken and it isn't tried again (note §10.11).
yes_no(G, Ctx, Env) :-
    get_dict(first, Ctx, true),
    callable(G), functor(G, N, A), \+ memberchk(N/A, Ctx.named),
    outer_vars(G, Ctx, Env, []),
    (   memberchk(N/A-_, Ctx.tables) -> first_fact(G, Ctx, Env)
    ;   pred_clauses(Ctx, N/A, [_|_])
    ).

det_goal(\+ _).
det_goal(once(_)).
det_goal('$head'(_, _)).
det_goal(_ is _).
det_goal(_ = _).
det_goal(_ == _).
det_goal(_ \== _).
det_goal(_ \= _).
det_goal(aggregate_all(_, _, _)).
det_goal(findall(_, _, _)).
det_goal(G) :- arith_compare(G, _, _, _).

% The condition is committed (first answer); the branch taken is
% enumerated. The condition's errors end the aggregate.
enum_ite(C, T, E, R, Ctx, Stack, Env0, K, St0, St) :-
    det_step(once(C), R, Ctx, Stack, Env0, EnvC, COk, CF, St0, S1),
    bool_sum(CF, RE, S1, S2),
    enum(T, COk, Ctx, Stack, EnvC, K, S2, S3),
    enum(E, RE, Ctx, Stack, Env0, K, S3, St).

% det_step: a deterministic goal under R and Alive; its errors end the
% aggregate (Alive loses them).
det_step(G, R, Ctx, Stack, Env0, Env, Ok, Fs, St0, St) :-
    St0.agg = agg(A0, _, _),
    under_alive(R, A0, Run, St0, S1),
    goal(G, Run, Ctx, Stack, Env0, Env, Ok, Fs, Bs, S1, S2),
    agg_errors(Bs, S2, St).

agg_errors([], St, St) :- !.
agg_errors(Bs, St0, St) :-
    St0.agg = agg(A0, Sl, Er0),
    pairs_values(Bs, Ws),
    bool_sum(Ws, E, St0, S1),
    b_minus(A0, E, A1, S1, S2),
    reverse(Bs, RBs),
    append(RBs, Er0, Er),
    St = S2.put(agg, agg(A1, Sl, Er)).

% enum_error(+R, +Kind): when R runs (and no error came first), the
% aggregate ends with Kind (inc: a recursion past its bound).
enum_error(R, Kind, St0, St) :-
    St0.agg = agg(A0, _, _),
    b_and(R, A0, Run, St0, S1),
    agg_errors([Kind-Run], S1, St).

% A rule call: every clause, in order, every proof of each.
enum_clauses(G, Cls, R, Ctx, Stack, Env0, K, St0, St) :-
    distinct_outputs(G, Env0),
    G =.. [_|Args],
    foldl(enum_clause(Args, R, Ctx, Stack, Env0, K), Cls, St0, St).

enum_clause(Args, R, Ctx, Stack, Env0, K, H-B, St0, St) :-
    H =.. [_|HArgs],
    head_goals(Args, HArgs, Env0, HGs, PendOut),
    clause_goal(HGs, B, G0),
    enum(G0, R, Ctx.put(clause, H-B), Stack, Env0, k_call(Args, Env0, PendOut, K), St0, St).

% Continuations.
cont(k_conj(B, Ctx, Stack, K), Ok, Env, St0, St) :-
    enum(B, Ok, Ctx, Stack, Env, K, St0, St).
cont(k_call(Args, Env0, PendOut, K), Ok, E, St0, St) :-
    bind_pending(PendOut, E, E1),
    out_vars(Args, Env0, Outs),
    bind_outs_single(Outs, E1, Env0, Env),
    cont(K, Ok, Env, St0, St).
% A proof reaches the collector under the current Alive too: its wire
% may come from before a later error ([dot] on e9bd5bd: a bare fact, or a
% clause with only outputs, has no goal of its own that would mask it).
% The first proof ends a search: Alive loses it, so nothing after it runs.
cont(k_first, Ok0, Env, St0, St) :-
    St0.agg = agg(A0, Proofs, Errs),
    under_alive(Ok0, A0, Ok, St0, S1),
    (   Ok == 0 -> St = S1
    ;   b_minus(A0, Ok, A, S1, S2),
        St = S2.put(agg, agg(A, [res(Ok, Env)|Proofs], Errs))
    ).
cont(k_collect(Op, E), Ok0, Env, St0, St) :-
    St0.agg = agg(A0, _, _),
    under_alive(Ok0, A0, Ok, St0, S00),
    (   Op == count
    ->  V = 1, S1 = S00
    ;   list_op(Op)                         % findall: E is the template's fields
    ->  maplist(template_value(Env), E, V1, P),
        (   Op = store(Name)
        ->  V = V1, store_slot(Name, Ok, V, At, S00, S1)   % read only when the proof exists
        ;   Op == local
        ->  V = V1, At = none, S1 = S00                    % a read masks it (§10.8)
        ;   foldl(mask(Ok), V1, V, S00, S1), At = none
        )
    ;   expr(E, Ok, Env, V0, S00, S0),
        mask(Ok, V0, V, S0, S1)
    ),
    S1.agg = agg(A, Sl, Er),
    ( list_op(Op) -> Slot = e(Ok, V, P, At) ; Slot = s(Ok, V) ),
    St = S1.put(agg, agg(A, [Slot|Sl], Er)).

% A variable that the goal or an earlier goal binds, or an integer.
template_value(Env, X, W, P) :-
    (   var(X) -> ( env_get(Env, X, W, P) -> true ; refuse(findall_template_unbound) )
    ;   term_wire(Env, X, W), P = none
    ).

list_op(findall).
list_op(store(_)).
list_op(local).

% store_slot(+List, +Ok, +Vs, -Next): store the answer Vs at the next free
% position of List when the proof exists; Next is the position after it. The
% fields of a flat term are stored by one op, at one position and under one
% guard (§10.9, [dot]: a pair is atomic). The store has an effect, so it is
% never shared (op_wire's cse).
store_slot(Name, Ok, Vs, Next, St0, St) :-
    St0.agg = agg(_, Sl, _),
    ( Sl = [e(_, _, _, P0)|_] -> true ; P0 = 0 ),
    store_at(Name, Ok, Vs, P0, Next, St0, St).

store_at(Name, Ok, Vs, P0, Next, St0, St) :-
    (   Ok == 0
    ->  Next = P0, St = St0
    ;   ( Vs = [V] -> Op = _{value:V} ; Op = _{values:Vs} ),
        emit(Op.put(_{op:list_store, list:Name, at:P0, when:Ok}), St0, S1),
        sum([P0-1, Ok-1], 0, Next, value, S1, St)
    ).

% A table call inside an aggregate. At most one fact per key value: the
% lookup of S1. More: one slot per fact, in fact order (SWI's order),
% each with a present table and one table per other column. The key's
% ID check runs first, as SWI checks the key before it enumerates.
enum_table(G, PI, Rows, R, Ctx, Stack, Env0, K, St0, St) :-
    scan_key(G, PI, Ctx, Env0, Args, Key),
    length(Args, Ar),
    numlist(1, Ar, All),
    subtract(All, Key, Cols),
    N = Ctx.n,
    (   N == none -> refuse(no_id_domain) ; true ),
    max_per_key(Rows, Key, M),
    (   width_scan(PI, Key, M, Ctx, W, Steps)
    ->  enum_width(G, PI, Args, Key, Cols, Rows, N, M, W, Steps, R, Ctx, Env0, K, St0, St)
    ;   M =< 1
    ->  det_step(G, R, Ctx, Stack, Env0, Env, Ok, _, St0, S1),
        (   Ok == 0 -> St = S1 ; cont(K, Ok, Env, S1, St) )
    ;   length(Key, KL),
        (   KL >= 1, KL =< 2 -> true ; refuse(key_arity(PI, Key)) ),
        (   KL == 2, N * N > 16777216 -> refuse(dense_key_too_large(PI, N)) ; true ),
        St0.agg = agg(A0, _, _),
        under_alive(R, A0, Run, St0, S0),
        maplist(key_arg(Args, Env0, N, PI), Key, KWs, KValid0, KPos),
        foldl(valid_wire, KValid0, KValid, S0, S0a),
        bad_terms(KValid, KPos, Run, 1, Bs, S0a, S0b),
        agg_errors(Bs, S0b, S1),
        S1.agg = agg(A1, _, _),
        b_and_list([Run, A1|KValid], Live, S1, S2),
        key_index(KWs, Live, N, Idx, S2, S3),
        scan_tables(PI, Key, Cols, Rows, N, M, Ctx.program, SlotTabs, S3, S3a),
        % A search's slots count toward max_items(N) (note §10.11).
        (   get_dict(first, Ctx, true)
        ->  First = true, add_items(M, Ctx, S3a, S4)
        ;   First = false, S4 = S3a
        ),
        id_columns(PI, Ctx, IdCols),
        ( get_dict(slot_reads, Ctx, Reads) -> true ; Reads = all ),
        foldl(scan_slot(First, Args, Env0, Idx, Live, IdCols, Reads, K), SlotTabs, S4, St)
    ).

% A scan with a width or a stepped table (PTX_STEPPED_PADDING_DESIGN.md)
%
% width_scan(+PI, +Key, +M, +Ctx, -W, -Steps): the scan is one of those. W is
% the slots it may use, or none; Steps the padding, or none. Where no key has
% over one fact there is nothing to pad, and no key is too wide.
width_scan(PI, Key, M, Ctx, W, Steps) :-
    M > 1,
    ( memberchk(PI-W0, Ctx.widths) -> W = W0 ; W = none ),
    (   Key = [_],
        member((:- ptx_table(PI, Opts)), Ctx.program), memberchk(padding(Ss), Opts)
    ->  Steps = Ss
    ;   Steps = none
    ),
    \+ ( W == none, Steps == none ), !.

% enum_table/10 for such a scan. The key's ID check comes first, then its
% width, both for a live scan only. Every read is at a safe key: a slot of a
% step that the key's place is past is read at the table's first cell, and its
% answer is off.
enum_width(_, PI, Args, Key, Cols, Rows, N, M0, W, Steps, R, Ctx, Env0, K, St0, St) :-
    length(Key, KL),
    (   KL >= 1, KL =< 2 -> true ; refuse(key_arity(PI, Key)) ),
    (   KL == 2, N * N > 16777216 -> refuse(dense_key_too_large(PI, N)) ; true ),
    St0.agg = agg(A0, _, _),
    under_alive(R, A0, Run, St0, S0),
    maplist(key_arg(Args, Env0, N, PI), Key, KWs, KValid0, KPos),
    foldl(valid_wire, KValid0, KValid, S0, S0a),
    bad_terms(KValid, KPos, Run, 1, Bs, S0a, S0b),
    agg_errors(Bs, S0b, S1),
    S1.agg = agg(A1, _, _),
    b_and_list([Run, A1|KValid], Live, S1, S2),
    key_index(KWs, Live, N, Idx, S2, S3),
    key_facts(PI, Key, Rows, N, Ctx.program, KFs),
    ( W == none -> M = M0 ; M is min(M0, W) ),
    (   Steps == none
    ->  S4 = S3, Place = none
    ;   place_table(PI, Key, KFs, N, PlaceT, S3, S3a),
        read_table(PlaceT, Idx, 1, Place, S3a, S4)
    ),
    (   M0 > M                           % ends the enumeration: no slot after it counts
    ->  over_width(PI, Key, KFs, N, M, Idx, Place, Live, Over, S4, S5),
        agg_errors([inc-Over], S5, S7)
    ;   S7 = S4
    ),
    note_scan(PI, Key, KPos, W, KFs, S7, S8),
    (   get_dict(first, Ctx, true)
    ->  First = true, add_items(M, Ctx, S8, S9)
    ;   First = false, S9 = S8
    ),
    id_columns(PI, Ctx, IdCols),
    ( get_dict(slot_reads, Ctx, Reads) -> true ; Reads = all ),
    (   Steps == none
    ->  scan_tables(PI, Key, Cols, Rows, N, M, Ctx.program, SlotTabs, S9, S10),
        foldl(scan_slot(First, Args, Env0, Idx, Live, IdCols, Reads, K), SlotTabs, S10, St)
    ;   step_tables(PI, Key, Cols, KFs, N, M, M0, Steps, Groups, S9, S10),
        foldl(scan_step(First, Args, Env0, N, Place, Live, IdCols, Reads, K), Groups, S10, St)
    ).

% The slots of one step, for the keys it reaches: places 1..Len.
scan_step(First, Args, Env0, N, Place, Live, IdCols, Reads, K, step(Len, SlotTabs), St0, St) :-
    (   Len =:= N -> In = 1, S1 = St0 ; b_cmp(le, Place, Len, In, St0, S1) ),
    b_and(Live, In, LiveS, S1, S2),
    key_index([Place], LiveS, Len, Idx, S2, S3),
    foldl(scan_slot(First, Args, Env0, Idx, LiveS, IdCols, Reads, K), SlotTabs, S3, St).

% key_facts(.., -KFs): flat index - facts in their order, for each key that has
% any, sorted by index. The same checks as a dense table's.
key_facts(PI, Key, Rows, N, Program, KFs) :-
    findall(I-Row,
            ( member(Row, Rows), Row =.. [_|As],
              maplist(arg_of(As), Key, KVs),
              (   forall(member(V, KVs), (integer(V), V >= 1, V =< N))
              ->  true
              ;   refuse(key_outside_ids(PI, Row, N))
              ),
              flat_index(KVs, N, I) ),
            IRs0),
    keysort(IRs0, IRs),                  % stable: fact order within a key
    group_pairs_by_key(IRs, KFs),
    check_id_columns(Program, PI, Rows, N).

% by_width(+KFs, -Sorted): most facts first, then by key.
by_width(KFs, Sorted) :-
    findall(C-KF, ( member(KF, KFs), KF = _-Fs, length(Fs, L), C is -L ), CKs0),
    keysort(CKs0, CKs),
    pairs_values(CKs, Sorted).

% wider_than(+KFs, +W, -Is): the keys (flat indexes) with more than W facts.
wider_than(KFs, W, Is) :-
    findall(I, ( member(I-Fs, KFs), length(Fs, L), L > W ), Is).

% place_table: each ID's place in by_width/2's order, 1..N. The IDs with no
% fact come last, so that places are a permutation of the IDs.
place_table(PI, Key, KFs, N, T, St0, St) :-
    (   memberchk(place(PI-Key)-T, St0.tabkey)
    ->  St = St0
    ;   by_width(KFs, Sorted),
        findall(I, member(I-_, Sorted), Is),
        list_to_ord_set(Is, Have),
        Last is N - 1, numlist(0, Last, All),
        ord_subtract(All, Have, None),
        append(Is, None, Order),
        findall(I-P, nth1(P, Order, I), IPs0),
        keysort(IPs0, IPs), pairs_values(IPs, Places),
        scan_base(PI, Key, Base),
        format(atom(T), '~w_place', [Base]),
        add_table(T, Places, St0, S1),
        St = S1.put(tabkey, [place(PI-Key)-T|S1.tabkey])
    ).

scan_base(Name/Ar, Key, Base) :-
    atomic_list_concat(Key, '_', KT),
    format(atom(Base), 't_~w_~w_k~w', [Name, Ar, KT]).

% over_width: the live key has more than M facts. By its place, or with no
% place by the presence of fact M + 1.
over_width(_, _, KFs, _, M, _, Place, Live, Over, St0, St) :-
    Place \== none, !,
    wider_than(KFs, M, Is), length(Is, NW),
    b_cmp(le, Place, NW, In, St0, S1),
    b_and(Live, In, Over, S1, St).
over_width(PI, Key, KFs, N, M, Idx, none, Live, Over, St0, St) :-
    wider_than(KFs, M, Is),
    length(Key, KL), Max is N ** KL - 1,
    numlist(0, Max, All),
    list_to_ord_set(Is, Set),
    flags(All, Set, Flags),
    scan_base(PI, Key, Base),
    format(atom(T), '~w_over~d', [Base, M]),
    (   memberchk(t(T, _, _, _), St0.tables) -> S1 = St0 ; add_table(T, Flags, St0, S1) ),
    read_table(T, Idx, 1, V, S1, S2),
    b_and(Live, V, Over, S2, St).

flags([], _, []).
flags([I|Is], Set, [F|Fs]) :-
    (   Set = [I|Rest] -> F = 1 ; F = 0, Rest = Set ),
    flags(Is, Rest, Fs).

% step_tables: for each step that slots 1..M reach, the places it holds and its
% slots' tables. Slot j of step S is stored for the keys with more facts than
% the step before, so such a key has a cell for every slot of its step.
step_tables(PI, Key, Cols, KFs, N, M, M0, Steps, Groups, St0, St) :-
    (   memberchk(steps(PI-Key)-Groups, St0.tabkey)
    ->  St = St0
    ;   by_width(KFs, Sorted),
        pairs_values(Sorted, FactLists),
        findall(S, ( member(S, Steps), S < M0 ), Ss0),
        append(Ss0, [M0], Ss),
        step_ranges(Ss, 0, M, Ranges),
        scan_base(PI, Key, Base),
        foldl(step_group(Base, Cols, FactLists), Ranges, Groups, St0, S1),
        findall(_{first:A, last:B, length:Len},
                ( nth1(I, Ranges, A-B), nth1(I, Groups, step(Len, _)) ), SJ),
        term_text(PI, PIText),
        Info = _{version:1, table:PIText, key:Key, ids:N, widest:M0, slots:M, padding:Ss,
                 steps:SJ, base:Base},
        St = S1.put(_{tabkey:[steps(PI-Key)-Groups|S1.tabkey], steps:[Info|S1.steps]})
    ).

% step_ranges(+Steps, +Before, +M, -Ranges): First-Last slots of each step, cut
% at M.
step_ranges([], _, _, []).
step_ranges([S|Ss], P, M, Ranges) :-
    (   P >= M -> Ranges = []
    ;   A is P + 1, B is min(S, M),
        Ranges = [A-B|Rest],
        step_ranges(Ss, S, M, Rest)
    ).

step_group(Base, Cols, FactLists, A-B, step(Len, SlotTabs), St0, St) :-
    take_while_wide(FactLists, A, Here),
    length(Here, Len),
    numlist(A, B, Js),
    foldl(step_slot(Base, Cols, Here), Js, SlotTabs, St0, St).

% The keys are in order of their facts, so those with at least A come first.
take_while_wide([Fs|T], A, Out) :-
    (   length(Fs, L), L >= A -> Out = [Fs|R], take_while_wide(T, A, R) ; Out = [] ).
take_while_wide([], _, []).

step_slot(Base0, Cols, FactLists, J, tab(PT, ColTabs), St0, St) :-
    format(atom(Base), '~w_s~d', [Base0, J]),
    format(atom(PT), '~w_present', [Base]),
    findall(R, ( member(Fs, FactLists), ( nth1(J, Fs, F) -> R = f(F) ; R = none ) ), Rs),
    findall(P, ( member(R, Rs), ( R == none -> P = 0 ; P = 1 ) ), PVals),
    add_table(PT, PVals, St0, S1),
    findall(C-Vals,
            ( member(C, Cols),
              findall(V, ( member(R, Rs), ( R = f(F) -> arg(C, F, V) ; V = 0 ) ), Vals) ),
            ColVals),
    foldl(add_col(Base), ColVals, ColTabs, S1, St).

% note_scan: what sends a row to its method, for a scan with a width. Input is
% the head position of the key, or none for a key found on the way.
note_scan(_, _, _, none, _, St, St) :- !.
note_scan(PI, Key, KPos, W, KFs, St0, St) :-
    (   Key = [_], KPos = [P], integer(P)
    ->  Input = P, wider_than(KFs, W, Is), maplist(succ, Is, Wider)
    ;   Input = none, Wider = []
    ),
    Scan = scan(PI, Key, Input, W, Wider),
    (   memberchk(Scan, St0.scans) -> St = St0 ; St = St0.put(scans, [Scan|St0.scans]) ).

% width_export(+St, +Export0, -Export): nothing is added to an export
% without widths and stepped tables.
width_export(St, E0, E) :-
    (   St.scans == [] -> E1 = E0
    ;   findall(_{table:T, key:Key, input:In, width:W, wider:Wider},
                ( member(scan(PI, Key, In0, W, Wider), St.scans), term_text(PI, T),
                  ( In0 == none -> In = null ; In = In0 ) ), Ss0),
        reverse(Ss0, Ss), E1 = E0.put(width_scans, Ss)
    ),
    (   St.steps == [] -> E = E1
    ;   reverse(St.steps, Ts), E = E1.put(stepped, Ts)
    ).

scan_key(G, PI, Ctx, Env0, Args, Key) :-
    G =.. [_|Args],
    findall(I, ( nth1(I, Args, A), bound_term(Env0, A) ), Bound),
    (   member((:- ptx_table(PI, Opts)), Ctx.program),
        memberchk(key(K0), Opts), subset(K0, Bound)
    ->  Key = K0
    ;   Key = Bound
    ).

max_per_key(Rows, Key, M) :-
    findall(KVs, ( member(Row, Rows), Row =.. [_|As], maplist(arg_of(As), Key, KVs) ), Ks),
    msort(Ks, Sorted),
    clumped_count(Sorted, Counts),
    max_list([0|Counts], M).

clumped_count([], []).
clumped_count([K|T], [N|Ns]) :-
    same_prefix(K, T, 1, N, Rest),
    clumped_count(Rest, Ns).

same_prefix(K, [K1|T], N0, N, Rest) :- K1 == K, !, N1 is N0 + 1, same_prefix(K, T, N1, N, Rest).
same_prefix(_, Rest, N, N, Rest).

scan_slot(First, Args, Env0, Idx, Live, IdCols, Reads, K, tab(Present, ColTabs), St0, St) :-
    read_table(Present, Idx, 1, Pres, St0, S1),
    ( Reads == guarded -> When = Pres ; When = 1 ),
    findall(C, member(C-_, ColTabs), Cols),
    foldl(col_read(Args, Env0, Idx, When, ColTabs, IdCols), Cols, Env0-[]-S1, Env-Eqs-S2),
    S2.agg = agg(A, _, _),                 % an earlier slot's proof may have ended it
    b_and_list([Live, A, Pres|Eqs], Ok, S2, S3a),
    ( First == true -> S3 = S3a.put(under, Ok-A) ; S3 = S3a ),    % saves k_first an op
    (   Ok == 0 -> St = S3 ; cont(K, Ok, Env, S3, St) ).

% scan_tables: for slot j = 1..M, present_j[idx] (the key value has a
% j-th fact) and col_c_j[idx], built once per (PI, Key).
scan_tables(PI, Key, Cols, Rows, N, M, Program, SlotTabs, St0, St) :-
    (   memberchk(scan(PI-Key)-SlotTabs, St0.tabkey)
    ->  St = St0
    ;   length(Key, KL),
        Size is N ** KL,
        Max is Size - 1,
        findall(Idx-Row,
                ( member(Row, Rows), Row =.. [_|As],
                  maplist(arg_of(As), Key, KVs),
                  (   forall(member(V, KVs), (integer(V), V >= 1, V =< N))
                  ->  true
                  ;   refuse(key_outside_ids(PI, Row, N))
                  ),
                  flat_index(KVs, N, Idx) ),
                IRs0),
        keysort(IRs0, IRs),                  % stable: fact order within a key
        group_pairs_by_key(IRs, Groups),
        list_to_assoc(Groups, GA),
        check_id_columns(Program, PI, Rows, N),
        PI = Name/Ar,
        atomic_list_concat(Key, '_', KT),
        numlist(1, M, Js),
        foldl(scan_slot_tables(Name, Ar, KT, Cols, GA, Max), Js, SlotTabs, St0, S1),
        St = S1.put(tabkey, [scan(PI-Key)-SlotTabs|S1.tabkey])
    ).

scan_slot_tables(Name, Ar, KT, Cols, GA, Max, J, tab(PT, ColTabs), St0, St) :-
    format(atom(Base), 't_~w_~w_k~w_s~d', [Name, Ar, KT, J]),
    format(atom(PT), '~w_present', [Base]),
    findall(P, ( between(0, Max, I),
                 ( slot_row(GA, I, J, _) -> P = 1 ; P = 0 ) ), PVals),
    add_table(PT, PVals, St0, S1),
    findall(C-Vals,
            ( member(C, Cols),
              findall(V, ( between(0, Max, I),
                           ( slot_row(GA, I, J, Row) -> arg(C, Row, V) ; V = 0 ) ), Vals) ),
            ColVals),
    foldl(add_col(Base), ColVals, ColTabs, S1, St).

slot_row(GA, I, J, Row) :-
    get_assoc(I, GA, Rows),
    nth1(J, Rows, Row).

% ---------------------------------------------------------------------------
% Lookups (S1)

% lookup(+Which, +G, ...): Which is every, for a call with at most one answer
% for a key in the facts loaded, or first, for one that takes the key's first
% fact of several (first_fact/3).

lookup(Which, G, PI, Rows, R, Ctx, Env0, Env, Ok, Fs, Bs, St0, St) :-
    G =.. [_|Args],
    findall(I, ( nth1(I, Args, A), bound_term(Env0, A) ), Bound),
    (   member((:- ptx_table(PI, Opts)), Ctx.program),
        memberchk(key(K0), Opts), subset(K0, Bound)
    ->  Key = K0
    ;   Key = Bound
    ),
    length(Key, KL),
    (   KL >= 1, KL =< 2 -> true ; refuse(key_arity(PI, Key)) ),
    length(Args, Ar),
    numlist(1, Ar, All),
    subtract(All, Key, Cols),
    N = Ctx.n,
    (   N == none -> refuse(no_id_domain) ; true ),
    (   KL == 2, N * N > 16777216 -> refuse(dense_key_too_large(PI, N)) ; true ),
    maplist(key_arg(Args, Env0, N, PI), Key, KWs, KValid0, KPos),
    foldl(valid_wire, KValid0, KValid, St0, S0),
    % bad: the first key that is not a valid ID, in key order
    bad_terms(KValid, KPos, R, 1, Bs, S0, S1),
    b_and_list([R|KValid], Live, S1, S2),
    key_index(KWs, Live, N, Idx, S2, S4),
    table_for(Which, PI, Key, Cols, Rows, N, Ctx.program, tab(Present, ColTabs), S4, S5),
    read_table(Present, Idx, 1, Pres, S5, S6),
    id_columns(PI, Ctx, IdCols),
    (   Which == first                   % only what something after it reads
    ->  outer_vars(G, Ctx, Env0, Vs),
        include(arg_among(Args, Vs), Cols, Reads)
    ;   Reads = Cols
    ),
    foldl(col_read(Args, Env0, Idx, 1, ColTabs, IdCols), Reads, Env0-[]-S6, Env-Eqs-S7),
    b_and_list([Live, Pres|Eqs], Ok, S7, S8),
    b_minus(Live, Ok, F, S8, St),
    Fs = [F].

arg_among(Args, Vs, C) :- nth1(C, Args, A), member(V, Vs), V == A, !.

key_arg(Args, Env, N, PI, P, W, Valid, Pos) :-
    nth1(P, Args, A),
    (   integer(A)
    ->  (   A >= 1, A =< N -> W = A, Valid = 1, Pos = none
        ;   refuse(constant_key_outside_ids(PI, A))
        )
    ;   env_get(Env, A, W, _), integer(W)
    ->  (   W >= 1, W =< N -> Valid = 1, Pos = none    % bound to a constant ID
        ;   refuse(constant_key_outside_ids(PI, W))
        )
    ;   env_get(Env, A, W, Pos), integer(Pos)
    ->  Valid = valid(W, N)          % made into a wire below
    ;   env_get(Env, A, W, valid)
    ->  Valid = 1, Pos = none        % read from an ID column: in 1..N when live
    ;   refuse(key_not_a_declared_id_input(PI, P))
    ).

bad_terms([], [], _, _, [], St, St).
bad_terms([V|Vs], [P|Ps], R, Prev, Bs, S1, St) :-
    (   V == 1
    ->  Bs = Bs1, S3 = S1
    ;   b_not(V, NV, S1, S2a),
        b_and_list([R, Prev, NV], B, S2a, S3),
        Bs = [P-B|Bs1]
    ),
    b_and(Prev, V, Prev1, S3, S4),
    bad_terms(Vs, Ps, R, Prev1, Bs1, S4, St).

% valid_wire turns valid(W, N) into a 0/1 wire.
valid_wire(1, 1, St, St) :- !.
valid_wire(valid(W, N), V, St0, St) :-
    op_wire(bool, _{op:boolean,
                    expr:_{op:and, args:[_{op:ge, args:[W, 1]}, _{op:le, args:[W, N]}]}},
            V, St0, St).

% key_index(+Keys, +Live, +N, -Idx): the flat row of the keys when the
% lookup is live, else row 0 (every key read as 1), so no read leaves its
% table. A safe key is mask(Live, K) + 1 - Live; the index (k - 1) or
% (k1 - 1) * N + (k2 - 1) of the safe keys is one affine.
key_index(Ks, Live, N, Idx, St0, St) :-
    foldl(key_part(Live), Ks, Parts, St0, S1),
    (   Parts = [P1]
    ->  index_terms([P1-1], Live, Ts, B)
    ;   Parts = [P1, P2],
        index_terms([P1-N, P2-1], Live, Ts, B)
    ),
    sum(Ts, B, Idx, value, S1, St).

% key_part: a key as k(Const) or m(MaskedWire) (a safe key minus 1 is
% Const - 1, or MaskedWire - Live).
key_part(_, K, k(K), St, St) :- integer(K), !.
key_part(Live, K, m(MW), St0, St) :- mask(Live, K, MW, St0, St).

index_terms([], _, [], 0).
index_terms([P-C|Ps], Live, Ts, B) :-
    index_terms(Ps, Live, Ts0, B0),
    (   P = k(K)
    ->  Ts = Ts0, B is B0 + (K - 1) * C
    ;   P = m(MW),
        NC is -C,
        Ts = [MW-C, Live-NC|Ts0], B = B0
    ).

% read_table(+Table, +Idx, +When, -Out): the cell Table[Idx]. When is 1,
% or a 0/1 wire that says where the cell may be other than 0: the backend
% need not load it elsewhere.
read_table(none, _, _, 1, St, St) :- !.
read_table(T, Idx, 1, Out, St0, St) :- !,
    op_wire(value, _{op:index_read, table:T, index:Idx}, Out, St0, St).
read_table(T, Idx, When, Out, St0, St) :-
    op_wire(value, _{op:index_read, table:T, index:Idx, when:When}, Out, St0, St).

% The columns of a table declared to hold IDs (`ids(Ps)` in ptx_table/2).
id_columns(PI, Ctx, Cols) :-
    (   member((:- ptx_table(PI, Opts)), Ctx.program), memberchk(ids(Cols), Opts)
    ->  true
    ;   Cols = []
    ).

col_read(Args, Env0, Idx, When, ColTabs, IdCols, C, Env-Eqs-St0, Env1-Eqs1-St) :-
    memberchk(C-T, ColTabs),
    read_table(T, Idx, When, Val, St0, St1),
    nth1(C, Args, A),
    (   var(A), \+ env_bound(Env0, A), \+ env_bound(Env, A)
    ->  ( memberchk(C, IdCols) -> Pos = valid ; Pos = none ),
        env_put(Env, A, Val, Pos, Env1), Eqs1 = Eqs, St = St1
    ;   var(A), env_bound(Env, A), \+ env_bound(Env0, A)
    ->  % the same new variable twice: the two columns must agree
        env_get(Env, A, W0, _),
        b_cmp(eq, Val, W0, E, St1, St), Env1 = Env, Eqs1 = [E|Eqs]
    ;   term_wire(Env0, A, WA),
        b_cmp(eq, Val, WA, E, St1, St), Env1 = Env, Eqs1 = [E|Eqs]
    ).

% Dense tables for (PI, Key): present[idx] and one column per other
% argument, idx = (k1 - 1) or (k1 - 1) * N + (k2 - 1).
table_for(Which, PI, Key, Cols, Rows, N, Program, Tab, St0, St) :-
    ( Which == every -> TKey = PI-Key, Tail = '' ; TKey = first(PI-Key), Tail = '_first' ),
    (   memberchk(TKey-Tab, St0.tabkey)
    ->  St = St0
    ;   length(Key, KL),
        Size is N ** KL,
        build_table(Which, Rows, Key, Cols, N, Size, PI, PVals, ColVals),
        check_id_columns(Program, PI, Rows, N),
        PI = Name/Ar,
        atomic_list_concat(Key, '_', KT),
        format(atom(Base), 't_~w_~w_k~w~w', [Name, Ar, KT, Tail]),
        format(atom(PT), '~w_present', [Base]),
        add_table(PT, PVals, St0, S1),
        foldl(add_col(Base), ColVals, ColTabs, S1, S2),
        Tab = tab(PT, ColTabs),
        St = S2.put(tabkey, [TKey-Tab|S2.tabkey])
    ).

add_col(Base, C-Vals, C-T, St0, St) :-
    format(atom(T), '~w_c~d', [Base, C]),
    add_table(T, Vals, St0, St).

add_table(Name, Vals, St0, St) :-
    min_list([0|Vals], Lo),
    max_list([0|Vals], Hi),
    St = St0.put(tables, [t(Name, Vals, Lo, Hi)|St0.tables]).

build_table(Which, Rows, Key, Cols, N, Size, PI, PVals, ColVals) :-
    findall(Idx-Row,
            ( member(Row, Rows), Row =.. [_|As],
              maplist(arg_of(As), Key, KVs),
              (   forall(member(V, KVs), (integer(V), V >= 1, V =< N))
              ->  true
              ;   refuse(key_outside_ids(PI, Row, N))
              ),
              flat_index(KVs, N, Idx) ),
            IRs0),
    (   Which == every
    ->  msort(IRs0, IRs),
        check_functional(IRs, Cols, PI)
    ;   keysort(IRs0, IRs)                   % stable: memberchk/2 below finds the first fact
    ),
    Max is Size - 1,
    findall(P, ( between(0, Max, I), ( memberchk(I-_, IRs) -> P = 1 ; P = 0 ) ), PVals),
    findall(C-Vals,
            ( member(C, Cols),
              findall(V, ( between(0, Max, I),
                           ( memberchk(I-Row, IRs) -> arg(C, Row, V) ; V = 0 ) ), Vals) ),
            ColVals).

arg_of(As, P, V) :- nth1(P, As, V).

% A column declared to hold IDs must hold IDs in 1..N: its values become
% keys of later lookups with no run-time check (slice 3).
check_id_columns(Program, PI, Rows, N) :-
    (   member((:- ptx_table(PI, Opts)), Program), memberchk(ids(Cs), Opts)
    ->  forall(( member(Row, Rows), member(C, Cs) ),
               (   arg(C, Row, V), integer(V), V >= 1, V =< N
               ->  true
               ;   refuse(id_column_outside_ids(PI, Row, N))
               ))
    ;   true
    ).

flat_index([K], _, I) :- I is K - 1.
flat_index([K1, K2], N, I) :- I is (K1 - 1) * N + (K2 - 1).

% Rows that share a key must agree on every other column (a set of
% identical rows is fine for a test; anything else is not a function of
% the key: one lookup can't answer the call).
check_functional([], _, _).
check_functional([I-R1|T], Cols, PI) :-
    (   T = [I2-R2|_], I2 == I,
        member(C, Cols), arg(C, R1, V1), arg(C, R2, V2), V1 \== V2
    ->  several(not_a_function_of_key(PI, R1, R2))
    ;   check_functional(T, Cols, PI)
    ).

% ---------------------------------------------------------------------------
% The Circuit IR case

build_case(PI, St, Case) :-
    reverse(St.ops, Ops),
    reverse(St.wires, Ws0),
    reverse(St.tables, Ts),
    dedup_wires(Ws0, Ws),
    findall(_{name:N, grid:[Lo, Hi]}, member(w(N, Lo, Hi), Ws), WDecls),
    findall(_{name:N, size:S, grid:[Lo, Hi]},
            ( member(t(N, Vals, Lo, Hi), Ts), length(Vals, S) ), TDecls),
    findall(N-0, member(w(N, _, _), Ws), WPairs),
    dict_pairs(W0, _, WPairs),
    findall(N-Vals, member(t(N, Vals, _, _), Ts), TPairs),
    dict_pairs(T0, _, TPairs),
    PI = Name/Ar,
    format(string(CName), "ptx_rows_~w_~w", [Name, Ar]),
    % Lists written by list_store ops (§10.7): their element columns are
    % kernel outputs with no wire.
    findall(LDecl,
            ( member(L, St.lists), L.pack == store,
              format(atom(LName), 'out_~d', [L.position]),
              D0 = _{name:LName, length:L.length, elements:L.elements},
              ( get_dict(fields, L, NF) -> LDecl = D0.put(fields, NF) ; LDecl = D0 ) ),
            RLists),
    reverse(RLists, LDecls),
    Decls0 = _{tables:TDecls, wires:WDecls},
    ( LDecls == [] -> Decls = Decls0 ; Decls = Decls0.put(lists, LDecls) ),
    Case = _{name:CName,
             decls:Decls,
             state0:_{tables:T0, wires:W0, status:ok},
             ops:Ops}.

% Keep the first declaration of each wire, in order (linear in the
% number of wires; unrolled recursions declare many).
dedup_wires(Ws, Out) :-
    empty_assoc(Seen),
    dedup_wires_(Ws, Seen, Out).

dedup_wires_([], _, []).
dedup_wires_([w(N, L, H)|T], Seen, Out) :-
    (   get_assoc(N, Seen, _)
    ->  dedup_wires_(T, Seen, Out)
    ;   put_assoc(N, Seen, true, Seen1),
        Out = [w(N, L, H)|R],
        dedup_wires_(T, Seen1, R)
    ).
