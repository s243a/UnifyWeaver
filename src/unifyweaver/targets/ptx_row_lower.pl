:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% ptx_row_lower.pl - compile a classified predicate body to a Circuit IR
% row circuit (slices 2 and 3 of docs/proposals/PTX_PREDICATE_BODIES.md).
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
%
% Keys (S1) are declared ID inputs, or values read from a table column
% declared to hold IDs (`:- ptx_table(parent/2, [key([1]), ids([2])])`),
% whose values are checked in 1..N when the table is built (slice 3).
% `:- ptx_tree(root/1, parent/2)` adds the load check that those facts
% form one tree (the addendum's valid_tree/0, ptx_fact_load.pl).
%
% Refused here (later slices): aggregates (S5), keys that are neither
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
    ptx_row_id_domain/4        % +Program, +Tables, +Options, -N
]).

:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module(library(pairs)).
:- use_module(library(assoc)).
:- use_module(library(yall)).
:- use_module(ptx_body_shape).
:- use_module(ptx_fact_load).

fp32_exact_max(16777216).

% ---------------------------------------------------------------------------
% Entry point

%% ptx_row_lower(+PI, +Program, +Facts, +Options, -Export)
%  Options: ids(N), the ID domain 1..N (see ptx_row_id_domain/4);
%  max_depth(K) for a named tree_distance/3 (default: the program's
%  ptx_bound(anc/2, max_depth(K))).
%
%  ID inputs are declared: `:- ptx_id_inputs(near/4, [1, 2]).` names the
%  head inputs that are IDs. Only those may reach a table key or a named
%  callee. The host op checks them before anything runs: the first one
%  outside 1..N makes the row bad(its position) ([dot] on #4528).
ptx_row_lower(PI, Program, Facts, Options, Export) :-
    must_be(list, Options),
    ptx_body_shape(PI, Program, Report),
    (   Report.verdict == lowerable
    ->  true
    ;   refuse(classifier(Report.verdict))
    ),
    ptx_load_facts(Report, Program, Facts, Loaded0),
    named_obligations(Report, Program, NamedObls),
    findall(load_check(tree(RP, PP)), member((:- ptx_tree(RP, PP)), Program), TreeObls),
    append(NamedObls, TreeObls, ExtraObls),
    ptx_check_obligations(ExtraObls, Loaded0.tables),
    append(Loaded0.checked, ExtraObls, Checked0),
    sort(Checked0, Checked),
    ptx_row_id_domain(Program, Loaded0.tables, Options, N),
    id_inputs(PI, Report.mode, Program, N, IdPos),
    Ctx = ctx{program:Program, tables:Loaded0.tables, n:N,
              named:Named, options:Options, id_inputs:IdPos},
    findall(P, member((:- ptx_named(P)), Program), Named),
    once(compile_top(PI, Report.mode, Ctx, Export0)),
    maplist(term_text, Checked, CheckedText),
    ( N == none -> NJ = null ; NJ = N ),
    Export = Export0.put(_{checked:CheckedText, ids:NJ, id_inputs:IdPos}).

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

term_text(T, S) :- format(string(S), "~q", [T]).

% ---------------------------------------------------------------------------
% Compile state: a dict threaded through the compiler.
%   n       wire counter
%   ops     emitted ops (reversed)
%   wires   declared wires w(Name, Lo, Hi) (reversed)
%   tables  t(Name, Values, Lo, Hi) (reversed)
%   tabkey  (PI-Key)-tab(Present, Cols) cache
%   priors  prior launches (in order)

%   cse     assoc Kind-Op -> wire: an op already emitted with the same
%           inputs is reused (all ops are pure; tables are read-only).
%           Unrolled recursions repeat many masks, tests and validity
%           checks, so this keeps the kernel smaller (slice 3).

init_state(st{n:0, ops:[], wires:[], tables:[], tabkey:[], priors:[], cse:C}) :-
    empty_assoc(C).

fresh(Prefix, Lo, Hi, W, St0, St) :-
    N is St0.n + 1,
    format(atom(W), '~w~d', [Prefix, N]),
    St = St0.put(_{n:N, wires:[w(W, Lo, Hi)|St0.wires]}).

declare(W, Lo, Hi, St0, St) :-
    St = St0.put(wires, [w(W, Lo, Hi)|St0.wires]).

emit(Op, St0, St) :- St = St0.put(ops, [Op|St0.ops]).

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
    ->  Out = Out0, St = St0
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
    (   var(T) -> env_get(Env, T, W, _)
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
    (   Cls = [H-B], H =.. [_|HArgs], distinct_vars(HArgs)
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
        goal(Rest, R0, Ctx, [PI-0], Env1, Env2, Ok, Fs, Bs, St4, St5)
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
    emit(_{op:affine, out:incomplete, bias:IBias, terms:ITerms}, St7a, St8),
    foldl(top_output(Args, Env2, Ok), OutPos, []-St8, OutWires0-St9),
    reverse(OutWires0, OutWires),
    append(OutWires, [bad], KOut),
    append(InWires, PriorWires, KIn),
    build_case(PI, St9, Case),
    maplist(mode_text, Mode, ModeText),
    term_text(PI, PIText),
    Export = _{predicate:PIText, mode:ModeText, inputs:KIn, outputs:KOut,
               head_inputs:InPos, head_outputs:OutPos, priors:PInfos,
               case:Case}.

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

top_output(Args, Env, Ok, I, Ws-St0, [W|Ws]-St) :-
    nth1(I, Args, V),
    (   env_get(Env, V, X, _) -> true ; refuse(output_not_bound(I)) ),
    format(atom(W), 'out_~d', [I]),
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
    foldl(masked_term, OWs, []-St0, Ts-St1),
    sum(Ts, 0, Out, value, St1, St),
    env_put(Env0, V, Out, Pos, Env).

masked_term(O-W, Ts-St0, [M-1|Ts]-St) :- mask(O, W, M, St0, St).

% chain(+Clauses, +Args, +R, ...) -> Results res(Ok, Env), bad terms, and
% the fail wires of the last clause.
chain([C|Cs], Args, R, Ctx, Stack, Env0, [res(Ok, E1)|Rs], Bs0, Bs, St0, St, LastF) :-
    C = H-B,
    H =.. [_|HArgs],
    head_goals(Args, HArgs, Env0, HGs, PendOut),
    clause_goal(HGs, B, G0),
    goal(G0, R, Ctx, Stack, Env0, E0, Ok0, F, B1, St0, St1),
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
    goal(G, R, Ctx, Stack, Env, _, GOk, GF, Bs, St0, St1),
    bool_sum(GF, Ok, St1, St).
goal(once(G), R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :- !,
    goal(G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St).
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
goal(aggregate_all(_, _, _), _, _, _, _, _, _, _, _, _, _) :- !,
    refuse(not_in_this_slice(aggregate)).
goal(G, R, Ctx, Stack, Env0, Env, Ok, Fs, Bs, St0, St) :-
    callable(G),
    functor(G, N, A),
    (   memberchk(N/A, Ctx.named)
    ->  refuse(prior_launch_not_leading(N/A))
    ;   memberchk(N/A-Rows, Ctx.tables)
    ->  lookup(G, N/A, Rows, R, Ctx, Env0, Env, Ok, Fs, Bs, St0, St)
    ;   memberchk(N/A-Level, Stack)          % the innermost frame of N/A
    ->  rec_bound(N/A, Ctx, K),
        Level1 is Level + 1,
        (   Level1 =< K
        ->  pred_clauses(Ctx, N/A, Cls),
            call_clauses(G, Cls, R, Ctx, [N/A-Level1|Stack], Env0, Env, Ok, Fs, Bs, St0, St)
        ;   past_bound(G, R, Env0, Env, Ok, Fs, Bs), St = St0
        )
    ;   pred_clauses(Ctx, N/A, Cls), Cls \== []
    ->  call_clauses(G, Cls, R, Ctx, [N/A-0|Stack], Env0, Env, Ok, Fs, Bs, St0, St)
    ;   refuse(no_primitive(N/A))
    ).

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
    goal(C, R, Ctx, Stack, Env0, EnvC, COk, CF, CB, St0, St1),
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
    (   EOk == 0 -> Env = EnvT, St = St0
    ;   TOk == 0 -> Env = EnvE, St = St0
    ;   new_vars(Env0, EnvT, NT),
        include(env_bound(EnvE), NT, Both),
        foldl(merge_var(TOk-EnvT, EOk-EnvE), Both, Env0-St0, Env-St)
    ).

new_vars(Env0, Env, Vs) :-
    pairs_keys(Env, Ks),
    include(unbound_var(Env0), Ks, Vs0),
    unique_vars(Vs0, Vs).

merge_var(TOk-EnvT, EOk-EnvE, V, Env0-St0, Env-St) :-
    env_get(EnvT, V, WT, PT),
    env_get(EnvE, V, WE, PE),
    (   WT == WE
    ->  W = WT, St = St0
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
    (   env_get(Env, V, W0, _) -> true ; refuse(unbound_in_arithmetic(V)) ),
    mask(R, W0, W, St0, St).
expr(N, _, _, N, St, St) :- integer(N), !, exact_const(N).
expr(N, _, _, _, _, _) :- number(N), !, refuse(not_exact(N)).
expr(A + B, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    sum([WA-1, WB-1], 0, W, value, S2, St).
expr(A - B, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    sum([WA-1, WB-(-1)], 0, W, value, S2, St).
expr(-A, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1),
    sum([WA-(-1)], 0, W, value, S1, St).
expr(+A, R, Env, W, St0, St) :- !,
    expr(A, R, Env, W, St0, St).
expr(A * B, R, Env, W, St0, St) :- !,
    expr(A, R, Env, WA, St0, S1), expr(B, R, Env, WB, S1, S2),
    product(WA, WB, W, S2, St).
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
% Lookups (S1)

lookup(G, PI, Rows, R, Ctx, Env0, Env, Ok, Fs, Bs, St0, St) :-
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
    table_for(PI, Key, Cols, Rows, N, Ctx.program, tab(Present, ColTabs), S4, S5),
    read_table(Present, Idx, Pres, S5, S6),
    id_columns(PI, Ctx, IdCols),
    foldl(col_read(Args, Env0, Idx, ColTabs, IdCols), Cols, Env0-[]-S6, Env-Eqs-S7),
    b_and_list([Live, Pres|Eqs], Ok, S7, S8),
    b_minus(Live, Ok, F, S8, St),
    Fs = [F].

key_arg(Args, Env, N, PI, P, W, Valid, Pos) :-
    nth1(P, Args, A),
    (   integer(A)
    ->  (   A >= 1, A =< N -> W = A, Valid = 1, Pos = none
        ;   refuse(constant_key_outside_ids(PI, A))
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

read_table(none, _, 1, St, St) :- !.
read_table(T, Idx, Out, St0, St) :-
    op_wire(value, _{op:index_read, table:T, index:Idx}, Out, St0, St).

% The columns of a table declared to hold IDs (`ids(Ps)` in ptx_table/2).
id_columns(PI, Ctx, Cols) :-
    (   member((:- ptx_table(PI, Opts)), Ctx.program), memberchk(ids(Cols), Opts)
    ->  true
    ;   Cols = []
    ).

col_read(Args, Env0, Idx, ColTabs, IdCols, C, Env-Eqs-St0, Env1-Eqs1-St) :-
    memberchk(C-T, ColTabs),
    read_table(T, Idx, Val, St0, St1),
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
table_for(PI, Key, Cols, Rows, N, Program, Tab, St0, St) :-
    (   memberchk((PI-Key)-Tab, St0.tabkey)
    ->  St = St0
    ;   length(Key, KL),
        Size is N ** KL,
        build_table(Rows, Key, Cols, N, Size, PI, PVals, ColVals),
        check_id_columns(Program, PI, Rows, N),
        PI = Name/Ar,
        atomic_list_concat(Key, '_', KT),
        format(atom(Base), 't_~w_~w_k~w', [Name, Ar, KT]),
        format(atom(PT), '~w_present', [Base]),
        add_table(PT, PVals, St0, S1),
        foldl(add_col(Base), ColVals, ColTabs, S1, S2),
        Tab = tab(PT, ColTabs),
        St = S2.put(tabkey, [(PI-Key)-Tab|S2.tabkey])
    ).

add_col(Base, C-Vals, C-T, St0, St) :-
    format(atom(T), '~w_c~d', [Base, C]),
    add_table(T, Vals, St0, St).

add_table(Name, Vals, St0, St) :-
    min_list([0|Vals], Lo),
    max_list([0|Vals], Hi),
    St = St0.put(tables, [t(Name, Vals, Lo, Hi)|St0.tables]).

build_table(Rows, Key, Cols, N, Size, PI, PVals, ColVals) :-
    findall(Idx-Row,
            ( member(Row, Rows), Row =.. [_|As],
              maplist(arg_of(As), Key, KVs),
              (   forall(member(V, KVs), (integer(V), V >= 1, V =< N))
              ->  true
              ;   refuse(key_outside_ids(PI, Row, N))
              ),
              flat_index(KVs, N, Idx) ),
            IRs0),
    msort(IRs0, IRs),
    check_functional(IRs, Cols, PI),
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
% the key, and the classifier would have refused it).
check_functional([], _, _).
check_functional([I-R1|T], Cols, PI) :-
    (   T = [I2-R2|_], I2 == I,
        member(C, Cols), arg(C, R1, V1), arg(C, R2, V2), V1 \== V2
    ->  refuse(not_a_function_of_key(PI, R1, R2))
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
    Case = _{name:CName,
             decls:_{tables:TDecls, wires:WDecls},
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
