% array_routes.pl - choose, per predicate of a spec, how it is lowered.
%
% Two routes exist:
%   direct    array_gen.pl: a rule of array goals becomes a Python function
%             over the backend's operations (JAX or PyTorch).
%   circuit   Circuit IR (src/unifyweaver/targets/wam_circuit_*): the
%             predicate is compiled to WAM code and to the circuit that
%             steps it; the generated function evaluates that circuit.
%
%   swipl -q -g main -t halt array_routes.pl -- [--route=direct|circuit|fallback]
%         [--report=routes.json] [--circuits=circuits.json] [--allow-unrouted]
%         [--prolog-answers] spec.pl > module.py
%
% --route      direct (the default): exactly array_gen.pl, same output.
%              circuit: nothing is lowered directly.
%              fallback: direct where the direct lowering accepts the
%              rule, Circuit IR where it refuses.
%              Without the option, a fact lowering_route(R) in the spec
%              decides; without that, direct.
% --report     what each route can do with each predicate, and the route taken.
% --circuits   the circuits of the predicates routed to Circuit IR, for
%              array_runtime.Context(circuits=...).
% Without --allow-unrouted, a predicate that no permitted route can lower
% is an error (after the report is written).
% --prolog-answers also runs each routed circuit in the Prolog circuit
% evaluator (slow: tens of seconds each) and by ordinary resolution, and
% records both answers.

:- module(array_routes, [main/0]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(error)).
:- use_module(library(yall)).
:- use_module(library(http/json)).
:- use_module(array_gen, [ag_compile/2, ag_compile/3, ag_rule_name/2, ag_rule_text/3]).
:- use_module(gen_templates, [gt_render/3, gt_part/4]).
:- use_module('../../../src/unifyweaver/targets/wam_circuit_target',
              [compile_predicate_to_circuit/3, wam_circuit_run/4]).
:- use_module('../../../src/unifyweaver/targets/wam_circuit_ir',
              [cir_init_state/2, cir_set_wire/4, cir_compile_ops/3]).
:- use_module('../../../src/unifyweaver/targets/wam_circuit_json',
              [cir_decls_to_json/2, cir_state_to_json/2, cir_ops_to_json/2]).

% Facts the generator and the reference read as data. They are never
% lowered to code by either route; the report still says whether Circuit
% IR could express them.
declaration(P) :-
    memberchk(P, [setting/2, param/3, optimizer/1, learning_rate/2, train/1, signature/2, data_shape/2,
                  axis/2, index/4, tree/3, lowering_route/1, precision/2]).

main :-
    current_prolog_flag(argv, Argv0),
    ( append(_, [-- | Argv], Argv0) -> true ; Argv = Argv0 ),
    partition([A]>>sub_atom(A, 0, 2, _, --), Argv, Flags, Rest),
    (   last(Rest, File), exists_file(File) -> true ; domain_error(spec_file_argument, Argv) ),
    setup_call_cleanup(open(File, read, In), read_all(In, Clauses), close(In)),
    (   flag_value(Flags, route, R0) -> Route = R0
    ;   memberchk(lowering_route(R1), Clauses) -> Route = R1
    ;   Route = direct
    ),
    must_be(oneof([direct, circuit, fallback]), Route),
    plan(Clauses, Route, Rows, DirectRules, CircuitPreds),
    (   flag_value(Flags, report, ReportFile) -> write_report(ReportFile, File, Route, Rows) ; true ),
    findall(N, member(row(N, _, _, _, _, none), Rows), Unrouted),
    (   Unrouted == [] -> true
    ;   memberchk('--allow-unrouted', Flags)
    ->  format(user_error, 'not lowered under route ~w: ~w~n', [Route, Unrouted])
    ;   throw(error(no_route(Route, Unrouted), _))
    ),
    check_emitted_names(Rows),
    (   Route == direct
    ->  ag_compile(Clauses, Source)                 % exactly the direct generator, refusals included
    ;   module_text(Clauses, DirectRules, CircuitPreds, Rows, Route, Source),
        (   flag_value(Flags, circuits, CFile)
        ->  ( memberchk('--prolog-answers', Flags) -> Slow = true ; Slow = false ),
            write_circuits(CFile, Clauses, CircuitPreds, Slow)
        ;   CircuitPreds == [] -> true
        ;   throw(error(circuits_file_needed(CircuitPreds), _))
        )
    ),
    write(Source).

flag_value(Flags, Name, Value) :-
    format(atom(Prefix), '--~w=', [Name]),
    member(F, Flags), atom_concat(Prefix, Value, F), !.

read_all(In, Cs) :-
    read_term(In, T, []),
    (   T == end_of_file -> Cs = [] ; Cs = [T | R], read_all(In, R) ).

% ---------------------------------------------------------------------------
% What each route can do
% ---------------------------------------------------------------------------
% Rules are compared with =@= (as variants): findall/3 copies them, so == would not hold.
% A row: row(Name, Pred/Arity, Kind, Direct, Circuit, Taken)
%   Kind    rule | fact | declaration
%   Direct  yes | no(Why) | not_code      (a declaration is data to this route)
%   Circuit yes | no(Why)
%   Taken   direct | circuit | data | ignored | none

plan(Clauses, Route, Rows, DirectRules, CircuitPreds) :-
    findall(H-B, member((H :- B), Clauses), Rules),
    direct_rules(Rules, DirectRules, Refused),
    findall(P/A, ( member(C, Clauses), clause_head(C, H), functor(H, P, A) ), PIs0),
    list_to_set(PIs0, PIs),
    setup_call_cleanup(spec_module(Clauses, M),
                       maplist(circuit_try(M), PIs, CircuitResults),
                       retract_module(M, PIs)),
    pairs_keys_values(CircuitTable, PIs, CircuitResults),
    findall(Row,
            (   member(PI, PIs), memberchk(PI-CR, CircuitTable),
                ( CR = yes(_) -> Cir = yes ; CR = no(Why) -> Cir = no(Why) ),
                pred_rows(PI, Rules, DirectRules, Refused, Cir, Route, Row)
            ), Rows),
    findall(PI-Circuit,
            ( member(PI, PIs), memberchk(PI-yes(Circuit), CircuitTable),
              once(( member(row(_, PI, _, _, _, circuit), Rows) )) ),
            CircuitPreds).

clause_head((H :- _), H) :- !.
clause_head(H, H).

% the rules the direct route lowers: remove what it refuses until what is
% left lowers on its own (a rule may call another rule only if that one stays)
direct_rules(Rules, Direct, Refused) :- direct_rules(Rules, Rules, Direct, Refused).

% (not findall/3 over the rules: it would copy their variables)
direct_rules(All, Rules, Direct, Refused) :-
    partition({Rules}/[R]>>catch(ag_rule_text(Rules, R, _), error(_, _), fail), Rules, Good, Bad),
    (   Bad == [] -> Direct = Rules, Refused = []
    ;   maplist({All, Rules}/[R, R-Why]>>refusal(All, Rules, R, Why), Bad, Now),
        direct_rules(All, Good, Direct, Later),
        append(Now, Later, Refused)
    ).

refusal(All, Rules, R, Why) :-
    catch(( ag_rule_text(Rules, R, _), Why = unknown ), error(E, _), true),
    (   nonvar(Why) -> true
    ;   E = domain_error(supported_array_goal, G), ag_rule_name(G, N),
        member(H-_, All), ag_rule_name(H, N), functor(H, _, A), functor(G, _, A)
    ->  format(atom(Why), 'calls ~w, which is not lowered directly', [N])
    ;   why(E, Why)
    ).

why(domain_error(supported_array_goal, G), Why) :- !,
    functor(G, N, A), format(atom(Why), 'body goal ~w/~w is not an array goal', [N, A]).
why(E, Why) :- E =.. [F | _], term_to_atom(E, T0), sub_atom_max(T0, 90, T), format(atom(Why), '~w: ~w', [F, T]).

sub_atom_max(A, N, B) :- atom_length(A, L), ( L =< N -> B = A ; sub_atom(A, 0, N, _, B0), atom_concat(B0, '...', B) ).

pred_rows(PI, Rules, DirectRules, Refused, Cir, Route, row(Name, PI, Kind, Direct, Cir, Taken)) :-
    PI = P/A,
    findall(H-B, ( member(H-B, Rules), functor(H, P, A) ), MyRules),
    (   declaration(PI)
    ->  Kind = declaration, Name = P, Direct = not_code, Taken = data
    ;   MyRules == []
    ->  Kind = fact, Name = P,
        Direct = no('a fact that the direct generator does not read'),
        taken(Route, Direct, Cir, ignored, Taken)
    ;   member(R, MyRules), R = H-_, ag_rule_name(H, Name), Kind = rule,
        (   member(D, DirectRules), D =@= R -> Direct = yes
        ;   member(X-Why, Refused), X =@= R -> Direct = no(Why)
        ;   Direct = no('unknown')
        ),
        % Circuit IR lowers a whole predicate, so one clause of several is not a unit it can take
        taken(Route, Direct, Cir, none, Taken)
    ).

taken(direct, yes, _, _, direct) :- !.
taken(direct, _, _, Else, Else) :- !.
taken(circuit, _, yes, _, circuit) :- !.
taken(circuit, _, _, _, none) :- !.
taken(fallback, yes, _, _, direct) :- !.
taken(fallback, _, yes, _, circuit) :- !.
taken(fallback, _, _, _, none).

% ---------------------------------------------------------------------------
% Circuit IR
% ---------------------------------------------------------------------------

spec_module(Clauses, M) :-
    gensym(routes_spec_, M),
    forall(member(C, Clauses),
           ( clause_head(C, H), functor(H, P, A), dynamic(M:P/A), assertz(M:C) )).

retract_module(M, PIs) :- forall(member(P/A, PIs), ( functor(H, P, A), retractall(M:H) )).

circuit_try(M, PI, Result) :-
    with_output_to(string(_),
        catch(quietly(( compile_predicate_to_circuit(PI, [module(M)], C) -> R0 = yes(C)
                      ; R0 = no('a body goal has no clauses in the spec (an array goal is a built-in to Circuit IR)') )),
              error(E, _), ( circuit_why(E, W), R0 = no(W) ))),
    Result = R0.

quietly(Goal) :-
    setup_call_cleanup(( open_null_stream(Null), stream_property(Err, alias(user_error)),
                         set_stream(Null, alias(user_error)) ),
                       Goal,
                       ( set_stream(Err, alias(user_error)), close(Null) )).

circuit_why(wam_circuit_unsupported(I, _), Why) :- !,
    functor(I, N, _),
    (   memberchk(N, [switch_on_constant, switch_on_structure, switch_on_term, try_me_else, retry_me_else, trust_me])
    ->  Why = 'more than one clause (choice points and indexing are not built: milestone M2d)'
    ;   N == builtin_call, arg(1, I, B)
    ->  format(atom(Why), 'built-in ~w (built-ins and arithmetic are not built: milestone M3)', [B])
    ;   format(atom(Why), 'instruction ~w is not supported', [N])
    ).
circuit_why(E, Why) :- why(E, Why).

% The most general query of a routed predicate, ready to run: the state
% wam_circuit_run/4 builds before it steps (its two helpers are not
% exported, so they are called in their module), and what is needed to
% read the answer back out of the final state.
circuit_case(P/A, Circuit, _{ arity: A, case: Case, cells: Cells, constants: ConstJson, functors: FunJson }) :-
    length(Args, A),
    Decls = Circuit.decls,
    cir_init_state(Decls, S0),
    cir_set_wire(S0, mode_read, 1, S1),
    wam_circuit_target:circuit_functors(Circuit, F0),
    wam_circuit_target:load_args(Args, 0, 0, [], Circuit.constants, Consts, F0, Functors,
                                 Circuit.config.heap_size, S1, S2, Cells),
    S2k = S2.put(deref_k, Circuit.config.deref_k),
    wam_circuit_target:install_code(Circuit, Functors, S2k, S3),
    cir_compile_ops(Decls, Circuit.ops, Compiled),
    cir_decls_to_json(Decls, DJ), cir_state_to_json(S3, SJ), cir_ops_to_json(Compiled, OJ),
    atom_string(P, NameS),
    Case = _{ name: NameS, mode: "step", decls: DJ, state0: SJ, ops: OJ, max_steps: Circuit.max_steps },
    maplist([C-Id, [T, Id]]>>constant_text(C, T), Consts, ConstJson),
    maplist([N/Ar-Id, [NS, Ar, Id]]>>atom_string(N, NS), Functors, FunJson).

% the table stores a constant as its quoted text (so 'a b' and "a b" differ); answers are compared unquoted
constant_text(C, T) :-
    (   atom(C), catch(term_to_atom(X, C), _, fail), atomic(X) -> format(string(T), '~w', [X])
    ;   format(string(T), '~w', [C])
    ).

write_circuits(File, Clauses, CircuitPreds, Slow) :-
    spec_module(Clauses, M),
    findall(Name-Entry,
            (   member(P/A-Circuit, CircuitPreds),
                circuit_case(P/A, Circuit, E0),
                Name = P,
                (   Slow == true
                ->  length(Args, A), wam_circuit_run(Circuit, Args, Status, Answer),
                    answer_text(Answer, AT),
                    length(Plain, A), Goal =.. [P | Plain],          % and by ordinary resolution
                    ( once(M:Goal) -> answer_text(Plain, PT) ; PT = "fails" ),
                    Entry = E0.put(_{ prolog_circuit_status: Status, prolog_circuit_answer: AT, prolog_answer: PT })
                ;   Entry = E0
                )
            ), Pairs),
    dict_pairs(Dict, _, Pairs),
    setup_call_cleanup(open(File, write, Out), json_write_dict(Out, Dict, [width(0)]), close(Out)).

% an answer as text: variables named A, B, ... in order of first occurrence, nothing quoted
answer_text(Answer, Text) :-
    copy_term(Answer, C), numbervars(C, 0, _),
    format(string(Text), '~W', [C, [numbervars(true), quoted(false), spacing(standard)]]).

% ---------------------------------------------------------------------------
% The module
% ---------------------------------------------------------------------------

% The plan tells predicates apart by name and arity; Python tells functions
% apart by name alone, and keeps the last definition. Two predicates that
% would both be emitted under one name (scaled/2 lowered directly and
% scaled/1 through Circuit IR, say) are refused here, before anything is
% written: the second would silently replace the first, and every caller
% of the first would call the wrong function. ROUTES is keyed by the same
% names, so it has the same limit.
check_emitted_names(Rows) :-
    findall(N-PI, ( member(row(N, PI, _, _, _, Taken), Rows), memberchk(Taken, [direct, circuit]) ), Emitted),
    (   member(N-PI1, Emitted), member(N-PI2, Emitted), PI1 @< PI2
    ->  throw(error(duplicate_generated_name(N, PI1, PI2), _))
    ;   true
    ).

:- multifile prolog:message//1.
prolog:message(error(duplicate_generated_name(N, PI1, PI2), _)) -->
    [ 'two predicates would both be generated as the Python function ~w: ~w and ~w. '-[N, PI1, PI2],
      'Rename one of them; the second definition would replace the first.' ].

module_text(Clauses, DirectRules, CircuitPreds, Rows, Route, Source) :-
    % the direct part: the spec without the rules the direct route does not lower here
    ( Route == circuit -> Keep = [] ; Keep = DirectRules ),
    findall(N, ( member(H-_, Keep), ag_rule_name(H, N) ), KeptNames),
    exclude({Keep, KeptNames}/[C]>>(   C = (H :- B) -> \+ ( member(K, Keep), K =@= H-B )
                                   ;   C = signature(N, _) -> \+ memberchk(N, KeptNames)
                                   ;   C = train(N) -> \+ memberchk(N, KeptNames)
                                   ), Clauses, Reduced),
    ag_compile(Clauses, Reduced, Direct),
    findall(T, ( member(row(N, _, _, _, _, Taken), Rows), memberchk(Taken, [direct, circuit]),
                 gt_part(array_routes, route, [name=N, route=Taken], T) ), RouteLines),
    findall(T, ( member(P/A-_, CircuitPreds),
                 gt_part(array_routes, circuit_function, [name=P, arity=A], T) ), Functions),
    atomics_to_string(RouteLines, RoutesT), atomics_to_string(Functions, FunctionsT),
    gt_part(array_routes, section, [route=Route, routes=RoutesT, functions=FunctionsT], Section),
    string_concat(Direct, Section, Source).

% ---------------------------------------------------------------------------
% The report
% ---------------------------------------------------------------------------

write_report(File, Spec, Route, Rows) :-
    maplist([row(N, P/A, Kind, D, C, T), J]>>(
                format(string(PS), '~w/~w', [P, A]),
                cap(D, DY, DW), cap(C, CY, CW),
                J = _{ name: N, predicate: PS, kind: Kind, direct: DY, direct_reason: DW,
                       circuit: CY, circuit_reason: CW, route: T } ), Rows, Js),
    setup_call_cleanup(open(File, write, Out),
                       json_write_dict(Out, _{ spec: Spec, setting: Route, predicates: Js }, [width(0)]),
                       close(Out)).

cap(yes, "yes", "").
cap(not_code, "data", "").
cap(no(W), "no", S) :- format(string(S), '~w', [W]).
