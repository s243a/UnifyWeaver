:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% purity_certificate.pl — Shared purity / order-independence verdicts
%
% Target-agnostic module that produces certificates of the form
%
%     purity_cert(Verdict, Proof, Confidence, Reasons)
%
% where:
%   Verdict    = pure | impure(ReasonList) | unknown
%   Proof      = declared | analyzed(Strategy) | certified(Source) | inferred
%   Confidence = float in [0.0, 1.0]
%   Reasons    = list of atom   (culprits for impure, evidence for pure)
%
% See docs/design/PURITY_CERTIFICATE_{PROPOSAL,SPECIFICATION,IMPLEMENTATION_PLAN}.md
% for the full design. This file is the Phase P1 deliverable:
%   - Certificate shape and public API.
%   - Two producers: user annotations (highest priority) and
%     builtin blacklist.
%   - Registration API for future producers (kernel registry in P3,
%     whitelist absorption in P2).
%   - Merge API for multi-producer resolution.
%
% Intentionally NOT in Phase P1:
%   - Whitelist strategy absorption (Phase P2).
%   - Kernel registry producer (Phase P3).
%   - Haskell WAM ParTryMeElse wiring (Phase P4).
%   - JSON serialization (Phase P5).
%
% Back-compat: clause_body_analysis:is_pure_goal/1 and
% is_order_independent/2 become thin wrappers that call this module
% internally. External callers see identical behavior.

:- module(purity_certificate, [
    % Core data shape — exported as a documentation marker, not a
    % predicate (purity_cert/4 terms are constructed positionally).
    purity_cert_shape/0,

    % Primary producer API
    analyze_goal_purity/2,            % +Goal, -Cert
    analyze_predicate_purity/2,       % +PredIndicator, -Cert
    analyze_clause_purity/2,          % +Head-Body, -Cert

    % Convenience predicates
    is_certified_pure/1,              % +PredIndicator
    is_certified_impure/2,            % +PredIndicator, -Reasons
    purity_confidence/2,              % +PredIndicator, -Confidence
    cut_prunes_clauses/1,             % +PredIndicator
    clauses_keep_order/2,             % +TargetName, +PredIndicator
    name_effects/2,                   % +Name/Arity, -Effects
    may_have_effect/1,                % +Name/Arity
    open_effects/3,                   % +Name/Arity, +CalledName/Arity, -Effects
    goal_shows_no_effect/1,           % +Goal

    % Multi-producer resolution
    merge_certificates/2,             % +CertList, -Merged

    % Producer registration (extension point for P2, P3)
    register_purity_producer/2,       % +ProducerSpec, +Priority
    registered_producers/1,           % -ProducerSpecs (sorted by priority desc)

    % Built-in impurity catalogue — exposed so other modules can extend
    impurity_class/2,                 % ?Goal, ?ReasonAtom

    % Strict whitelist (for tail-recursion transformation and other
    % consumers that refuse to trust the permissive blacklist).
    pure_builtin/1,                   % ?Functor/Arity
    is_whitelist_pure_goal/1,         % +Goal

    % Contradiction detection — runs every producer and reports any
    % disagreement between a higher-priority `pure` verdict and a
    % lower-priority `impure` verdict. Pure (no side effects by
    % default); callers decide how loud to be about findings.
    check_purity_contradictions/2,    % +PredIndicator, -Contradictions
    warn_purity_contradictions/1,     % +PredIndicator — prints to user_error

    % Phase P5: JSON serialization for cross-language interop
    cert_to_json/2,                   % +Cert, -JsonDict
    cert_to_json/3,                   % +Cert, +Metadata, -JsonDict
    cert_from_json/2                  % +JsonDict, -Cert
]).

:- use_module(library(lists)).

% ============================================================================
% CERTIFICATE SHAPE (documentation marker)
% ============================================================================

%% purity_cert_shape
%  Always true. Documents the compound term shape used throughout:
%
%      purity_cert(Verdict, Proof, Confidence, Reasons)
%
%  Defining a predicate for "this shape exists" lets ?- help/1 find
%  the documentation even though the term is constructed positionally.
purity_cert_shape.

% ============================================================================
% PRODUCER REGISTRY
% ============================================================================

:- dynamic producer_registration/3.
% producer_registration(Name, Priority, Analyzer)
%   Name     — atom identifying the producer
%   Priority — integer; higher = checked first
%   Analyzer — pred:(+Subject, +SubjectKind, -Cert)
%     SubjectKind = goal | clause | predicate

%% cut_prunes_clauses(+PredIndicator) is semidet.
%  A clause before the last one has a cut of its own. Such a predicate can be
%  pure, but its clauses are not independent: whether a later clause may answer
%  depends on whether the cut ran. Targets that run the clauses of a pure
%  predicate in parallel have to run this one in order. A cut in the last
%  clause has no later clause to stop.
cut_prunes_clauses(PredIndicator) :-
    (   PredIndicator = Module:Pred/Arity
    ->  true
    ;   PredIndicator = Pred/Arity, Module = user
    ),
    functor(Head, Pred, Arity),
    findall(Body, catch(clause(Module:Head, Body), _, fail), Bodies),
    append(Earlier, [_Last], Bodies),
    member(Body, Earlier),
    has_clause_cut(Body),
    !.

% A cut whose scope is the clause: a conjunct, or in an arm of a disjunction
% or an if-then-else. In a condition, \+, findall/3 and the like it is local.
has_clause_cut(Goal) :- var(Goal), !, fail.
has_clause_cut(!).
has_clause_cut(_:Goal) :- has_clause_cut(Goal).
has_clause_cut((A, B)) :- ( has_clause_cut(A) -> true ; has_clause_cut(B) ).
has_clause_cut((A ; B)) :- ( has_clause_cut(A) -> true ; has_clause_cut(B) ).
has_clause_cut((_ -> Then)) :- has_clause_cut(Then).
has_clause_cut((_ *-> Then)) :- has_clause_cut(Then).

%% clauses_keep_order(+TargetName, +PredIndicator) is semidet.
%  A target that is about to run the clauses in parallel must not: a cut in one
%  clause can stop a later one, or a clause has a side effect, or may have one.
%  A declaration by the user settles what nobody can tell, but not what the
%  clauses show: then the clauses run in order, and a message says so.
%
%  Name/Arity without a module stands for every predicate of that name in the
%  program, because the caller does not know which one it has.
clauses_keep_order(TargetName, PredIndicator) :-
    (   PredIndicator = _:_
    ->  Indicators = [PredIndicator]
    ;   program_definitions(PredIndicator, Modules),
        findall(M:PredIndicator, member(M, Modules), Indicators)
    ),
    (   declared_independent(PredIndicator) -> Declared = true ; Declared = false ),
    member(Indicator, Indicators),
    clauses_need_order(Indicator, Declared, Why),
    !,
    (   Declared == true
    ->  format(user_error, '[~w] ~w is declared parallel, but ~w: its clauses run in order.~n',
               [TargetName, PredIndicator, Why])
    ;   true
    ).

clauses_need_order(Indicator, _, 'a cut in one clause can stop a later one') :-
    cut_prunes_clauses(Indicator).
clauses_need_order(Indicator, Declared, Why) :-
    clauses_effects(Indicator, Effects),
    (   memberchk(impure(_), Effects)
    ->  Why = 'a clause has a side effect'
    ;   Effects = [_|_], Declared == false,
        \+ analyze_predicate_purity(Indicator, purity_cert(pure, _, _, _))
    ->  Why = 'a clause may have a side effect'
    ).

declared_independent(Module:PI) :- !, has_annotation(Module:PI, parallel).
declared_independent(PI) :- has_annotation(user:PI, parallel).

%% clauses_effects(+Module:Name/Arity, -Effects)
%  What the clauses of the predicate may do, whatever a declaration says.
clauses_effects(Module:Name/Arity, Effects) :-
    functor(Goal, Name, Arity),
    (   clauses_of_goal(Module, Goal, Indicator, Bodies)
    ->  findall(todo(M, B, strict), member(M:B, Bodies), Todo),
        effects_walk(Todo, [strict-Indicator], Effects0, []),
        sort(Effects0, Effects)
    ;   Effects = []
    ).

%% program_definitions(+Name/Arity, -Modules)
%  The modules of the program that define such a predicate, facts included. The
%  system, the libraries and UnifyWeaver itself are not the program.
program_definitions(Name/Arity, Modules) :-
    functor(Head, Name, Arity),
    findall(M, ( current_predicate(M:Name/Arity),
                 \+ predicate_property(M:Head, imported_from(_)),
                 program_module(M) ), Modules0),
    sort(Modules0, Modules).

program_module(Module) :-
    \+ ( module_property(Module, class(Class)), memberchk(Class, [system, library]) ),
    \+ ( module_property(Module, file(File)), own_sources(Dir), sub_atom(File, 0, _, _, Dir) ).

:- dynamic own_sources/1.
:- prolog_load_context(directory, Core),
   file_directory_name(Core, Sources),
   atom_concat(Sources, '/', Dir),
   retractall(own_sources(_)),
   assertz(own_sources(Dir)).

%% register_purity_producer(+ProducerSpec, +Priority)
%  Register a producer. Idempotent — re-registering with the same
%  Name replaces the old entry.
%
%  ProducerSpec = purity_producer(Name, Analyzer, SupportedKinds)
register_purity_producer(purity_producer(Name, Analyzer, _SupportedKinds), Priority) :-
    retractall(producer_registration(Name, _, _)),
    assertz(producer_registration(Name, Priority, Analyzer)).

%% registered_producers(-Specs)
%  Return registered producers sorted by priority descending.
registered_producers(Specs) :-
    findall(Priority-Name-Analyzer,
            producer_registration(Name, Priority, Analyzer),
            Raw),
    sort(0, @>=, Raw, Sorted),
    maplist([P-N-A, producer_spec(N, P, A)]>>true, Sorted, Specs).

% ============================================================================
% PUBLIC API
% ============================================================================

%% analyze_goal_purity(+Goal, -Cert)
%  Certify a single goal. Walks producers in priority order. First
%  producer that returns a non-unknown verdict wins. If none match,
%  returns unknown.
analyze_goal_purity(Goal, Cert) :-
    registered_producers(Specs),
    first_matching_cert(Specs, Goal, goal, Cert0),
    !,
    Cert = Cert0.
analyze_goal_purity(_, purity_cert(unknown, inferred, 0.0, [no_producer_matched])).

%% analyze_predicate_purity(+PredIndicator, -Cert)
%  Certify a predicate by analyzing its clauses. PredIndicator is
%  Module:Name/Arity or bare Name/Arity (user: is assumed).
%
%  Resolution order (per spec §2.1):
%    1. User annotation (:- parallel/1 or :- order_independent/1) → declared
%    2. (Phase P3) Kernel registry membership → certified(kernel_registry)
%    3. Clause-body analysis over every clause → analyzed(clause_walk)
%    4. Otherwise → unknown
analyze_predicate_purity(PredIndicator, Cert) :-
    normalize_pred_indicator(PredIndicator, Normalized),
    registered_producers(Specs),
    first_matching_cert(Specs, Normalized, predicate, Cert0),
    !,
    Cert = Cert0.
analyze_predicate_purity(_, purity_cert(unknown, inferred, 0.0, [no_producer_matched])).

%% name_effects(+Name/Arity, -Effects)
%  What a call in compiled code may do, where only the name and the number of
%  arguments are left: the effects (see goal_effects/2) of every predicate of
%  that name in the program, or of the builtin. A goal that takes a goal, such
%  as call/1 or \+, is unknown. [] means that it does nothing else than bind
%  its arguments, fail or leave alternatives.
name_effects(Name/Arity, Effects) :-
    functor(Goal, Name, Arity),
    program_definitions(Name/Arity, Modules),
    (   Modules == []
    ->  goal_effects(Goal, Effects)
    ;   findall(E, ( member(M, Modules), goal_effects(M:Goal, Es), member(E, Es) ), Effects0),
        sort(Effects0, Effects)
    ).

may_have_effect(PredIndicator) :-
    name_effects(PredIndicator, [_|_]).

%% goal_shows_no_effect(+Goal) is semidet.
%  Goal is pure, or the only thing in the way is a predicate that is not known
%  here. For a target that runs independent goals side by side and gets their
%  predicates from elsewhere (clause_body_analysis:is_pure_goal/1). It is not
%  enough to run the clauses of a predicate in parallel.
goal_shows_no_effect(Goal) :-
    (   analyze_goal_purity(Goal, purity_cert(pure, _, _, _))
    ->  true
    ;   goal_effects(Goal, Effects),
        forall(member(E, Effects),
               ( E = unknown(not_known(F/A)), functor(G, F, A),
                 \+ predicate_property(system:G, defined) ))
    ).

%% open_effects(+Name/Arity, +Called, -Effects)
%  What a call of Called in the compiled code of Name/Arity may do, after what
%  is known about Name/Arity. A visible effect stays.
%    - The user declared Name/Arity: that settles everything unknown.
%    - Every predicate of that name in the program is certified pure: that only
%      settles which goal a call/1, a catch/3 or the like gets, because the goal
%      is what the code has lost. A called name that is not known stays unknown:
%      the certificate has seen other code, or it would not be pure.
open_effects(PredIndicator, Called, Effects) :-
    name_effects(Called, Effects0),
    (   Effects0 = [_|_],
        \+ memberchk(impure(_), Effects0),
        (   declared_independent(PredIndicator)
        ->  true
        ;   takes_goal(Called),
            certified_by_source(PredIndicator)
        )
    ->  Effects = []
    ;   Effects = Effects0
    ).

takes_goal(Name/Arity) :-
    program_definitions(Name/Arity, []),
    functor(Goal, Name, Arity),
    ( Goal = _^_ -> true ; goal_arguments(Goal, _) ).

certified_by_source(PredIndicator) :-
    program_definitions(PredIndicator, Modules),
    Modules = [_|_],
    forall(member(M, Modules),
           analyze_predicate_purity(M:PredIndicator, purity_cert(pure, _, _, _))).

%% analyze_clause_purity(+Head-Body, -Cert)
%  Certify a single clause. Body-level — walks goals, aggregates
%  verdicts. Used internally by clause_walk_analyzer.
analyze_clause_purity(Head-Body, Cert) :-
    normalize_body_goals(Body, Goals),
    maplist(analyze_goal_purity, Goals, GoalCerts),
    all_of_certs(GoalCerts, Cert),
    _ = Head. % suppress unused-var warning; Head kept for future extensions

%% all_of_certs(+Certs, -Cert)
%  The verdict on something that runs all of what Certs are about: the goals of
%  a clause, the clauses of a predicate. One impure part makes it impure, and
%  one that nobody knows makes it unknown. merge_certificates/2 is for several
%  opinions on the same thing.
all_of_certs(Certs, Cert) :-
    (   memberchk(purity_cert(impure(_), _, _, _), Certs)
    ->  aggregate_impure_reasons(Certs, Reasons),
        Cert = purity_cert(impure(Reasons), analyzed(clause_walk), 0.9, Reasons)
    ;   memberchk(purity_cert(unknown, _, _, _), Certs)
    ->  collect_unknown_reasons(Certs, Reasons),
        Cert = purity_cert(unknown, analyzed(clause_walk), 0.5, Reasons)
    ;   Cert = purity_cert(pure, analyzed(clause_walk), 0.9, [blacklist_clean])
    ).

% ----- first_matching_cert -----
first_matching_cert([producer_spec(_Name, _Pri, Analyzer)|Rest], Subject, Kind, Cert) :-
    ( catch(call(Analyzer, Subject, Kind, Try), _, fail),
      Try \= purity_cert(unknown, _, _, _)
    -> Cert = Try
    ;  first_matching_cert(Rest, Subject, Kind, Cert)
    ).
first_matching_cert([], _, _, purity_cert(unknown, inferred, 0.0, [no_producer_matched])).

% ============================================================================
% CONVENIENCE PREDICATES
% ============================================================================

is_certified_pure(PredIndicator) :-
    analyze_predicate_purity(PredIndicator,
                             purity_cert(pure, _, _, _)).

is_certified_impure(PredIndicator, Reasons) :-
    analyze_predicate_purity(PredIndicator,
                             purity_cert(impure(Reasons), _, _, _)).

purity_confidence(PredIndicator, Confidence) :-
    analyze_predicate_purity(PredIndicator,
                             purity_cert(_, _, Confidence, _)).

% ============================================================================
% CONTRADICTION DETECTION
% ============================================================================

%% check_purity_contradictions(+PredIndicator, -Contradictions)
%  Runs every registered producer (not just first-match) and reports
%  disagreement. A contradiction is emitted when a higher-priority
%  producer says `pure` but a lower-priority producer finds `impure`.
%
%  Why this exists: the default `analyze_predicate_purity/2` picks
%  the highest-priority non-unknown verdict, which means a user
%  annotation (priority 100) can mask an impure body that the
%  blacklist (priority 50) would flag. This predicate surfaces the
%  discrepancy so callers can warn, error, or log — without the
%  module itself deciding which is "right" (the user may have good
%  reason to assert purity despite an impure-looking body, e.g.
%  memoization via assertz that's semantically transparent).
%
%  Contradictions are reported as terms of the form:
%      contradiction(HighSource, HighVerdict, LowSource, LowVerdict)
%  where HighSource / LowSource are producer names and HighVerdict /
%  LowVerdict are the full purity_cert terms from each.
%
%  No side effects — this predicate is pure. Callers that want a
%  warning printed should use warn_purity_contradictions/1.
check_purity_contradictions(PredIndicator, Contradictions) :-
    normalize_pred_indicator(PredIndicator, Normalized),
    registered_producers(Specs),
    producer_verdicts(Specs, Normalized, predicate, Verdicts),
    % A contradiction is a higher-priority pure paired with a
    % lower-priority impure. Walk the priority-ordered list and
    % collect such pairs.
    find_contradictions(Verdicts, Contradictions).

producer_verdicts([], _, _, []).
producer_verdicts([producer_spec(Name, _Pri, Analyzer)|Rest],
                  Subject, Kind,
                  [verdict(Name, Cert)|RestOut]) :-
    ( catch(call(Analyzer, Subject, Kind, Cert), _, fail)
    -> true
    ; Cert = purity_cert(unknown, inferred, 0.0, [producer_errored])
    ),
    producer_verdicts(Rest, Subject, Kind, RestOut).

% find_contradictions: for each pair of verdicts where the higher-priority
% one is `pure` and the lower-priority one is `impure`, emit a contradiction.
find_contradictions([], []).
find_contradictions([verdict(HiName, HiCert)|Rest], Out) :-
    HiCert = purity_cert(pure, _, _, _),
    !,
    findall(contradiction(HiName, HiCert, LoName, LoCert),
            ( member(verdict(LoName, LoCert), Rest),
              LoCert = purity_cert(impure(_), _, _, _)
            ),
            Here),
    find_contradictions(Rest, More),
    append(Here, More, Out).
find_contradictions([_|Rest], Out) :-
    find_contradictions(Rest, Out).

%% warn_purity_contradictions(+PredIndicator)
%  Opt-in convenience over check_purity_contradictions/2 — prints each
%  contradiction to user_error. Always succeeds; prints nothing if
%  there are no contradictions.
%
%  Suitable for compiler pipelines that want to surface user-declared
%  purity that looks wrong under static analysis. Unlike a hard
%  failure, this only warns — the user's declaration is still
%  trusted by analyze_predicate_purity/2.
warn_purity_contradictions(PredIndicator) :-
    check_purity_contradictions(PredIndicator, Contradictions),
    forall(member(C, Contradictions),
           print_contradiction(PredIndicator, C)).

print_contradiction(Pred,
        contradiction(HiName, _HiCert, LoName,
                      purity_cert(impure(Reasons), _, _, _))) :-
    format(user_error,
           "~N[purity_certificate] ~w: ~w says pure but ~w finds impure: ~w~n",
           [Pred, HiName, LoName, Reasons]).

% ============================================================================
% MERGE
% ============================================================================

%% merge_certificates(+Certs, -Merged)
%  Combine multiple certificates for the same subject.
%  Resolution (per spec §2.4):
%    - Any impure → impure (short-circuit; conservative).
%    - All pure → pure with max(Confidence) and merged Reasons.
%    - Mixed pure + unknown → pure if any producer has Confidence >= 0.9,
%      else unknown.
merge_certificates([], purity_cert(unknown, inferred, 0.0, [empty_merge])) :- !.
merge_certificates([Single], Single) :- !.
merge_certificates(Certs, Merged) :-
    % Any impure wins (short-circuit).
    ( member(purity_cert(impure(Rs), P, C, R), Certs)
    -> Merged = purity_cert(impure(Rs), P, C, R)
    ; pures_and_unknowns(Certs, Pures, Unknowns),
      ( Pures = [_|_]
      -> max_pure_cert(Pures, HighPure),
         HighPure = purity_cert(pure, HP, HC, _),
         collect_reasons(Pures, PureReasons),
         ( Unknowns == []
         -> Merged = purity_cert(pure, HP, HC, PureReasons)
         ;  HC >= 0.9
         -> Merged = purity_cert(pure, HP, HC, PureReasons)
         ;  Merged = purity_cert(unknown, inferred, HC, PureReasons)
         )
      ;  Unknowns = [purity_cert(unknown, UP, UC, UR)|_]
      -> Merged = purity_cert(unknown, UP, UC, UR)
      ;  Merged = purity_cert(unknown, inferred, 0.0, [merge_fallthrough])
      )
    ),
    !.

pures_and_unknowns([], [], []).
pures_and_unknowns([C|Rest], [C|PR], UR) :-
    C = purity_cert(pure, _, _, _), !,
    pures_and_unknowns(Rest, PR, UR).
pures_and_unknowns([C|Rest], PR, [C|UR]) :-
    C = purity_cert(unknown, _, _, _), !,
    pures_and_unknowns(Rest, PR, UR).
pures_and_unknowns([_|Rest], PR, UR) :-
    pures_and_unknowns(Rest, PR, UR).

max_pure_cert([C], C) :- !.
max_pure_cert([C1|Rest], Best) :-
    max_pure_cert(Rest, Best0),
    C1 = purity_cert(pure, _, C1Conf, _),
    Best0 = purity_cert(pure, _, Best0Conf, _),
    ( C1Conf >= Best0Conf -> Best = C1 ; Best = Best0 ),
    !.

collect_reasons(Certs, Reasons) :-
    findall(R,
            ( member(purity_cert(_, _, _, Rs), Certs),
              member(R, Rs)
            ),
            All),
    sort(All, Reasons).

% ============================================================================
% PRODUCER 1: USER ANNOTATIONS
% ============================================================================

%% user_annotation_analyzer(+Subject, +Kind, -Cert)
%  Consults clause_body_analysis:order_independent/1 and
%  parallel_safe/1 dynamic facts (and their user:-prefixed variants).
user_annotation_analyzer(Pred/Arity, predicate, Cert) :-
    nonvar(Pred), integer(Arity),
    !,
    user_annotation_analyzer(user:Pred/Arity, predicate, Cert).
user_annotation_analyzer(Module:Pred/Arity, predicate, Cert) :-
    nonvar(Module),
    !,
    ( has_annotation(Module:Pred/Arity, parallel)
    -> Cert = purity_cert(pure, declared, 1.0,
                          [declared_by_user, parallel])
    ; has_annotation(Module:Pred/Arity, order_independent)
    -> Cert = purity_cert(pure, declared, 1.0,
                          [declared_by_user, order_independent])
    ; Cert = purity_cert(unknown, inferred, 0.0, [no_annotation])
    ).
user_annotation_analyzer(Goal0, goal, Cert) :-
    callable(Goal0),
    strip_module(Goal0, _, Goal),
    callable(Goal),
    !,
    functor(Goal, F, A),
    ( has_parallel_safe(F/A)
    -> Cert = purity_cert(pure, declared, 1.0,
                          [declared_by_user, parallel_safe])
    ; Cert = purity_cert(unknown, inferred, 0.0, [no_annotation])
    ).
user_annotation_analyzer(_, _, purity_cert(unknown, inferred, 0.0, [no_annotation])).

has_annotation(Module:Pred/Arity, parallel) :-
    catch(clause_body_analysis:order_independent(Module:Pred/Arity), _, fail), !.
has_annotation(_:Pred/Arity, parallel) :-
    catch(clause_body_analysis:order_independent(Pred/Arity), _, fail).
has_annotation(Module:Pred/Arity, order_independent) :-
    catch(clause_body_analysis:order_independent(Module:Pred/Arity), _, fail), !.
has_annotation(_:Pred/Arity, order_independent) :-
    catch(clause_body_analysis:order_independent(Pred/Arity), _, fail).

has_parallel_safe(F/A) :-
    catch(clause_body_analysis:parallel_safe(F/A), _, fail).

% ============================================================================
% PRODUCER 2: BUILTIN BLACKLIST
% ============================================================================

%% blacklist_analyzer(+Subject, +Kind, -Cert)
%  Decides purity by looking for known-impure builtins, in the goal itself and
%  in everything that it runs: see goal_effects/2.
blacklist_analyzer(Goal, goal, Cert) :-
    callable(Goal),
    !,
    goal_effects(Goal, Effects),
    findall(R, member(impure(R), Effects), Impure),
    findall(R, member(unknown(R), Effects), Unknown),
    (   Impure = [_|_]
    ->  Cert = purity_cert(impure(Impure), analyzed(blacklist), 0.95, Impure)
    ;   Unknown = [_|_]
    ->  Cert = purity_cert(unknown, analyzed(blacklist), 0.3, Unknown)
    ;   Cert = purity_cert(pure, analyzed(blacklist), 0.9, [blacklist_clean])
    ).
blacklist_analyzer(Pred/Arity, predicate, Cert) :-
    nonvar(Pred), integer(Arity),
    !,
    blacklist_analyzer(user:Pred/Arity, predicate, Cert).
blacklist_analyzer(Module:Pred/Arity, predicate, Cert) :-
    nonvar(Module),
    !,
    functor(Head, Pred, Arity),
    findall(Head-(Module:Body),
            catch(clause(Module:Head, Body), _, fail),
            Clauses),
    ( Clauses == []
    -> Cert = purity_cert(unknown, analyzed(blacklist), 0.3,
                          [no_clauses_found])
    ;  maplist(analyze_clause_purity, Clauses, ClauseCerts),
       all_of_certs(ClauseCerts, Cert)
    ).
blacklist_analyzer(_, _, purity_cert(unknown, inferred, 0.0, [unsupported_subject])).

%% goal_effects(+Goal, -Effects)
%  Effects is the sorted list of what running Goal may do besides binding its
%  variables: impure(Reason) for a builtin of the catalogue below, unknown(Why)
%  where nobody can tell. Follows
%    - both sides of the control constructs, conditions and \+ included,
%    - the goals and closures that a builtin or a list predicate is given,
%    - the clauses of every predicate that is called, through any number of
%      calls and in the module where they are.
%  What is left has to be a builtin of effect_free_builtins/2 or a registered
%  data source. Everything else is unknown: a goal or closure that is only known
%  at run time, a builtin that is in no list, and a predicate that has no clauses
%  here.
%
%  Where the user declared a predicate parallel or order independent, or a goal
%  parallel_safe, that settles what is unknown in it. An effect that its clauses
%  show stays one.
goal_effects(Goal, Effects) :-
    effects_walk([todo(user, Goal, strict)], [], Effects0, []),
    sort(Effects0, Effects).

% effects_walk(+Todo, +Seen, -Effects, ?Tail): Todo has todo(Module, Goal, Mode),
% Mode is `declared` inside a declared predicate. Seen has Mode-Indicator of the
% predicates whose clauses have been taken.
effects_walk([], _, Es, Es).
effects_walk([todo(Module, Goal, Mode) | Todo], Seen, Es0, Es) :-
    (   nonvar(Goal), Goal = Module1:Goal1
    ->  effects_walk([todo(Module1, Goal1, Mode) | Todo], Seen, Es0, Es)
    ;   goal_step(Module, Goal, Mode, Seen, Step),
        (   Step = effects(Effects0)
        ->  (   Mode == declared
            ->  include([impure(_)]>>true, Effects0, Effects)
            ;   Effects = Effects0
            ),
            append(Effects, Es1, Es0),
            effects_walk(Todo, Seen, Es1, Es)
        ;   Step = goals(New, Seen1),
            append(New, Todo, Todo1),
            effects_walk(Todo1, Seen1, Es0, Es)
        )
    ).

goal_step(Module, Goal, _, _, Step) :- ( var(Goal) ; var(Module) ), !,
    Step = effects([unknown(goal_known_at_run_time)]).
goal_step(_, Goal, _, _, Step) :- \+ callable(Goal), !,
    Step = effects([unknown(not_a_goal)]).
goal_step(_, Goal, _, _, Step) :- impurity_class(Goal, domain_specific), !,
    (   functor(Goal, F, A), has_parallel_safe(F/A) -> Step = effects([])
    ;   Step = effects([impure(domain_specific)])
    ).
goal_step(Module, Goal, Mode0, Seen, Step) :-
    functor(Goal, F, A),
    (   ( has_parallel_safe(F/A) ; has_annotation(Module:F/A, parallel) )
    ->  Mode = declared
    ;   Mode = Mode0
    ),
    (   clauses_of_goal(Module, Goal, Indicator, Bodies)
    ->  (   memberchk(Mode-Indicator, Seen)
        ->  Step = effects([])
        ;   findall(todo(M, B, Mode), member(M:B, Bodies), New),
            Step = goals(New, [Mode-Indicator | Seen])
        )
    ;   builtin_step(Module, Goal, Mode, Seen, Step0),
        (   Mode == declared, Step0 = effects([unknown(_) | _])
        ->  Step = effects([])
        ;   Step = Step0
        )
    ).

builtin_step(Module, Goal, Mode, Seen, Step) :-
    functor(Goal, F, A),
    (   impurity_class(Goal, Reason)
    ->  Step = effects([impure(Reason)])
    ;   formats_to_term(Goal, Effects)
    ->  Step = effects(Effects)
    ;   ( Goal = _^_ ; goal_arguments(Goal, _) )
    ->  findall(todo(Module, G, Mode), goal_runs(Goal, G), New),
        Step = goals(New, Seen)
    ;   volatile_arithmetic(Goal)
    ->  Step = effects([impure(volatile_reads)])
    ;   effect_free_builtin(F/A)
    ->  Step = effects([])
    ;   catch(dynamic_source_compiler:is_dynamic_source(F/A), _, fail)
    ->  Step = effects([])
    ;   Step = effects([unknown(not_known(F/A))])
    ).

%% clauses_of_goal(+Module, +Goal, -Indicator, -Bodies) is semidet.
%  The predicate that Goal calls from Module has clauses of the program. Bodies
%  has Module:Body, without the ones of facts. Fails for the predicates of the
%  system and of a library, and for one that has no clauses; nothing is loaded
%  for the question.
clauses_of_goal(Module, Goal, Home:F/A, Bodies) :-
    functor(Goal, F, A),
    catch(current_predicate(Module:F/A), _, fail),
    functor(Head, F, A),
    (   predicate_property(Module:Head, imported_from(Home))
    ->  \+ ( module_property(Home, class(Class)), memberchk(Class, [system, library]) )
    ;   Home = Module
    ),
    predicate_property(Home:Head, number_of_clauses(N)), N > 0,
    (   predicate_property(Home:Head, number_of_rules(0))
    ->  Bodies = []
    ;   findall(Home:Body, ( catch(clause(Home:Head, Body), _, fail), Body \== true ), Bodies)
    ).

% X is random(6), or cputime: another value each time.
volatile_arithmetic(Goal) :-
    functor(Goal, F, 2),
    arithmetic_builtins(Fs), memberchk(F, Fs),
    sub_term(Sub, Goal), nonvar(Sub),
    ( atom(Sub) -> N = 0 ; compound(Sub), functor(Sub, Sub1, N) ),
    ( N =:= 0 -> Name = Sub ; Name = Sub1 ),
    memberchk(Name/N, [random/1, random_float/0, random/0, cputime/0, realtime/0]), !.

%% goal_runs(+Goal, -SubGoal) is nondet.
%  Goal, a builtin or library predicate, may run SubGoal. SubGoal is unbound
%  when it is only known at run time.
goal_runs(Goal, SubGoal) :- Goal = _^SubGoal0, !, SubGoal = SubGoal0.
goal_runs(Goal, SubGoal) :-
    goal_arguments(Goal, Spec),
    arg(I, Spec, Mode),
    arg(I, Goal, Arg),
    (   integer(Mode) -> closure_goal(Arg, Mode, SubGoal)
    ;   Mode == (^) -> closure_goal(Arg, 0, SubGoal0), without_witnesses(SubGoal0, SubGoal)
    ;   Mode == (//) -> dcg_goal(Arg, SubGoal)
    ).

goal_arguments(Goal, Spec) :-
    functor(Goal, F, A),
    (   library_meta(F, A, Spec) -> true
    ;   ( F == call -> A >= 1 ; memberchk(F/A, [(',')/2, (;)/2, (->)/2, (*->)/2, (\+)/1, not/1,
              once/1, ignore/1, forall/2, findall/3, findall/4, findnsols/4, findnsols/5, bagof/3,
              setof/3, catch/3, catch_with_backtrace/3, call_cleanup/2, setup_call_cleanup/3,
              phrase/2, phrase/3, with_output_to/2]) ),
        predicate_property(system:Goal, meta_predicate(Spec))
    ).

library_meta(F, A, Spec) :-
    memberchk(F, [maplist, foldl, concurrent_maplist]), A >= 2, !,
    N is A - 1,
    functor(Spec, F, A), arg(1, Spec, N).
library_meta(include, 3, include(1, ?, ?)).
library_meta(exclude, 3, exclude(1, ?, ?)).
library_meta(partition, 4, partition(1, ?, ?, ?)).
library_meta(partition, 6, partition(2, ?, ?, ?, ?, ?)).
library_meta(convlist, 3, convlist(2, ?, ?)).
library_meta(predsort, 3, predsort(3, ?, ?)).
library_meta(aggregate_all, 3, aggregate_all(?, 0, ?)).
library_meta(aggregate_all, 4, aggregate_all(?, ?, 0, ?)).
library_meta(aggregate, 3, aggregate(?, ^, ?)).
library_meta(aggregate, 4, aggregate(?, ?, ^, ?)).
library_meta(limit, 2, limit(?, 0)).
library_meta(offset, 2, offset(?, 0)).
library_meta(order_by, 2, order_by(?, 0)).
library_meta(distinct, 1, distinct(0)).
library_meta(distinct, 2, distinct(?, 0)).
library_meta(call_nth, 2, call_nth(0, ?)).

without_witnesses(Goal, Goal) :- var(Goal), !.
without_witnesses(_^Goal0, Goal) :- !, without_witnesses(Goal0, Goal).
without_witnesses(Goal, Goal).

%% closure_goal(+Closure, +N, -Goal)
%  Goal is what call/N+1 runs for Closure and N more arguments.
closure_goal(Closure, _, Closure) :- var(Closure), !.
closure_goal(Module:Closure, N, Module:Goal) :- !, closure_goal(Closure, N, Goal).
closure_goal(Closure, 0, Closure) :- \+ Closure = (_>>_), !.
closure_goal(_/Closure, N, Goal) :- nonvar(Closure), Closure = (_>>_), !,
    closure_goal(Closure, N, Goal).
closure_goal(Params>>Body, N, Goal) :- !,
    (   is_list(Params), length(Params, Taken), Taken < N -> More is N - Taken
    ;   More = 0
    ),
    closure_goal(Body, More, Goal).
closure_goal(Closure, N, Goal) :-
    callable(Closure),
    Closure =.. [F | Args0],
    length(Extra, N),
    append(Args0, Extra, Args),
    Goal =.. [F | Args].

dcg_goal(Body, Goal) :-
    (   nonvar(Body),
        catch(dcg_translate_rule((x --> Body), (_ :- Goal0)), _, fail)
    ->  Goal = Goal0
    ;   true
    ).

%% impurity_class(?Goal, ?Reason)
%  Catalog of impure builtins with their reason atoms (io_ops, database_mods,
%  global_state, system_ops, exceptions, volatile_reads, domain_specific), so consumers know
%  *why* a predicate is impure, not just *that* it is.
impurity_class(Goal, Reason) :-
    callable(Goal), !,
    functor(Goal, F, A),
    once(impure_builtin(F/A, Reason)),
    \+ formats_to_term(Goal, _).
impurity_class(Goal, Reason) :-
    impure_builtin(F/A, Reason),
    functor(Goal, F, A).

%% formats_to_term(+Goal, -Effects) is semidet.
%  format/3 to a term of the program and not to a stream. Free of effects only
%  when the format has no directive: `~@` calls a goal, `~p` calls print/1, and
%  format_predicate/2 can give any letter a goal.
formats_to_term(format(Sink, Format, _), Effects) :-
    nonvar(Sink),
    memberchk(Sink, [atom(_), string(_), codes(_), codes(_, _), chars(_)]),
    (   ( atom(Format) ; string(Format) ),
        \+ sub_atom(Format, _, _, _, ~)
    ->  Effects = []
    ;   Effects = [unknown(format_may_call)]
    ).

impure_builtin(PI, Reason) :-
    impure_builtins(Reason, PIs),
    member(PI, PIs).

impure_builtins(io_ops, [
    write/1, write/2, writeln/1, writeln/2, print/1, print/2, writeq/1, writeq/2,
    write_canonical/1, write_canonical/2, write_term/2, write_term/3, display/1,
    display/2, portray_clause/1, portray_clause/2, portray_clause/3, listing/0,
    listing/1, listing/2, print_message/2, print_message_lines/3, message_to_codes/3,
    nl/0, nl/1, tab/1, tab/2, put_char/1, put_char/2, put_code/1, put_code/2,
    put_byte/1, put_byte/2, put/1, put/2, format/1, format/2, format/3,
    ttyflush/0, flush_output/0, flush_output/1, time/1,
    read/1, read/2, read_term/1, read_term/2, read_term/3, read_clause/3,
    get_char/1, get_char/2, get_code/1, get_code/2, get_byte/1, get_byte/2,
    get0/1, get0/2, get/1, get/2, get_single_char/1, skip/1, skip/2,
    peek_char/1, peek_char/2, peek_code/1, peek_code/2, peek_byte/1, peek_byte/2,
    peek_string/3, read_pending_codes/3, read_pending_chars/3, prompt/2, prompt1/1,
    read_line_to_string/2, read_line_to_codes/2, read_line_to_codes/3,
    read_stream_to_codes/2, read_string/3, read_string/5, copy_stream_data/2,
    copy_stream_data/3, at_end_of_stream/0, at_end_of_stream/1,
    open/3, open/4, close/1, close/2, see/1, seen/0, tell/1, append/1, told/0,
    set_input/1, set_output/1, set_stream/2, set_stream_position/2, seek/4,
    set_end_of_stream/1,
    % names of the WAM targets
    write_to_stream/2, nl_to_stream/1, stream_open/2, read_line/2, stream_close/1 ]).
impure_builtins(database_mods, [
    assert/1, assert/2, asserta/1, asserta/2, assertz/1, assertz/2, retract/1,
    retractall/1, abolish/1, abolish/2, erase/1, recorda/2, recorda/3, recordz/2,
    recordz/3, (dynamic)/1, (dynamic)/2, consult/1, ensure_loaded/1, load_files/2,
    make/0, abolish_all_tables/0 ]).
impure_builtins(global_state, [
    nb_setval/2, b_setval/2, nb_setarg/3, nb_linkarg/3, nb_linkval/2, setarg/3,
    flag/3, gensym/2, reset_gensym/0, reset_gensym/1, set_prolog_flag/2,
    create_prolog_flag/3, op/3, set_random/1, random/1, random/3, random_between/3,
    random_member/2, random_select/3, random_permutation/2, randseq/3, randset/3,
    thread_send_message/2, thread_get_message/1, thread_get_message/2,
    thread_create/2, thread_create/3, thread_create/4, thread_join/1, thread_join/2,
    mutex_lock/1, mutex_unlock/1 ]).
impure_builtins(system_ops, [
    halt/0, halt/1, shell/0, shell/1, shell/2, process_create/3, setenv/2,
    unsetenv/1, chdir/1, cd/1, working_directory/2, delete_file/1, rename_file/2,
    make_directory/1, make_directory_path/1, delete_directory/1, tmp_file/2,
    tmp_file_stream/3, sleep/1,
    % names of the WAM targets
    chmod/2, chown/3, truncate/2, symlink/2, link/2, mkfifo/2, umask/2, copy_file/2,
    write_atom_to_file/2, append_atom_to_file/2, system_to_atom/2, atom_to_system/2,
    kill/2, nice/1, setpriority/1, setrlimit/2 ]).
% Another goal sees this too: which exception comes first, and what does not run.
impure_builtins(exceptions, [ throw/1, abort/0 ]).
impure_builtins(domain_specific, [ send_message/2, succ_or_zero/2 ]).
% What only reads, but something that a goal elsewhere can change: a global
% variable, the database, files, the clock, the process.
impure_builtins(volatile_reads, [
    b_getval/2, nb_getval/2, clause/2, clause/3, current_predicate/1, predicate_property/2,
    recorded/2, recorded/3, current_op/3, current_prolog_flag/2, stream_property/2,
    cpu_time/1, get_time/1, monotonic_time/1, statistics/2,
    access/2, access_file/2, directory_files/2, exists_directory/1, exists_file/1,
    read_file_to_atom/2, read_file_to_string/3, read_file_to_codes/3, read_file_to_terms/3,
    read_link/2, read_link/3, realpath/2, same_file/2, size_file/2, time_file/2,
    absolute_file_name/2, absolute_file_name/3,
    errno/1, getenv/2, getegid/1, geteuid/1, getgid/1, gethostname/1, getlogin/1,
    getpgrp/1, getpid/1, getppid/1, getpriority/1, getrlimit/2, getuid/1,
    process_max_rss/1, process_system_time/1, process_user_time/1,
    uname_machine/1, uname_sysname/1 ]).

%% effect_free_builtin(+Name/Arity) is semidet.
%  A builtin or library predicate that only looks at its arguments and binds
%  them. A WAM target can compile one under a name with _iso or _lax at its end.
effect_free_builtin(Name/Arity) :-
    (   effect_free_builtins(_, PIs), memberchk(Name/Arity, PIs)
    ->  true
    ;   Arity =:= 2, arithmetic_builtins(Fs),
        ( Base = Name ; atom_concat(Base, '_iso', Name) ; atom_concat(Base, '_lax', Name) ),
        memberchk(Base, [succ | Fs])
    ->  true
    ).

arithmetic_builtins([is, =:=, =\=, <, >, =<, >=]).

effect_free_builtins(control, [ true/0, otherwise/0, fail/0, false/0, (!)/0, repeat/0 ]).
effect_free_builtins(terms, [
    (=)/2, (\=)/2, (==)/2, (\==)/2, (@<)/2, (@>)/2, (@=<)/2, (@>=)/2, (=@=)/2, (\=@=)/2,
    (?=)/2, compare/3, dif/2, unify_with_occurs_check/2, unifiable/3, subsumes_term/2,
    (=..)/2, functor/3, arg/3, copy_term/2, term_variables/2, term_variables/3,
    numbervars/1, numbervars/3, term_to_atom/2, term_string/2, atom_to_term/3,
    var/1, nonvar/1, atom/1, number/1, integer/1, float/1, rational/1, atomic/1,
    compound/1, callable/1, string/1, ground/1, is_list/1, is_assoc/1, cyclic_term/1,
    acyclic_term/1, blob/2, must_be/2, is_of_type/2 ]).
effect_free_builtins(numbers, [ succ/2, plus/3, between/3, numlist/3 ]).
effect_free_builtins(text, [
    atom_chars/2, atom_codes/2, atom_concat/3, atom_length/2, atom_number/2, atom_string/2,
    atomic_list_concat/2, atomic_list_concat/3, atomics_to_string/2, char_code/2,
    char_type/2, code_type/2, downcase_atom/2, upcase_atom/2, number_chars/2,
    number_codes/2, number_string/2, normalize_space/2, split_string/4, string_chars/2,
    string_code/3, string_codes/2, string_concat/3, string_length/2, string_lower/2,
    string_upper/2, string_to_atom/2, sub_atom/5, sub_atom_icasechk/3, sub_string/5,
    text_concat/3, text_to_string/2, file_base_name/2, file_directory_name/2,
    file_name_extension/3, is_absolute_file_name/1, directory_file_path/3,
    date_time_stamp/2, stamp_date_time/3, format_time/3, parse_time/2, parse_time/3,
    % names of the WAM targets
    atom_contains/2, atom_ends_with/2, atom_starts_with/2, atom_split/3, path_join/3,
    strerror/2 ]).
effect_free_builtins(lists, [
    append/2, append/3, delete/3, flatten/2, intersection/3, is_set/1,
    keysort/2, last/2, length/2, list_to_ord_set/2, list_to_set/2, max_list/2,
    max_member/2, member/2, memberchk/2, min_list/2, min_member/2, msort/2, nextto/3,
    nth0/3, nth0/4, nth1/3, nth1/4, pairs_keys/2, pairs_keys_values/3, pairs_values/2,
    permutation/2, prefix/2, proper_length/2, reverse/2, same_length/2, select/3,
    select/4, selectchk/3, sort/2, sort/4, subset/2, subseq/3, subtract/3, sum_list/2,
    sumlist/2, transpose_pairs/2, union/3,
    ord_add_element/3, ord_del_element/3, ord_empty/1, ord_insert/3, ord_intersection/3,
    ord_memberchk/2, ord_subset/2, ord_subtract/3, ord_union/2, ord_union/3,
    assoc_to_keys/2, assoc_to_list/2, assoc_to_values/2, empty_assoc/1, get_assoc/3,
    list_to_assoc/2, put_assoc/4 ]).

% ============================================================================
% PRODUCER 3: KERNEL REGISTRY (P3)
% ============================================================================

%% kernel_analyzer(+Subject, +Kind, -Cert)
%  Decides purity by asking recursive_kernel_detection whether the
%  predicate matches one of the hand-coded native kernel shapes
%  (category_ancestor, transitive_closure2, transitive_distance3,
%  weighted_shortest_path3, transitive_parent_distance4,
%  astar_shortest_path4, transitive_step_parent_distance5, …).
%
%  Rationale: kernels are audited-by-construction. The kernel author
%  has hand-written native code that implements the predicate with
%  no side effects, so when the detector matches the predicate's
%  clause pattern, we're entitled to a very high-confidence pure
%  verdict — higher than the syntactic blacklist, weaker only than
%  an explicit user annotation.
%
%  Registered at priority 90 (above blacklist 50, below user
%  annotations 100). This lets kernel verdicts win when the blacklist
%  would otherwise say `unknown` for a non-standard functor inside
%  the kernel's body (e.g., the kernel calls some user-defined helper
%  that the blacklist can't classify).
%
%  NOTE: invoking the detector requires actually loading the user's
%  clauses. For predicates with no clauses we return `unknown` rather
%  than false — a predicate the compiler hasn't yet seen isn't
%  provably a kernel *or* provably not one.
kernel_analyzer(Pred/Arity, predicate, Cert) :-
    nonvar(Pred), integer(Arity),
    !,
    kernel_analyzer(user:Pred/Arity, predicate, Cert).
kernel_analyzer(Module:Pred/Arity, predicate, Cert) :-
    nonvar(Module),
    !,
    functor(Head, Pred, Arity),
    findall(Head-StrippedBody,
            ( catch(clause(Module:Head, Body), _, fail),
              strip_body_modules(Body, StrippedBody)
            ),
            Clauses),
    ( Clauses == []
    -> Cert = purity_cert(unknown, inferred, 0.0, [not_a_kernel])
    ;  catch(
           recursive_kernel_detection:detect_recursive_kernel(
               Pred, Arity, Clauses, _Kernel),
           _, fail)
    -> Cert = purity_cert(pure, certified(kernel_registry), 1.0,
                          [kernel_owned])
    ;  Cert = purity_cert(unknown, inferred, 0.0, [not_a_kernel])
    ).
kernel_analyzer(_, _, purity_cert(unknown, inferred, 0.0,
                                  [kernel_unsupported_subject])).

% ============================================================================
% PRODUCER 4: STRICT BUILTIN WHITELIST
% ============================================================================

%% whitelist_analyzer(+Subject, +Kind, -Cert)
%  Strictly whitelist-based — a goal is pure only if its functor
%  appears in the pure_builtin/1 catalogue below. Returns `pure` with
%  Proof = analyzed(whitelist) when the match succeeds, else `unknown`.
%
%  Rationale: this is the analyzer tail-recursion transformation
%  wants to consult, because it refuses to transform anything it
%  can't PROVE is pure. The blacklist is permissive (absence of
%  evidence); the whitelist is strict (positive evidence only).
%
%  Registered at priority 40 — lower than the blacklist's 50, so in
%  the default first-match chain the blacklist wins for goals it can
%  decide. Consumers that specifically want whitelist semantics
%  should use is_whitelist_pure_goal/1 or call whitelist_analyzer/3
%  directly rather than relying on the chained analyze_goal_purity/2.
whitelist_analyzer(Goal0, goal, Cert) :-
    callable(Goal0),
    strip_module(Goal0, _, Goal),
    !,
    ( is_whitelist_pure_goal(Goal)
    -> Cert = purity_cert(pure, analyzed(whitelist), 0.9,
                          [whitelist_only])
    ; Cert = purity_cert(unknown, analyzed(whitelist), 0.3,
                         [not_in_whitelist])
    ).
whitelist_analyzer(_, _, purity_cert(unknown, inferred, 0.0,
                                     [whitelist_unsupported_subject])).

%% is_whitelist_pure_goal(+Goal)
%  True iff Goal's functor is in the strict whitelist. Exported for
%  consumers (advanced/purity_analysis.pl) that want a direct boolean
%  check without threading through the certificate producer chain.
is_whitelist_pure_goal(true) :- !.
is_whitelist_pure_goal(Goal) :-
    callable(Goal),
    functor(Goal, F, A),
    pure_builtin(F/A).

%% pure_builtin(?Functor/Arity)
%  Strict whitelist of pure built-in predicates. Absorbed from
%  src/unifyweaver/core/advanced/purity_analysis.pl so both the
%  tail-recursion transformation and the certificate module consult
%  a single source of truth.

% Arithmetic
pure_builtin(is/2).
pure_builtin(succ/2).
pure_builtin(plus/3).

% Comparison
pure_builtin((>)/2).
pure_builtin((<)/2).
pure_builtin((>=)/2).
pure_builtin((=<)/2).
pure_builtin((=:=)/2).
pure_builtin((=\=)/2).

% Unification
pure_builtin((=)/2).
pure_builtin((\=)/2).

% Type checks
pure_builtin(number/1).
pure_builtin(integer/1).
pure_builtin(float/1).
pure_builtin(atom/1).
pure_builtin(compound/1).
pure_builtin(is_list/1).
pure_builtin(var/1).
pure_builtin(nonvar/1).
pure_builtin(ground/1).

% Term manipulation
pure_builtin(functor/3).
pure_builtin(arg/3).
pure_builtin((=..)/2).
pure_builtin(copy_term/2).

% List operations (pure, though member/2 is nondeterministic)
pure_builtin(length/2).
pure_builtin(append/3).
pure_builtin(msort/2).
pure_builtin(sort/2).
pure_builtin(nth0/3).
pure_builtin(nth1/3).
pure_builtin(last/2).
pure_builtin(member/2).
pure_builtin(between/3).
pure_builtin(reverse/2).

% Control (pure forms)
pure_builtin(true/0).

% ============================================================================
% HELPERS
% ============================================================================

%% normalize_pred_indicator(+In, -Out)
%  Out is always Module:Pred/Arity (user: inserted if absent).
normalize_pred_indicator(Module:Pred/Arity, Module:Pred/Arity) :- !.
normalize_pred_indicator(Pred/Arity, user:Pred/Arity).

%% strip_body_modules(+Body, -Stripped)
%  Peel off any M:Goal wrappers at the top level and inside
%  conjunctions/disjunctions so downstream pattern matchers see the
%  raw structure. assertz/1 from a non-user module tags the body with
%  the calling module, which trips detectors that pattern-match on
%  `(Goal, Rest)` expecting a bare conjunction.
strip_body_modules(Var, Var) :- var(Var), !.
strip_body_modules(_M:Body, Stripped) :-
    !,
    strip_body_modules(Body, Stripped).
strip_body_modules((A, B), (SA, SB)) :-
    !,
    strip_body_modules(A, SA),
    strip_body_modules(B, SB).
strip_body_modules((A ; B), (SA ; SB)) :-
    !,
    strip_body_modules(A, SA),
    strip_body_modules(B, SB).
strip_body_modules((A -> B), (SA -> SB)) :-
    !,
    strip_body_modules(A, SA),
    strip_body_modules(B, SB).
strip_body_modules(\+ A, \+ SA) :-
    !,
    strip_body_modules(A, SA).
strip_body_modules(Goal, Goal).

%% normalize_body_goals(+Body, -Goals)
%  Flatten a clause body conjunction into a list of goals. A goal of a module
%  other than user keeps its qualifier: the helpers that it calls are there.
normalize_body_goals(Body, Goals) :-
    body_goals(Body, user, Goals, []).

body_goals(Goal, Module, [Module:Goal | Gs], Gs) :- var(Goal), !.
body_goals(true, _, Gs, Gs) :- !.
body_goals((Left, Right), Module, Gs0, Gs) :- !,
    body_goals(Left, Module, Gs0, Gs1),
    body_goals(Right, Module, Gs1, Gs).
body_goals(Module:Goal, _, Gs0, Gs) :- atom(Module), !,
    body_goals(Goal, Module, Gs0, Gs).
body_goals(Goal, user, [Goal | Gs], Gs) :- !.
body_goals(Goal, Module, [Module:Goal | Gs], Gs).

aggregate_impure_reasons(Certs, Reasons) :-
    findall(R,
            ( member(purity_cert(impure(Rs), _, _, _), Certs),
              member(R, Rs)
            ),
            All),
    sort(All, Reasons).

collect_unknown_reasons(Certs, Reasons) :-
    findall(R,
            ( member(purity_cert(unknown, _, _, Rs), Certs),
              member(R, Rs)
            ),
            All),
    sort(All, Reasons).

% ============================================================================
% BOOTSTRAP — register built-in producers
% ============================================================================

:- register_purity_producer(
       purity_producer(user_annotations,
                       purity_certificate:user_annotation_analyzer,
                       [goal, predicate]),
       100).
% ============================================================================
% PHASE P5: JSON SERIALIZATION
% ============================================================================

%% cert_to_json(+Cert, -JsonDict) is det.
%  Serialize a purity certificate to a SWI-Prolog dict suitable for
%  json_write_dict/2. Convenience wrapper with empty metadata.
cert_to_json(Cert, Json) :-
    cert_to_json(Cert, _{}, Json).

%% cert_to_json(+Cert, +Metadata, -JsonDict) is det.
%  Serialize with optional metadata (subject, producer, producer_version).
%  Metadata is a dict; unknown keys are passed through to the output.
cert_to_json(purity_cert(Verdict, Proof, Confidence, Reasons), Metadata, Json) :-
    verdict_to_json(Verdict, VerdictStr, ExtraReasons),
    proof_to_json(Proof, ProofDict),
    append(ExtraReasons, Reasons, AllReasons),
    maplist(reason_to_string, AllReasons, ReasonStrs),
    BaseDict = _{verdict: VerdictStr, proof: ProofDict,
                 confidence: Confidence, reasons: ReasonStrs},
    put_dict(Metadata, BaseDict, Json).

verdict_to_json(pure, "pure", []).
verdict_to_json(impure(ReasonList), "impure", ReasonList) :-
    is_list(ReasonList), !.
verdict_to_json(impure(_), "impure", []).
verdict_to_json(unknown, "unknown", []).

proof_to_json(declared, _{kind: "declared"}).
proof_to_json(analyzed(Strategy), _{kind: "analyzed", strategy: StratStr}) :-
    term_to_atom(Strategy, StratStr).
proof_to_json(certified(Source), _{kind: "certified", source: SrcStr}) :-
    term_to_atom(Source, SrcStr).
proof_to_json(inferred, _{kind: "inferred"}).

reason_to_string(R, S) :-
    (   atom(R) -> atom_string(R, S)
    ;   term_to_atom(R, A), atom_string(A, S)
    ).

%% cert_from_json(+JsonDict, -Cert) is det.
%  Deserialize a JSON dict to a purity_cert/4 term. Unknown keys in
%  the dict are silently ignored (forward-compat per spec §3.2).
cert_from_json(Json, purity_cert(Verdict, Proof, Confidence, Reasons)) :-
    (   get_dict(verdict, Json, VerdictStr) -> true
    ;   throw(error(cert_json_error(missing_verdict), _))
    ),
    (   get_dict(confidence, Json, Confidence) -> true
    ;   throw(error(cert_json_error(missing_confidence), _))
    ),
    (   number(Confidence), Confidence >= 0.0, Confidence =< 1.0 -> true
    ;   throw(error(cert_json_error(confidence_out_of_range(Confidence)), _))
    ),
    (   get_dict(proof, Json, ProofDict) -> true
    ;   throw(error(cert_json_error(missing_proof), _))
    ),
    json_to_verdict(VerdictStr, Json, Verdict),
    json_to_proof(ProofDict, Proof),
    json_to_reasons(Json, Reasons).

json_to_verdict("pure", _, pure).
json_to_verdict("impure", Json, impure(Reasons)) :-
    json_to_reasons(Json, Reasons).
json_to_verdict("unknown", _, unknown).
json_to_verdict(Other, _, _) :-
    throw(error(cert_json_error(unknown_verdict(Other)), _)).

json_to_proof(ProofDict, Proof) :-
    get_dict(kind, ProofDict, Kind),
    json_to_proof_(Kind, ProofDict, Proof).
json_to_proof_(Kind, _, _) :-
    var(Kind),
    throw(error(cert_json_error(missing_proof_kind), _)).
json_to_proof_("declared", _, declared).
json_to_proof_("analyzed", Dict, analyzed(Strategy)) :-
    (   get_dict(strategy, Dict, StratStr)
    ->  term_to_atom(Strategy, StratStr)
    ;   Strategy = unknown
    ).
json_to_proof_("certified", Dict, certified(Source)) :-
    (   get_dict(source, Dict, SrcStr)
    ->  term_to_atom(Source, SrcStr)
    ;   Source = unknown
    ).
json_to_proof_("inferred", _, inferred).
json_to_proof_(Other, _, _) :-
    \+ var(Other),
    Other \= "declared", Other \= "analyzed",
    Other \= "certified", Other \= "inferred",
    throw(error(cert_json_error(unknown_proof_kind(Other)), _)).

json_to_reasons(Json, Reasons) :-
    (   get_dict(reasons, Json, RList), is_list(RList)
    ->  maplist(string_to_reason, RList, Reasons)
    ;   Reasons = []
    ).

string_to_reason(S, R) :-
    (   atom_string(A, S), catch(term_to_atom(R, A), _, fail) -> true
    ;   atom_string(R, S)
    ).

:- register_purity_producer(
       purity_producer(kernel_registry,
                       purity_certificate:kernel_analyzer,
                       [predicate]),
       90).
:- register_purity_producer(
       purity_producer(blacklist,
                       purity_certificate:blacklist_analyzer,
                       [goal, clause, predicate]),
       50).
:- register_purity_producer(
       purity_producer(whitelist,
                       purity_certificate:whitelist_analyzer,
                       [goal]),
       40).
