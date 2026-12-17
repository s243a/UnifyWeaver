% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% declarative_model_spec.pl - load a declared trained-model spec and
% evaluate it exactly in SWI-Prolog.
%
% This is the reference side of the first demo in
% docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md (section 8). A spec is a
% plain list of clauses:
%
%   param(Name, nonneg | signed).          learnable values
%   init(Name, Value).                     starting values
%   frozen_expert(Name).                   Name/3 is a frozen input
%   candidates(Q, Cs) :- ...               one candidate list per query
%   student_logit(Ps, Q, C, S) :- ...      the student (Ps = loaded values)
%   teacher_logit(Q, C, T) :- ...          the teacher (training only)
%   objective(kl(teacher_logit, student_logit,
%                temperature(Tau), reduction(mean_over_queries))
%             + l2(Lambda, Names)).
%   optimizer(sgd, [learning_rate(LR)]).   what one training step does
%   batch(sample(train_query, size(B), with_replacement)).
%                                          which queries one step sees
%
% optimizer/2 and batch/1 are optional: the one-step demo does not read
% them. The resident training loop (RESIDENT_TRAINING_LOOP_PROPOSAL.md)
% requires both, through dm_optimizer/3 and dm_batch_size/2.
%
% Both this reference and the PyTorch generator
% (declarative_model_torch.pl) read the same clause list, so a change to
% the spec reaches both.
%
% The contract (section 2) and the parameter loading rules (section 4) are enforced
% here: violations raise errors, they are never repaired.

:- module(declarative_model_spec, [
    dm_read_spec/2,          % +File, -Clauses
    dm_apply_variant/3,      % +Clauses0, +Changes, -Clauses
    dm_instantiate/3,        % +Clauses, +DataModule, -Module
    dm_param_names/2,        % +Module, -Names (declaration order)
    dm_load_params/3,        % +Module, +Mode, -Ps
    dm_load_fitted/2,        % +Module, +File
    dm_candidate_list/3,     % +Module, +Q, -Cs
    dm_scores/5,             % +Module, +Logit, +Q, +Cs, -Scores
    dm_objective/4,          % +Module, -Tau, -Lambda, -L2Names
    dm_query_kl/5,           % +Module, +Ps, +Q, +Tau, -KL
    dm_loss/3,               % +Module, +Ps, -Loss
    dm_subset_loss/4,        % +Module, +Ps, +Queries, -Loss
    dm_subset_fd_grad/5,     % +Module, +Ps, +Queries, +H, -Grads
    dm_heldout_kl/3,         % +Module, +Ps, -KL
    dm_train_queries/2,      % +Module, -Queries
    dm_heldout_queries/2,    % +Module, -Queries
    dm_optimizer/3,          % +Module, -Name, -LearningRate
    dm_batch_size/2,         % +Module, -BatchSize
    dm_fd_grad/4             % +Module, +Ps, +H, -Grads (Name-dL/dName)
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).   % lambdas name their free variables: {X}/[..]>>..
:- use_module(library(error)).
:- use_module(library(pairs)).
:- use_module(declarative_model_builtins).

% ---------------------------------------------------------------------------
% Reading and changing a spec
% ---------------------------------------------------------------------------

%% dm_read_spec(+File, -Clauses) is det.
%  Reads every clause of File as data. Directives are rejected: a spec is
%  declarations and rules only.
dm_read_spec(File, Clauses) :-
    setup_call_cleanup(
        open(File, read, In),
        read_clauses(In, Clauses),
        close(In)).

read_clauses(In, Clauses) :-
    read_term(In, T, []),
    (   T == end_of_file
    ->  Clauses = []
    ;   T = (:- _)
    ->  domain_error(spec_clause_not_directive, T)
    ;   Clauses = [T | Rest],
        read_clauses(In, Rest)
    ).

%% dm_apply_variant(+Clauses0, +Changes, -Clauses) is det.
%  Changes is a list of
%    temperature(Tau)      replace the objective's temperature
%    student_rule(Clause)  replace the single student_logit/4 clause
%    learning_rate(LR)     replace the optimizer's learning rate
%    batch_size(B)         replace the batch's size
%  Used to check that a change to the spec reaches the generated model.
dm_apply_variant(Cs0, Changes, Cs) :-
    foldl(apply_change, Changes, Cs0, Cs).

apply_change(temperature(T), Cs0, Cs) :-
    !,
    positive_number(temperature, T),
    O0 = objective(kl(Te, St, temperature(_), Red) + Reg),
    O  = objective(kl(Te, St, temperature(T), Red) + Reg),
    replace_one(O0, O, Cs0, Cs, objective).
apply_change(student_rule(Clause), Cs0, Cs) :-
    !,
    (   Clause = (student_logit(_, _, _, _) :- _)
    ->  true
    ;   domain_error(student_logit_clause, Clause)
    ),
    replace_one((student_logit(_, _, _, _) :- _), Clause, Cs0, Cs,
                student_logit/4).
apply_change(learning_rate(LR), Cs0, Cs) :-
    !,
    positive_number(learning_rate, LR),
    replace_one(optimizer(Name, [learning_rate(_)]),
                optimizer(Name, [learning_rate(LR)]), Cs0, Cs, optimizer).
apply_change(batch_size(B), Cs0, Cs) :-
    !,
    must_be(positive_integer, B),
    replace_one(batch(sample(Src, size(_), Repl)),
                batch(sample(Src, size(B), Repl)), Cs0, Cs, batch).
apply_change(Change, _, _) :-
    domain_error(spec_variant, Change).

replace_one(Pattern, New, Cs0, Cs, What) :-
    findall(I, ( nth1(I, Cs0, C), subsumes_term(Pattern, C) ), Is),
    (   Is = [I]
    ->  nth1(I, Cs0, Old, Rest),
        Pattern = Old,                 % binds the parts New shares
        nth1(I, Cs, New, Rest)
    ;   domain_error(exactly_one_clause(What), Is)
    ).

% ---------------------------------------------------------------------------
% Instantiating a spec as a module
% ---------------------------------------------------------------------------

%% dm_instantiate(+Clauses, +DataModule, -M) is det.
%  Creates a fresh module M holding the spec's clauses. M sees the data
%  predicates of DataModule and the builtins, both unqualified. fitted/3
%  starts empty; dm_load_fitted/2 adds facts to it.
dm_instantiate(Clauses, DataModule, M) :-
    gensym(dm_spec_, M),
    add_import_module(M, DataModule, start),
    add_import_module(M, declarative_model_builtins, start),
    dynamic(M:fitted/3),
    forall(member(C, Clauses), assertz(M:C)),
    check_declarations(M).

check_declarations(M) :-
    findall(N-K, M:param(N, K), NKs),
    (   NKs == [] -> domain_error(declared_params, none) ; true ),
    pairs_keys(NKs, Ns),
    (   sort(Ns, S), length(S, L1), length(Ns, L2), L1 =\= L2
    ->  domain_error(unique_param_names, Ns)
    ;   true
    ),
    forall(member(N-K, NKs),
           (   memberchk(K, [nonneg, signed])
           ->  true
           ;   domain_error(param_constraint(N), K)
           )).

%% dm_param_names(+M, -Names) is det.
dm_param_names(M, Names) :-
    findall(N, M:param(N, _), Names).

% ---------------------------------------------------------------------------
% Parameter loading (section 4): an explicit mode, never a fallback
% ---------------------------------------------------------------------------

%% dm_load_params(+M, +Mode, -Ps) is det.
%  Mode is init or run(R). Ps is Name-Value for every declared parameter,
%  in declaration order, all from the one source Mode names.
dm_load_params(M, Mode, Ps) :-
    dm_param_names(M, Names),
    maplist(load_param(M, Mode), Names, Ps).

load_param(M, Mode, N, N-V) :-
    M:param(N, Constraint),
    source_values(M, Mode, N, Vs),
    (   Vs = [V] -> true
    ;   Vs = []  -> existence_error(param_value(Mode), N)
    ;   domain_error(one_value_per_param(Mode, N), Vs)
    ),
    check_value(Constraint, N, V).

source_values(M, init, N, Vs) :- !,
    findall(V, M:init(N, V), Vs).
source_values(M, run(R), N, Vs) :- !,
    findall(V, M:fitted(N, V, run(R)), Vs).
source_values(_, Mode, _, _) :-
    domain_error(param_mode, Mode).

check_value(Constraint, N, V) :-
    (   finite_number(V)
    ->  true
    ;   domain_error(finite_value(N), V)
    ),
    (   Constraint == nonneg, V < 0
    ->  domain_error(nonneg(N), V)
    ;   true
    ).

%% dm_load_fitted(+M, +File) is det.
%  Adds the fitted/3 facts of File to M. Anything else in the file is an
%  error, so a fitted-values file can't change the model's rules.
dm_load_fitted(M, File) :-
    dm_read_spec(File, Facts),
    forall(member(F, Facts),
           (   F = fitted(N, _, run(_)), atom(N)
           ->  assertz(M:F)
           ;   domain_error(fitted_fact, F)
           )).

% ---------------------------------------------------------------------------
% The candidate contract (section 2)
% ---------------------------------------------------------------------------

%% dm_candidate_list(+M, +Q, -Cs) is det.
%  candidates/2 has exactly one answer for Q, and it is a nonempty list of
%  unique IDs.
dm_candidate_list(M, Q, Cs) :-
    findall(Cs0, M:candidates(Q, Cs0), All),
    (   All = [Cs] -> true
    ;   All = []   -> existence_error(candidate_list, Q)
    ;   domain_error(one_candidate_list(Q), All)
    ),
    check_candidates(Q, Cs).

check_candidates(Q, Cs) :-
    (   Cs == [] -> domain_error(nonempty_candidates, Q) ; true ),
    sort(Cs, Unique),
    length(Unique, NU),
    length(Cs, N),
    (   NU =:= N -> true ; domain_error(unique_candidates(Q), Cs) ).

%% dm_scores(+M, +Logit, +Q, +Cs, -Ss) is det.
%  Logit is teacher_logit or student_logit(Ps). Exactly one score per
%  candidate, in the order of Cs.
dm_scores(M, Logit, Q, Cs, Ss) :-
    maplist(one_score(M, Logit, Q), Cs, Ss).

one_score(M, Logit, Q, C, S) :-
    findall(S0, call(M:Logit, Q, C, S0), All),
    (   All = [S], finite_number(S) -> true
    ;   All = []  -> domain_error(score_for(Logit, Q), C)
    ;   All = [S0], number(S0)
    ->  domain_error(finite_score(Logit, Q, C), S0)
    ;   All = [_] -> domain_error(numeric_score(Logit, Q, C), All)
    ;   domain_error(one_score_per_candidate(Logit, Q, C), All)
    ).

% ---------------------------------------------------------------------------
% The objective (section 4), read from the declared term
% ---------------------------------------------------------------------------

%% dm_objective(+M, -Tau, -Lambda, -Names) is det.
dm_objective(M, Tau, Lambda, Names) :-
    findall(O, M:objective(O), Os),
    (   Os = [O] -> true ; domain_error(one_objective, Os) ),
    (   O = ( kl(teacher_logit, student_logit,
                 temperature(Tau), reduction(mean_over_queries))
            + l2(Lambda, Names) )
    ->  true
    ;   domain_error(supported_objective, O)
    ),
    positive_number(temperature, Tau),
    (   number(Lambda), Lambda >= 0 -> true ; domain_error(l2_lambda, Lambda) ),
    must_be(list(atom), Names),
    dm_param_names(M, Declared),
    forall(member(N, Names),
           (   memberchk(N, Declared) -> true
           ;   existence_error(param, N)
           )).

log_softmax(Ss, Tau, LPs) :-
    maplist({Tau}/[S, X]>>(X is S / Tau), Ss, Xs),
    logsumexp(Xs, Z),
    maplist({Z}/[X, LP]>>(LP is X - Z), Xs, LPs).

%% dm_query_kl(+M, +Ps, +Q, +Tau, -KL) is det.
%  KL(teacher || student) for one query, summed over its candidates.
dm_query_kl(M, Ps, Q, Tau, KL) :-
    dm_candidate_list(M, Q, Cs),
    dm_scores(M, teacher_logit, Q, Cs, Ts),
    dm_scores(M, student_logit(Ps), Q, Cs, Ss),
    log_softmax(Ts, Tau, LT),
    log_softmax(Ss, Tau, LS),
    foldl([A, B, K0, K]>>(K is K0 + exp(A) * (A - B)), LT, LS, 0.0, KL).

%% dm_train_queries(+M, -Qs) is det.
dm_train_queries(M, Qs) :-
    findall(Q, M:train_query(Q), Qs),
    (   Qs == [] -> domain_error(training_queries, none) ; true ).

%% dm_heldout_queries(+M, -Qs) is det.
%  The held-out queries: query/1 but never train_query/1. A query that is
%  both is an error, not a preference. Qs may be empty.
dm_heldout_queries(M, Qs) :-
    findall(Q, M:heldout_query(Q), Qs),
    forall(member(Q, Qs),
           (   M:train_query(Q) -> domain_error(disjoint_split, Q)
           ;   M:query(Q) -> true
           ;   existence_error(query, Q)
           )).

%% dm_loss(+M, +Ps, -L) is det.
%  Mean per-query KL over the training queries, plus Lambda times the
%  sum of squares of the named parameters. Tau, Lambda and the names come
%  from the declared objective.
dm_loss(M, Ps, L) :-
    dm_train_queries(M, Qs),
    dm_subset_loss(M, Ps, Qs, L).

%% dm_subset_loss(+M, +Ps, +Qs, -L) is det.
%  dm_loss/3 over the given list of queries instead of every training
%  query. Qs may repeat a query (a batch drawn with replacement); each
%  occurrence counts once in the mean.
dm_subset_loss(M, Ps, Qs, L) :-
    (   Qs == [] -> domain_error(nonempty_query_list, Qs) ; true ),
    dm_objective(M, Tau, Lambda, Names),
    mean_kl(M, Ps, Tau, Qs, Data),
    foldl({Ps}/[N, A0, A]>>( memberchk(N-V, Ps), A is A0 + V * V ),
          Names, 0.0, Penalty),
    L is Data + Lambda * Penalty.

%% dm_heldout_kl(+M, +Ps, -KL) is det.
%  The declared KL without the L2 term, averaged over every held-out
%  query.
dm_heldout_kl(M, Ps, KL) :-
    dm_heldout_queries(M, Qs),
    (   Qs == [] -> domain_error(heldout_queries, none) ; true ),
    dm_objective(M, Tau, _, _),
    mean_kl(M, Ps, Tau, Qs, KL).

mean_kl(M, Ps, Tau, Qs, Mean) :-
    maplist({M, Ps, Tau}/[Q, K]>>dm_query_kl(M, Ps, Q, Tau, K), Qs, Ks),
    length(Ks, NQ),
    sum_list(Ks, Sum),
    Mean is Sum / NQ.

%% dm_optimizer(+M, -Name, -LearningRate) is det.
%  The declared optimizer. Only plain SGD is supported in this slice.
dm_optimizer(M, Name, LR) :-
    findall(N-O, M:optimizer(N, O), NOs),
    (   NOs = [Name-Opts] -> true ; domain_error(one_optimizer, NOs) ),
    (   Name == sgd, Opts = [learning_rate(LR)]
    ->  positive_number(learning_rate, LR)
    ;   domain_error(supported_optimizer, optimizer(Name, Opts))
    ).

%% dm_batch_size(+M, -B) is det.
%  The declared batch: B whole training queries per step, drawn with
%  replacement. Any other sampling rule is an error in this slice.
dm_batch_size(M, B) :-
    findall(T, M:batch(T), Ts),
    (   Ts = [T] -> true ; domain_error(one_batch, Ts) ),
    (   T = sample(train_query, size(B), with_replacement)
    ->  must_be(positive_integer, B)
    ;   domain_error(supported_batch, T)
    ).

%% dm_fd_grad(+M, +Ps, +H, -Grads) is det.
%  Central finite difference of dm_loss/3 for every parameter in Ps.
dm_fd_grad(M, Ps, H, Grads) :-
    findall(N-G,
            ( member(N-V, Ps),
              Vp is V + H, Vm is V - H,
              set_value(Ps, N, Vp, Pp), set_value(Ps, N, Vm, Pm),
              dm_loss(M, Pp, Lp), dm_loss(M, Pm, Lm),
              G is (Lp - Lm) / (2 * H) ),
            Grads).

%% dm_subset_fd_grad(+M, +Ps, +Qs, +H, -Grads) is det.
%  Central finite difference of dm_subset_loss/4 for every parameter.
dm_subset_fd_grad(M, Ps, Qs, H, Grads) :-
    findall(N-G,
            ( member(N-V, Ps),
              Vp is V + H, Vm is V - H,
              set_value(Ps, N, Vp, Pp), set_value(Ps, N, Vm, Pm),
              dm_subset_loss(M, Pp, Qs, Lp), dm_subset_loss(M, Pm, Qs, Lm),
              G is (Lp - Lm) / (2 * H) ),
            Grads).

set_value(Ps0, N, V, Ps) :-
    maplist({N, V}/[K-V0, K-V1]>>( K == N -> V1 = V ; V1 = V0 ), Ps0, Ps).

positive_number(_, X) :- number(X), X > 0, !.
positive_number(What, X) :- domain_error(positive_number(What), X).

%% finite_number(+X) is semidet.
%  X is a number and not NaN or infinite.
finite_number(X) :-
    number(X),
    \+ ( float(X), float_class(X, C), memberchk(C, [nan, infinite]) ).
