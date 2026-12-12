% Tests for the declarative trained model reference and PyTorch generator
% (docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md, sections 2, 4, 8).
%
%   swipl -q -g run_tests -t halt tests/test_declarative_model.pl
%
% The end-to-end PyTorch checks are in
% examples/declarative_model_demo/run_demo.py
% (tests/test_declarative_model_torch_demo.py wraps them).

:- use_module(library(plunit)).
% Load yall before the modules, so lambdas are expanded at compile time:
% a lambda that uses an outer variable without {X}/ then fails here.
:- use_module(library(yall)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- use_module('../src/unifyweaver/targets/declarative_model_spec').
:- use_module('../src/unifyweaver/targets/declarative_model_torch').
:- use_module('../examples/declarative_model_demo/demo_data').

:- prolog_load_context(directory, D),
   directory_file_path(D, '../examples/declarative_model_demo/filing_spec.pl', F),
   assertz(spec_path(F)).

base_clauses(Cs) :-
    spec_path(F),
    dm_read_spec(F, Cs).

% A small instance of the demo data: 5 folders, 3 queries.
small_data :- dm_demo_build(3, [folders(5), queries(3)]).

base_module(M) :-
    small_data,
    base_clauses(Cs),
    dm_instantiate(Cs, dm_demo_data, M).

% Replace the clauses matching Pattern by New (all of them).
swap(Pattern, New, Cs0, Cs) :-
    exclude({Pattern}/[C]>>subsumes_term(Pattern, C), Cs0, Cs1),
    append(Cs1, New, Cs).

module_with(Pattern, New, M) :-
    small_data,
    base_clauses(Cs0),
    swap(Pattern, New, Cs0, Cs),
    dm_instantiate(Cs, dm_demo_data, M).

% A bare module with only the given clauses (no data needed).
bare(Cs, M) :-
    dm_instantiate([param(w, nonneg), init(w, 1.0) | Cs], dm_demo_data, M).

% ---------------------------------------------------------------------------
:- begin_tests(dm_candidate_contract).
% ---------------------------------------------------------------------------

test(one_list_per_query) :-
    base_module(M),
    dm_candidate_list(M, q1, Cs),
    Cs == [1, 2, 3, 4, 5].

test(no_candidate_list,
     [throws(error(existence_error(candidate_list, q9), _))]) :-
    base_module(M),
    dm_candidate_list(M, q9, _).

test(two_candidate_lists,
     [throws(error(domain_error(one_candidate_list(q1), _), _))]) :-
    small_data,
    base_clauses(Cs0),
    append(Cs0, [candidates(q1, [1, 2])], Cs),
    dm_instantiate(Cs, dm_demo_data, M),
    dm_candidate_list(M, q1, _).

test(empty_list, [throws(error(domain_error(nonempty_candidates, q1), _))]) :-
    module_with((candidates(_, _) :- _), [(candidates(Q, []) :- query(Q))], M),
    dm_candidate_list(M, q1, _).

test(duplicate_id,
     [throws(error(domain_error(unique_candidates(q1), [1, 2, 2]), _))]) :-
    module_with((candidates(_, _) :- _),
                [(candidates(Q, [1, 2, 2]) :- query(Q))], M),
    dm_candidate_list(M, q1, _).

test(missing_teacher_score,
     [throws(error(domain_error(score_for(teacher_logit, q), 3), _))]) :-
    bare([teacher_logit(_, 1, 0.0), teacher_logit(_, 2, -1.0)], M),
    dm_scores(M, teacher_logit, q, [1, 2, 3], _).

test(two_teacher_scores,
     [throws(error(domain_error(one_score_per_candidate(teacher_logit, q, 2),
                                [-1.0, -2.0]), _))]) :-
    bare([teacher_logit(_, 1, 0.0), teacher_logit(_, 2, -1.0),
          teacher_logit(_, 2, -2.0)], M),
    dm_scores(M, teacher_logit, q, [1, 2], _).

test(missing_student_score,
     [throws(error(domain_error(score_for(student_logit([w-1.0]), q), 2), _))]) :-
    bare([student_logit(_, _, 1, 0.5)], M),
    dm_scores(M, student_logit([w-1.0]), q, [1, 2], _).

test(two_student_scores,
     [throws(error(domain_error(one_score_per_candidate(student_logit([w-1.0]), q, 1),
                                [0.5, 0.7]), _))]) :-
    bare([student_logit(_, _, 1, 0.5), student_logit(_, _, 1, 0.7)], M),
    dm_scores(M, student_logit([w-1.0]), q, [1], _).

test(infinite_teacher_score,
     [throws(error(domain_error(finite_score(teacher_logit, q, 2), _), _))]) :-
    X is inf,
    bare([teacher_logit(_, 1, 0.0), teacher_logit(_, 2, X)], M),
    dm_scores(M, teacher_logit, q, [1, 2], _).

test(nan_student_score,
     [throws(error(domain_error(finite_score(student_logit([w-1.0]), q, 1), _), _))]) :-
    X is nan,
    bare([student_logit(_, _, 1, X)], M),
    dm_scores(M, student_logit([w-1.0]), q, [1], _).

test(non_number_score,
     [throws(error(domain_error(numeric_score(teacher_logit, q, 1), [high]), _))]) :-
    bare([teacher_logit(_, 1, high)], M),
    dm_scores(M, teacher_logit, q, [1], _).

% One candidate: both softmaxes are 1, so the KL term and its gradient are
% 0. The objective is given no L2 term, so the whole loss is 0.
test(one_candidate_query) :-
    small_data,
    base_clauses(Cs0),
    swap((candidates(_, _) :- _), [(candidates(Q, [2]) :- query(Q))], Cs0, Cs1),
    swap(objective(_),
         [objective(kl(teacher_logit, student_logit, temperature(1.0),
                       reduction(mean_over_queries)) + l2(0.01, []))],
         Cs1, Cs),
    dm_instantiate(Cs, dm_demo_data, M),
    dm_load_params(M, init, Ps),
    dm_loss(M, Ps, L),
    dm_fd_grad(M, Ps, 1.0e-6, Grads),
    assertion(L =:= 0.0),
    forall(member(_-G, Grads), assertion(G =:= 0.0)).

:- end_tests(dm_candidate_contract).

% ---------------------------------------------------------------------------
:- begin_tests(dm_param_loading).
% ---------------------------------------------------------------------------

with_run(M, Facts) :-
    base_module(M),
    forall(member(F, Facts), assertz(M:F)).

full_run([fitted(w_title, 1.2, run(r1)), fitted(w_content, 0.8, run(r1))]).

test(init_values) :-
    base_module(M),
    dm_load_params(M, init, Ps),
    Ps == [w_title-1.0, w_content-1.0].

test(run_values) :-
    full_run(Fs), with_run(M, Fs),
    dm_load_params(M, run(r1), Ps),
    Ps == [w_title-1.2, w_content-0.8].

test(deleted_fitted_fact,
     [throws(error(existence_error(param_value(run(r1)), w_content), _))]) :-
    with_run(M, [fitted(w_title, 1.2, run(r1))]),
    dm_load_params(M, run(r1), _).

test(two_values_for_one_param,
     [throws(error(domain_error(one_value_per_param(run(r1), w_content),
                                [0.8, 0.5]), _))]) :-
    full_run(Fs), append(Fs, [fitted(w_content, 0.5, run(r1))], Fs1),
    with_run(M, Fs1),
    dm_load_params(M, run(r1), _).

test(nan_value, [throws(error(domain_error(finite_value(w_title), _), _))]) :-
    X is nan,
    with_run(M, [fitted(w_title, X, run(r1)), fitted(w_content, 0.8, run(r1))]),
    dm_load_params(M, run(r1), _).

test(infinite_value, [throws(error(domain_error(finite_value(w_title), _), _))]) :-
    X is inf,
    with_run(M, [fitted(w_title, X, run(r1)), fitted(w_content, 0.8, run(r1))]),
    dm_load_params(M, run(r1), _).

test(non_number, [throws(error(domain_error(finite_value(w_title), nan), _))]) :-
    with_run(M, [fitted(w_title, nan, run(r1)), fitted(w_content, 0.8, run(r1))]),
    dm_load_params(M, run(r1), _).

test(negative_nonneg,
     [throws(error(domain_error(nonneg(w_title), -0.1), _))]) :-
    with_run(M, [fitted(w_title, -0.1, run(r1)), fitted(w_content, 0.8, run(r1))]),
    dm_load_params(M, run(r1), _).

test(signed_may_be_negative) :-
    dm_instantiate([param(w, signed), init(w, 1.0), fitted(w, -0.5, run(r1))],
                   dm_demo_data, M),
    dm_load_params(M, run(r1), [w-(-0.5)]).

test(unknown_run,
     [throws(error(existence_error(param_value(run(r2)), w_title), _))]) :-
    full_run(Fs), with_run(M, Fs),
    dm_load_params(M, run(r2), _).

test(unknown_mode, [throws(error(domain_error(param_mode, latest), _))]) :-
    full_run(Fs), with_run(M, Fs),
    dm_load_params(M, latest, _).

test(init_ignores_fitted) :-
    full_run(Fs), with_run(M, Fs),
    dm_load_params(M, init, Ps),
    Ps == [w_title-1.0, w_content-1.0].

test(fitted_file_only_fitted_facts,
     [throws(error(domain_error(fitted_fact, student_logit(_, _, _, 0)), _))]) :-
    base_module(M),
    tmp_file_stream(text, File, S),
    format(S, "fitted(w_title, 1.0, run(r1)).~nstudent_logit(_, _, _, 0).~n", []),
    close(S),
    dm_load_fitted(M, File).

:- end_tests(dm_param_loading).

% ---------------------------------------------------------------------------
:- begin_tests(dm_spec_reference).
% ---------------------------------------------------------------------------

test(spec_rejects_directives,
     [throws(error(domain_error(spec_clause_not_directive, _), _))]) :-
    tmp_file_stream(text, File, S),
    format(S, "param(w, nonneg).~n:- initialization(halt).~n", []),
    close(S),
    dm_read_spec(File, _).

test(objective_read_from_spec) :-
    base_module(M),
    dm_objective(M, Tau, Lambda, Names),
    Tau == 1.0, Lambda == 0.01, Names == [w_title, w_content].

% Changing only the declared temperature changes the reference loss.
test(temperature_variant_changes_loss) :-
    small_data,
    base_clauses(Cs0),
    dm_apply_variant(Cs0, [temperature(0.5)], Cs1),
    dm_instantiate(Cs0, dm_demo_data, M0),
    dm_instantiate(Cs1, dm_demo_data, M1),
    dm_objective(M1, 0.5, _, _),
    dm_load_params(M0, init, Ps),
    dm_loss(M0, Ps, L0),
    dm_loss(M1, Ps, L1),
    L0 =\= L1.

test(variant_needs_exactly_one_clause,
     [throws(error(domain_error(exactly_one_clause(objective), []), _))]) :-
    dm_apply_variant([param(w, nonneg)], [temperature(0.5)], _).

% The demo's fitted values lower the loss in one gradient step (SWI only).
test(gradient_step_lowers_loss) :-
    base_module(M),
    dm_load_params(M, init, Ps),
    dm_loss(M, Ps, L0),
    dm_fd_grad(M, Ps, 1.0e-6, Gs),
    maplist([N-V, N-G, N-V1]>>( V1 is max(0.0, V - G) ), Ps, Gs, Ps1),
    dm_loss(M, Ps1, L1),
    L1 < L0.

:- end_tests(dm_spec_reference).

% ---------------------------------------------------------------------------
:- begin_tests(dm_torch_generator).
% ---------------------------------------------------------------------------

has(Src, Sub) :- once(sub_string(Src, _, _, _, Sub)).

compile_with(Pattern, New, Src) :-
    base_clauses(Cs0),
    swap(Pattern, New, Cs0, Cs),
    dm_torch_compile(Cs, Src).

test(base_compiles) :-
    base_clauses(Cs),
    dm_torch_compile(Cs, Src),
    has(Src, "TEMPERATURE = 1.0"),
    has(Src, "L2_LAMBDA = 0.01"),
    has(Src,
        "out = ((self.w_title * log_title) + (self.w_content * log_content))"),
    has(Src, "student.w_title.clamp_(min=0.0)"),
    dm_spec_hash(Cs, H),
    has(Src, H).

test(temperature_reaches_generated_code) :-
    base_clauses(Cs0),
    dm_apply_variant(Cs0, [temperature(0.5)], Cs),
    dm_torch_compile(Cs, Src),
    has(Src, "TEMPERATURE = 0.5").

test(student_rule_reaches_generated_code) :-
    base_clauses(Cs0),
    dm_apply_variant(Cs0,
        [student_rule((student_logit(Ps, Q, C, S) :-
                          log_title(Q, C, La), log_content(Q, C, Lb),
                          memberchk(w_title-W1, Ps), memberchk(w_content-W2, Ps),
                          S is W1 * La - log(W2) / 2 + exp(-Lb)))], Cs),
    dm_torch_compile(Cs, Src),
    has(Src,
        "out = (((self.w_title * log_title) - (torch.log(self.w_content) / 2.0)) + torch.exp((-log_content)))").

% Variable-free scalar math is folded with SWI arithmetic, so the
% generated code never applies torch.exp/torch.log to a Python float.
test(scalar_math_folded) :-
    base_clauses(Cs0),
    dm_apply_variant(Cs0,
        [student_rule((student_logit(Ps, Q, C, S) :-
                          log_title(Q, C, La), log_content(Q, C, Lb),
                          memberchk(w_title-W1, Ps), memberchk(w_content-W2, Ps),
                          S is W1 * La + W2 * Lb * exp(1.0) / 2 - log(2.0) + -(1)))],
        Cs),
    dm_torch_compile(Cs, Src),
    \+ has(Src, "torch.exp(1.0"),
    \+ has(Src, "torch.log(2.0"),
    E is exp(1.0), L is log(2.0),
    format(string(Want),
           "out = ((((self.w_title * log_title) + (((self.w_content * log_content) * ~w) / 2.0)) - ~w) + -1.0)",
           [E, L]),
    has(Src, Want).

test(scalar_log_zero_rejected,
     [throws(error(domain_error(finite_constant, log(0.0)), _))]) :-
    compile_with((student_logit(_, _, _, _) :- _),
                 [(student_logit(Ps, Q, C, S) :-
                      log_title(Q, C, La), memberchk(w_title-W, Ps),
                      S is W * La + log(0.0))], _).

test(scalar_division_by_zero_rejected,
     [throws(error(domain_error(finite_constant, 1.0 / 0.0), _))]) :-
    compile_with((student_logit(_, _, _, _) :- _),
                 [(student_logit(Ps, Q, C, S) :-
                      log_title(Q, C, La), memberchk(w_title-W, Ps),
                      S is W * La * (1.0 / 0.0))], _).

test(scalar_unsupported_op_rejected,
     [throws(error(domain_error(supported_student_expression, max(1.0, 2.0)), _))]) :-
    compile_with((student_logit(_, _, _, _) :- _),
                 [(student_logit(Ps, Q, C, S) :-
                      log_title(Q, C, La), memberchk(w_title-W, Ps),
                      S is W * La + max(1.0, 2.0))], _).

test(unsupported_student_goal,
     [throws(error(domain_error(supported_student_goal, other(_, _, _)), _))]) :-
    compile_with((student_logit(_, _, _, _) :- _),
                 [(student_logit(Ps, Q, C, S) :-
                      log_title(Q, C, La), other(Q, C, X),
                      memberchk(w_title-W, Ps), S is W * La + X)], _).

test(undeclared_param, [throws(error(existence_error(param, w_other), _))]) :-
    compile_with((student_logit(_, _, _, _) :- _),
                 [(student_logit(Ps, Q, C, S) :-
                      log_title(Q, C, La), memberchk(w_other-W, Ps),
                      S is W * La)], _).

test(unsupported_expression,
     [throws(error(domain_error(supported_student_expression, max(_, _)), _))]) :-
    compile_with((student_logit(_, _, _, _) :- _),
                 [(student_logit(Ps, Q, C, S) :-
                      log_title(Q, C, La), log_content(Q, C, Lb),
                      memberchk(w_title-W, Ps), S is W * max(La, Lb))], _).

test(unbound_expression_variable,
     [throws(error(domain_error(student_expression_variable_bound_by_goal, _), _))]) :-
    compile_with((student_logit(_, _, _, _) :- _),
                 [(student_logit(Ps, Q, C, S) :-
                      log_title(Q, C, La), memberchk(w_title-W, Ps),
                      S is W * La + _Free)], _).

test(two_student_clauses,
     [throws(error(domain_error(exactly_one_clause(student_logit/4), _), _))]) :-
    base_clauses(Cs0),
    append(Cs0, [(student_logit(_, _, _, 0.0) :- true)], Cs),
    dm_torch_compile(Cs, _).

test(unsupported_objective,
     [throws(error(domain_error(supported_objective, _), _))]) :-
    compile_with(objective(_),
                 [objective(cross_entropy(student_logit, true_folder))], _).

test(missing_init,
     [throws(error(existence_error(param_value(init), w_content), _))]) :-
    compile_with(init(w_content, _), [], _).

test(negative_init_for_nonneg,
     [throws(error(domain_error(nonneg(w_title), -1.0), _))]) :-
    compile_with(init(w_title, _), [init(w_title, -1.0)], _).

test(param_name_must_be_identifier,
     [throws(error(domain_error(python_identifier(param), 'W'), _))]) :-
    compile_with(param(w_title, _), [param('W', nonneg), init('W', 1.0)], _).

:- end_tests(dm_torch_generator).
