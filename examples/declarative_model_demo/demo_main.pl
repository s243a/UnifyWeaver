% demo_main.pl - SWI-Prolog side of the declarative trained model demo.
%
%   swipl demo_main.pl generate VARIANT SEED OUTDIR
%       Reads filing_spec.pl, applies VARIANT, builds the seeded data and
%       writes OUTDIR/model.py (generated from the spec) and
%       OUTDIR/data.json (frozen expert inputs, teacher tensor, forest,
%       and SWI reference values at the starting parameters).
%
%   swipl demo_main.pl evaluate VARIANT SEED MODE FITTED OUT.json
%       Loads parameter values in MODE (init, or a run name whose
%       fitted/3 facts are in the file FITTED; "-" for none) and writes
%       the SWI student logits and loss for those values.
%
% VARIANT is base, tau_half (temperature(0.5)), student_alt (a changed
% student rule) or student_const (a student rule with variable-free scalar
% math). Any error exits with status 1.

:- use_module(library(main)).
:- use_module(library(http/json)).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).   % lambdas name their free variables: {X}/[..]>>..
:- use_module('../../src/unifyweaver/targets/declarative_model_spec').
:- use_module('../../src/unifyweaver/targets/declarative_model_torch').
:- use_module(demo_data).
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry',
              [anc_forest_info/4, anc_parent/3]).

:- initialization(main, main).

% A changed student rule: the contents expert enters as its score
% exp(Lb) rather than its log score Lb. Every logit changes.
variant(base, []).
variant(tau_half, [temperature(0.5)]).
variant(student_alt,
        [ student_rule((student_logit(Ps, Q, C, S) :-
                           log_title(Q, C, La),
                           log_content(Q, C, Lb),
                           memberchk(w_title-W1, Ps),
                           memberchk(w_content-W2, Ps),
                           S is W1 * La + W2 * exp(Lb))) ]).
% Variable-free scalar math in the student rule: the generator folds it to
% constants (it must not emit torch.exp(1.0), which needs a tensor).
variant(student_const,
        [ student_rule((student_logit(Ps, Q, C, S) :-
                           log_title(Q, C, La),
                           log_content(Q, C, Lb),
                           memberchk(w_title-W1, Ps),
                           memberchk(w_content-W2, Ps),
                           S is W1 * La + W2 * Lb * exp(1.0) / 2 - log(2.0))) ]).

:- prolog_load_context(directory, Dir), assertz(demo_dir(Dir)).

spec_file(F) :-
    demo_dir(Dir),
    directory_file_path(Dir, 'filing_spec.pl', F).

main(['generate', Variant, SeedA, OutDir]) :- !,
    atom_number(SeedA, Seed),
    setup(Variant, Seed, Clauses, M),
    dm_torch_compile(Clauses, Py),
    dm_spec_hash(Clauses, Hash),
    make_directory_path(OutDir),
    directory_file_path(OutDir, 'model.py', PyFile),
    write_file(PyFile, Py),
    export_data(M, Hash, Data),
    directory_file_path(OutDir, 'data.json', JFile),
    write_json(JFile, Data).
main(['evaluate', Variant, SeedA, ModeA, Fitted, Out]) :- !,
    atom_number(SeedA, Seed),
    setup(Variant, Seed, _, M),
    (   Fitted == '-' -> true ; dm_load_fitted(M, Fitted) ),
    (   ModeA == init -> Mode = init ; Mode = run(ModeA) ),
    dm_load_params(M, Mode, Ps),
    dm_train_queries(M, Qs),
    maplist(student_row(M, Ps), Qs, Rows),
    dm_loss(M, Ps, L),
    dict_pairs(PD, _, Ps),
    write_json(Out, _{params: PD, student_logits: Rows, loss: L}).
main(Args) :-
    format(user_error, "usage: generate VARIANT SEED OUTDIR | evaluate VARIANT SEED MODE FITTED OUT~n got ~q~n", [Args]),
    halt(2).

setup(Variant, Seed, Clauses, M) :-
    (   variant(Variant, Changes) -> true
    ;   domain_error(demo_variant, Variant)
    ),
    spec_file(SF),
    dm_read_spec(SF, Clauses0),
    dm_apply_variant(Clauses0, Changes, Clauses),
    dm_demo_build(Seed, []),
    dm_instantiate(Clauses, dm_demo_data, M).

student_row(M, Ps, Q, Row) :-
    dm_candidate_list(M, Q, Cs),
    dm_scores(M, student_logit(Ps), Q, Cs, Row).

export_data(M, Hash, Data) :-
    dm_train_queries(M, Qs),
    maplist(dm_candidate_list(M), Qs, CLs),
    fixed_k(CLs, K),
    findall(F, M:frozen_expert(F), Fs),
    maplist(feature_tensor(M, Qs, CLs), Fs, FTs),
    pairs_keys_values(FPairs, Fs, FTs),
    dict_pairs(Features, _, FPairs),
    maplist({M}/[Q, Cs, Row]>>dm_scores(M, teacher_logit, Q, Cs, Row), Qs, CLs, Teacher),
    maplist({M}/[Q, G]>>(M:true_folder(Q, G)), Qs, Gs),
    dm_demo_forest(Forest),
    anc_forest_info(Forest, N, _, _),
    findall(P, ( between(1, N, V), anc_parent(Forest, V, P) ), Parents),
    dm_load_params(M, init, Ps),
    maplist(student_row(M, Ps), Qs, SRows),
    dm_loss(M, Ps, L),
    dm_fd_grad(M, Ps, 1.0e-6, Grads),
    dict_pairs(PD, _, Ps),
    dict_pairs(GD, _, Grads),
    dm_objective(M, Tau, Lambda, _),
    Data = _{ spec_hash: Hash, k: K, queries: Qs, candidates: CLs,
              true_folder: Gs, parents: Parents,
              features: Features, teacher_logits: Teacher,
              reference: _{ temperature: Tau, l2_lambda: Lambda,
                            params: PD, student_logits: SRows, loss: L,
                            fd_grad: GD, fd_step: 1.0e-6 } }.

% First slice: every query has the same number of candidates.
fixed_k([Cs | Rest], K) :-
    length(Cs, K),
    forall(member(C2, Rest), length(C2, K)), !.
fixed_k(CLs, _) :-
    domain_error(fixed_candidate_count, CLs).

% Frozen expert values as a [B, K] list of rows. Exactly one value per
% (query, candidate), as for the scores.
feature_tensor(M, Qs, CLs, F, Rows) :-
    maplist({M, F}/[Q, Cs, Row]>>dm_scores(M, F, Q, Cs, Row), Qs, CLs, Rows).

write_file(File, Text) :-
    setup_call_cleanup(open(File, write, S), write(S, Text), close(S)).

write_json(File, Dict) :-
    setup_call_cleanup(open(File, write, S),
                       json_write_dict(S, Dict, [width(0)]),
                       close(S)).
