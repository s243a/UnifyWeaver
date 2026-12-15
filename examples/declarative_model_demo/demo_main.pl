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
% Resident training loop (RESIDENT_TRAINING_LOOP_PROPOSAL.md); HELDOUT is
% the number of held-out queries (demo_data's heldout(H) option):
%
%   swipl demo_main.pl loop_export VARIANT SEED HELDOUT OUTDIR [NAME=VALUE...]
%       Writes OUTDIR/model_jax.py (generated from the spec) and
%       OUTDIR/loop_data.json (frozen expert rows, candidates and true
%       folders for the training and held-out queries, the forest, and
%       SWI reference values at the starting parameters). Optional
%       folders=N, queries=Q, roots=R, max_depth=D, dim=K pass through to
%       dm_demo_build/2.
%   swipl demo_main.pl loop_distances SEED OUT.json [NAME=VALUE...]
%       anc_spec_dist/4 for every ordered pair of folders, original IDs.
%   swipl demo_main.pl loop_spot_check IN.json OUT.json
%       clip_log(cosine) and anc_spec_dist/4 for given vector and ID pairs,
%       so tables built outside SWI can be sampled against it.
%   swipl demo_main.pl loop_replay VARIANT SEED HELDOUT TRACE.json OUT.json
%       Replays the rows a traced device run sampled: for each step, the
%       subset loss and its central-difference gradient at the reported
%       parameters, and the next parameters clamp(p - lr * g). Also the
%       held-out KL at each reported evaluation point.
%   swipl demo_main.pl loop_evaluate VARIANT SEED HELDOUT MODE FITTED OUT.json
%       Student logits for the training and held-out queries, the
%       training loss and the held-out KL at the values MODE names.
%
% VARIANT is base, tau_half (temperature(0.5)), student_alt (a changed
% student rule), student_const (a student rule with variable-free scalar
% math), lr_half (learning_rate(0.05)), lr_large
% (learning_rate(100.0), to make the nonneg clamp fire) or batch_256 (size(256), for
% timing). Any error exits with status 1.

:- use_module(library(main)).
:- use_module(library(http/json)).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).   % lambdas name their free variables: {X}/[..]>>..
:- use_module('../../src/unifyweaver/targets/declarative_model_spec').
:- use_module('../../src/unifyweaver/targets/declarative_model_torch').
:- use_module('../../src/unifyweaver/targets/declarative_model_jax').
:- use_module('../../src/unifyweaver/targets/declarative_model_builtins').
:- use_module(demo_data).
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry',
              [anc_forest_info/4, anc_parent/3, anc_spec_dist/4,
               anc_forest_from_parents/2]).

:- initialization(main, main).

% A changed student rule: the contents expert enters as its score
% exp(Lb) rather than its log score Lb. Every logit changes.
variant(base, []).
variant(tau_half, [temperature(0.5)]).
variant(lr_half, [learning_rate(0.05)]).
variant(lr_large, [learning_rate(100.0)]).
variant(batch_256, [batch_size(256)]).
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
main(['loop_export', Variant, SeedA, HeldA, OutDir | Extra]) :- !,
    atom_number(SeedA, Seed),
    atom_number(HeldA, Held),
    build_options(Extra, Build),
    Options = [heldout(Held) | Build],
    setup(Variant, Seed, Options, Clauses, M),
    dm_jax_compile(Clauses, Py),
    dm_spec_hash(Clauses, Hash),
    make_directory_path(OutDir),
    directory_file_path(OutDir, 'model_jax.py', PyFile),
    write_file(PyFile, Py),
    loop_data(M, Hash, Variant, Seed, Options, Data),
    directory_file_path(OutDir, 'loop_data.json', JFile),
    write_json(JFile, Data).
main(['loop_distances', SeedA, Out | Extra]) :- !,
    atom_number(SeedA, Seed),
    build_options(Extra, Build),
    dm_demo_build(Seed, Build),
    dm_demo_forest(F),
    anc_forest_info(F, N, _, _),
    findall([A, B, D], ( between(1, N, A), between(1, N, B),
                         anc_spec_dist(F, A, B, D) ), Rows),
    write_json(Out, _{folders: N, rows: Rows}).
main(['loop_spot_check', In, Out]) :- !,
    read_json(In, D),
    anc_forest_from_parents(D.parents, F),
    maplist({F}/[[A, B], Dist]>>anc_spec_dist(F, A, B, Dist), D.pairs, Dists),
    dict_pairs(D.vectors, _, VPs),
    maplist([K-Rows, K-Ls]>>maplist([[E, V], L]>>( cosine(E, V, S), clip_log(S, L) ),
                                    Rows, Ls), VPs, SPs),
    dict_pairs(Scores, _, SPs),
    write_json(Out, _{distances: Dists, scores: Scores}).
main(['loop_replay', Variant, SeedA, HeldA, Trace, Out]) :- !,
    atom_number(SeedA, Seed),
    atom_number(HeldA, Held),
    read_json(Trace, T),
    setup(Variant, Seed, [heldout(Held) | T.build], _, M),
    dm_train_queries(M, TrainQs),
    dm_optimizer(M, _, LR),
    dm_param_names(M, Names),
    maplist(replay_step(M, Names, TrainQs, LR), T.params_before, T.rows, Steps),
    maplist(heldout_point(M, Names), T.heldout_params, HKs),
    write_json(Out, _{steps: Steps, heldout_kl: HKs}).
main(['loop_evaluate', Variant, SeedA, HeldA, ModeA, Fitted, Out | Extra]) :- !,
    atom_number(SeedA, Seed),
    atom_number(HeldA, Held),
    build_options(Extra, Build),
    setup(Variant, Seed, [heldout(Held) | Build], _, M),
    (   Fitted == '-' -> true ; dm_load_fitted(M, Fitted) ),
    (   ModeA == init -> Mode = init ; Mode = run(ModeA) ),
    dm_load_params(M, Mode, Ps),
    dm_train_queries(M, Qs),
    dm_heldout_queries(M, Hs),
    maplist(student_row(M, Ps), Qs, Rows),
    maplist(student_row(M, Ps), Hs, HRows),
    dm_loss(M, Ps, L),
    (   Hs == [] -> HK = @(null) ; dm_heldout_kl(M, Ps, HK) ),
    dict_pairs(PD, _, Ps),
    write_json(Out, _{params: PD, student_logits: Rows,
                      heldout_student_logits: HRows, loss: L,
                      heldout_kl: HK}).
main(Args) :-
    format(user_error, "usage: generate VARIANT SEED OUTDIR | evaluate VARIANT SEED MODE FITTED OUT | loop_export ... | loop_distances ... | loop_replay ... | loop_evaluate ...~n got ~q~n", [Args]),
    halt(2).

setup(Variant, Seed, Clauses, M) :-
    setup(Variant, Seed, [], Clauses, M).

setup(Variant, Seed, Options, Clauses, M) :-
    (   variant(Variant, Changes) -> true
    ;   domain_error(demo_variant, Variant)
    ),
    spec_file(SF),
    dm_read_spec(SF, Clauses0),
    dm_apply_variant(Clauses0, Changes, Clauses),
    dm_demo_build(Seed, Options),
    dm_instantiate(Clauses, dm_demo_data, M).

% NAME=VALUE arguments -> dm_demo_build/2 options. Only the generator's
% own sizes are accepted.
build_options(Args, Options) :-
    maplist(build_option, Args, Options).

build_option(Arg, Opt) :-
    (   atomic_list_concat([Name, VA], '=', Arg),
        memberchk(Name, [folders, queries, roots, max_depth, dim]),
        atom_number(VA, V), integer(V)
    ->  Opt =.. [Name, V]
    ;   domain_error(build_option, Arg)
    ).

% --- Resident training loop: export, replay ---------------------------------

loop_data(M, Hash, Variant, Seed, Options, Data) :-
    dm_train_queries(M, Qs),
    dm_heldout_queries(M, Hs),
    query_tables(M, Qs, K, CLs, Gs, Feats, Teacher),
    (   Hs == []
    ->  HCLs = [], HGs = [], HFeats = _{}
    ;   query_tables(M, Hs, K, HCLs, HGs, HFeats, _)
    ),
    dm_demo_forest(Forest),
    anc_forest_info(Forest, N, _, _),
    findall(P, ( between(1, N, V), anc_parent(Forest, V, P) ), Parents),
    dm_load_params(M, init, Ps),
    dm_loss(M, Ps, L),
    (   Hs == [] -> HK = @(null) ; dm_heldout_kl(M, Ps, HK) ),
    dm_objective(M, Tau, Lambda, _),
    dm_optimizer(M, Opt, LR),
    dm_batch_size(M, B),
    dict_pairs(PD, _, Ps),
    maplist([O, OT]>>term_string(O, OT), Options, OptTexts),
    Data = _{ spec_hash: Hash, k: K,
              fixture: _{ generator: dm_demo_build, variant: Variant,
                          seed: Seed, options: OptTexts },
              train_queries: Qs, candidates: CLs, true_folder: Gs,
              features: Feats, swi_teacher_logits: Teacher,
              heldout_queries: Hs, heldout_candidates: HCLs,
              heldout_true_folder: HGs, heldout_features: HFeats,
              parents: Parents,
              reference: _{ temperature: Tau, l2_lambda: Lambda,
                            optimizer: Opt, learning_rate: LR,
                            batch_size: B, params: PD, loss: L,
                            heldout_kl: HK } }.

query_tables(M, Qs, K, CLs, Gs, Features, Teacher) :-
    maplist(dm_candidate_list(M), Qs, CLs),
    fixed_k(CLs, K),
    findall(F, M:frozen_expert(F), Fs),
    maplist(feature_tensor(M, Qs, CLs), Fs, FTs),
    pairs_keys_values(FPairs, Fs, FTs),
    dict_pairs(Features, _, FPairs),
    maplist({M}/[Q, Cs, Row]>>dm_scores(M, teacher_logit, Q, Cs, Row), Qs, CLs, Teacher),
    maplist({M}/[Q, G]>>(M:true_folder(Q, G)), Qs, Gs).

% One traced step: Before is the parameter dict the device used, Rows the
% 0-based indices into the training queries it drew.
replay_step(M, Names, TrainQs, LR, Before, Rows, Step) :-
    params_from_dict(Names, Before, Ps),
    maplist({TrainQs}/[R, Q]>>nth0(R, TrainQs, Q), Rows, Qs),
    dm_subset_loss(M, Ps, Qs, L),
    dm_subset_fd_grad(M, Ps, Qs, 1.0e-6, Grads),
    findall(N-V1,
            ( member(N-V, Ps), memberchk(N-G, Grads),
              M:param(N, C),
              V0 is V - LR * G,
              ( C == nonneg -> V1 is max(V0, 0.0) ; V1 = V0 ) ),
            Next),
    dict_pairs(GD, _, Grads),
    dict_pairs(ND, _, Next),
    Step = _{loss: L, fd_grad: GD, next_params: ND}.

heldout_point(M, Names, PDict, KL) :-
    params_from_dict(Names, PDict, Ps),
    dm_heldout_kl(M, Ps, KL).

params_from_dict(Names, Dict, Ps) :-
    maplist({Dict}/[N, N-V]>>( get_dict(N, Dict, V0), V is float(V0) ), Names, Ps).

read_json(File, Dict) :-
    setup_call_cleanup(open(File, read, S), json_read_dict(S, Dict), close(S)).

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
