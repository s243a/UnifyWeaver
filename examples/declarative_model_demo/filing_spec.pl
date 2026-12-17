% filing_spec.pl - the declared spec for the first declarative trained
% model demo (docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md,
% section 8).
%
% This file is data: declarative_model_spec:dm_read_spec/2 reads it as a
% clause list. The SWI reference (declarative_model_spec.pl) evaluates
% it, and declarative_model_torch.pl generates PyTorch code from it.
%
% The data predicates it calls (query/1, train_query/1, folder/1,
% embedding/2, title_embedding/2, content_centroid/2, true_folder/2,
% tree_dist/3) come from demo_data.pl. cosine/3 and clip_log/2 come from
% declarative_model_builtins.pl.

% --- Learnable values --------------------------------------------------
% param(Name, Constraint): Name is a value training may change.
% nonneg: it must stay >= 0, so the weighted AND can't reward a bad match.
param(w_title,   nonneg).      % strength of the title expert
param(w_content, nonneg).      % strength of the contents expert

% init(Name, Value): the starting value. Never overwritten by training.
init(w_title,   1.0).
init(w_content, 1.0).

% --- Frozen experts ----------------------------------------------------
% frozen_expert(Name): Name(Q, C, X) is evaluated here and given to the
% compiled model as an input tensor. It is not trained.
frozen_expert(log_title).
frozen_expert(log_content).

% --- Candidates --------------------------------------------------------
% One answer per query: all folders, in ID order.
candidates(Q, Cs) :- query(Q), findall(C, folder(C), Cs).

% --- Expert 1: query vs. the folder's title embedding ------------------
log_title(Q, C, L) :-
    embedding(Q, EQ),
    title_embedding(C, ET),
    cosine(EQ, ET, S),
    clip_log(S, L).

% --- Expert 2: query vs. the centroid of the folder's contents ---------
log_content(Q, C, L) :-
    embedding(Q, EQ),
    content_centroid(C, EC),
    cosine(EQ, EC, S),
    clip_log(S, L).

% --- The student: a weighted AND of the two experts --------------------
% a^w1 * b^w2, in log space S = w1 * log a + w2 * log b.
% Ps is the list of loaded parameter values, Name-Value.
student_logit(Ps, Q, C, S) :-
    log_title(Q, C, La),
    log_content(Q, C, Lb),
    memberchk(w_title-W1, Ps),
    memberchk(w_content-W2, Ps),
    S is W1 * La + W2 * Lb.

% --- The teacher: exact tree distance from the true folder -------------
% Training only. Finite for every candidate: NONE is a virtual
% super-root, so folders in different trees are still a finite distance
% apart.
teacher_logit(Q, C, T) :-
    true_folder(Q, G),
    tree_dist(C, G, D),
    T is -D.

% --- The objective -----------------------------------------------------
objective(
    kl(teacher_logit, student_logit,
       temperature(1.0),
       reduction(mean_over_queries))
  + l2(0.01, [w_title, w_content])
).

% --- One training step (resident training loop) -------------------------
% Read only by the resident JAX loop (declarative_model_jax.pl); the
% one-step PyTorch demo ignores them.
% Plain SGD: no optimizer state. After each update every nonneg
% parameter is clamped at zero.
optimizer(sgd, [learning_rate(0.1)]).

% Each step draws 8 whole training queries, with replacement. A drawn
% query brings its full candidate list. reduction(mean_over_queries) then
% means the mean over the queries of one step.
batch(sample(train_query, size(8), with_replacement)).
