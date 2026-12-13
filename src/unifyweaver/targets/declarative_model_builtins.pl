% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% declarative_model_builtins.pl - the fixed helper predicates a declared
% model spec may call (docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md).
%
% Every spec module created by declarative_model_spec:dm_instantiate/4
% imports this module, so spec clauses can call these unqualified. They
% run in SWI-Prolog only: the frozen experts that use them are evaluated
% here and handed to the compiled model as input tensors.

:- module(declarative_model_builtins, [
    cosine/3,       % +VecA, +VecB, -Cos
    clip_log/2,     % +Cos, -LogScore   log(max(eps, (1 + Cos) / 2))
    logsumexp/2     % +Xs, -LogSumExp   stable log(sum(exp(X)))
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).   % lambdas name their free variables: {X}/[..]>>..

%% cosine(+A, +B, -C) is det.
cosine(A, B, C) :-
    foldl([X, Y, S0, S]>>(S is S0 + X * Y), A, B, 0.0, D),
    foldl([X, S0, S]>>(S is S0 + X * X), A, 0.0, AA),
    foldl([X, S0, S]>>(S is S0 + X * X), B, 0.0, BB),
    C is D / sqrt(AA * BB).

%% clip_log(+Cos, -L) is det.
%  Maps a cosine in [-1, 1] to a score in (0, 1] and takes its log.
%  The clip keeps the log finite.
clip_log(S, L) :-
    L is log(max(1.0e-6, (1 + S) / 2)).

%% logsumexp(+Xs, -Z) is det.
logsumexp(Xs, Z) :-
    max_list(Xs, M),
    foldl({M}/[X, A0, A]>>(A is A0 + exp(X - M)), Xs, 0.0, S),
    Z is M + log(S).
