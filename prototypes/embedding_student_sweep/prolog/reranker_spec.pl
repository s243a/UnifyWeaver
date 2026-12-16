% reranker_spec.pl - the tree re-ranker as declarations.
%
% This file is data. reranker_reference.pl reads it as a clause list and
% evaluates it exactly in SWI-Prolog; reranker_gen.pl generates the
% backend module from the same clauses.
%
% Data predicates (supplied by the caller):
%   parent(Child, Parent)     the folder tree, one fact per non-root folder
%   item_count(Folder, K)     training items filed at the folder
%   extra_edge(U, V)          optional: edges beyond the tree (then the
%                             graph is not a tree and the solve is not the
%                             tree kernel)
% Built in (computed from the edges):
%   degree(Folder, N)         number of neighbours
%   mean_square_degree(M)     mean of N*N over folders
%
% The circuit: every edge has a conductance, every folder a leak to
% ground. With the student's scores q injected as current, the voltages
% V solve (L(c) + diag(g)) V = q.

% --- Numbers that may be fitted ------------------------------------------
% param(Name, Constraint) with init(Name, Value), as in the declarative
% model specs. Constraints: nonneg (>= 0), positive (> 0), signed.
param(alpha,      nonneg).       % degree exponent of the edges
param(leak_scale, positive).     % mean leak
init(alpha,       2.0).
init(leak_scale,  3.0).

% Weights of the combined softmax (used only by combine(softmax, ...)).
param(w_student, signed).
param(w_hop,     signed).
param(w_laplace, signed).
init(w_student,  1.0).
init(w_hop,      1.0).
init(w_laplace,  0.7).

% --- Numbers that are fixed ----------------------------------------------
setting(gamma,          0.5).    % exponent of the degree leak
setting(prior_exponent, 0.25).   % exponent of the degree prior in the readout

% A rule reads a parameter or a setting with the same goal, setting/2.

% --- Edges -------------------------------------------------------------
% Resistance grows with the degrees of both ends:
%   R = ((n1^2 + n2^2) / E[n^2]) ^ (alpha / 2),   W = 1 / R.
edge_weight(U, V, W) :-
    degree(U, N1),
    degree(V, N2),
    mean_square_degree(M),
    setting(alpha, A),
    W is ((N1 * N1 + N2 * N2) / M) ** (-A / 2).

% Conductances are scaled so that their mean is 1.
normalize(edge_weight, mean(1.0)).

% --- Leaks -------------------------------------------------------------
% leak_weight(Kind, Folder, G): the shape of the leak. Its mean is set
% by normalize/2 below.
leak_weight(uniform, _F, G) :-
    G is 1.0.
leak_weight(degree, F, G) :-
    degree(F, N),
    setting(gamma, Ga),
    G is N ** Ga.
leak_weight(item_count, F, G) :-        % items as leaves that absorb current
    item_count(F, K),
    G is 1.0 + K.

% Leaks are scaled so that their mean is the leak scale.
normalize(leak_weight, mean(setting(leak_scale))).

% --- Readouts ----------------------------------------------------------
% readout(Kind, V, G, S): the score of a folder from its voltage V and
% its leak G. With unequal leaks the two kinds rank folders differently.
readout(voltage, V, _G, S) :-
    S is V.
readout(current, V, G, S) :-            % current collected at the folder
    S is G * V.

% prior(Folder, P): a factor on the readout, outside the circuit.
prior(F, P) :-
    degree(F, N),
    setting(prior_exponent, E),
    P is N ** E.

% --- The leaky re-ranker -------------------------------------------------
% reranker(Solve, leak(Kind), readout(Kind, Prior)):
%   laplace(F) = readout(Kind, V_F, G_F) * prior(F)   if Prior = with_prior
%   laplace(F) = readout(Kind, V_F, G_F)              if Prior = no_prior
% This is the default the tests settled on for the margin students.
reranker(solve(leaky_laplacian), leak(uniform), readout(current, with_prior)).

% --- The hop kernel ------------------------------------------------------
% hop(F) = sum over F' of q(F') r^hops(F, F') / Z(F'),  r = exp(-1/T),
% Z(F') = sum over F of r^hops(F, F'). Trees only.
hop(temperature(0.5)).

% --- The final score -----------------------------------------------------
% combine(laplace)   the leaky re-ranker's score
% combine(hop)       the hop kernel's score
% combine(softmax, [Feature-Weight, ...])
%     logit(F) = sum of Weight * (log(Feature(F)) - Mean) / Sd
%     Features: student (q), hop, laplace, prior. Mean and Sd come from
%     standardize/3, measured on the items the weights were fitted on.
combine(laplace).

standardize(student, 0.0, 1.0).
standardize(hop,     0.0, 1.0).
standardize(laplace, 0.0, 1.0).
standardize(prior,   0.0, 1.0).

% --- Training ------------------------------------------------------------
% margin(top(N), margin(M)): mean over items of
%   max(0, M + (N-th best log score among the other folders) - (true folder's log score)).
% cross_entropy: mean over items of -log softmax(logit)(true folder).
objective(margin(top(10), margin(1.0))).

% Plain SGD, as in the resident training loop. After each step nonneg
% parameters are clamped at 0 and positive ones at 1.0e-6.
optimizer(sgd, [learning_rate(0.05)]).
