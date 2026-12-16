% reranker_spec.pl - the tree re-ranker as declarations.
%
% This file is data. reranker_reference.pl reads it as a clause list and
% evaluates it exactly in SWI-Prolog; reranker_gen.pl generates the
% backend expressions from the same clauses.
%
% Data predicates (supplied by the caller):
%   parent(Child, Parent)     the folder tree, one fact per non-root folder
%   item_count(Folder, K)     training items filed at the folder
% Built in (computed from parent/2):
%   degree(Folder, N)         number of neighbours in the tree
%   mean_square_degree(M)     mean of N*N over folders
%
% The circuit: every edge has a conductance, every folder a leak to
% ground. With the student's scores q injected as current, the voltages
% V solve (L(c) + diag(g)) V = q.

% --- Numbers -----------------------------------------------------------
% setting(Name, Value). Fixed here; they are run-time arguments of the
% generated code, so a later slice can make them param/2 + init/2.
setting(alpha,          2.0).    % degree exponent of the edges
setting(leak_scale,     3.0).    % mean leak
setting(gamma,          0.5).    % exponent of the degree leak
setting(prior_exponent, 0.25).   % exponent of the degree prior in the readout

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

% --- The re-ranker -----------------------------------------------------
% reranker(Solve, leak(Kind), readout(Kind, Prior)):
%   score(F) = readout(Kind, V_F, G_F) * prior(F)   if Prior = with_prior
%   score(F) = readout(Kind, V_F, G_F)              if Prior = no_prior
% This is the default the tests settled on for the margin students.
reranker(solve(leaky_laplacian), leak(uniform), readout(current, with_prior)).
