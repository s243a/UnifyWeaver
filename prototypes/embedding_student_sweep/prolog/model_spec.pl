% model_spec.pl - the student and the re-ranker as chains of array goals.
%
% This file is data. array_steps.pl runs these clauses in SWI-Prolog;
% array_gen.pl lowers the same clauses to Python for JAX and PyTorch.
%
% In a rule the last argument is the result; the others are inputs. The
% goals a body may call are the array goals of array_steps.pl, the
% other rules of this file, and setting/2.

% --- Axes and index relations: order is defined here, once ---------------
axis(folder,    folder/1).       % folders, in the order the data lists them
axis(tree_edge, parent/2).       % one member per (child, parent) fact
index(child,  tree_edge, folder, arg(1)).
index(parent, tree_edge, folder, arg(2)).
tree(tree_edge, child, parent).  % the tree the kernels run on

% Every edge of the graph, for solves that are not on the tree: the tree's
% edges and any extra ones, as the data lists them.
axis(edge, edge/2).
index(edge_u, edge, folder, arg(1)).
index(edge_v, edge, folder, arg(2)).

% Axes whose members are just positions.
axis(head, head/1).
axis(dim,  dim/1).

% --- Parameters -----------------------------------------------------------
% param(Name, Shape, Constraint). Shape is a list of axes ([] for one
% number). Constraints are applied after every update step:
%   signed     none
%   nonneg     clamped at 0
%   unit_rows  rows scaled to length 1
param(key,     [head, dim], signed).
param(val,     [head, dim], unit_rows).
param(mix,     [],          signed).
param(w_embed, [],          nonneg).

% --- Training -------------------------------------------------------------
optimizer(adam).                 % or sgd; the backend's own optimizer
learning_rate(key,     3.0e-4).
learning_rate(val,     3.0e-4).
learning_rate(mix,     0.05).
learning_rate(w_embed, 0.05).
train(training_loss).            % the rule to minimize

% --- Shapes of rule inputs --------------------------------------------------
% signature(Rule, InputShapes). The generator infers every other shape
% from these and refuses a spec whose shapes do not fit. "item" is the
% batch axis; it has no data predicate.
signature(student_logits,     [[item, dim], [folder, dim]]).
signature(training_loss,      [[item, dim], [folder, dim], [item, folder], [item]]).
signature(training_loss_from_logits, [[item, folder], [item, dim], [item, folder], [item]]).
signature(margin_loss,        [[item, folder], [item]]).
signature(cross_entropy_loss, [[item, folder], [item]]).
signature(rerank_default,     [[item, folder]]).
signature(rerank_combined,    [[item, folder]]).
signature(rerank_standardized, [[item, folder]]).
signature(rerank_graph,       [[item, folder]]).
signature(filed,              [[item, dim], [folder, dim]]).
signature(filed_loss,         [[item, dim], [folder, dim], [item]]).
signature(rerank_default_lowered, [[item, folder]]).
signature(hop_score_lowered,  [[item, folder]]).
signature(solve_leaky_lowered, [[tree_edge], [folder], [item, folder]]).
signature(hop_lowered,        [[item, folder], []]).
signature(rerank_graph_cg,    [[item, folder]]).
signature(graph_operator,     [[item, folder]]).
signature(solve_leaky_cg,     [[edge], [folder], [item, folder]]).
signature(rerank_graph_iterated, [[item, folder]]).
signature(solve_leaky_iterated, [[edge], [folder], [item, folder]]).
signature(mean_all,           [[item, folder]]).
signature(sd_all,             [[item, folder]]).
data_shape(item_count, [folder]).
data_shape(mu_student, []).  data_shape(sd_student, []).
data_shape(mu_hop,     []).  data_shape(sd_hop,     []).
data_shape(mu_laplace, []).  data_shape(sd_laplace, []).

% --- Numbers --------------------------------------------------------------
setting(k,                  12).       % heads mixed per item
setting(attend_temperature, 0.1).
setting(clip,               1.0e-6).
setting(alpha,              2.0).      % degree exponent of the edges
setting(leak_scale,         3.0).
setting(gamma,              0.5).
setting(prior_exponent,     0.25).
setting(hop_temperature,    0.5).
setting(tiny,               1.0e-30).
setting(margin,             1.0).
setting(margin_top,         10).
setting(masked,             -1.0e300). % stands for minus infinity
setting(w_student,          1.0).
setting(w_hop,              1.0).
setting(w_laplace,          0.7).
setting(tau,                1.0).      % temperature of the KL to the hop teacher
setting(kl_weight,          1.0).
setting(margin_weight,      1.0).
setting(key_threshold,      0.9).      % cosine above which two chosen keys are penalized
setting(key_weight,         1.0).      % lambda

% --- The student: the top-k mixing layer ----------------------------------
% unit(A, U): rows scaled to length 1.
unit(A, U) :-
    reduce(norm, A, N),
    ew(U, A / col(N)).

% student_logits(Q, Title, Z): Q is [items, dim], Title is [folders, dim]
% with unit rows, Z is [items, folders].
student_logits(Q, Title, Z) :-
    param(key, Key), param(val, Val), param(mix, Mix), param(w_embed, W),
    setting(k, K), setting(attend_temperature, T), setting(clip, Eps),
    unit(Key, KeyU),
    matmul_t(Q, KeyU, Cos),               % cosine to every head (Q has unit rows)
    top_k(Cos, K, TopCos, Heads),         % the K nearest heads
    ew(Scaled, TopCos / T),
    softmax(Scaled, Routing),
    gather_rows(Val, Heads, Picked),
    mix(Routing, Picked, Attended),
    ew(VQ, Q + Mix * Attended),
    unit(VQ, VQU),
    matmul_t(VQU, Title, CosF),
    ew(Z, W * log(max(Eps, (1 + CosF) / 2))).

% --- Objectives -----------------------------------------------------------
margin_loss(Z, Target, Loss) :-
    setting(margin, Mg), setting(margin_top, N), setting(masked, Low),
    take(Z, Target, Own),
    mask_out(Z, Target, Low, Others),
    top_k(Others, N, Top, _),
    reduce(min, Top, Nth),                % the N-th best other folder
    ew(H, max(0.0, Mg + Nth - Own)),
    reduce(mean, H, Loss).

cross_entropy_loss(Z, Target, Loss) :-
    reduce(logsumexp, Z, Lse),
    take(Z, Target, Own),
    ew(D, Lse - Own),
    reduce(mean, D, Loss).

% KL(teacher || student) per item, mean over items; the teacher's logit
% is minus the hop distance. Hops is [items, folders].
kl_loss(Z, Hops, Loss) :-
    setting(tau, Tau),
    ew(Tz, -Hops / Tau), log_softmax(Tz, Lt),
    ew(Sz, Z / Tau),     log_softmax(Sz, Ls),
    ew(Terms, exp(Lt) * (Lt - Ls)),
    reduce(sum, Terms, PerItem),
    reduce(mean, PerItem, Loss).

% The Gram penalty: for the keys chosen for each item, the sum over
% pairs i < j of max(0, cosine - threshold)^2; mean over items.
key_penalty(Q, Loss) :-
    param(key, Key), setting(k, K), setting(key_threshold, Th),
    unit(Key, KeyU),
    matmul_t(Q, KeyU, Cos),
    top_k(Cos, K, _, Heads),
    gather_rows(Key, Heads, Chosen),
    unit(Chosen, U),
    matmul_t(U, U, Gram),
    ew(Over, max(0.0, Gram - Th) ** 2),
    strict_upper(Over, Pairs),
    reduce(sum, Pairs, PerRow), reduce(sum, PerRow, PerItem),
    reduce(mean, PerItem, Loss).

% Sum of squares of an array, along its last axis.
l2(W, P) :-
    ew(Sq, W * W),
    reduce(sum, Sq, P).

% The training loss of the sweeps: KL + margin, plus lambda times the key penalty.
% Split at the logits, so that the student can run at one precision and
% the loss at another.
training_loss_from_logits(Z, Q, Hops, Target, Loss) :-
    setting(kl_weight, Wk), setting(margin_weight, Wm), setting(key_weight, Lam),
    kl_loss(Z, Hops, Kl),
    margin_loss(Z, Target, Mg),
    key_penalty(Q, Pen),
    ew(Loss, Wk * Kl + Wm * Mg + Lam * Pen).

training_loss(Q, Title, Hops, Target, Loss) :-
    student_logits(Q, Title, Z),
    training_loss_from_logits(Z, Q, Hops, Target, Loss).

% --- Standardization --------------------------------------------------------
% The mean and standard deviation over every entry of [items, folders].
mean_all(X, Mu) :-
    reduce(mean, X, PerItem),
    reduce(mean, PerItem, Mu).
sd_all(X, Sd) :-
    mean_all(X, Mu),
    ew(Sq, (X - Mu) ** 2),
    mean_all(Sq, Var),
    ew(Sd, sqrt(Var)).

% --- Precision ---------------------------------------------------------------
% precision(Rule, float32): Rule is computed in at least 32-bit whatever the
% precision of the run, and its result is handed back in the run's own.
% The network's own numbers need it. Half precision ends at 65,504 and
% conductance squares the degree, so one folder with more than 255
% neighbours made every conductance, and then every score, NaN; and half
% precision cannot count a degree past 2,048 by adding ones. These rules
% take no per-item array, so the wider arithmetic costs one array per
% folder or per edge, not one per item.
precision(degree, float32).
precision(conductance, float32).
precision(prior, float32).
precision(degree_graph, float32).
precision(conductance_graph, float32).

% --- The re-ranker's network ----------------------------------------------
% degree(N): neighbours per folder, as a segment sum over the edges.
degree(N) :-
    ones(tree_edge, One),
    segment_sum(One, index(child), A),
    segment_sum(One, index(parent), B),
    ew(N, A + B).

% conductance(C): per edge, the degree form, scaled to mean 1.
conductance(C) :-
    setting(alpha, Alpha),
    degree(N),
    gather(N, index(child), N1),
    gather(N, index(parent), N2),
    ew(Sq, N * N), reduce(mean, Sq, MeanSq),
    ew(W, ((N1 * N1 + N2 * N2) / MeanSq) ** (-Alpha / 2)),
    reduce(mean, W, MeanW),
    ew(C, W / MeanW).

% leak(Kind, G): per folder, scaled to mean leak_scale.
leak(uniform, G) :-
    setting(leak_scale, L),
    ones(folder, One),
    ew(G, L * One).
leak(degree, G) :-
    setting(leak_scale, L), setting(gamma, Ga),
    degree(N),
    ew(S, N ** Ga), reduce(mean, S, M),
    ew(G, L * S / M).
leak(item_count, G) :-
    setting(leak_scale, L),
    data(item_count, K),
    ew(S, 1.0 + K), reduce(mean, S, M),
    ew(G, L * S / M).

% prior(P): the degree prior, per folder.
prior(P) :-
    setting(prior_exponent, E),
    degree(N),
    ew(P, N ** E).

% --- Re-rankers: from scores that sum to 1 per item to logits -------------
% The default the tests settled on: uniform leak, collected current, prior.
laplace_default(Q, S) :-
    conductance(C), leak(uniform, G),
    kernel(solve_leaky(C, G, Q), V),
    prior(P),
    ew(S, G * V * P).

% The leaky score alone (collected current, no prior), and with the
% degree and item-count leaks.
laplace_plain(Q, S) :-
    conductance(C), leak(uniform, G),
    kernel(solve_leaky(C, G, Q), V),
    ew(S, G * V).
laplace_degree_leak(Q, S) :-
    conductance(C), leak(degree, G),
    kernel(solve_leaky(C, G, Q), V),
    ew(S, G * V).
laplace_item_leak_voltage(Q, S) :-
    conductance(C), leak(item_count, G),
    kernel(solve_leaky(C, G, Q), V),
    prior(P),
    ew(S, V * P).

% The hop kernel, normalized per source folder.
hop_score(Q, H) :-
    setting(hop_temperature, T),
    ew(R, exp(-1 / T)),
    ones(folder, One),
    kernel(hop(One, R), Norm),
    ew(W, Q / Norm),
    kernel(hop(W, R), H).

logit_of(S, Z) :-
    setting(tiny, Tiny),
    ew(Z, log(max(S, Tiny))).

rerank_default(Q, Z) :-
    laplace_default(Q, S),
    logit_of(S, Z).

% The combined softmax over the student, the hop kernel and the leaky score.
rerank_combined(Q, Z) :-
    setting(w_student, Ws), setting(w_hop, Wh), setting(w_laplace, Wl),
    hop_score(Q, H), laplace_plain(Q, L),
    logit_of(Q, Zq), logit_of(H, Zh), logit_of(L, Zl),
    ew(Z, Ws * Zq + Wh * Zh + Wl * Zl).

% The same with every feature standardized. The six constants are data:
% mean_all/2 and sd_all/2 of each feature's logit on the rows the weights
% were fitted on.
rerank_standardized(Q, Z) :-
    setting(w_student, Ws), setting(w_hop, Wh), setting(w_laplace, Wl),
    data(mu_student, M1), data(sd_student, S1),
    data(mu_hop, M2),     data(sd_hop, S2),
    data(mu_laplace, M3), data(sd_laplace, S3),
    hop_score(Q, H), laplace_plain(Q, L),
    logit_of(Q, Zq), logit_of(H, Zh), logit_of(L, Zl),
    ew(Z, Ws * (Zq - M1) / S1 + Wh * (Zh - M2) / S2 + Wl * (Zl - M3) / S3).

% --- A graph that is not a tree ---------------------------------------------
% The same network over the edge axis (tree edges and extra ones), solved
% by the general kernel.
degree_graph(N) :-
    ones(edge, One),
    segment_sum(One, index(edge_u), A),
    segment_sum(One, index(edge_v), B),
    ew(N, A + B).

conductance_graph(C) :-
    setting(alpha, Alpha),
    degree_graph(N),
    gather(N, index(edge_u), N1),
    gather(N, index(edge_v), N2),
    ew(Sq, N * N), reduce(mean, Sq, MeanSq),
    ew(W, ((N1 * N1 + N2 * N2) / MeanSq) ** (-Alpha / 2)),
    reduce(mean, W, MeanW),
    ew(C, W / MeanW).

rerank_graph(Q, Z) :-
    setting(prior_exponent, E),
    conductance_graph(C), leak(uniform, G),
    kernel(solve_leaky_graph(C, G, Q, index(edge_u), index(edge_v)), V),
    degree_graph(N),
    ew(S, G * V * N ** E),
    logit_of(S, Z).

% --- The same solve with the operator written here ---------------------------
% leaky_matvec(X, Cond, Leak, Y): Y = (L(Cond) + diag(Leak)) X, from the
% edge list. Each edge carries Cond * (X[u] - X[v]) out of u and into v.
leaky_matvec(X, Cond, Leak, Y) :-
    gather(X, index(edge_u), Xu),
    gather(X, index(edge_v), Xv),
    ew(Flow, Cond * (Xu - Xv)),
    segment_sum(Flow, index(edge_u), Out),
    segment_sum(Flow, index(edge_v), In),
    ew(Y, Leak * X + Out - In).

% Its diagonal: the leak plus the conductances that meet at each folder.
leaky_diagonal(Cond, Leak, D) :-
    segment_sum(Cond, index(edge_u), A),
    segment_sum(Cond, index(edge_v), B),
    ew(D, Leak + A + B).

% solve_cg/5 is generic: any symmetric positive-definite operator given
% as a rule, with its diagonal as the preconditioner.
solve_leaky_cg(Cond, Leak, Q, V) :-
    leaky_diagonal(Cond, Leak, D),
    solve_cg(leaky_matvec, [Cond, Leak], D, Q, V).

rerank_graph_cg(Q, Z) :-
    setting(prior_exponent, E),
    conductance_graph(C), leak(uniform, G),
    solve_leaky_cg(C, G, Q, V),
    degree_graph(N),
    ew(S, G * V * N ** E),
    logit_of(S, Z).

% The operator applied once, for checking it against the matrix.
graph_operator(X, Y) :-
    conductance_graph(C), leak(uniform, G),
    leaky_matvec(X, C, G, Y).

% --- Conjugate gradients written here -------------------------------------------
% The loop itself, as rules, with iterate/6. The state is (X, R, P, RZ):
% the estimate, the residual, the search direction, and R . Z per item.
cg_start(B, Diag, S) :-
    ew(X, B * 0.0),
    ew(Z, B / Diag),
    ew(RZv, B * Z), reduce(sum, RZv, RZ),
    pack([X, B, Z, RZ], S).

%
% Items finish at different steps, and an item whose right-hand side is
% all zeros is finished before the first. A finished item must be left
% alone: its P . AP and R . Z are 0, so the plain step would divide 0 by
% 0. Live is 1 for an item still above the tolerance (with positive
% denominators) and 0 otherwise. Each denominator is replaced by 1 where
% Live is 0 *before* the division, and a finished item's whole state is
% carried over unchanged.
cg_step(S, Cond, Leak, Diag, B, Tol, S1) :-
    unpack(S, [X, R, P, RZ]),
    leaky_matvec(P, Cond, Leak, AP),
    ew(PAPv, P * AP), reduce(sum, PAPv, PAP),
    cg_excess(R, B, Tol, Excess),
    ew(Live, positive(Excess) * positive(PAP) * positive(RZ)),
    ew(Alpha, Live * RZ / (Live * PAP + (1.0 - Live))),
    ew(X1, X + col(Alpha) * P),
    ew(R1, R - col(Alpha) * AP),
    ew(Z, R1 / Diag),
    ew(RZ1v, R1 * Z), reduce(sum, RZ1v, RZnew),
    ew(Beta, Live * RZnew / (Live * RZ + (1.0 - Live))),
    ew(P1, col(Live) * (Z + col(Beta) * P) + col(1.0 - Live) * P),
    ew(RZ1, Live * RZnew + (1.0 - Live) * RZ),
    pack([X1, R1, P1, RZ1], S1).

% Per item: positive while the residual is above Tol times the right-hand side.
cg_excess(R, B, Tol, Excess) :-
    ew(RRv, R * R), reduce(sum, RRv, RR),
    ew(BBv, B * B), reduce(sum, BBv, BB),
    ew(Excess, RR - Tol * Tol * BB).

% At most 0 once every item's residual is below Tol times its right-hand side.
cg_residual(S, B, Tol, Excess) :-
    unpack(S, [_, R, _, _]),
    cg_excess(R, B, Tol, E),
    reduce(max, E, Excess).

solve_leaky_iterated(Cond, Leak, Q, V) :-
    leaky_diagonal(Cond, Leak, D),
    cg_start(Q, D, S0),
    iterate(cg_step, S0, [Cond, Leak, D, Q, 1.0e-12], until(cg_residual, [Q, 1.0e-12]), 5000, S),
    unpack(S, [V, _, _, _]).

% Declared as the solve of leaky_matvec, so the gradient is one more
% solve and never goes through the loop above.
solve_leaky_declared(Cond, Leak, Q, V) :-
    linear_solve(leaky_matvec, [Cond, Leak], solve_leaky_iterated, Q, V).

rerank_graph_iterated(Q, Z) :-
    setting(prior_exponent, E),
    conductance_graph(C), leak(uniform, G),
    solve_leaky_declared(C, G, Q, V),
    degree_graph(N),
    ew(S, G * V * N ** E),
    logit_of(S, Z).

% --- The two kernels as sweeps over the tree's levels -------------------------
% The same computations as kernel(solve_leaky(...)) and kernel(hop(...)),
% written with sweep_up/4 and sweep_down/4. A step rule is elementwise
% over the edges of one level.

% (L(Cond) + diag(Leak)) V = Q on the tree, by elimination:
%   a_f = leak_f + incident conductances - sum over children of c^2 / a_child
%   b_f = q_f + sum over children of c * b_child / a_child
%   v_child = (b_child + c * v_parent) / a_child,   v_root = b_root / a_root
eliminate_diagonal(Achild, C, D) :-
    ew(D, -(C * C) / Achild).
eliminate_rhs(Bchild, Achild, C, D) :-
    ew(D, C * Bchild / Achild).
back_substitute(Vparent, Bchild, Achild, C, V) :-
    ew(V, (Bchild + C * Vparent) / Achild).

solve_leaky_lowered(Cond, Leak, Q, V) :-
    segment_sum(Cond, index(child), I1),
    segment_sum(Cond, index(parent), I2),
    ew(A0, Leak + I1 + I2),
    sweep_up(A0, [edge(Cond)], eliminate_diagonal, A),
    sweep_up(Q, [node(A), edge(Cond)], eliminate_rhs, B),
    ew(V0, B / A),                              % right at the root; the rest is overwritten
    sweep_down(V0, [node(B), node(A), edge(Cond)], back_substitute, V).

% H[f] = sum over x of W[x] R^hops(x, f).
hop_up(Dchild, R, D) :-
    ew(D, R * Dchild).
hop_down(Tparent, Dchild, R, T) :-
    ew(T, Dchild + R * (Tparent - R * Dchild)).

hop_lowered(W, R, H) :-
    sweep_up(W, [R], hop_up, Down),
    sweep_down(Down, [node(Down), R], hop_down, H).

% The default re-ranker and the hop score on the lowered kernels.
rerank_default_lowered(Q, Z) :-
    conductance(C), leak(uniform, G),
    solve_leaky_lowered(C, G, Q, V),
    prior(P),
    ew(S, G * V * P),
    logit_of(S, Z).

hop_score_lowered(Q, H) :-
    setting(hop_temperature, T),
    ew(R, exp(-1 / T)),
    ones(folder, One),
    hop_lowered(One, R, Norm),
    ew(W, Q / Norm),
    hop_lowered(W, R, H).

% --- Student and re-ranker joined ------------------------------------------
% From query vectors to re-ranked logits.
filed(QVec, Title, Z) :-
    student_logits(QVec, Title, S),
    softmax(S, P),
    rerank_default(P, Z).

filed_loss(QVec, Title, Target, Loss) :-
    filed(QVec, Title, Z),
    margin_loss(Z, Target, Loss).
