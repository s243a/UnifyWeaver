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

% --- Student and re-ranker joined ------------------------------------------
% From query vectors to re-ranked logits.
filed(QVec, Title, Z) :-
    student_logits(QVec, Title, S),
    softmax(S, P),
    rerank_default(P, Z).

filed_loss(QVec, Title, Target, Loss) :-
    filed(QVec, Title, Z),
    margin_loss(Z, Target, Loss).
