% layers_spec.pl - two stacked routing blocks, written to exercise every
% item of the layer vocabulary:
%
%   block 1: top-k routing with softmax weights, mixing weight, renormalise,
%            RMSNorm, two-layer MLP with GELU, residual
%   block 2: top-k routing with per-head sigmoid gates, mixing weight,
%            renormalise, LayerNorm, SwiGLU feed-forward, residual
%   terms:   margin Gram penalty on block 1's chosen keys;
%            margin penalty on block 2's gate pre-activations
%
% layers.py is the same model in JAX. check_layers.pl and check_layers.py
% compare the two on synthetic data. This is a vocabulary check, not a
% model anyone has trained.

axis(slot, range(15)).

param(w_embed, nonneg).   init(w_embed, 1.0).

% Block 1
param(key1, signed).      shape(key1, [slot, 8]).
param(val1, signed).      shape(val1, [slot, 8]).
param(mix1, signed).      init(mix1, 0.0).        % zero: block starts as identity routing
param(gain1, signed).     shape(gain1, [8]).      init(gain1, constant(1.0)).
param(w1a, signed).       shape(w1a, [6, 8]).
param(b1a, signed).       shape(b1a, [6]).
param(w1b, signed).       shape(w1b, [8, 6]).     init(w1b, zeros).
param(b1b, signed).       shape(b1b, [8]).        init(b1b, zeros).

% Block 2
param(key2, signed).      shape(key2, [slot, 8]).
param(val2, signed).      shape(val2, [slot, 8]).
param(gate_bias2, signed). shape(gate_bias2, [slot]).
param(mix2, signed).      init(mix2, 0.0).
param(gain2, signed).     shape(gain2, [8]).      init(gain2, constant(1.0)).
param(bias2, signed).     shape(bias2, [8]).      init(bias2, zeros).
param(wg2, signed).       shape(wg2, [4, 8]).     % SwiGLU gate branch
param(wl2, signed).       shape(wl2, [4, 8]).     % SwiGLU linear branch
param(wo2, signed).       shape(wo2, [8, 4]).     init(wo2, zeros).

candidates(Q, Cs) :- query(Q), findall(C, folder(C), Cs).

block1(Ps, X0, X1, Keys) :-
    param_top_k(Ps, key1, X0, 4, Slots),
    param_rows(Ps, key1, Slots, Keys),
    route_logits(X0, Keys, 0.1, Zs),
    softmax(Zs, Ws),                              % weights sum to one
    param_rows(Ps, val1, Slots, Vals),
    weighted_sum(Ws, Vals, U),
    memberchk(mix1-A, Ps),
    vec_scale(A, U, AU),
    vec_add(X0, AU, M0),
    l2_normalize(M0, M),                          % renormalise after the mix
    param_vec(Ps, gain1, G),
    rms_norm(M, G, 1.0e-6, N),
    param_matrix(Ps, w1a, W1),  param_vec(Ps, b1a, B1),
    param_matrix(Ps, w1b, W2),  param_vec(Ps, b1b, B2),
    matvec(W1, N, H0),  vec_add(H0, B1, H1),  gelu(H1, H),
    matvec(W2, H, O0),  vec_add(O0, B2, O),
    vec_add(M, O, X1).                            % residual

block2(Ps, X1, X2, Zs) :-
    param_top_k(Ps, key2, X1, 4, Slots),
    param_rows(Ps, key2, Slots, Keys),
    route_logits(X1, Keys, 0.1, Zs0),
    param_rows(Ps, gate_bias2, Slots, Bs),
    vec_add(Zs0, Bs, Zs),                         % gate pre-activations
    sigmoid(Zs, Ws),                              % independent gates
    param_rows(Ps, val2, Slots, Vals),
    weighted_sum(Ws, Vals, U),
    memberchk(mix2-A, Ps),
    vec_scale(A, U, AU),
    vec_add(X1, AU, M0),
    l2_normalize(M0, M),
    param_vec(Ps, gain2, G),  param_vec(Ps, bias2, B),
    layer_norm(M, G, B, 1.0e-5, N),
    param_matrix(Ps, wg2, Wg),  param_matrix(Ps, wl2, Wl),
    param_matrix(Ps, wo2, Wo),
    matvec(Wg, N, A1),  silu(A1, S1),
    matvec(Wl, N, L1),
    vec_mul(S1, L1, H),                           % SwiGLU: silu(Wg x) * (Wl x)
    matvec(Wo, H, O),
    vec_add(M, O, X2).                            % residual

student_logit(Ps, Q, C, S) :-
    q_vec(Q, X0),
    block1(Ps, X0, X1, _),
    block2(Ps, X1, X2, _),
    title_vec(C, Fc),
    cosine(X2, Fc, Cos),
    clip_log(Cos, L),
    memberchk(w_embed-W, Ps),
    S is W * L.

student_term(Ps, Q, key_overlap, X) :-
    q_vec(Q, X0),
    block1(Ps, X0, _, Keys),
    gram_margin(Keys, 0.9, X).

student_term(Ps, Q, gate_margin, X) :-
    q_vec(Q, X0),
    block1(Ps, X0, X1, _),
    block2(Ps, X1, _, Zs),
    abs_hinge_sq(Zs, 4.0, X).

teacher_logit(Q, C, T) :-
    true_folder(Q, G),
    tree_dist(C, G, D),
    T is -D.

objective(
    kl(teacher_logit, student_logit,
       temperature(1.0), reduction(mean_over_queries))
  + l2(0.0, [w_embed])
).
