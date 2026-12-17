% sweep_spec.pl - the top-k mixing-layer student of the sweep, as a spec
% for declarative_model_spec.pl. model.py implements the same rules in
% JAX; check_parity.pl and check_parity.py compare the two.
%
% Goals that are proposed in
% docs/proposals/EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md and are not in
% declarative_model_builtins.pl yet come from proposed_builtins.pl.

frozen_vector(q_vec, rule).
frozen_vector(title_vec, rule).
frozen_vector(slot_centroid, rule).

axis(slot, range(15)).

param(w_embed, nonneg).     init(w_embed, 1.0).
param(mix, signed).         init(mix, 0.0).
param(attn_key, signed).    shape(attn_key, [slot, 8]).
param(attn_val, unit_rows). shape(attn_val, [slot, 8]).
init(attn_key, from(frozen_vector(slot_centroid))).
init(attn_val, from(frozen_vector(slot_centroid))).

candidates(Q, Cs) :- query(Q), findall(C, folder(C), Cs).

% The frozen query vector plus mix times the attended head values.
query_vec(Ps, Q, Vq, Keys) :-
    q_vec(Q, Fq),
    param_top_k(Ps, attn_key, Fq, 4, Slots),
    param_rows(Ps, attn_key, Slots, Keys),
    attend(Fq, Keys, 0.1, Ws),
    param_rows(Ps, attn_val, Slots, Vals),
    weighted_sum(Ws, Vals, Uq),
    memberchk(mix-A, Ps),
    vec_scale(A, Uq, AUq),
    vec_add(Fq, AUq, Vq).

student_logit(Ps, Q, C, S) :-
    query_vec(Ps, Q, Vq, _),
    title_vec(C, Fc),
    cosine(Vq, Fc, Cos),
    clip_log(Cos, L),
    memberchk(w_embed-W, Ps),
    S is W * L.

% Margin Gram penalty on the keys chosen for the query.
student_term(Ps, Q, key_overlap, X) :-
    query_vec(Ps, Q, _, Keys),
    gram_margin(Keys, 0.9, X).

teacher_logit(Q, C, T) :-
    true_folder(Q, G),
    tree_dist(C, G, D),
    T is -D.

% The sweep uses no L2 term. The current objective form requires one, so
% its weight is zero. The key_overlap term is added by the harness:
% dm_loss/3 does not read student_term/4 yet.
objective(
    kl(teacher_logit, student_logit,
       temperature(1.0), reduction(mean_over_queries))
  + l2(0.0, [w_embed])
).
