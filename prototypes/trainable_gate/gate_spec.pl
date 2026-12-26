% gate_spec.pl - when may a pronoun's attention overrule the parser's type of a name? A trainable gate.
%
% A declared model (docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md): SWI-Prolog evaluates these
% clauses and declarative_model_torch.pl turns the same clauses into PyTorch. A query is one conflict, such
% as "he" pointing at Winsor when the parser calls Winsor a place. Its two candidates are link (believe the
% pronoun) and type (believe the parser). gate_main.pl supplies conflict/6.

% --- What training may change. Every value starts at 0, which is the gate of
% ../fallback_rules/name_types.pl. The l2 term pulls back towards that start.
param(d_bias,   signed).      init(d_bias,   0.0).
param(d_slope,  signed).      init(d_slope,  0.0).
param(w_backed, signed).      init(w_backed, 0.0).    % WordNet also knows the name as the parser's type
param(w_she,    signed).      init(w_she,    0.0).    % "she" can be a ship

% --- Inputs. All are 0 for the candidate type, so its score is 0 and the softmax is a sigmoid.
frozen_expert(is_link).
frozen_expert(strength).
frozen_expert(backed).
frozen_expert(she).

candidates(Q, [link, type]) :- conflict(Q, _, _, _, _, _).

is_link(_, link, 1.0).
is_link(_, type, 0.0).
strength(Q, link, L) :- conflict(Q, _, A, _, _, _), P is min(0.999, max(0.001, A)), L is log(P / (1 - P)).
strength(_, type, 0.0).
backed(Q, link, B) :- conflict(Q, _, _, B, _, _).
backed(_, type, 0.0).
she(Q, link, S) :- conflict(Q, W, _, _, _, _), ( W == she -> S = 1.0 ; S = 0.0 ).
she(_, type, 0.0).

% --- The gate: 4.42 and 1.49 were learned first, from attention alone.
student_logit(Ps, Q, C, S) :-
    is_link(Q, C, I),
    strength(Q, C, A),
    backed(Q, C, B),
    she(Q, C, W),
    memberchk(d_bias-D0, Ps),
    memberchk(d_slope-D1, Ps),
    memberchk(w_backed-D2, Ps),
    memberchk(w_she-D3, Ps),
    S is (4.42 + D0) * I + (1.49 + D1) * A + D2 * B + D3 * W.

% --- Training only: the candidate that a reader marked as right, almost surely.
teacher_logit(Q, C, T) :- conflict(Q, _, _, _, Right, _), ( C == Right -> T = 0.0 ; T = -20.0 ).

objective(
    kl(teacher_logit, student_logit,
       temperature(1.0),
       reduction(mean_over_queries))
  + l2(0.01, [d_bias, d_slope, w_backed, w_she])
).
