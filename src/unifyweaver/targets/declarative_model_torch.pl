% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% declarative_model_torch.pl - generate PyTorch code from a declared
% trained-model spec (first slice of
% docs/proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md).
%
% Input: the spec's clause list (declarative_model_spec:dm_read_spec/2).
% Output: the source of a Python module with
%   PARAMS, FEATURES, TEMPERATURE, L2_LAMBDA, L2_PARAMS, SPEC_HASH
%   class Student(nn.Module)   forward(**frozen_features) -> logits [B, K]
%   loss_fn(student, student_logits, teacher_logits)
%   project_(student)          clamp nonneg parameters after a step
%   fitted_facts(student, run) fitted/3 facts for the trained values
%
% Everything in the generated module comes from the clauses: the student
% formula from the single student_logit/4 rule, the constants from the
% objective/1 term, and the parameters from param/2 and init/2. Nothing
% outside the first slice is accepted; an unsupported construct raises an
% error instead of being approximated.
%
% Supported student rule:
%   student_logit(Ps, Q, C, S) :-
%       Expert(Q, C, X), ...          Expert declared frozen_expert/1
%       memberchk(Name-W, Ps), ...    Name declared param/2
%       S is Expr.                    + - * / unary -, exp/1, log/1,
%                                     numbers and the variables above;
%                                     variable-free parts are folded to
%                                     constants

:- module(declarative_model_torch, [
    dm_torch_compile/2,   % +Clauses, -PythonSource (string)
    dm_spec_hash/2,       % +Clauses, -Hash (atom)
    dm_spec_lowered/3     % +Clauses, +Target, -Lowered (shared with JAX)
]).

:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).   % lambdas name their free variables: {X}/[..]>>..
:- use_module(library(error)).

%% dm_spec_hash(+Clauses, -Hash) is det.
%  A hash of the spec up to variable renaming. The generated module and
%  the exported data both carry it, so they can't come from different
%  specs unnoticed.
dm_spec_hash(Clauses, Hash) :-
    variant_sha1(Clauses, Hash).

%% dm_torch_compile(+Clauses, -Source) is det.
dm_torch_compile(Clauses, Source) :-
    dm_spec_lowered(Clauses, torch,
                    lowered(Hash, Params, Features, ForwardExpr,
                            Tau, Lambda, L2Names)),
    with_output_to(string(Source),
        emit_module(Hash, Params, Features, ForwardExpr,
                    Tau, Lambda, L2Names)).

%% dm_spec_lowered(+Clauses, +Target, -Lowered) is det.
%  The checked parts of a spec, with the student formula as Python text
%  for Target:
%    torch  parameters are self.Name, functions torch.exp / torch.log
%    jax    parameters are params["Name"], functions jnp.exp / jnp.log
%  Lowered = lowered(Hash, Params, Features, Expr, Tau, Lambda, L2Names),
%  Params = [p(Name, Init, Constraint)] in declaration order. Both code
%  generators use this one reading of the spec.
dm_spec_lowered(Clauses, Target, lowered(Hash, Params, Features, Expr,
                                         Tau, Lambda, L2Names)) :-
    must_be(oneof([torch, jax]), Target),
    spec_params(Clauses, Params),
    spec_frozen(Clauses, Frozen),
    spec_student(Clauses, Target, Frozen, Params, Features, Expr),
    spec_objective(Clauses, Params, Tau, Lambda, L2Names),
    dm_spec_hash(Clauses, Hash).

% How the generated Python names a parameter and a function, per target.
param_text(torch, N, Py) :- format(atom(Py), 'self.~w', [N]).
param_text(jax, N, Py)   :- format(atom(Py), 'params["~w"]', [N]).

lib_prefix(torch, torch).
lib_prefix(jax, jnp).

% ---------------------------------------------------------------------------
% Declarations
% ---------------------------------------------------------------------------

% Params = [p(Name, Init, Constraint)], in declaration order.
spec_params(Clauses, Params) :-
    findall(N-K, member(param(N, K), Clauses), NKs),
    (   NKs == [] -> domain_error(declared_params, none) ; true ),
    maplist(spec_param(Clauses), NKs, Params),
    pairs_names(Params, Ns),
    sort(Ns, Sorted),
    length(Ns, L), length(Sorted, LS),
    (   L =:= LS -> true ; domain_error(unique_param_names, Ns) ).

pairs_names(Params, Ns) :- maplist([p(N, _, _), N]>>true, Params, Ns).

spec_param(Clauses, N-K, p(N, V, K)) :-
    python_identifier(param, N),
    (   memberchk(K, [nonneg, signed]) -> true
    ;   domain_error(param_constraint(N), K)
    ),
    findall(V0, member(init(N, V0), Clauses), Vs),
    (   Vs = [V] -> true
    ;   Vs = []  -> existence_error(param_value(init), N)
    ;   domain_error(one_value_per_param(init, N), Vs)
    ),
    (   finite_number(V) -> true ; domain_error(finite_value(N), V) ),
    (   K == nonneg, V < 0 -> domain_error(nonneg(N), V) ; true ).

finite_number(V) :-
    number(V),
    \+ ( float(V), float_class(V, C), memberchk(C, [nan, infinite]) ).

spec_frozen(Clauses, Frozen) :-
    findall(F, member(frozen_expert(F), Clauses), Frozen),
    maplist(python_identifier(frozen_expert), Frozen).

% ---------------------------------------------------------------------------
% The student rule
% ---------------------------------------------------------------------------

spec_student(Clauses, Target, Frozen, Params, Features, Expr) :-
    findall(H-B, ( member(Cl, Clauses), student_clause(Cl, H, B) ), HBs),
    (   HBs = [student_logit(Ps, Q, C, S)-Body] -> true
    ;   domain_error(exactly_one_clause(student_logit/4), HBs)
    ),
    (   maplist(var, [Ps, Q, C, S]),
        sort([Ps, Q, C, S], Vs), length(Vs, 4)
    ->  true
    ;   domain_error(student_head_distinct_variables,
                     student_logit(Ps, Q, C, S))
    ),
    conj_list(Body, Goals),
    (   append(Pre, [Last], Goals) -> true
    ;   domain_error(student_body, Body)
    ),
    (   Last = (S1 is E), S1 == S -> true
    ;   domain_error(student_last_goal_is(S), Last)
    ),
    pairs_names(Params, ParamNames),
    foldl(student_goal(Target, Ps, Q, C, Frozen, ParamNames), Pre,
          []-[], Env-FsRev),
    reverse(FsRev, Features),
    (   Features == [] -> domain_error(student_uses_frozen_expert, none)
    ;   true
    ),
    lib_prefix(Target, Lib),
    translate(E, Lib, Env, Expr).

student_clause((student_logit(A, B, C, D) :- Body),
               student_logit(A, B, C, D), Body).
student_clause(student_logit(A, B, C, D), student_logit(A, B, C, D), true).

conj_list(true, []) :- !.
conj_list((A, B), Gs) :- !,
    conj_list(A, Ga), conj_list(B, Gb), append(Ga, Gb, Gs).
conj_list(G, [G]).

% Env is a list of Var-PythonText for the variables a goal has bound.
student_goal(Target, Ps, Q, C, Frozen, ParamNames, G, Env0-Fs0, Env-Fs) :-
    (   G = memberchk(N-W, Ps1), Ps1 == Ps
    ->  (   atom(N), memberchk(N, ParamNames) -> true
        ;   existence_error(param, N)
        ),
        fresh(W, Env0, G),
        param_text(Target, N, Py),
        Env = [W-Py | Env0], Fs = Fs0
    ;   compound(G), G =.. [F, Q1, C1, X], memberchk(F, Frozen),
        Q1 == Q, C1 == C
    ->  fresh(X, Env0, G),
        atom_string(F, Py),
        Env = [X-Py | Env0],
        (   memberchk(F, Fs0) -> Fs = Fs0 ; Fs = [F | Fs0] )
    ;   domain_error(supported_student_goal, G)
    ).

fresh(X, Env, G) :-
    (   var(X), \+ ( member(Y-_, Env), Y == X )
    ->  true
    ;   domain_error(fresh_output_variable, G)
    ).

translate(E, _, Env, Py) :-
    var(E), !,
    (   member(V-P, Env), V == E
    ->  Py = P
    ;   domain_error(student_expression_variable_bound_by_goal, E)
    ).
% A subexpression with no variables is folded to a constant here, with
% SWI arithmetic (the reference evaluates the same subexpression the same
% way). So exp(1.0) is emitted as 2.718281828459045, never as
% torch.exp(1.0), which needs a tensor. A constant that is not finite, or
% can't be evaluated (log(0.0)), is rejected.
translate(E, _, _, Py) :-
    compound(E), ground(E), !,
    (   constant_expr(E) -> true
    ;   domain_error(supported_student_expression, E)
    ),
    (   catch(V is E, _, fail), finite_number(V)
    ->  true
    ;   domain_error(finite_constant, E)
    ),
    F is float(V),
    format(atom(Py), '~w', [F]).
translate(E, _, _, Py) :-
    number(E), !,
    (   finite_number(E) -> true
    ;   domain_error(finite_constant, E)
    ),
    F is float(E),
    format(atom(Py), '~w', [F]).
translate(A + B, L, Env, Py) :- !, bin(A, '+', B, L, Env, Py).
translate(A - B, L, Env, Py) :- !, bin(A, '-', B, L, Env, Py).
translate(A * B, L, Env, Py) :- !, bin(A, '*', B, L, Env, Py).
translate(A / B, L, Env, Py) :- !, bin(A, '/', B, L, Env, Py).
translate(-A, L, Env, Py) :- !,
    translate(A, L, Env, PA), format(atom(Py), '(-~w)', [PA]).
translate(exp(A), L, Env, Py) :- !,
    translate(A, L, Env, PA), format(atom(Py), '~w.exp(~w)', [L, PA]).
translate(log(A), L, Env, Py) :- !,
    translate(A, L, Env, PA), format(atom(Py), '~w.log(~w)', [L, PA]).
translate(E, _, _, _) :-
    domain_error(supported_student_expression, E).

constant_expr(E) :- number(E), !.
constant_expr(A + B) :- !, constant_expr(A), constant_expr(B).
constant_expr(A - B) :- !, constant_expr(A), constant_expr(B).
constant_expr(A * B) :- !, constant_expr(A), constant_expr(B).
constant_expr(A / B) :- !, constant_expr(A), constant_expr(B).
constant_expr(-A) :- !, constant_expr(A).
constant_expr(exp(A)) :- !, constant_expr(A).
constant_expr(log(A)) :- constant_expr(A).

bin(A, Op, B, L, Env, Py) :-
    translate(A, L, Env, PA),
    translate(B, L, Env, PB),
    format(atom(Py), '(~w ~w ~w)', [PA, Op, PB]).

% ---------------------------------------------------------------------------
% The objective
% ---------------------------------------------------------------------------

spec_objective(Clauses, Params, Tau, Lambda, Names) :-
    findall(O, member(objective(O), Clauses), Os),
    (   Os = [O] -> true ; domain_error(one_objective, Os) ),
    (   O = ( kl(teacher_logit, student_logit,
                 temperature(Tau), reduction(mean_over_queries))
            + l2(Lambda, Names) )
    ->  true
    ;   domain_error(supported_objective, O)
    ),
    (   number(Tau), Tau > 0 -> true ; domain_error(temperature, Tau) ),
    (   number(Lambda), Lambda >= 0 -> true ; domain_error(l2_lambda, Lambda) ),
    must_be(list(atom), Names),
    pairs_names(Params, Declared),
    forall(member(N, Names),
           (   memberchk(N, Declared) -> true ; existence_error(param, N) )).

% ---------------------------------------------------------------------------
% Emitting Python
% ---------------------------------------------------------------------------

emit_module(Hash, Params, Features, Expr, Tau, Lambda, L2Names) :-
    format('# Generated by UnifyWeaver declarative_model_torch.pl from a~n'),
    format('# declared Prolog spec. Do not edit: change the spec and regenerate.~n'),
    format('import torch~nfrom torch import nn~n~n'),
    format('SPEC_HASH = "~w"~n', [Hash]),
    maplist([p(N, V, K), T]>>( F is float(V),
                               format(atom(T), '("~w", ~w, "~w")', [N, F, K]) ),
            Params, PTs),
    py_list(PTs, PList),
    format('PARAMS = ~w~n', [PList]),
    maplist([F, T]>>format(atom(T), '"~w"', [F]), Features, FTs),
    py_list(FTs, FList),
    format('FEATURES = ~w~n', [FList]),
    TauF is float(Tau), LamF is float(Lambda),
    format('TEMPERATURE = ~w~nL2_LAMBDA = ~w~n', [TauF, LamF]),
    maplist([N, T]>>format(atom(T), '"~w"', [N]), L2Names, LTs),
    py_list(LTs, LList),
    format('L2_PARAMS = ~w~n~n~n', [LList]),
    format('class Student(nn.Module):~n'),
    format('    def __init__(self):~n'),
    format('        super().__init__()~n'),
    forall(member(p(N, V, _), Params),
           ( F is float(V),
             format('        self.~w = nn.Parameter(torch.tensor(~w, dtype=torch.float64))~n',
                    [N, F]) )),
    atomic_list_concat(Features, ', ', FeatArgs),
    Features = [First | _],
    format('~n    def forward(self, ~w):~n', [FeatArgs]),
    format('        out = ~w~n', [Expr]),
    format('        return torch.broadcast_to(out, ~w.shape)~n~n~n', [First]),
    format('def loss_fn(student, student_logits, teacher_logits):~n'),
    format('    log_ps = torch.log_softmax(student_logits / TEMPERATURE, dim=-1)~n'),
    format('    log_pt = torch.log_softmax(teacher_logits / TEMPERATURE, dim=-1)~n'),
    format('    kl = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)~n'),
    format('    penalty = torch.zeros((), dtype=torch.float64)~n'),
    forall(member(N, L2Names),
           format('    penalty = penalty + student.~w ** 2~n', [N])),
    format('    return kl.mean() + L2_LAMBDA * penalty~n~n~n'),
    format('def project_(student):~n'),
    format('    with torch.no_grad():~n'),
    (   memberchk(p(_, _, nonneg), Params) -> true
    ;   format('        pass~n')
    ),
    forall(member(p(N, _, nonneg), Params),
           format('        student.~w.clamp_(min=0.0)~n', [N])),
    format('~n~n'),
    format('def _prolog_float(x):~n'),
    format('    text = repr(float(x))~n'),
    format('    if "e" in text and "." not in text:~n'),
    format('        text = text.replace("e", ".0e")~n'),
    format('    return text~n~n~n'),
    format('def fitted_facts(student, run):~n'),
    format('    lines = []~n'),
    forall(member(p(N, _, _), Params),
           format('    lines.append("fitted(~w, %s, run(%s))." % (_prolog_float(student.~w.item()), run))~n',
                  [N, N])),
    format('    return "\\n".join(lines) + "\\n"~n').

py_list(Items, Text) :-
    atomic_list_concat(Items, ', ', Inner),
    format(atom(Text), '[~w]', [Inner]).

% ---------------------------------------------------------------------------
% Names that become Python identifiers
% ---------------------------------------------------------------------------

python_identifier(What, N) :-
    (   atom(N),
        atom_codes(N, [C0 | Cs]),
        code_type(C0, lower),
        forall(member(C, Cs),
               ( code_type(C, alnum) ; C =:= 0'_ )),
        \+ python_reserved(N)
    ->  true
    ;   domain_error(python_identifier(What), N)
    ).

python_reserved(N) :-
    memberchk(N, [and, as, assert, async, await, break, class, continue,
                  def, del, elif, else, except, finally, for, from, global,
                  if, import, in, is, lambda, nonlocal, not, or, pass,
                  raise, return, try, while, with, yield,
                  self, torch, nn, out, student, super]).
