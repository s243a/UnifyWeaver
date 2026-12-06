:- encoding(utf8).
:- module(wcc_mod_a, [dual_entry/2, leaf/1]).
:- use_module(wcc_mod_b, [get_leaf/1]).

% Local leaf/1 and an imported get_leaf/1 that reaches wcc_mod_b:leaf/1,
% so one root pulls in the same callee name from two modules.
leaf(from_a).
dual_entry(X, Y) :- leaf(X), get_leaf(Y).
