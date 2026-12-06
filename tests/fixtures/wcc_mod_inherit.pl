:- encoding(utf8).
:- module(wcc_mod_inherit, [inherit_entry/1]).

% Callee not defined here; resolved via inheritance/visibility from user.
inherit_entry(X) :- wcc_inherit_leaf(X).
