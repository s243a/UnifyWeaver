:- encoding(utf8).
:- module(wcc_mod_shadow, [shadow_entry/1]).

% Local leaf shadows any user:leaf/1 of the same name.
leaf(red).
shadow_entry(X) :- leaf(X).
