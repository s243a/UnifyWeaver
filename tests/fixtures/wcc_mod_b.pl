:- encoding(utf8).
:- module(wcc_mod_b, [get_leaf/1, leaf/1]).

leaf(from_b).
get_leaf(X) :- leaf(X).
