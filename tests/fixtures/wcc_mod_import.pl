:- encoding(utf8).
:- module(wcc_mod_import, [import_entry/1]).
:- use_module(wcc_mod_provider, [provided/1]).

import_entry(X) :- provided(X).
