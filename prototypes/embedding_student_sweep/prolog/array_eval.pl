% array_eval.pl - run rules of a model spec in the SWI reference.
%
%   swipl -q -g main -t halt array_eval.pl -- spec.pl data.pl indices.json Rule [Rule ...]
%
% data.pl supplies the axis predicates, param_value/2, data_value/2 and
% arg_value(Name, Value) for rule inputs. A Rule is a term whose
% arguments name inputs, e.g. "student_logits(q,title)"; the result is
% printed as one line per row, after a line "## Rule".
% indices.json is written first (as_export/2).

:- use_module(array_steps).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).

main :-
    current_prolog_flag(argv, Argv),
    append(_, [Spec, Data, Json | Rules], Argv), exists_file(Spec), exists_file(Data), !,
    load_files(Data, [module(as_data)]),
    as_load(Spec, as_data, M),
    as_export(M, Json),
    forall(member(RA, Rules),
           ( term_to_atom(R, RA), R =.. [F | Names],
             maplist([N, V]>>(   atom(N), as_data:arg_value(N, V0) -> V = V0 ; V = N ), Names, Args),
             append(Args, [Out], All), G =.. [F | All],
             as_call(M, G),
             format('## ~w~n', [RA]), print_array(Out) )).

print_array(X) :- number(X), !, format('~15e~n', [X]).
print_array([X | Xs]) :- number(X), !, maplist([Y]>>format('~15e ', [Y]), [X | Xs]), nl.
print_array(Rows) :- maplist(print_array, Rows).
