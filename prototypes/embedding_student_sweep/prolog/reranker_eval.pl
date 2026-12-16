% reranker_eval.pl - run the SWI reference on a data file and print scores.
%
%   swipl -q -g main -t halt reranker_eval.pl -- spec.pl data.pl [Change ...]
%
% data.pl defines parent/2, item_count/2 and q(Index, Scores) with Scores
% in the order of the folder IDs. Prints one line per q/2 fact: the
% scores, space separated, at full precision.

:- use_module(reranker_reference).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).

main :-
    current_prolog_flag(argv, Argv),
    append(_, [Spec, Data | Changes0], Argv), exists_file(Spec), exists_file(Data), !,
    maplist([A, T]>>term_to_atom(T, A), Changes0, Changes),
    load_files(Data, [module(rr_data)]),
    rr_read_spec(Spec, Cs0),
    rr_apply_variant(Cs0, Changes, Cs),
    rr_instantiate(Cs, rr_data, M),
    rr_network(M, Net),
    forall(rr_data:q(_, Q),
           ( rr_scores(M, Net, Q, Scores),
             maplist([S]>>format('~15e ', [S]), Scores), nl )).
