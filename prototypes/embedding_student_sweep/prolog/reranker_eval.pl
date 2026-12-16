% reranker_eval.pl - run the SWI reference on a data file and print logits.
%
%   swipl -q -g main -t halt reranker_eval.pl -- spec.pl data.pl [Change ...]
%
% data.pl defines parent/2, item_count/2, optionally extra_edge/2, and
% q(Index, Scores) with Scores in the order of the folder IDs. If it
% also defines target(Index, Folder), a last line "loss X" is printed.
% One line per q/2 fact: the logits, space separated.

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
    findall(I-Q, rr_data:q(I, Q), IQs),
    forall(member(_-Q, IQs),
           ( rr_logits(M, Net, Q, Zs),
             maplist([Z]>>format('~15e ', [Z]), Zs), nl )),
    (   predicate_property(rr_data:target(_, _), defined)
    ->  findall(Q, member(_-Q, IQs), Qs),
        findall(T, ( member(I-_, IQs), rr_data:target(I, T) ), Ts),
        rr_loss(M, Net, Qs, Ts, Loss),
        format('loss ~15e~n', [Loss])
    ;   true
    ).
