% This runner is for the source snippets already accepted by lower.pl.
:- dynamic evidence/2.
:- initialization(main, main).

main([File]) :-
    load_files(File, [silent(true)]),
    forall((between(0,1,P), between(0,1,N), between(0,1,U), between(0,1,V)),
           row(P,N,U,V)), !.
main(_) :- halt(2).

row(P,N,U,V) :-
    retractall(evidence(_,_)),
    fact(P,positive,river), fact(N,negative,river),
    fact(U,positive,unrelated), fact(V,negative,unrelated),
    (supported(river) -> S = 1 ; S = 0),
    (contradicted(river) -> R = 1 ; R = 0),
    format('~d ~d ~d ~d ~d ~d~n', [P,N,U,V,S,R]).
fact(0,_,_).
fact(1,Sign,Q) :- assertz(evidence(Sign,Q)).
