:- module(evidence_provenance, [inspect_evidence/3]).
:- use_module(library(error), [must_be/2,domain_error/2]).
:- use_module(library(apply), [maplist/2, include/3]).
:- use_module(library(lists), [member/2,memberchk/2]).

require(G,K,V) :- (call(G) -> true ; domain_error(K,V)).
valid_row(R) :-
    require((R=row(C,Q,S,Source,Premise),atom(C),atom(Source),atom(Premise),
             memberchk(Q,[hard,assumed,default,likely,probably]),
             memberchk(S,[pos,neg,straddle,blocked]),
             (Q==default -> memberchk(S,[pos,neg]); true)), evidence_row,R).

% Caller establishes shared proposition/occurrence/reading and each row's
% sign and epistemic qualification. Context IDs identify that complete key.
% Validate every row before projecting or classifying; no evidence execution.
inspect_evidence(Rows,Context,Result) :-
    must_be(ground,Rows-Context),
    require(acyclic_term(Rows-Context),acyclic_term,Rows-Context),
    must_be(atom,Context), must_be(list,Rows),
    maplist(valid_row,Rows),
    findall(R,(member(R,Rows),R=row(Context,_,_,_,_)),Local0),
    sort(Local0,Local),
    include(nondefault,Local,Relevant),
    include(hard_sign(pos),Local,Ps),
    include(hard_sign(neg),Local,Ns),
    include(default_row,Local,Defaults),
    flag(Ps,P), flag(Ns,N),
    (Relevant==[] -> Status=missing, Eligible=Defaults
    ; Status=present, Eligible=[]),
    Result=result(signs(P,N),Status,Ps,Ns,Local,Eligible).

nondefault(row(_,Q,_,_,_)) :- Q\==default.
hard_sign(S,row(_,hard,S,_,_)).
default_row(row(_,default,_,_,_)).
flag([],0).
flag([_|_],1).
