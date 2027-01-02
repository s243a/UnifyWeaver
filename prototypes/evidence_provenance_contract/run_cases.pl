:- module(run_provenance_cases,[run/0,entry/0]).
run :-
    read_term(user_input,T,[syntax_errors(error)]),
    ( T==end_of_file -> true
    ; T=case(I,Rows,C), integer(I),
      catch((findall(R,evidence_provenance:inspect_evidence(Rows,C,R),Rs),
             (Rs=[A]->true; A=wrong_answers(Rs))), E, error_result(E,A)),
      write_canonical(result(I,A)),nl,run).
error_result(error(domain_error(K,_),_),error(K)) :- !.
error_result(error(type_error(K,_),_),error(type(K))) :- !.
error_result(error(instantiation_error,_),error(instantiation)) :- !.
error_result(E,_) :- throw(E).
entry :-
    R=[row(a,hard,neg,s,p),row(a,assumed,pos,s2,p2)],
    findall(X,evidence_provenance:inspect_evidence(R,a,X),[Expected]),
    Expected=result(signs(0,1),present,[],[row(a,hard,neg,s,p)],_,[]),
    evidence_provenance:inspect_evidence(R,a,Expected),
    \+ evidence_provenance:inspect_evidence(R,a,result(signs(1,1),present,_,_,_,_)),
    catch((evidence_provenance:inspect_evidence([row(a,hard,pos,_,p)],a,_)->A=bad;A=failed),error(instantiation_error,_),A=refused),
    A==refused,
    C=[C],catch((evidence_provenance:inspect_evidence(C,a,_)->B=bad;B=failed),error(domain_error(acyclic_term,_),_),B=refused),
    B==refused,writeln(entry_ok).
